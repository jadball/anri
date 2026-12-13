import unittest

import jax
import jax.numpy as jnp
import numpy as np

import anri.crystal
import anri.geom
import anri.maths.rotation
from anri.diffract.factors import polarisation
from anri.fwd.render import (
    _centroid,
    _compact,
    _free_memory,
    _merge,
    _merge_host,
    _valid_from_shards,
    add_absorption,
    check_render,
    grain_entries,
    guess_batch_size,
    make_row,
    render_peaks,
    render_row,
    row_peaks,
    select_peaks,
)
from anri.fwd.scan import get_centroid_scan
from anri.geom.beam import beam_weight
from anri.geom.gonio import scan_to_lab
from anri.geom.paths import attenuation_map
from tests.gonio import nscope_frame, nscope_pars

jax.config.update("jax_enable_x64", True)

# Peaks per render call. render_row pads a call to at least 1024 peaks per device so that real scans compile few
# shapes; these tests render a few hundred peaks per row, so a small batch renders them without that padding.
BATCH = 256
EPS = float(np.finfo(np.float64).eps)


def _single_peak_setup():
    """A 10 x 10 undeformed Fe grain, Eiger 4M at 150 mm, 43 keV, and one hkl well away from eta = 0, 180."""
    pars = {
        "y_center": 1049.9, "y_size": 75.0, "tilt_y": -2e-3,
        "z_center": 1116.5, "z_size": 75.0, "tilt_z": 3e-3, "tilt_x": 1e-3,
        "distance": 150e3, "o11": -1.0, "o12": 0.0, "o21": 0.0, "o22": -1.0,
        "wavelength": 12.398419843320026 / 43.0, "wedge": 0.0, "chi": 0.0,
    }  # fmt: skip
    det_shape = (2162, 2068)
    det_trans, shift, xshift = anri.geom.detector.detector_transforms(
        *(pars[k] for k in ("y_center", "y_size", "tilt_y", "z_center", "z_size", "tilt_z", "tilt_x", "distance")),
        *(pars[k] for k in ("o11", "o12", "o21", "o22")),
    )
    s_step_lab, f_step_lab, det_origin_lab = anri.geom.detector.detector_basis_vectors_lab(det_trans, shift, xshift)
    voxel = 1.0
    geom = {
        "wavelength": pars["wavelength"], "k_in_lab": jnp.array([1.0, 0.0, 0.0]),
        "y0": 0.0, "frame": nscope_frame(),
        "s_step_lab": s_step_lab, "f_step_lab": f_step_lab, "det_origin_lab": det_origin_lab,
        # broad enough that spots cover a few pixels and frames, so moments are unbiased
        "sig_wavelength": pars["wavelength"] * 1e-3, "sig_ky": 1e-3, "sig_kz": 1e-3,
        "sig_beam": 0.5, "width_beam": 0.0, "sig_beam_v": 0.0, "width_beam_v": 0.0, "voxel_3d": False,
        "voxel_size": voxel, "pol_factor": 1.0, "sig_psf": 0.0,
    }  # fmt: skip

    U = np.asarray(anri.maths.rotation.rot_z(25.0) @ anri.maths.rotation.rot_x(35.0) @ anri.maths.rotation.rot_y(10.0))
    B = np.asarray(anri.crystal.lattice.lpars_to_B(jnp.array([2.8694, 2.8694, 2.8694, 90.0, 90.0, 90.0])))
    ubi = np.linalg.inv(U @ B)
    i, j = np.mgrid[0:10, 0:10]
    pos = np.stack([(i.ravel() - 4.5) * voxel, (j.ravel() - 4.5) * voxel, np.zeros(100)], 1)
    entries = {"ubi": np.repeat(ubi[None], 100, 0), "pos": pos, "density": np.ones(100)}

    # first {110} reflection, etasign +1, that lands well inside the detector with |sin(eta)| > 0.5
    centroid_fn = jax.vmap(get_centroid_scan, in_axes=(None, None, 0) + (None,) * 9)
    hkls = np.array([h for h in np.ndindex(3, 3, 3) if sorted(np.abs(np.array(h) - 1)) == [0, 1, 1]]) - 1
    args = (1.0, geom["wavelength"], geom["k_in_lab"], 0.0, 0.0, nscope_frame(0.0, 0.0, 0.0), s_step_lab, f_step_lab,
            det_origin_lab)  # fmt: skip
    cen, valid = centroid_fn(ubi, jnp.zeros(3), jnp.asarray(hkls, float), *args)
    xyz = jax.vmap(anri.geom.detector.det_to_lab, in_axes=(0, 0, None, None, None))(
        cen[:, 0], cen[:, 1], det_trans, shift, xshift
    )
    eta = np.degrees(np.arctan2(-xyz[:, 1], xyz[:, 2]))
    ok = (
        np.asarray(valid)
        & (np.abs(np.sin(np.radians(eta))) > 0.5)
        & (cen[:, 0] > 50) & (cen[:, 0] < det_shape[0] - 50)
        & (cen[:, 1] > 50) & (cen[:, 1] < det_shape[1] - 50)
    )  # fmt: skip
    k = int(np.flatnonzero(ok)[0])
    return pars, det_shape, geom, entries, hkls[k].astype(float), float(cen[k, 2])


class TestSinglePeak(unittest.TestCase):
    def test_id11_labelling(self):
        """Render one reflection from a small grain, row by row across it; ImageD11's sparse labelling and moments
        recover the centroid of the voxels' spots times the beam's weight, integrated over omega exactly
        (_spot_times_beam). And ImageD11's own geometry takes each voxel's spot, from its own origin, to its hkl."""
        from ImageD11 import cImageD11, sparseframe, transform

        pars, det_shape, geom, entries, hkl, omega_c = _single_peak_setup()
        ostep = 0.05
        omega = (np.floor(omega_c / ostep) + np.arange(-40, 41)) * ostep + 0.5 * ostep
        nf = det_shape[1]
        ubi = entries["ubi"][0]
        eps32 = float(np.finfo(np.float32).eps)

        # check the moment column naming on a toy frame: one pixel at row 3, col 7
        toy = sparseframe.sparse_frame([3], [7], (10, 10))
        toy.set_pixels("intensity", np.array([2.0], np.float32))
        sparseframe.sparse_connected_pixels(toy, threshold=0, label_name="cp")
        m = sparseframe.sparse_moments(toy, "intensity", "cp")[0]
        self.assertEqual((m[cImageD11.s2D_sI] / m[cImageD11.s2D_I], m[cImageD11.s2D_fI] / m[cImageD11.s2D_I]), (3, 7))

        n_rows_checked = 0
        for dty in np.arange(-7.0, 8.0):
            row = make_row(omega, np.full_like(omega, dty))
            frame, pixel, value, stats = render_row(  # +-7 sd: a window holding all but ~1e-11 of the peak
                entries, hkl[None], np.ones(1), geom, row, det_shape, window=(17, 29, 29), min_value=0.0, batch=BATCH
            )
            if stats["n_peaks"] == 0:
                continue
            expected = _spot_times_beam(entries, hkl, geom, dty)

            # ImageD11: connected pixels and moments per frame (float32 values), then merge frames by intensity
            sumI = srI = sfI = soI = 0.0
            for f in np.unique(frame):
                sel = frame == f
                spf = sparseframe.sparse_frame(pixel[sel] // nf, pixel[sel] % nf, det_shape)
                spf.set_pixels("intensity", value[sel].astype(np.float32))
                n = sparseframe.sparse_connected_pixels(spf, threshold=0, label_name="cp")
                self.assertEqual(n, 1)
                m = sparseframe.sparse_moments(spf, "intensity", "cp")[0]
                sumI += m[cImageD11.s2D_I]
                srI += m[cImageD11.s2D_sI]
                sfI += m[cImageD11.s2D_fI]
                soI += m[cImageD11.s2D_I] * omega[f]
            measured = np.array([srI, sfI, soI]) / sumI
            # the per-frame weights' error (theory page, intensity, int-frame-weight: measured below 2e-7 px and
            # 1e-8 degrees), and the values' float32 rounding (eps32 / 2 each), which moves a mean by at most
            # eps32 / 2 times the largest distance from it
            x = np.stack([pixel // nf, pixel % nf, omega[frame]], 1).astype(float)
            reach = np.abs(x - measured).max(0)
            np.testing.assert_array_less(np.abs(measured - expected), np.array([2e-7, 2e-7, 1e-8]) + eps32 / 2 * reach)
            n_rows_checked += 1
        self.assertGreater(n_rows_checked, 10)

        # ImageD11's geometry: each voxel's spot, less its own diffraction origin, gives g, and UBI . g its hkl
        g = jax.tree.map(jnp.asarray, geom)
        pos = jnp.asarray(entries["pos"])
        for dty in (0.0, -5.0):
            c = np.asarray(jax.vmap(_centroid, in_axes=(None, 0) + (None,) * 7)(
                jnp.asarray(ubi), pos, jnp.asarray(hkl), 1.0, g["wavelength"], 0.0, 0.0, dty, g)[0])  # fmt: skip
            lab = jax.vmap(scan_to_lab, in_axes=(0, None, 0, None))(pos, nscope_frame(0.0, 0.0, g["y0"]),
                                                                    jnp.asarray(c[:, 2]), dty)  # fmt: skip
            xyz = transform.compute_xyz_lab(np.array([c[:, 0], c[:, 1]]), **pars) - np.asarray(lab).T
            tth, eta = transform.compute_tth_eta_from_xyz(xyz, c[:, 2])
            gv = transform.compute_g_vectors(tth, eta, c[:, 2], pars["wavelength"])
            # positions of up to the distance (1.5e5 um) rounded and turned into angles: tens of ulps of g, times UBI
            np.testing.assert_allclose(ubi @ gv, np.repeat(hkl[:, None], len(pos), 1), rtol=0,
                                       atol=64 * EPS * np.abs(ubi).sum(1).max() * np.abs(gv).max())  # fmt: skip


@jax.jit
def _spot_times_beam_jax(ubi: jax.Array, pos: jax.Array, h: jax.Array, g: dict, dty: jax.Array) -> tuple:
    """_spot_times_beam's JAX part, compiled once: the voxels' centroids and spot covariances, and the beam's weight
    along each one's path at 4001 omegas over +-9 sd."""
    from anri.fwd.render import _peak_cov

    c = jax.vmap(_centroid, in_axes=(None, 0) + (None,) * 7)(ubi, pos, h, 1.0, g["wavelength"], 0.0, 0.0, dty, g)[0]
    cov = jax.vmap(_peak_cov, in_axes=(None, 0, None, None, None, None))(ubi, pos, h, 1.0, dty, g)
    t = jnp.linspace(-9.0, 9.0, 4001)
    o = c[:, 2:3] + t * jnp.sqrt(cov[:, 2:3])  # [V, T]
    frame = nscope_frame(0.0, 0.0, g["y0"])
    lab = jax.vmap(jax.vmap(scan_to_lab, in_axes=(None, None, 0, None)), in_axes=(0, None, 0, None))(pos, frame, o, dty)
    w = jax.vmap(jax.vmap(beam_weight, in_axes=(0, 0, None)), in_axes=(0, 0, None))(lab, o, g)
    return c, cov, o, w, t


def _spot_times_beam(entries: dict, hkl: np.ndarray, geom: dict, dty: float) -> np.ndarray:
    """The (slow, fast, omega) centroid of a map's peak in one row, exactly: each voxel's Gaussian spot times the
    beam's weight at each omega along its path, integrated over omega (trapezoid, 4001 points over +-9 sd: the
    integrand is smooth, so the rule's error is far below rounding). Slow and fast follow omega by the spot's regression.
    """
    c, cov, o, w, t = _spot_times_beam_jax(jnp.asarray(entries["ubi"][0]), jnp.asarray(entries["pos"]),
                                           jnp.asarray(hkl), jax.tree.map(jnp.asarray, geom), jnp.asarray(dty))  # fmt: skip
    n = np.asarray(jnp.exp(-0.5 * t**2) * w)
    o = np.asarray(o)

    def integral(y: np.ndarray) -> np.ndarray:
        return (0.5 * (y[:, 1:] + y[:, :-1]) * np.diff(o, axis=1)).sum(1)

    weight = integral(n)
    lit = weight > 0
    d = integral(n * o)[lit] / weight[lit] - np.asarray(c)[lit, 2]  # each voxel's omega mean moves by d
    cov = np.asarray(cov)[lit]
    mean = np.asarray(c)[lit] + np.stack([cov[:, 4] / cov[:, 2], cov[:, 5] / cov[:, 2], np.ones(lit.sum())], 1) * d[:, None]
    return (weight[lit, None] * mean).sum(0) / weight[lit].sum()


class TestPointSpreadMixture(unittest.TestCase):
    """geom "psf_mix": a point spread that is a mixture of Gaussians, rendered one component at a time."""

    def _render(self, geom_extra):
        _, det_shape, geom, entries, hkl, omega_c = _single_peak_setup()
        omega = (np.floor(omega_c / 0.05) + np.arange(-10, 11)) * 0.05 + 0.025
        row = make_row(omega, np.zeros_like(omega))
        frame, pixel, value, stats = render_row(entries, hkl[None], np.ones(1), {**geom, **geom_extra}, row, det_shape,
                                                window=(5, 11, 11), min_value=0.0, batch=BATCH)  # fmt: skip
        return dict(zip(zip(frame.tolist(), pixel.tolist()), value.tolist())), stats

    def test_one_component_is_sig_psf(self):
        a, sa = self._render({"sig_psf": 0.7})
        b, sb = self._render({"psf_mix": ((1.0, 0.7),)})
        self.assertEqual(a.keys(), b.keys())
        # one component is the same arithmetic as sig_psf: to rounding
        np.testing.assert_allclose([b[k] for k in a], [a[k] for k in a], rtol=16 * EPS)
        np.testing.assert_allclose(sb["captured"], sa["captured"], rtol=16 * EPS)

    def test_mixture_is_weighted_sum(self):
        core, s1 = self._render({"sig_psf": 0.3})
        wing, s2 = self._render({"sig_psf": 1.3})
        mix, sm = self._render({"psf_mix": ((0.7, 0.3), (0.3, 1.3))})
        keys = set(core) | set(wing)
        self.assertEqual(set(mix), keys)
        want = np.array([0.7 * core.get(k, 0.0) + 0.3 * wing.get(k, 0.0) for k in sorted(keys)])
        # the mixture renders each component and sums them with their shares: a few ulps of the largest value
        np.testing.assert_allclose([mix[k] for k in sorted(keys)], want, rtol=0, atol=16 * EPS * np.abs(want).max())
        np.testing.assert_allclose(sm["captured"], 0.7 * s1["captured"] + 0.3 * s2["captured"], rtol=16 * EPS)
        # the light beyond each face: the components' by their shares (one window); each face's decay the largest
        np.testing.assert_allclose(sm["face_light"], 0.7 * s1["face_light"] + 0.3 * s2["face_light"], rtol=16 * EPS)
        np.testing.assert_array_equal(sm["face_decay"], np.maximum(s1["face_decay"], s2["face_decay"]))

    def test_faces_complete_the_window(self):
        """captured + face_light = in_range, for one Gaussian, a mixed point spread and a thick sensor's slices."""
        for extra in ({"sig_psf": 1.3}, {"psf_mix": ((0.7, 0.3), (0.3, 1.3))}, {"sensor": (1 / 400.0, 750.0)}):
            _, st = self._render(extra)
            self.assertEqual(st["face_light"].shape, (st["n_peaks"], 6))
            self.assertGreater(st["face_light"][:, 2:].min(), 0.0)  # the 11 x 11 window leaves a tail on every side
            # the window and its six faces partition the scan's light (ps-face-sum): sums of 7 masses <= 1, to rounding
            np.testing.assert_allclose(st["captured"] + st["face_light"].sum(1), st["in_range"], rtol=0, atol=16 * EPS)
            self.assertTrue(np.all((st["face_decay"] >= 0) & (st["face_decay"] < 1)))

    def test_fractions_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            self._render({"psf_mix": ((0.7, 0.3), (0.2, 1.3))})


class TestSpatialDistortion(unittest.TestCase):
    """geom "spatial": peaks rendered on the raw pixels of a distorted detector, through the inverse distortion."""

    def _render(self, geom_extra, spatial=None, psf=0.7):
        _, det_shape, geom, entries, hkl, omega_c = _single_peak_setup()
        one = {"ubi": entries["ubi"][:1], "pos": np.zeros((1, 3)), "density": np.ones(1)}
        omega = (np.floor(omega_c / 0.05) + np.arange(-10, 11)) * 0.05 + 0.025
        row = make_row(omega, np.zeros_like(omega))
        g = {**geom, "sig_psf": psf, **geom_extra}
        if spatial is not None:
            g["spatial"] = spatial
        frame, pixel, value, _ = render_row(one, hkl[None], np.ones(1), g, row, det_shape, window=(5, 15, 15),
                                            min_value=0.0, batch=BATCH)  # fmt: skip
        return geom, det_shape, frame, pixel, value

    def test_constant_shift_is_a_moved_detector(self):
        """A constant (dx, dy) renders exactly as the undistorted detector moved by dy s_step + dx f_step."""
        dx, dy = 0.31, -0.27
        for extra in ({}, {"sensor": (1.0 / 300.0, 750.0)}):
            geom, _, f1, p1, v1 = self._render(extra, (np.full((2162, 2068), dx), np.full((2162, 2068), dy)))
            moved = {"det_origin_lab": geom["det_origin_lab"] + dy * geom["s_step_lab"] + dx * geom["f_step_lab"]}
            _, _, f0, p0, v0 = self._render({**extra, **moved})
            np.testing.assert_array_equal(f1, f0)
            np.testing.assert_array_equal(p1, p0)
            # the two place the peak through different sums of lab vectors, each rounding a position of up to
            # 2162 pixels by ~eps: a shift dx moves a Gaussian's value by sqrt(2 |ln v|) dx / sd, and the
            # point spread (0.7 px) is the smallest sd
            tol = 16 * EPS * 2162 * np.sqrt(2 * (1 + np.abs(np.log(v0 / v0.max())))) / 0.7 * v0
            self.assertTrue(np.all(np.abs(v1 - v0) <= tol))


class TestOrientationSpread(unittest.TestCase):
    """An entry's "sig_rot" (intrinsic orientation spread) against a cloud of explicitly rotated sub-entries."""

    @staticmethod
    def _moments(frame, pixel, value, omega, nf):
        x = np.stack([omega[frame], pixel // nf, pixel % nf], 1).astype(float)  # (omega, slow, fast)
        w = value / value.sum()
        mean = w @ x
        d = x - mean
        return mean, (d * w[:, None]).T @ d

    def test_off_axis_rows(self):
        """Off the rotation axis, the spread's parts diffract at different omegas, where the voxel sits at different
        places across the beam: each dty row's light against the profile times the beam's weight along the path,
        integrated exactly (a 1 um voxel 50 um off the axis, a 0.1 um sd beam, a 0.25 degree spread), within the
        measured bound (theory page, intensity, int-frame-weight), also in rows lit only by the profile's tail. (With
        the fold expanded about the profile's centre, and its residual clipped at e^30, the outermost rows were 30% to
        100% too dark.)"""
        _, det_shape, geom, entries, hkl, omega_c = _single_peak_setup()
        geom = {**geom, "sig_beam": 0.1}
        r, sig, step = 50.0, np.radians(0.25), 0.05
        om = (np.floor(omega_c / step) + np.arange(-30, 31)) * step + step / 2
        ent = {"ubi": entries["ubi"][:1], "pos": np.array([[r, 0.0, 0.0]]), "density": np.ones(1),
               "sig_rot": np.array([sig])}  # fmt: skip
        y_c = -r * np.sin(np.radians(omega_c))
        win = (len(om), 21, 21)  # the spread widens the spot: a window that holds it

        def light(dty, g):
            _, _, v, st = render_row(ent, hkl[None], np.ones(1), g, make_row(om, np.full_like(om, dty)), det_shape,
                                     window=win, min_value=0.0, batch=BATCH)  # fmt: skip
            return v.sum(), st["captured"][0]

        flat = {**geom, "sig_beam": 1e4}  # the amplitude, from a beam flat over the peak
        total, cap = light(y_c, flat)
        lab = scan_to_lab(jnp.asarray(ent["pos"][0]), nscope_frame(0.0, 0.0, 0.0), omega_c, y_c)
        amp = total / (float(beam_weight(lab, omega_c, jax.tree.map(jnp.asarray, flat))) * cap)
        dtys = np.round(y_c / 0.25) * 0.25 + np.arange(-6, 7) * 0.25
        got = np.array([light(y, geom)[0] for y in dtys]) / amp
        want = np.array([_frame_light(ent, hkl, geom, om, step, y, 0.0, omega_c).sum() for y in dtys])
        self.assertLess(want.min() / want.max(), 1e-4)  # the outermost rows see only the profile's tail
        np.testing.assert_allclose(got, want, rtol=1e-3)

    def test_isotropic_is_its_covariance(self):
        """sig_rot = sigma per component and sig_rot = sigma^2 I as a [3, 3] covariance render the same pixels."""
        _, det_shape, geom, entries, hkl, omega_c = _single_peak_setup()
        omega = (np.floor(omega_c / 0.04) + np.arange(-15, 16)) * 0.04 + 0.02
        row = make_row(omega, np.zeros_like(omega))
        base = {"ubi": entries["ubi"][:1], "pos": np.zeros((1, 3)), "density": np.ones(1)}
        sig = 2e-3
        a, b = (render_row({**base, "sig_rot": s}, hkl[None], np.ones(1), geom, row, det_shape, window=(31, 17, 17),
                           min_value=0.0, batch=BATCH) for s in (np.array([sig]), (sig**2 * np.eye(3))[None]))  # fmt: skip
        for x, y in zip(a[:2], b[:2]):
            np.testing.assert_array_equal(x, y)
        # the covariances differ by their rounding, and each cell's mass is right to 1e3 ulps of its peak's light
        # (tests/theory/test_peak_shape.py::test_window_cells_code): the two differ by at most twice that
        light = b[3]["captured"].sum()
        np.testing.assert_allclose(a[2], b[2], rtol=0, atol=2e3 * EPS * b[2].sum() / light)

    def test_absent_equals_zero(self):
        """No "sig_rot" and sig_rot = 0 render the same pixels."""
        _, det_shape, geom, entries, hkl, omega_c = _single_peak_setup()
        omega = (np.floor(omega_c / 0.05) + np.arange(-5, 6)) * 0.05 + 0.025
        row = make_row(omega, np.zeros_like(omega))
        base = {"ubi": entries["ubi"][:1], "pos": np.zeros((1, 3)), "density": np.ones(1)}
        a = render_row(base, hkl[None], np.ones(1), geom, row, det_shape, window=(5, 7, 7), min_value=0.0, batch=BATCH)
        b = render_row({**base, "sig_rot": np.zeros(1)}, hkl[None], np.ones(1), geom, row, det_shape, window=(5, 7, 7),
                       min_value=0.0, batch=BATCH)  # fmt: skip
        for x, y in zip(a[:3], b[:3]):  # a zero spread adds exact zeros to the covariance
            np.testing.assert_array_equal(x, y)


class TestBeamWithinFrame(unittest.TestCase):
    """An off-axis voxel moves across the beam while it diffracts. Each 0.1 degree frame's intensity against the spot's
    omega profile times the beam's weight along the scan's path, integrated over the frame exactly: within the per-frame
    weight's measured error for a weight that is not log-quadratic (a 0.25 um voxel in a 0.1 um sd beam; theory page,
    intensity, int-frame-weight), in rows at the beam's centre and edge."""

    def _check(self, rate: float, offsets: tuple, frame_tol: float, total_tol: float):
        _, det_shape, geom, entries, hkl, omega_c = _single_peak_setup()
        geom = {**geom, "sig_beam": 0.1, "voxel_size": 0.25, "sig_ky": 1e-4, "sig_kz": 1e-4,
                "sig_wavelength": geom["wavelength"] * 1e-4}  # fmt: skip
        r, sig = 50.0, np.radians(0.03)
        ent = {"ubi": entries["ubi"][:1], "pos": np.array([[r, 0.0, 0.0]]), "density": np.ones(1),
               "sig_rot": np.array([sig])}  # fmt: skip
        y_c = -r * np.sin(np.radians(omega_c))
        om = (np.floor(omega_c / 0.1) + np.arange(-6, 7)) * 0.1 + 0.05
        win = (len(om), 15, 15)

        def frames(dty, g):
            fr, _, v, st = render_row(ent, hkl[None], np.ones(1), g, make_row(om, dty), det_shape, window=win,
                                      min_value=0.0, batch=BATCH)  # fmt: skip
            return np.bincount(fr, v, minlength=len(om)), st["captured"][0]

        # the peak's amplitude, from a beam flat over the peak: its weight is the same in every frame
        flat = {**geom, "sig_beam": 1e4}
        light, cap = frames(np.full_like(om, y_c), flat)
        lab = scan_to_lab(jnp.asarray(ent["pos"][0]), nscope_frame(0.0, 0.0, 0.0), omega_c, y_c)
        amp = light.sum() / (float(beam_weight(lab, omega_c, jax.tree.map(jnp.asarray, flat))) * cap)
        for off in offsets:
            dty = y_c + off + rate * (om - omega_c)  # each frame's reading, at its centre; rate in um per degree
            got = frames(dty, geom)[0] / amp
            want = _frame_light(ent, hkl, geom, om, 0.1, y_c + off, rate, omega_c)
            np.testing.assert_array_less(np.abs(got - want), frame_tol * want.max(), err_msg=f"dty offset {off}")
            self.assertLess(abs(got.sum() / want.sum() - 1), total_tol, msg=f"dty offset {off}")

    def test_stepped(self):
        """dty fixed in each row. (Weighting each frame by the beam at its mean omega, without the fold, gave 0.7% at
        the centre and 4.6% at 3 beam sd, against fine frames.)"""
        self._check(0.0, (0.0, 0.15, 0.3), 4e-4, 2e-4)

    def test_fly_scan(self):
        """dty moving during the rotation, one beam sd per frame, each frame with one dty reading (its centre): the
        beam taken along the path within each frame. (With each frame's one reading it was 6% at the centre and 20%
        at 1.5 sd, against fine frames.)"""
        self._check(1.0, (0.0, 0.15, 0.3), 5e-3, 4e-3)


def _frame_light(ent: dict, hkl: np.ndarray, geom: dict, om: np.ndarray, step: float, y0: float, rate: float,
                 omega_c: float) -> np.ndarray:  # fmt: skip
    """Each frame's share of one entry's peak, exactly: its Gaussian omega profile times the beam's weight at the
    voxel's place along the scan's path (dty = y0 + rate (omega - omega_c)), integrated over the frame (trapezoid, 801
    points: smooth, far below the bounds tested)."""
    t = np.asarray(om)[:, None] + np.linspace(-step / 2, step / 2, 801)
    p, w = _profile_beam(jnp.asarray(ent["ubi"][0]), jnp.asarray(ent["pos"][0]), jnp.asarray(hkl),
                         jax.tree.map(jnp.asarray, geom), jnp.asarray(ent["sig_rot"][0]), jnp.asarray(t),
                         jnp.asarray(y0 + rate * (t - omega_c)))  # fmt: skip
    n = np.asarray(p * w)
    return (0.5 * (n[:, 1:] + n[:, :-1]) * np.diff(t, axis=1)).sum(1)


@jax.jit
def _profile_beam(ubi: jax.Array, pos: jax.Array, h: jax.Array, g: dict, sig: jax.Array, t: jax.Array,
                  dty: jax.Array) -> tuple:  # fmt: skip
    """_frame_light's JAX part, compiled once: the peak's omega profile (density) and the beam's weight at omegas t."""
    from anri.fwd.render import _peak_cov

    c = _centroid(ubi, pos, h, 1.0, g["wavelength"], 0.0, 0.0, dty.mean(), g)[0]
    sd = jnp.sqrt(_peak_cov(ubi, pos, h, 1.0, dty.mean(), g, sig)[2])
    lab = jax.vmap(scan_to_lab, in_axes=(None, None, 0, 0))(pos, nscope_frame(0.0, 0.0, 0.0), t.ravel(), dty.ravel())
    w = jax.vmap(beam_weight, in_axes=(0, 0, None))(lab, t.ravel(), g).reshape(t.shape)
    return jnp.exp(-0.5 * ((t - c[2]) / sd) ** 2) / (sd * jnp.sqrt(2 * jnp.pi)), w


class TestBeamFold(unittest.TestCase):
    def test_kink_and_float32(self):
        """At omega = 0 and 180 deg a square voxel lines up with the beam (a kink in its weight): the fold stays finite
        and its weight positive; in float32, far from the beam, it gives no NaN or infinity."""
        from anri.fwd.render import _beam_fold

        _, _, geom, _, _, _ = _single_peak_setup()
        geom = {**geom, "sig_beam": 0.1, "voxel_size": 0.25}
        pos = jnp.array([30.0, 0.0, 0.0])
        for om, dty in ((180.0, 0.3), (0.0, -0.3), (180.0, 2.0)):
            row = make_row(np.array([om - 0.1, om, om + 0.1]), np.full(3, dty))
            shape = (0.3, 0.3, (0.01) ** 2, 0.0, 0.0, 0.0)
            for dtype in (jnp.float64, jnp.float32):
                g = jax.tree.map(lambda v, dt=dtype: jnp.asarray(v, dt) if isinstance(v, (float, jax.Array, np.ndarray)) else v,
                                 geom)  # fmt: skip
                mu_b, shape_b, w, _ = _beam_fold(pos.astype(dtype), jnp.array([500.0, 600.0, om], dtype),
                                                 tuple(jnp.asarray(x, dtype) for x in shape), row, g)  # fmt: skip
                finite = all(bool(jnp.all(jnp.isfinite(x))) for x in (w, mu_b, *shape_b))
                self.assertTrue(finite and float(w) >= 0 and float(shape_b[2]) > 0, msg=f"{om} {dty} {dtype}")


class TestAbsorption(unittest.TestCase):
    @staticmethod
    def _disc(r, step, mu):
        """Entries filling a disc of radius r, one per voxel, and the index of the one at its centre."""
        n = 2 * int(r / step) + 3
        pos = np.asarray(anri.geom.scan.recon_positions(n, step))
        pos = pos[np.hypot(pos[:, 0], pos[:, 1]) <= r]
        return pos, int(np.flatnonzero(np.all(pos == 0, 1))[0])

    @staticmethod
    def _axis_depth(m, step, ri, rj, sign):
        """edge_distances along +x (sign 1) or -x (-1) from voxel (ri, rj): its grid lies on the map's, so the depth is
        the map's sum from the voxel to the edge, the voxel itself counted half (float64)."""
        line = m[ri::sign, rj].astype(np.float64)
        return step * (line.sum() - 0.5 * line[0])

    @staticmethod
    def _tol(m, depth):
        """float32: a sum of n terms, and float32(pi) off pi by under eps32, which moves the -x grid across by up
        to h eps32 voxels (h its half-size), mixing in the next row's (bilinear)."""
        n = m.shape[0]
        h = int(np.ceil(n * 0.7072)) + 2
        return {"rtol": 0, "atol": (n + 2 * h) * float(np.finfo(np.float32).eps) * depth}

    def test_phases_and_layers(self):
        """From the map's own entries: each phase's mu where it is, and each layer of a 3D map its own slice."""
        r, step, mu1, mu2 = 40.0, 2.0, 1e-3, 4e-3
        pos, c = self._disc(r, step, 1.0)
        left = pos[:, 0] < 0
        ents = [{"ubi": np.zeros((int(m.sum()), 3, 3)), "pos": pos[m], "density": np.ones(int(m.sum()))}
                for m in (left, ~left)]  # fmt: skip
        out = add_absorption([(e, None, None) for e in ents], step, mu=[mu1, mu2], n_phi=4)
        d = out[1][0]["optical_depth"][np.flatnonzero(np.all(pos[~left] == 0, 1))[0]]  # the centre is in phase 2
        m = attenuation_map(pos, np.where(left, mu1, mu2), np.ones(len(pos)), step)
        c0 = m.shape[0] // 2
        self.assertEqual(m[c0, c0], np.float32(mu2))
        np.testing.assert_allclose(d[0], self._axis_depth(m, step, c0, c0, 1), **self._tol(m, mu2 * r))  # phase 2
        np.testing.assert_allclose(d[2], self._axis_depth(m, step, c0, c0, -1), **self._tol(m, mu1 * r))  # 1, after 2
        # a second layer, a smaller disc: its centre sees its own slice
        small, cs = self._disc(r / 2, step, 1.0)
        both = np.concatenate([pos, small + [0, 0, step]])
        e = {"ubi": np.zeros((len(both), 3, 3)), "pos": both, "density": np.ones(len(both))}
        d = add_absorption([(e, None, None)], step, mu=mu1, n_phi=4)[0][0]["optical_depth"]
        n = m.shape[0]  # one grid for every layer, the whole map's
        for p, i, want in ((pos, c, mu1 * r), (small, len(pos) + cs, mu1 * r / 2)):
            ml = attenuation_map(p, np.full(len(p), mu1), np.ones(len(p)), step, n)
            np.testing.assert_allclose(d[i, 0], self._axis_depth(ml, step, c0, c0, 1), **self._tol(ml, want))

    def test_rendered_peak(self):
        """A voxel at the centre of an absorbing disc of optical depth tau in every direction (its depth to the edge,
        add_absorption's from a map: test_phases_and_layers): its peak is the unabsorbed one times
        exp(-tau (1 + 1 / cos(elevation of the diffracted ray))) in every frame, as the rotation about the vertical
        axis keeps that elevation."""
        from anri.fwd.peak import hkl_to_k_omega

        _, det_shape, geom, entries, hkl, omega_c = _single_peak_setup()
        tau = np.float32(0.3)
        omega = (np.floor(omega_c / 0.05) + np.arange(-5, 6)) * 0.05 + 0.025
        row = make_row(omega, np.zeros_like(omega))
        base = {"ubi": entries["ubi"][:1], "pos": np.zeros((1, 3)), "density": np.ones(1)}
        absorbed = {**base, "optical_depth": np.full((1, 360), tau, np.float32)}
        kw = {"window": (5, 7, 7), "min_value": 0.0, "batch": BATCH}
        a = render_row(base, hkl[None], np.ones(1), geom, row, det_shape, **kw)
        b = render_row(absorbed, hkl[None], np.ones(1), geom, row, det_shape, **kw)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        _, k_out, _, _ = hkl_to_k_omega(jnp.asarray(base["ubi"][0]), jnp.asarray(hkl), 1.0, geom["wavelength"],
                                        geom["k_in_lab"], 0.0, 0.0, nscope_frame(0.0, 0.0, 0.0))  # fmt: skip
        k_out = np.asarray(k_out) / np.linalg.norm(k_out)
        exponent = float(tau) * (1 + 1 / np.hypot(k_out[0], k_out[1]))
        # float32 paths and exponential: a few ulps (eps32) of the exponent, and of the result
        np.testing.assert_allclose(b[2] / a[2], np.exp(-exponent), rtol=8 * np.finfo(np.float32).eps * (1 + exponent))

    def test_needs_one_source(self):
        with self.assertRaises(ValueError):
            add_absorption([], 1.0)


class TestExtinction(unittest.TestCase):
    def test_rendered_peak(self):
        """With entries' "extinction", a peak is the unextinguished one times polarisation_extinction / polarisation
        at its wave-vectors, in the same pixels."""
        from anri.diffract.factors import polarisation_extinction
        from anri.fwd.peak import hkl_to_k_omega

        _, det_shape, geom, entries, hkl, omega_c = _single_peak_setup()
        omega = (np.floor(omega_c / 0.05) + np.arange(-5, 6)) * 0.05 + 0.025
        row = make_row(omega, np.zeros_like(omega))
        base = {"ubi": entries["ubi"][:1], "pos": np.zeros((1, 3)), "density": np.ones(1)}
        ext = {**base, "extinction": (np.array([0.8]), np.array([1.5]), True)}
        kw = {"window": (5, 7, 7), "min_value": 0.0, "batch": BATCH}
        a = render_row(base, hkl[None], np.ones(1), geom, row, det_shape, **kw)
        b = render_row(ext, hkl[None], np.ones(1), geom, row, det_shape, **kw)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        k_in, k_out, _, _ = hkl_to_k_omega(jnp.asarray(base["ubi"][0]), jnp.asarray(hkl), 1.0, geom["wavelength"],
                                           geom["k_in_lab"], 0.0, 0.0, nscope_frame(0.0, 0.0, 0.0))  # fmt: skip
        p = float(polarisation(k_in, k_out, geom["pol_factor"]))
        q = float(polarisation_extinction(k_in, k_out, geom["pol_factor"], 0.8, 1.5, True))
        # the same pixels times one factor: the ratio to rounding (two quotients of the factors)
        np.testing.assert_allclose(b[2] / a[2], q / p, rtol=16 * EPS)


class TestWindowClasses(unittest.TestCase):
    def test_broad_peak_gets_more_frames(self):
        """With max_frames, a peak broad in omega is rendered in a larger window and nothing is lost."""
        _, det_shape, geom, entries, hkl, omega_c = _single_peak_setup()
        one = {"ubi": entries["ubi"][:1], "pos": np.zeros((1, 3)), "density": np.ones(1)}
        omega = (np.floor(omega_c / 0.05) + np.arange(-40, 41)) * 0.05 + 0.025
        row = make_row(omega, np.zeros_like(omega))
        broad = {**geom, "sig_omega": 0.2, "voxel_size": 1e-3}  # 4 frames
        win = (3, 21, 21)  # this peak is a few pixels wide on the detector: wide enough in pixels for all of it
        _, _, value_3, stats_3 = render_row(
            one, hkl[None], np.ones(1), broad, row, det_shape, window=win, min_value=0.0, batch=BATCH
        )
        _, _, value_31, stats_31 = render_row(
            one, hkl[None], np.ones(1), broad, row, det_shape, window=win, min_value=0.0, max_frames=31, batch=BATCH
        )
        self.assertLess(stats_3["captured"].max(), 0.5)
        self.assertGreater(stats_31["captured"].min(), 0.999)
        self.assertEqual(int(stats_31["window_frames"][0]), 31)
        # a point on the axis has the same beam weight in every frame (a square voxel's footprint turns with omega,
        # hence the 1 nm voxel): each render holds the peak's light times its window's captured share, to the sums'
        # rounding
        n = len(value_31)
        np.testing.assert_allclose(value_31.sum() / value_3.sum(), stats_31["captured"][0] / stats_3["captured"][0],
                                   rtol=2 * n * EPS)  # fmt: skip


class TestLargeBatch(unittest.TestCase):
    def test_matches_small_batches(self):
        """A batch of 4096 peaks renders the same as batches of 256.

        jaxlib 0.11's YNNPACK fusions miscompiled render_peaks for large batches (most peaks squeezed into one
        pixel); anri.utils.setup() turns them off, and conftest.py calls it.
        """
        import os

        from ImageD11.sinograms.tensor_map import TensorMap

        from anri.io.imaged11 import entries_from_tensormap, geom_from_pars

        data = os.path.join(os.path.dirname(__file__), "..", "..", "data")
        tmap = TensorMap.from_h5(os.path.join(data, "phantoms", "quartz_flyxdm", "quartz_flyxdm_tmap.h5"))
        entries = {k: jnp.asarray(v[:300]) for k, v in entries_from_tensormap(tmap).items()}
        wl = 0.2845704100778472
        import Dans_Diffraction

        xtl = Dans_Diffraction.Crystal(os.path.join(data, "cif", "SiO2.cif"))
        refl = anri.crystal.structure.reflections(
            anri.crystal.structure.lattice_parameters(xtl), anri.crystal.structure.space_group(xtl), wl, 1.0
        )
        F2 = anri.crystal.structure.structure_factors(xtl, refl["hkl"], wl)
        strong = F2 > 0.01  # as the old rings_table kept them
        hkls = jnp.asarray(refl["hkl"][strong], dtype=float)
        F2 = jnp.asarray(F2[strong], dtype=float)
        pars = {
            "y_center": 1049.9, "y_size": 75.0, "tilt_y": 0.0, "z_center": 1116.5, "z_size": 75.0, "tilt_z": 0.0,
            "tilt_x": 0.0, "distance": 150e3, "o11": -1, "o12": 0, "o21": 0, "o22": -1, "wavelength": wl,
        }  # fmt: skip
        geom = jax.tree.map(
            jnp.asarray, geom_from_pars(*nscope_pars(pars), 0.0, wl * 1e-4, 1e-4, 1e-4, sig_beam=0.5, voxel_size=0.787, sig_psf=0.3)
        )
        omega = np.arange(0.0, 180.0, 0.25) + 0.125
        row = jax.tree.map(jnp.asarray, make_row(omega, np.zeros_like(omega)))
        det_shape, window = (2162, 2068), (3, 7, 7)
        margin = jnp.array([4.0, 4.0, 0.5, 2.787])
        mask = select_peaks(entries["ubi"], entries["pos"], hkls, geom, row, margin, det_shape)
        e, h, b = (x[:4096].astype(np.int32) for x in np.nonzero(np.asarray(mask)))
        self.assertEqual(e.size, 4096)

        args = (entries, hkls, F2, geom, row, window, det_shape)
        big = np.asarray(render_peaks(e, h, b, *args)[2])
        small = np.concatenate([np.asarray(render_peaks(e[i : i + 256], h[i : i + 256], b[i : i + 256], *args)[2])
                                for i in range(0, 4096, 256)])  # fmt: skip
        np.testing.assert_array_equal(big, small)  # the same arithmetic per peak, whatever the batch


class TestGrainMap(unittest.TestCase):
    """A grain map (one UBI per grain) renders as the same map with every voxel given its grain's UBI."""

    def setUp(self):
        # a small DCT-like case: 12^3 cubes of 2 um in three grains, box beam, 1 um pixels 5 mm behind the sample
        rng = np.random.default_rng(1)
        n, step = 12, 2.0
        idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1)
        labels = np.argmin(((idx[..., None, :] - rng.uniform(0, n, (3, 3))) ** 2).sum(-1), -1)
        labels[0, 0, :] = -1  # some empty voxels
        B = np.asarray(anri.crystal.lattice.lpars_to_B(jnp.array([2.8694, 2.8694, 2.8694, 90.0, 90.0, 90.0])))
        U = np.stack([np.asarray(anri.maths.rotation.rot_z(a) @ anri.maths.rotation.rot_x(b))
                      for a, b in ((10, 20), (70, -35), (130, 50))])  # fmt: skip
        self.volume = grain_entries(labels, np.linalg.inv(U @ B), step)
        # the voxels in the volume's order (C order, not sorted by grain), as grain maps were listed before volumes
        ijk = np.argwhere(labels >= 0)
        self.grains = {"pos": self.volume["origin"] + ijk * step, "density": np.ones(len(ijk)),
                       "grain": labels[tuple(ijk.T)].astype(np.int32), "grain_ubi": self.volume["grain_ubi"]}  # fmt: skip
        g = self.grains
        g["sig_rot"] = np.where(g["grain"] == 1, 2e-3, 0.0)  # per entry, as for any map
        self.voxels = {"ubi": g["grain_ubi"][g["grain"]], **{k: g[k] for k in ("pos", "density", "sig_rot")}}
        from anri.io.imaged11 import geom_from_pars

        wl = 12.398419843320026 / 43.0
        pars = {"y_center": 255.5, "y_size": 1.0, "tilt_y": 0.0, "z_center": 255.5, "z_size": 1.0, "tilt_z": 0.0,
                "tilt_x": 0.0, "distance": 1000.0, "o11": -1, "o12": 0, "o21": 0, "o22": -1, "wavelength": wl}  # fmt: skip
        self.geom = geom_from_pars(*nscope_pars(pars), 0.0, wl * 1e-4, 1e-4, 1e-4, sig_beam=0.5, voxel_size=step, sig_psf=1.0,
                                   width_beam=60.0, sig_beam_v=0.5, width_beam_v=60.0, voxel_3d=True)  # fmt: skip
        hkls = np.array(list(np.ndindex(5, 5, 5)), dtype=float) - 2
        self.hkls = hkls[(np.abs(hkls).sum(1) > 0) & (hkls.sum(1) % 2 == 0)]  # bcc
        self.det_shape = (512, 512)
        omega = np.arange(0.0, 30.0, 0.1) + 0.05
        self.row = make_row(omega, np.zeros_like(omega))

    def test_volume(self):
        """The volume, listed on the host (grain_voxels) or the device (to_device), is the grain map's voxels."""
        from anri.fwd.render import grain_volume, grain_voxels, to_device

        v = grain_voxels(self.volume)
        order = np.lexsort((self.grains["pos"][:, 2], self.grains["pos"][:, 1], self.grains["pos"][:, 0],
                            self.grains["grain"]))  # fmt: skip
        np.testing.assert_array_equal(v["grain"], self.grains["grain"][order])  # sorted by grain, C order within
        np.testing.assert_array_equal(v["pos"], self.grains["pos"][order])
        back = grain_volume(v["pos"], v["grain"], v["grain_ubi"], self.volume["step"])
        np.testing.assert_array_equal(back["labels"], self.volume["labels"])
        np.testing.assert_array_equal(back["origin"], self.volume["origin"])
        F2 = np.ones(len(self.hkls))
        dev, _, _ = to_device(self.volume, self.hkls, F2)
        host, _, _ = to_device(self.grains, self.hkls, F2)
        for k in ("pos", "density", "grain", "grain_ubi", "grain_count", "grain_lo", "grain_hi"):
            np.testing.assert_array_equal(np.asarray(dev[k]), np.asarray(host[k]))
        kw = {"window": (3, 7, 7), "max_frames": 7, "batch": BATCH}
        grains = {k: self.grains[k] for k in ("pos", "density", "grain", "grain_ubi")}
        for splat in (False, True):
            a = render_row(grains, self.hkls, F2, self.geom, self.row, self.det_shape, splat=splat, **kw)
            b = render_row(dev, *to_device(self.volume, self.hkls, F2)[1:], self.geom, self.row, self.det_shape,
                           splat=splat, **kw)  # fmt: skip
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])
            np.testing.assert_allclose(b[2], a[2], rtol=np.bincount(grains["grain"]).max() * 7 * 49
                                       * np.finfo(b[2].dtype).eps)  # splat's factored frames: see test_to_device

    def test_positions(self):
        g = self.grains
        self.assertEqual(len(g["pos"]), 12**3 - 12)
        np.testing.assert_allclose(g["pos"].min(0), [-11.0, -11.0, -11.0])
        np.testing.assert_allclose(g["pos"].max(0), [11.0, 11.0, 11.0])
        with self.assertRaises(ValueError):
            render_row({**self.voxels, "grain": g["grain"], "grain_ubi": g["grain_ubi"]}, self.hkls,
                       np.ones(len(self.hkls)), self.geom, self.row, self.det_shape)  # fmt: skip

    def test_same_peaks_and_pixels(self):
        from anri.fwd.render import _as_jax

        F2 = np.ones(len(self.hkls))
        kw = {"window": (3, 7, 7), "max_frames": 7}
        peaks = []
        for ent in (self.grains, self.voxels):
            ej, hk, _, geom, row = _as_jax(ent, self.hkls, F2, self.geom, self.row)
            e, h, b, cls, _ = row_peaks(ej, hk, geom, row, self.det_shape, kw["window"], kw["max_frames"])
            order = np.lexsort((b, h, e))
            peaks.append(np.stack([e, h, b, cls])[:, order])
        self.assertGreater(peaks[0].shape[1], 1000)
        np.testing.assert_array_equal(peaks[0], peaks[1])

        a = render_row(self.grains, self.hkls, F2, self.geom, self.row, self.det_shape, batch=BATCH, **kw)
        b = render_row(self.voxels, self.hkls, F2, self.geom, self.row, self.det_shape, batch=BATCH, **kw)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_allclose(a[2], b[2], rtol=16 * EPS)  # a grain map is the same per-voxel arithmetic

    def test_splat(self):
        """Spots rendered whole (splat) match the per-voxel render: intensity, frame by frame and pixel by pixel."""
        F2 = np.ones(len(self.hkls))
        kw = {"window": (3, 7, 7), "max_frames": 7, "min_value": 0.0, "batch": BATCH}
        a = render_row(self.grains, self.hkls, F2, self.geom, self.row, self.det_shape, **kw)
        b = render_row(self.grains, self.hkls, F2, self.geom, self.row, self.det_shape, splat=True, **kw)
        # splat renders every voxel of each spot's grain (none tested on the host): those off the detector or out of the
        # beam add nothing, so the same pixels from at least as many voxel peaks
        self.assertGreaterEqual(b[3]["n_peaks"], a[3]["n_peaks"])
        self.assertGreater(b[3]["n_spots"], 10)
        self.assertEqual(b[3]["captured"].shape, (b[3]["n_spots"],))  # stats per spot
        npix = self.det_shape[0] * self.det_shape[1]
        size = len(self.row["order"]) * npix
        dense = [np.bincount(o[0].astype(np.int64) * npix + o[1], o[2], minlength=size) for o in (a, b)]
        # splat's shortfall, as measured (theory page, detector, det-splat): the bilinear sharing's variance
        self.assertAlmostEqual(dense[1].sum() / dense[0].sum(), 1.0, delta=8e-4)  # windows of 3.5 sd here
        per_frame = [d.reshape(-1, npix).sum(1) for d in dense]
        np.testing.assert_allclose(per_frame[1], per_frame[0], rtol=0, atol=8e-4 * per_frame[0].max())
        self.assertLess(np.abs(dense[1] - dense[0]).max(), 0.025 * dense[0].max())
        for st in (a[3], b[3]):  # per peak (with splat, per spot, its kernel's): the window and its faces are the scan's
            np.testing.assert_allclose(st["captured"] + st["face_light"].sum(1), st["in_range"], rtol=0, atol=16 * EPS)
        with self.assertRaises(ValueError):  # one kernel per spot: sig_rot must be the same over a grain
            render_row({**self.grains, "sig_rot": np.arange(len(self.grains["pos"])) * 1e-5}, self.hkls, F2,
                       self.geom, self.row, self.det_shape, splat=True)  # fmt: skip
        with self.assertRaises(ValueError):  # a grain map only
            render_row(self.voxels, self.hkls, F2, self.geom, self.row, self.det_shape, splat=True)

    def test_splat_tiles_hold_every_voxel(self):
        """A spot's tile, from its grain's box's corners, holds the centroid of every voxel of the grain."""
        from anri.fwd.render import _as_jax, _centroid, _select_margin, _splat_spots

        ent, hk, _, geom, row = _as_jax(self.grains, self.hkls, np.ones(len(self.hkls)), self.geom, self.row)
        margin = _select_margin((7, 7, 7), row, geom, ent["pos"].dtype)
        sp = _splat_spots(ent, hk, geom, row, margin, self.det_shape)
        self.assertGreater(sp["hkl"].size, 10)
        grain = np.asarray(ent["grain"])
        for s in range(sp["hkl"].size):
            vox = np.flatnonzero(grain == sp["grain"][s])
            cen = jax.vmap(lambda p, s=s: _centroid(ent["grain_ubi"][sp["grain"][s]], p, hk[sp["hkl"][s]],
                                                    1.0 - 2.0 * sp["branch"][s], geom["wavelength"], 0.0, 0.0,
                                                    row["dty_mid"], geom)[0][:2])(ent["pos"][vox])  # fmt: skip
            cen = np.asarray(cen)
            self.assertEqual(len(vox), sp["count"][s])
            self.assertTrue(np.all(cen >= sp["origin"][s] - 1e-3))  # float32 centroids: a thousandth of a pixel
            self.assertTrue(np.all(cen <= sp["origin"][s] + sp["tile"][s] - 1))

    def test_to_device(self):
        """Entries put on the device once, sorted by grain and padded, render the same pixels as the host arrays."""
        from anri.fwd.render import _bucket, to_device

        F2 = np.ones(len(self.hkls))
        self.assertTrue(np.any(np.diff(self.grains["grain"]) < 0))  # the labels are not sorted by grain
        ent, hkls, F2_j = to_device(self.grains, self.hkls, F2)
        n, n_g = len(self.grains["pos"]), len(self.grains["grain_ubi"])
        self.assertTrue(np.all(np.diff(np.asarray(ent["grain"])) >= 0))
        for k in ("pos", "density", "sig_rot"):  # every per-entry array moved with its grain label
            np.testing.assert_array_equal(np.sort(np.asarray(ent[k])[:n], 0), np.sort(self.grains[k], 0))  # moved, not changed
        # padded to buckets: the padding is its own grain after the real ones, NaN UBI, density 0; NaN hkls, |F|^2 0
        self.assertEqual((len(ent["pos"]), len(ent["grain_ubi"]), len(hkls)), (_bucket(n), _bucket(n_g + 1),
                                                                              _bucket(len(self.hkls))))  # fmt: skip
        np.testing.assert_array_equal(np.asarray(ent["grain"])[n:], n_g)
        np.testing.assert_array_equal(np.asarray(ent["density"])[n:], 0.0)
        self.assertTrue(np.isnan(np.asarray(ent["grain_ubi"])[n_g:]).all() and np.isnan(np.asarray(hkls)[len(self.hkls):]).all())
        np.testing.assert_array_equal(np.asarray(F2_j)[len(self.hkls):], 0.0)
        kw = {"window": (3, 7, 7), "max_frames": 7, "batch": BATCH}
        for splat in (False, True):
            a = render_row(self.grains, self.hkls, F2, self.geom, self.row, self.det_shape, splat=splat, **kw)
            b = render_row(ent, hkls, F2_j, self.geom, self.row, self.det_shape, splat=splat, **kw)
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])
            if not splat:
                np.testing.assert_array_equal(a[2], b[2])
                continue
            # these grains sit in the beam's flat top, so on the device (grain boxes known) splat factors each spot's
            # frames out of its voxels (_splat_add): the same sum per pixel, its terms grouped otherwise, so equal to
            # eps x terms: at most a grain's voxels times the kernel's cells
            terms = np.bincount(self.grains["grain"]).max() * kw["max_frames"] * kw["window"][1] * kw["window"][2]
            np.testing.assert_allclose(b[2], a[2], rtol=terms * np.finfo(b[2].dtype).eps, atol=0)
        # a voxel map: padded with NaN UBIs, the same pixels
        ent, hkls, F2_j = to_device(self.voxels, self.hkls, F2)
        self.assertEqual(len(ent["ubi"]), _bucket(len(self.voxels["ubi"])))
        a = render_row(self.voxels, self.hkls, F2, self.geom, self.row, self.det_shape, **kw)
        b = render_row(ent, hkls, F2_j, self.geom, self.row, self.det_shape, **kw)
        for x, y in zip(a[:3], b[:3]):
            np.testing.assert_array_equal(x, y)


class TestCheckRender(unittest.TestCase):
    """Rendered peaks against a Monte Carlo simulation of the beam spreads through the forward model: within the
    linearisation's measured error (theory page, peak_shape, "What is left out") and five standard errors of the
    Monte Carlo's noise (a fraction f of n samples: sqrt(f (1 - f) / n), at most 1 / (2 sqrt(n)))."""

    CELL = 0.0035  # the linearisation's largest misplaced fraction, narrow spots (peak_shape page)
    FACES = 0.006  # across a window's faces, broad spots (peak_shape page)
    N = 200_000

    def setUp(self):
        pars, self.det_shape, self.geom, self.entries, _, _ = _single_peak_setup()
        self.wavelength = pars["wavelength"]
        hkls = np.array(list(np.ndindex(7, 7, 7)), dtype=float) - 3
        self.hkls = hkls[(np.abs(hkls).sum(1) > 0) & (hkls.sum(1) % 2 == 0)]  # bcc
        omega = np.arange(0.0, 180.0, 0.25) + 0.125
        self.row = make_row(omega, np.zeros_like(omega))

    def test_narrow_peaks(self):
        # realistic spreads: peaks much narrower in omega than a frame, so slow and omega are strongly coupled within it
        geom = dict(self.geom, sig_wavelength=self.wavelength * 1e-4, sig_ky=1e-4, sig_kz=1e-4, sig_psf=0.3)
        r = check_render(self.entries, self.hkls, geom, self.row, self.det_shape, n_peaks=24, n_samples=self.N)
        self.assertGreater(len(r["entry"]), 10)
        # holding omega at its frame mean gave a median of 0.011
        self.assertLess(r["max_cell_error"].max(), self.CELL + 5 / (2 * np.sqrt(self.N)))

    def test_tilted_beam(self):
        # a beam turned 10 degrees in the horizontal plane and tilted 3 degrees up
        a, p = np.radians(3.0), np.radians(10.0)
        k = jnp.array([np.cos(a) * np.cos(p), np.cos(a) * np.sin(p), np.sin(a)])
        geom = dict(self.geom, sig_wavelength=self.wavelength * 1e-4, sig_ky=1e-4, sig_kz=1e-4, sig_psf=0.3, k_in_lab=k)
        r = check_render(self.entries, self.hkls, geom, self.row, self.det_shape, n_peaks=24, n_samples=self.N)
        self.assertGreater(len(r["entry"]), 10)
        self.assertLess(r["max_cell_error"].max(), self.CELL + 5 / (2 * np.sqrt(self.N)))

    def test_broad_peaks_captured(self):
        # broad spreads (~2 px, truncated by the window): the fraction inside the window must match
        geom = dict(self.geom, sig_psf=0.3)
        r = check_render(
            self.entries, self.hkls, geom, self.row, self.det_shape, window=(7, 11, 11), n_peaks=24, n_samples=self.N
        )
        self.assertGreater(len(r["entry"]), 10)
        self.assertLess(r["captured"].min(), 1 - self.FACES)  # the window does truncate these peaks
        se = np.sqrt(r["captured_mc"] * (1 - r["captured_mc"]) / self.N)
        np.testing.assert_array_less(np.abs(r["captured"] - r["captured_mc"]), self.FACES + 5 * se)


class TestGuessBatchSize(unittest.TestCase):
    def setUp(self):
        _, self.det_shape, self.geom, self.entries, hkl, _ = _single_peak_setup()
        self.hkls, self.F2 = hkl[None], np.ones(1)
        omega = np.arange(0.0, 180.0, 0.25) + 0.125
        self.row = make_row(omega, np.zeros_like(omega))
        self.nd = len(jax.devices())

    def guess(self, **kwargs):
        try:
            return guess_batch_size(self.entries, self.hkls, self.F2, self.geom, self.row, self.det_shape, **kwargs)
        except RuntimeError as err:  # some jaxlib builds have no usable memory analysis (tested below with mocks)
            self.skipTest(str(err))

    def test_power_of_two_per_device(self):
        batch = self.guess()
        per_device = batch // self.nd
        self.assertEqual(batch % self.nd, 0)
        self.assertEqual(per_device & (per_device - 1), 0)
        self.assertGreaterEqual(per_device, 64)
        # a bigger window costs more memory per peak
        self.assertLessEqual(self.guess(window=(5, 11, 11)), batch)

    def test_minimum(self):
        self.assertEqual(self.guess(memory_fraction=1e-12), 64 * self.nd)

    def test_device_memory(self):
        # GPUs: free device memory, without the host copy of the output that CPU devices share memory with
        from unittest import mock

        with mock.patch("anri.fwd.render._free_memory", return_value=(2**30, True)):
            host = self.guess()
        with mock.patch("anri.fwd.render._free_memory", return_value=(2**30, False)):
            device = self.guess()
        self.assertGreaterEqual(device, host)

    def test_no_memory_analysis(self):
        from unittest import mock

        args = (self.entries, self.hkls, self.F2, self.geom, self.row, self.det_shape)
        fake = mock.MagicMock()
        analysis = fake.lower.return_value.compile.return_value.memory_analysis
        analysis.return_value = None  # none at all
        with mock.patch("anri.fwd.render._render_sharded", fake), self.assertRaises(RuntimeError):
            guess_batch_size(*args)
        sizes = mock.MagicMock(temp_size_in_bytes=1000, argument_size_in_bytes=0, output_size_in_bytes=0)
        sizes.alias_size_in_bytes = 0
        analysis.return_value = sizes  # the same for any batch
        with mock.patch("anri.fwd.render._render_sharded", fake), self.assertRaises(RuntimeError):
            guess_batch_size(*args)

    def test_free_memory(self):
        free, host = _free_memory(jax.devices())
        self.assertTrue(host)
        self.assertGreater(free, 0)

        class FakeGPU:
            platform = "gpu"

            def __init__(self, in_use):
                self.in_use = in_use

            def memory_stats(self):
                return {"bytes_limit": 1000, "bytes_in_use": self.in_use}

        self.assertEqual(_free_memory([FakeGPU(100), FakeGPU(300)]), (700.0, False))


class TestMerge(unittest.TestCase):
    """_merge (GPUs, per batch) and _compact + _merge_host (CPUs) are one merge on two backends: they must agree."""

    def test_device_and_host_agree(self):
        rng = np.random.default_rng(0)
        n, npix = 5000, 40
        frame = rng.integers(-1, 6, n).astype(np.int32)  # -1: unused cell
        pixel = rng.integers(0, npix, n).astype(np.int32)  # few pixels, so many duplicates
        value = rng.exponential(1.0, n)
        value[::7] = 0.0  # zeros are dropped
        c_fr, c_px, c_val, c_count = (np.asarray(x) for x in _compact(frame, pixel, value))
        h_fr, h_px, h_val = _merge_host(c_fr[:c_count], c_px[:c_count], c_val[:c_count], npix)
        for key in (0, npix):  # sorted on (frame, pixel), or on one key frame x npix + pixel
            fr, px, val, count = (np.asarray(x) for x in _merge(frame, pixel, value, key))
            np.testing.assert_array_equal(fr[:count], h_fr)
            np.testing.assert_array_equal(px[:count], h_px)
            np.testing.assert_allclose(val[:count], h_val, rtol=16 * EPS)  # sums of the same values, in another order
        self.assertTrue(np.all(h_fr >= 0) and np.all(np.diff(h_fr.astype(np.int64) * npix + h_px) > 0))
        # merging the device's output again on the host changes nothing (render_row does both on GPUs)
        again = _merge_host(fr[:count], px[:count], val[:count], npix)
        np.testing.assert_allclose(again[2], h_val, rtol=16 * EPS)

    def test_merge_on_device(self):
        """Batches merged on the device (splat on one GPU) give what all their entries give merged on the host."""
        from anri.fwd.render import _merge_device

        rng = np.random.default_rng(1)
        npix, items, everything = 40, [], []
        for n in (3000, 500, 4096):  # batches of different sizes, each merged (_merge) as a batch leaves the render
            frame = rng.integers(-1, 6, n).astype(np.int32)
            pixel = rng.integers(0, npix, n).astype(np.int32)
            value = rng.exponential(1.0, n).astype(np.float32)
            items.append(_merge(frame, pixel, value))
            keep = (frame >= 0) & (value > 0)
            everything.append((frame[keep], pixel[keep], value[keep]))
        h_fr, h_px, h_val = _merge_host(*(np.concatenate(x) for x in zip(*everything)), npix)
        for key in (0, npix):  # two keys, or one
            f, p, v, n = (np.asarray(x) for x in _merge_device(items, key))
            np.testing.assert_array_equal(f[:n], h_fr)
            np.testing.assert_array_equal(p[:n], h_px)
            np.testing.assert_allclose(v[:n], h_val, rtol=64 * np.finfo(np.float32).eps)  # float32 sums, another order

    def test_valid_from_shards_compiles_few_shapes(self):
        """The valid elements of each shard, sliced in a few bucketed lengths, not one per count (issue #35)."""
        import logging

        compiles = []

        class Count(logging.Handler):
            def emit(self, record):
                if "Compiling" in record.getMessage():
                    compiles.append(record)

        x = jnp.arange(100, dtype=jnp.float32)
        handler = Count()
        logging.getLogger("jax").addHandler(handler)
        try:
            with jax.log_compiles():
                for n in (5, 6, 7, 0, 100):
                    np.testing.assert_array_equal(_valid_from_shards(x, np.array([n]), 100), np.arange(n))
                n_first = len(compiles)
                for n in (6, 7, 8, 0, 99):  # lengths in the buckets already compiled
                    np.testing.assert_array_equal(_valid_from_shards(x, np.array([n]), 100), np.arange(n))
        finally:
            logging.getLogger("jax").removeHandler(handler)
        self.assertEqual(len(compiles), n_first)


class TestMakeRow(unittest.TestCase):
    def test_unsorted_with_transmission(self):
        omega = np.array([0.75, 0.25, 1.25, 1.75])  # file order is not omega order
        row = make_row(omega, np.full(4, 2.0), transmission=np.array([0.9, 0.8, 0.7, 0.6]))
        np.testing.assert_array_equal(row["order"], [1, 0, 2, 3])
        np.testing.assert_allclose(row["omega_edges"], [0.0, 0.5, 1.0, 1.5, 2.0])
        np.testing.assert_allclose(row["transmission_sorted"], [0.8, 0.9, 0.7, 0.6])
        self.assertEqual((row["omega_min"], row["omega_max"], row["dty_min"], row["dty_max"]), (0.0, 2.0, 2.0, 2.0))


class TestFrameRanges(unittest.TestCase):
    """Frames over their own omega ranges (theory page, peak shape: ps-frame-range)."""

    def _peak(self):
        _, det_shape, geom, entries, hkl, omega_c = _single_peak_setup()
        geom = {**geom, "sig_ky": 1e-4, "sig_kz": 1e-4, "sig_wavelength": geom["wavelength"] * 1e-4}
        ent = {"ubi": entries["ubi"][:1], "pos": np.zeros((1, 3)), "density": np.ones(1),
               "sig_rot": np.array([np.radians(0.05)])}  # fmt: skip
        return det_shape, geom, ent, hkl, omega_c

    def _render(self, ent, hkl, geom, det_shape, omega, ranges, window):
        row = make_row(omega, np.zeros_like(omega), omega_range=ranges)
        fr, px, v, _ = render_row(ent, hkl[None], np.ones(1), geom, row, det_shape, window=window, min_value=0.0,
                                  batch=BATCH)  # fmt: skip
        return fr, px, v

    def test_cells_as_ranges(self):
        """Ranges equal to the cells render exactly what centres alone render."""
        det_shape, geom, ent, hkl, omega_c = self._peak()
        om = (np.floor(omega_c / 0.1) + np.arange(-6, 7)) * 0.1 + 0.05
        e = np.asarray(make_row(om, np.zeros_like(om))["omega_edges"])
        cells = np.stack([e[1:], e[:-1]], 1)  # stop before start: either way round
        a = self._render(ent, hkl, geom, det_shape, om, None, (13, 9, 9))
        b = self._render(ent, hkl, geom, det_shape, om, cells, (13, 9, 9))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_interlaced_equals_fine_frames(self):
        """An interlaced scan (frames of 0.1 deg every 0.2 deg, then a pass back over the gaps shifted by 0.025 deg:
        gaps and overlaps) records in each frame what fine frames tiling its range record, summed."""
        det_shape, geom, ent, hkl, omega_c = self._peak()
        base = np.floor(omega_c / 0.2) * 0.2 + np.arange(-3, 4) * 0.2
        fwd = np.stack([base, base + 0.1], 1)
        back = np.stack([base + 0.225, base + 0.125], 1)[::-1]
        ranges = np.concatenate([fwd, back])
        ranges = ranges[np.argsort(ranges.mean(1))]  # frames numbered in omega order, as the fine ones
        fr, px, v = self._render(ent, hkl, geom, det_shape, ranges.mean(1), ranges, (9, 9, 9))
        fine_edges = base[0] + np.arange(0, 1.5 / 0.0125 + 0.5) * 0.0125
        of = 0.5 * (fine_edges[1:] + fine_edges[:-1])
        ff, fp, fv = self._render(ent, hkl, geom, det_shape, of, None, (121, 9, 9))
        row = make_row(ranges.mean(1), np.zeros(len(ranges)), omega_range=ranges)
        lo, hi = np.asarray(row["omega_lo"]), np.asarray(row["omega_hi"])
        for j in range(len(ranges)):
            inside = (of[ff] > lo[j]) & (of[ff] < hi[j])
            fine = np.zeros(det_shape[0] * det_shape[1])
            np.add.at(fine, fp[inside], fv[inside])
            coarse = np.zeros_like(fine)
            np.add.at(coarse, px[fr == j], v[fr == j])
            # the factorisation's error on frames 8x the fine ones (as TestBeamWithinFrame: 1e-3)
            self.assertLess(np.abs(coarse - fine).sum(), 1e-3 * max(fine.sum(), 1e-3 * v.sum()), msg=f"frame {j}")
        self.assertGreater(v.sum(), 0.0)


class TestEmptyRow(unittest.TestCase):
    def test_no_peaks(self):
        _, det_shape, geom, entries, hkl, _ = _single_peak_setup()
        omega = np.arange(0.0, 10.0, 0.25) + 0.125
        row = make_row(omega, np.full_like(omega, 1000.0))  # the beam misses the grain
        frame, pixel, value, stats = render_row(entries, hkl[None], np.ones(1), geom, row, det_shape, batch=BATCH)
        self.assertEqual((frame.size, pixel.size, value.size, stats["n_peaks"], stats["captured"].size), (0,) * 5)


class TestBoxBeam(unittest.TestCase):
    def test_dct_spot(self):
        """A cube of voxels in a box beam bigger than it, near-field detector: every voxel is lit equally, and the
        spot is the cube projected along the diffracted beam."""
        from anri.fwd.render import _peak_cov
        from anri.io.imaged11 import geom_from_pars

        wl = 0.2845704100778472
        pars = {
            "y_center": 1023.5, "z_center": 1023.5, "y_size": 1.0, "z_size": 1.0, "tilt_x": 0.0, "tilt_y": 0.0,
            "tilt_z": 0.0, "distance": 5000.0, "o11": -1, "o12": 0, "o21": 0, "o22": -1, "wavelength": wl,
        }  # fmt: skip
        det_shape = (2048, 2048)
        geom = geom_from_pars(
            *nscope_pars(pars), 0.0, wl * 1e-4, 1e-4, 1e-4, sig_beam=0.5, voxel_size=1.0, sig_psf=1.5,
            width_beam=1000.0, sig_beam_v=0.5, width_beam_v=1000.0, voxel_3d=True,
        )  # fmt: skip
        g = jax.tree.map(jnp.asarray, geom)
        B = anri.crystal.lattice.lpars_to_B(jnp.array([2.8665, 2.8665, 2.8665, 90.0, 90.0, 90.0]))
        ubi = jnp.linalg.inv(
            anri.maths.rotation.rot_z(25.0) @ anri.maths.rotation.rot_x(35.0) @ anri.maths.rotation.rot_y(10.0) @ B
        )
        i, j, k = np.mgrid[0:6, 0:6, 0:6]
        pos = (np.stack([i.ravel(), j.ravel(), k.ravel()], 1) - 2.5).astype(float)
        entries = {"ubi": np.repeat(np.asarray(ubi)[None], len(pos), 0), "pos": pos, "density": np.ones(len(pos))}

        # a 110-type spot well inside the detector, from the grain's centre
        for hkl in np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, -1, 0], [1, 0, -1], [0, 1, -1]], float):
            c, valid = _centroid(ubi, jnp.zeros(3), jnp.asarray(hkl), 1.0, g["wavelength"], 0.0, 0.0, 0.0, g)
            if valid and 200 < c[0] < 1850 and 200 < c[1] < 1850:
                break
        omega = np.arange(float(c[2]) - 2.0, float(c[2]) + 2.0, 0.25) + 0.125
        row = make_row(omega, np.zeros_like(omega))
        _, pixel, value, stats = render_row(
            entries, hkl[None], np.ones(1), geom, row, det_shape, window=(3, 21, 21), min_value=0.0, batch=BATCH
        )
        self.assertEqual(stats["n_peaks"], len(pos))  # every voxel is in the beam
        self.assertGreater(stats["captured"].min(), 1 - 1e-9)

        # every voxel is lit by the same fraction of the beam: its volume over the beam's cross-section. Inside the
        # flat tops each profile sum is its closed form (theory page, intensity, int-ramp-even): h (A + B) / w or the
        # 6-point mean of 2 t, and side / w, a few roundings each
        lab = jax.vmap(scan_to_lab, in_axes=(0, None, None, None))(jnp.asarray(pos), nscope_frame(0.0, 0.0, 0.0), c[2], 0.0)
        w = jax.vmap(beam_weight, in_axes=(0, None, None))(lab, c[2], g)
        np.testing.assert_allclose(w, 1.0 / 1000.0**2, rtol=16 * EPS)

        # the spot: the voxel centres projected along the diffracted beam, blurred by the point spread and spreads
        proj = jax.vmap(_centroid, in_axes=(None, 0) + (None,) * 7)(
            ubi, jnp.asarray(pos), jnp.asarray(hkl), 1.0, g["wavelength"], 0.0, 0.0, 0.0, g
        )[0]
        proj = np.asarray(proj)[:, :2]
        # each voxel's own peak covariance (they differ by the voxel's offset over the 5 mm distance), averaged
        cov6 = np.asarray(jax.vmap(lambda p: jnp.stack(_peak_cov(ubi, p, jnp.asarray(hkl), 1.0, 0.0, g)))(jnp.asarray(pos)))
        cov6 = cov6.mean(0)
        blur = np.array([[cov6[0], cov6[3]], [cov6[3], cov6[1]]]) + np.eye(2) * (1.5**2 + 1e-4)
        s, f = pixel // det_shape[1], pixel % det_shape[1]
        sf = np.stack([s, f], 1).astype(float)
        mean = (value[:, None] * sf).sum(0) / value.sum()
        cov = ((sf - mean).T * value) @ (sf - mean) / value.sum()
        # the pixels' moments are the spot's plus 1/12 (Sheppard) to exp(-2 pi^2 sd^2) ~ 1e-19 for a point spread of
        # 1.5 pixel (a narrower one, 0.3 pixel, left 4e-4 pixel); what remains is the light beyond the window, m of
        # each peak's, within about the window's half-diagonal R plus 3 sd of its centre, and rounding of the ~1000
        # pixel coordinates
        m = 1 - stats["captured"].min()
        reach = np.hypot(10.5, 10.5) + 3 * np.sqrt(np.trace(blur))
        np.testing.assert_allclose(mean, proj.mean(0), rtol=0, atol=m * reach + 64 * EPS * 1024)
        np.testing.assert_allclose(cov, np.cov(proj.T, bias=True) + blur + np.eye(2) / 12, rtol=0,
                                   atol=m * reach**2 + 64 * EPS * 1024 * reach)  # fmt: skip
