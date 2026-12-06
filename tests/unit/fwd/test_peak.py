import unittest

import jax
import jax.numpy as jnp
import numpy as np

import anri.crystal
import anri.fwd
import anri.geom
import anri.io
import anri.maths.rotation
from anri.fwd.peak import make_propagator

jax.config.update("jax_enable_x64", True)


def _ulps(x, n=16):
    """n ulps of x's largest element: two computations of the same float64 arithmetic agree to rounding."""
    return n * np.finfo(np.float64).eps * float(np.max(np.abs(np.asarray(x))))


def _box_args():
    """Arguments of get_centroid_box for one valid peak: a rotated Fe grain away from the origin."""
    pars = {
        "y_center": 1024.0, "y_size": 75.0, "tilt_y": 0.0, "z_center": 1024.0, "z_size": 75.0, "tilt_z": 0.0,
        "tilt_x": 0.0, "distance": 150e3, "o11": 1, "o12": 0, "o21": 0, "o22": 1,
    }  # fmt: skip
    det = anri.io.imaged11.detector_from_pars(pars)
    B = anri.crystal.lattice.lpars_to_B(jnp.array([2.8694, 2.8694, 2.8694, 90.0, 90.0, 90.0]))
    ubi = jnp.linalg.inv(anri.maths.rotation.rot_z(25.0) @ anri.maths.rotation.rot_x(35.0) @ B)
    detector = (det["s_step_lab"], det["f_step_lab"], det["det_origin_lab"])
    # (ubi, origin, hkl, etasign, wavelength, k_in_lab, ky, kz, frame, s_step, f_step, det_origin): wedge 1, chi -2,
    # the rotation axis in the beam
    return (ubi, jnp.array([20.0, -10.0, 5.0]), jnp.array([1.0, 1.0, 0.0]), 1.0, 0.3, jnp.array([1.0, 0.0, 0.0]),
            0.0, 0.0, anri.io.imaged11.geometry_frame(1.0, -2.0, 0.0), *detector)  # fmt: skip


def _jacobian(args):
    """[3, 6] Jacobian of the centroid w.r.t. origin (3), wavelength, ky and kz, by jax.jacfwd."""

    def f(origin, wavelength, ky, kz):
        a = list(args)
        a[1], a[4], a[6], a[7] = origin, wavelength, ky, kz
        return anri.fwd.box.get_centroid_box(*a)[0]

    j = jax.jacfwd(f, argnums=(0, 1, 2, 3))(args[1], args[4], args[6], args[7])
    return j, jnp.concatenate([j[0]] + [x[:, None] for x in j[1:]], axis=1)


class TestPropagate(unittest.TestCase):
    def setUp(self):
        self.args = _box_args()
        self.assertTrue(anri.fwd.box.get_centroid_box(*self.args)[1])
        self.j_parts, self.J = _jacobian(self.args)
        self.cov_in = anri.fwd.peak.get_cov_in(jnp.array([1.0, 2.0, 0.5]), 3e-4, 1e-4, 2e-4)

    def test_diag_out(self):
        # diag_out keeps the four variances of the scanning centroid (sc, fc, omega, dty)
        scan_args = self.args  # the same frame: y0 = 0
        full = anri.fwd.scan.propagate_cov_scan(*scan_args, self.cov_in)
        diag = make_propagator(anri.fwd.scan.get_centroid_scan, argnums=(1, 4, 6, 7), has_aux=True, diag_out=True)
        # the same propagation, options selecting elements: equal to rounding (16 ulps of the largest element)
        np.testing.assert_allclose(diag(*scan_args, self.cov_in), jnp.diagonal(full), rtol=0, atol=_ulps(full))
        elems = make_propagator(
            anri.fwd.box.get_centroid_box, argnums=(1, 4, 6, 7), has_aux=True, out_elems=((0, 0), (1, 1), (0, 1))
        )
        box = self.J @ self.cov_in @ self.J.T
        np.testing.assert_allclose(elems(*self.args, self.cov_in), [box[0, 0], box[1, 1], box[0, 1]], rtol=0,
                                   atol=_ulps(box))  # fmt: skip

    def test_full_covariance(self):
        # a correlated input covariance needs diagonal=False
        cov_in = self.cov_in.at[0, 3].set(1e-4).at[3, 0].set(1e-4)
        expected = self.J @ cov_in @ self.J.T
        full = make_propagator(anri.fwd.box.get_centroid_box, argnums=(1, 4, 6, 7), has_aux=True, diagonal=False)
        np.testing.assert_allclose(full(*self.args, cov_in), expected, rtol=0, atol=_ulps(expected))

        def centroid_only(*a):
            return anri.fwd.box.get_centroid_box(*a)[0]

        no_aux = make_propagator(centroid_only, argnums=(1, 4, 6, 7), diagonal=False)
        np.testing.assert_allclose(no_aux(*self.args, cov_in), expected, rtol=0, atol=_ulps(expected))

        # with out_elems: the selected elements of the full propagation
        elems = ((0, 0), (1, 1), (0, 1), (1, 2))
        sel = make_propagator(anri.fwd.box.get_centroid_box, argnums=(1, 4, 6, 7), has_aux=True, diagonal=False,
                              out_elems=elems)  # fmt: skip
        np.testing.assert_allclose(sel(*self.args, cov_in), [expected[i, j] for i, j in elems], rtol=0,
                                   atol=_ulps(expected))  # fmt: skip

    def test_errors(self):
        nothing = make_propagator(anri.fwd.box.get_centroid_box, argnums=(1, 4, 6, 7), has_aux=True, active_dims=())
        with self.assertRaises(ValueError):
            nothing(*self.args, self.cov_in)


class TestGetCentroid(unittest.TestCase):
    def test_matches_scan_on_the_beam(self):
        # at the dty that puts the voxel on the pencil's centre line, the real-position centroid is the scan centroid
        ubi, origin, hkl, _, wl, k, ky, kz, _, *det = _box_args()
        frame = anri.io.imaged11.geometry_frame(1.0, -2.0, 0.7)  # y0 = 0.7
        for es in (1.0, -1.0):
            scan, valid = anri.fwd.scan.get_centroid_scan(ubi, origin, hkl, es, wl, k, ky, kz, frame, *det)
            self.assertTrue(bool(valid))
            cen, _ = anri.fwd.peak.get_centroid(ubi, origin, hkl, es, wl, k, ky, kz, frame, scan[3], *det)
            np.testing.assert_allclose(cen, scan[:3], rtol=0, atol=_ulps(scan[:3]))  # the same chain: to rounding

    def test_box(self):
        ubi, origin, hkl, _, wl, k, ky, kz, frame, *det = _box_args()
        for es in (1.0, -1.0):
            box, _ = anri.fwd.box.get_centroid_box(ubi, origin, hkl, es, wl, k, ky, kz, frame, *det)
            cube, _ = anri.fwd.peak.get_centroid(ubi, origin, hkl, es, wl, k, ky, kz, frame, 0.0, *det, False)
            np.testing.assert_allclose(box, cube, rtol=0, atol=_ulps(cube))


if __name__ == "__main__":
    unittest.main()
