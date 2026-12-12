"""The rings and rotation stages on a detector that is not ID11's Eiger (issue #85): ID11's Frelon at TDXRD.

A small Frelon-like detector: 46.2 um pixels, the orientation (1, 0, 0, -1), a distortion of pixels given as EDF maps
of its corners (one larger each way than the detector, as ID11 writes the Frelon's spline), and TDXRD's goniometer,
whose ``diffty`` reads 14.3039 mm with the axis in the beam. The rings stage fits a powder image, the rotation stage a
crystal's peaks in an interlaced scan (a forward pass, then a return pass between its frames). The detector's ADU
offset and noise are the segmentation's (not built here: issue #85, item 2), so the image is offset-free and the
peaks are centroids.
"""

from __future__ import annotations

import os
import tempfile
import unittest

import fabio
import h5py
import jax
import jax.numpy as jnp
import numpy as np

from anri.calib import fit, rings
from anri.io import params
from anri.io import phases as io_phases

jax.config.update("jax_enable_x64", True)

CIF = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")
N = 512  # pixels each way
TRUE = {"distance": 80000.0, "y_center": 251.3, "z_center": 262.7, "tilt_x": -0.004, "tilt_y": 0.0025,
        "tilt_z": 0.001, "wavelength": 0.22928}  # fmt: skip
DTY = 14303.9  # um: TDXRD's diffty with the axis in the beam
SHIFT = (-3.04, 1.30)  # the corners' mean displacement, pixels (slow, fast): the Frelon 36's


def _corner_maps() -> tuple[np.ndarray, np.ndarray]:
    """(C_f, C_s) [N + 1, N + 1]: a taper's corners, displaced by SHIFT plus a gentle gradient."""
    i, j = np.mgrid[0 : N + 1, 0 : N + 1].astype(np.float64)
    return SHIFT[1] + 2e-3 * (i - N / 2), SHIFT[0] + 1.5e-3 * (j - N / 2)


def _write_files(d: str, start: dict) -> str:
    """The distortion's EDF corner maps and a parameter file for TDXRD's Frelon at the geometry ``start``."""
    cf, cs = _corner_maps()
    fabio.edfimage.edfimage(cf).write(os.path.join(d, "dx.edf"))
    fabio.edfimage.edfimage(cs).write(os.path.join(d, "dy.edf"))
    path = os.path.join(d, "start.toml")
    with open(path, "w") as f:
        f.write(f'''[gonio]
instrument = "ESRF_ID11_TDXRD"
omega = "diffrz"
dty = "diffty"

[beam]
wavelength = {{ value = {start["wavelength"]}, unit = "angstrom", source = "set" }}

[detector.frelon3]
shape = [{N}, {N}]
orientation = [1, 0, 0, -1]
pixel_size = {{ value = [46.2, 46.2], unit = "um", source = "nominal" }}

[detector.frelon3.pose]
distance = {{ value = {start["distance"]}, unit = "um", source = "nominal" }}
centre = {{ value = [{start["z_center"]}, {start["y_center"]}], unit = "px", source = "set" }}
tilts = {{ value = [{start["tilt_x"]}, {start["tilt_y"]}, {start["tilt_z"]}], unit = "rad", source = "set" }}

[detector.frelon3.spatial]
kind = "edf"
file = ["dx.edf", "dy.edf"]

[phases]
CeO2 = "{os.path.join(CIF, "CeO2.cif")}"
Si = "{os.path.join(CIF, "Si.cif")}"
''')
    return path


def _pars(g: dict, values: dict, y0: float | None = None) -> dict:
    """The fit's parameters at ``values`` (and the goniometer at y0, for a rotation)."""
    pars = {**g["pars"], **values}
    return fit.base_pars(pars) if y0 is None else fit.base_pars(pars, g["gonio"], y0)


def _raw(sc: np.ndarray, fc: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raw centroids whose corrected position (the nearest pixel's map, as read_peaks corrects) is (sc, fc)."""
    s, f = sc.copy(), fc.copy()
    for _ in range(20):
        i = np.clip(np.round(s).astype(int), 0, N - 1)
        j = np.clip(np.round(f).astype(int), 0, N - 1)
        s, f = sc - dy[i, j], fc - dx[i, j]
    return s, f


class TestFrelon(unittest.TestCase):
    def test_rings(self):
        """A CeO2 powder image on the Frelon (its rings at the distorted pixels): from a start 3% off in distance and
        6 pixels off in centre, the rings stage returns to the geometry."""
        from anri.calib.stages import stage_rings

        start = dict(TRUE, distance=TRUE["distance"] * 1.03, y_center=TRUE["y_center"] + 6.0,
                     z_center=TRUE["z_center"] - 4.0, tilt_x=0.0, tilt_y=0.0, tilt_z=0.0)  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            parfile = _write_files(d, start)
            g = params.load_geometry(parfile)
            dx, dy = params.detector_files(g)["spatial"]
            s, f = np.mgrid[0:N, 0:N].astype(np.float64)
            p = {k: jnp.float64(v) for k, v in _pars(g, TRUE).items()}
            tth = np.asarray(rings.pixel_tth_eta(jnp.asarray((s + dy).ravel()), jnp.asarray((f + dx).ravel()), p)[0])
            lat = io_phases.load({"CeO2": os.path.join(CIF, "CeO2.cif")}, lambda _: None)["CeO2"]
            ds = rings.ring_ds(np.asarray(lat["lattice"]), int(lat["space_group"]), TRUE["wavelength"], 20.0)
            ring_tth = np.degrees(2 * np.arcsin(ds * TRUE["wavelength"] / 2))
            image = sum(1000.0 * np.exp(-0.5 * ((tth - t) / 0.01) ** 2) for t in ring_tth).reshape(N, N)
            image += np.random.default_rng(0).normal(0.0, 5.0, image.shape)
            fabio.edfimage.edfimage(image.astype(np.float32)).write(os.path.join(d, "ceo2.edf"))
            out = stage_rings(os.path.join(d, "ceo2.edf"), os.path.join(d, "r.h5"), parfile=parfile, phase="CeO2",
                              threshold=20.0, max_shift=20.0, log=lambda _: None)  # fmt: skip
            with h5py.File(out, "r") as h:
                got = dict(h["geometry"].attrs)
                self.assertTrue(h["cov"].attrs["determined"])
                self.assertEqual(set(h["cov"].attrs["eigen_names"]), set(h["free"][()].astype(str)))
        self.assertLess(abs(got["distance"] / TRUE["distance"] - 1), 1e-4)
        self.assertLess(abs(got["y_center"] - TRUE["y_center"]), 0.05)  # pixels
        self.assertLess(abs(got["z_center"] - TRUE["z_center"]), 0.05)
        for k in ("tilt_y", "tilt_z"):  # tilt_x moves no ring
            self.assertLess(abs(got[k] - TRUE[k]), 2e-4, k)

    def test_rotation(self):
        """A Si crystal turned once at TDXRD (diffty 14.3039 mm), its frames interlaced, on the Frelon: from a start a
        little off, the rotation stage returns to the geometry, y0 taken as the scan's diffty (cal-rot-y0)."""
        with tempfile.TemporaryDirectory() as d:
            out, logged = self._rotation(d)
            with h5py.File(out, "r") as hf:
                got, free = dict(hf["geometry"].attrs), [x.decode() for x in hf["free"][()]]
                err = dict(zip(free, np.sqrt(np.diag(hf["cov"][()]))))

                self.assertTrue(hf["cov"].attrs["determined"])
                offset = float(hf["gonio/offsets"].attrs["diffty"])
            self._held_y0(d, out)
        self.assertIn(f"y0 {DTY:.6g} um", "\n".join(logged))
        self.assertEqual(offset, -DTY)  # the y0 used, stored for the detector stage
        for k in ("distance", "y_center", "z_center", "tilt_x", "tilt_y", "tilt_z", "wavelength"):
            self.assertLess(abs(got[k] - TRUE[k]), 5 * err[k], k)

    def test_rotation_wedge(self):
        """The axis tilted toward the beam (diffry 0.01 degrees), the start at 0 and every offset offered
        (cal-offsets-select): the wedge is fitted, the other offsets held; the goniometer written holds it, ImageD11's
        wedge is its (axis_wedge), and params writes it as a block-tier group, the pose its partner, which loads with the
        instrument; read_calib reads the offset's start and fitted value."""
        from anri.calib.stages import write_params

        wedge = 0.01
        free = ("distance", "y_center", "z_center", "tilt_x", "tilt_y", "tilt_z", "wavelength", "offsets")
        with tempfile.TemporaryDirectory() as d:
            out, logged = self._rotation(d, wedge, free)
            with h5py.File(out, "r") as hf:
                got, names = dict(hf["geometry"].attrs), [x.decode() for x in hf["free"][()]]
                err = dict(zip(names, np.sqrt(np.diag(hf["cov"][()]))))
                fitted = float(hf["gonio/offsets"].attrs["diffry"])
            self.assertEqual(names, [*free[:-1], "gonio.offsets.diffry"])
            self.assertLess(abs(fitted - wedge), 5 * err["gonio.offsets.diffry"])
            self.assertAlmostEqual(got["wedge"], -fitted, delta=1e-9)  # ImageD11's wedge turns the other way
            for k in free[:-1]:
                self.assertLess(abs(got[k] - TRUE[k]), 5 * err[k], k)
            self.assertEqual(sum(ln.startswith("offset of tilt_x: held") for ln in logged), 1)  # chi: tilt_x's
            path = write_params(out, os.path.join(d, "calib.toml"))
            loaded = params.load(path)["tables"]
            q = loaded["gonio"]["offsets"]["diffry"]
            self.assertEqual((q["value"], q["unit"], q["source"]), (fitted, "deg", "fitted"))
            self.assertIn("gonio.offsets.diffry", loaded["detector"]["frelon3"]["pose"]["group"]["partners"])
            # as every indexer stage loads it, with the instrument: the group's record is not a stage
            gonio = params.load_geometry(path, "ESRF_ID11_TDXRD", "diffrz", "diffty")["gonio"]
            self.assertEqual(gonio["offsets"]["diffry"], fitted)
            # the diagnostics read the offset's start (the start file's: none, so 0) and its fitted value
            from anri.calib import diagnostics

            c = diagnostics.read_calib(out)
            k = "gonio.offsets.diffry"
            self.assertEqual((c["start"][k], c["fitted"][k]), (0.0, fitted))
            self.assertTrue(np.isfinite(diagnostics.residual_trends(c)["rms"]).all())

    def test_measured_y0(self):
        """params writes an index fit's measured y0 into the block as minus the dty stage's offset, its error the su;
        a fit whose y0 was given is refused."""
        from anri.calib.stages import write_params
        from anri.io.provenance import write_gonio, write_provenance

        with tempfile.TemporaryDirectory() as d:
            start = _write_files(d, TRUE)
            hist = os.path.join(d, "histogram.h5")
            with h5py.File(hist, "w") as hf:
                write_provenance(hf, "histogram", None, {}, {"parfile": start})
                write_gonio(hf, params.load_geometry(start, "ESRF_ID11_TDXRD", "diffrz", "diffty")["gonio"])
            fits = {}
            for source in ("measured", "given"):
                fits[source] = os.path.join(d, f"fit_{source}.h5")
                with h5py.File(fits[source], "w") as hf:
                    write_provenance(hf, "fit", hist, {}, {"y0": DTY + 2.5, "y0_source": source, "y0_measured_err": 0.04})
            path = write_params(fits["measured"], os.path.join(d, "axis.toml"))
            q = params.load(path)["tables"]["gonio"]["offsets"]["diffty"]
            self.assertEqual((q["value"], q["unit"], q["source"], q["su"]), (-(DTY + 2.5), "um", "measured", 0.04))
            self.assertEqual(params.load_geometry(path, "ESRF_ID11_TDXRD", "diffrz", "diffty")["y0"], DTY + 2.5)
            with self.assertRaisesRegex(ValueError, "not measured"):
                write_params(fits["given"], os.path.join(d, "axis2.toml"))

    def _rotation(self, d: str, wedge: float = 0.0, free: tuple | None = None) -> tuple:
        """Simulate the rotation (diffry at ``wedge``, degrees) in d and run the rotation stage from a start a little
        off, the wedge at 0: returns its file and log."""
        from anri.calib.stages import stage_rotation
        from anri.crystal.lattice import lpars_to_B
        from anri.maths.rotation import random_rotations

        start = dict(TRUE, distance=TRUE["distance"] * 1.001, y_center=TRUE["y_center"] + 0.3, tilt_x=0.0)
        parfile = _write_files(d, start)
        g = params.load_geometry(parfile, "ESRF_ID11_TDXRD", "diffrz", "diffty")
        g = {**g, "gonio": {**g["gonio"], "offsets": {**g["gonio"]["offsets"], "diffry": wedge}}}
        dx, dy = params.detector_files(g)["spatial"]
        lat = io_phases.load({"Si": os.path.join(CIF, "Si.cif")}, lambda _: None)["Si"]
        ubi = np.linalg.inv(random_rotations(1, np.random.default_rng(3))[0] @ lpars_to_B(np.asarray(lat["lattice"])))
        h = np.stack(np.meshgrid(*[np.arange(-7, 8)] * 3, indexing="ij"), -1).reshape(-1, 3)
        fcc = np.all(h % 2 == h[:, :1] % 2, 1) & np.any(h != 0, 1) & ((h.sum(1) % 4 != 2) | (h % 2 == 1).all(1))
        h = h[fcc & (np.linalg.norm(h @ np.linalg.inv(ubi).T, axis=1) < 1.3)].astype(float)
        pars = fit._jax_pars(_pars(g, TRUE, DTY))
        c, ok = fit._predict(jnp.asarray(np.repeat(ubi[None], len(h), 0)), jnp.zeros((len(h), 3)),
                             jnp.asarray(h), jnp.full(len(h), DTY), pars)  # fmt: skip
        c = np.asarray(c).reshape(-1, 3)[np.repeat(np.asarray(ok), 2)]
        c = c[(c[:, 0] > 5) & (c[:, 0] < N - 5) & (c[:, 1] > 5) & (c[:, 1] < N - 5)]
        # interlaced frames of 0.1 degree: the forward pass at 0.05, 0.25, ..., the return pass back between them
        fwd = np.arange(1800) * 0.2 + 0.05
        omega = np.concatenate([fwd, (fwd + 0.1)[::-1]])
        frm = np.argmin(np.abs(((c[:, 2:3] - omega[None]) + 180) % 360 - 180), 1)
        s_raw, f_raw = _raw(c[:, 0], c[:, 1], dx, dy)
        sI = np.full(len(c), 10**6)  # int64 as ImageD11 writes: the centroids rounded to 1e-6 pixels
        pks = os.path.join(d, "pks.h5")
        with h5py.File(pks, "w") as hf:
            hf["pks2d/glabel"] = np.arange(len(c))
            hf["pks2d/pk_props"] = np.stack([np.full(len(c), 20), sI, np.round(s_raw * sI), np.round(f_raw * sI), frm]).astype(np.int64)
        dset = os.path.join(d, "si_rot_dataset.h5")
        with h5py.File(dset, "w") as hf:
            hf.attrs.update({"dtymotor": "diffty", "omegamotor": "diffrz", "pksfile": pks, "detector": "frelon3"})
            hf["ybincens"], hf["ybinedges"], hf["obinedges"] = [DTY / 1e3], [DTY / 1e3 - 0.01, DTY / 1e3 + 0.01], [0.0, 360.0]
            hf["dty"], hf["omega"] = np.full((1, len(omega)), DTY / 1e3), omega[None]
        logged: list = []
        opts = {} if free is None else {"free": free}
        out = stage_rotation(dset, os.path.join(d, "rot.h5"), parfile=parfile, phase="Si", heights=False,
                             log=logged.append, **opts)  # fmt: skip
        return out, logged

    def _held_y0(self, d: str, rot: str) -> None:
        """params writes the y0 a rotation used when its parameter file has none, and the pose holds it either way: a
        chain with another y0 moves the pose with the beam (par-beam-move)."""
        import shutil

        from anri.calib.stages import write_params
        from anri.io.provenance import read_provenance

        q = {"value": -DTY, "unit": "um", "source": "set"}
        path = write_params(rot, os.path.join(d, "calib.toml"))
        loaded = params.load(path)
        self.assertEqual(loaded["tables"]["gonio"]["offsets"]["diffty"], q)  # written: the start had none
        held = loaded["tables"]["detector"]["frelon3"]["pose"]["group"]["held"]
        self.assertEqual(held["gonio.offsets.diffty"], q)
        self.assertEqual(params.load_geometry(path, "ESRF_ID11_TDXRD", "diffrz", "diffty")["y0"], DTY)
        with open(os.path.join(d, "moved.toml"), "w") as f:
            f.write('base = ["calib.toml"]\n[gonio.offsets]\ndiffty = { value = -14000.0, unit = "um" }\n')
        # another y0 (the beam moved, par-beam-move): no refusal; the pose moves with the beam, every pixel by
        # delta = (-14000 + DTY) along diffty's axis (lab y), its tilts unchanged
        from anri.geom import detector as det_mod

        logged: list = []
        before = params.load_geometry(path, "ESRF_ID11_TDXRD", "diffrz", "diffty")["pars"]
        moved = params.load_geometry(os.path.join(d, "moved.toml"), "ESRF_ID11_TDXRD", "diffrz", "diffty",
                                     log=logged.append)  # fmt: skip
        self.assertEqual(moved["y0"], 14000.0)
        self.assertEqual(sum("the beam moved" in ln for ln in logged), 1)
        keys = ("y_center", "y_size", "tilt_y", "z_center", "z_size", "tilt_z", "tilt_x", "distance", "o11", "o12",
                "o21", "o22")  # fmt: skip
        pix = [np.asarray(det_mod.det_to_lab(sc, fc, *det_mod.detector_transforms(*(m[k] for k in keys))))
               for m in (before, moved["pars"]) for sc, fc in ((0.0, 0.0), (500.0, 20.0))]  # fmt: skip
        for a, b in ((pix[0], pix[2]), (pix[1], pix[3])):
            np.testing.assert_allclose(b - a, [0.0, DTY - 14000.0, 0.0], atol=1e-6)
        self.assertEqual([moved["pars"][k] for k in ("tilt_x", "tilt_y", "tilt_z")], [before[k] for k in ("tilt_x", "tilt_y", "tilt_z")])
        # a start giving the offset (the station's nominal): held as given, not written again
        block = os.path.join(d, "block.toml")
        with open(block, "w") as f:
            f.write(f'base = ["start.toml"]\n[gonio.offsets]\ndiffty = {{ value = {-DTY}, unit = "um", source = "nominal" }}\n')
        rot2 = os.path.join(d, "rot2.h5")
        shutil.copy(rot, rot2)
        with h5py.File(rot2, "a") as hf:  # the same fit, as if started from the block (the same y0)
            hf["provenance/resolved"].attrs["parfile"] = block
        self.assertEqual(read_provenance(rot2)["resolved"]["parfile"], block)
        path = write_params(rot2, os.path.join(d, "calib2.toml"))
        self.assertNotIn("gonio", _toml(path))
        held = params.load(path)["tables"]["detector"]["frelon3"]["pose"]["group"]["held"]
        self.assertEqual(held["gonio.offsets.diffty"], {**q, "source": "nominal"})


def _toml(path: str) -> dict:
    with open(path, "rb") as f:
        return params.tomllib.load(f)


if __name__ == "__main__":
    unittest.main()
