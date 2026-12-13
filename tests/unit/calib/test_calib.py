import unittest

import jax
import jax.numpy as jnp
import numpy as np

from anri.calib import fit
from anri.crystal.lattice import lpars_to_B
from anri.maths.rotation import random_rotations
from tests.gonio import nscope, nscope_gonio

jax.config.update("jax_enable_x64", True)

TRUE = {"y_center": 1030.0, "y_size": 75.0, "tilt_y": -0.0015, "z_center": 1110.0, "z_size": 75.0, "tilt_z": 0.002,
        "tilt_x": -0.0019, "distance": 151000.0, "o11": -1.0, "o12": 0.0, "o21": 0.0, "o22": -1.0,
        "wavelength": 0.19, "wedge": 0.0, "chi": 0.0}  # fmt: skip
NOISE = 0.05  # centroid noise, pixels
EPS = np.finfo(float).eps
FREE = ("distance", "y_center", "z_center", "tilt_x", "tilt_y", "tilt_z", "wavelength")


def _crystal(t: tuple = (0.0, 0.0)) -> tuple:
    """A silicon-like crystal at a random orientation, its reflections and its peaks seen from the rotation axis
    (or from (t_x, t_y, 0), sample frame: a calibrant held off the axis)."""
    B = np.asarray(lpars_to_B(np.array([5.43, 5.43, 5.43, 90.0, 90.0, 90.0])))
    U = random_rotations(1, np.random.default_rng(3))[0]
    ubi = np.linalg.inv(U @ B)
    h = np.stack(np.meshgrid(*[np.arange(-5, 6)] * 3, indexing="ij"), -1).reshape(-1, 3)
    fcc = np.all(h % 2 == h[:, :1] % 2, 1) & np.any(h != 0, 1)
    h = h[fcc & (np.linalg.norm(h @ np.linalg.inv(ubi).T, axis=1) < 1.2)].astype(float)
    pars = fit.base_pars(TRUE, nscope_gonio(), 0.0)
    origin = jnp.asarray(np.tile([t[0], t[1], 0.0], (len(h), 1)))
    c, ok = fit._predict(jnp.asarray(np.repeat(ubi[None], len(h), 0)), origin, jnp.asarray(h),
                         jnp.zeros(len(h)), fit._jax_pars(pars))  # fmt: skip
    c = np.asarray(c).reshape(-1, 3)[np.repeat(np.asarray(ok), 2)]
    c = c[(c[:, 0] > 0) & (c[:, 0] < 2000) & (c[:, 1] > 0) & (c[:, 1] < 2000)]
    rng = np.random.default_rng(4)
    c = c + rng.normal(size=c.shape) * (NOISE, NOISE, 0.002)  # centroid noise: pixels, pixels, degrees
    peaks = {"sc": c[:, 0], "fc": c[:, 1], "omega": c[:, 2], "dty": np.zeros(len(c)), "row": np.zeros(len(c), int)}
    return B, U, ubi, peaks, pars


def _grains(t: np.ndarray, seed: int = 5, wedge: float = 0.0) -> tuple:
    """Silicon-like grains at random orientations and centres t [G, 3] (sample frame), their peaks in one rotation
    (NSCOPE's tilt_y at ``wedge``, degrees)."""
    B = np.asarray(lpars_to_B(np.array([5.43, 5.43, 5.43, 90.0, 90.0, 90.0])))
    U = random_rotations(len(t), np.random.default_rng(seed))
    ubi = np.linalg.inv(U @ B)
    h = np.stack(np.meshgrid(*[np.arange(-5, 6)] * 3, indexing="ij"), -1).reshape(-1, 3)
    h = h[np.all(h % 2 == h[:, :1] % 2, 1) & np.any(h != 0, 1)].astype(float)
    pars = fit.base_pars(TRUE, nscope_gonio(wedge), 0.0)
    cs = []
    for g in range(len(t)):
        hg = h[np.linalg.norm(h @ np.linalg.inv(ubi[g]).T, axis=1) < 1.0]
        c, ok = fit._predict(jnp.asarray(np.repeat(ubi[g][None], len(hg), 0)), jnp.asarray(np.tile(t[g], (len(hg), 1))),
                             jnp.asarray(hg), jnp.zeros(len(hg)), fit._jax_pars(pars))  # fmt: skip
        c = np.asarray(c).reshape(-1, 3)[np.repeat(np.asarray(ok), 2)]
        cs.append(c[(c[:, 0] > 0) & (c[:, 0] < 2000) & (c[:, 1] > 0) & (c[:, 1] < 2000)])
    c = np.concatenate(cs)
    c = c + np.random.default_rng(seed + 1).normal(size=c.shape) * (NOISE, NOISE, 0.002)
    peaks = {"sc": c[:, 0], "fc": c[:, 1], "omega": c[:, 2], "dty": np.zeros(len(c)), "row": np.zeros(len(c), int)}
    return ubi, peaks, pars


def _centre_tol(orient: np.ndarray, n_grains: int) -> float:
    """Five standard errors of a grain's centre (um): a centre moves each of its peaks on the detector at most
    one-to-one in each coordinate, so from n peaks of NOISE px noise its error is about NOISE x pixel / sqrt(n)."""
    n = np.bincount(orient, minlength=n_grains).min()
    return 5 * NOISE * TRUE["y_size"] / np.sqrt(n)


class TestCalibrateGrains(unittest.TestCase):
    def test_box_beam_grains(self):
        """Grains at different heights and places (a box beam): from every centre at 0 and a wrong geometry, the fit
        returns to the geometry and the centres, their mean height at the beam's (cal-rot-gauge)."""
        t_true = np.array([[40.0, -25.0, 30.0], [-35.0, 10.0, -20.0], [15.0, 45.0, 5.0], [-10.0, -40.0, -15.0]])
        ubi, peaks, true = _grains(t_true)  # mean height 0: the beam's, so the true geometry is the gauge's
        start = dict(true, distance=true["distance"] * 1.002, y_center=true["y_center"] + 0.5, tilt_y=-0.001)
        res = fit.calibrate_grains(peaks, ubi, np.zeros_like(t_true), start, FREE, tols=(0.05, 0.025, 0.01),
                                   log=lambda _: None)  # fmt: skip
        err = np.sqrt(np.diag(res["cov"]))
        for k, e in zip(FREE, err):
            self.assertLess(abs(res["pars"][k] - true[k]), 5 * e, k)
        np.testing.assert_allclose(res["t"], t_true, atol=_centre_tol(res["matched"]["orient"], 4))
        # the convention: the last height is minus the others' sum, so the mean is zero to the sum's rounding
        self.assertLessEqual(abs(float(res["t"][:, 2].mean())), len(t_true) * EPS * np.abs(res["t"][:, 2]).max())
        self.assertGreater(len(res["matched"]["index"]), 0.9 * len(peaks["sc"]))
        self.assertTrue(res["determined"])  # cal-rot-determines

    def test_one_crystal_held_height(self):
        """One crystal in a narrow beam (the silicon cube): its height held at 0, its place across the axis fitted."""
        t_true = np.array([[7.0, 4.0, 0.0]])
        ubi, peaks, true = _grains(t_true, seed=8)
        start = dict(true, distance=true["distance"] * 1.001, z_center=true["z_center"] - 0.3)
        res = fit.calibrate_grains(peaks, ubi, np.zeros_like(t_true), start, FREE, heights=False, log=lambda _: None)
        err = np.sqrt(np.diag(res["cov"]))
        for k, e in zip(FREE, err):
            self.assertLess(abs(res["pars"][k] - true[k]), 5 * e, k)
        np.testing.assert_allclose(res["t"][0, :2], t_true[0, :2], atol=_centre_tol(res["matched"]["orient"], 1))
        self.assertEqual(float(res["t"][0, 2]), 0.0)
        self.assertTrue(res["determined"])  # cal-rot-determines: one crystal, its height held

    def test_offsets(self):
        """Every stage offset offered (cal-offsets-select): the wedge (NSCOPE's tilt_y) is freed and recovered; tilt_x
        (ImageD11's chi, a gauge with the detector's tilt_x), rot (omega's offset), dty and the stages above are held."""
        t_true = np.array([[7.0, 4.0, 0.0]])
        ubi, peaks, true = _grains(t_true, seed=8, wedge=0.01)
        start = fit.base_pars(TRUE, nscope_gonio(), 0.0)  # the wedge at 0
        stages = tuple(s["name"] for s in nscope()["stages"])
        lines = []
        res = fit.calibrate_grains(peaks, ubi, np.zeros_like(t_true), start, FREE, heights=False, offsets=stages,
                                   log=lines.append)  # fmt: skip
        self.assertEqual(res["free"], (*FREE, fit.OFFSET + "tilt_y"))
        err = dict(zip(res["free"], np.sqrt(np.diag(res["cov"]))))
        self.assertLess(abs(res["pars"][fit.OFFSET + "tilt_y"] - 0.01), 5 * err[fit.OFFSET + "tilt_y"])
        for k in FREE:
            self.assertLess(abs(res["pars"][k] - true[k]), 5 * err[k], k)
        np.testing.assert_array_equal(res["pars"]["stage_offsets"], true["stage_offsets"] * 0
                                      + np.where(np.array(stages) == "tilt_y", res["pars"][fit.OFFSET + "tilt_y"], 0.0))  # fmt: skip
        np.testing.assert_allclose(res["pars"]["frame"]["R_L"], true["frame"]["R_L"],
                                   atol=5 * np.radians(err[fit.OFFSET + "tilt_y"]))  # fmt: skip
        held = [ln for ln in lines if ln.startswith("offset of tilt_x: held")]
        self.assertEqual(len(held), 1)
        self.assertIn("trades with tilt_x", held[0])  # the detector's tilt_x
        for k in ("dty", "rot", "px", "py", "pz"):
            self.assertEqual(sum(ln.startswith(f"offset of {k}: held") for ln in lines), 1, k)
        self.assertTrue(res["determined"])


class TestCalibrate(unittest.TestCase):
    def test_recovers_geometry(self):
        """From a wrong geometry and a turned crystal, the fit returns to the true geometry within its error bars."""
        B, _, ubi, peaks, true = _crystal()
        grid_o = np.full((9, 1), -1, np.int32)
        grid_o[4] = 0  # one voxel, on the rotation axis, of a 3 x 3 grid
        grid_w = (grid_o >= 0).astype(float)
        start = dict(true, distance=true["distance"] * 1.005, wavelength=true["wavelength"] * 0.995,
                     y_center=true["y_center"] + 1.0, z_center=true["z_center"] - 1.0, tilt_x=0.0,
                     tilt_y=-0.0005, tilt_z=0.003)  # fmt: skip
        turned = np.linalg.inv(np.asarray(jax.vmap(fit._deform)(jnp.asarray(ubi[None]),
                                                                    jnp.asarray([[1e-3, 0.0, 0.0]]))))  # fmt: skip
        res = fit.calibrate(peaks, np.linalg.inv(turned), grid_o, grid_w, 10.0, start, FREE,
                            tols=(0.1, 0.05, 0.025), log=lambda _: None)  # fmt: skip
        self.assertGreater(len(res["matched"]["index"]), 0.9 * len(peaks["sc"]))
        err = np.sqrt(np.diag(res["cov"]))
        for k, e in zip(FREE, err):  # the wavelength among them
            self.assertLess(abs(res["pars"][k] - true[k]), 5 * e, k)
        self.assertTrue(res["determined"])

        st = fit.strain_left(peaks, res["matched"], res["ubi"], B, res["pars"], res["sig"], log=lambda _: None)
        # a peak measures strain along its g to d(2theta) / (2 tan theta), with d(2theta) = NOISE x pixel / distance;
        # its six components share the peaks' information: five standard errors of sqrt(6 / sum((2 tan / d)^2))
        d_star = np.linalg.norm(res["matched"]["hkl"] @ np.linalg.inv(ubi).T, axis=1)
        tan = np.tan(np.arcsin(d_star * true["wavelength"] / 2))
        d2t = NOISE * TRUE["y_size"] / TRUE["distance"]
        self.assertLess(np.abs(st["strain"][0]).max(), 5 * np.sqrt(6 / np.sum((2 * tan / d2t) ** 2)))

    def test_recovers_translation(self):
        """A crystal 8 um off the axis: with t_x, t_y free (cal-translation) the fit finds them and the geometry within
        its error bars, from a start on the axis."""
        t = (6.0, -4.0)
        _, _, ubi, peaks, true = _crystal(t)
        start = dict(true, distance=true["distance"] * 1.001, y_center=true["y_center"] + 0.3, tilt_y=-0.0012)
        free = FREE + fit.TRANSLATION
        res = fit.calibrate(peaks, ubi[None], np.zeros((1, 1), np.int32), np.ones((1, 1)), 100.0, start, free,
                            tols=(0.1, 0.05, 0.025), log=lambda _: None)  # fmt: skip
        err = np.sqrt(np.diag(res["cov"]))
        truth = dict(true, t_x=t[0], t_y=t[1])
        for k, e in zip(free, err):
            self.assertLess(abs(res["pars"][k] - truth[k]), 5 * e, k)
        self.assertLess(5 * max(err[-2:]), min(abs(t[0]), abs(t[1])))  # determined: the offset is beyond 5 sigma

    def test_geometry_stored_as_tables(self):
        """A stage file's geometry is a parameter file's tables, read back as written; the calibrant's translation is
        not instrument geometry and is left out."""
        import os
        import tempfile

        import h5py

        from anri.calib.stages import read_geometry, write_geometry
        from anri.io import params
        from anri.io.provenance import write_provenance

        pars = dict(fit.base_pars(TRUE), t_x=6.0, t_y=-4.0, lattice=1.001)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x_rings.h5")
            with h5py.File(path, "w") as h:
                write_provenance(h, "rings", None, {}, {})
                write_geometry(h, pars, "eiger", (2162, 2068), pars["lattice"])
            geo = read_geometry(path)
            with h5py.File(path, "w") as h:  # an older file: ImageD11's parameters as attributes
                write_provenance(h, "rings", None, {}, {})
                h.create_group("geometry").attrs.update(TRUE)
            with self.assertRaisesRegex(ValueError, "older rings stage"):
                read_geometry(path)
        self.assertEqual(sorted(geo["tables"]), ["beam", "detector"])
        self.assertEqual(geo["tables"]["detector"], {"eiger": params.detector_table(pars, (2162, 2068), "fitted")})
        self.assertEqual((geo["detector"], geo["lattice_scale"]), ("eiger", 1.001))
        self.assertEqual({k: geo["pars"][k] for k in TRUE}, {**TRUE, "wedge": 0.0, "chi": 0.0})
        self.assertEqual((geo["pars"]["t_x"], geo["pars"]["t_y"]), (0.0, 0.0))

    def test_lattice_and_wavelength_not_both(self):
        _, _, ubi, peaks, true = _crystal()
        with self.assertRaises(ValueError):
            fit.calibrate(peaks, ubi[None], np.zeros((1, 1), np.int32), np.ones((1, 1)), 10.0, true,
                          ("wavelength", "lattice"))  # fmt: skip


class TestDiagnostics(unittest.TestCase):
    def test_split_strain_unfitted(self):
        """Orientations not fitted (NaN) are left out of the means; none fitted gives NaN (values:
        tests/theory/test_calibration.py::test_split_strain_code)."""
        E = np.zeros((3, 3, 3))
        E[2] = np.nan
        s = fit.split_strain(E, np.array([10, 30, 50]))
        self.assertEqual(s["fitted"].tolist(), [True, True, False])
        self.assertEqual(s["mean_hydrostatic"], 0.0)
        self.assertTrue(np.isnan(fit.split_strain(E[2:], np.array([5]))["mean_hydrostatic"]))

    def test_occupancy_kept(self):
        """occupancy_kept applies the stage's cut: a voxel keeps its share above min_occ x the largest."""
        from anri.calib.diagnostics import occupancy_kept

        f = np.array([[1.0, 0.001], [0.5, 0.5], [0.0, 0.0], [0.004, 0.0]])
        k = occupancy_kept({"f": f, "nr": 2}, 0.01)
        np.testing.assert_allclose(k["share"].ravel(), [1 / 1.001, 1.0, np.nan, 0.0])
        self.assertEqual((k["pairs_kept"], k["pairs"], k["voxels"]), (3, 5, 2))

    def test_residual_trends(self):
        """Residuals over sig, binned against omega, azimuth (about the fitted centre) and dty."""
        from anri.calib.diagnostics import residual_trends

        n = 400
        rng = np.random.default_rng(1)
        omega = np.linspace(0, 180, n)
        mt = {"residual": np.stack([np.full(n, 0.2), omega / 180 * 0.4, np.zeros(n)], 1), "omega": omega,
              "dty": rng.uniform(-5, 5, n), "sc": np.full(n, 1100.0), "fc": np.full(n, 1000.0)}  # fmt: skip
        tr = residual_trends({"matched": mt, "sig": np.array([0.1, 0.2, 1.0]),
                              "geometry": {"z_center": 1000.0, "y_center": 1000.0}}, n_bins=4)  # fmt: skip
        np.testing.assert_allclose(tr["r"][:, 0], 2.0)
        np.testing.assert_allclose(tr["against"]["azimuth"], 90.0)
        # a residual of 0.4 * omega / 180 over sig 0.2: omega / 90. A bin's points are evenly spaced (step s) and
        # reach to within s of each edge, so their median is within s / 2 of the bin's centre
        s = omega[1] - omega[0]
        np.testing.assert_allclose(tr["medians"]["omega"][:, 1], tr["centres"]["omega"] / 90,
                                   atol=s / 2 / 90 + 8 * EPS)  # fmt: skip


class TestRunCommand(unittest.TestCase):
    def test_parses_back(self):
        """run_command gives every option a calibration recorded, and the command line parses each one back."""
        import inspect
        import os
        import shlex
        import tempfile

        import h5py

        from anri.calib.__main__ import parse_args
        from anri.calib.stages import run_command, stage_fit
        from anri.io.provenance import write_provenance

        values = {"peaks": "/data/a b/pks.h5", "free": ["distance", "y_center", "lattice"], "tols": [0.2, 0.05], "n_iter": 7, "min_occ": 0.05}  # fmt: skip
        params = inspect.signature(stage_fit).parameters
        opts = {k: values.get(k, p.default) for k, p in params.items()
                if p.kind == p.KEYWORD_ONLY and k not in ("command", "log")}  # fmt: skip
        opts = {k: list(v) if isinstance(v, tuple) else v for k, v in opts.items()}  # as stage_fit records them
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "x_fit.h5")
            with h5py.File(source, "w") as h:
                write_provenance(h, "fit", None, {}, {})
            for name, out in (("x_calib.h5", None), ("other.h5", "other.h5")):
                path = os.path.join(tmp, name)
                with h5py.File(path, "w") as h:
                    write_provenance(h, "calib", source, opts, {})
                args = parse_args(shlex.split(run_command(path))[3:])
                self.assertEqual(args.command, "fit")
                self.assertEqual(args.source, source)
                self.assertEqual(args.out, None if out is None else path)
                self.assertEqual(args.peaks, opts["peaks"])
                self.assertEqual((args.free, args.tols), (opts["free"], opts["tols"]))
                for k in ("n_iter", "clip", "min_occ", "min_peaks"):
                    self.assertEqual(getattr(args, k), opts[k], msg=k)

    def test_rings_parses_back(self):
        """run_command gives every option a rings file recorded, and the command line parses each one back."""
        import inspect
        import os
        import shlex
        import tempfile

        import h5py

        from anri.calib.__main__ import parse_args
        from anri.calib.stages import run_command, stage_rings
        from anri.io.provenance import write_provenance

        values = {"parfile": "start/geometry.toml", "phase": "Si", "detector_mask": "/m/mask.edf",
                  "scans": 5, "threshold": 2.0, "free": ["distance"],
                  "tols": [0.3, 0.1], "n_iter": 12, "n_eta": 180, "clip": 3.0, "merge": 2e-4, "search": False,
                  "max_shift": 50.0, "span": [0.8, 1.2]}  # fmt: skip
        params = inspect.signature(stage_rings).parameters
        opts = {k: values.get(k, p.default) for k, p in params.items()
                if p.kind == p.KEYWORD_ONLY and k not in ("command", "log")}  # fmt: skip
        opts = {k: list(v) if isinstance(v, tuple) else v for k, v in opts.items()}  # as stage_rings records them
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "si_rings.h5")
            with h5py.File(path, "w") as h:
                write_provenance(h, "rings", None, {"source": "si.edf", **opts},
                                 {"dataset_file": "", "image": "/x/si.edf", "parfile": "/x/start/geometry.toml"})  # fmt: skip
            args = parse_args(shlex.split(run_command(path))[3:])
        self.assertEqual((args.command, args.source, args.out), ("rings", "/x/si.edf", path))
        self.assertEqual(args.parfile, "/x/start/geometry.toml")  # as resolved: absolute
        self.assertEqual((args.detector_mask, args.span), (opts["detector_mask"], opts["span"]))
        self.assertEqual((args.free, args.tols), (opts["free"], opts["tols"]))
        self.assertIs(args.search, False)
        for k in ("phase", "scans", "threshold", "n_iter", "n_eta", "clip", "merge", "max_shift"):
            self.assertEqual(getattr(args, k), opts[k], msg=k)


class TestChain(unittest.TestCase):
    def test_rings_to_calibration(self):
        """pars.json names its calibration; the histogram stage links it; commands remakes the whole chain."""
        import os
        import shlex
        import tempfile

        import h5py

        import anri.calib.__main__ as calib_cli
        import anri.index.__main__ as index_cli
        import anri.io.imaged11 as io
        from anri.calib.stages import commands, write_geometry, write_pars
        from anri.index.stages import STAGES, _pars_source
        from anri.io.provenance import chain, read_provenance, write_provenance

        cell = {"cell__a": 5.43, "cell__b": 5.43, "cell__c": 5.43, "cell_alpha": 90.0, "cell_beta": 90.0,
                "cell_gamma": 90.0, "cell_lattice_[P,A,B,C,I,F,R]": 227}  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            start = io.write_pars(os.path.join(tmp, "start"), TRUE, {"Si": cell})
            self.assertIsNone(io.read_pars_source(start))  # written from no stage file
            rings_file = os.path.join(tmp, "si_x_rings.h5")
            with h5py.File(rings_file, "w") as h:
                write_provenance(h, "rings", None, {"source": "x.h5", "tols": [0.2, 0.1], "span": [0.7, 1.4]},
                                 {"dataset_file": "/d/si_x_dataset.h5", "image": "", "parfile": start, "phase": "Si",
                                  "space_group": 227, "lattice": [5.43] * 3 + [90.0] * 3})  # fmt: skip
                write_geometry(h, TRUE, "eiger", None, 1.0)
            parfile = write_pars(rings_file, os.path.join(tmp, "rings_pars"))
            self.assertFalse(os.path.exists(os.path.join(tmp, "rings_pars", "Si.cif")))  # read from a .par: no CIF
            self.assertEqual(io.read_pars_source(parfile)["file"], os.path.abspath(rings_file))
            self.assertEqual(io.read_pars_json(parfile)[1], "Si")  # ImageD11's entries are unchanged
            logged = []
            self.assertEqual(_pars_source(parfile, logged.append), os.path.abspath(rings_file))
            # the indexer's chain, its histogram made from those parameters, then the calibration on its fit
            source = _pars_source(parfile, logged.append)
            first = {"analysisroot": "/d", "sample": "si", "dataset": "x", "parfile": parfile}
            for stage in STAGES[:4]:
                path = os.path.join(tmp, f"si_x_{stage}.h5")
                with h5py.File(path, "w") as h:
                    if stage == "histogram":
                        write_provenance(h, stage, source, first, {"parfile": parfile})
                    elif stage == "filter":  # a filter records its fit's cap; a fit, its levels
                        write_provenance(h, stage, source, {"rtol": 1e-6}, {"iterations": "until converged"})
                    else:
                        write_provenance(h, stage, source, {"levels": 0} if stage == "fit" else {}, {})
                source = path
            calib_file = os.path.join(tmp, "si_x_calib.h5")
            with h5py.File(calib_file, "w") as h:
                write_provenance(h, "calib", source, {"tols": [0.1, 0.05]}, {})
            self.assertEqual(chain(calib_file)[-1], os.path.abspath(rings_file))
            cmds = commands(calib_file)
            self.assertEqual(len(cmds), 4)
            rings = calib_cli.parse_args(shlex.split(cmds[0])[3:])
            self.assertEqual((rings.command, rings.source, rings.out), ("rings", "/d/si_x_dataset.h5", rings_file))
            self.assertEqual(shlex.split(cmds[1])[3:], ["pars", rings_file, os.path.dirname(parfile)])
            run = index_cli.parse_args(shlex.split(cmds[2])[3:])  # the indexer's options only, not the rings'
            self.assertEqual((run.command, run.parfile, run.outdir, run.levels), ("run", parfile, tmp, 0))
            fit_cmd = calib_cli.parse_args(shlex.split(cmds[3])[3:])
            self.assertEqual((fit_cmd.command, fit_cmd.source), ("fit", source))
            # parameters written as an anri parameter file: remade by params, to that file
            toml = os.path.join(tmp, "si.toml")
            with h5py.File(os.path.join(tmp, "si_x_histogram.h5"), "a") as h:
                h["provenance/resolved"].attrs["parfile"] = toml
            cmds = commands(calib_file)
            self.assertEqual(shlex.split(cmds[1])[3:], ["params", rings_file, toml])
            self.assertEqual(calib_cli.parse_args(shlex.split(cmds[1])[3:]).out, toml)
            # remade since the parameters were written: not linked
            with h5py.File(rings_file, "w") as h:
                write_provenance(h, "rings", None, {}, {})
            self.assertIsNone(_pars_source(parfile, logged.append))
            self.assertIn("remade since", logged[-1])
            os.remove(rings_file)
            self.assertIsNone(_pars_source(parfile, logged.append))
            self.assertIn("not there", logged[-1])
            self.assertEqual(read_provenance(calib_file)["stage"], "calib")


def _toml(path: str) -> dict:
    from anri.io import params

    with open(path, "rb") as f:
        return params.tomllib.load(f)


class TestWriteCif(unittest.TestCase):
    def test_pars_write_the_phase_cif(self):
        """pars writes the phase's CIF, from the text the stage recorded, with its lattice scaled by the fitted scale."""
        import os
        import tempfile
        import warnings

        import h5py

        import anri.io.imaged11 as io
        from anri.calib.stages import write_geometry, write_pars
        from anri.io import phases
        from anri.io.provenance import write_provenance

        warnings.simplefilter("ignore")
        cif = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif", "Si.cif")
        with tempfile.TemporaryDirectory() as tmp:
            loaded = phases.load({"Si": cif})
            lp = loaded["Si"]["lattice"]
            calib_file = os.path.join(tmp, "si_calib.h5")
            with h5py.File(calib_file, "w") as h:
                write_provenance(h, "rings", None, {}, {"phase": "Si", "space_group": 227, "lattice": list(lp)})
                phases.write(h, loaded)
                write_geometry(h, TRUE, "eiger", None, 1.001)
            parfile = write_pars(calib_file, os.path.join(tmp, "pars"))
            back = phases.load({"Si": os.path.join(tmp, "pars", "Si.cif")})["Si"]
            cell = io.read_par(os.path.join(tmp, "pars", "Si.par"))
        want = lp * np.r_[1.001, 1.001, 1.001, 1, 1, 1]
        np.testing.assert_allclose(back["lattice"], want, rtol=4 * np.finfo(float).eps)
        self.assertEqual(back["space_group"], 227)
        self.assertEqual(io.lattice_from_cell(cell)[1], 227)
        self.assertTrue(parfile.endswith("pars.json"))

    def test_write_params(self):
        """Calibrations written by tier (stand-in calibration files, nothing fitted): each group in a new variant of its
        tier's file, with its su, correlation, partners and held values (their fits); a start from ImageD11's files
        refused; a detector fit's bandwidth, convergence and psf to the beam, optics and detector at the energy, and
        with hold only the rest, holding the first's; read back, its geometry."""
        import os
        import tempfile

        import h5py

        import anri.io.imaged11 as io
        from anri.calib.stages import write_geometry, write_params
        from anri.io import params
        from anri.io.provenance import read_provenance, write_provenance

        free = ["distance", "y_center", "z_center", "wavelength"]
        cov = np.diag([4.0, 1e-4, 4e-4, 1e-10])
        cov[0, 3] = cov[3, 0] = 1.6e-5  # distance with wavelength: not written (two tiers)
        cov[1, 2] = cov[2, 1] = 1e-4 * 0.5 * 2  # y and z centres, correlation 0.5
        with tempfile.TemporaryDirectory() as tmp:
            # the start: the detector and the beam, each in its tier's file
            t = io.import_pars(TRUE, "um", "eiger")
            for name, tables in (("s_setup", {"detector": t["detector"]}), ("s_beam", {"beam": t["beam"]})):
                with open(os.path.join(tmp, f"{name}.toml"), "w") as f:
                    f.write(params.dumps_tables(tables))
            start = os.path.join(tmp, "s.toml")
            with open(start, "w") as f:
                f.write('base = ["s_setup.toml", "s_beam.toml"]\n')

            def calib_file(name: str, parfile: str, stage: str = "rings", fit_free: list = free) -> str:
                path = os.path.join(tmp, name)
                with h5py.File(path, "w") as h:
                    write_provenance(h, stage, None, {}, {"parfile": parfile, "phase": "Si", "space_group": 227,
                                                          "lattice": [5.43] * 3 + [90.0] * 3})  # fmt: skip
                    write_geometry(h, TRUE, "eiger", None, 1.0)
                    h["free"] = np.array(fit_free, dtype="S")
                    idx = [free.index(k) for k in fit_free]
                    h["cov"] = cov[np.ix_(idx, idx)]
                return path

            def path(name: str) -> str:
                return os.path.join(tmp, name)

            old = calib_file("o_rings.h5", io.write_pars(path("imaged11"), TRUE, {}))
            with self.assertRaisesRegex(ValueError, "older rings stage"):
                write_params(old, path("x.toml"))  # started from ImageD11's files: an older stage's
            first = calib_file("a_rings.h5", start)
            whole = write_params(first, path("a.toml"))
            fid = read_provenance(first)["id"]
            # each group a variant of the start's file of its tier, based on it; a.toml on the start and the variants
            self.assertEqual(sorted(_toml(path("s_setup_a_rings.toml"))), ["base", "detector"])
            self.assertEqual(_toml(path("s_beam_a_rings.toml"))["base"], ["s_beam.toml"])
            self.assertEqual(_toml(whole)["base"], ["s.toml", "s_setup_a_rings.toml", "s_beam_a_rings.toml"])
            tables = params.load(whole)["tables"]
            pose = tables["detector"]["eiger"]["pose"]
            self.assertEqual((pose["group"]["fitted"], pose["group"]["id"]), (os.path.abspath(first), fid))
            self.assertEqual(pose["group"]["partners"], ["beam.wavelength"])
            self.assertEqual(tables["beam"]["group"]["partners"],
                             ["detector.eiger.pose.distance", "detector.eiger.pose.centre", "detector.eiger.pose.tilts"])  # fmt: skip
            self.assertEqual(pose["group"]["held"], {f"detector.eiger.pose.tilts[{i}]": fid for i in range(3)})
            self.assertEqual(pose["distance"]["su"], 2.0)
            self.assertEqual(pose["centre"]["su"], [0.02, 0.01])  # z, y
            self.assertNotIn("su", pose["tilts"])  # held whole
            # (c + c^T) / (2 su su): four roundings of 0.5
            np.testing.assert_allclose(pose["correlation"], [[1, 0, 0], [0, 1, 0.5], [0, 0.5, 1]], atol=4 * EPS * 0.5)
            corr = np.asarray(pose["correlation"])  # as written: exactly symmetric, unit diagonal (par-corr)
            np.testing.assert_array_equal(corr, corr.T)
            np.testing.assert_array_equal(np.diag(corr), 1.0)
            self.assertEqual(tables["beam"]["wavelength"]["su"], 1e-5)
            got = params.load_geometry(whole)["pars"]  # the fitted geometry, as the calibration stored it
            self.assertEqual({k: got[k] for k in TRUE}, TRUE)

            # from that file: each group a variant of its tier's file, based on it; b.toml on a.toml and the variants
            second = calib_file("b_rings.h5", whole)
            on_top = write_params(second, path("b.toml"))
            self.assertEqual(_toml(on_top)["base"],
                             ["a.toml", "s_setup_a_rings_b_rings.toml", "s_beam_a_rings_b_rings.toml"])  # fmt: skip
            self.assertEqual(_toml(path("s_setup_a_rings_b_rings.toml"))["base"], ["s_setup_a_rings.toml"])
            loaded = params.load(on_top)
            self.assertEqual(loaded["tables"]["detector"]["eiger"]["pose"]["group"]["fitted"], os.path.abspath(second))
            self.assertEqual(len(loaded["files"]), 9)  # each read once: b, a, s and their tiers' files
            with self.assertRaises(FileExistsError):
                write_params(second, path("b2.toml"))  # its variants exist: never overwritten
            from anri.index.stages import _pars_source

            self.assertEqual(_pars_source(on_top, print), os.path.abspath(second))  # the histogram's source
            # the first fit's pose with the second's wavelength: partners from two fits, refused unless accepted
            with open(path("mixed.toml"), "w") as f:
                f.write('base = ["a.toml", "s_beam_a_rings_b_rings.toml"]\n')
            with self.assertRaisesRegex(ValueError, "detector.eiger.pose.distance was fitted with beam.wavelength"):
                params.load(path("mixed.toml"))
            with open(path("accepted.toml"), "w") as f:
                f.write('base = ["a.toml", "s_beam_a_rings_b_rings.toml"]\naccept = ["detector.eiger.pose.distance", '
                        '"beam.wavelength"]\n')  # fmt: skip
            self.assertEqual(len(params.load(path("accepted.toml"))["accepted"]), 2)

            # a rotation on a block naming the sensor and the lens, its wavelength held (the Al rotation's: b's)
            with open(path("eiger_72keV.toml"), "w") as f:
                f.write('[detector.eiger.sensor]\nthickness = { value = 750.0, unit = "um", source = "nominal" }\n'
                        'absorption = { value = 431.0, unit = "um", source = "nominal" }\n')  # fmt: skip
            with open(path("al_crl.toml"), "w") as f:
                f.write("[optics.al_crl]\nlenses = 275\n")
            with open(path("blk.toml"), "w") as f:
                f.write('base = ["b.toml", "eiger_72keV.toml", "al_crl.toml"]\n')
            rot = calib_file("c_rotation.h5", path("blk.toml"), "rotation", free[:3])
            rot_toml = write_params(rot, path("c.toml"))
            bid = read_provenance(second)["id"]
            pose = params.load(rot_toml)["tables"]["detector"]["eiger"]["pose"]
            self.assertEqual(pose["group"]["partners"], [])
            self.assertEqual(pose["group"]["held"]["beam.wavelength"], bid)

            # a detector fit on it: the bandwidth, convergence and psf to the beam, optics and detector at the energy
            def detector_file(name: str, parfile: str, hold: list) -> str:
                fit = {"core": 0.29, "wing": 1.28, "fraction": 0.32, "bandwidth": 3e-4, "ky": 6e-5, "kz": 7e-5}
                with h5py.File(path(name), "w") as h:
                    write_provenance(h, "detector", rot, {}, {"parfile": parfile, "detector": "eiger",
                                                              "optics": "al_crl", "hold": hold})  # fmt: skip
                    g = h.create_group("fit")
                    for k, v in fit.items():
                        g.attrs[k], g.attrs[k + "_se"] = v, (0.0 if k in hold else v / 100)
                    corr = np.eye(7)
                    corr[1, 3] = corr[3, 1] = -0.75  # ky with the core: not written (two tiers)
                    corr[0, 1] = corr[1, 0] = 0.4
                    g["correlation"] = corr
                return path(name)

            with self.assertRaisesRegex(ValueError, "give the parameter file written from that rotation"):
                write_params(detector_file("d0_detector.h5", path("blk.toml"), []), path("d0.toml"))
            det = detector_file("d_detector.h5", rot_toml, [])
            det_toml = write_params(det, path("d.toml"))
            did = read_provenance(det)["id"]
            self.assertEqual(_toml(det_toml)["base"],
                             ["c.toml", "s_beam_a_rings_b_rings_d_detector.toml", "al_crl_d_detector.toml",
                              "eiger_72keV_d_detector.toml"])  # fmt: skip
            loaded = params.load(det_toml)["tables"]
            r = params.response(loaded)
            self.assertEqual((r["psf"], r["psf_wing"], r["optics"]), (0.29, (0.32, 1.28), "al_crl"))
            self.assertAlmostEqual(r["bandwidth"], 2.3548 * 3e-4)
            self.assertEqual(tuple(r["convergence"]), (6e-5, 7e-5))
            conv = loaded["optics"]["al_crl"]
            self.assertEqual(conv["lenses"], 275)  # the lens's description, from the file it varies
            self.assertEqual(conv["group"]["partners"], ["beam.bandwidth", "detector.eiger.psf.core",
                                                         "detector.eiger.psf.wing", "detector.eiger.psf.fraction"])  # fmt: skip
            held = conv["group"]["held"]
            self.assertEqual(held["detector.eiger.sensor.absorption"], {"value": 431.0, "unit": "um", "source": "nominal"})
            self.assertEqual(held["beam.wavelength"], bid)
            self.assertFalse([q for q in held if ".pose." in q])  # the rotation's pose read, not held
            # the beam's bandwidth a group beside the wavelength, which keeps its own
            fits = {g["id"]: sorted(g["quantities"]) for g in params.groups(loaded["beam"])}
            self.assertEqual(fits, {bid: ["wavelength"], did: ["bandwidth"]})
            names = params.load(det_toml)["origins"]
            self.assertFalse([n for n in names if n.endswith(".length")])  # the crystal's: never written

            # with the point spread and bandwidth held: the convergence alone, holding the first fit's
            held_fit = detector_file("e_detector.h5", det_toml, ["psf", "bandwidth"])
            e_toml = write_params(held_fit, path("e.toml"))
            loaded = params.load(e_toml)["tables"]
            conv = loaded["optics"]["al_crl"]
            self.assertEqual(conv["group"]["id"], read_provenance(held_fit)["id"])
            self.assertEqual(conv["group"]["partners"], [])
            self.assertEqual({q: conv["group"]["held"][q] for q in ("beam.bandwidth", "detector.eiger.psf.core")},
                             {"beam.bandwidth": did, "detector.eiger.psf.core": did})  # fmt: skip
            self.assertEqual(loaded["detector"]["eiger"]["psf"]["group"]["id"], did)
            self.assertIn(f"fit {did}", params.fits(e_toml))
            # the path length held too (the crystal's, at its size): the same groups, and no length recorded as held
            f_toml = write_params(detector_file("f_detector.h5", det_toml, ["psf", "bandwidth", "length"]),
                                  path("f.toml"))  # fmt: skip
            conv = params.load(f_toml)["tables"]["optics"]["al_crl"]
            self.assertFalse([q for q in conv["group"]["held"] if q.endswith(".length")])
            self.assertIn("beam.bandwidth", conv["group"]["held"])


if __name__ == "__main__":
    unittest.main()


class TestDetectorEtacut(unittest.TestCase):
    def test_axial(self):
        """The detector stage's etacut leaves out the peaks near the rotation axis: straight above the beam centre
        (|sin eta| 0), and 40 px aside 500 px up (~0.08), not one level with it (1), nor any without a cut above 0."""
        from anri.calib.stages import _axial

        pars = {"y_size": 50.0, "z_size": 50.0, "o11": 1.0, "o12": 0.0, "o21": 0.0, "o22": -1.0,
                "distance": 2.0e5, "y_center": 1024.0, "z_center": 1024.0, "tilt_x": 0.0, "tilt_y": 0.0,
                "tilt_z": 0.0, "wavelength": 0.23}  # fmt: skip
        sc = np.array([1524.0, 1024.0, 1524.0])
        fc = np.array([1024.0, 1524.0, 1064.0])
        np.testing.assert_array_equal(_axial(sc, fc, pars, 0.1), [True, False, True])
        np.testing.assert_array_equal(_axial(sc, fc, pars, 0.05), [True, False, False])
