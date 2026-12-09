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
                         jnp.zeros(len(h)), jax.tree_util.tree_map(jnp.float64, pars))  # fmt: skip
    c = np.asarray(c).reshape(-1, 3)[np.repeat(np.asarray(ok), 2)]
    c = c[(c[:, 0] > 0) & (c[:, 0] < 2000) & (c[:, 1] > 0) & (c[:, 1] < 2000)]
    rng = np.random.default_rng(4)
    c = c + rng.normal(size=c.shape) * (0.05, 0.05, 0.002)  # centroid noise: pixels, pixels, degrees
    peaks = {"sc": c[:, 0], "fc": c[:, 1], "omega": c[:, 2], "dty": np.zeros(len(c)), "row": np.zeros(len(c), int)}
    return B, U, ubi, peaks, pars


def _grains(t: np.ndarray, seed: int = 5) -> tuple:
    """Silicon-like grains at random orientations and centres t [G, 3] (sample frame), their peaks in one rotation."""
    B = np.asarray(lpars_to_B(np.array([5.43, 5.43, 5.43, 90.0, 90.0, 90.0])))
    U = random_rotations(len(t), np.random.default_rng(seed))
    ubi = np.linalg.inv(U @ B)
    h = np.stack(np.meshgrid(*[np.arange(-5, 6)] * 3, indexing="ij"), -1).reshape(-1, 3)
    h = h[np.all(h % 2 == h[:, :1] % 2, 1) & np.any(h != 0, 1)].astype(float)
    pars = fit.base_pars(TRUE, nscope_gonio(), 0.0)
    cs = []
    for g in range(len(t)):
        hg = h[np.linalg.norm(h @ np.linalg.inv(ubi[g]).T, axis=1) < 1.0]
        c, ok = fit._predict(jnp.asarray(np.repeat(ubi[g][None], len(hg), 0)), jnp.asarray(np.tile(t[g], (len(hg), 1))),
                             jnp.asarray(hg), jnp.zeros(len(hg)), jax.tree_util.tree_map(jnp.float64, pars))  # fmt: skip
        c = np.asarray(c).reshape(-1, 3)[np.repeat(np.asarray(ok), 2)]
        cs.append(c[(c[:, 0] > 0) & (c[:, 0] < 2000) & (c[:, 1] > 0) & (c[:, 1] < 2000)])
    c = np.concatenate(cs)
    c = c + np.random.default_rng(seed + 1).normal(size=c.shape) * (0.05, 0.05, 0.002)
    peaks = {"sc": c[:, 0], "fc": c[:, 1], "omega": c[:, 2], "dty": np.zeros(len(c)), "row": np.zeros(len(c), int)}
    return ubi, peaks, pars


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
        np.testing.assert_allclose(res["t"], t_true, atol=1.0)  # um: centres from 10^3 peaks, ~0.1 px noise
        self.assertAlmostEqual(float(res["t"][:, 2].mean()), 0.0, places=9)  # the convention, exactly
        self.assertGreater(len(res["matched"]["index"]), 0.9 * len(peaks["sc"]))

    def test_one_crystal_held_height(self):
        """One crystal in a narrow beam (the silicon cube): its height held at 0, its place across the axis fitted."""
        t_true = np.array([[7.0, 4.0, 0.0]])
        ubi, peaks, true = _grains(t_true, seed=8)
        start = dict(true, distance=true["distance"] * 1.001, z_center=true["z_center"] - 0.3)
        res = fit.calibrate_grains(peaks, ubi, np.zeros_like(t_true), start, FREE, heights=False, log=lambda _: None)
        err = np.sqrt(np.diag(res["cov"]))
        for k, e in zip(FREE, err):
            self.assertLess(abs(res["pars"][k] - true[k]), 5 * e, k)
        np.testing.assert_allclose(res["t"][0, :2], t_true[0, :2], atol=1.0)
        self.assertEqual(float(res["t"][0, 2]), 0.0)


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
        for k, e in zip(FREE, err):
            self.assertLess(abs(res["pars"][k] - true[k]), 5 * e, k)
        self.assertLess(abs(res["pars"]["wavelength"] / true["wavelength"] - 1), 1e-4)

        st = fit.strain_left(peaks, res["matched"], res["ubi"], B, res["pars"], res["sig"], log=lambda _: None)
        self.assertLess(np.abs(st["strain"][0]).max(), 1e-4)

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
        self.assertLess(max(err[-2:]), 1.0)  # determined to well under the offset

    def test_translation_not_written(self):
        """The calibrant's translation is not instrument geometry: imaged11_pars leaves it out."""
        out = fit.imaged11_pars(dict(fit.base_pars(TRUE), t_x=6.0, t_y=-4.0), 0.0, 0.0)
        self.assertNotIn("t_x", out)
        self.assertNotIn("t_y", out)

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
        # a residual of 0.4 * omega / 180 over sig 0.2: omega / 90
        np.testing.assert_allclose(tr["medians"]["omega"][:, 1], tr["centres"]["omega"] / 90, atol=1e-2)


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
        from anri.calib.stages import commands, write_pars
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
                g = h.create_group("geometry")
                for k, v in TRUE.items():
                    g.attrs[k] = v
                g.attrs["lattice_scale"] = 1.0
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


class TestWriteCif(unittest.TestCase):
    def test_pars_write_the_phase_cif(self):
        """pars writes the phase's CIF, from the text the stage recorded, with its lattice scaled by the fitted scale."""
        import os
        import tempfile
        import warnings

        import h5py

        import anri.io.imaged11 as io
        from anri.calib.stages import write_pars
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
                g = h.create_group("geometry")
                for k, v in TRUE.items():
                    g.attrs[k] = v
                g.attrs["lattice_scale"] = 1.001
            parfile = write_pars(calib_file, os.path.join(tmp, "pars"))
            back = phases.load({"Si": os.path.join(tmp, "pars", "Si.cif")})["Si"]
            cell = io.read_par(os.path.join(tmp, "pars", "Si.par"))
        want = lp * np.r_[1.001, 1.001, 1.001, 1, 1, 1]
        np.testing.assert_allclose(back["lattice"], want, rtol=4 * np.finfo(float).eps)
        self.assertEqual(back["space_group"], 227)
        self.assertEqual(io.lattice_from_cell(cell)[1], 227)
        self.assertTrue(parfile.endswith("pars.json"))

    def test_write_params(self):
        """A ring fit as a parameter file: its pose and wavelength as groups (su, correlation, what it held), the whole
        geometry from ImageD11's start, and only the groups, on a base, from an anri start; read back, its geometry."""
        import os
        import tempfile

        import h5py

        import anri.io.imaged11 as io
        from anri.calib.stages import write_params
        from anri.io import params
        from anri.io.provenance import read_provenance, write_provenance

        free = ["distance", "y_center", "z_center", "wavelength"]
        cov = np.diag([4.0, 1e-4, 4e-4, 1e-10])
        cov[0, 3] = cov[3, 0] = 1.6e-5  # distance with wavelength: not written (two tables)
        cov[1, 2] = cov[2, 1] = 1e-4 * 0.5 * 2  # y and z centres, correlation 0.5
        pars = {**TRUE, "chi": 0.03}  # a ring fit keeps ImageD11's chi: anri's lab turns it into the tilt_x
        with tempfile.TemporaryDirectory() as tmp:
            start = io.write_pars(os.path.join(tmp, "start"), TRUE, {})

            def rings_file(name: str, parfile: str) -> str:
                path = os.path.join(tmp, name)
                with h5py.File(path, "w") as h:
                    write_provenance(h, "rings", None, {}, {"parfile": parfile, "phase": "Si", "space_group": 227,
                                                            "lattice": [5.43] * 3 + [90.0] * 3})  # fmt: skip
                    g = h.create_group("geometry")
                    for k, v in {**pars, "lattice_scale": 1.0}.items():
                        g.attrs[k] = v
                    h["free"] = np.array(free, dtype="S")
                    h["cov"] = cov
                return path

            first = rings_file("a_rings.h5", start)
            with self.assertRaises(ValueError):
                write_params(first, os.path.join(tmp, "x.toml"))  # ImageD11's start: the detector is named
            whole = write_params(first, os.path.join(tmp, "a.toml"), "eiger")
            tables = params.load(whole)["tables"]
            pose = tables["detector"]["eiger"]["pose"]
            self.assertEqual(pose["group"]["fitted"], os.path.abspath(first))
            self.assertEqual(pose["group"]["id"], read_provenance(first)["id"])
            self.assertEqual(pose["group"]["held"], ["detector.eiger.pose.tilts[0]", "detector.eiger.pose.tilts[1]",
                                                     "detector.eiger.pose.tilts[2]"])  # fmt: skip
            self.assertEqual(pose["distance"]["su"], 2.0)
            self.assertEqual(pose["centre"]["su"], [0.02, 0.01])  # z, y
            self.assertNotIn("su", pose["tilts"])  # held whole
            np.testing.assert_allclose(pose["correlation"], [[1, 0, 0], [0, 1, 0.5], [0, 0.5, 1]], atol=1e-15)
            corr = np.asarray(pose["correlation"])  # as written: exactly symmetric, unit diagonal (par-corr)
            np.testing.assert_array_equal(corr, corr.T)
            np.testing.assert_array_equal(np.diag(corr), 1.0)
            self.assertEqual(tables["beam"]["wavelength"]["su"], 1e-5)
            got = params.load_geometry(whole)["pars"]
            _, want = io.gonio_from_pars(pars, nscope(), "rot", "dty")  # chi turned into the tilt_x
            self.assertEqual({k: got[k] for k in TRUE if k not in ("wedge",)}, {k: want[k] for k in TRUE if k != "wedge"})
            # from that file: only the groups, on it as the base
            second = rings_file("b_rings.h5", whole)
            on_top = write_params(second, os.path.join(tmp, "b.toml"))
            with open(on_top) as f:
                text = f.read()
            self.assertIn('base = ["a.toml"]', text)
            self.assertEqual(sorted(params.tomllib.loads(text)), ["base", "beam", "detector"])
            self.assertEqual(params.load(on_top)["tables"]["detector"]["eiger"]["pose"]["group"]["fitted"],
                             os.path.abspath(second))  # fmt: skip
            with self.assertRaises(FileExistsError):
                write_params(second, on_top)
            from anri.index.stages import _pars_source

            self.assertEqual(_pars_source(on_top, print), os.path.abspath(second))  # the histogram's source

            # a fit of the detector's response, on that file: its point spread as the detector's psf group, the
            # bandwidth (a FWHM) and convergence as the beam's
            resp = os.path.join(tmp, "c_detector.h5")
            fit = {"core": 0.29, "wing": 1.28, "fraction": 0.32, "bandwidth": 3e-4, "ky": 6e-5, "kz": 7e-5}
            with h5py.File(resp, "w") as h:
                write_provenance(h, "detector", None, {}, {"parfile": whole, "detector": "eiger",
                                                           "sensor": [111.0, 750.0]})  # fmt: skip
                g = h.create_group("fit")
                for k, v in fit.items():
                    g.attrs[k], g.attrs[k + "_se"] = v, v / 100
            psf_file = write_params(resp, os.path.join(tmp, "c.toml"))
            loaded = params.load(psf_file)["tables"]
            psf = loaded["detector"]["eiger"]["psf"]
            self.assertEqual(psf["group"]["held"], ["detector.eiger.sensor"])
            self.assertEqual({k: params.response(loaded)[k] for k in ("psf", "psf_wing")},
                             {"psf": 0.29, "psf_wing": (0.32, 1.28)})  # fmt: skip
            beam = params.response(loaded)
            self.assertAlmostEqual(beam["bandwidth"], 2.3548 * 3e-4)
            self.assertEqual(tuple(beam["convergence"]), (6e-5, 7e-5))
            # the beam's spreads a group beside the calibration's wavelength, which keeps its own
            fits = {g["fitted"]: sorted(g["quantities"]) for g in params.groups(loaded["beam"])}
            self.assertEqual(fits[os.path.abspath(resp)], ["bandwidth", "convergence"])
            self.assertTrue(any("wavelength" in q for q in fits.values()))
            self.assertIn("pose", loaded["detector"]["eiger"])  # the base's

    def test_write_params_held(self):
        """A detector fit that held some shared parameters (--fix): they are named in every group's held, written
        without su (held whole) or with su 0 (one number of a list), and left out of the correlation; a group held whole
        is not written, and is refused if the start's values are not those the fit held."""
        import os
        import tempfile

        import h5py

        from anri.calib.stages import write_params
        from anri.io import params
        from anri.io.provenance import write_provenance

        base = """[beam]
bandwidth = { value = 7e-4, unit = "1", source = "set" }
convergence = { value = [2e-6, 3e-6], unit = "rad", source = "set" }
[detector.frelon]
pixel = { value = [46.2, 46.2], unit = "um", source = "nominal" }
"""
        fit = {"core": 0.6, "wing": 3.0, "fraction": 0.2, "bandwidth": 7e-4 / 2.3548, "ky": 2e-6, "kz": 3e-6}
        corr = np.eye(6)
        corr[3, 4] = corr[4, 3] = 0.4  # core with wing
        corr[0, 1] = corr[1, 0] = 0.3  # bandwidth with ky

        def detector_file(path: str, fixed: list, values: dict) -> str:
            with h5py.File(path, "w") as h:
                write_provenance(h, "detector", None, {}, {"parfile": start, "detector": "frelon",
                                                           "sensor": [20.0, 40.0]})  # fmt: skip
                g = h.create_group("fit")
                for k, v in values.items():
                    g.attrs[k], g.attrs[k + "_se"] = v, 0.0 if k in fixed else v / 100
                g.attrs["fixed"] = ",".join(fixed)
                c = corr.copy()
                for k in fixed:
                    i = ["bandwidth", "ky", "kz", "core", "wing", "fraction"].index(k)
                    c[i, :], c[:, i] = np.nan, np.nan
                g["correlation"] = c
            return path

        with tempfile.TemporaryDirectory() as tmp:
            start = os.path.join(tmp, "start.toml")
            with open(start, "w") as f:
                f.write(base)
            # the bandwidth and kz held: the convergence's ky fitted
            part = write_params(detector_file(os.path.join(tmp, "a_detector.h5"), ["bandwidth", "kz"], fit),
                                os.path.join(tmp, "a.toml"))  # fmt: skip
            t = params.load(part)["tables"]
            beam = next(g for g in params.groups(t["beam"]) if g["fitted"].endswith("a_detector.h5"))
            self.assertEqual(beam["held"], ["beam.bandwidth", "beam.convergence[1]"])
            with open(part) as f:
                raw = params.tomllib.loads(f.read())
            self.assertNotIn("su", raw["beam"]["bandwidth"])
            self.assertEqual(raw["beam"]["convergence"]["su"], [2e-8, 0.0])
            self.assertEqual(raw["beam"]["correlation"], [[1.0]])  # ky's alone
            psf = raw["detector"]["frelon"]["psf"]
            self.assertEqual(psf["group"]["held"], ["detector.frelon.sensor", "beam.bandwidth", "beam.convergence[1]"])
            np.testing.assert_allclose(psf["correlation"], corr[3:, 3:])
            # the beam held whole at the start's values: only the point spread written
            whole = write_params(detector_file(os.path.join(tmp, "b_detector.h5"), ["bandwidth", "ky", "kz"], fit),
                                 os.path.join(tmp, "b.toml"))  # fmt: skip
            with open(whole) as f:
                raw = params.tomllib.loads(f.read())
            self.assertNotIn("beam", raw)
            self.assertEqual(raw["detector"]["frelon"]["psf"]["group"]["held"],
                             ["detector.frelon.sensor", "beam.bandwidth", "beam.convergence"])  # fmt: skip
            # ... and at other values: refused
            other = detector_file(os.path.join(tmp, "c_detector.h5"), ["bandwidth", "ky", "kz"],
                                  {**fit, "bandwidth": 5e-4 / 2.3548})  # fmt: skip
            with self.assertRaises(ValueError):
                write_params(other, os.path.join(tmp, "c.toml"))

if __name__ == "__main__":
    unittest.main()
