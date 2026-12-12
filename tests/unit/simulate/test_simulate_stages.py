import os
import shlex
import tempfile
import unittest

import h5py
import numpy as np

import anri.crystal
import anri.geom
import anri.io
import anri.maths.rotation
import anri.simulate as sim
from anri.simulate import diagnostics as dg
from tests.gonio import ROLES, nscope_params

CLI_ROLES = ("--instrument", "ESRF_ID11_NSCOPE", "--omega", "rot", "--dty", "dty")

FE_CIF = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif", "Fe.cif")

PARS = {
    "y_center": 1049.9, "y_size": 75.0, "tilt_y": 0.0, "z_center": 1116.5, "z_size": 75.0, "tilt_z": 0.0,
    "tilt_x": 0.0, "distance": 150e3, "o11": -1, "o12": 0, "o21": 0, "o22": -1,
    "wavelength": 12.398419843320026 / 43.0, "wedge": 0.0, "chi": 0.0,
}  # fmt: skip


def instrument(**changed):
    """The beam's spreads and the detector's response, as options (an ImageD11 .par holds none): ID11-like values."""
    return {"profile": "gaussian", "bandwidth": 2e-3, "convergence": (8e-5, 8e-5), "psf": 0.5,
            "det_shape": (2162, 2068), **changed}  # fmt: skip


def two_phase_map(folder):
    """A 4 x 4 TensorMap of 2 um voxels: Fe in one half, Ni in the other."""
    from ImageD11.sinograms.tensor_map import TensorMap
    from ImageD11.unitcell import unitcell

    lp = {0: [2.8665] * 3 + [90.0] * 3, 1: [3.524] * 3 + [90.0] * 3}
    U = anri.maths.rotation.random_rotations(2, np.random.default_rng(3))
    phase = np.full((4, 4), -1)
    phase[:, :2], phase[:, 2:] = 0, 1
    ubi = np.full((4, 4, 3, 3), np.nan)
    for p in (0, 1):
        ubi[phase == p] = np.linalg.inv(np.asarray(U[p]) @ anri.crystal.structure.B_matrix(np.array(lp[p])))
    maps = {"UBI": ubi, "phase_ids": phase}
    tmap = TensorMap(maps={k: TensorMap.recon_order_to_map_order(v) for k, v in maps.items()}, steps=[2.0] * 3)
    tmap.phases = {0: unitcell(lp[0], 229, name="Fe"), 1: unitcell(lp[1], 225, name="Ni")}
    path = os.path.join(folder, "fe_ni.h5")
    tmap.to_h5(path)
    return path


def clustered_pixels(rng, n_frames=6, det_shape=(40, 50), n_blobs=60):
    """Sparse pixels sorted by (frame, pixel): blobs of 1 to 9 pixels, some touching, and their light."""
    ns, nf = det_shape
    cells = set()
    for _ in range(n_blobs):
        f, r, c = rng.integers(0, n_frames), rng.integers(0, ns), rng.integers(0, nf)
        h, w = rng.integers(1, 4, 2)
        cells.update((f, (r + i) * nf + (c + j)) for i in range(h) for j in range(w) if r + i < ns and c + j < nf)
    frame, pixel = np.array(sorted(cells)).T
    return frame, pixel, rng.uniform(0.0, 4.0, frame.size)  # many counts at or below the cuts


class TestRecord(unittest.TestCase):
    """record on the device: ImageD11's segmentation (as segment), and counts reproducible from the seed."""

    def test_same_as_segment(self):
        from anri.io.imaged11 import segment

        rng = np.random.default_rng(4)
        shape = (40, 50)
        frame, pixel, lam = clustered_pixels(rng, det_shape=shape)
        for cut in (0, 1, 2):
            for m in (1, 2, 3, 4):
                counts, keep = sim.stages.record(frame, pixel, lam, shape, cut, m, noise="round")
                np.testing.assert_array_equal(counts, np.round(lam))
                np.testing.assert_array_equal(keep, segment(frame, pixel, counts, shape, cut, m), (cut, m))
        self.assertGreater(segment(frame, pixel, np.round(lam), shape, 1, 3).sum(), 30)

    def test_reproducible_however_split(self):
        rng = np.random.default_rng(5)
        shape = (40, 50)
        frame, pixel, lam = clustered_pixels(rng, det_shape=shape)
        lam = lam * 20
        whole = sim.stages.record(frame, pixel, lam, shape, seed=(7, 2))
        again = sim.stages.record(frame, pixel, lam, shape, seed=(7, 2))
        np.testing.assert_array_equal(whole[0], again[0])
        split = 3  # frames 0-2, then 3-5 numbered from 0 in their own call
        a, b = frame < split, frame >= split
        first = sim.stages.record(frame[a], pixel[a], lam[a], shape, seed=(7, 2))
        second = sim.stages.record(frame[b] - split, pixel[b], lam[b], shape, seed=(7, 2), frame0=split)
        np.testing.assert_array_equal(np.concatenate([first[0], second[0]]), whole[0])
        np.testing.assert_array_equal(np.concatenate([first[1], second[1]]), whole[1])
        other = sim.stages.record(frame, pixel, lam, shape, seed=(8, 2))
        self.assertFalse(np.array_equal(other[0], whole[0]))

    def test_poisson(self):
        n, lam = 200_000, 30.0
        frame = np.zeros(n, int)
        pixel = np.arange(n)
        counts, _ = sim.stages.record(frame, pixel, np.full(n, lam), (1000, 1000), seed=3)
        sd_mean = np.sqrt(lam / n)  # the sample mean's standard deviation
        self.assertLess(abs(counts.mean() - lam), 5 * sd_mean)
        self.assertLess(abs(counts.var() / lam - 1.0), 5 * np.sqrt(2 / n))  # the variance's, relative

    def test_poisson_distribution(self):
        """Each branch of the sampler (inversion below 10, rejection from 10) draws Poisson counts: a chi-square test
        of the histogram against the pmf, bins of expected count >= 20 (tails pooled), at a fixed seed."""
        from scipy import stats

        n = 100_000
        for lam in (0.05, 1.0, 9.9, 10.0, 40.0, 2000.0):
            counts, _ = sim.stages.record(np.zeros(n, int), np.arange(n), np.full(n, lam), (1000, 1000), seed=5)
            lo, hi = (int(x) for x in stats.poisson.ppf([1e-3, 1 - 1e-3], lam))
            edges = np.arange(lo, hi + 2)  # k = lo .. hi, then tails pooled into the end bins
            expect = n * np.diff(np.r_[0.0, stats.poisson.cdf(edges[1:-1] - 1, lam), 1.0])
            seen = np.bincount(np.clip(counts, lo, hi) - lo, minlength=edges.size - 1)
            p = stats.chisquare(seen[expect >= 20], expect[expect >= 20] * seen[expect >= 20].sum()
                                / expect[expect >= 20].sum()).pvalue  # fmt: skip
            self.assertGreater(p, 1e-4, f"lam {lam}")


class TestCommandLine(unittest.TestCase):
    def test_run_dataset_names(self):
        # run's positional output dataset and --scan-dataset (a DataSet whose scan to simulate) are separate (#25)
        from anri.simulate.__main__ import parse_args

        args = parse_args(["run", *CLI_ROLES, "map.npz", "geometry.par", "results", "sample", "out_name"])
        self.assertEqual((args.dataset, getattr(args, "scan_dataset", None)), ("out_name", None))
        args = parse_args(["run", "map.npz", "geometry.par", "results", "sample", "out_name", "--scan-dataset", "in.h5"])
        self.assertEqual((args.dataset, args.scan_dataset), ("out_name", "in.h5"))

    def test_params(self):
        """--params gives the shared values and each stage's table; the command line wins over it."""
        from anri.simulate.__main__ import parse_args, stage_kwargs

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "block.toml")
            with open(path, "w") as f:
                f.write('[gonio]\ninstrument = "ESRF_ID11_TDXRD"\nomega = "diffrz"\ndty = "diffty"\n'
                        '[beam]\nwavelength = { value = 0.2, unit = "angstrom" }\n[phases]\nFe = "Fe.cif"\n'
                        '[prepare]\ndensity = 2.0\nomega_range = [0.0, 90.0]\n[render]\ncut = 3.0\n')  # fmt: skip
            kw = stage_kwargs(parse_args(["prepare", "map.npz", "--params", path]), "prepare")
            self.assertEqual((kw["instrument"], kw["omega"], kw["dty"], kw["pars_file"], kw["phases"], kw["density"],
                              kw["omega_range"]),
                             ("ESRF_ID11_TDXRD", "diffrz", "diffty", path, {"Fe": os.path.join(tmp, "Fe.cif")}, 2.0,
                              (0.0, 90.0)))  # fmt: skip
            kw = stage_kwargs(parse_args(["prepare", "map.npz", "g.par", "--params", path, "--omega", "rot",
                                          "--density", "3"]), "prepare")  # fmt: skip
            self.assertEqual((kw["omega"], kw["pars_file"], kw["density"]), ("rot", "g.par", 3.0))
            self.assertEqual(stage_kwargs(parse_args(["render", "p.h5", "--params", path]), "render")["cut"], 3.0)
            with open(path, "a") as f:
                f.write("[nonsense]\na = 1\n")
            with self.assertRaises(SystemExit):
                stage_kwargs(parse_args(["prepare", "map.npz", "--params", path]), "prepare")


class TestRenderStages(unittest.TestCase):
    def test_prepare_render_assemble(self):
        """Two phases, rendered in two parts and assembled into an ImageD11 dataset with the provenance chain."""
        with tempfile.TemporaryDirectory() as tmp:
            parfile = nscope_params(tmp, PARS, {})  # the stages read TOML only
            map_file = two_phase_map(tmp)
            prep = sim.stages.stage_prepare(map_file, parfile, os.path.join(tmp, "x_prepare.h5"), **ROLES, omega_step=2.0,
                                    dty_step=8.0, margin=0.25, density=50.0, **instrument(beam_fwhm=8.0),
                                    log=lambda m: None)  # fmt: skip
            p = sim.stages.load_prepare(prep)
            self.assertEqual(p["names"], ["Fe", "Ni"])
            self.assertEqual(p["omega"].shape, (3, 90))  # radius 4.2 + 0.25 x 8: one row either side of y0
            self.assertEqual(p["cells"]["Ni"]["cell_lattice_[P,A,B,C,I,F,R]"], 225)
            self.assertEqual(list(sim.stages.parse_rows("1:", 3)), [1, 2])
            with self.assertRaises(ValueError):  # an output that is the source is refused, the source kept (#26)
                sim.stages.stage_render(prep, out=prep, log=lambda m: None)
            self.assertEqual(sim.stages.load_prepare(prep)["names"], ["Fe", "Ni"])
            a = sim.stages.stage_render(prep, rows=":1", log=lambda m: None)
            self.assertTrue(a.endswith("x_render_0000-0000.h5"))
            with self.assertRaises(ValueError):  # row 1 and 2 missing
                sim.stages.stage_assemble(prep, tmp, "s", "d", log=lambda m: None)
            b = sim.stages.stage_render(prep, rows="1:", log=lambda m: None)
            self.assertEqual(sim.stages.render_parts(prep), [a, b])
            out = sim.stages.stage_assemble(prep, tmp, "s", "d", log=lambda m: None)
            prov = anri.io.provenance.read_provenance(out)
            ds = anri.io.imaged11.read_dataset(prov["resolved"]["dataset_file"])
            self.assertEqual(len(ds["ybincens"]), 3)
            with h5py.File(prov["resolved"]["sparse_file"], "r") as h:
                n = sum(int(h[g]["nnz"][()].sum()) for g in h)
                self.assertEqual(sorted(h), ["1.1", "2.1", "3.1"])
            self.assertEqual(n, prov["results"]["pixels"])
            self.assertGreater(n, 0)
            self.assertEqual(anri.io.provenance.chain(out), [out, prep])
            # each stage keeps its log, though nothing was printed
            for f in (prep, a, out):
                self.assertIn(f"-> {f}", anri.io.provenance.read_provenance(f)["log"][-1])
            _, _, cell = anri.io.imaged11.read_pars_json(prov["resolved"]["parfile"], "Ni")
            self.assertEqual(cell["cell_lattice_[P,A,B,C,I,F,R]"], 225)
            # the command line that remakes it parses back to the same options
            from anri.simulate.__main__ import parse_args

            args = parse_args(shlex.split(sim.stages.run_command(out))[3:])
            self.assertEqual((args.command, args.sample, args.omega_step, args.dty_step, args.density),
                             ("run", "s", 2.0, 8.0, 50.0))  # fmt: skip
            self.assertEqual((list(args.det_shape), list(args.window), args.cut), ([2162, 2068], [3, 7, 7], 1.0))
            # diagnostics: the rows reach past the sample, and a row's image holds the pixels written
            fp = dg.footprint(p)
            self.assertGreater(fp["covered"], fp["radius"])
            img = dg.row_image(prov["resolved"]["sparse_file"], 1)
            with h5py.File(prov["resolved"]["sparse_file"], "r") as h:
                self.assertEqual(img["image"].sum(), h["2.1"]["intensity"][()].sum())
            pr = dg.probe_rows(p, [1], cut=1.0, densities=[1.0, 50.0, 1e4], log=lambda m: None)
            self.assertGreater(len(pr["lost_below"]), 0)
            gone = [(pr["lost_below"] > d).mean() for d in pr["densities"]]
            self.assertEqual(gone, sorted(gone, reverse=True))  # fewer peaks gone as the density rises
            self.assertEqual(gone[-1], 0.0)
            self.assertTrue((pr["kept_share"] <= 1 + 1e-9).all() and (np.diff(pr["kept_share"], axis=1) >= 0).all())
            cov = dg.ring_coverage(p, n_tth=50, n_eta=90)
            self.assertEqual(cov["on_detector"][0], 1.0)  # the innermost ring is wholly on the detector
            # the map prepared from the dataset it made, rendered again, matches that dataset's measured row
            dsfile = prov["resolved"]["dataset_file"]
            # (into a folder that does not exist yet: the stage makes it)
            again = sim.stages.load_prepare(sim.stages.stage_prepare(map_file, prov["resolved"]["params_file"],
                                                                     os.path.join(tmp, "new", "y_prepare.h5"),
                                                                     **ROLES, scan_dataset=dsfile, density=50.0, y0=0.0,
                                                                     **instrument(beam_fwhm=8.0), log=lambda m: None))  # fmt: skip
            with self.assertRaisesRegex(ValueError, "give y0"):  # the scan_dataset's y0 is not read
                sim.stages.stage_prepare(map_file, parfile, os.path.join(tmp, "z_prepare.h5"), **ROLES,
                                         scan_dataset=dsfile, **instrument(beam_fwhm=8.0), log=lambda m: None)  # fmt: skip
            np.testing.assert_array_equal(again["omega"], p["omega"])
            ds = anri.io.imaged11.read_dataset(dsfile)
            obs, mod = dg.observed_row(ds, 1), dg.model_row(again, 1)
            # the dataset is a realisation drawn with the seed (0, row): recording the re-prepared model with it
            # gives the measured row back exactly, pixel for pixel and count for count
            counts, keep = sim.stages.record(mod["frame"], mod["pixel"], mod["value"], again["det_shape"], seed=(0, 1))
            npix = 2162 * 2068
            k_obs = obs["frame"].astype(np.int64) * npix + obs["pixel"]
            k_mod = mod["frame"][keep].astype(np.int64) * npix + mod["pixel"][keep]
            self.assertGreater(k_obs.size, 0)
            np.testing.assert_array_equal(np.sort(k_obs), np.sort(k_mod))
            np.testing.assert_array_equal(obs["value"][np.argsort(k_obs)], counts[keep][np.argsort(k_mod)])
            # row_scale finds a known scale: the model times 3 (every pixel above the cut, so none censored); the
            # least-squares ratio of sums, each to its rounding
            three = {**mod, "value": 3.0 * mod["value"].astype(float)}  # exact: 3 x a float32 fits a float64
            np.testing.assert_allclose(dg.row_scale(three, mod, cut=0.0), 3.0, rtol=2 * mod["value"].size * np.finfo(float).eps)
            self.assertEqual(dg.frames_image(obs, range(90)).sum(), obs["value"].sum())


class TestGrainMap(unittest.TestCase):
    def test_prepare_and_render(self):
        """A grain map .npz (a label volume) goes through prepare and render with its grains, absorption included."""
        from anri.fwd.render import grain_entries

        lp = np.array([2.8665] * 3 + [90.0] * 3)
        U = anri.maths.rotation.random_rotations(2, np.random.default_rng(3))
        ubi = np.linalg.inv(np.asarray(U) @ anri.crystal.structure.B_matrix(lp))
        labels = np.zeros((4, 4), int)
        labels[:, 2:] = 1
        labels[0, 0] = -1
        with tempfile.TemporaryDirectory() as tmp:
            parfile = nscope_params(tmp, PARS, {})  # the stages read TOML only
            map_file = os.path.join(tmp, "grains.npz")
            np.savez(map_file, **grain_entries(labels, ubi, 2.0), voxel_size=2.0, lattice=lp, space_group=229,
                     phase="Fe")  # fmt: skip
            prep = sim.stages.stage_prepare(map_file, parfile, os.path.join(tmp, "g_prepare.h5"), **ROLES, omega_step=2.0,
                                            dty_step=8.0, margin=0.25, mu=0.01, **instrument(beam_fwhm=8.0),
                                            log=lambda m: None)  # fmt: skip
            entries = sim.stages.load_prepare(prep)["phases"][0][0]
            self.assertEqual(sorted(entries), ["density", "grain", "grain_ubi", "optical_depth", "pos"])
            np.testing.assert_array_equal(entries["grain"], np.sort(labels[labels >= 0]))  # listed for absorption
            np.testing.assert_allclose(entries["grain_ubi"], ubi)
            out = sim.stages.stage_render(prep, rows="1:2", log=lambda m: None)
            self.assertGreater(anri.io.provenance.read_provenance(out)["results"]["pixels"], 0)
            # with the phase's CIF: its lattice is the reference, |F|^2 and mu its; the map's UBIs (the sample) are kept
            kw = {"omega_step": 2.0, "dty_step": 8.0, "margin": 0.25, **instrument(beam_fwhm=8.0), "log": lambda m: None}
            prep = sim.stages.stage_prepare(map_file, parfile, os.path.join(tmp, "c_prepare.h5"), **ROLES, phases={"Fe": FE_CIF},
                                            **kw)  # fmt: skip
            with h5py.File(prep, "r") as h:
                lattice, F2, ubi_kept = h["phases/Fe"].attrs["lattice"], h["phases/Fe/F2"][()], h["phases/Fe/grain_ubi"][()]
                read = anri.io.phases.read(h)
            np.testing.assert_array_equal(lattice, read["Fe"]["lattice"])
            self.assertGreater(np.ptp(F2), 0)
            np.testing.assert_allclose(ubi_kept, ubi)
            self.assertIn("mu", anri.io.provenance.read_provenance(prep)["resolved"])
            with self.assertRaisesRegex(ValueError, "no entry"):  # every phase of the map needs one
                sim.stages.stage_prepare(map_file, parfile, os.path.join(tmp, "n_prepare.h5"), **ROLES, phases={"Ni": FE_CIF},
                                         **kw)  # fmt: skip
            # none given: the parameter file's [phases]; the options record only what was given
            with open(parfile, encoding="utf-8") as f:
                text = f.read()
            self.assertNotIn("[phases]", text)
            with_phases = os.path.join(tmp, "with_phases.toml")
            with open(with_phases, "w", encoding="utf-8") as f:
                f.write(f"{text}\n[phases]\nFe = {os.path.abspath(FE_CIF)!r}\n")
            prep = sim.stages.stage_prepare(map_file, with_phases, os.path.join(tmp, "f_prepare.h5"), **ROLES, **kw)
            with h5py.File(prep, "r") as h:
                np.testing.assert_array_equal(h["phases/Fe/F2"][()], F2)
            self.assertNotIn("phases", anri.io.provenance.read_provenance(prep)["options"])


class TestInstrumentWithoutTilts(unittest.TestCase):
    def test_render_reads_the_goniometer_as_given(self):
        """An instrument with no rotation below omega (no wedge to hold ImageD11's wedge and chi) renders: render
        reads the goniometer prepare stored, not one rebuilt from ImageD11's keys. Its pixels are NSCOPE's with the
        tilts at zero, the same geometry."""
        from anri.fwd.render import grain_entries

        lp = np.array([2.8665] * 3 + [90.0] * 3)
        U = anri.maths.rotation.random_rotations(2, np.random.default_rng(3))
        ubi = np.linalg.inv(np.asarray(U) @ anri.crystal.structure.B_matrix(lp))
        labels = np.zeros((4, 4), int)
        labels[:, 2:] = 1
        with tempfile.TemporaryDirectory() as tmp:
            nscope = nscope_params(tmp, PARS, {})
            bare_inst = os.path.join(tmp, "bare.toml")
            with open(bare_inst, "w", encoding="utf-8") as f:
                f.write('name = "BARE"\n\n[[stage]]\nmotor = "dty"\nkind = "translation"\naxis = [0, 1, 0]\nunit = "um"\n'
                        '\n[[stage]]\nmotor = "rot"\nkind = "rotation"\naxis = [0, 0, 1]\n')  # fmt: skip
            with open(nscope, encoding="utf-8") as f:
                text = f.read()
            _, _, rest = text.partition("[beam]")  # the same beam and detector, on the bare instrument
            bare = os.path.join(tmp, "bare_geometry.toml")
            with open(bare, "w", encoding="utf-8") as f:
                f.write(f'[gonio]\ninstrument = "bare.toml"\nomega = "rot"\ndty = "dty"\n\n[beam]{rest}')
            map_file = os.path.join(tmp, "grains.npz")
            np.savez(map_file, **grain_entries(labels, ubi, 2.0), voxel_size=2.0, lattice=lp, space_group=229,
                     phase="Fe")  # fmt: skip
            kw = {"omega_step": 2.0, "dty_step": 8.0, "margin": 0.25, **instrument(beam_fwhm=8.0), "log": lambda m: None}
            pixels = []
            for name, parfile, roles in (("n", nscope, ROLES), ("b", bare, {**ROLES, "instrument": bare_inst})):
                prep = sim.stages.stage_prepare(map_file, parfile, os.path.join(tmp, f"{name}_prepare.h5"), **roles, **kw)
                self.assertEqual(sim.stages.load_prepare(prep)["gonio"]["instrument"]["name"],
                                 "BARE" if name == "b" else "ESRF ID11 NSCOPE")  # fmt: skip
                out = sim.stages.stage_render(prep, rows="1:2", log=lambda m: None)
                with h5py.File(out, "r") as h:
                    pixels.append({k: h["2.1"][k][()] for k in ("row", "col", "intensity", "nnz")})
            self.assertGreater(pixels[0]["intensity"].size, 0)
            for k in pixels[0]:
                np.testing.assert_array_equal(pixels[0][k], pixels[1][k])


class TestFramesPerCall(unittest.TestCase):
    def test_scanning_row_in_chunks(self):
        """A scanning row rendered 7 frames at a time (90 frames: a short last call) records exactly what it records
        rendered at once: each call renders its own frames of every peak, the same light per cell, and each count is
        drawn from its own cell's key."""
        with tempfile.TemporaryDirectory() as tmp:
            parfile = nscope_params(tmp, PARS, {})  # the stages read TOML only
            prep = sim.stages.stage_prepare(two_phase_map(tmp), parfile, os.path.join(tmp, "x_prepare.h5"),
                                            **ROLES, omega_step=2.0, dty_step=8.0, margin=0.25, density=50.0,
                                            **instrument(beam_fwhm=8.0), log=lambda m: None)  # fmt: skip
            scans = []
            for name, n in (("whole.h5", None), ("parts.h5", 7)):
                f = sim.stages.stage_render(prep, os.path.join(tmp, name), rows="1:2", frames_per_call=n,
                                            log=lambda m: None)  # fmt: skip
                with h5py.File(f, "r") as h:
                    g = h["2.1"]
                    scans.append({"frame": np.repeat(np.arange(len(g["nnz"])), g["nnz"][()]), "row": g["row"][()],
                                  "col": g["col"][()], "intensity": g["intensity"][()].astype(float)})  # fmt: skip
            a, b = scans
            self.assertGreater(a["intensity"].sum(), 0)
            for k in a:
                np.testing.assert_array_equal(b[k], a[k], k)


class TestBoxBeam(unittest.TestCase):
    def test_dct_pipeline(self):
        """A 3D grain map in a box beam: one row of cubes, rendered whole spots at a time in chunks of frames."""
        from anri.fwd.render import grain_entries

        lp = np.array([2.8665] * 3 + [90.0] * 3)
        U = anri.maths.rotation.random_rotations(2, np.random.default_rng(5))
        ubi = np.linalg.inv(np.asarray(U) @ anri.crystal.structure.B_matrix(lp))
        labels = np.zeros((6, 6, 4), int)
        labels[:, 3:] = 1
        with tempfile.TemporaryDirectory() as tmp:
            parfile = nscope_params(tmp, PARS, {})  # the stages read TOML only
            map_file = os.path.join(tmp, "dct.npz")
            np.savez(map_file, **grain_entries(labels, ubi, 2.0), voxel_size=2.0, lattice=lp, space_group=229,
                     phase="Fe")  # fmt: skip
            size = (2 * np.hypot(5, 5) + 4, 6 + 6)  # the sample's diameter and height, plus two voxels each way
            prep = sim.stages.stage_prepare(map_file, parfile, os.path.join(tmp, "d_prepare.h5"), **ROLES,
                                            **instrument(profile="box", beam_size=size, beam_fwhm=2.0), omega_step=1.0,
                                            density=1e3, log=lambda m: None)  # fmt: skip
            p = sim.stages.load_prepare(prep)
            self.assertEqual(p["omega"].shape, (1, 180))  # one rotation at y0
            self.assertTrue(p["geom"]["voxel_3d"])
            self.assertEqual((p["geom"]["width_beam"], p["geom"]["width_beam_v"]), size)
            whole = sim.stages.stage_render(prep, os.path.join(tmp, "whole.h5"), splat=True, log=lambda m: None)
            parts = sim.stages.stage_render(prep, splat=True, frames_per_call=50, log=lambda m: None)
            recorded = []  # the same light per cell, and each count drawn from its cell's key: the same record
            for f in (whole, parts):
                with h5py.File(f, "r") as h:
                    recorded.append({k: h[f"1.1/{k}"][()] for k in ("nnz", "row", "col", "intensity")})
            self.assertGreater(recorded[0]["intensity"].sum(), 0)
            for k in recorded[0]:
                np.testing.assert_array_equal(recorded[1][k], recorded[0][k], k)
            out = sim.stages.stage_assemble(prep, tmp, "s", "d", parts=[parts], log=lambda m: None)
            ds = anri.io.imaged11.read_dataset(anri.io.provenance.read_provenance(out)["resolved"]["dataset_file"])
            self.assertEqual(len(ds["ybincens"]), 1)
            from anri.simulate.__main__ import parse_args

            args = parse_args(shlex.split(sim.stages.run_command(out))[3:])
            self.assertEqual((args.profile, args.splat, args.frames_per_call), ("box", True, 50))


class TestLayers(unittest.TestCase):
    """A 3D TensorMap: read whole or in part, grain by grain when each label has one UBI; one layer, or a low beam."""

    def phantom(self, folder, cells):
        import anri.phantom

        ph = anri.phantom.polycrystal(11, 2.0, 10.0, 6, nz=6, cell_size=4.0, cell_spread_deg=0.2 if cells else 0.0,
                                      twin_grains=0, porosity=0.1, seed=1)  # fmt: skip
        tm = anri.phantom.tensormap(ph, np.array([2.8665] * 3 + [90.0] * 3), 229, "Fe", 2.0, ipf=False)
        path = os.path.join(folder, f"fe3d_{cells}.h5")
        tm.to_h5(path)
        return ph, path

    def test_read_map(self):
        from anri.fwd.render import grain_voxels

        with tempfile.TemporaryDirectory() as tmp:
            ph, path = self.phantom(tmp, cells=False)
            voxel, heights = sim.stages.map_layers(path)
            self.assertEqual(voxel, 2.0)
            np.testing.assert_array_equal(heights, (np.arange(6) - 2.5) * 2.0)
            (p,), _ = sim.stages.read_map(path)
            self.assertIn("labels", p["entries"])  # one UBI per label: a grain map, kept as its volume
            e = grain_voxels(p["entries"])
            self.assertEqual(len(e["pos"]), ph["inside"].sum())
            np.testing.assert_array_equal(np.unique(e["pos"][:, 2]), heights)
            (p,), _ = sim.stages.read_map(path, (heights[1], heights[2]))
            e = grain_voxels(p["entries"])
            self.assertEqual(len(e["pos"]), ph["inside"][1:3].sum())
            np.testing.assert_array_equal(np.unique(e["pos"][:, 2]), heights[1:3])
            _, path = self.phantom(tmp, cells=True)
            (p,), _ = sim.stages.read_map(path)
            self.assertIn("ubi", p["entries"])  # cells: UBIs vary inside a grain, voxel by voxel
            self.assertNotIn("labels", p["entries"])

    def test_layer_and_beam_z(self):
        from anri.fwd.render import grain_voxels

        quiet = {"omega_step": 2.0, "dty_step": 4.0, "absorption": False, "log": lambda m: None,
                 **instrument(beam_fwhm=4.0)}  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            parfile = nscope_params(tmp, PARS, {})  # the stages read TOML only
            ph, path = self.phantom(tmp, cells=False)
            one = sim.stages.load_prepare(sim.stages.stage_prepare(
                path, parfile, os.path.join(tmp, "a_prepare.h5"), **ROLES, layer=4, **quiet))  # fmt: skip
            e = grain_voxels(one["phases"][0][0])
            self.assertEqual(len(e["pos"]), ph["inside"][4].sum())
            np.testing.assert_array_equal(e["pos"][:, 2], 0.0)
            self.assertFalse(one["geom"]["voxel_3d"])
            low = sim.stages.load_prepare(sim.stages.stage_prepare(
                path, parfile, os.path.join(tmp, "b_prepare.h5"), **ROLES, beam_z=-3.0,
                **{**quiet, "profile": "box", "beam_size": (30.0, 2.0), "beam_fwhm": 0.5}))  # fmt: skip
            e = grain_voxels(low["phases"][0][0])  # the beam [-4, -2] +- 3 x 0.5 + 1 reaches layers 0-2, at -5, -3 and -1
            np.testing.assert_array_equal(np.unique(e["pos"][:, 2]), [-2.0, 0.0, 2.0])  # from the beam's centre
            self.assertEqual(len(e["pos"]), ph["inside"][0:3].sum())
            self.assertTrue(low["geom"]["voxel_3d"])
            self.assertEqual(low["prov"]["options"]["beam_z"], -3.0)
            with self.assertRaises(ValueError):
                sim.stages.stage_prepare(path, parfile, os.path.join(tmp, "c_prepare.h5"), **ROLES, beam_z=0.0, **quiet)


class TestAbsorption(unittest.TestCase):
    def test_mu_per_phase_and_map(self):
        """mu per phase (built from the map) or a mu map file: the same optical depths for the same sample; absorption
        lowers the intensities, and the command line that remakes it keeps the option."""
        from anri.fwd.render import make_row, render_phases

        quiet = {"omega_step": 2.0, "dty_step": 8.0, "margin": 0.25, "log": lambda m: None, **instrument(beam_fwhm=8.0)}
        with tempfile.TemporaryDirectory() as tmp:
            parfile = nscope_params(tmp, PARS, {})  # the stages read TOML only
            map_file = two_phase_map(tmp)
            plain = sim.stages.load_prepare(sim.stages.stage_prepare(
                map_file, parfile, os.path.join(tmp, "a_prepare.h5"), **ROLES, absorption=False, **quiet))  # fmt: skip
            self.assertNotIn("optical_depth", plain["phases"][0][0])
            per = sim.stages.load_prepare(sim.stages.stage_prepare(
                map_file, parfile, os.path.join(tmp, "b_prepare.h5"), **ROLES, mu={"Fe": 0.05, "Ni": 0.05}, **quiet))  # fmt: skip
            self.assertEqual(per["prov"]["resolved"]["mu"], ["Fe=0.05", "Ni=0.05"])
            pos = np.concatenate([e["pos"] for e, _, _ in per["phases"]])
            np.save(os.path.join(tmp, "mu.npy"), anri.geom.paths.attenuation_map(pos, np.full(len(pos), 0.05),
                                                                                  np.ones(len(pos)), 2.0))  # fmt: skip
            given = sim.stages.load_prepare(sim.stages.stage_prepare(
                map_file, parfile, os.path.join(tmp, "c_prepare.h5"), **ROLES, mu_map=os.path.join(tmp, "mu.npy"), **quiet))  # fmt: skip
            for (a, _, _), (b, _, _) in zip(per["phases"], given["phases"]):
                np.testing.assert_array_equal(a["optical_depth"], b["optical_depth"])  # the same map, the same arithmetic
            self.assertGreater(per["phases"][0][0]["optical_depth"].max(), 0.1)
            row = make_row(plain["omega"][1], plain["dty"][1])
            rendered = [render_phases(p["phases"], p["geom"], row, p["det_shape"], min_value=0.0, batch=1024)
                        for p in (plain, per)]  # fmt: skip
            totals = [float(np.sum(r[2], dtype=float)) for r in rendered]
            self.assertLess(totals[1], totals[0])
            self.assertGreater(totals[1], np.exp(-0.05 * 2 * 12) * totals[0])  # paths under 2 x (8 / cos 2theta)
            # a constant in-plane depth tau: each peak keeps exp(-tau (1 + 1 / h)), h the horizontal fraction of its
            # diffracted ray (paths.path_lengths: the beam is horizontal), cos(2theta_max) <= h <= 1, so the total lies
            # between those factors of the plain total. Each cell's light is good to a few float32 ulps of its peak's
            # mass, and a peak spans at most the window's 3 x 7 x 7 cells: the allowance
            tau = 0.3
            const = [({**e, "optical_depth": np.full_like(per_e["optical_depth"], tau)}, h, f)
                     for (e, h, f), (per_e, _, _) in zip(plain["phases"], per["phases"])]  # fmt: skip
            total = float(np.sum(render_phases(const, plain["geom"], row, plain["det_shape"], min_value=0.0,
                                               batch=1024)[2], dtype=float))  # fmt: skip
            slack = 4 * 3 * 7 * 7 * float(np.finfo(np.float32).eps)
            h_min = np.cos(np.radians(plain["prov"]["resolved"]["tth_max"]))
            self.assertLessEqual(total, np.exp(-2 * tau) * totals[0] * (1 + slack))
            self.assertGreaterEqual(total, np.exp(-tau * (1 + 1 / h_min)) * totals[0] * (1 - slack))
            from anri.simulate.__main__ import parse_args

            args = parse_args(["prepare", *CLI_ROLES, "m.h5", "p.par", "--mu", "Fe=0.05,Ni=0.05", "--no-absorption"])
            self.assertEqual((args.mu, args.absorption), ({"Fe": "0.05", "Ni": "0.05"}, False))


class TestDetector(unittest.TestCase):
    def test_psf_wing_and_sensor(self):
        """prepare's --psf-wing and --sensor reach the renderer's geometry (and only when given)."""
        quiet = {"omega_step": 2.0, "dty_step": 8.0, "margin": 0.25, "absorption": False, "log": lambda m: None}
        inst = instrument(beam_fwhm=8.0)
        with tempfile.TemporaryDirectory() as tmp:
            parfile = nscope_params(tmp, PARS, {})  # the stages read TOML only
            map_file = two_phase_map(tmp)
            plain = sim.stages.load_prepare(sim.stages.stage_prepare(
                map_file, parfile, os.path.join(tmp, "a_prepare.h5"), **quiet, **ROLES, **inst))  # fmt: skip
            self.assertNotIn("psf_mix", plain["geom"])
            self.assertNotIn("sensor", plain["geom"])
            cdte = sim.stages.load_prepare(sim.stages.stage_prepare(
                map_file, parfile, os.path.join(tmp, "b_prepare.h5"), **ROLES,
                **{**inst, "psf": 0.29, "psf_wing": (0.32, 1.28), "sensor": (111.0, 750.0)}, **quiet))  # fmt: skip
            np.testing.assert_allclose(cdte["geom"]["psf_mix"], ((0.68, 0.29), (0.32, 1.28)))
            np.testing.assert_allclose(cdte["geom"]["sensor"], (1 / 111.0, 750.0))
        from anri.simulate.__main__ import parse_args

        args = parse_args(["prepare", *CLI_ROLES, "m.h5", "p.par", "--psf", "0.29", "--psf-wing", "0.32", "1.28", "--sensor",
                           "111", "750"])  # fmt: skip
        self.assertEqual((args.psf, args.psf_wing, args.sensor), (0.29, [0.32, 1.28], [111.0, 750.0]))

    def test_mask_and_distortion(self):
        """The parameter file's mask and distortion reach the frames, and the DataSet assemble writes names them.

        Mask: removing pixels only shrinks the groups of the group rule, and a recorded group is recorded whole, so
        the masked render records exactly what segment keeps of the unmasked render's recorded pixels off the mask,
        with the same counts (each drawn from its own cell's key). Distortion: a constant shift of 2 columns moves
        every rendered cell 2 columns down, one to one, and each frame's centroid by -2 columns to within the float32
        rounding of a spot's position (the interpolated map is 2 to an ulp, and the position near nf to an ulp)."""
        from fabio.edfimage import EdfImage

        from anri.fwd.render import grain_entries, make_row, render_phases, to_device
        from anri.io import imaged11, params

        lp = np.array([2.8665] * 3 + [90.0] * 3)
        U = anri.maths.rotation.random_rotations(2, np.random.default_rng(3))
        ubi = np.linalg.inv(np.asarray(U) @ anri.crystal.structure.B_matrix(lp))
        labels = np.zeros((4, 4), int)
        labels[:, 2:] = 1
        shape = (2162, 2068)
        quiet = {"omega_step": 2.0, "dty_step": 8.0, "margin": 0.25, "absorption": False, "density": 50.0,
                 **instrument(beam_fwhm=8.0), "log": lambda m: None}  # fmt: skip
        shift = 2.0  # raw column c is at c + 2 on the ideal detector
        with tempfile.TemporaryDirectory() as tmp:
            map_file = os.path.join(tmp, "grains.npz")
            np.savez(map_file, **grain_entries(labels, ubi, 2.0), voxel_size=2.0, lattice=lp, space_group=229,
                     phase="Fe")  # fmt: skip
            masked = np.zeros(shape, np.uint8)  # thin gaps across the spots: every 5th column and 7th row
            masked[:, ::5] = 1
            masked[::7, :] = 1
            mask_file = os.path.join(tmp, "mask.edf")
            EdfImage(data=masked).write(mask_file)
            dx, dy = imaged11.write_distortion(os.path.join(tmp, "maps"), np.full(shape, shift), np.zeros(shape))
            pj = imaged11.write_pars(os.path.join(tmp, "imaged11"), PARS, {})
            tables = imaged11.import_files(pj, "um", "eiger", "ESRF_ID11_NSCOPE", "rot", "dty")
            tables["beam"]["polarisation"] = params.quantity(1.0, "1")
            preps = {}
            for name, det in (("plain", {}), ("mask", {"mask": mask_file}),
                              ("spatial", {"spatial": {"kind": "edf", "file": [dx, dy]}})):  # fmt: skip
                path = os.path.join(tmp, f"{name}.toml")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(params.dumps_tables({**tables, "detector": {"eiger": {**tables["detector"]["eiger"], **det}}}))
                preps[name] = sim.stages.stage_prepare(map_file, path, os.path.join(tmp, f"{name}_prepare.h5"), **ROLES,
                                                       **quiet)  # fmt: skip

            def recorded(name):  # row 1 as recorded, every row rendered (assembled below)
                out = sim.stages.stage_render(preps[name], log=lambda m: None)
                with h5py.File(out, "r") as h:
                    g = h["2.1"]
                    frame = np.repeat(np.arange(len(g["nnz"])), g["nnz"][()])
                    pixel = g["row"][()].astype(np.int64) * shape[1] + g["col"][()]  # stored as uint16
                    return frame, pixel, g["intensity"][()]

            # the mask
            fraction = anri.io.provenance.read_provenance(preps["mask"])["resolved"]["masked_fraction"]
            self.assertEqual(fraction, np.count_nonzero(masked) / masked.size)
            fm, pm, cm = recorded("mask")
            fi, pi, ci = recorded("plain")
            off = masked.ravel()[pi] == 0
            self.assertGreater(ci[~off].sum(), 0)  # the unmasked render lights masked pixels
            keep = imaged11.segment(fi[off], pi[off], ci[off], shape)  # ImageD11's cut and group rule, as recorded
            self.assertLess(keep.sum(), off.sum())  # some groups cut by the mask's edge
            np.testing.assert_array_equal(fm, fi[off][keep])
            np.testing.assert_array_equal(pm, pi[off][keep])
            np.testing.assert_array_equal(cm, ci[off][keep])

            # the distortion, on the rendered light of row 1 (before the draws)
            rendered = []
            for name in ("plain", "spatial"):
                p = sim.stages.load_prepare(preps[name])
                row = make_row(p["omega"][1], p["dty"][1])
                fr, px, v, _ = render_phases([to_device(*ph) for ph in p["phases"]], p["geom"], row, shape, min_value=0.0)
                rendered.append((np.asarray(fr), np.asarray(px), np.asarray(v, float)))
            (fa, pa, va), (fb, pb, vb) = rendered
            self.assertIn("spatial", sim.stages.load_prepare(preps["spatial"])["geom"])
            self.assertGreater(va.size, 0)
            np.testing.assert_array_equal(fb, fa)  # one to one: each cell 2 columns down, in the same order
            np.testing.assert_array_equal(pb, pa - int(shift))
            n_frames = int(fa.max()) + 1
            mean = [np.bincount(f, v * (q % shape[1]), n_frames) / np.bincount(f, v, n_frames)
                    for f, q, v in ((fa, pa, va), (fb, pb, vb))]  # fmt: skip
            lit = np.bincount(fa, va, n_frames) > 0
            eps32 = float(np.finfo(np.float32).eps)
            tol = 2 * float(np.spacing(np.float32(shape[1]))) + 2 * eps32 * shape[1]  # two position ulps; the values'
            np.testing.assert_allclose(mean[1][lit] - mean[0][lit], -shift, rtol=0, atol=tol)

            # assemble: the DataSet names the mask, and the maps rendered through as e2dx, e2dy
            asm = sim.stages.stage_assemble(preps["mask"], os.path.join(tmp, "root_m"), "s", "d", log=lambda m: None)
            ds = imaged11.read_dataset(anri.io.provenance.read_provenance(asm)["resolved"]["dataset_file"])
            self.assertEqual(ds["maskfile"], os.path.abspath(mask_file))
            asm = sim.stages.stage_assemble(preps["plain"], os.path.join(tmp, "root_p"), "s", "d", log=lambda m: None)
            ds = imaged11.read_dataset(anri.io.provenance.read_provenance(asm)["resolved"]["dataset_file"])
            self.assertEqual((ds["maskfile"], ds["e2dxfile"]), ("", ""))
            sim.stages.stage_render(preps["spatial"], log=lambda m: None)
            asm = sim.stages.stage_assemble(preps["spatial"], os.path.join(tmp, "root_s"), "s", "d", log=lambda m: None)
            ds = imaged11.read_dataset(anri.io.provenance.read_provenance(asm)["resolved"]["dataset_file"])
            np.testing.assert_array_equal(imaged11.read_spatial(ds)[0], np.full(shape, shift, np.float32))


class TestParameterFile(unittest.TestCase):
    def test_instrument_from_tables(self):
        """The beam's spreads and the detector's response come from the parameter file; an option wins over it; a
        value neither gives is refused, never assumed."""
        from anri.io import params

        det = params.detector_table(PARS, (2162, 2068), "set")
        det["psf"] = {"core": params.quantity(0.29, "px"), "wing": params.quantity(1.28, "px"),
                      "fraction": params.quantity(0.32, "1")}  # fmt: skip
        det["sensor"] = {"thickness": params.quantity(750.0, "um"), "absorption": params.quantity(111.0, "um")}
        beam = {"wavelength": params.quantity(PARS["wavelength"], "angstrom"), "bandwidth": params.quantity(3e-4, "1"),
                "profile": "gaussian", "fwhm": params.quantity(8.0, "um"), "polarisation": params.quantity(0.98, "1")}  # fmt: skip
        tables = {"gonio": {"instrument": "ESRF_ID11_NSCOPE", "omega": "rot", "dty": "dty"}, "beam": beam,
                  "optics": {"si_lens": {"convergence": params.quantity([1.5e-4, 1e-4], "rad")}},
                  "detector": {"eiger": det}}  # fmt: skip
        quiet = {"omega_step": 2.0, "dty_step": 8.0, "margin": 0.25, "absorption": False, "log": lambda m: None}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "block.toml")
            with open(path, "w") as f:
                f.write(params.dumps_tables(tables))
            map_file = two_phase_map(tmp)
            r = anri.io.provenance.read_provenance(sim.stages.stage_prepare(
                map_file, path, os.path.join(tmp, "a_prepare.h5"), **ROLES, **quiet))["resolved"]  # fmt: skip
            self.assertEqual((r["bandwidth"], r["beam_fwhm"], r["profile"], r["psf"], r["y0"]),
                             (3e-4, 8.0, "gaussian", 0.29, 0.0))  # fmt: skip
            self.assertEqual(r["polarisation"], 0.98)  # [beam] polarisation
            for k, v in (("convergence", [1.5e-4, 1e-4]), ("det_shape", [2162, 2068]), ("psf_wing", [0.32, 1.28]),
                         ("sensor", [111.0, 750.0])):  # fmt: skip
                self.assertEqual(list(r[k]), v, k)
            r = anri.io.provenance.read_provenance(sim.stages.stage_prepare(
                map_file, path, os.path.join(tmp, "b_prepare.h5"), **ROLES, bandwidth=1e-3, **quiet))["resolved"]  # fmt: skip
            self.assertEqual(r["bandwidth"], 1e-3)  # the option wins
            del beam["bandwidth"]
            with open(path, "w") as f:
                f.write(params.dumps_tables(tables))
            with self.assertRaisesRegex(ValueError, "give bandwidth"):
                sim.stages.stage_prepare(map_file, path, os.path.join(tmp, "c_prepare.h5"), **ROLES, **quiet)
            beam["bandwidth"] = params.quantity(3e-4, "1")
            del beam["polarisation"]  # never assumed either
            with open(path, "w") as f:
                f.write(params.dumps_tables(tables))
            with self.assertRaisesRegex(ValueError, "give polarisation"):
                sim.stages.stage_prepare(map_file, path, os.path.join(tmp, "d_prepare.h5"), **ROLES, **quiet)

    def test_halo_and_blur_from_tables(self):
        """A sensor's K lines and the psf's halo and blur reach the renderer's geometry through the shared response
        (anri.fwd.response), the lines weighted by the counter's threshold, or by their energy without one."""
        from anri.fwd import response
        from anri.io import params

        det = params.detector_table(PARS, (2162, 2068), "set")
        det["psf"] = {"core": params.quantity(0.29, "px"), "halo": params.quantity(0.2, "1"),
                      "blur": params.quantity(0.4, "px")}  # fmt: skip
        det["sensor"] = {"thickness": params.quantity(750.0, "um"), "absorption": params.quantity(111.0, "um"),
                         "fluorescence_energy": params.quantity([23.17, 27.47], "keV"),
                         "fluorescence_yield": params.quantity([0.7, 0.75], "1"),
                         "fluorescence_absorption": params.quantity([119.0, 62.0], "um"),
                         "fluorescence_edge": params.quantity([26.711, 31.814], "keV")}  # fmt: skip
        energy = params.HC / PARS["wavelength"]
        det["threshold"] = params.quantity(24.0, "keV")  # Cd K alpha below it, Te K alpha above
        beam = {"wavelength": params.quantity(PARS["wavelength"], "angstrom"), "bandwidth": params.quantity(3e-4, "1"),
                "profile": "gaussian", "fwhm": params.quantity(8.0, "um"), "polarisation": params.quantity(0.98, "1")}  # fmt: skip
        tables = {"gonio": {"instrument": "ESRF_ID11_NSCOPE", "omega": "rot", "dty": "dty"}, "beam": beam,
                  "optics": {"si_lens": {"convergence": params.quantity([1e-4, 1e-4], "rad")}},
                  "detector": {"eiger": det}}  # fmt: skip
        quiet = {"omega_step": 2.0, "dty_step": 8.0, "margin": 0.25, "absorption": False, "log": lambda m: None}
        self.assertGreater(energy, 31.814)  # both lines made
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "block.toml")
            map_file = two_phase_map(tmp)
            for name, thr, weights in (("counter", True, [0.75]), ("integrating", False, [0.7 * 23.17, 0.75 * 27.47])):
                if not thr:
                    del det["threshold"]
                with open(path, "w") as f:
                    f.write(params.dumps_tables(tables))
                prep = sim.stages.stage_prepare(map_file, path, os.path.join(tmp, f"{name}_prepare.h5"), **ROLES, **quiet)
                r = anri.io.provenance.read_provenance(prep)["resolved"]
                self.assertEqual([w for w, _ in r["halo_lines"]], weights, name)
                geom = sim.stages.load_prepare(prep)["geom"]
                share, sd = response.psf_mixture(0.29, 0.2, halo=(r["halo_shares"], r["halo_sds"]))
                np.testing.assert_array_equal(np.asarray(geom["psf_mix"]), np.stack([share, sd], 1), name)
                self.assertEqual(geom["sensor_blur"], 0.4)

    def test_core_slow_from_tables(self):
        """A core wider along the slow axis (det-psf-slow) reaches the renderer as sig_psf_slow2, core_slow^2 -
        core^2; without it, no such key (a round core)."""
        from anri.io import params

        det = params.detector_table(PARS, (2048, 2048), "set")
        det["psf"] = {"core": params.quantity(0.5, "px"), "core_slow": params.quantity(0.75, "px")}
        beam = {"wavelength": params.quantity(PARS["wavelength"], "angstrom"), "bandwidth": params.quantity(3e-4, "1"),
                "profile": "gaussian", "fwhm": params.quantity(8.0, "um"), "polarisation": params.quantity(0.98, "1")}  # fmt: skip
        tables = {"gonio": {"instrument": "ESRF_ID11_NSCOPE", "omega": "rot", "dty": "dty"}, "beam": beam,
                  "optics": {"si_lens": {"convergence": params.quantity([1e-4, 1e-4], "rad")}},
                  "detector": {"frelon": det}}  # fmt: skip
        quiet = {"omega_step": 2.0, "dty_step": 8.0, "margin": 0.25, "absorption": False, "log": lambda m: None}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "block.toml")
            map_file = two_phase_map(tmp)
            for slow, want in ((True, 0.75**2 - 0.5**2), (False, None)):
                if not slow:
                    del det["psf"]["core_slow"]
                with open(path, "w") as f:
                    f.write(params.dumps_tables(tables))
                self.assertEqual(params.response(params.load(path)["tables"])["psf_core_slow"], 0.75 if slow else None)
                prep = sim.stages.stage_prepare(map_file, path, os.path.join(tmp, f"{slow}_prepare.h5"), **ROLES, **quiet)
                self.assertEqual(sim.stages.load_prepare(prep)["geom"].get("sig_psf_slow2"), want)

    def test_taper_read_and_not_simulated(self):
        """A detector's taper table (det-taper) is read whole by the parameter reader, half of one refused, and the
        simulator, which draws one point spread for every peak, refuses it rather than leave it out."""
        from anri.io import params

        det = params.detector_table(PARS, (2048, 2048), "set")
        det["psf"] = {"core": params.quantity(0.5, "px")}
        det["taper"] = {"centre": params.quantity([1000.0, 1030.0], "px"), "radius": params.quantity(1000.0, "px"),
                        "widths": params.quantity([1.0, 8.0], "px"), "alpha": params.quantity([0.0, 0.0676], "1"),
                        "beta": params.quantity([0.17, 0.0139], "1"),
                        "gamma": params.quantity([0.0215, 0.0291], "1")}  # fmt: skip
        beam = {"wavelength": params.quantity(PARS["wavelength"], "angstrom"), "bandwidth": params.quantity(3e-4, "1"),
                "profile": "gaussian", "fwhm": params.quantity(8.0, "um"), "polarisation": params.quantity(0.98, "1")}  # fmt: skip
        tables = {"gonio": {"instrument": "ESRF_ID11_NSCOPE", "omega": "rot", "dty": "dty"}, "beam": beam,
                  "optics": {"si_lens": {"convergence": params.quantity([1e-4, 1e-4], "rad")}},
                  "detector": {"frelon": det}}  # fmt: skip
        quiet = {"omega_step": 2.0, "dty_step": 8.0, "margin": 0.25, "absorption": False, "log": lambda m: None}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "block.toml")
            with open(path, "w") as f:
                f.write(params.dumps_tables(tables))
            t = params.response(params.load(path)["tables"])["taper"]
            self.assertEqual(t, {"centre": (1000.0, 1030.0), "radius": 1000.0, "widths": (1.0, 8.0),
                                 "alpha": (0.0, 0.0676), "beta": (0.17, 0.0139), "gamma": (0.0215, 0.0291)})  # fmt: skip
            with self.assertRaisesRegex(ValueError, "renderer does not draw"):
                sim.stages.stage_prepare(two_phase_map(tmp), path, os.path.join(tmp, "p.h5"), **ROLES, **quiet)
            del det["taper"]["gamma"]
            with open(path, "w") as f:
                f.write(params.dumps_tables(tables))
            with self.assertRaisesRegex(KeyError, "gamma missing"):
                params.response(params.load(path)["tables"])


if __name__ == "__main__":
    unittest.main()
