"""The histogram from raw frames (anri.index.raw): the background's fit, and the stage on a small raw dataset."""

import os
import tempfile
import unittest

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh

import anri.index as ix
import anri.io
from tests.gonio import ROLES, nscope_frame, nscope_params, nscope_pars

A_FE = 2.8665
PARS = {
    "y_center": 150.0, "y_size": 75.0, "tilt_y": 0.0, "z_center": 150.0, "z_size": 75.0, "tilt_z": 0.0,
    "tilt_x": 0.0, "distance": 60e3, "o11": -1, "o12": 0, "o21": 0, "o22": -1,
    "wavelength": 12.398419843320026 / 43.0, "wedge": 0.0, "chi": 0.0,
}  # fmt: skip
SHAPE = (300, 300)


def rate(tth):
    """The synthetic background, counts per pixel and frame at the reference flux: smooth, linear in 2theta."""
    return 0.5 + 0.05 * (tth - 10.0)


class TestFitProfiles(unittest.TestCase):
    def test_lines_excluded(self):
        """A profile's background through narrow lines: with the exclusion, the mean over 64 profiles is within 1% of
        the truth (noise ~0.3% for ~40000 counts per profile and ~15 splines); the lines hold ~7%, which a plain
        least-squares fit (no exclusion: a median of one bin) takes into the background. The scatter beyond Poisson
        of a Poisson profile is ~0."""
        g = np.random.default_rng(1)
        T, n, h = 400, 64, 0.02
        t0 = 4.0
        Bm = ix.raw.spline_basis(t0, T, h, 1.0)
        tc = t0 + (np.arange(T) + 0.5) * h
        N = np.full(T, 1000.0)
        truth = 0.1 + 0.02 * np.sin(tc)
        P = g.poisson(N * truth, (n, T)).astype(float)
        for j in range(n):
            for c in g.integers(10, T - 10, 3):
                P[j, c - 1 : c + 2] += 300.0
        base = np.zeros(T, bool)
        fit = ix.raw.fit_profiles(P, N, Bm, 1.0 / (N * truth), base, grow=3, half=25, rel=0.0)
        est = (fit["coef"] @ Bm.T).mean(0)
        self.assertLess(np.abs(est / truth - 1).max(), 0.01)
        plain = ix.raw.fit_profiles(P, N, Bm, 1.0 / (N * truth), base, grow=3, half=0, rel=0.0)
        self.assertGreater((plain["coef"] @ Bm.T).mean() / truth.mean() - 1, 0.04)  # the lines, kept
        self.assertFalse(fit["empty"].any())
        # a linear background (the running median follows it) with only Poisson scatter: none beyond it
        flat = g.poisson(N * n * (0.1 + 0.005 * (tc - t0))).astype(float)
        rel, poisson = ix.raw.profile_scatter(flat, N * n, base, 25)
        self.assertLess(rel, 0.5 * poisson)

    def test_running_median_is_nanmedian(self):
        """The sorted-window running median is nanmedian over the stacked windows, bit for bit: NaN bins, rows and
        windows with no value, an even count of values, the ends, and half = 0."""
        g = np.random.default_rng(3)
        r = (g.poisson(100, (6, 90)) / 1000).astype(np.float32)
        r[:, 30:45] = np.nan  # a ring: windows inside it hold no value
        r[g.random(r.shape) < 0.1] = np.nan
        r[2] = np.nan
        r[3, :4] = 0.0
        for half in (0, 1, 5, 25):
            rp = jnp.pad(jnp.asarray(r), ((0, 0), (half, half)), constant_values=jnp.nan)
            want = jnp.nanmedian(jnp.stack([rp[:, i : i + r.shape[1]] for i in range(2 * half + 1)], 2), 2)
            got = ix.raw._running_median(jnp.asarray(r), half)
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    def test_fit_chunk_program(self):
        """_fit_chunk compiles once for a shape, and its optimised HLO stays near its recorded size (one scan step
        for the running median, not a sort of every window)."""
        T, n, K = 670, 64, 10
        args = (jnp.ones((n, T), jnp.float32), jnp.ones(T, jnp.float32), jnp.ones((T, K), jnp.float32),
                jnp.ones(T, jnp.float32), jnp.zeros(T, bool), 3.0, 0.0)  # fmt: skip
        size = len(ix.raw._fit_chunk.lower(*args, grow=3, half=25).compile().as_text().splitlines())
        # recorded on JAX 0.12.1 (CPU): 1,401 lines; another JAX differs, but not by half
        self.assertLess(size, 2_100, f"_fit_chunk has grown to {size} lines of optimised HLO")

    def test_devices_and_chunks_agree(self):
        """The profiles are independent: over every device, in chunks that pad the last, or on one device in one
        call, the bins kept and the lines found are the same, and the coefficients agree to float32 rounding.

        Each call sums, in float32, A = sum_t B_t B_t^T w_t N_t^2 and r = sum_t B_t w_t N_t P_t over the T bins
        kept, in an order that depends on the program's shape, then solves the K x K system. Every term is
        nonnegative (B-splines, counts, weights), so each entry of A and r errs by at most (T + 3) u of itself
        (u = 2^-24: T - 1 additions, three products), which in the 2-norm is at most sqrt(K) (T + 3) u of A
        and (T + 3) u of r; Cholesky-like elimination of a K x K system adds about 3 K u. So each call's
        coefficients err by at most cond(A) ((T + 3) u (sqrt(K) + 1) + 3 K u) of their norm (to first order), and
        two calls differ by at most twice that. The profiles here have no noise, so no bin is a line, every bin is
        kept, and A is known in float64."""
        T, n, h = 200, 37, 0.02
        Bm = ix.raw.spline_basis(4.0, T, h, 1.0)
        g = np.random.default_rng(2)
        N = g.integers(500, 1500, (n, T)).astype(float)  # per profile: padded and split like the counts
        P = N * (0.1 + 0.01 * np.sin(np.arange(T) / 17.0))  # no noise: no lines
        base = np.zeros(T, bool)
        nd = len(jax.devices())
        self.assertGreater(nd, 1)  # conftest's anri.utils.setup: several CPU devices
        one = Mesh(np.array(jax.devices()[:1]), ("d",))
        lines = []
        a = ix.raw.fit_profiles(P, N, Bm, 1.0 / N, base, 3, 10, 0.0, mesh=one)  # one call
        before = ix.raw._fit_chunk._cache_size()
        b = ix.raw.fit_profiles(P, N, Bm, 1.0 / N, base, 3, 10, 0.0, chunk=10, log=lines.append)  # every device
        self.assertLessEqual(ix.raw._fit_chunk._cache_size() - before, 1)  # one compile for every chunk
        self.assertEqual(len(lines), -(-n // (-(-10 // nd) * nd)))
        np.testing.assert_array_equal(a["lines"], 0)
        np.testing.assert_array_equal(a["kept"], 1.0)
        for k in ("empty", "kept", "lines"):
            np.testing.assert_array_equal(a[k], b[k])
        K, u = Bm.shape[1], 2.0**-24
        A = np.einsum("tk,nt,tl->nkl", Bm, N, Bm)  # w N^2 = N
        c = np.linalg.solve(A, np.einsum("tk,nt->nk", Bm, P)[..., None])[..., 0]
        bound = 2 * np.linalg.cond(A) * ((T + 3) * u * (np.sqrt(K) + 1) + 3 * K * u) * np.linalg.norm(c, axis=1)
        diff = np.linalg.norm(a["coef"] - b["coef"], axis=1)
        self.assertTrue(np.all(diff <= bound), f"worst {np.max(diff / bound):.3g} of the bound")

def _write_raw(tmp, n_rows=2, n_fr=360, row_step=0.0):
    """A raw master file and an ImageD11-layout DataSet for it: Poisson background at rate(2theta) x the flux (each
    row's times 1 + row_step x row), spots on the first ring, and one pixel there saturated in one frame. Returns the frames [rows, frames, s, f], the flux
    [rows, frames], every pixel's 2theta, the rate per pixel and the saturated pixel (flat index)."""
    g = np.random.default_rng(3)
    cell = {"cell__a": A_FE, "cell__b": A_FE, "cell__c": A_FE, "cell_alpha": 90.0, "cell_beta": 90.0,
            "cell_gamma": 90.0, "cell_lattice_[P,A,B,C,I,F,R]": 229}  # fmt: skip
    parfile = anri.io.imaged11.write_pars(os.path.join(tmp, "pars"), PARS, {"Fe": cell})
    geom = anri.io.imaged11.geom_from_pars(
        *nscope_pars(PARS), 0.0, PARS["wavelength"] * 1e-4, 5e-5, 5e-5, sig_beam=0.5, voxel_size=1.0
    )
    tth, _ = ix.raw.pixel_tth_eta(geom, SHAPE)
    lam = rate(tth.reshape(SHAPE).astype(float))
    ring0 = float(ix.data.ring_table(np.array([A_FE] * 3 + [90.0] * 3), 229, PARS["wavelength"], 1)["tth"][0])
    on_ring = np.flatnonzero((np.abs(tth - ring0) < 0.05) & (np.abs(np.arange(tth.size) % SHAPE[1] - 150) < 140))
    om = (np.arange(n_fr) + 0.5) * (360.0 / n_fr)
    flux = 1.0 + 0.1 * np.sin(np.arange(n_rows * n_fr) / 50.0).reshape(n_rows, n_fr)
    flux *= 1.0 + row_step * np.arange(n_rows)[:, None]
    frames = np.zeros((n_rows, n_fr, *SHAPE), np.uint16)
    master = os.path.join(tmp, "raw.h5")
    with h5py.File(master, "w") as h:
        for k in range(n_rows):
            for f in range(n_fr):
                x = g.poisson(lam * flux[k, f]).astype(np.uint16)
                if f % 18 == 0:  # a spot on the first ring
                    p = g.choice(on_ring)
                    s, c = divmod(int(p), SHAPE[1])
                    x[s - 1 : s + 2, c - 1 : c + 2] += 200
                frames[k, f] = x
            if k == 1:
                frames[k, 100].flat[on_ring[0]] = 65535
            m = h.create_group(f"{k + 1}.1/measurement")
            m["eiger"] = frames[k]
            m["diffrz"], m["diffty"] = om, np.full(n_fr, float(k))
            m["mon"] = flux[k] * 1000.0
    dsdir = os.path.join(tmp, "fe", "fe_raw")
    os.makedirs(dsdir)
    with h5py.File(os.path.join(dsdir, "fe_raw_dataset.h5"), "w") as h:
        h["ybincens"] = np.arange(n_rows, dtype=float)
        h["ybinedges"] = np.arange(n_rows + 1) - 0.5
        h["obinedges"] = np.linspace(0.0, 360.0, n_fr + 1)
        h["omega"] = np.tile(om, (n_rows, 1))
        h["dty"] = np.repeat(np.arange(n_rows, dtype=float)[:, None], n_fr, 1)
        h["scans"] = np.array([f"{k + 1}.1" for k in range(n_rows)], dtype="S")
        h.attrs.update(masterfile=master, parfile=parfile, dtymotor="diffty", omegamotor="diffrz", y0=0.5,
                       detector="eiger")  # fmt: skip
    return frames, flux, tth, lam, int(on_ring[0])


class TestFitWithBackground(unittest.TestCase):
    def test_mlem_background(self):
        """mlem with a known background (lik-background): the deviance never rises; bg = 0 is the fit without one;
        from Poisson counts on a background 5x the signal it recovers the total occupancy to a few percent, where
        a fit that ignores the background takes the background as occupancy."""
        import jax.numpy as jnp

        from tests.unit.index.test_index import PARS, geometry, iron, rotations

        c, B, _ = iron()
        rings = ix.data.ring_table(*c, PARS["wavelength"], 2)
        pred = ix.search.predictions(rotations(16, 2), B, rings, geometry(), 0.2)
        rng = np.random.default_rng(5)
        pos = jnp.asarray(np.column_stack([rng.uniform(-4, 4, (32, 2)), np.zeros(32)]), jnp.float32)
        scan = {"y0": 0.0, "dty0": -6.0, "frame": nscope_frame(), "ystep": 1.0, "n_rows": 13, "om0": 0.0}
        dims = (1.0, 1.0, 360, 180)
        n_cells = 2 * 360 * 180 * 13
        ring_j = jnp.asarray(rings["ring_j"])
        cand = jnp.asarray(np.argsort(rng.uniform(size=(32, 16)), 1)[:, :4], jnp.int32)
        f_true = jnp.asarray(50 * rng.uniform(size=(32, 4)) * (rng.uniform(size=(32, 4)) > 0.5), jnp.float32)
        signal = np.asarray(ix.occupancy.forward(f_true, cand, pred, ring_j, pos, scan, dims, n_cells, 8))
        lit = signal > 0
        bg = np.where(lit, 5 * signal.sum() / lit.sum(), 0.0).astype(np.float32)  # on the bins the signal reaches
        d = jnp.asarray(rng.poisson(signal + bg), jnp.float32)
        f0 = jnp.ones((32, 4), jnp.float32)
        devs = []
        f, _ = ix.occupancy.mlem(d, cand, pred, ring_j, pos, scan, dims, f0, 30, 8, log=lambda m: None,
                                 callback=lambda it, f_, dev: devs.append(dev), rtol=0.0, bg=jnp.asarray(bg))  # fmt: skip
        self.assertTrue(all(b <= a * (1 + 1e-6) for a, b in zip(devs, devs[1:])))
        total = float(f_true.sum())
        self.assertLess(abs(float(f.sum()) / total - 1), 0.05)
        f_none, _ = ix.occupancy.mlem(d, cand, pred, ring_j, pos, scan, dims, f0, 30, 8, log=lambda m: None, rtol=0.0)
        self.assertGreater(float(f_none.sum()) / total, 3.0)  # the background taken as occupancy
        f_zero, _ = ix.occupancy.mlem(d, cand, pred, ring_j, pos, scan, dims, f0, 3, 8, log=lambda m: None, rtol=0.0,
                                      bg=jnp.zeros(n_cells, jnp.float32))  # fmt: skip
        f_ref, _ = ix.occupancy.mlem(d, cand, pred, ring_j, pos, scan, dims, f0, 3, 8, log=lambda m: None, rtol=0.0)
        np.testing.assert_array_equal(np.asarray(f_zero), np.asarray(f_ref))  # a background of zeros adds exact zeros


class TestRawStage(unittest.TestCase):
    def test_raw_histogram(self):
        """The histogram stage on raw frames: H and H_lit are the raw counts as the sparse path bins pixels (exactly),
        the exposure is the monitor, the background matches the synthetic one, a saturated pixel's bin is recorded,
        and the filter fits it with the background and no censoring."""
        quiet = lambda m: None
        with tempfile.TemporaryDirectory() as tmp:
            frames, flux, tth, lam, sat_px = _write_raw(tmp)
            cell = {"cell__a": A_FE, "cell__b": A_FE, "cell__c": A_FE, "cell_alpha": 90.0, "cell_beta": 90.0,
                    "cell_gamma": 90.0, "cell_lattice_[P,A,B,C,I,F,R]": 229}  # fmt: skip
            toml = nscope_params(os.path.join(tmp, "params"), PARS, {"Fe": cell},
                                 dataset=os.path.join(tmp, "fe", "fe_raw", "fe_raw_dataset.h5"))  # fmt: skip
            out = ix.stages.stage_histogram(tmp, "fe", "raw", os.path.join(tmp, "h.h5"), **ROLES, parfile=toml, rings=3,
                                            tth_tol=0.15,
                                            data="raw", monitor="mon", saturation=65535, workers=2,
                                            log=quiet)  # fmt: skip
            d = ix.stages.load_histogram(out)
            sc, n_r, n_k = d["scan"], d["n_rings"], d["scan"]["n_rows"]
            # the sparse path's binning of the same counts, every pixel a "sparse" pixel; 40 frames a call, summed on
            # the device (sums of whole counts: exact in float32 in any order)
            n_fr, chunk = frames.shape[1], 40
            s, f = np.divmod(np.arange(tth.size), SHAPE[1])
            s_c, f_c = (jnp.asarray(np.tile(a, chunk), jnp.float32) for a in (s, f))
            tol = jnp.asarray(d["rings"]["tth_tol"], jnp.float32)
            rt = jnp.asarray(d["rings"]["tth"], jnp.float32)
            want, want_lit = 0, 0
            b_e, b_o, n_e, n_o = ix.data.scan_bins(sc)
            for k in range(n_k):
                row = jnp.full(tth.size * chunk, k, jnp.int32)
                for j0 in range(0, n_fr, chunk):
                    v = jnp.asarray(frames[k, j0 : j0 + chunk].reshape(-1), jnp.float32)
                    om = np.repeat((np.arange(j0, j0 + chunk) + 0.5) * 360.0 / n_fr, tth.size).astype(np.float32)
                    x = ix.data.pixel_angles(s_c, f_c, jnp.asarray(om), d["geom"])
                    want = want + ix.data.histogram(x, v, row, rt, tol, sc["om0"], b_e, b_o, n_r, n_e, n_o, n_k)
                    want_lit = want_lit + ix.data.histogram(x, v, row * 0, rt, tol, sc["om0"], sc["b_e"], sc["b_o"],
                                                            n_r, sc["n_e"], sc["n_o"], 1)  # fmt: skip
            want, want_lit = np.asarray(want), np.asarray(want_lit)
            np.testing.assert_array_equal(np.asarray(d["H"]), want)
            np.testing.assert_array_equal(np.asarray(d["H_lit"]), want_lit)
            # exposure: the bin's flux over the median frames per bin (one frame per 1 deg bin here)
            x = flux / flux.mean()
            # float32 flux over a float32 median: two roundings, and the mean's here
            np.testing.assert_allclose(np.asarray(d["scan"]["exposure"]), x, rtol=4 * float(np.finfo(np.float32).eps))
            # background: the truth summed over each ring's cells and frames, within 1% (noise ~0.1%)
            bg = np.asarray(d["bg"]).reshape(n_r, n_e, n_o, n_k)
            cell = ix.raw.ring_cells(tth, np.zeros_like(tth), d["rings"]["tth"], d["rings"]["tth_tol"], 360.0, 1)
            for r in range(n_r):
                truth = lam.ravel()[cell == r].sum() * flux.sum()
                self.assertLess(abs(bg[r].sum() / truth - 1), 0.01, r)
            with h5py.File(out, "r") as h:
                sat = h["H_saturated"][()]
            self.assertEqual(cell[sat_px], 0)
            self.assertEqual(len(sat), 1)
            search = ix.stages.stage_search(out, os.path.join(tmp, "s.h5"), grid=3.0, log=quiet)
            msgs = []
            ix.stages.stage_filter(search, os.path.join(tmp, "f.h5"), min_comp=0.4, max_iter=5, log=msgs.append)
            self.assertTrue(any("no censoring" in m for m in msgs))
            # light everywhere (many small grains): no orientation above chance; the default fits them all
            with h5py.File(search, "r+") as h:
                h["completeness"][...] = 1.0
                h["provenance/results"].attrs["chance_completeness"] = 1.0
                n_grid = len(h["completeness"])
            msgs = []
            ix.stages.stage_filter(search, os.path.join(tmp, "f2.h5"), max_iter=2, log=msgs.append)
            self.assertTrue(any(f"all {n_grid} are fitted" in m for m in msgs))

    def test_raw_monitor_per_scan(self):
        """monitor_average="scan" (raw-monitor-scan): every frame's exposure is its scan's mean flux, nothing else
        changes, the filter is logged; refused without a monitor (the sparse route: test_index's test_half_scan)."""
        with tempfile.TemporaryDirectory() as tmp:
            _, flux, _, _, _ = _write_raw(tmp, row_step=0.2)  # rows 20% apart: a refill between them
            cell = {"cell__a": A_FE, "cell__b": A_FE, "cell__c": A_FE, "cell_alpha": 90.0, "cell_beta": 90.0,
                    "cell_gamma": 90.0, "cell_lattice_[P,A,B,C,I,F,R]": 229}  # fmt: skip
            toml = nscope_params(os.path.join(tmp, "params"), PARS, {"Fe": cell},
                                 dataset=os.path.join(tmp, "fe", "fe_raw", "fe_raw_dataset.h5"))  # fmt: skip
            quiet = lambda m: None
            with self.assertRaises(ValueError):  # no monitor
                ix.stages.stage_histogram(tmp, "fe", "raw", os.path.join(tmp, "x.h5"), instrument=ROLES["instrument"],
                                          omega=ROLES["omega"], dty=ROLES["dty"], parfile=toml, rings=3,
                                          monitor_average="scan", data="raw", log=quiet)  # fmt: skip
            msgs = []
            out = ix.stages.stage_histogram(tmp, "fe", "raw", os.path.join(tmp, "h.h5"), instrument=ROLES["instrument"],
                                            omega=ROLES["omega"], dty=ROLES["dty"], parfile=toml, rings=3,
                                            tth_tol=0.15, data="raw", monitor="mon", monitor_average="scan", workers=2,
                                            log=msgs.append)  # fmt: skip
            d = ix.stages.load_histogram(out)
        # one row per scan, one frame per omega bin: each bin's exposure is its row's mean flux over the frames' mean
        want = np.repeat((flux.mean(1) / flux.mean())[:, None], flux.shape[1], 1)
        np.testing.assert_allclose(np.asarray(d["scan"]["exposure"]), want, rtol=4 * float(np.finfo(np.float32).eps))
        self.assertTrue(any("averaged per scan" in m and "0 scans flagged" in m for m in msgs))

    def test_read_frames_errors(self):
        """read_frames: the outputs come in the tasks' order whatever order the workers finish in, and a task a worker
        cannot read stops the run with that task named (no hang)."""
        with tempfile.TemporaryDirectory() as tmp:
            frames, *_ = _write_raw(tmp, n_rows=1, n_fr=40)
            master = os.path.join(tmp, "raw.h5")
            pos = np.arange(frames[0, 0].size)
            tables = [ix.raw._table(pos, np.zeros(pos.size), 1, True, "counts")]
            tasks = [(a, "1.1", a, a + 4) for a in range(0, 40, 4)]
            got = []
            ix.raw.read_frames(master, tasks, tables, 3, lambda s, o: got.append((s, o[0][:, 0])), lambda m: None,
                               "test", detector="eiger")  # fmt: skip
            self.assertEqual([s for s, _ in got], [t[0] for t in tasks])
            np.testing.assert_array_equal(np.concatenate([o for _, o in got]), frames[0].reshape(40, -1).sum(1))
            with self.assertRaisesRegex(RuntimeError, "9.1 frames 0..3"):
                ix.raw.read_frames(master, [*tasks[:2], (8, "9.1", 0, 4)], tables, 2, lambda s, o: None,
                                   lambda m: None, "test", detector="eiger")  # fmt: skip

    def test_raw_skip_frames(self):
        """skip_frames: the listed frames are never read (junk there changes nothing: H and H_lit equal those of the
        same frames zeroed and read), their exposure is 0 and every other bin's unchanged; a listed frame the
        dataset does not hold is ignored, and the option is refused for sparse data."""
        skip = [(1, 37), (2, 200)]  # (row, frame); frame 37 of row 1 is in pass 1's sample too (every scan here)
        outs, msgs = {}, []
        for case in ("skip", "zeroed"):
            with tempfile.TemporaryDirectory() as tmp:
                _write_raw(tmp)
                with h5py.File(os.path.join(tmp, "raw.h5"), "r+") as h:
                    for k, f in skip:
                        h[f"{k}.1/measurement/eiger"][f] = 60000 if case == "skip" else 0
                cell = {"cell__a": A_FE, "cell__b": A_FE, "cell__c": A_FE, "cell_alpha": 90.0, "cell_beta": 90.0,
                        "cell_gamma": 90.0, "cell_lattice_[P,A,B,C,I,F,R]": 229}  # fmt: skip
                toml = nscope_params(os.path.join(tmp, "params"), PARS, {"Fe": cell},
                                     dataset=os.path.join(tmp, "fe", "fe_raw", "fe_raw_dataset.h5"))  # fmt: skip
                kw = dict(**ROLES, parfile=toml, rings=3, tth_tol=0.15, data="raw", monitor="mon", workers=2)
                if case == "skip":
                    listing = os.path.join(tmp, "skip.txt")
                    with open(listing, "w") as f:
                        f.write("# corrupt chunks\n" + "".join(f"{k}.1 {fr}\n" for k, fr in skip) + "9.1 3\n")
                    kw["skip_frames"] = listing
                    with self.assertRaises(ValueError):
                        ix.stages.stage_histogram(tmp, "fe", "raw", os.path.join(tmp, "x.h5"),
                                                  **{**kw, "data": "sparse"}, log=lambda m: None)  # fmt: skip
                out = ix.stages.stage_histogram(tmp, "fe", "raw", os.path.join(tmp, "h.h5"), **kw,
                                                log=msgs.append if case == "skip" else (lambda m: None))  # fmt: skip
                outs[case] = ix.stages.load_histogram(out)
        a, b = outs["skip"], outs["zeroed"]
        np.testing.assert_array_equal(np.asarray(a["H"]), np.asarray(b["H"]))
        np.testing.assert_array_equal(np.asarray(a["H_lit"]), np.asarray(b["H_lit"]))
        xa, xb = np.asarray(a["scan"]["exposure"]), np.asarray(b["scan"]["exposure"])
        gone = np.zeros(xa.shape, bool)
        for k, f in skip:  # one row per scan, one frame per omega bin here
            gone[k - 1, f] = True
        np.testing.assert_array_equal(xa[gone], 0.0)
        np.testing.assert_array_equal(xa[~gone], xb[~gone])
        self.assertTrue(any("skipped frames: 2 of the 3 listed" in m for m in msgs))


if __name__ == "__main__":
    unittest.main()
