"""anri.calib.detector: the detector stage's fit recovers the beam's spreads and the point spread it was rendered with.

The cube's chord, the rate prediction and the omega spread; the recovery of a rendered rotation is checked at level 4
outside the unit tests (its compile alone takes minutes).
"""

import unittest
from unittest import mock

import jax
import numpy as np

import anri.crystal.structure
import anri.maths.rotation
from anri.calib import detector
from anri.io.imaged11 import geom_from_pars
from tests.gonio import nscope_pars

jax.config.update("jax_enable_x64", True)

PARS = {
    "y_center": 1024.0, "y_size": 75.0, "tilt_y": 0.0, "z_center": 1024.0, "z_size": 75.0, "tilt_z": 0.0,
    "tilt_x": 0.0, "distance": 150e3, "o11": -1, "o12": 0, "o21": 0, "o22": -1,
    "wavelength": 12.398419843320026 / 72.0, "wedge": 0.0, "chi": 0.0,
}  # fmt: skip
TRUE = {"bandwidth": 5e-4, "ky": 6e-5, "kz": 7e-5, "core": 0.15, "wing": 1.2, "fraction": 0.1}
SENSOR = (1 / 431.0, 750.0)


def simulate(seed: int = 0) -> tuple:
    """A random Si orientation's UBI, its fcc reflections to |h| <= 5, and a geometry with the beam's spreads."""
    rng = np.random.default_rng(seed)
    U = np.asarray(anri.maths.rotation.random_rotations(1, rng)[0])
    ubi = np.linalg.inv(U @ anri.crystal.structure.B_matrix(np.array([5.431] * 3 + [90.0] * 3)))
    hkls = np.array([h for h in np.ndindex(9, 9, 9)], float) - 4
    hkls = hkls[(np.abs(hkls).sum(1) > 0) & (np.all(hkls % 2 == 0, 1) | np.all(hkls % 2 == 1, 1))]  # fcc
    hkls = hkls[np.linalg.norm(hkls, axis=1) <= 5]
    pars, gonio = nscope_pars(PARS)
    geom = geom_from_pars(pars, gonio, 0.0, PARS["wavelength"] * TRUE["bandwidth"], TRUE["ky"], TRUE["kz"], 1e4, 1.0,
                          psf_mix=((1 - TRUE["fraction"], TRUE["core"]), (TRUE["fraction"], TRUE["wing"])),
                          sensor=SENSOR)  # fmt: skip
    return ubi, hkls, geom


class TestLength(unittest.TestCase):
    def test_length_at(self):
        """The chord is each knot's at the knots, geometric between neighbours, the end's beyond."""
        import jax.numpy as jnp

        knots = jnp.array([0.0, 10.0, 20.0])
        log_sd = jnp.log(jnp.array([10.0, 40.0, 20.0]))
        got = np.asarray(detector.length_at(jnp.array([0.0, 5.0, 10.0, 15.0, 20.0, -3.0, 25.0]), knots, log_sd))
        eps = np.finfo(float).eps  # the exponential of an interpolated log: a few ulps
        np.testing.assert_allclose(got, [10.0, 20.0, 40.0, np.sqrt(800.0), 20.0, 10.0, 20.0], rtol=4 * eps)
        one = np.asarray(detector.length_at(jnp.array([0.0, 90.0, 359.0]), jnp.array([0.0]), jnp.log(jnp.array([120.0]))))
        np.testing.assert_allclose(one, 120.0, rtol=4 * eps)  # one knot: one length at every omega

    def test_beam_nodes(self):
        """The nodes lie on the beam's line, centred where it passes closest to the centre, with the chord's variance
        (a box of length L: L^2 / 12)."""
        import jax.numpy as jnp

        _, _, geom = simulate()
        centre = jnp.array([3.0, -2.0, 1.0])
        pos, w = detector.beam_nodes(jnp.array([0.0, 37.0]), centre, jnp.array([10.0, 25.0]), geom, 0.0)
        eps = np.finfo(float).eps
        np.testing.assert_allclose(w.sum(1), 1.0, rtol=w.shape[1] * eps)  # a sum of the nodes' weights
        pos, w = np.asarray(pos), np.asarray(w)
        for p, L in zip(pos, (10.0, 25.0)):
            d = p - p.mean(0)
            u = d[-1] / np.linalg.norm(d[-1])
            np.testing.assert_allclose(np.cross(d, u), 0.0, atol=8 * eps * np.abs(d).max())  # on one line, to rounding
            mean = (w[0][:, None] * p).sum(0)
            np.testing.assert_allclose(np.dot(np.asarray(centre) - mean, u), 0.0,
                                       atol=8 * eps * max(np.abs(centre).max(), np.abs(mean).max()))  # closest to the centre
            np.testing.assert_allclose((w[0] * (d @ u) ** 2).sum(), L**2 / 12, rtol=16 * eps)  # a weighted sum of squares


class TestRate(unittest.TestCase):
    def test_peak_rate(self):
        """det-rate: the brightest pixel's counts over the frames, over sqrt(2 pi) times the crossing's sd in time."""
        lam = np.ones((1, 3, 5, 5))
        lam[0, :, 2, 2] += [10.0, 20.0, 10.0]
        rate = detector.peak_rate(lam, np.array([1.0]), np.array([0.01]), 0.002, 0.05)
        np.testing.assert_allclose(float(rate[0]), 40.0 / (np.sqrt(2 * np.pi) * 0.01 * 0.002 / 0.05), rtol=4 * np.finfo(float).eps)

    def test_dark_model_has_no_rate(self):
        """det-rate: a spot whose model is at its background (rate 0), below it or not finite is left out, not used."""
        rate = np.array([1e6, 2e7, 0.0, -3.0, np.nan, np.inf])
        use, none = detector.below_rate(rate, 1e7)
        np.testing.assert_array_equal(use, [True, False, False, False, False, False])
        np.testing.assert_array_equal(none, [False, False, True, True, True, True])


class TestFillingMode(unittest.TestCase):
    def test_quasi_continuous(self):
        """Uniform, 7/8+1 and hybrid modes are quasi-continuous; 16- and 4-bunch are not; anything else is unknown."""
        for mode in ("Uniform", "7/8+1", "7/8 multibunch", "28\u00d712+1", "28 x 12 + 1 hybrid", "Hybrid"):
            self.assertIs(detector.quasi_continuous(mode), True, mode)
        for mode in ("16 bunch", "16-bunch", "4 bunch", "4bunch", "4 Bunch"):
            self.assertIs(detector.quasi_continuous(mode), False, mode)
        for mode in (None, "", "single bunch", "Delivery"):
            self.assertIsNone(detector.quasi_continuous(mode), mode)


class TestOmegaSpread(unittest.TestCase):
    def test_spread_grows_with_the_bandwidth(self):
        """omega_spread is the beam's omega sd: zero with no spreads, larger with a larger bandwidth."""
        ubi, hkls, geom = simulate()
        h, br = hkls[:4], np.zeros(4, int)
        zero = detector.omega_spread(ubi, np.zeros(3), h, br, geom, 0.0, 0.0, 0.0, 0.0)
        a = detector.omega_spread(ubi, np.zeros(3), h, br, geom, 0.0, 1e-4, 0.0, 0.0)
        b = detector.omega_spread(ubi, np.zeros(3), h, br, geom, 0.0, 2e-4, 0.0, 0.0)
        ok = np.isfinite(a)
        np.testing.assert_array_equal(zero[ok], 0.0)
        np.testing.assert_array_equal(b[ok], 2 * a[ok])  # sd linear in the bandwidth: doubling is exact in binary


class TestEdge(unittest.TestCase):
    def test_omega_centre_batched(self):
        """omega_centre over many spots is each spot's centroid omega, called alone."""
        from anri.fwd.render import _centroid

        ubi, hkls, geom = simulate()
        h, br = hkls[:6], np.array([0, 1, 0, 1, 0, 1])
        got = detector.omega_centre(ubi, np.zeros(3), h, br, geom, 0.0)
        for k in range(len(h)):
            mu, _ = _centroid(ubi, np.zeros(3), h[k], 1.0 - 2.0 * br[k], geom["wavelength"], 0.0, 0.0, 0.0, geom)
            # jitted and batched against one eager call: the same operations, fused differently, so a few ulps of
            # an angle up to 360 degrees
            self.assertLess(abs(got[k] - float(mu[2])), 8 * np.finfo(float).eps * 360.0)

    def test_edge_distance(self):
        """Signed distance to the nearest exposed edge: positive inside a range, negative in a gap, modulo 360; ranges
        past the scan's end (NaN) ignored. An interlaced scan's two passes, moved apart: [0, 0.2) and [0.25, 0.45)."""
        lo = np.array([0.0, 0.25, 359.75, np.nan])
        hi = np.array([0.2, 0.45, 359.95, np.nan])
        om = np.array([0.1, 0.225, 0.19, 359.98, 360.1, 0.5])
        want = np.array([0.1, -0.025, 0.01, -0.02, 0.1, -0.05])
        np.testing.assert_allclose(detector.edge_distance(om, lo, hi), want, atol=1e-12)


class TestHold(unittest.TestCase):
    def test_parametrisation(self):
        """theta = theta0 + P dphi: a held value has no fitted parameter (its row of P is zero, so a step leaves it at
        its start), every other one has its own; one convergence ties ky and kz to one."""
        n = len(detector.SHARED) - 1 + 3  # the six spreads and three knots
        P = detector.parametrisation(n)
        np.testing.assert_array_equal(P, np.eye(n))
        for hold, rows in (({"psf", "bandwidth"}, [0, 3, 4, 5]), ({"convergence"}, [1, 2]), ({"length"}, [6, 7, 8]),
                           ({"psf", "bandwidth", "length"}, [0, 3, 4, 5, 6, 7, 8])):
            P = detector.parametrisation(n, hold=tuple(sorted(hold)))
            self.assertEqual(P.shape, (n, n - len(rows)))
            np.testing.assert_array_equal(P[rows], 0.0)
            free = [i for i in range(n) if i not in rows]
            np.testing.assert_array_equal(P[free], np.eye(len(free)))  # the rest fitted as before
        P = detector.parametrisation(n, one_convergence=True, hold=("psf",))
        np.testing.assert_array_equal(P[1], P[2])  # ky and kz one parameter
        np.testing.assert_array_equal(P[3:6], 0.0)
        self.assertEqual(P.shape, (n, n - 1 - 3))

    def test_core_slow_rows(self):
        """A core wider along the slow axis (det-psf-slow) adds core_slow after the core: held with the psf, and the
        crystal's rows after it."""
        names = detector.shared_names(True, True, 1, slow=True)
        self.assertEqual(names[3:6], ["core", "core_slow", "fraction"])
        self.assertEqual(detector.hold_rows("psf", halo=True, box=True, slow=True), (3, 4, 5))
        self.assertEqual(detector.hold_rows("shape", halo=True, box=True, slow=True), (6, 7, 8, 9))
        self.assertEqual(len(names), 10)  # the crystal: the four numbers of its covariance that turn with omega
        with self.assertRaises(ValueError):  # a box crystal's size is always held, a chord's length not here
            detector.hold_rows("length", halo=True, box=True, slow=True)
        P = detector.parametrisation(len(names), hold=("psf",), halo=True, box=True, slow=True)
        np.testing.assert_array_equal(P[3:6], 0.0)
        self.assertEqual(P.shape, (len(names), len(names) - 3))


class TestSolve(unittest.TestCase):
    def test_schur_complement(self):
        """_solve undamped is the Newton step of the whole system, and its Schur complement's inverse the whole
        inverse's shared block, a spot's dead parameter (zero row: one that changes no cell) left out."""
        rng = np.random.default_rng(0)
        ns, n_spots, kk = 3, 4, len(detector.PER_SPOT)
        F = np.zeros((n_spots, ns + kk, ns + kk))
        for j in range(n_spots):
            m = rng.normal(size=(ns + kk, ns + kk))
            F[j] = m @ m.T + np.eye(ns + kk)
        F[2, ns + kk - 1, :], F[2, :, ns + kk - 1] = 0.0, 0.0  # spot 2's last parameter changes no cell
        g = rng.normal(size=(n_spots, ns + kk))
        g[2, ns + kk - 1] = 0.0
        # the whole system: shared first, then each spot's kk
        n = ns + kk * n_spots
        H, gg = np.zeros((n, n)), np.zeros(n)
        for j in range(n_spots):
            o = ns + kk * j
            H[:ns, :ns] += F[j, :ns, :ns]
            H[o : o + kk, :ns], H[:ns, o : o + kk] = F[j, ns:, :ns], F[j, :ns, ns:]
            H[o : o + kk, o : o + kk] = F[j, ns:, ns:]
            gg[:ns] += g[j, :ns]
            gg[o : o + kk] = g[j, ns:]
        keep = np.arange(n) != ns + kk * 2 + kk - 1
        step = np.zeros(n)
        step[keep] = -np.linalg.solve(H[np.ix_(keep, keep)], gg[keep])
        dt, ds, S = detector._solve(g, F, ns, 0.0)
        # two solves of one system: each to its forward error, condition number x eps
        Hk = H[np.ix_(keep, keep)]
        tol = 2 * np.linalg.cond(Hk) * np.finfo(float).eps
        np.testing.assert_allclose(dt, step[:ns], rtol=0, atol=tol * np.abs(step).max())
        np.testing.assert_allclose(ds.ravel(), step[ns:], rtol=0, atol=tol * np.abs(step).max())
        Ci = np.linalg.inv(Hk)[:ns, :ns]
        np.testing.assert_allclose(np.linalg.inv(S), Ci, rtol=0, atol=tol * np.abs(Ci).max())

    def test_damped_step_descends(self):
        """A damped step is a descent direction: the damped matrix stays positive definite."""
        rng = np.random.default_rng(1)
        m = rng.normal(size=(3, 8, 8))
        F = m @ m.transpose(0, 2, 1) + np.eye(8)
        g = rng.normal(size=(3, 8))
        dt, ds, _ = detector._solve(g, F, 3, 10.0)
        self.assertLess(g[:, :3].sum(0) @ dt + np.sum(g[:, 3:] * ds), 0.0)
        dt, ds, _ = detector._solve(g, F, 3, 10.0, np.r_[np.ones(7), 25.0])
        self.assertLess(g[:, :3].sum(0) @ dt + np.sum(g[:, 3:] * ds), 0.0)

    def test_floor_bounds_a_weak_parameter(self):
        """det-damping: a spot parameter whose cells change by eps (score ~ eps, information ~ eps^2: a faint spot's log
        intensity) steps by ~1 / eps damped by its diagonal alone, by at most |g| s^2 / mu with the floor, whatever eps;
        undamped, the floor changes nothing."""
        rng = np.random.default_rng(2)
        ns, n_spots, n_cells = 2, 3, 40
        kk = len(detector.PER_SPOT)
        floor = np.r_[np.ones(ns + kk - 1), 1.0 / 0.2**2]  # the weak parameter's scale s = 0.2
        steps = []
        for eps in (1e-2, 1e-4, 1e-6):
            J = rng.normal(size=(n_spots, n_cells, ns + kk))
            J[:, :, -1] *= eps  # the weak parameter: its cells barely change
            r = rng.normal(size=(n_spots, n_cells))
            g, F = np.einsum("jc,jck->jk", r, J), np.einsum("jck,jcl->jkl", J, J)
            mu = 1.0
            _, plain, _ = detector._solve(g, F, ns, mu, np.zeros(ns + kk))  # the diagonal alone: the old damping
            _, ds, _ = detector._solve(g, F, ns, mu, floor)
            steps.append((np.abs(plain[:, -1]).max(), np.abs(ds[:, -1]).max()))
            # the weak parameter alone: |g| s^2 / mu bounds it (its coupling, of order eps, only lowers it further)
            self.assertLessEqual(np.abs(ds[:, -1]).max(), 2 * np.abs(g[:, -1]).max() / (mu * floor[-1]) + 1e-12)
            a0, b0, _ = detector._solve(g, F, ns, 0.0, floor)
            a1, b1, _ = detector._solve(g, F, ns, 0.0)
            np.testing.assert_array_equal(a0, a1)  # undamped: the floor is multiplied by mu = 0
            np.testing.assert_array_equal(b0, b1)
        plain = [p for p, _ in steps]
        self.assertGreater(plain[-1], 1e3 * plain[0])  # without the floor the step grows as 1 / eps
        self.assertLess(max(f for _, f in steps), 1.0)  # with it, bounded

class TestKnots(unittest.TestCase):
    def test_refuses_a_knot_without_spots(self):
        """A knot of the path length with no spot within its neighbours' spacing has no information: fit_spots refuses
        before it renders, naming the knot."""
        n, w = 4, (3, 5, 5)
        gr = {"counts": np.ones((n, *w)), "good": np.ones((n, *w), bool), "hkl": np.ones((n, 3), int),
              "branch": np.ones(n), "omega": np.array([1.0, 2.0, 3.0, 4.0]),
              "origin": (np.zeros(n, int), np.zeros(n, int), np.zeros(n, int))}  # fmt: skip
        row = {"omega_sorted": np.linspace(0.0, 180.0, 900)}
        start = {"bandwidth": 1e-3, "ky": 6e-5, "kz": 6e-5, "core": 1.0, "wing": 3.0, "fraction": 0.2, "length": 100.0}
        crystal = {"ubi": np.eye(3), "centre": np.zeros(3), "dty": 0.0}
        with self.assertRaisesRegex(ValueError, "knots have no spot"):
            detector.fit_spots([gr], crystal, {}, row, (64, 64), start, knots=5)



class TestTaper(unittest.TestCase):
    def test_refuses_half_a_taper(self):
        """A taper's widths without the spots' shares, or the shares without the widths: fit_spots refuses."""
        n, w = 4, (3, 5, 5)
        gr = {"counts": np.ones((n, *w)), "good": np.ones((n, *w), bool), "hkl": np.ones((n, 3), int),
              "branch": np.ones(n), "omega": np.array([1.0, 2.0, 3.0, 4.0]),
              "origin": (np.zeros(n, int), np.zeros(n, int), np.zeros(n, int))}  # fmt: skip
        row = {"omega_sorted": np.linspace(0.0, 180.0, 900)}
        start = {"bandwidth": 1e-3, "ky": 6e-5, "kz": 6e-5, "core": 1.0, "wing": 3.0, "fraction": 0.2, "length": 100.0}
        crystal = {"ubi": np.eye(3), "centre": np.zeros(3), "dty": 0.0}
        for groups, taper in (([gr], np.array([1.0, 8.0])), ([{**gr, "taper": np.zeros((n, 2))}], None)):
            with self.assertRaisesRegex(ValueError, "both or neither"):
                detector.fit_spots(groups, crystal, {}, row, (64, 64), start, knots=1, taper=taper)

    def test_shares_refused_beyond_one(self):
        """Shares summing to more than one (a position beyond the field the law was measured on) are refused."""
        from anri.fwd import response

        taper = {"centre": (0.0, 0.0), "radius": 100.0, "widths": (1.0, 8.0), "alpha": (0.0, 0.1), "beta": (0.3, 0.1),
                 "gamma": (0.0, 0.1)}  # fmt: skip
        self.assertAlmostEqual(float(response.taper_shares(taper, np.array([[100.0, 0.0]])).sum()), 0.6)
        with self.assertRaisesRegex(ValueError, "at most 1"):
            response.taper_shares(taper, np.array([[300.0, 0.0]]))

if __name__ == "__main__":
    unittest.main()


def _program_case() -> tuple:
    """A detector fit shaped like the stage's (two groups of windows, a distortion map, one knot), random counts."""
    from anri.fwd.render import make_row

    ubi, _, _ = simulate()
    pars, gonio = nscope_pars(PARS)
    geom = geom_from_pars(pars, gonio, 0.0, 0.0, 0.0, 0.0, 1e4, 1.0, sensor=SENSOR)
    det = (256, 256)
    geom["spatial"] = (np.zeros(det, np.float32), np.zeros(det, np.float32))
    om = np.arange(-180.0, 180.0, 0.25) + 0.125
    row = make_row(om, np.zeros_like(om))
    rng = np.random.default_rng(0)
    groups = []
    for n, (F, S) in ((10, (5, 7)), (3, (9, 9))):
        first, r0, c0 = rng.integers(10, 1400, n), rng.integers(20, 200, n), rng.integers(20, 200, n)
        groups.append({"counts": rng.poisson(3.0, (n, F, S, S)).astype(float), "good": np.ones((n, F, S, S), bool),
                       "hkl": rng.integers(-4, 5, (n, 3)), "branch": rng.integers(0, 2, n), "omega": om[first + F // 2],
                       "origin": (first, np.repeat(r0[:, None], F, 1), np.repeat(c0[:, None], F, 1))})  # fmt: skip
    start = {"bandwidth": 5e-4, "ky": 6e-5, "kz": 6e-5, "core": 0.2, "wing": 1.3, "fraction": 0.1, "length": 100.0}
    return groups, {"ubi": ubi, "centre": np.zeros(3), "dty": 0.0}, geom, row, det, start


class TestProgram(unittest.TestCase):
    def test_one_compile_and_its_size(self):
        """The fit's scoring program compiles once for the fit and the refit of fewer spots (those left out are
        masked), its optimised HLO stays near its recorded size (a program that grows fails here, not on a GPU), and
        it keeps its fusion barriers (anri.maths.utils.fusion_barrier: without them XLA:GPU's compile took 20 min)."""
        groups, crystal, geom, row, det, start = _program_case()
        real_jit, seen = jax.jit, {}

        def spy(f, *a, **k):
            j = real_jit(f, *a, **k)
            if getattr(f, "__name__", "") != "_scores":
                return j

            def call(*args):
                seen["jit"], seen["args"] = j, args
                return j(*args)

            return call

        with mock.patch.object(jax, "jit", spy):
            detector.fit_spots(groups, crystal, geom, row, det, start, knots=1, max_iter=0)
            fewer = [{**g, "use": np.arange(len(g["hkl"])) % 2 == 0} for g in groups]
            detector.fit_spots(fewer, crystal, geom, row, det, start, knots=1, max_iter=0)
        self.assertEqual(seen["jit"]._cache_size(), 1)  # the refit of fewer spots from the same program
        lowered = seen["jit"].lower(*seen["args"])
        if getattr(jax.lax, "optimization_barrier", None) is not None:
            self.assertIn("optimization_barrier", lowered.as_text())
        size = len(lowered.compile().as_text().splitlines())
        # recorded on JAX 0.12.1 (CPU): 105,642 lines; another JAX differs, but not by half
        self.assertLess(size, 160_000, f"the scoring program has grown to {size} lines of optimised HLO")

    def test_box_program(self):
        """A crystal in a box beam (det-box-cov) runs through the same program: one source with its covariance per
        spot, its vertical variance and horizontal mean held at the cube's a^2/12, its four other numbers fitted, and its optimised HLO under the chord's bound (the
        program's size does not grow with the sources per spot, a batch axis: the box's cost was its 64 renders)."""
        groups, crystal, geom, row, det, start = _program_case()
        real_jit, seen = jax.jit, {}

        def spy(f, *a, **k):
            j = real_jit(f, *a, **k)
            if getattr(f, "__name__", "") != "_scores":
                return j

            def call(*args):
                seen.setdefault("calls", []).append((j, args))
                return j(*args)

            return call

        with mock.patch.object(jax, "jit", spy):
            out = detector.fit_spots(groups, crystal, geom, row, det, start, knots=1, max_iter=1, box=True)
        self.assertEqual(out["shape"].shape, (4,))
        self.assertTrue(np.all(np.isfinite(out["shape"])))
        a2 = 100.0**2 / 12
        # exp(2 log a) / 12: log a rounds by an ulp of ln a, which exp turns into a relative error 2 ln a eps, plus
        # an ulp each for exp, the division and the mean
        rtol = (2 * np.log(100.0) + 3) * np.finfo(float).eps
        np.testing.assert_allclose([out["cov"][2, 2], (out["cov"][0, 0] + out["cov"][1, 1]) / 2], a2, rtol=rtol)
        self.assertTrue(np.isfinite(out["eigen"]) and set(out["eigen_vector"]) <= set(detector.shared_names(
            True, False, 1)) | {"ky=kz"})
        self.assertEqual(out["size"], 100.0)
        j, args = seen["calls"][0]
        size = len(j.lower(*args).compile().as_text().splitlines())
        # recorded on JAX 0.12.1 (CPU): 117,777 lines (the chord's 115,799)
        self.assertLess(size, 160_000, f"the box's scoring program has grown to {size} lines of optimised HLO")
        with self.assertRaisesRegex(ValueError, "hold"):
            detector.fit_spots(groups, crystal, geom, row, det, start, knots=1, max_iter=0, box=True, hold=("length",))
