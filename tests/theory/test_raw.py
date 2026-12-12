"""Proofs for docs/source/theory/raw.rst: the histogram from raw frames, the monitor as exposure, the background."""

import jax.numpy as jnp
import numpy as np
import sympy as sp

from tests.theory.common import agree, evaluate, float64, is_zero, rng, tol


def test_sum_is_poisson():
    """raw-sum: the generating function of a sum of independent Poisson counts is the product of theirs,
    exp(sum lambda_i (s - 1)): the sum is Poisson with the summed mean."""
    s = sp.Symbol("s")
    lam = sp.symbols("l1:5", positive=True)
    prod = sp.Mul(*[sp.exp(li * (s - 1)) for li in lam])
    assert is_zero(sp.powsimp(prod) - sp.exp(sum(lam) * (s - 1)))


def test_monitor_exposure():
    """raw-exposure: a count divided by the flux x has mean lambda / x and variance lambda / x^2 (ratio 1/x: not
    Poisson unless x = 1); and sum_j x_j L_j = xbar sum_j L_j + sum_j (x_j - xbar)(L_j - Lbar), exactly."""
    lam, x = sp.symbols("lambda x", positive=True)
    n = sp.Symbol("n", integer=True, nonnegative=True)
    pmf = lam**n * sp.exp(-lam) / sp.factorial(n)
    mean = sp.simplify(sp.summation(n / x * pmf, (n, 0, sp.oo)))
    second = sp.simplify(sp.summation((n / x) ** 2 * pmf, (n, 0, sp.oo)))
    var = sp.simplify(second - mean**2)
    assert is_zero(mean - lam / x)
    assert is_zero(var - lam / x**2)
    assert is_zero(var / mean - 1 / x)
    xs, Ls = sp.symbols("x1:4"), sp.symbols("L1:4")
    xbar, Lbar = sum(xs) / 3, sum(Ls) / 3
    lhs = sum(a * b for a, b in zip(xs, Ls))
    rhs = xbar * sum(Ls) + sum((a - xbar) * (b - Lbar) for a, b in zip(xs, Ls))
    assert is_zero(lhs - rhs)


def test_exposure_code():
    """raw-exposure's X_ok: dty_offsets with frame_weight gives each (row, omega bin) the sum of its frames' flux over
    the median number of frames per bin with frames. Exactly (multiples of 1/8)."""
    from anri.index.data import dty_offsets

    g = rng(51)
    n_rows, n_fr = 3, 12
    om = np.tile((np.arange(n_fr) + 0.5) * 30.0, (n_rows, 1))
    dty = np.repeat(np.arange(n_rows, dtype=float)[:, None], n_fr, 1)
    x = g.integers(6, 11, (n_rows, n_fr)) / 8
    edges = np.arange(n_rows + 1) - 0.5
    _, ex = dty_offsets(dty, om, edges, 1, 0.0, 60.0, 6, 0.0, 1.0, return_exposure=True, frame_weight=x)
    want = np.zeros((n_rows, 6))
    for r in range(n_rows):
        for f in range(n_fr):
            want[r, int(om[r, f] // 60)] += x[r, f]
    np.testing.assert_array_equal(ex, want / 2)  # two frames per bin


def test_scan_flux_code():
    """raw-monitor-scan against anri.index.data.scan_flux: each scan's mean, exact (Fractions) from integer readings; a
    scan with a 0 and one scattering far above the median scan's flagged (exact: their scatter is far from 3 times the
    median), and their means interpolated between their good neighbours in the scans' order, or the nearest at an end;
    the reference the frames' mean. Float64 sums of n readings: n + 8 ulps of the largest x."""
    from fractions import Fraction

    from anri.index.data import scan_flux

    readings = [[100, 102, 98, 100], [90, 91, 89], [80, 0, 81, 79], [70, 71, 69, 70, 70], [60, 120, 5, 55],
                [50, 51, 49], [40, 41, 39]]  # scans 2 (a zero) and 4 (scatter ~0.7) flagged; the rest ~0.01
    scan = np.concatenate([np.full(len(r), i) for i, r in enumerate(readings)])
    m = np.concatenate([np.asarray(r, np.float64) for r in readings])
    n = [len(r) for r in readings]
    mean = [Fraction(sum(r), len(r)) for r in readings]
    flagged = [False, False, True, False, True, False, False]
    m_s = list(mean)
    m_s[2] = (mean[1] + mean[3]) / 2  # halfway between scans 1 and 3
    m_s[4] = (mean[3] + mean[5]) / 2
    ref = sum(k * v for k, v in zip(n, m_s)) / sum(n)
    want_x = np.array([float(v / ref) for v in m_s])
    want_own = np.array([float(v / ref) for v in mean])
    x, own, got_flagged, _ = scan_flux(m, scan, len(readings))
    np.testing.assert_array_equal(got_flagged, flagged)
    t = tol(float(want_x.max()), len(m) + 8)
    np.testing.assert_allclose(x, want_x, **t)
    np.testing.assert_allclose(own, want_own, **tol(float(want_own.max()), len(m) + 8))
    # a flagged scan at the end takes the nearest good scan's mean
    x_end, _, f_end, _ = scan_flux(np.array([10.0, 10.0, 10.0, 0.0]), np.array([0, 0, 1, 1]), 2)
    np.testing.assert_array_equal(f_end, [False, True])
    np.testing.assert_array_equal(x_end, [1.0, 1.0])


def test_eta_shape_sums():
    """raw-eta-shape meets raw-background's normalisation: sum_e N_e g_e = N, so the background's sum over eta in a
    frame is l(t) N_t, what the frame's profile measures."""
    R = sp.symbols("R1:4", positive=True)
    N = sp.symbols("N1:4", positive=True)
    Nt = sum(N)
    den = sum(a * b for a, b in zip(N, R))
    g = [r * Nt / den for r in R]
    assert is_zero(sum(a * b for a, b in zip(N, g)) - Nt)
    ell = sp.Symbol("ell", positive=True)
    assert is_zero(sum(ell * gi * ni for gi, ni in zip(g, N)) - ell * Nt)


def test_eta_shape_code():
    """eta_shape against raw-eta-shape, g_e(t) = R_e N_t / sum_e N_e,t R_e, evaluated exactly at random rates."""
    from anri.index.raw import eta_shape

    g = rng(52)
    R = g.integers(1, 30, (4, 5)) / 7
    N = g.integers(0, 9, (4, 5)).astype(float)
    want = np.zeros((4, 5))
    for t in range(5):
        den = sum(sp.Rational(int(N[e, t])) * sp.Rational(int(R[e, t] * 7), 7) for e in range(4))
        for e in range(4):
            want[e, t] = evaluate(sp.Rational(int(R[e, t] * 7), 7) * int(N[:, t].sum()) / den, {}) if den else 0.0
    agree(want, eta_shape, R, N, **tol(float(np.abs(want).max()), 8))


def test_cell_background_code():
    """raw-background per frame and cell: sum_t l(t) g_e(t) N_re,t, with e the cell's eta bin (cell = ring n_e +
    e); cell_kernel and cell_background against the sum, exactly (small integers and halves)."""
    from anri.index.raw import cell_background, cell_kernel

    g = rng(53)
    n_r, n_e, T = 2, 3, 4
    gs = g.integers(1, 5, (n_e, T)) / 2
    ncell = g.integers(0, 6, (n_r * n_e, T)).astype(float)
    L = g.integers(0, 7, (5, T)).astype(float)
    want = np.zeros((5, n_r * n_e))
    for j in range(5):
        for c in range(n_r * n_e):
            want[j, c] = sum(L[j, t] * gs[c % n_e, t] * ncell[c, t] for t in range(T))
    with float64():
        got = np.asarray(cell_background(jnp.asarray(L), jnp.asarray(cell_kernel(gs, ncell, n_e))))
    np.testing.assert_array_equal(got, want)


def test_profile_fit_unbiased():
    """raw-profile-fit: c = (M^T W M)^-1 M^T W P is linear in P, so with E[P] = M c on the kept bins and W, X fixed,
    E[c_hat] = c, whatever the weights (a generic 4-bin, 2-spline case; excluded bins have weight 0)."""
    B = sp.Matrix(4, 2, sp.symbols("b0:8"))
    N = sp.diag(*sp.symbols("n0:4", positive=True))
    w = sp.symbols("w0:4", positive=True)
    W = sp.diag(w[0], w[1], 0, w[3])  # bin 2 excluded
    c = sp.Matrix(sp.symbols("c0:2"))
    M = N * B
    expected_P = M * c + sp.Matrix([0, 0, sp.Symbol("line"), 0])  # a line in the excluded bin
    c_hat = (M.T * W * M).inv() * M.T * W * expected_P
    assert is_zero(sp.simplify(c_hat - c))


def test_clip_bias():
    """raw-clip-bias: for Z standard normal, E[Z | Z <= z] = -phi(z) / Phi(z); -0.00444 at z = 3."""
    x, z = sp.symbols("x z", real=True)
    phi = sp.exp(-(x**2) / 2) / sp.sqrt(2 * sp.pi)
    Phi = sp.integrate(phi, (x, -sp.oo, z))
    mean = sp.integrate(x * phi, (x, -sp.oo, z)) / Phi
    assert is_zero(mean + phi.subs(x, z) / Phi)
    v = float(sp.N(mean.subs(z, 3), 30))
    assert abs(v - (-0.004438)) < 5e-7


def test_bin_frames_code():
    """raw-sum's binning: bin_frames sums each frame's row into its segment, frames with segment -1 left out; and
    to_histogram lays the segments (o n_k + k) out as H[ring, eta, omega, row]. Exactly (small integers)."""
    from anri.index.raw import bin_frames, merge_eta, to_histogram

    g = rng(54)
    n_r, n_e, n_o, n_k, r_e = 2, 4, 3, 2, 2
    X = g.integers(0, 9, (11, n_r * n_e)).astype(float)
    o, k = g.integers(-1, n_o, 11), g.integers(0, n_k, 11)
    seg = np.where(o >= 0, o * n_k + k, -1)
    want = np.zeros((n_r, n_e // r_e, n_o, n_k))
    for j in range(11):
        if o[j] < 0:
            continue
        for r in range(n_r):
            for e in range(n_e):
                want[r, e // r_e, o[j], k[j]] += X[j, r * n_e + e]
    with float64():
        got = to_histogram(bin_frames(merge_eta(X, n_r, n_e, r_e), seg, n_o * n_k), n_o, n_k, n_r, n_e // r_e)
    np.testing.assert_array_equal(got, want.ravel())


def test_ring_cells_code():
    """raw-sum's cells: a pixel goes to its nearest ring if within that ring's tolerance (idx-histogram's rule), cell
    ring n_e + floor((eta + 180) / b_e) mod n_e, else -1. Exactly."""
    from anri.index.raw import ring_cells

    ring_tth, tol_ = np.array([5.0, 6.0, 8.0]), np.array([0.1, 0.2, 0.1])
    g = rng(55)
    tth = g.choice([4.95, 5.05, 5.3, 5.85, 6.15, 7.0, 8.05, 9.0], 40).astype(np.float32)
    eta = g.uniform(-179, 179, 40).astype(np.float32)
    want = np.full(40, -1)
    for i, (t, e) in enumerate(zip(tth, eta)):
        r = int(np.argmin(np.abs(ring_tth - t)))
        if abs(t - ring_tth[r]) < tol_[r]:
            want[i] = r * 8 + int(np.floor((e + 180) / 45.0)) % 8
    np.testing.assert_array_equal(ring_cells(tth, eta, ring_tth, tol_, 45.0, 8), want)


def test_lit_code():
    """raw-lit: lit_map marks a bin lit iff H >= 1 and P(H, b) < alpha, P the regularised lower incomplete gamma
    (lik-censored-gamma), against sympy's at 30 digits, at bins well away from the threshold."""
    from anri.index.search import lit_map

    H = np.array([0.0, 1.0, 3.0, 8.0, 20.0, 2.0])
    b = np.array([0.5, 0.0005, 1.0, 1.5, 15.0, 0.01])
    alpha = 1e-3
    p = [float(sp.N(sp.lowergamma(int(h), bb) / sp.gamma(int(h)), 30)) if h >= 1 else 1.0 for h, bb in zip(H, b)]
    want = np.array([h >= 1 and q < alpha for h, q in zip(H, p)])
    assert all(abs(q - alpha) > 0.2 * alpha for q in p)  # no case on the edge: a rounding cannot flip it
    scan = {"n_e": 1, "n_o": 6, "om0": 0.0, "omega_step": 1.0, "b_e": 360.0, "b_o": 1.0, "r_e": 1, "r_o": 1}
    with float64():
        lm = lit_map(H, scan, 1, 1.0, 0.2, b, alpha)
        T = np.asarray(lm["table"])
    lit = np.diff(np.diff(T, axis=2), axis=1)[0, 0]  # back from the summed-area table (eta tiled three times)
    np.testing.assert_array_equal(lit.astype(bool), want)
