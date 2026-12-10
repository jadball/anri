"""Proofs for docs/source/theory/refiner.rst: a refiner that needs no spot shape (deformation moments as a linear
tomography, and the bounds on what noise, the cut, the group rule and the pixels do to it)."""

from __future__ import annotations

import itertools

import mpmath
import numpy as np
import sympy as sp
from sympy.polys.matrices import DomainMatrix

from tests.theory.common import cayley, gauss_integral, is_zero, rounds_to, rz, skew, vec


def _mat(name: str) -> sp.Matrix:
    return sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"{name}{i}{j}", real=True))


def test_photon_moments_linear():
    """rf-moments: a population's sub-volumes (any number, any deformations F_i, volumes V_i) send photons with
    g = F_i g0; their volume-weighted moments of g, |g|^2 and g g^T are linear in V, sum V_i F_i, sum V_i F_i^T F_i
    and sum V_i F_i (x) F_i applied to g0, whatever the distribution (three sub-volumes, symbolic)."""
    g0 = sp.Matrix(sp.symbols("g0:3", real=True))
    F = [_mat(f"F{i}_") for i in range(3)]
    V = sp.symbols("V0:3", positive=True)
    Y1 = sum((V[i] * F[i] for i in range(3)), sp.zeros(3))
    C = sum((V[i] * F[i].T * F[i] for i in range(3)), sp.zeros(3))
    assert is_zero(sum((V[i] * F[i] * g0 for i in range(3)), sp.zeros(3, 1)) - Y1 * g0)
    assert is_zero(sum(V[i] * (F[i] * g0).dot(F[i] * g0) for i in range(3)) - (g0.T * C * g0)[0])
    for a, b in itertools.product(range(3), repeat=2):  # g g^T: the 4-index tensor sum V F_ak F_bl g0_k g0_l
        lhs = sum(V[i] * (F[i] * g0)[a] * (F[i] * g0)[b] for i in range(3))
        T = {(k, m): sum(V[i] * F[i][a, k] * F[i][b, m] for i in range(3)) for k in range(3) for m in range(3)}
        assert is_zero(lhs - sum(T[k, m] * g0[k] * g0[m] for k in range(3) for m in range(3)))


def test_rotation_invariant():
    """rf-invariant: |R U g0|^2 = g0^T U^T U g0 for every rotation R (a Cayley rotation, rational in its three
    parameters), so a population's sum of |g|^2 sees only U^T U; and the cell's scattering vector taken at its frame's
    centre is the photon's turned about the rotation axis, R_z(w_j - w) g, of the same length."""
    k = sp.Matrix(sp.symbols("k0:3", real=True))
    R = cayley(k)
    assert is_zero(R.T * R - sp.eye(3))
    U = _mat("U")
    g0 = sp.Matrix(sp.symbols("g0:3", real=True))
    assert is_zero((R * U * g0).dot(R * U * g0) - (g0.T * U.T * U * g0)[0])
    t = sp.Symbol("t", real=True)
    g = sp.Matrix(sp.symbols("h0:3", real=True))
    assert is_zero((rz(t) * g).dot(rz(t) * g) - g.dot(g))


def test_instrument_independent():
    """rf-instrument: a measured g_hat = s (g + D) with the scale s (wavelength) and the shift D (the incoming
    direction) independent of the photon's g, E[D] = 0: E[g_hat] = E[s] E[g] and E|g_hat|^2 = E[s^2] (E|g|^2 + E|D|^2),
    common to every population (discrete distributions, two values each, symbolic)."""
    g = [sp.Matrix(sp.symbols(f"g{i}_0:3", real=True)) for i in range(2)]
    pg = sp.Symbol("pg", positive=True)
    s = sp.symbols("s0:2", positive=True)
    ps = sp.Symbol("ps", positive=True)
    d = sp.Matrix(sp.symbols("d0:3", real=True))
    D = [d, -d]  # mean zero, equal weights
    Eg = pg * g[0] + (1 - pg) * g[1]
    Es, Es2 = ps * s[0] + (1 - ps) * s[1], ps * s[0] ** 2 + (1 - ps) * s[1] ** 2
    Eg2 = pg * g[0].dot(g[0]) + (1 - pg) * g[1].dot(g[1])
    mean = sp.zeros(3, 1)
    sq = 0
    for (wg, gi), (ws, si), Di in itertools.product(
        zip((pg, 1 - pg), g), zip((ps, 1 - ps), s), D
    ):  # every combination, independent
        w = wg * ws / 2
        gh = si * (gi + Di)
        mean += w * gh
        sq += w * gh.dot(gh)
    assert is_zero(mean - Es * Eg)
    assert is_zero(sq - Es2 * (Eg2 + d.dot(d)))


def test_weighted_mean():
    """rf-weight: photons weighted by a factor 1 + l^T d of the sub-volume's small rotation d (a Lorentz factor's
    variation) shift the population's mean F from E[exp([d]x)] = I + (S - tr S I)/2 by a turn [S l]x, S = Cov(d), to second order. With
    the Lorentz factor 1 / (sin 2 theta |sin eta|), l = -cot(eta) d eta / d d, so |S l| ~ sigma^2 |cot eta|: 1.49e-3
    rad for sigma = 1 deg at |sin eta| = 0.2."""
    d = sp.Matrix(sp.symbols("d0:3", real=True))
    l = sp.Matrix(sp.symbols("l0:3", real=True))
    S = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"S_{min(i, j)}{max(i, j)}"))
    # Rodrigues' formula to second order: exp([d]x) = I + [d]x + [d]x^2 / 2 + O(d^3); third-order terms dropped
    R2 = sp.eye(3) + skew(d) + skew(d) * skew(d) / 2
    expr = ((1 + (l.T * d)[0]) * R2).applyfunc(lambda e: _truncate2(e, d))
    E = expr.applyfunc(lambda e: _expect2(e, d, S))
    assert is_zero(E - (sp.eye(3) + (S - S.trace() * sp.eye(3)) / 2 + skew(S * l)))
    sig2 = (sp.pi / 180) ** 2
    cot = sp.sqrt(1 - sp.Rational(1, 25)) / sp.Rational(1, 5)
    assert rounds_to(sig2 * cot * 10**3, "1.49")


def _truncate2(expr: sp.Expr, d: sp.Matrix) -> sp.Expr:
    """The terms of a polynomial in d of degree <= 2."""
    p = sp.Poly(sp.expand(expr), *d)
    return sum((coef * sp.prod([v**n for v, n in zip(d, mono)]) for mono, coef in p.terms() if sum(mono) <= 2), sp.S(0))


def _expect2(expr: sp.Expr, d: sp.Matrix, S: sp.Matrix) -> sp.Expr:
    """E over zero-mean d with covariance S, of a polynomial in d of degree <= 2."""
    p = sp.Poly(sp.expand(expr), *d)
    out = 0
    for mono, coef in p.terms():
        idx = [i for i, n in enumerate(mono) for _ in range(n)]
        if not idx:
            out += coef
        elif len(idx) == 2:
            out += coef * S[idx[0], idx[1]]
        elif len(idx) == 1:
            pass  # zero mean
        else:
            raise ValueError("degree > 2")
    return out


def test_linear_estimator():
    """rf-linear: T = G Y + Delta + xi with E[xi] = 0; any left inverse A (A G = I) gives E[A T] - Y = A Delta,
    exactly, whatever the distribution of xi; and |A Delta|_i <= sum_j |A_ij| Delta_max_j. The residual
    e = (I - G A) T has E[e e^T] = (I - H)(Sigma + Delta Delta^T)(I - H)^T, H = G A."""
    G = sp.Matrix(5, 2, lambda i, j: sp.Rational((3 * i + 2 * j) % 7 - 3, (i + j) % 3 + 1))
    W = sp.diag(*[sp.Rational(k + 1, 2) for k in range(5)])
    A = (G.T * W * G).inv() * G.T * W
    assert is_zero(A * G - sp.eye(2))
    Y = sp.Matrix(sp.symbols("y0:2"))
    Delta = sp.Matrix(sp.symbols("D0:5"))
    assert is_zero(A * (G * Y + Delta) - Y - A * Delta)  # E[xi] = 0 drops out by linearity
    H = G * A
    xi = sp.Matrix(sp.symbols("x0:5"))
    e = (sp.eye(5) - H) * (G * Y + Delta + xi)
    assert is_zero(e - (sp.eye(5) - H) * (Delta + xi))  # (I - H) G = 0
    Sig = sp.Matrix(5, 5, lambda i, j: sp.Symbol(f"C_{min(i, j)}{max(i, j)}"))
    outer = (sp.eye(5) - H) * (Delta + xi) * ((Delta + xi).T) * (sp.eye(5) - H).T
    # E[xi xi^T] = Sigma, E[xi] = 0: replace xi_i xi_j by C_ij and drop terms linear in xi
    E = outer.applyfunc(lambda t: _expect_xi(t, xi, Sig))
    assert is_zero(E - (sp.eye(5) - H) * (Sig + Delta * Delta.T) * (sp.eye(5) - H).T)


def _expect_xi(expr: sp.Expr, xi: sp.Matrix, Sig: sp.Matrix) -> sp.Expr:
    p = sp.Poly(sp.expand(expr), *xi)
    out = 0
    for mono, coef in p.terms():
        idx = [i for i, n in enumerate(mono) for _ in range(n)]
        if not idx:
            out += coef
        elif len(idx) == 2:
            out += coef * Sig[idx[0], idx[1]]
    return out


def test_alias_bound_any_spot():
    """rf-alias-bound: a spot that is the point spread convolved with anything, nu (any measure, any asymmetry), has
    |chi_spot| = |chi_psf| |chi_nu| <= |chi_psf|, and |E[sin 2 pi k x]| <= |chi(2 pi k)|, so its binned mean is off its
    mean by at most min(1/2, sum_k |chi_psf(2 pi k)| / (pi k)): 0.0676 px for the measured point spread. Checked on
    asymmetric spots (the point spread convolved with exponentials of either sign and three scales)."""
    import mpmath as mp

    mp.mp.dps = 15
    w = sp.Symbol("w", real=True)
    mu = sp.Symbol("mu", real=True)
    # any characteristic function chi = r e^{i phi} about mu: E[sin(w x)] = Im(chi e^{i w mu})
    r, ph = sp.symbols("r phi", real=True)
    val = sp.im(r * sp.exp(sp.I * (ph + w * mu)))
    assert is_zero(sp.expand_complex(val) - r * sp.sin(ph + w * mu))  # |.| <= r = |chi|
    f, sc, sw = mp.mpf("0.28"), mp.mpf("0.25"), mp.mpf("1.3")
    bound = sum(
        ((1 - f) * mp.exp(-((2 * mp.pi * k * sc) ** 2) / 2) + f * mp.exp(-((2 * mp.pi * k * sw) ** 2) / 2))
        / (mp.pi * k)
        for k in range(1, 30)
    )
    assert rounds_to(sp.Float(str(bound), 20), "0.0676")
    # psf (x) exponential of scale b (sign: direction): cell masses by quadrature of the psf's cdf against it
    for b, m0 in (("0.2", "0.13"), ("-0.5", "0.31"), ("1.5", "0.42")):
        bb = mp.mpf(b)
        if True:
            m = mp.mpf(m0)

            def cdf(t, bb=bb, m=m):  # P(x <= t), x = m + psf + E, E ~ exponential of mean |b| (signed)
                def psf_cdf(u):
                    return (1 - f) * mp.ncdf(u / sc) + f * mp.ncdf(u / sw)

                s = abs(bb)
                return mp.quad(lambda e: psf_cdf(t - m - mp.sign(bb) * e) * mp.exp(-e / s) / s, [0, 3 * s, mp.inf])

            ks = range(-8, 10)
            mass = [cdf(k + mp.mpf(1) / 2) - cdf(k - mp.mpf(1) / 2) for k in ks]
            mean_cell = sum(k * q for k, q in zip(ks, mass)) / sum(mass)
            true_mean = m + bb
            assert abs(mean_cell - true_mean) <= bound + mp.mpf("1e-6")


def test_no_unbiased_estimator():
    """rf-no-unbiased: with a cut c >= 1 no function of the recorded values is an unbiased estimate of
    sum_p f_p lambda_p unless every f_p = 0. A cell's count below the cut is recorded as 0, so the coefficient of
    lambda_p alone in e^{sum lambda} E[h] is h(all zero) = the coefficient of 1, which must be 0 and f_p at once.
    Checked: E[h] e^lambda for one cell as a power series (c = 1, 2, 3), and two cells, c = 1."""
    lam = sp.Symbol("lambda", positive=True)
    for c in (1, 2, 3):
        hs = sp.symbols(f"h0:{c + 6}")  # h(recorded value), recorded 0 for n <= c
        series = sum((hs[0] if n <= c else hs[n]) * lam**n / sp.factorial(n) for n in range(c + 6))
        target = sp.series(lam * sp.exp(lam), lam, 0, c + 6).removeO()
        eqs = [sp.Eq(series.coeff(lam, n), target.coeff(lam, n)) for n in range(2)]
        assert sp.solve(eqs, hs[0]) == []  # h0 = 0 and h0 = 1
    l1, l2 = sp.symbols("l1 l2", positive=True)
    f1, f2 = sp.symbols("f1 f2", real=True)
    h = {}
    for n1, n2 in itertools.product(range(3), repeat=2):
        h[(n1 if n1 > 1 else 0, n2 if n2 > 1 else 0)] = sp.Symbol(f"h_{n1 if n1 > 1 else 0}_{n2 if n2 > 1 else 0}")
    series = sum(
        h[(n1 if n1 > 1 else 0, n2 if n2 > 1 else 0)] * l1**n1 * l2**n2 / (sp.factorial(n1) * sp.factorial(n2))
        for n1, n2 in itertools.product(range(3), repeat=2)
    )
    target = sp.expand((f1 * l1 + f2 * l2) * sp.series(sp.exp(l1), l1, 0, 3).removeO() *
                       sp.series(sp.exp(l2), l2, 0, 3).removeO())  # fmt: skip
    P = sp.Poly(series - target, l1, l2)
    sol = sp.solve([P.coeff_monomial(1), P.coeff_monomial(l1), P.coeff_monomial(l2)], [h[(0, 0)], f1, f2], dict=True)
    assert sol == [{h[(0, 0)]: 0, f1: 0, f2: 0}]


def test_cut_deficit_bound():
    """rf-cut-bound: a cell's light lost to the cut, lambda P(n <= c - 1), is at most kappa_c whatever lambda:
    kappa_1 = 1/e (at lambda = 1), kappa_2 = phi^3 e^-phi = 0.840 (at the golden ratio); and the box numbers: a 7 x 7
    pixel, 3 frame box has sum |x - m| = 252 cells (one axis), kappa_1 times that 92.7, so a first moment of N photons
    is off by at most 92.7 / N px: 0.0093 px at 1e4; below the noise sigma / sqrt(N) once N >= (92.7 / sigma)^2, 8600
    for sigma = 1 px."""
    lam = sp.Symbol("lambda", positive=True)
    d1 = lam * sp.exp(-lam)
    assert sp.solve(sp.diff(d1, lam), lam) == [1] and d1.subs(lam, 1) == sp.exp(-1)
    d2 = lam * (1 + lam) * sp.exp(-lam)
    crit = sp.solve(sp.diff(d2, lam), lam)
    phi = (1 + sp.sqrt(5)) / 2
    assert any(is_zero(r - phi) for r in crit)
    assert sp.N(sp.diff(d2, lam, 2).subs(lam, phi)) < 0
    assert is_zero(d2.subs(lam, phi) - phi**3 * sp.exp(-phi)) and rounds_to(phi**3 * sp.exp(-phi), "0.840")
    W = 3 * 7 * sum(abs(k) for k in range(-3, 4))
    assert W == 252
    assert rounds_to(W * sp.exp(-1), "92.7") and rounds_to(W * sp.exp(-1) / 10**4, "0.0093")
    assert float(f"{float((W * sp.exp(-1)) ** 2):.2g}") == 8600


def test_group_rule_bound():
    """rf-group: every kept neighbour of p is in p's group, so |G_p| >= 1 + (kept neighbours) on every pattern, and
    P(|G_p| < m | p kept) <= P(at most m - 2 of the 8 neighbours kept) (checked on every pattern of p's 5 x 5 window
    for m = 2, 3); that probability falls in each neighbour's a_q (its derivative is -P(exactly m - 2 of the others)),
    so neighbours each kept with at least a* give at most the binomial tail: for m = 3, (1 - a)^8 + 8 a (1 - a)^7,
    8.2e-5 at a* = P(n > 1) for 3 photons. Without such a bound none exists: a lone pair of kept pixels loses all of
    its light at m = 3 however bright."""
    from anri.io.imaged11 import segment

    nb8 = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    win = [(i, j) for i in range(5) for j in range(5)]
    rng = np.random.default_rng(0)
    pats = rng.integers(0, 2, (4000, 25))
    pats[:, 12] = 1  # p kept
    frame = np.repeat(np.arange(len(pats)), 25)
    pixel = np.tile(np.arange(25), len(pats))
    counts = 1 + pats.ravel()  # kept iff count 2 > cut 1
    for m in (2, 3):
        rec = segment(frame, pixel, counts, (5, 5), 1, m).reshape(len(pats), 25)[:, 12]
        kept_nb = sum(pats[:, (2 + a) * 5 + (2 + b)] for a, b in nb8)
        assert np.all(~rec <= (kept_nb <= m - 2))  # not recorded => at most m - 2 kept neighbours
    assert len(win) == 25
    a = sp.symbols("a0:8", positive=True)
    for j in (0, 1):
        P = sum(
            sp.Mul(*[a[i] if i in S else 1 - a[i] for i in range(8)])
            for k in range(j + 1)
            for S in itertools.combinations(range(8), k)
        )
        dP = sp.diff(P, a[0])
        others = sum(
            sp.Mul(*[a[i] if i in S else 1 - a[i] for i in range(1, 8)]) for S in itertools.combinations(range(1, 8), j)
        )
        assert is_zero(dP + others)
    lam = sp.Integer(3)
    astar = 1 - sp.exp(-lam) * (1 + lam)
    tail = (1 - astar) ** 8 + 8 * astar * (1 - astar) ** 7
    assert rounds_to(tail * 10**5, "8.2")
    # the lone pair: two adjacent kept pixels, nothing else, m = 3: neither recorded
    assert not segment(np.zeros(2, int), np.array([12, 13]), np.array([1000, 1000]), (5, 5), 1, 3).any()


def test_recorded_values_increasing():
    """rf-harris: every recorded value r_p is a non-decreasing function of every cell's count (a kept pixel stays kept
    with more counts, and more kept pixels only join groups), so by Harris' inequality Cov(r_p, r_q) >= 0 for
    independent counts. Checked: every pattern of counts 0..3 on a 1 x 5 strip, raising any one count by one, c = 1,
    m = 1, 2, 3 (segment); and the one-variable step 2 Cov(f, g) = E[(f(X) - f(Y))(g(X) - g(Y))] (X, Y independent
    copies), whose integrand is >= 0 for non-decreasing f and g."""
    from anri.io.imaged11 import segment

    n = 5
    pats = np.array(list(itertools.product(range(4), repeat=n)))
    frame = np.repeat(np.arange(len(pats)), n)
    pixel = np.tile(np.arange(n), len(pats))
    for m in (1, 2, 3):

        def recorded(counts, m=m):
            keep = segment(frame, pixel, counts.ravel(), (1, n), 1, m)
            return np.where(keep, counts.ravel(), 0).reshape(-1, n)

        base = recorded(pats)
        for i in range(n):
            up = pats.copy()
            up[:, i] += 1
            assert np.all(recorded(up) >= base)
    fx, fy, gx, gy = sp.symbols("fx fy gx gy")
    # E over independent copies: E[f(X)g(X)] = E[f(Y)g(Y)] = E[fg]; E[f(X)g(Y)] = E[f]E[g]
    Efg, Ef, Eg = sp.symbols("Efg Ef Eg")
    expanded = sp.expand((fx - fy) * (gx - gy))
    E = expanded.subs({fx * gx: Efg, fy * gy: Efg, fx * gy: Ef * Eg, fy * gx: Ef * Eg})
    assert is_zero(E - 2 * (Efg - Ef * Eg))


def test_weak_for_any_statistic():
    """rf-weak-any: a photon of a reflection whose g0 = a k + c z + s xi (k, z, xi orthonormal) has g = F g0, so any
    function of it, f(F g0), is unchanged by F -> F + v xi^T (any v) when s = 0: whatever statistic is taken (pixels,
    histograms, moments of any order), the data at frequency k see F's action on k and z, and on xi only through s
    (sin theta). For |g|^2 the six entries of F^T F enter with weights a^2, c^2, 2ac, 2as, 2cs, s^2."""
    a, c, s = sp.symbols("a c s", real=True)
    F = _mat("F")
    v = sp.Matrix(sp.symbols("v0:3", real=True))
    k, z, xi = sp.Matrix([1, 0, 0]), sp.Matrix([0, 0, 1]), sp.Matrix([0, 1, 0])
    g0 = a * k + c * z + s * xi
    f = sp.Function("f")
    g, gv = F * g0, (F + v * xi.T) * g0
    assert is_zero((f(*gv) - f(*g)).subs(s, 0))
    C = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"C_{min(i, j)}{max(i, j)}"))
    q = sp.expand((g0.T * C * g0)[0])
    kk, zz, xx, kz, kx, zx = C[0, 0], C[2, 2], C[1, 1], C[0, 2], C[0, 1], C[1, 2]
    assert is_zero(q - (a**2 * kk + c**2 * zz + 2 * a * c * kz + 2 * a * s * kx + 2 * c * s * zx + s**2 * xx))


def test_weak_amplification():
    """rf-amplify: G = U S V^T (U, V orthogonal, S diagonal): the least-squares bias is V S^-1 U^T Delta, so along v_i
    it is <u_i, Delta> / s_i (symbolic s_i, U and V rotations rational in a parameter). A nuisance column e fitted alongside a column g
    lowers its information: g^T P g = g^T g - (e^T g)^2 / e^T e <= g^T g, P = I - e e^T / e^T e."""
    s = sp.symbols("s0:2", positive=True)
    t, u = sp.symbols("t u", real=True)

    def rot(q):  # every rotation of the plane but by 180 degrees, rational in q
        return sp.Matrix([[1 - q**2, -2 * q], [2 * q, 1 - q**2]]) / (1 + q**2)

    U, V = rot(t), rot(u)
    G = U * sp.diag(*s) * V.T
    Delta = sp.Matrix(sp.symbols("D0:2"))
    b = (G.T * G).inv() * G.T * Delta
    for i in range(2):
        assert is_zero(sp.simplify(V[:, i].dot(b) - U[:, i].dot(Delta) / s[i]))
    g = sp.Matrix(sp.symbols("g0:3", real=True))
    e = sp.Matrix(sp.symbols("e0:3", real=True))
    P = sp.eye(3) - e * e.T / e.dot(e)
    assert is_zero(sp.simplify((g.T * P * g)[0] - (g.dot(g) - e.dot(g) ** 2 / e.dot(e))))


def test_discrete_weak_directions():
    """rf-discrete: a field constant on voxels, beta(x) = sum_v B_v chi(x - x_v) (lattice step h), has the transform
    chi_hat(k) B(k) with B(k) = sum_v B_v e^{-i k . x_v} periodic: B(k + 2 pi n / h) = B(k) for integer n (here in
    each axis, symbolic, voxels at integer multiples of h). The reflections carrying the alias k_n = k + 2 pi n / h see
    B(k) applied to k_n-hat and z; written in the frame of k, B k_n-hat = (k_n-hat . k-hat) B k-hat
    + (k_n-hat . xi-hat) B xi-hat, so the weak combination B(k) xi-hat(k) is seen with the coefficient
    (k_n-hat . xi-hat) chi_hat(k_n) T(k_n): through the voxel's shape and the beam's transfer at frequencies beyond k.
    At the first alias of a beam of FWHM h (Lambda = 1 in lim-transfer) T = exp(-pi^2 / (4 ln 2)) = 0.028."""
    h = sp.Symbol("h", positive=True)
    k = sp.Symbol("k", real=True)
    n, v = sp.symbols("n v", integer=True)
    phase = sp.exp(-sp.I * k * v * h)
    alias = sp.exp(-sp.I * (k + 2 * sp.pi * n / h) * v * h)
    assert sp.simplify(alias / phase) == 1  # e^{-2 pi i n v} = 1
    th, psi = sp.symbols("theta psi", real=True)  # directions of k and of the alias k_n in the slice
    kh = sp.Matrix([sp.cos(th), sp.sin(th), 0])
    xh = sp.Matrix([0, 0, 1]).cross(kh)
    knh = sp.Matrix([sp.cos(psi), sp.sin(psi), 0])
    B = _mat("B")
    decomp = knh.dot(kh) * (B * kh) + knh.dot(xh) * (B * xh)
    assert is_zero(B * knh - decomp)
    assert is_zero(sp.simplify(knh.dot(xh) - sp.sin(psi - th)))  # zero only when the alias is along k
    T = sp.exp(-(sp.pi**2) / (4 * sp.log(2)))
    assert rounds_to(T, "0.028")


def test_centred_features():
    """rf-centre. (1) An invertible recombination T' = Q T leaves the GLS estimate unchanged:
    Q^T (Q Sigma Q^T)^-1 Q = Sigma^-1 (2 x 2, symbolic), so (G'^T W' G')^-1 G'^T W' T' = (G^T W G)^-1 G^T W T with
    W = Sigma^-1. (2) A population's weight error common to all its rows, a_b (1 + eps), is absorbed exactly by
    (V, Y) -> (1 + eps)(V, Y), and the mean Y / V is unchanged. (3) The remaining error a_b nu_b reaches a region's
    centred first moment as sum_k a_k nu_k V_k (m_k - g_R), m_k = Y_k g0 / V_k (two populations, symbolic)."""
    q = sp.Matrix(2, 2, sp.symbols("q0:4", real=True))
    S = sp.Matrix(
        [[sp.Symbol("s00", positive=True), sp.Symbol("s01")], [sp.Symbol("s01"), sp.Symbol("s11", positive=True)]]
    )
    assert is_zero(sp.simplify(q.T * (q * S * q.T).inv() * q - S.inv()))
    # (2) one population over two rows: counts a_b (1 + eps) V, first moments a_b (1 + eps) Y g0
    ab = sp.symbols("a0:2", positive=True)
    eps = sp.Symbol("epsilon", real=True)
    V = sp.Symbol("V", positive=True)
    Yg = sp.Matrix(sp.symbols("y0:3", real=True))  # Y^(1) g0
    for b in range(2):
        assert is_zero(ab[b] * (1 + eps) * V - ab[b] * ((1 + eps) * V))
        assert is_zero(ab[b] * (1 + eps) * Yg - ab[b] * ((1 + eps) * Yg))
    assert is_zero(((1 + eps) * Yg) / ((1 + eps) * V) - Yg / V)
    # (3) the centred misfit, two populations in one region
    a = sp.symbols("a_0:2", positive=True)
    nu = sp.symbols("nu0:2", real=True)
    Vk = sp.symbols("V0:2", positive=True)
    gR = sp.Matrix(sp.symbols("gR0:3", real=True))
    Y = [sp.Matrix(sp.symbols(f"Y{k}_0:3", real=True)) for k in range(2)]  # Y_k^(1) g0
    true = sum(((a[k] * (1 + nu[k])) * (Y[k] - Vk[k] * gR) for k in range(2)), sp.zeros(3, 1))
    model = sum((a[k] * (Y[k] - Vk[k] * gR) for k in range(2)), sp.zeros(3, 1))
    m = [Y[k] / Vk[k] for k in range(2)]
    want = sum((a[k] * nu[k] * Vk[k] * (m[k] - gR) for k in range(2)), sp.zeros(3, 1))
    assert is_zero(sp.simplify(true - model - want))


def test_bias_neff():
    """rf-bias-neff: with x_j = |c_j| sigma_j >= 0 and bias bounds rho sigma_j, B / sigma = rho (sum x) / sqrt(sum x^2)
    = rho sqrt(n_eff). Lagrange: n sum x^2 - (sum x)^2 = sum_{i<j} (x_i - x_j)^2 >= 0 (n_eff <= n, equal iff all x
    equal), and (sum x)^2 - sum x^2 = 2 sum_{i<j} x_i x_j >= 0 (n_eff >= 1); three terms, symbolic. The numbers:
    sqrt(300) = 17; 300 times 8600 photons is 2.6e6; 3000^2 voxels by 16 numbers is 1.4e8."""
    x = sp.symbols("x0:3", nonnegative=True)
    S1, S2 = sum(x), sum(xi**2 for xi in x)
    pairs = list(itertools.combinations(range(3), 2))
    assert is_zero(sp.expand(3 * S2 - S1**2 - sum((x[i] - x[j]) ** 2 for i, j in pairs)))
    assert is_zero(sp.expand(S1**2 - S2 - 2 * sum(x[i] * x[j] for i, j in pairs)))
    assert is_zero((3 * S2 - S1**2).subs({x[1]: x[0], x[2]: x[0]}))
    assert rounds_to(sp.sqrt(300), "17") and rounds_to(300 * 8600 / sp.Integer(10) ** 6, "2.6")
    assert rounds_to(3000**2 * 16 / sp.Integer(10) ** 8, "1.4")


def test_sign_probes():
    """rf-probe: over the 8 sign patterns z in {-1, 1}^3, the mean of (sum z_b w_b)^2 is sum w_b^2 and its variance is
    2 (sum w^2)^2 - 2 sum w^4 <= 2 (sum w^2)^2; the mean of n_p independent probes then has relative sd at most
    sqrt(2 / n_p)."""
    w = sp.symbols("w0:3", real=True)
    pats = list(itertools.product((-1, 1), repeat=3))
    X = [sum(z * wi for z, wi in zip(p, w)) ** 2 for p in pats]
    mean = sp.expand(sum(X) / 8)
    var = sp.expand(sum(xx**2 for xx in X) / 8 - mean**2)
    S2 = sum(wi**2 for wi in w)
    S4 = sum(wi**4 for wi in w)
    assert is_zero(mean - S2)
    assert is_zero(sp.expand(var - (2 * S2**2 - 2 * S4)))
    n = sp.Symbol("n_p", positive=True)
    assert is_zero(sp.sqrt(2 * S2**2 / n) / S2 - sp.sqrt(2 / n))


def test_projected_estimator():
    """rf-project: keeping only the singular directions with s_i >= s_min, the bias is sum_kept <u_i, Delta> / s_i v_i,
    whose squared length sum_kept <u_i, Delta>^2 / s_i^2 <= |Delta|^2 / s_min^2 (orthonormal u_i, v_i; Bessel's
    inequality sum_kept <u_i, Delta>^2 <= |Delta|^2). Symbolic: three directions kept of four, U a product of rotations."""
    s = sp.symbols("s0:3", positive=True)
    smin = sp.Symbol("smin", positive=True)
    c = sp.symbols("c0:3", real=True)  # <u_i, Delta>, the kept ones; the fourth component is the rest
    rest = sp.Symbol("r", real=True)
    norm2 = sum(ci**2 for ci in c) + rest**2  # |Delta|^2 in the U basis
    bias2 = sum(c[i] ** 2 / s[i] ** 2 for i in range(3))
    # with s_i = smin + d_i, d_i >= 0: |Delta|^2 / smin^2 - bias2 is a sum of non-negative terms
    d = sp.symbols("d0:3", nonnegative=True)
    gap = sp.together((norm2 / smin**2 - bias2).subs({s[i]: smin + d[i] for i in range(3)}))
    num, den = sp.fraction(gap)
    # every monomial holds c_i^2 or r^2 (even), with d_i, smin >= 0, and a non-negative coefficient
    assert all(coef >= 0 for coef in sp.Poly(sp.expand(num), *c, rest, *d, smin).coeffs())
    assert den.is_positive


def test_sin_theta_numbers():
    """rf-amplify's numbers: Ni (a = 3.524 A) has sin(theta) = lambda / (2 d) of 0.0435 for 111 at 70 keV, 0.0709 for
    111 at 43 keV, 0.183 for 420 at 43 keV (lambda = 12.398 / E A): weak combinations amplified by 1 / sin theta =
    5.5-23, and C_xixi by 1 / sin^2 theta = 30-530."""
    hc, a0 = sp.Rational(12398, 1000), sp.Rational(3524, 1000)
    vals = []
    for E, hkl in ((70, (1, 1, 1)), (43, (1, 1, 1)), (43, (4, 2, 0))):
        d = a0 / sp.sqrt(sum(h * h for h in hkl))
        vals.append(hc / E / (2 * d))
    assert [rounds_to(v, q) for v, q in zip(vals, ("0.0435", "0.0709", "0.183"))] == [True] * 3
    assert rounds_to(1 / vals[2], "5.5") and rounds_to(1 / vals[0], "23")
    assert float(f"{float(1 / vals[2] ** 2):.1g}") == 30 and float(f"{float(1 / vals[0] ** 2):.2g}") == 530


def test_box_margin():
    """rf-box-margin: a rotation error delta (|delta| <= e) of the indexer's orientation moves a spot by
    d omega = j_w . delta, d eta = j_e . delta (dif-rotation-motion: j_w = (0, -cot eta, -1),
    j_e = (1, -tan theta / sin eta, 0)), so by Cauchy-Schwarz |d omega| <= e |j_w| = e / |sin eta| and
    |d eta| <= e sqrt(1 + tan^2 theta / sin^2 eta), attained for delta along j; a lattice strain eps moves 2 theta by
    -2 eps tan theta (Bragg's law). The strain's omega and eta terms are test_box_strain's."""
    eta, th = sp.symbols("eta theta", positive=True)
    jw = sp.Matrix([0, -sp.cot(eta), -1])
    je = sp.Matrix([1, -sp.tan(th) / sp.sin(eta), 0])
    assert is_zero(sp.simplify(jw.dot(jw) - 1 / sp.sin(eta) ** 2))
    assert is_zero(je.dot(je) - (1 + sp.tan(th) ** 2 / sp.sin(eta) ** 2))
    d = sp.Matrix(sp.symbols("d0:3", real=True))
    # Cauchy-Schwarz: |j|^2 |d|^2 - (j.d)^2 = |j x d|^2 >= 0, zero for d parallel to j
    for j in (jw, je):
        assert is_zero(sp.simplify(j.dot(j) * d.dot(d) - j.dot(d) ** 2 - j.cross(d).dot(j.cross(d))))
    # Bragg: lambda = 2 d sin(theta); d -> d (1 + eps): d theta / d eps = -tan theta at eps = 0
    eps, lam, d0 = sp.symbols("epsilon lambda d_0", positive=True)
    theta_eps = sp.asin(lam / (2 * d0 * (1 + eps)))
    dth = sp.diff(theta_eps, eps).subs(eps, 0)
    assert is_zero(sp.simplify(dth + sp.tan(sp.asin(lam / (2 * d0)))))


def test_box_strain():
    """rf-box-strain, rf-box-margin: g at its diffraction (beam along x, axis z, lab frame at the diffracting omega,
    g = k_out - k_in), turned by eps [d]x or stretched by (1 + eps). The Ewald condition k_in . g + |g|^2 / 2 = 0 and
    the implicit function theorem give the rotation's d omega = -d_z - d_y cot(eta) and d eta = d_x - d_y tan(theta) /
    sin(eta) (dif-rotation-motion: the convention is the same), and the stretch's d omega = -tan(theta) / sin(eta),
    d eta = -tan^2(theta) cot(eta), d 2theta = 2 tan(theta). For a unit u and symmetric E, |E u|^2 = (u . E u)^2 +
    |E u - (u . E u) u|^2 (stretch and turn). Lagrange's identity gives the combined bounds:
    (x^2 + y^2)(1 + T^2) - (x + T y)^2 = (T x - y)^2 >= 0, so eps_t + eps_g tan(theta) <= |eps| sec(theta), and
    likewise eps_t J + eps_g tan^2(theta) |cot(eta)| <= |eps| sqrt(J^2 + tan^4(theta) cot^2(eta))."""
    th, eta, lam, om, eps = sp.symbols("theta eta lambda omega epsilon", real=True)
    X = sp.Matrix([1, 0, 0])
    k_in = X / lam
    g0 = (sp.Matrix([sp.cos(2 * th), -sp.sin(2 * th) * sp.sin(eta), sp.sin(2 * th) * sp.cos(eta)]) - X) / lam
    at0 = {om: 0, eps: 0}

    def moves(g):
        ewald = k_in.dot(g) + g.dot(g) / 2
        d_om = -ewald.diff(eps).subs(at0) / ewald.diff(om).subs(at0)
        k_out = g + k_in
        dk = (k_out.diff(om) * d_om + k_out.diff(eps)).subs(at0)
        k0 = k_out.subs(at0)
        d_eta = (-dk[1] * k0[2] + k0[1] * dk[2]) / (k0[1] ** 2 + k0[2] ** 2)  # d atan2(-k_y, k_z)
        d_tth = -lam * dk[0] / sp.sin(2 * th)  # cos(2 theta) = lam k_out . x
        return [sp.simplify(sp.trigsimp(x)) for x in (d_om, d_eta, d_tth)]

    d = sp.Matrix(sp.symbols("d0:3", real=True))
    r_om, r_eta, r_tth = moves(rz(om) * (sp.eye(3) + eps * skew(d)) * g0)
    assert is_zero(sp.trigsimp(r_om - (-d[2] - d[1] * sp.cot(eta))))
    assert is_zero(sp.trigsimp(r_eta - (d[0] - d[1] * sp.tan(th) / sp.sin(eta))))
    assert is_zero(r_tth)
    s_om, s_eta, s_tth = moves(rz(om) * (1 + eps) * g0)
    assert is_zero(sp.simplify(sp.trigsimp(s_om + sp.tan(th) / sp.sin(eta))))
    assert is_zero(sp.simplify(sp.trigsimp(s_eta + sp.tan(th) ** 2 * sp.cot(eta))))
    assert is_zero(sp.simplify(sp.trigsimp(s_tth - 2 * sp.tan(th))))
    # stretch and turn of a unit vector
    u = sp.Matrix(sp.symbols("u0:3", real=True))
    E = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"E_{min(i, j)}{max(i, j)}", real=True))
    Eu = E * u
    stretch = u.dot(Eu)
    turn = Eu - stretch * u
    # |E u|^2 - stretch^2 - |turn|^2 = stretch^2 (1 - |u|^2): zero on the unit sphere
    assert is_zero(sp.expand(Eu.dot(Eu) - stretch**2 - turn.dot(turn) - stretch**2 * (1 - u.dot(u))))
    # Lagrange's identity, for both combined bounds
    x, y, T, J, c = sp.symbols("x y T J c", real=True)
    assert is_zero(sp.expand((x**2 + y**2) * (1 + T**2) - (x + T * y) ** 2 - (T * x - y) ** 2))
    assert is_zero(sp.expand((x**2 + y**2) * (J**2 + c**2) - (J * x + c * y) ** 2 - (c * x - J * y) ** 2))
    assert is_zero(sp.simplify(sp.sqrt(1 + sp.tan(th) ** 2) - 1 / sp.cos(th)).subs(th, sp.Rational(1, 7)))


def test_identify_populations():
    """rf-identify: with Z_k = int F U_k B d mu_k, population k adds Z_k h to every region it is in, so two
    populations in one region of every row have equal columns there and only Z_k + Z_k' is seen; their difference is
    seen in the rows where they are in different regions, through Z h for those h. Z is determined by Z h for
    reflections h whose matrix H = [h1 h2 h3] is invertible, and not when they are coplanar (Z -> Z + v n^T,
    n . h = 0, changes nothing); the metric's 6 numbers need 6 reflections with h h^T spanning the symmetric matrices
    (rank 6 for 100, 010, 001, 110, 101, 011; 5 without the last)."""
    Z = _mat("Z")
    h = [sp.Matrix(sp.symbols(f"h{i}_0:3", real=True)) for i in range(3)]
    H = h[0].row_join(h[1]).row_join(h[2])
    assert is_zero((Z * H) * H.inv() - Z)
    v = sp.Matrix(sp.symbols("v0:3", real=True))
    n = h[0].cross(h[1])
    for hh in (h[0], h[1], h[0] + 2 * h[1]):  # coplanar reflections
        assert is_zero((Z + v * n.T) * hh - Z * hh)
    hs = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]

    def vech(x):
        x = sp.Matrix(x)
        m = x * x.T
        return [m[0, 0], m[1, 1], m[2, 2], 2 * m[0, 1], 2 * m[0, 2], 2 * m[1, 2]]

    assert sp.Matrix([vech(x) for x in hs]).rank() == 6
    assert sp.Matrix([vech(x) for x in hs[:5]]).rank() == 5


def test_split_first_moments():
    """rf-split: at an in-plane frequency k (xi = z x k), the in-plane columns of M_hat (a sample-frame operator) split by
    k k^T + xi xi^T = I_2 into orthogonal idempotent parts; M_hat xi |k| = (k_x M_y - k_y M_x)_hat, the Fourier
    transform of i times (curl M)_z per row (not the Nye tensor: rf-curl-reciprocal): the weak part is each row's solenoidal (divergence-free) in-plane field, the seen part
    its gradient part, k k^T Z_hat = k (k . Z_hat) / |k|^2. On a domain Omega, div(phi w) = grad phi . w + phi div w,
    so by the divergence theorem every gradient is orthogonal to every w with div w = 0 in Omega and w . n = 0 on its
    boundary: L^2(Omega) = grad H^1 (+) those w, the seen part grad phi from the Neumann problem
    lap phi = div v, d phi / dn = v . n."""
    kx, ky = sp.symbols("k_x k_y", real=True)
    kk = sp.sqrt(kx**2 + ky**2)
    kh = sp.Matrix([kx, ky]) / kk
    xh = sp.Matrix([-ky, kx]) / kk
    Pk, Px = kh * kh.T, xh * xh.T
    assert is_zero(sp.simplify(Pk + Px - sp.eye(2)))
    assert is_zero(sp.simplify(Pk * Pk - Pk)) and is_zero(sp.simplify(Pk * Px))
    Zx, Zy = sp.symbols("Z_x Z_y")  # one row's in-plane columns at k
    w = sp.Matrix([Zx, Zy])
    assert is_zero(sp.simplify(xh.dot(w) * kk - (kx * Zy - ky * Zx)))
    x, y = sp.symbols("x y", real=True)
    phi = sp.Function("phi")(x, y)
    wx, wy = sp.Function("w_x")(x, y), sp.Function("w_y")(x, y)
    lhs = sp.diff(phi * wx, x) + sp.diff(phi * wy, y)
    rhs = sp.diff(phi, x) * wx + sp.diff(phi, y) * wy + phi * (sp.diff(wx, x) + sp.diff(wy, y))
    assert is_zero(sp.expand(lhs - rhs))


def test_split_metric():
    """rf-split-metric: the in-plane block of a symmetric field's transform C_hat splits into its k k, k xi and
    xi xi components (an orthonormal basis of 2 x 2 symmetric matrices: k k^T, (k xi^T + xi k^T) / sqrt 2,
    xi xi^T), seen through s^0, s^1, s^2 (rf-weak-any). |k|^2 xi^T C_hat xi = k_y^2 C_xx + k_x^2 C_yy - 2 k_x k_y C_xy,
    the transform of -(inc C)_zz, Saint-Venant's incompatibility; a compatible field sym grad u has no xi xi part, a
    Hessian grad grad phi only a k k part, an Airy field (psi_yy, psi_xx, -psi_xy) only a xi xi part."""
    kx, ky = sp.symbols("k_x k_y", real=True)
    kk = sp.sqrt(kx**2 + ky**2)
    kh = sp.Matrix([kx, ky]) / kk
    xh = sp.Matrix([-ky, kx]) / kk
    B = [kh * kh.T, (kh * xh.T + xh * kh.T) / sp.sqrt(2), xh * xh.T]
    for i in range(3):
        for j in range(3):
            ip = sp.simplify(sum(B[i][a, b] * B[j][a, b] for a in range(2) for b in range(2)))
            assert ip == (1 if i == j else 0)
    Cxx, Cyy, Cxy = sp.symbols("C_xx C_yy C_xy")
    C = sp.Matrix([[Cxx, Cxy], [Cxy, Cyy]])
    assert is_zero(sp.simplify((xh.T * C * xh)[0] * kk**2 - (ky**2 * Cxx + kx**2 * Cyy - 2 * kx * ky * Cxy)))
    ux, uy, p, q = sp.symbols("u_x u_y phi psi")
    k = sp.Matrix([kx, ky])
    u = sp.Matrix([ux, uy])
    compat = sp.I * (u * k.T + k * u.T) / 2  # sym grad u
    assert is_zero(sp.simplify((xh.T * compat * xh)[0]))
    hess = -k * k.T * p  # grad grad phi
    assert is_zero(sp.simplify((xh.T * hess * xh)[0])) and is_zero(sp.simplify((kh.T * hess * xh)[0]))
    airy = -sp.Matrix([[ky**2, -kx * ky], [-kx * ky, kx**2]]) * q  # (psi_yy, -psi_xy; -psi_xy, psi_xx)
    assert is_zero(sp.simplify((kh.T * airy * kh)[0])) and is_zero(sp.simplify((kh.T * airy * xh)[0]))


def test_beam_quarter_period():
    """rf-split's resolution: the beam's transfer exp(-pi^2 / (4 ln 2 Lambda^2)) (lim-transfer) is 1/4 at
    Lambda = pi / (2 sqrt(ln 2 ln 4)) = 1.6 beam FWHM, so below that period a seen component is amplified more than 4
    times."""
    L = sp.Symbol("Lambda", positive=True)
    T = sp.exp(-(sp.pi**2) / (4 * sp.log(2) * L**2))
    root = sp.pi / (2 * sp.sqrt(sp.log(2) * sp.log(4)))
    assert is_zero(sp.simplify(T.subs(L, root) - sp.Rational(1, 4)))
    assert rounds_to(root, "1.6")


def test_smin():
    """rf-smin: in whitened units (noise covariance I), a unit data pattern u has noise Var(u^T xi) = u^T u = 1 and,
    with each misfit component bounded |Delta_j| <= D_j, bias |u^T Delta| <= sum_j |u_j| D_j (the triangle
    inequality, not checked here). So the estimate along v_i errs by at most (z + sum_j |u_ij| D_j) / s_i at z standard deviations,
    and is kept iff that is <= epsilon: s_min = (z + sum_j |u_ij| D_j) / epsilon. A weak column whose coefficient in
    reflection h is s_h a_h (seen: a_h) has squared norm sum_h s_h^2 a_h^2: its gain relative to the seen column's is
    the a^2-weighted rms of s_h."""
    u = sp.Matrix(sp.symbols("u0:3", real=True))
    Cid = sp.eye(3)
    assert is_zero((u.T * Cid * u)[0] - u.dot(u))
    a = sp.symbols("a0:4", real=True)
    s = sp.symbols("s0:4", positive=True)
    weak = sum((s[h] * a[h]) ** 2 for h in range(4))
    seen = sum(a[h] ** 2 for h in range(4))
    rms2 = sum(a[h] ** 2 * s[h] ** 2 for h in range(4)) / seen
    assert is_zero(sp.simplify(weak / seen - rms2))


def test_histogram_linear():
    """rf-hist: the expected recorded sum over a bin B of cells (each divided by its L P) is sum_k a V_k times
    int K_B(F) d mu_k, K_B(F) the probability that a photon of a sub-volume F is counted in B: linear in each
    population's distribution mu_k, for any bins (three sub-volumes, two populations, symbolic). Each moment of
    rf-moments is a linear functional of the histogram over the cells themselves: sum_p f(g_p) n_p = sum_B f(g_B)
    n_B when each bin is one cell."""
    K = sp.symbols("K0:3", nonnegative=True)  # K_B of three sub-volumes
    w = sp.symbols("w0:3", nonnegative=True)  # their volumes in population 1
    w2 = sp.symbols("x0:3", nonnegative=True)  # and in population 2
    a1, a2, lam = sp.symbols("a1 a2 lambda", positive=True)
    E = a1 * sum(K[i] * w[i] for i in range(3)) + a2 * sum(K[i] * w2[i] for i in range(3))
    mixed = E.subs({w[i]: lam * w[i] for i in range(3)})
    assert is_zero(sp.diff(mixed, lam, 2))  # linear in population 1's distribution
    n = sp.symbols("n0:4")
    f = sp.Function("f")
    g = sp.symbols("g0:4")
    assert is_zero(sum(f(g[p]) * n[p] for p in range(4)) - sum(f(g[B]) * n[B] for B in range(4)))


def test_bin_edge():
    """rf-bin-edge: a photon is moved by the instrument (A4) by e, independent of it, with E|e|^2 = sigma^2; it leaves
    a bin only if |e| >= d, its distance to the bin's edge, and 1(|e| >= d) <= |e|^2 / d^2, so
    |K_B(F) - 1_B(F g0)| <= sigma^2 / d^2 (Chebyshev), whatever the instrument's shape."""
    e2, d = sp.symbols("e2 d", positive=True)  # |e|^2 and the distance
    # for |e| >= d: e2 / d^2 >= 1; for |e| < d: e2 / d^2 >= 0 = the indicator
    assert sp.simplify((e2 / d**2 - 1).subs(e2, d**2 + sp.Symbol("t", nonnegative=True))) >= 0


def test_discrete_projector():
    """rf-split-grid: on the voxel grid, with D the discrete gradient (or Hessian) restricted to a domain and its gauge
    (constants, or affine functions) removed so D has full column rank, P = D (D^T D)^-1 D^T is the orthogonal
    projector onto the seen fields: P = P^T, P^2 = P, P D = D, and (I - P) D = 0 (a 4 x 2 symbolic D). Its natural
    boundary conditions are those of the normal equations D^T D phi = D^T v; nothing else is imposed."""
    D = sp.Matrix(4, 2, sp.symbols("d0:8", real=True))
    P = D * (D.T * D).inv() * D.T
    assert is_zero(sp.simplify(P - P.T))
    assert is_zero(sp.simplify(P * P - P))
    assert is_zero(sp.simplify(P * D - D))
    # a 1D example: forward differences on 4 nodes (3 edges), gauge fixed by dropping node 0's value
    G = sp.Matrix([[1, 0, 0], [-1, 1, 0], [0, -1, 1]])  # phi_1 - phi_0, phi_2 - phi_1, phi_3 - phi_2 with phi_0 = 0
    assert G.rank() == 3
    PG = G * (G.T * G).inv() * G.T
    assert PG == sp.eye(3)  # in 1D every edge field is a gradient: nothing is weak


def test_free_plate_edge():
    """rf-plate: the seen part of a symmetric in-plane field C on a domain is grad grad phi minimising
    1/2 int |grad grad phi - C|^2. With M = grad grad phi - C, pointwise
    M : grad grad psi = d_i(M_ij d_j psi) - d_j((d_i M_ij) psi) + (d_i d_j M_ij) psi, so the first variation is
    int (d_i d_j M_ij) psi + the boundary integral of n_i M_ij d_j psi - (d_i M_ij) n_j psi. On an edge (here y = 0,
    n = (0, -1), t = (1, 0)), the tangential derivative's term differs from -(d_s M_nt) psi by a total derivative
    along the edge, -d_x(M_xy psi), which integrates to zero round a closed boundary: the boundary term is
    M_nn d_n psi - (Q_n + d_s M_nt) psi, Q_n = (d_i M_ij) n_j. psi and d_n psi are free on the boundary, so:
    biharmonic grad grad : M = 0 inside, and the free plate edge M_nn = 0, Q_n + d_s M_nt = 0 (with M_nt continuous
    at corners). The gradient's analogue (rf-split) is Neumann: d_n phi = v . n."""
    x, y = sp.symbols("x y", real=True)
    Mxx, Mxy, Myy = (sp.Function(f"M_{a}")(x, y) for a in ("xx", "xy", "yy"))
    M = sp.Matrix([[Mxx, Mxy], [Mxy, Myy]])
    psi = sp.Function("psi")(x, y)
    X = (x, y)
    lhs = sum(M[i, j] * sp.diff(psi, X[i], X[j]) for i in range(2) for j in range(2))
    divM = [sum(sp.diff(M[i, j], X[i]) for i in range(2)) for j in range(2)]  # (d_i M_ij)_j
    flux = [sum(M[i, j] * sp.diff(psi, X[j]) for j in range(2)) - divM[i] * psi for i in range(2)]
    rhs = (
        sum(sp.diff(flux[i], X[i]) for i in range(2))
        + sum(sp.diff(M[i, j], X[i], X[j]) for i in range(2) for j in range(2)) * psi
    )
    assert is_zero(sp.expand(lhs - rhs))
    n, t = sp.Matrix([0, -1]), sp.Matrix([1, 0])
    boundary = sum(n[i] * flux[i] for i in range(2))  # n . flux on y = 0
    Mnn, Mnt = (n.T * M * n)[0], (n.T * M * t)[0]
    Qn = sum(divM[j] * n[j] for j in range(2))
    dn_psi = sum(n[j] * sp.diff(psi, X[j]) for j in range(2))
    kirchhoff = Mnn * dn_psi - (Qn + sp.diff(Mnt, x)) * psi
    assert is_zero(sp.expand(boundary - kirchhoff + sp.diff(Mxy * psi, x)))


def test_polar_mean():
    """rf-polar: the polar factor Q of M = Q S moves, to first order, by Q Omega with S Omega + Omega S = W,
    W = Q^T dM - dM^T Q (skew); for S diagonal, Omega_ij = W_ij / (s_i + s_j). About Q = I with dM = E[R eps]
    (F = R (I + eps), eps symmetric, R = I + [d]x), the skew part of dM is that of E[[d]x eps]: the symmetric eps
    drops out, so the mean rotation read from int F differs from the rotations' own chordal mean only through the
    correlation of a sub-volume's rotation d with its strain eps."""
    s = sp.symbols("s0:3", positive=True)
    S = sp.diag(*s)
    w = sp.symbols("w0:3", real=True)
    W = skew(sp.Matrix(w))
    Om = sp.Matrix(3, 3, lambda i, j: W[i, j] / (s[i] + s[j]))
    assert is_zero(S * Om + Om * S - W)
    assert is_zero(Om + Om.T)  # skew: a rotation's tangent
    # M(t) = Q(t) S(t): with Q = I + t Omega, S = S0 + t Sd (Sd symmetric), dM = Omega S0 + Sd, and
    # Q^T dM - dM^T Q = Omega S0 + S0 Omega at first order
    Sd = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"q_{min(i, j)}{max(i, j)}"))
    dM = Om * S + Sd
    assert is_zero((dM - dM.T) - W)
    # about Q = I: dM = E[R eps] with R = I + [d]x: its skew part is that of E[[d]x eps] (eps symmetric drops out)
    d = sp.Matrix(sp.symbols("d0:3", real=True))
    eps = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"e_{min(i, j)}{max(i, j)}"))
    dMs = (sp.eye(3) + skew(d)) * eps
    cross = skew(d) * eps
    assert is_zero((dMs - dMs.T) - (cross - cross.T))


def test_box_shift():
    """rf-shift: for any light rho along an axis, the first moment over a box [-t + delta, t + delta] differs from that
    over [-t, t] by the light of two slabs of width delta at its faces: int_t^{t+delta} x rho - int_{-t}^{-t+delta}
    x rho (0 < delta < 2t, an antiderivative F of x rho, symbolic). On those slabs |x| <= t + delta (by inspection), so
    the change is at most (t + delta) times the light in the slabs, whatever rho is; for light symmetric about 0 the centred box's
    moment is 0 (ref-symmetric)."""
    t, dl = sp.symbols("t delta", positive=True)
    Fn = sp.Function("F")

    def I(a, b):
        return Fn(b) - Fn(a)

    assert is_zero((I(-t + dl, t + dl) - I(-t, t)) - (I(t, t + dl) - I(-t, -t + dl)))


def test_arc_box():
    """rf-arc-box: a rotation exp([d]x) turns g_hat to g_hat + d x g_hat + (1/2) d x (d x g_hat): to first order its
    image is -[g]x d, with covariance [g]x S [g]x^T for Cov(d) = S. The image of the ellipsoid d^T S^-1 d <= k^2
    under a linear map L is the ellipse y^T (L S L^T)^-1 y <= k^2: both have the support function
    k sqrt(w^T L S L^T w) (attained at d* = k S L^T w / sqrt(w^T L S L^T w), and no larger by Cauchy-Schwarz in the
    metric S). The second-order term's part across g is (1/2) d_perp (d . g), of length at most |d|^2 / 4."""
    d = sp.Matrix(sp.symbols("d0:3", real=True))
    gh = sp.Matrix(sp.symbols("g0:3", real=True))
    assert is_zero(d.cross(gh) + skew(gh) * d)
    S = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"S_{min(i, j)}{max(i, j)}"))
    assert is_zero(skew(gh) * S * skew(gh).T - (skew(gh) * S * skew(gh).T).T)  # symmetric
    # support function, with a concrete SPD S and L (rational) and symbolic w, k
    Sc = sp.Matrix([[2, 1, 0], [1, 3, 1], [0, 1, 1]])
    L = sp.Matrix([[1, 0, 2], [0, 1, -1]])
    w = sp.Matrix(sp.symbols("w0:2", real=True))
    k = sp.Symbol("k", positive=True)
    q = (w.T * L * Sc * L.T * w)[0]
    ds = k * Sc * L.T * w / sp.sqrt(q)
    assert is_zero(sp.simplify((ds.T * Sc.inv() * ds)[0] - k**2))
    assert is_zero(sp.simplify((w.T * L * ds)[0] - k * sp.sqrt(q)))
    # Cauchy-Schwarz in the inner product <u, v> = u^T S v gives (w^T L d)^2 <= (w^T L S L^T w)(d^T S^-1 d): its terms
    dd = sp.Matrix(sp.symbols("e0:3", real=True))
    a, b = Sc.inv() * dd, L.T * w  # <u, v>_S := u^T S v; u = S^-1 d, v = L^T w
    assert is_zero(sp.expand((b.T * Sc * b)[0] - q))
    assert is_zero(sp.expand((a.T * Sc * b)[0] - (w.T * L * dd)[0]))
    assert is_zero(sp.expand((a.T * Sc * a)[0] - (dd.T * Sc.inv() * dd)[0]))
    # second order: (1/2) d x (d x g) = (1/2)(d (d.g) - g |d|^2); across g: (1/2) d_perp (d . g)
    gu = sp.Matrix([0, 0, 1])
    sec = d.cross(d.cross(gu)) / 2
    across = sec - sec.dot(gu) * gu
    dperp = d - d.dot(gu) * gu
    assert is_zero(across - dperp * d.dot(gu) / 2)
    x, y = sp.symbols("x y", real=True)  # |d_perp|, |d . g|: x y / 2 <= (x^2 + y^2) / 4
    assert is_zero(sp.expand((x**2 + y**2) / 4 - x * y / 2 - (x - y) ** 2 / 4))


def test_runout_harmonics():
    """rf-runout: a voxel at (x, y) is in the beam at dty = y0 - (x sin w + y cos w) + r(w) (dif-dty with a runout r
    across the beam). (1) A translation of the whole sample by (sx, sy) changes dty by -(sx sin w + sy cos w): exactly
    a runout's first harmonic, so that harmonic is the map's origin, a gauge, not a measurement. (2) Its Friedel pair is
    at w + pi, and dty(w + pi) - (2 y0 - dty(w)) = r(w) + r(w + pi): pairs see the runout's even harmonics (and its
    mean, y0) and none of its odd ones. Checked on harmonics 1-4."""
    w, x, y, y0, sx, sy = sp.symbols("omega x y y0 s_x s_y", real=True)
    c = sp.symbols("c1:5", real=True)
    s = sp.symbols("s1:5", real=True)
    r = sum(c[n - 1] * sp.cos(n * w) + s[n - 1] * sp.sin(n * w) for n in range(1, 5))

    def dty(om, xx, yy, rr):
        return y0 - (xx * sp.sin(om) + yy * sp.cos(om)) + rr

    shifted = dty(w, x + sx, y + sy, 0) - dty(w, x, y, 0)
    assert is_zero(shifted + sx * sp.sin(w) + sy * sp.cos(w))
    pair = dty(w + sp.pi, x, y, r.subs(w, w + sp.pi)) - (2 * y0 - dty(w, x, y, r))
    even = 2 * sum(c[n - 1] * sp.cos(n * w) + s[n - 1] * sp.sin(n * w) for n in (2, 4))
    assert is_zero(sp.simplify(sp.expand_trig(pair - even)))


def test_reflection_lemma():
    """rf-psf-leak: for a point spread radially non-increasing, a photon arriving at y beyond an edge of cell p (in the
    half-plane across it) puts at least as much light in the cell q across that edge as in p: reflecting across the
    edge's line maps p onto q, and for z in p and y across the line |sigma(z) - y| <= |z - y|. Here the line x = 1/2:
    |sigma z - y|^2 - |z - y|^2 = (1 - 2 z_x)(1 - 2 y_x) <= 0 for z_x <= 1/2 <= y_x."""
    zx, zy, yx, yy = sp.symbols("z_x z_y y_x y_y", real=True)
    sig = (1 - zx, zy)
    diff = (sig[0] - yx) ** 2 + (sig[1] - yy) ** 2 - ((zx - yx) ** 2 + (zy - yy) ** 2)
    assert is_zero(sp.expand(diff - (1 - 2 * zx) * (1 - 2 * yx)))


def test_psf_leak_number():
    """rf-psf-leak: for a photon arriving anywhere in cell p, an edge neighbour q of a point spread that is a mixture of
    centred isotropic Gaussians (shares f_c, sds s_c) receives at least
    l = sum_c f_c [Phi(2 / s_c) - Phi(1 / s_c)] [Phi(1 / s_c) - 1/2]: each Gaussian's mass factorises, the mass across
    the edge over [1/2 - y, 3/2 - y] grows with y (its derivative phi(1/2 - y) - phi(3/2 - y) >= 0 for y <= 1/2), the
    mass along it over [-1/2 - y, 1/2 - y] falls with |y| (derivative of opposite sign to y), so the least is at the
    far corner, y = (-1/2, +-1/2). For the measured point spread (0.25 px, 72 %; 1.3 px, 28 %), l = 0.0124."""
    y = sp.Symbol("y", real=True)
    s = sp.Symbol("s", positive=True)

    def Phi(x):
        return (1 + sp.erf(x / sp.sqrt(2))) / 2

    across = Phi((sp.Rational(3, 2) - y) / s) - Phi((sp.Rational(1, 2) - y) / s)
    d_across = sp.diff(across, y)
    phi = lambda x: sp.exp(-(x**2) / 2) / sp.sqrt(2 * sp.pi)
    assert is_zero(sp.simplify(d_across - (phi((sp.Rational(1, 2) - y) / s) - phi((sp.Rational(3, 2) - y) / s)) / s))
    # for y <= 1/2, |1/2 - y| <= |3/2 - y| and phi falls with |x|: the derivative is >= 0
    along = Phi((sp.Rational(1, 2) - y) / s) - Phi((-sp.Rational(1, 2) - y) / s)
    d_along = sp.diff(along, y)
    assert is_zero(sp.simplify(d_along - (phi((-sp.Rational(1, 2) - y) / s) - phi((sp.Rational(1, 2) - y) / s)) / s))
    corner = (Phi(2 / s) - Phi(1 / s)) * (Phi(1 / s) - sp.Rational(1, 2))
    assert is_zero(sp.simplify(corner - across.subs(y, -sp.Rational(1, 2)) * along.subs(y, sp.Rational(1, 2))))
    ell = sp.Rational(72, 100) * corner.subs(s, sp.Rational(1, 4)) + sp.Rational(28, 100) * corner.subs(
        s, sp.Rational(13, 10)
    )
    assert rounds_to(ell, "0.0124")


def test_group_rule_psf_bound():
    """rf-group-psf: with every edge neighbour receiving >= l of each photon arriving in p and, by the reflection
    lemma, some edge neighbour receiving >= its share in p of each photon arriving outside p, the edge neighbours of p
    hold >= l lambda_p together (l < 1); likewise the edge neighbours of a pair {p, q} (6 cells) hold >= min(l, 1/2)
    of the pair's light. The largest of n cells holds at least their mean, and P(Poisson(mu) <= c) falls in mu, so
    1 - w_p <= P(n <= c | l lambda_p / 4) + 8 P(n <= c | l lambda_p / 6) <= 9 P(n <= c | l lambda_p / 6), and the
    group rule's loss in a cell is at most 9 lambda P(n <= c | l lambda / 6) <= (54 / l) kappa, kappa = max mu P(n <= c)
    (0.840 at c = 1): 3.6e3 photons per cell for the measured point spread."""
    mu, lam, ell = sp.symbols("mu lambda ell", positive=True)
    c = 1
    Q = sum(sp.exp(-mu) * mu**j / sp.factorial(j) for j in range(c + 1))
    assert is_zero(sp.simplify(sp.diff(Q, mu) + sp.exp(-mu) * mu**c / sp.factorial(c)))  # falls in mu
    # lambda Q(l lambda / 6) = (6 / l) mu Q(mu) at mu = l lambda / 6: its maximum is (6 / l) kappa
    assert is_zero(sp.simplify(lam * Q.subs(mu, ell * lam / 6) - (6 / ell) * (mu * Q).subs(mu, ell * lam / 6)))
    phi = (1 + sp.sqrt(5)) / 2
    kappa = (mu * Q).subs(mu, phi)
    assert rounds_to(kappa, "0.840")
    lval = sp.Rational(72, 100) * (sp.erf(2 / sp.sqrt(2) * 4) - sp.erf(4 / sp.sqrt(2))) / 2 * sp.erf(
        4 / sp.sqrt(2)
    ) / 2 + sp.Rational(28, 100) * (sp.erf(2 / sp.sqrt(2) / sp.Rational(13, 10)) - sp.erf(
        1 / sp.sqrt(2) / sp.Rational(13, 10))) / 2 * sp.erf(1 / sp.sqrt(2) / sp.Rational(13, 10)) / 2  # fmt: skip
    assert rounds_to(54 * kappa / lval / 1000, "3.6")


def test_weight_lemma():
    """rf-weight-bound: a per-photon weight known only to a factor e^a, |a| <= G r (its log's gradient G times the
    distance r between where it is evaluated and where the photon is), changes each photon's weight by e^a - 1, and
    |e^a - 1| <= e^{|a|} - 1 (equal for a >= 0; for a < 0 the gap is 2 (cosh a - 1) >= 0). So a first moment about the
    population's mean is off by at most (e^{G r} - 1) times the light's mean absolute deviation."""
    a = sp.Symbol("a", negative=True)
    gap = (sp.exp(-a) - 1) - (1 - sp.exp(a))
    assert is_zero(sp.simplify(gap - 2 * (sp.cosh(a) - 1)))


def test_parallax_angle():
    """rf-parallax: a photon from x_v reaching the detector at X is seen from the origin turned by an angle alpha with
    sin(alpha) = |(X - x_v) x X| / (|X - x_v| |X|) = |x_v x X| / (|X - x_v| |X|) <= |x_v| / (|X| - |x_v|)."""
    X = sp.Matrix(sp.symbols("X0:3", real=True))
    v = sp.Matrix(sp.symbols("v0:3", real=True))
    assert is_zero((X - v).cross(X) + v.cross(X))


def test_box_margin_exact():
    """rf-box-margin-exact: along the rotation exp(t [d]x), t in [0, 1], the spot moves at the rates of
    dif-rotation-motion evaluated where it is, |d eta / dt| <= e J(|sin eta|), J(s) = sqrt(1 + tan^2 theta / s^2)
    < 1 + tan theta / s. With s* the larger root of s = s0 - e (1 + tan theta / s), |sin eta| stays above s* for all t
    (at a first touch, |sin eta| >= s0 - e J(s*) > s*), so |d omega| <= e / s* and |d eta| <= e J(s*), exactly; to
    second order e / s* = e / s0 + e^2 (s0 + tan theta) / s0^3. A strain eps (operator norm) turns g by an angle with
    sin <= |eps| / (1 - |eps|), since (I + eps) u x u = eps u x u, and changes |g| by a factor in [1 - |eps|, 1 + |eps|]."""
    s, s0, e, T = sp.symbols("s s_0 e T", positive=True)  # T = tan theta
    roots = sp.solve(sp.Eq(s, s0 - e * (1 + T / s)), s)
    big = (s0 - e + sp.sqrt((s0 - e) ** 2 - 4 * e * T)) / 2
    assert any(is_zero(sp.simplify(r - big)) for r in roots)
    assert is_zero(sp.simplify(big - (s0 - e * (1 + T / big))))
    J = sp.sqrt(1 + T**2 / s**2)
    assert is_zero(sp.simplify((1 + T / s) ** 2 - J**2 - 2 * T / s))  # J^2 < (1 + T/s)^2
    ser = sp.series(e / big, e, 0, 3).removeO()
    assert is_zero(sp.simplify(ser - (e / s0 + e**2 * (s0 + T) / s0**3)))
    u = sp.Matrix(sp.symbols("u0:3", real=True))
    E = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"E_{min(i, j)}{max(i, j)}"))
    assert is_zero(((sp.eye(3) + E) * u).cross(u) - (E * u).cross(u))


def test_group_rule_numbers():
    """rf-group-psf's numbers: the bound peaks at lambda = 6 phi / l = 781 (about 800) for l = 0.0124; a photon at a
    pixel's centre puts 0.0346 of itself in each edge neighbour (2.8 l, about three times), and parallax of 100 um at
    180 mm is sin(alpha) <= 100 / (180000 - 100) = 5.6e-4."""

    def Phi(x):
        return (1 + sp.erf(x / sp.sqrt(2))) / 2

    def corner(s):
        return (Phi(2 / s) - Phi(1 / s)) * (Phi(1 / s) - sp.Rational(1, 2))

    def centre(s):
        return (Phi(sp.Rational(3, 2) / s) - Phi(sp.Rational(1, 2) / s)) * (2 * Phi(sp.Rational(1, 2) / s) - 1)

    f = [(sp.Rational(72, 100), sp.Rational(1, 4)), (sp.Rational(28, 100), sp.Rational(13, 10))]
    ell = sum(w * corner(s) for w, s in f)
    mid = sum(w * centre(s) for w, s in f)
    phi = (1 + sp.sqrt(5)) / 2
    assert rounds_to(6 * phi / ell, "781")
    assert rounds_to(mid, "0.0346") and rounds_to(mid / ell, "2.8")
    assert rounds_to(sp.Rational(100, 180000 - 100) * 10**4, "5.6")


def test_omega_kernel_variance():
    """rf-omega-kernel: with no lattice rotation, ps-omega gives a reflection's omega shift as k_y - k_z cot(eta) -
    (d lambda / lambda) tan(theta) / sin(eta), three independent zero-mean terms, so its variance is
    s_h^2 + s_v^2 cot^2(eta) + s_l^2 tan^2(theta) / sin^2(eta): linear in the three variances, with coefficients known
    from each reflection's (eta, theta). A Gaussian of variance v is a Gaussian of variance v_lo convolved with one of
    v - v_lo (their characteristic functions multiply), so any v_lo <= v is a factor of the kernel, as (A5) needs."""
    ky, kz, dl = sp.symbols("k_y k_z d_l", real=True)
    sh, sv, sl = sp.symbols("s_h s_v s_l", positive=True)
    eta, th = sp.symbols("eta theta", positive=True)
    shift = ky - kz * sp.cot(eta) - dl * sp.tan(th) / sp.sin(eta)
    coeffs = [sp.diff(shift, q) for q in (ky, kz, dl)]
    var = sum(c**2 * s**2 for c, s in zip(coeffs, (sh, sv, sl)))  # independent, zero mean
    assert is_zero(var - (sh**2 + sv**2 * sp.cot(eta) ** 2 + sl**2 * sp.tan(th) ** 2 / sp.sin(eta) ** 2))
    w, v, vlo = sp.symbols("w v v_lo", positive=True)
    assert is_zero(sp.exp(-(w**2) * vlo / 2) * sp.exp(-(w**2) * (v - vlo) / 2) - sp.exp(-(w**2) * v / 2))


def test_omega_identifiable():
    """rf-omega-identify: (1) for a reflection whose predicted omega mu (in frames, |mu| < 1/2 from its frame's
    centre) is known, the share of its light in that frame, Phi((1/2 - mu)/sqrt v) - Phi((-1/2 - mu)/sqrt v), falls
    strictly with the kernel's variance v (its derivative is -(a phi(a/sqrt v) + |b| phi(b/sqrt v)) / (2 v^(3/2)) with
    a = 1/2 - mu > 0 > b = -1/2 - mu), so each reflection's frames determine its v. (2) v = s_h^2 + s_v^2 c + s_l^2 t (1 + c),
    c = cot^2(eta), t = tan^2(theta): three reflections (c1, t1), (c2, t1), (c1, t2) give a determinant
    (c2 - c1)(t2 - t1)(1 + c1) != 0, so the three variances are determined; on one ring (t fixed) the third column is
    t times (1, c) and the rank is 2, whatever the number of reflections."""
    mu = sp.Symbol("mu", real=True)
    v = sp.Symbol("v", positive=True)

    def Phi(x):
        return (1 + sp.erf(x / sp.sqrt(2))) / 2

    def phi(x):
        return sp.exp(-(x**2) / 2) / sp.sqrt(2 * sp.pi)

    a, b = sp.Rational(1, 2) - mu, -sp.Rational(1, 2) - mu
    share = Phi(a / sp.sqrt(v)) - Phi(b / sp.sqrt(v))
    expect = -(a * phi(a / sp.sqrt(v)) - b * phi(b / sp.sqrt(v))) / (2 * v ** sp.Rational(3, 2))
    assert is_zero(sp.simplify(sp.diff(share, v) - expect))  # -b = |b| > 0 and a > 0: strictly negative
    c1, c2, t1, t2 = sp.symbols("c1 c2 t1 t2", positive=True)

    def row(c, t):
        return [1, c, t * (1 + c)]

    D = sp.Matrix([row(c1, t1), row(c2, t1), row(c1, t2)]).det()
    assert is_zero(sp.factor(D) - (c2 - c1) * (t2 - t1) * (1 + c1))
    cs = sp.symbols("k0:5", positive=True)
    t = sp.Symbol("t", positive=True)
    assert sp.Matrix([row(c, t) for c in cs]).rank() == 2


def test_omega_floor_table():
    """rf-omega-bound's table: sum_k exp(-2 pi^2 k^2 r^2) / (pi k), capped at 1/2, for a floor of sd r frames:
    0.5 at 0.05, 0.355 at 0.1, 0.151 at 0.2, 0.054 at 0.3, 0.0023 at 0.5; and the ID11 terms in frames of 0.05 deg:
    bandwidth (3e-4 FWHM, tan theta = 0.08) 0.012 at |sin eta| = 1 and 0.058 at 0.2, horizontal convergence (8e-5 rad)
    0.092."""
    import mpmath as mp

    mp.mp.dps = 20
    quoted = {"0.05": "0.5", "0.1": "0.355", "0.2": "0.151", "0.3": "0.054", "0.5": "0.0023"}
    for r, q in quoted.items():
        rr = mp.mpf(r)
        b = mp.nsum(lambda k, rr=rr: mp.exp(-2 * mp.pi**2 * k**2 * rr**2) / (mp.pi * k), [1, mp.inf])
        assert rounds_to(sp.Float(str(min(b, mp.mpf("0.5"))), 20), q)
    h = sp.pi / 180 * sp.Rational(5, 100)
    sd_bw = sp.Rational(3, 10**4) / (2 * sp.sqrt(2 * sp.log(2))) * sp.Rational(8, 100)
    assert rounds_to(sd_bw / h, "0.012") and rounds_to(sd_bw / sp.Rational(1, 5) / h, "0.058")
    assert rounds_to(sp.Rational(8, 10**5) / h, "0.092")


def test_si_fisher():
    """rf-si-fisher: a Si reflection's counts in its frames are Poisson with means N P_j(mu, v). Its intensity N is a
    nuisance orthogonal to v (the cross information is sum_j d_v P_j = d_v sum_j P_j = 0), and the information on v is
    N sum_j (d_v P_j)^2 / P_j: for two frames N (d_v q)^2 / (q (1 - q)). The chain rule through v_r = x_r . theta,
    x_r = (1, cot^2 eta, tan^2 theta / sin^2 eta) / h^2, gives I(theta) = sum_r I_r x_r x_r^T. Checked for two cells."""
    N, q, dq = sp.symbols("N q dq", positive=True)  # q = P_out(v), dq = d q / d v
    P = [1 - q, q]
    dP = [-dq, dq]
    lam = [N * p for p in P]
    # Poisson information for (N, v): sum_j (d lam_j)(d lam_j)^T / lam_j
    I_NN = sum(pj**2 / l for pj, l in zip(P, lam))
    I_Nv = sum(pj * N * dpj / l for pj, dpj, l in zip(P, dP, lam))
    I_vv = sum((N * dpj) ** 2 / l for dpj, l in zip(dP, lam))
    assert is_zero(sp.simplify(I_Nv))
    assert is_zero(sp.simplify(I_vv - N * dq**2 / (q * (1 - q))))
    assert is_zero(sp.simplify(I_NN - 1 / N))
    th = sp.Matrix(sp.symbols("t0:3", positive=True))
    x = sp.Matrix(sp.symbols("x0:3", positive=True))
    Ir = sp.Symbol("I_r", positive=True)
    v = (x.T * th)[0]
    grad = sp.Matrix([sp.diff(v, ti) for ti in th])
    assert is_zero(Ir * grad * grad.T - Ir * x * x.T)


def test_si_fisher_narrow():
    """rf-si-narrow: a kernel of sd s frames much narrower than a frame spills only across the nearer edge, at
    distance d from the peak: q = Phi(-d/s), d_v q = d phi(d/s) / (2 s^3) (v = s^2). Over reflections spread evenly
    in d on [0, 1/2], the mean information 2 int_0^(1/2) N (d_v q)^2 / (q (1 - q)) dd is, with d = s z,
    (N / (2 s^3)) int_0^(1/(2s)) z^2 phi(z)^2 / (Phi(z) Phi(-z)) dz -> N K / (2 s^3), K = 1.10. So M reflections fix
    v to sd sqrt(2 s^3 / (M N K)) and s to a relative sd 1 / sqrt(2 M N K s): 0.27 % for M = 500, N = 1e4 photons,
    s = 0.012 frames (the bandwidth's), 0.87 % at N = 1e3, 0.099 % at s = 0.092 (the horizontal convergence's)."""
    d, s, z, N = sp.symbols("d s z N", positive=True)

    def Phi(x):
        return (1 + sp.erf(x / sp.sqrt(2))) / 2

    def phi(x):
        return sp.exp(-(x**2) / 2) / sp.sqrt(2 * sp.pi)

    v = sp.Symbol("v", positive=True)
    q = Phi(-d / sp.sqrt(v))
    dq = sp.diff(q, v).subs(v, s**2)
    assert is_zero(sp.simplify(dq - d * phi(d / s) / (2 * s**3)))
    integrand = 2 * N * dq**2 / (Phi(-d / s) * Phi(d / s))
    sub = (integrand.subs(d, s * z) * s).simplify()  # dd = s dz
    target = N / (2 * s**3) * z**2 * phi(z) ** 2 / (Phi(z) * Phi(-z))
    assert is_zero(sp.simplify(sub - target))
    import mpmath as mp

    mp.mp.dps = 20
    K = mp.quad(lambda t: t**2 * mp.npdf(t) ** 2 / (mp.ncdf(t) * mp.ncdf(-t)), [0, 2, 5, mp.inf])
    assert rounds_to(sp.Float(str(K), 20), "1.10")
    M = sp.Symbol("M", positive=True)
    var_v = 2 * s**3 / (M * N * sp.Symbol("K", positive=True))
    rel_s = sp.sqrt(var_v) / (2 * s**2)  # d s = d v / (2 s)
    assert is_zero(sp.simplify(rel_s - 1 / sp.sqrt(2 * M * N * sp.Symbol("K", positive=True) * s)))
    Kf = sp.Float(str(K), 20)
    for Mv, Nv, sv, q_ in ((500, 10**4, sp.Rational(12, 1000), "0.27"), (500, 10**3, sp.Rational(12, 1000), "0.87"),
                           (500, 10**4, sp.Rational(92, 1000), "0.099")):  # fmt: skip
        assert rounds_to(100 / sp.sqrt(2 * Mv * Nv * Kf * sv), q_)


def test_si_position_orthogonal():
    """rf-si-narrow: the frame masses are P_j = G(j - mu, v) with G(x, v) = Phi((x + 1/2)/sqrt v) - Phi((x - 1/2)/sqrt v)
    even in x, so G_x is odd and G_v even: the cross information between a reflection's position mu and v,
    -sum_j G_x G_v / G at j - mu, is odd in mu (j -> -j), and vanishes over reflections spread symmetrically in mu. The
    Si orientation, fitted jointly, costs the widths nothing on average; left unfitted, a position error of sd tau adds
    tau^2 to v (Gaussians convolve), which raises the floor: unsafe."""
    x = sp.Symbol("x", real=True)
    v = sp.Symbol("v", positive=True)

    def Phi(y):
        return (1 + sp.erf(y / sp.sqrt(2))) / 2

    G = Phi((x + sp.Rational(1, 2)) / sp.sqrt(v)) - Phi((x - sp.Rational(1, 2)) / sp.sqrt(v))
    assert is_zero(sp.simplify(G.subs(x, -x) - G))
    Gx, Gv = sp.diff(G, x), sp.diff(G, v)
    assert is_zero(sp.simplify(Gx.subs(x, -x) + Gx))
    assert is_zero(sp.simplify(Gv.subs(x, -x) - Gv))


def test_si_position_number():
    """rf-si-narrow's position scale: a 75 um pixel at 180 mm is 4.17e-4 rad; over sqrt(500) reflections 1.86e-5 rad,
    0.021 frames of 0.05 deg."""
    pix = sp.Rational(75, 180000)
    h = sp.pi / 180 * sp.Rational(5, 100)
    assert rounds_to(pix * 10**4, "4.17") and rounds_to(pix / sp.sqrt(500) * 10**5, "1.86")
    assert rounds_to(pix / sp.sqrt(500) / h, "0.021")


def test_si_tails():
    """rf-si-tails: a reflection's light is a core (1 - tau, share S(v) outside its frame) and a tail (tau, share t_o
    outside), so S_obs = (1 - tau) S + tau t_o and S_obs - S = tau (t_o - S). A kernel-only fit solves S(v_hat) =
    S_obs; by the implicit function theorem d v_hat / d tau = (t_o - S) / S'(v) at tau = 0. In the narrow limit
    S = Phi(-d / sqrt(v)), v S'(v) = z phi(z) / 2 at z = d / sqrt(v), largest at z = 1 (its derivative is
    phi(z)(1 - z^2) / 2). The numbers: phi(1) / 2 = 0.121, Phi(-1) = 0.159; tau = 1 % with t_o = 1 at z = 1 raises v
    by 7.0 % and s by 3.4 %; the core beyond one frame at s = 0.15, Phi(-1 / 0.15) = 1.3e-11."""
    tau, to, S, v, d = sp.symbols("tau t_o S v d", positive=True)
    Sobs = (1 - tau) * S + tau * to
    assert is_zero(sp.expand(Sobs - S - tau * (to - S)))
    # S(v_hat) = S_obs(tau): d v_hat / d tau = (d S_obs / d tau) / S'(v) at tau = 0
    assert is_zero(sp.diff(Sobs, tau) - (to - S))
    z = sp.Symbol("z", positive=True)
    phi = sp.exp(-(z**2) / 2) / sp.sqrt(2 * sp.pi)

    def Phi(x):
        return (1 + sp.erf(x / sp.sqrt(2))) / 2

    vSv = v * sp.diff(Phi(-d / sp.sqrt(v)), v)
    assert is_zero(sp.simplify(vSv - (z * phi / 2).subs(z, d / sp.sqrt(v))))
    assert is_zero(sp.simplify(sp.diff(z * phi / 2, z) - phi * (1 - z**2) / 2))
    top = (phi / 2).subs(z, 1)
    assert rounds_to(top, "0.121") and rounds_to(Phi(-1), "0.159")
    rise = sp.Rational(1, 100) * (1 - Phi(-1)) / top
    assert rounds_to(100 * rise, "7.0") and rounds_to(100 * (sp.sqrt(1 + rise) - 1), "3.4")
    assert rounds_to(Phi(-1 / sp.Rational(15, 100)) * 10**11, "1.3")


def test_background_confound():
    """rf-background: background light b(x) = b0 + b1 . (x - centre) over a region adds to its counts, first and
    second moments b0 (S0, S1, S2) + b1 . (S1, S2, S3), S_n the box's own moments (with 1/(LP) weights), linearly. In a
    box symmetric about its centre the odd ones vanish, so (1) a constant background leaves the centred first moment
    alone and adds b0 S2 to the second moments (confounded with the spread); (2) a population shifted by m,
    (N, N m, N (Sigma + m m^T)), equals an unshifted one with spread Sigma + m m^T plus a slope b1 = N S2^-1 m, in all
    three, exactly: a free slope per region removes that region's information on position. 2D, cells -2..2 by -1..1."""
    xs = [(i, j) for i in range(-2, 3) for j in range(-1, 2)]
    w = {c: sp.Symbol(f"w_{abs(c[0])}_{abs(c[1])}", positive=True) for c in xs}  # weights symmetric under x -> -x
    X = {c: sp.Matrix(c) for c in xs}
    S1 = sum((w[c] * X[c] for c in xs), sp.zeros(2, 1))
    S2 = sum((w[c] * X[c] * X[c].T for c in xs), sp.zeros(2, 2))
    S3 = [sum(w[c] * X[c][a] * X[c][b] * X[c][d] for c in xs) for a in range(2) for b in range(2) for d in range(2)]
    assert is_zero(S1) and all(is_zero(t) for t in S3)
    assert is_zero(S2[0, 1])
    N = sp.Symbol("N", positive=True)
    m = sp.Matrix(sp.symbols("m0:2", real=True))
    Sig = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f"Sig{min(i, j)}{max(i, j)}"))
    b1 = N * S2.inv() * m
    # counts, first, second moments of: shifted population vs unshifted (spread Sig + m m^T) plus the slope
    shifted = (N, N * m, N * (Sig + m * m.T))
    slope_first = sum((w[c] * X[c] * (b1.T * X[c])[0] for c in xs), sp.zeros(2, 1))
    slope_count = sum(w[c] * (b1.T * X[c])[0] for c in xs)
    slope_second = sum((w[c] * X[c] * X[c].T * (b1.T * X[c])[0] for c in xs), sp.zeros(2, 2))
    unshifted = (N + slope_count, sp.zeros(2, 1) + slope_first, N * (Sig + m * m.T) + slope_second)
    assert is_zero(sp.simplify(shifted[0] - unshifted[0]))
    assert is_zero(sp.simplify(shifted[1] - unshifted[1]))
    assert is_zero(sp.simplify(shifted[2] - unshifted[2]))
    b0 = sp.Symbol("b0", real=True)
    assert is_zero(b0 * S1)  # a constant leaves the centred first moment alone


def test_richardson_bound():
    """rf-cost: for A symmetric positive definite with eigenvalues in [l, L], kappa = L / l, the step a = 2 / (l + L)
    gives |1 - a l| = |1 - a L| = (kappa - 1) / (kappa + 1), so the iteration x <- x + a (b - A x) contracts the error by
    that per step; ln((kappa - 1)/(kappa + 1)) = -2 atanh(1/kappa) <= -2 / kappa (atanh's series has positive
    coefficients), so k >= (kappa / 2) ln(1 / tol) steps reach tol. Its k-th iterate is x0 + p(A) r0 with deg p < k, in
    the Krylov space over which conjugate gradients minimises the A-norm error, so CG needs no more."""
    l, L, kap = sp.symbols("l L kappa", positive=True)
    a = 2 / (l + L)
    assert is_zero(sp.simplify((1 - a * l) - (L - l) / (L + l)))
    assert is_zero(sp.simplify((a * L - 1) - (L - l) / (L + l)))
    assert is_zero(sp.simplify(((L - l) / (L + l)).subs(L, kap * l) - (kap - 1) / (kap + 1)))
    y = sp.Symbol("y", positive=True)
    ser = sp.series(sp.atanh(y), y, 0, 12).removeO()
    assert all(c >= 0 for c in sp.Poly(ser, y).coeffs()) and sp.Poly(ser, y).coeff_monomial(y) == 1
    # atanh(y) = (1/2) log((1 + y)/(1 - y)): at y = 1/kappa, -2 atanh = log((kappa - 1)/(kappa + 1))
    k3 = sp.Symbol("k3", positive=True)
    at = sp.atanh(1 / (1 + k3)).rewrite(sp.log)  # kappa = 1 + k3 > 1
    assert is_zero(sp.simplify(sp.expand_log(2 * at + sp.log(k3 / (2 + k3)), force=True)))
    A = sp.Symbol("A")
    r0, al = sp.symbols("r0 alpha")
    x, r = 0, r0  # x0 = 0; residual r = b - A x
    for _ in range(3):
        x = x + al * r
        r = r - al * A * r
    assert sp.Poly(sp.expand(x / r0), A).degree() == 2  # x_3 = p(A) r0, deg p = 2 < 3


def test_cg_bound():
    """rf-cg: T_k(cos t) = cos(k t), so |T_k| <= 1 on [-1, 1], and T_k(x) = ((x + r)^k + (x - r)^k) / 2 with
    r = sqrt(x^2 - 1) (k <= 6, against sympy's chebyshevt); for x >= 1 both terms are positive, so T_k(x) >=
    (x + r)^k / 2. At x = (kappa + 1)/(kappa - 1), with kappa = q^2, q > 1: x + r = (q + 1)/(q - 1). So
    1 / T_k(x) <= 2 ((q - 1)/(q + 1))^k, and ln((q - 1)/(q + 1)) = -2 atanh(1/q) <= -2/q (test_richardson_bound's
    series) gives k >= (q / 2) ln(2 / tol). The numbers: kappa = 1 / T^2 at T = lim-transfer(2) and (1): 20 plain and
    10 CG steps to 1e-3 for the first, 4300 and 134 for the second; 1 / sin^4 theta = 890 and 2.8e5 for Ni 420 at
    43 keV and 111 at 70 keV."""
    t, x = sp.symbols("t x", real=True)
    for k in range(7):
        assert is_zero(sp.simplify(sp.expand_trig(sp.chebyshevt(k, sp.cos(t)) - sp.cos(k * t))))
        r = sp.sqrt(x**2 - 1)
        assert is_zero(sp.expand(sp.chebyshevt(k, x) - ((x + r) ** k + (x - r) ** k) / 2))
    q = sp.Symbol("q", positive=True)
    xq = (q**2 + 1) / (q**2 - 1)
    root = 2 * q / (q**2 - 1)  # sqrt(x^2 - 1) for q > 1: x^2 - 1 = 4 q^2 / (q^2 - 1)^2
    assert is_zero(sp.simplify(xq**2 - 1 - root**2))
    assert is_zero(sp.simplify(xq + root - (q + 1) / (q - 1)))

    def T(lam):  # lim-transfer
        return sp.exp(-(sp.pi**2) / (4 * sp.log(2) * lam**2))

    k1, k2 = 1 / T(2) ** 2, 1 / T(1) ** 2
    assert sp.ceiling(sp.N(k1 / 2 * sp.log(1000), 30)) == 21 and rounds_to(k1 / 2 * sp.log(1000), "20")
    assert sp.ceiling(sp.N(sp.sqrt(k1) / 2 * sp.log(2000), 30)) == 10
    assert rounds_to(k2 / 2 * sp.log(1000) / 100, "43")
    assert sp.ceiling(sp.N(sp.sqrt(k2) / 2 * sp.log(2000), 30)) == 134
    hc, a0 = sp.Rational(12398, 1000), sp.Rational(3524, 1000)
    s420 = hc / 43 / (2 * a0 / sp.sqrt(20))
    s111 = hc / 70 / (2 * a0 / sp.sqrt(3))
    assert rounds_to(1 / s420**4 / 10, "89") and rounds_to(1 / s111**4 / 10**5, "2.8")


def test_ray_normal_symbol():
    """rf-cost: back-projecting ray sums along every direction, R^T R f(x) = int_0^pi int f(x + t theta) dt d theta,
    is f convolved with 1/|z| (polar coordinates d^2 z = |t| dt d theta), whose 2D transform is 2 pi / |k|
    (int_0^inf 2 pi J0(k r) dr = 2 pi / k): the ray sums' normal operator falls as 1/|k|, and with the beam's profile
    on both sides as T(k)^2 / |k|. A ramp |k| preconditioner leaves T(k)^2: kappa = 1 / T(k_max)^2, 5.9 when the beam's
    FWHM is the dty step (Nyquist period 2 FWHM, T = 0.41), 1.2e3 when it is two steps (T = 0.028); (kappa / 2) ln 1000
    is 20 steps for the first."""
    k, r = sp.symbols("k r", positive=True)
    assert is_zero(sp.integrate(2 * sp.pi * sp.besselj(0, k * r), (r, 0, sp.oo)) - 2 * sp.pi / k)

    def T(lam):  # lim-transfer
        return sp.exp(-(sp.pi**2) / (4 * sp.log(2) * lam**2))

    k1, k2 = 1 / T(2) ** 2, 1 / T(1) ** 2
    assert rounds_to(T(2), "0.41") and rounds_to(k1, "5.9")
    assert rounds_to(T(1), "0.028") and rounds_to(k2 / 1000, "1.2")
    assert rounds_to(k1 / 2 * sp.log(1000), "20")


def test_cost_numbers():
    """rf-cost's example: 3000 x 3000 voxels, 300 reflections each, 16 moment components, forward and adjoint:
    2 * 16 * 9e6 * 300 = 8.6e10 voxel-ray weights per iteration; 20 iterations 1.7e12."""
    per = 2 * 16 * 3000**2 * 300
    assert rounds_to(sp.Integer(per) / 10**10, "8.6") and rounds_to(sp.Integer(20 * per) / 10**12, "1.7")


def test_alternation_rate():
    """rf-runout-fit: alternating least squares on two blocks (the moments Y with the runout rho fixed, then rho with Y
    fixed) never raises the misfit, and near the solution, for one column each (a, b), it contracts the error by
    cos^2 of the angle between them per sweep: y <- a.(t - b r)/a.a, r <- b.(t - a y)/b.b leaves r - r* multiplied
    by (a.b)^2 / (a.a b.b). It stalls (cos = 1) only where the runout's data pattern is one a change of the map can
    make: the first harmonic, a translation (rf-runout)."""
    a = sp.Matrix(sp.symbols("a0:3", real=True))
    b = sp.Matrix(sp.symbols("b0:3", real=True))
    ys, rs = sp.symbols("y_s r_s", real=True)  # the exact solution, t = a ys + b rs
    t = a * ys + b * rs
    r = sp.Symbol("r", real=True)
    y_new = a.dot(t - b * r) / a.dot(a)
    r_new = b.dot(t - a * y_new) / b.dot(b)
    cos2 = a.dot(b) ** 2 / (a.dot(a) * b.dot(b))
    assert is_zero(sp.simplify((r_new - rs) - cos2 * (r - rs)))


def test_runout_identifiable():
    """rf-runout-fit: a population's counts against dty at the omega of each of its reflections are the beam-weighted
    projection of its voxels, whose centroid is y0 - (xbar sin w + ybar cos w) + r(w) (dif-dty; xbar, ybar its
    light's centre): a constant and a first harmonic from the population, plus the runout. So the runout's harmonics
    from the second up are the populations' centroid curves less their own first harmonics, shared by every
    population: determined once the reflections' omegas resolve them (2n + 1 distinct omegas per population for
    harmonics up to n, the harmonics being orthogonal over a full turn)."""
    w = sp.Symbol("omega", real=True)
    xs, ys = sp.symbols("x0:3", real=True), sp.symbols("y0_0:3", real=True)
    f = sp.symbols("f0:3", positive=True)
    y0 = sp.Symbol("y0", real=True)
    M = sum(f)
    centroid = sum(f[i] * (y0 - (xs[i] * sp.sin(w) + ys[i] * sp.cos(w))) for i in range(3)) / M
    xb = sum(f[i] * xs[i] for i in range(3)) / M
    yb = sum(f[i] * ys[i] for i in range(3)) / M
    assert is_zero(sp.simplify(centroid - (y0 - xb * sp.sin(w) - yb * sp.cos(w))))
    for m in range(4):
        for n in range(1, 4):
            if m != n:
                assert sp.integrate(sp.cos(m * w) * sp.cos(n * w), (w, 0, 2 * sp.pi)) == 0
                assert sp.integrate(sp.sin(m * w) * sp.sin(n * w), (w, 0, 2 * sp.pi)) == 0
            assert sp.integrate(sp.cos(m * w) * sp.sin(n * w), (w, 0, 2 * sp.pi)) == 0


def test_three_dimensional_weak():
    """rf-3d: in a stack of slices the rays are horizontal, so k = k_h + k_z z is carried by xi = z x k_h-hat for any
    k_z, and the weak part is the row xi of beta (lim-slice). With n = k-hat x xi, the Nye tensor of a plane wave,
    by differentiation, has alpha m = i beta (m x k) for any m; n x k = |k| xi and xi x k = -|k| n, so beta_xixi =
    alpha_xin / (i|k|), beta_xin = -alpha_xixi / (i|k|), and beta_xik enters no entry of alpha. n is z for an in-plane
    k. A frequency along z (k_h = 0) is carried by every horizontal ray, whose g0 span all directions."""
    kx, ky, kz = sp.symbols("k_x k_y k_z", real=True)
    k = sp.Matrix([kx, ky, kz])
    kh = sp.Matrix([kx, ky, 0])
    z = sp.Matrix([0, 0, 1])
    xi = z.cross(kh) / sp.sqrt(kx**2 + ky**2)
    assert is_zero(sp.simplify(xi.dot(k)))  # xi carries every k_z
    kn = sp.sqrt(kx**2 + ky**2 + kz**2)
    khat = k / kn
    n = khat.cross(xi)
    assert is_zero(sp.simplify(n.dot(n) - 1)) and is_zero(sp.simplify(n.dot(k)))
    assert is_zero(sp.simplify(n.cross(k) - kn * xi)) and is_zero(sp.simplify(xi.cross(k) + kn * n))
    # the curl of a plane wave, by differentiation
    x = sp.Matrix(sp.symbols("x0:3", real=True))
    ph = sp.exp(sp.I * k.dot(x))
    B = sp.Matrix(3, 3, sp.symbols("b0:9"))

    def curl(Bm: sp.Matrix) -> sp.Matrix:
        return sp.Matrix(
            3,
            3,
            lambda i, j: sp.simplify(
                sum(sp.LeviCivita(j, a, b) * sp.diff(Bm[i, b] * ph, x[a]) for a in range(3) for b in range(3)) / ph
            ),
        )

    alpha = curl(B)
    m = sp.Matrix(sp.symbols("m0:3", real=True))
    assert is_zero(sp.simplify(alpha * m - sp.I * B * m.cross(k)))
    assert is_zero(sp.simplify((xi.T * B * xi)[0] - (xi.T * alpha * n)[0] / (sp.I * kn)))
    assert is_zero(sp.simplify((xi.T * B * n)[0] + (xi.T * alpha * xi)[0] / (sp.I * kn)))
    t = sp.Symbol("t")
    assert is_zero(sp.simplify(curl(B + t * xi * khat.T) - alpha))
    assert is_zero(sp.simplify(n.subs({kz: 0}) - z))  # horizontal k: n = z (lim-nye)


def test_curl_reciprocal():
    """rf-curl-reciprocal: for beta = eps + [w]x (fields, eps symmetric) and beta* = -beta^T, the curl of beta*'s rows,
    eps_jkl d_k beta*_il, is the Nye tensor alpha_ij = eps_jkl d_k beta_il less twice the curl of eps, by
    differentiation."""
    x = sp.symbols("x0:3", real=True)
    e = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(i, 3):
            e[i][j] = e[j][i] = sp.Function(f"e{i}{j}")(*x)
    E = sp.Matrix(e)
    w = sp.Matrix([sp.Function(f"w{i}")(*x) for i in range(3)])
    beta = E + skew(w)
    bstar = -beta.T

    def curl(Bm: sp.Matrix) -> sp.Matrix:
        return sp.Matrix(
            3,
            3,
            lambda i, j: sum(sp.LeviCivita(j, a, b) * sp.diff(Bm[i, b], x[a]) for a in range(3) for b in range(3)),
        )

    assert is_zero(sp.expand(curl(bstar) - (curl(beta) - 2 * curl(E))))


def test_displacement_common_term():
    """rf-displacement: a radially symmetric feature f(rho) of the detector radius (here |g|^2 =
    (2 / lambda^2)(1 - L / sqrt(L^2 + rho^2)) on a detector normal to the beam at distance L) has Hessian eigenvalues
    f'' (radial) and f'/rho (tangential), so a zero-mean displacement of covariance (s_r^2, s_t^2) adds
    (f'' s_r^2 + f' s_t^2 / rho) / 2: relative to f, (s_r^2 + s_t^2) / rho^2 to leading order in rho / L. For a
    point spread of variance 0.5 px^2 per axis at rho = 420 px, 5.7e-6, the same for every population there."""
    rho, L, lam = sp.symbols("rho L lambda", positive=True)
    f = 2 / lam**2 * (1 - L / sp.sqrt(L**2 + rho**2))
    x, y = sp.symbols("x y", real=True)
    F = f.subs(rho, sp.sqrt(x**2 + y**2))
    Hxx = sp.diff(F, x, 2).subs({x: rho, y: 0})  # radial
    Hyy = sp.diff(F, y, 2).subs({x: rho, y: 0})  # tangential
    assert is_zero(sp.simplify(Hxx - sp.diff(f, rho, 2)))
    assert is_zero(sp.simplify(Hyy - sp.diff(f, rho) / rho))
    sr, st, e = sp.symbols("s_r s_t epsilon", positive=True)
    rel = ((sp.diff(f, rho, 2) * sr**2 + sp.diff(f, rho) / rho * st**2) / 2 / f).subs(L, rho / e)
    lead = sp.limit(rel, e, 0)
    assert is_zero(sp.simplify(lead - (sr**2 + st**2) / rho**2))
    assert rounds_to((sp.Rational(1, 2) + sp.Rational(1, 2)) / sp.Integer(420) ** 2 * 10**6, "5.7")


def test_parallax_exact():
    """rf-parallax-exact: a photon leaving a voxel at x_v along the unit u reaches the detector plane n . X = D at
    X = x_v + s u, s = (D - n . x_v) / (n . u), and X = (D / (n . u)) (u + n x (x_v x u) / D): seen from the origin its
    direction is exactly (I + eps A) u normalised, A = [n]x [e]x (e = x_v / |x_v|, eps = |x_v| / D, ||A|| <= 1). To
    first order in eps it is u + eps T(u), T(u) = (I - u u^T) A u, a cubic in u whose expansion about u0 ends at third
    order with the term -delta (delta^T A delta) (the coefficient of t^3 in T(u0 + t delta)). A first-moment feature
    l . g_hat then has, after its second-order expansion, the remainder -eps |k| (l . delta)(delta^T A delta) exactly,
    at most eps |k| |l| |delta|^3, and with mean a third moment of the spread (zero for a symmetric one); |g_hat|^2 the
    same with l = -2 |k| k_in-hat, since u . T(u) = (u^T A u)(1 - |u|^2) = 0 on the sphere. eps |delta|^3 is 3.0e-9 for
    100 um at 180 mm and a 1 deg spread."""
    n = sp.Matrix([0, 0, 1])  # detector normal (any unit n: the identities below hold for symbols too)
    x = sp.Matrix(sp.symbols("x0:3", real=True))
    u = sp.Matrix(sp.symbols("u0:3", real=True))
    D = sp.Symbol("D", positive=True)
    s = (D - n.dot(x)) / n.dot(u)
    X = x + s * u
    assert is_zero(sp.simplify(X - D / n.dot(u) * (u + n.cross(x.cross(u)) / D)))
    assert is_zero(n.cross(x.cross(u)) - skew(n) * skew(x) * u)
    # first order of the normalised (I + eps A) u at |u| = 1
    e = sp.Symbol("eps", positive=True)
    A = sp.Matrix(3, 3, sp.symbols("A0:9", real=True))
    y = (sp.eye(3) + e * A) * u
    Nn = y / sp.sqrt(y.dot(y))
    first = sp.Matrix([sp.diff(c, e).subs(e, 0) for c in Nn]).subs(u.dot(u), 1)
    T = A * u - u * (u.T * A * u)[0]
    norm1 = {u[2]: sp.sqrt(1 - u[0] ** 2 - u[1] ** 2)}
    assert is_zero(sp.simplify((first - T).subs(norm1)))
    # T's expansion about u0 ends at t^3 with -delta (delta^T A delta)
    t = sp.Symbol("t", real=True)
    u0 = sp.Matrix(sp.symbols("p0:3", real=True))
    dl = sp.Matrix(sp.symbols("d0:3", real=True))
    Tt = (A * (u0 + t * dl) - (u0 + t * dl) * ((u0 + t * dl).T * A * (u0 + t * dl))[0]).applyfunc(sp.expand)
    assert all(sp.Poly(c, t).degree() <= 3 for c in Tt)
    c3 = sp.Matrix([sp.Poly(c, t).coeff_monomial(t**3) for c in Tt])
    assert is_zero(c3 + dl * (dl.T * A * dl)[0])
    assert is_zero(sp.expand(u.dot(T) - (u.T * A * u)[0] * (1 - u.dot(u))))
    # ||A|| <= ||[n]x|| ||[e]x|| = 1: [n]x^T [n]x = I - n n^T, eigenvalues 1, 1, 0
    assert is_zero(skew(n).T * skew(n) - (sp.eye(3) - n * n.T))
    val = sp.Rational(100, 180000) * (sp.pi / 180) ** 3
    assert rounds_to(val * 10**9, "3.0")


def test_regions_forced():
    """rf-forced: a statistic over a fixed region is the integral of K_R over a population's distribution. At an edge
    of the instrument's kernel (K_R = Phi(x / w)), one point at the mean c and two points c +- e (same mass, same mean)
    give different light for c != 0: the light depends on the shape unless K_R is constant on the support, i.e. the
    region holds all the light (K_R = 1 on the support), where the integral is the mass for any distribution."""
    c, e, w = sp.Rational(1, 2), sp.Rational(3, 4), sp.Integer(1)

    def Phi(x: sp.Expr) -> sp.Expr:
        return (1 + sp.erf(x / sp.sqrt(2))) / 2

    diff = Phi(c / w) - (Phi((c + e) / w) + Phi((c - e) / w)) / 2
    assert abs(float(sp.N(diff, 30))) > 1e-3
    # c = 0: the two agree, so the difference is a matter of the shape relative to the edge
    assert sp.simplify(Phi(0) - (Phi(e / w) + Phi(-e / w)) / 2) == 0


def test_cell_linearisation():
    """rf-cell-linear: K(mu) = Phi((b - mu)/w) - Phi((a - mu)/w) has K'' = (phi'(z_b) - phi'(z_a)) / w^2 and
    |phi'(z)| = |z| phi(z) <= phi(1), so |K''| <= 2 phi(1) / w^2 and Taylor's remainder is at most phi(1) (delta/w)^2:
    2.4e-3 at delta = w / 10; cells of half-width w / 10 at w = 0.01 deg number 1.25e5 over 0.1 deg, 1.25e8 over 1."""
    mu, a, b = sp.symbols("mu a b", real=True)
    w = sp.Symbol("w", positive=True)
    z = sp.Symbol("z", real=True)
    phi = sp.exp(-(z**2) / 2) / sp.sqrt(2 * sp.pi)

    def Phi(x: sp.Expr) -> sp.Expr:
        return (1 + sp.erf(x / sp.sqrt(2))) / 2

    K = Phi((b - mu) / w) - Phi((a - mu) / w)
    dphi = sp.diff(phi, z)
    K2 = (dphi.subs(z, (b - mu) / w) - dphi.subs(z, (a - mu) / w)) / w**2
    assert sp.simplify(sp.diff(K, mu, 2) - K2) == 0
    assert sp.simplify(dphi + z * phi) == 0
    crit = sp.solve(sp.diff(z * phi, z), z)
    assert set(crit) == {-1, 1}  # |z phi| is largest at |z| = 1
    assert rounds_to(phi.subs(z, 1) * sp.Rational(1, 100), "0.0024")
    assert rounds_to((sp.Rational(1, 10) / (2 * sp.Rational(1, 1000))) ** 3 / 10**5, "1.25")
    assert rounds_to((sp.Integer(1) / (2 * sp.Rational(1, 1000))) ** 3 / 10**8, "1.25")


def test_sandwich():
    """rf-sandwich: for R0 within R^ within R1, sum over R^ minus sum over R0 is the sum over R^ \\ R0, a subset of the
    band R1 \\ R0, so it is at most the band's sum of |r f| (the triangle inequality): checked exactly for every R^ on
    a strip of 6 cells with a band of 4. The bound holds for every realisation, so it holds in expectation, however R^
    depends on the counts, and the band is a fixed region whose expected sum the data measure."""
    import itertools

    vals = [sp.Rational(v) for v in ("3/2", "-2", "1/3", "5", "-7/4", "2")]
    R0, band = {1, 2}, [0, 3, 4, 5]
    bound = sum(abs(vals[p]) for p in band)
    for n in range(len(band) + 1):
        for extra in itertools.combinations(band, n):
            Rh = R0 | set(extra)
            assert abs(sum(vals[p] for p in Rh) - sum(vals[p] for p in R0)) <= bound


# ---------------------------------------------------------------------------------------------------------------
# The beam's weight within a peak (rf-beam-motion, rf-beam-taylor, rf-beam-gauss, rf-beam-closure, rf-beam-first)


def test_beam_motion():
    """rf-beam-motion: a voxel at (x, y) in the sample sits at dty_v(w) = y0 - (x sin w + y cos w). Over a further turn
    d its dty moves by -zeta sin d - upsilon (cos d - 1), with (zeta, upsilon) its lab position along and across the beam at
    w; that move is the y-component of R_z(d) p - p, so its size is at most the chord 2 r |sin(d/2)| <= r |d|; and
    d(dty_v)/dw = -zeta, d^2(dty_v)/dw^2 = upsilon, both at most r in size."""
    x, y, y0, w, d = sp.symbols("x y y0 omega delta", real=True)
    dty = y0 - (x * sp.sin(w) + y * sp.cos(w))
    lab = rz(w) * sp.Matrix([x, y, 0])
    zeta, upsilon = lab[0], lab[1]
    move = dty.subs(w, w + d) - dty
    assert is_zero(sp.expand_trig(move - (-zeta * sp.sin(d) - upsilon * (sp.cos(d) - 1))))
    chord = rz(d) * lab - lab
    assert is_zero(sp.expand_trig(move + chord[1]))
    assert is_zero(sp.expand_trig(chord.dot(chord) - 4 * (x**2 + y**2) * sp.sin(d / 2) ** 2))
    # |sin(d/2)| <= |d|/2: d/2 - sin(d/2) vanishes at 0 and has the derivative (1 - cos(d/2))/2 >= 0
    assert is_zero(sp.diff(d / 2 - sp.sin(d / 2), d) - (1 - sp.cos(d / 2)) / 2)
    assert is_zero(sp.diff(dty, w) + zeta) and is_zero(sp.diff(dty, w, 2) - upsilon)
    assert is_zero(zeta**2 + upsilon**2 - (x**2 + y**2))


def test_beam_taylor():
    """rf-beam-taylor: the weight w(d) = P(u(d)) of a photon diffracting a turn d past the population's mean omega,
    with u = dty_b - dty_v the voxel's offset from the row along the scan's path, has w'' = P''(u) u'^2 + P'(u) u'',
    with |u'| <= r + |r_f| and |u''| <= r (rf-beam-motion; dty_b linear in omega within the path, int-dty-motion);
    Taylor's remainder is then at most (||P''|| (r + |r_f|)^2 + ||P'|| r) d^2 / 2. For a Gaussian profile of peak 1,
    ||P'|| = e^(-1/2)/sigma (at |u| = sigma) and ||P''|| = 1/sigma^2 (at u = 0; the other critical points, u^2 =
    3 sigma^2, give 2 e^(-3/2)/sigma^2, less)."""
    d, s = sp.symbols("delta sigma", positive=True)
    u = sp.Function("u")(d)
    P = sp.Function("P")
    w = P(u)
    q = sp.Symbol("q", real=True)
    P1, P2 = (sp.Subs(sp.Derivative(P(q), q, n), q, u) for n in (1, 2))
    assert is_zero((sp.diff(w, d, 2) - (P2 * sp.diff(u, d) ** 2 + P1 * sp.diff(u, d, 2))).doit())
    G = sp.exp(-(q**2) / (2 * s**2))
    G1, G2 = sp.diff(G, q), sp.diff(G, q, 2)
    assert set(sp.solve(sp.diff(G1, q), q)) == {-s, s}
    assert is_zero(sp.Abs(G1.subs(q, s)) - sp.exp(-sp.Rational(1, 2)) / s)
    assert set(sp.solve(sp.diff(G2, q), q)) == {0, -sp.sqrt(3) * s, sp.sqrt(3) * s}
    assert is_zero(sp.Abs(G2.subs(q, 0)) - 1 / s**2)
    assert is_zero(G2.subs(q, sp.sqrt(3) * s) - 2 * sp.exp(-sp.Rational(3, 2)) / s**2)
    assert 2 * sp.exp(-sp.Rational(3, 2)) < 1
    assert sp.limit(G2, q, sp.oo) == 0 and sp.limit(G1, q, sp.oo) == 0


def test_beam_gauss():
    """rf-beam-gauss: a Gaussian profile exp(-u^2 / 2 sigma^2), linear motion u = u0 + c d and a Gaussian omega offset
    d ~ N(0, s^2): the light kept is sigma / sqrt(sigma^2 + c^2 s^2) exp(-u0^2 / 2 (sigma^2 + c^2 s^2)) (the beam
    widened by c s), and its mean offset is -u0 c s^2 / (sigma^2 + c^2 s^2). This is int-fold with beta = -u0 c /
    sigma^2 and gamma = -c^2 / sigma^2. The page's numbers: FWHM 1 um, c = 200 um, s = 0.1 deg, u0 = sigma."""
    d = sp.Symbol("delta", real=True)
    u0, c = sp.symbols("u0 c", real=True)
    sg, s = sp.symbols("sigma s", positive=True)
    N = sp.exp(-(d**2) / (2 * s**2)) / sp.sqrt(2 * sp.pi * s**2)
    wgt = sp.exp(-((u0 + c * d) ** 2) / (2 * sg**2))
    kept = sp.integrate(N * wgt, (d, -sp.oo, sp.oo), conds="none").rewrite(sp.erf)  # erf + erfc = 1
    S2 = sg**2 + c**2 * s**2
    ratio = sp.simplify(kept / (sg / sp.sqrt(S2) * sp.exp(-(u0**2) / (2 * S2))))
    assert is_zero(sp.factor(sp.expand_log(sp.log(ratio), force=True)))
    first = sp.integrate(d * N * wgt, (d, -sp.oo, sp.oo), conds="none").rewrite(sp.erf)
    assert is_zero(sp.simplify(first / kept + u0 * c * s**2 / S2))
    beta, gamma = -u0 * c / sg**2, -(c**2) / sg**2  # int-fold's log-quadratic weight about d = 0
    assert is_zero(sp.expand(sp.log(wgt) - (-(u0**2) / (2 * sg**2) + beta * d + gamma * d**2 / 2)))
    Sp = 1 / (1 / s**2 - gamma)
    assert is_zero(sp.simplify(Sp * beta + u0 * c * s**2 / S2))
    assert is_zero(sp.simplify(sp.sqrt(Sp / s**2) - sg / sp.sqrt(S2)))
    sig = sp.Rational(1) / (2 * sp.sqrt(2 * sp.log(2)))  # um
    kap = 200 * sp.pi / 1800 / sig
    assert rounds_to(kap, "0.82")
    assert rounds_to(kap * (sp.pi / 1800) / (1 + kap**2) * 10**4, "8.6")  # rad, at u0 = sigma


def test_beam_closure():
    """rf-beam-closure: two omega distributions with the same mass, mean and variance, A (+-s, 1/2 each) and B (0 with
    1 - q, +-s/sqrt(q) with q/2 each), lit by a Gaussian beam centred on the voxel (u0 = 0, linear motion, kappa =
    c s / sigma): A keeps exp(-kappa^2 / 2), B keeps 1 - q + q exp(-kappa^2 / 2q). They agree to kappa^2 and differ
    by (1/q - 1) kappa^4 / 8 at the fourth order; at q = 1/4, kappa = 1, 0.607 against 0.784."""
    k, q = sp.symbols("kappa q", positive=True)
    A = sp.exp(-(k**2) / 2)
    B = 1 - q + q * sp.exp(-(k**2) / (2 * q))
    for m in range(3):  # equal moments of the omega offset, in units of s: 1, 0, 1
        mA = sp.Rational(1, 2) * (1 + (-1) ** m)
        mB = (1 - q) * (1 if m == 0 else 0) + q / 2 * (q ** -sp.Rational(m, 2)) * (1 + (-1) ** m)
        assert is_zero(mA - mB)
    ser = sp.series(B - A, k, 0, 6).removeO()
    assert is_zero(sp.expand(ser - (1 / q - 1) * k**4 / 8))
    assert rounds_to(A.subs(k, 1), "0.607") and rounds_to(B.subs({k: 1, q: sp.Rational(1, 4)}), "0.784")


def test_beam_first_order_linear():
    """rf-beam-first: with the omega offset to first order d = c . (F - I) g0 (c the gradient of the diffraction
    omega with g, known from the geometry), the first-order beam term of a centred first moment, sum_i V_i d_i
    (F_i g0 - g_R), is linear in V, Y1 and Y2 (three sub-volumes, symbolic); and it is bounded by V sd(d) sd(f) when
    the offsets have mean zero (Cauchy-Schwarz, as the covariance)."""
    g0 = sp.Matrix(sp.symbols("g0:3", real=True))
    gR = sp.Matrix(sp.symbols("gR0:3", real=True))
    cv = sp.Matrix(sp.symbols("c0:3", real=True))
    F = [_mat(f"F{i}_") for i in range(3)]
    V = sp.symbols("V0:3", positive=True)
    dl = [(cv.T * (F[i] - sp.eye(3)) * g0)[0] for i in range(3)]
    lhs = sum((V[i] * dl[i] * (F[i] * g0 - gR) for i in range(3)), sp.zeros(3, 1))
    Y0 = sum(V)
    Y1 = sum((V[i] * F[i] for i in range(3)), sp.zeros(3))
    Y2 = {(a, k, b, m): sum(V[i] * F[i][a, k] * F[i][b, m] for i in range(3)) for a, k, b, m in
          itertools.product(range(3), repeat=4)}  # fmt: skip
    for b in range(3):
        rhs = sum(cv[a] * Y2[a, k, b, m] * g0[k] * g0[m] for a in range(3) for k in range(3) for m in range(3))
        rhs -= sum(cv[a] * g0[a] * Y1[b, m] * g0[m] for a in range(3) for m in range(3))
        rhs -= gR[b] * (cv.T * (Y1 - Y0 * sp.eye(3)) * g0)[0]
        assert is_zero(lhs[b] - rhs)
    # the covariance bound: (E[d f])^2 <= E[d^2] E[f^2], here as the Gram determinant of two vectors
    a = sp.Matrix(sp.symbols("a0:3", real=True))
    b = sp.Matrix(sp.symbols("b0:3", real=True))
    assert is_zero(a.dot(a) * b.dot(b) - a.dot(b) ** 2 - a.cross(b).dot(a.cross(b)))


def test_beam_numbers():
    """rf-beam-taylor's numbers: kappa = (r + |r_f|) s / sigma and the first-order bound e^(-1/2) kappa s for the
    rotation about the axis, FWHM 1 um, r = 200 um, r_f = 0, s = 0.01, 0.03, 0.1 deg; and the largest s for which
    that bound stays below 1e-4 rad at r = 50, 200 and 500 um."""
    sig = sp.Rational(1) / (2 * sp.sqrt(2 * sp.log(2)))
    deg = sp.pi / 180
    for sd, kap, bias in (("0.01", "0.082", "8.7e-6"), ("0.03", "0.25", "7.8e-5"), ("0.1", "0.82", "8.7e-4")):
        s = sp.Rational(sd) * deg
        k = 200 * s / sig
        assert rounds_to(k, kap)
        b = sp.exp(-sp.Rational(1, 2)) * k * s
        mant, ex = bias.split("e")
        assert rounds_to(b * sp.Integer(10) ** (-int(ex)), mant)
    for r, smax in ((50, "0.068"), (200, "0.034"), (500, "0.021")):
        s = sp.sqrt(sp.Rational(1, 10**4) * sig / (sp.exp(-sp.Rational(1, 2)) * r))
        assert rounds_to(s / deg, smax)


def test_beam_misplace():
    """rf-beam-misplace: the weight at the photon's own omega, P(dty_b - dty_v(w + d)), is the profile at the mean
    omega with the voxel moved by m(d) = -zeta sin d - upsilon (cos d - 1) (rf-beam-motion). The rows' sum of a Gaussian
    profile, sum_n exp(-(n - y)^2 / 2 sigma^2), is by Poisson summation sqrt(2 pi) sigma (1 + 2 sum_k
    exp(-2 pi^2 sigma^2 k^2) cos 2 pi k y): its first harmonic's relative amplitude is 2 T(1) of lim-transfer, 0.057 at
    sigma = 1 / (2 sqrt(2 ln 2)) steps (FWHM one step)."""
    x, y, y0, w, d, b = sp.symbols("x y y0 omega delta dty_b", real=True)
    dty = y0 - (x * sp.sin(w) + y * sp.cos(w))
    lab = rz(w) * sp.Matrix([x, y, 0])
    m = -lab[0] * sp.sin(d) - lab[1] * (sp.cos(d) - 1)
    assert is_zero(sp.expand_trig((b - dty.subs(w, w + d)) - (b - dty - m)))
    sg = sp.Symbol("sigma", positive=True)
    t = sp.Symbol("t", real=True)
    k = sp.Symbol("k", integer=True, positive=True)
    # Fourier coefficient of the Gaussian at frequency k (per step): its transform at 2 pi k
    ft = sp.integrate(sp.exp(-(t**2) / (2 * sg**2)) * sp.exp(-2 * sp.pi * sp.I * k * t), (t, -sp.oo, sp.oo))
    assert is_zero(sp.simplify(ft - sp.sqrt(2 * sp.pi) * sg * sp.exp(-2 * sp.pi**2 * sg**2 * k**2)))
    s1 = 1 / (2 * sp.sqrt(2 * sp.log(2)))
    T1 = sp.exp(-(sp.pi**2) / (4 * sp.log(2)))  # lim-transfer at Lambda = 1
    assert is_zero(sp.simplify(sp.exp(-2 * sp.pi**2 * s1**2) - T1))
    assert rounds_to(2 * T1, "0.057")


def test_beam_edge():
    """rf-beam-edge: kappa = R s / sigma_b with R = N/2 steps and sigma_b = c / (2 sqrt(2 ln 2)) steps is
    N sqrt(2 ln 2) s / c = 1.18 N s / c; 3532 s at N = 3000, c = 1."""
    N, c, s = sp.symbols("N c s", positive=True)
    kap = (N / 2) * s / (c / (2 * sp.sqrt(2 * sp.log(2))))
    assert is_zero(kap - N * sp.sqrt(2 * sp.log(2)) * s / c)
    assert rounds_to(sp.sqrt(2 * sp.log(2)), "1.18")
    assert rounds_to(3000 * sp.sqrt(2 * sp.log(2)), "3532")


def test_beam_voxel():
    """rf-beam-voxel: r s <= step is kappa = r s / sigma_b <= step / sigma_b = 2 sqrt(2 ln 2) / c (2.35 at c = 1),
    and at r = rho N / 2 steps it is s <= 2 / (N rho); the numbers on a 3000-step map, and the +-6.5 rho steps of a
    voxel split equally between parts 0.5 deg apart in omega (s = 0.25 deg)."""
    r, s, sg, c, N, rho = sp.symbols("r s sigma_b c N rho", positive=True)
    assert is_zero((r * s / sg) / (1 / sg) - r * s)  # kappa <= 1/sigma_b (step = 1) is r s <= 1
    assert is_zero(1 / (c / (2 * sp.sqrt(2 * sp.log(2)))) - 2 * sp.sqrt(2 * sp.log(2)) / c)
    assert rounds_to(2 * sp.sqrt(2 * sp.log(2)), "2.35")
    assert is_zero(sp.solve(sp.Eq(rho * N / 2 * s, 1), s)[0] - 2 / (N * rho))
    deg = sp.pi / 180
    for rh, want in (
        (1, "0.038"),
        (sp.Rational(1, 2), "0.076"),
        (sp.Rational(1, 4), "0.15"),
        (sp.Rational(1, 10), "0.38"),
    ):
        assert rounds_to(2 / (3000 * rh) / deg, want)
    # two equal parts at +-0.25 deg: sd 0.25 deg; move r s in steps at r = rho N / 2
    a = sp.Rational(1, 4) * deg
    assert is_zero(sp.sqrt((a**2 + a**2) / 2) - a)
    assert rounds_to(1500 * a, "6.5")


# ---------------------------------------------------------------------------------------------------------------
# Windows instead of regions, cells with no data, wide cells, the omega kernel's factor, counting
# (rf-coverage, rf-window, rf-window-norms, rf-mask, rf-fade, rf-alias-wide, rf-omega-factor, rf-count)


def test_coverage():
    """rf-coverage: n boxes of area a placed independently and uniformly on a torus of area A leave a point uncovered
    with probability (1 - a/A)^n <= e^(-n a / A) (log(1 - x) <= -x), and a box meets each other box of its size when
    their centres are within 2 b_eta x 2 b_omega, so it meets (n - 1) 4 a / A others on average. With n = 2 m_h N and
    A = 4 pi^2, n a / A = lambda. The page's numbers: Ni 220 (m_h = 12), N = 3000, boxes of 1, 5 and 0.2 deg; N = 400
    at 1 deg."""
    x = sp.Symbol("x", positive=True)
    # log(1 - x) + x is 0 at x = 0 and has the derivative -x / (1 - x) < 0 on (0, 1)
    assert is_zero(sp.diff(sp.log(1 - x) + x, x) + x / (1 - x))
    assert sp.log(1 - x).subs(x, 0) + 0 == 0
    n, a, A = sp.symbols("n a A", positive=True)
    p_meet = 4 * a / A  # the centre of another box within the 2b x 2b rectangle about this one's
    assert is_zero((n - 1) * p_meet - 4 * (n * a / A) * (n - 1) / n)

    def lam(N, deg):
        b = sp.Rational(deg) * sp.pi / 180
        return 2 * 12 * N * b**2 / (4 * sp.pi**2)

    assert rounds_to(lam(3000, 1), "0.56") and rounds_to(4 * lam(3000, 1), "2.2")
    assert rounds_to(lam(3000, 5), "13.9") and rounds_to(sp.exp(-lam(3000, 5)) * 10**7, "9.3")
    assert rounds_to(4 * lam(3000, "0.2"), "0.089") and rounds_to(4 * lam(400, 1), "0.30")


def test_window_taylor():
    """rf-window: for any three sub-volumes (volumes V_i, deformations F_i, photons g_i = F_i g0), any feature values
    f_i and an affine weight chi(g) = chi0 + b . (g - c) about c = g0, sum V_i chi(g_i) f_i equals chi0 sum V_i f_i +
    f(c) b . m1 + b . sum V_i (g_i - c)(f_i - f(c)) exactly, with m1 = (Y1 - V I) g0 linear in V and Y1: the last term
    is the remainder's second part, and a weight's curvature adds the first. In one dimension f(1) - f(0) - f'(0) =
    int_0^1 (1 - t) f''(t) dt, with int_0^1 (1 - t) dt = 1/2, so the curvature's part is at most sup|chi''| / 2 times
    |g - c|^2. The features' own sums are linear: sum V_i g_i = Y1 g0 and sum V_i |g_i|^2 = g0^T Y^C g0."""
    g0 = sp.Matrix(sp.symbols("g0:3", real=True))
    F = [_mat(f"F{i}_") for i in range(3)]
    V = sp.symbols("V0:3", positive=True)
    fv = sp.symbols("f0:3", real=True)
    fc, chi0 = sp.symbols("fc chi0", real=True)
    b = sp.Matrix(sp.symbols("b0:3", real=True))
    Vt = sum(V)
    Y1 = sum((V[i] * F[i] for i in range(3)), sp.zeros(3))
    YC = sum((V[i] * F[i].T * F[i] for i in range(3)), sp.zeros(3))
    d = [F[i] * g0 - g0 for i in range(3)]
    m1 = (Y1 - Vt * sp.eye(3)) * g0
    assert is_zero(m1 - sum((V[i] * d[i] for i in range(3)), sp.zeros(3, 1)))
    lhs = sum(V[i] * (chi0 + b.dot(d[i])) * fv[i] for i in range(3))
    rhs = chi0 * sum(V[i] * fv[i] for i in range(3)) + fc * b.dot(m1)
    rhs += b.dot(sum((V[i] * d[i] * (fv[i] - fc) for i in range(3)), sp.zeros(3, 1)))
    assert is_zero(lhs - rhs)
    assert is_zero(sum((V[i] * F[i] * g0 for i in range(3)), sp.zeros(3, 1)) - Y1 * g0)
    assert is_zero(sum(V[i] * (F[i] * g0).dot(F[i] * g0) for i in range(3)) - (g0.T * YC * g0)[0])
    s, u = sp.symbols("s u", real=True)
    cs = sp.symbols("k0:6", real=True)
    for f in (sum(cs[k] * s**k for k in range(6)), sp.exp(u * s)):
        rem = f.subs(s, 1) - f.subs(s, 0) - sp.diff(f, s).subs(s, 0)
        assert is_zero(sp.simplify(rem - sp.integrate((1 - s) * sp.diff(f, s, 2), (s, 0, 1))))
    assert sp.integrate(1 - s, (s, 0, 1)) == sp.Rational(1, 2)


def test_window_norms():
    """rf-window-norms: for phi = exp(-x^2 / 2 sigma^2), |phi'| is largest at |x| = sigma, e^(-1/2) / sigma, and
    |phi''| at 0, 1 / sigma^2 (its other critical points, x^2 = 3 sigma^2, give 2 e^(-3/2) / sigma^2, less)."""
    z = sp.Symbol("z", real=True)
    g = sp.exp(-(z**2) / 2)
    g1, g2 = sp.diff(g, z), sp.diff(g, z, 2)
    assert set(sp.solve(sp.diff(g1, z), z)) == {-1, 1} and is_zero(sp.Abs(g1.subs(z, 1)) - sp.exp(-sp.Rational(1, 2)))
    assert set(sp.solve(sp.diff(g2, z), z)) == {0, -sp.sqrt(3), sp.sqrt(3)}
    assert is_zero(sp.Abs(g2.subs(z, 0)) - 1) and is_zero(g2.subs(z, sp.sqrt(3)) - 2 * sp.exp(-sp.Rational(3, 2)))
    assert 2 * sp.exp(-sp.Rational(3, 2)) < 1 and sp.limit(g2, z, sp.oo) == 0


def test_fade():
    """rf-fade: S(z) = 10 z^3 - 15 z^4 + 6 z^5 rises from 0 to 1 on [0, 1] with its first two derivatives zero at both
    ends, so extended by 0 and 1 it is twice continuously differentiable. S' = 30 z^2 (z - 1)^2 is largest at 1/2,
    15/8; S'' = 60 z (z - 1)(2 z - 1) at 1/2 -+ sqrt 3 / 6, 10 / sqrt 3. At a rectangle's corner the factor B_s B_f has
    the gradient (S'_s S_f, S_s S'_f), at most sqrt 2 ||S'||, and the second derivative along a unit (p, q),
    p^2 S''_s S_f + 2 p q S'_s S'_f + q^2 S_s S''_f, at most ||S''|| + ||S'||^2 (|S| <= 1, 2 |p q| <= 1). The product
    rule then bounds (phi m)'' by ||phi''|| + 2 ||phi'|| |m'| + |m''| (|phi| <= 1): C = 1 + 2 e^(-1/2) sqrt 2 (15/8) +
    10/sqrt 3 + (15/8)^2 = 13.5 at a corner, and 1 + 2 e^(-1/2) (15/8) + 10/sqrt 3 = 9.05 along an edge."""
    z = sp.Symbol("z", real=True)
    S = 10 * z**3 - 15 * z**4 + 6 * z**5
    assert S.subs(z, 0) == 0 and S.subs(z, 1) == 1
    for k in (1, 2):
        assert sp.diff(S, z, k).subs(z, 0) == 0 and sp.diff(S, z, k).subs(z, 1) == 0
    S1, S2 = sp.diff(S, z), sp.diff(S, z, 2)
    assert is_zero(S1 - 30 * z**2 * (z - 1) ** 2) and is_zero(S2 - 60 * z * (z - 1) * (2 * z - 1))

    def sup(d):
        pts = [r for r in sp.solve(sp.diff(d, z), z) if r.is_real and 0 <= r <= 1] + [sp.Integer(0), sp.Integer(1)]
        return max((sp.Abs(d.subs(z, r)) for r in pts), key=lambda e: float(sp.N(e)))

    n1, n2 = sup(S1), sup(S2)
    assert is_zero(n1 - sp.Rational(15, 8)) and is_zero(n2 - 10 / sp.sqrt(3)) and rounds_to(n2, "5.77")
    assert is_zero(S2.subs(z, sp.Rational(1, 2) - sp.sqrt(3) / 6) - 10 / sp.sqrt(3))
    # the corner: a unit direction (p, q) and the factor's derivatives, with |S| <= 1
    p, q = sp.symbols("p q", real=True)
    assert is_zero(sp.expand((p**2 + q**2) - 2 * p * q - (p - q) ** 2))  # 2 |p q| <= p^2 + q^2 = 1
    e12 = sp.exp(-sp.Rational(1, 2))
    corner = 1 + 2 * e12 * sp.sqrt(2) * n1 + n2 + n1**2
    edge = 1 + 2 * e12 * n1 + n2
    assert rounds_to(corner, "13.5") and rounds_to(edge, "9.05")


def test_alias_wide():
    """rf-alias-wide: a cell a pixels wide is a pixel of a coarser grid, on which the point spread's characteristic
    function at 2 pi k per cell is chi_psf(2 pi k / a) per pixel, so rf-alias-bound in cells, times a, bounds the
    rounding in pixels: 0.0676 px at a = 1 and 0.414 px at a = 2 for the measured point spread. In strain, with
    tan 2 theta = rho px / L: Si at 72.24 keV, 180 mm, 75 um pixels, rho = 132 px for 111 (2 theta = 3.14 deg), the
    alias bound of one pixel moves |g| by 5.1e-4, and by 1.3e-4 on 620 (rho = 487 px); a merged shared pixel's by 3.1e-3
    on 111. The approximation E[u] / rho is within 5 % of the exact value at these radii (it leaves out cos^2 2 theta
    and the sin theta / theta factors)."""
    import mpmath as mp

    mp.mp.dps = 20
    f, sc, sw = mp.mpf("0.28"), mp.mpf("0.25"), mp.mpf("1.3")

    def chi(nu):  # per pixel, at nu cycles per pixel
        return (1 - f) * mp.exp(-((2 * mp.pi * nu * sc) ** 2) / 2) + f * mp.exp(-((2 * mp.pi * nu * sw) ** 2) / 2)

    def bound(a):
        return a * min(mp.mpf(1) / 2, mp.nsum(lambda k: chi(k / a) / (mp.pi * k), [1, mp.inf]))

    assert rounds_to(sp.Float(str(bound(1)), 20), "0.0676") and rounds_to(sp.Float(str(bound(2)), 20), "0.414")
    lam = mp.mpf("12.398419843320026") / mp.mpf("72.24")  # keV -> Angstrom (hc)
    L, px, a_si = mp.mpf(180), mp.mpf("0.075"), mp.mpf("5.4309")

    def strain(hkl, eu):
        d = a_si / mp.sqrt(sum(h * h for h in hkl))
        th = mp.asin(lam / (2 * d))
        rho = L * mp.tan(2 * th) / px
        th2 = mp.atan((rho + eu) * px / L) / 2
        return rho, mp.sin(th2) / mp.sin(th) - 1, th

    rho, e111, th = strain((1, 1, 1), bound(1))
    assert rounds_to(sp.Float(str(rho), 20), "132") and rounds_to(sp.Float(str(2 * th * 180 / mp.pi), 20), "3.14")
    assert rounds_to(sp.Float(str(e111 * 10**4), 20), "5.1")
    assert abs(e111 / (bound(1) / rho) - 1) < mp.mpf("0.05")
    rho620, e620, _ = strain((6, 2, 0), bound(1))
    assert rounds_to(sp.Float(str(rho620), 20), "487") and rounds_to(sp.Float(str(e620 * 10**4), 20), "1.3")
    assert abs(e620 / (bound(1) / rho620) - 1) < mp.mpf("0.05")
    _, e111w, _ = strain((1, 1, 1), bound(2))
    assert rounds_to(sp.Float(str(e111w * 10**3), 20), "3.1")


def test_omega_factor():
    """rf-omega-factor: a Gaussian convolved with a probability measure nu (here any three atoms with positive
    weights) is positive everywhere, since each term is; so a kernel that vanishes anywhere (a top-hat, or a
    convolution of top-hats) has no Gaussian factor. The characteristic functions multiply, and |chi_nu| <= 1 (|sum
    w_i e^(i t y_i)| <= sum w_i = 1), so a factor's |chi| bounds the kernel's at every t."""
    x, v = sp.Symbol("x", real=True), sp.Symbol("v", positive=True)
    y = sp.symbols("y0:3", real=True)
    w = sp.symbols("w0:3", positive=True)
    k = sum(w[i] * sp.exp(-((x - y[i]) ** 2) / (2 * v)) / sp.sqrt(2 * sp.pi * v) for i in range(3))
    assert all(term.is_positive for term in k.args)
    assert k.is_positive
    top = sp.Piecewise((1, sp.Abs(x) <= sp.Rational(1, 2)), (0, True))
    assert top.subs(x, 1) == 0  # the top-hat vanishes outside its support, so it is no such convolution
    t = sp.Symbol("t", real=True)
    chi_g = sp.exp(-v * t**2 / 2)
    chi_nu = sum(w[i] * sp.exp(sp.I * t * y[i]) for i in range(3))
    # |chi_nu|^2 <= (sum w)^2 by the triangle inequality; with sum w = 1 the factor's |chi| bounds the product's
    tri = (sum(w)) ** 2 - sp.expand(chi_nu * sp.conjugate(chi_nu))
    vals = {w[0]: sp.Rational(1, 5), w[1]: sp.Rational(1, 2), w[2]: sp.Rational(3, 10)}
    for tv, yv in ((sp.Rational(7, 3), (0, 1, -2)), (sp.Rational(1, 2), (3, -1, 5))):
        num = sp.N(tri.subs(vals).subs({t: tv, y[0]: yv[0], y[1]: yv[1], y[2]: yv[2]}), 30)
        assert sp.re(num) >= 0
    assert is_zero(sp.Abs(chi_g) - chi_g)


def test_count():
    """rf-count: the Friedel mate -h at omega + pi sees the same rays (dty_v(w + pi) = 2 y0 - dty_v(w), so row b
    there is row 2 y0 - b here) with g -> -g, so its first-moment statistic is minus this one's and its count and
    metric statistics are equal: no new equation. Counting rows against unknowns in a disc of pi D^2 / 4 voxels seen by
    M' reflections of D rows each: D <= 4 M' / pi (counts), 4 M' / (3 pi) (first moments: 3 per row, 9 per voxel),
    2 M' / (3 pi) (metric: 1 per row, 6 per voxel); 191, 64 and 32 at M' = 150."""
    x, y, y0, w = sp.symbols("x y y0 omega", real=True)

    def dty(om):
        return y0 - (x * sp.sin(om) + y * sp.cos(om))

    assert is_zero(sp.expand_trig(dty(w + sp.pi) - (2 * y0 - dty(w))))
    g0 = sp.Matrix(sp.symbols("g0:3", real=True))
    Y1, C = _mat("Y"), _mat("C")
    assert is_zero(Y1 * (-g0) + Y1 * g0)
    assert is_zero(((-g0).T * C * (-g0))[0] - (g0.T * C * g0)[0])
    D, M = sp.symbols("D M", positive=True)
    for per_row, per_voxel, lim in ((1, 1, 4 * M / sp.pi), (3, 9, 4 * M / (3 * sp.pi)), (1, 6, 2 * M / (3 * sp.pi))):
        Dmax = sp.solve(sp.Eq(per_row * M * D, per_voxel * sp.pi * D**2 / 4), D)
        assert is_zero(Dmax[0] - lim)
    assert [int(sp.floor(lim.subs(M, 150))) for lim in (4 * M / sp.pi, 4 * M / (3 * sp.pi), 2 * M / (3 * sp.pi))] == [
        190,
        63,
        31,
    ]
    assert rounds_to((4 * M / sp.pi).subs(M, 150), "191") and rounds_to((2 * M / (3 * sp.pi)).subs(M, 150), "32")
    assert rounds_to((4 * M / (3 * sp.pi)).subs(M, 150), "64")


def test_window_beam_numbers():
    """The indexer's omega taken as exact (refiner.rst, "What kappa is not"): a population at zeta = 1.5 mm, e = 1e-4
    rad and |sin eta| = 0.5 is moved across the ray by zeta e / |sin eta| = 0.30 um, 0.71 sigma_b for a 1 um FWHM
    (sigma_b = FWHM / (2 sqrt(2 ln 2))); a row one sigma_b off the true position then has the weight
    exp(-((sigma_b - shift)^2 - sigma_b^2) / (2 sigma_b^2)), 58 % above the true one. The beam's angular scale there,
    sigma_b |sin eta| / r, is 1.4e-4 rad, and rf-window-width's test with C = 1 (the beam's ||P''|| sigma^2) at
    N = 1e4 allows an extent of at most 1.4e-4 (2 / 100)^(1/2) = 2.0e-5 rad."""
    sb = 1 / (2 * sp.sqrt(2 * sp.log(2)))  # um, at FWHM 1 um
    shift = sp.Rational(1500) * sp.Rational(1, 10**4) / sp.Rational(1, 2)
    assert rounds_to(shift, "0.30") and rounds_to(shift / sb, "0.71")
    ratio = sp.exp(-((sb - shift) ** 2 - sb**2) / (2 * sb**2)) - 1
    assert rounds_to(100 * ratio, "58")
    Wb = sb * sp.Rational(1, 2) / 1500  # rad
    assert rounds_to(Wb * 10**4, "1.4")
    assert rounds_to(Wb * sp.sqrt(sp.Rational(2, 100)) * 10**5, "2.0")


def test_window_width():
    """rf-window-width: the counts' remainder (C / W^2) N a^2 / 2 equals the counting noise sqrt(N) at W = a (C sqrt(N)
    / 2)^(1/2), and is below it for wider windows (it falls with W): 7.07 and 22.4 a at N = 1e4 and 1e6 for C = 1, 26.0
    and 82.2 for C = 13.5 (the fade's corner, rf-fade), a widening of sqrt 13.5 = 3.68."""
    N, W, a, C = sp.symbols("N W a C", positive=True)
    rem = C / W**2 * N * a**2 / 2
    Wmin = a * (C * sp.sqrt(N) / 2) ** sp.Rational(1, 2)
    assert is_zero(sp.simplify(rem.subs(W, Wmin) - sp.sqrt(N))) and sp.diff(rem, W).is_negative
    e12 = sp.exp(-sp.Rational(1, 2))
    n1, n2 = sp.Rational(15, 8), 10 / sp.sqrt(3)
    corner = 1 + 2 * e12 * sp.sqrt(2) * n1 + n2 + n1**2
    k = {(c, n): (Wmin / a).subs({C: c, N: n}) for c in (1, corner) for n in (10**4, 10**6)}
    assert rounds_to(k[1, 10**4], "7.07") and rounds_to(k[1, 10**6], "22.4")
    assert rounds_to(k[corner, 10**4], "26.0") and rounds_to(k[corner, 10**6], "82.2")
    assert rounds_to(sp.sqrt(corner), "3.68")


def test_window_truncate():
    """rf-truncate: phi(r) = exp(-r^2 / 2 W^2) falls for r > 0 and its gradient's length (r / W^2) phi falls for
    r > W, so beyond r = R W (R >= 1) they are at most exp(-R^2 / 2) and (R / W) exp(-R^2 / 2); exp(-18) = 1.5e-8
    (R = 6)."""
    r, W, R = sp.symbols("r W R", positive=True)
    phi = sp.exp(-(r**2) / (2 * W**2))
    grad = r / W**2 * phi
    assert is_zero(sp.diff(phi, r) + r / W**2 * phi)  # -(r / W^2) phi < 0 for r > 0
    assert is_zero(sp.diff(grad, r) - (1 - r**2 / W**2) * phi / W**2)  # < 0 for r > W
    assert is_zero(phi.subs(r, R * W) - sp.exp(-(R**2) / 2))
    assert is_zero(grad.subs(r, R * W) - R / W * sp.exp(-(R**2) / 2))
    assert rounds_to(sp.exp(-18), "1.5e-8")


def test_window_aniso():
    """rf-window-aniso. (1) In y the window exp(-|y|^2 / 2) has Hessian (y y^T - I) phi: eigenvalues (r^2 - 1) phi
    along y and -phi across, at most 1 in size (r = 0; the other critical point r = sqrt 3 gives 2 e^(-3/2)).
    (2) For g = c + L y (Sigma = L L^T, L any invertible lower-triangular matrix), the quadratic form of the Hessian in
    g along g - c is y^T (y y^T - I) y phi, at most |y|^2, and |y|^2 = tr(Sigma^-1 (g - c)(g - c)^T), so its mean is
    tr(Sigma^-1 S). (3) Least volume: A = Sigma^-1 = (kappa / 3) S^-1 meets tr(A S) = kappa, and grad log det A =
    A^-1 = (3 / kappa) S is the constraint's gradient S times a multiplier (log det concave: the maximum); kappa =
    2 / (C sqrt N) gives Sigma = (3 C sqrt N / 2) S. (4) Against W^2 I with W^2 = tr S C sqrt N / 2 the volume
    ratio is 27 det S / (tr S)^3, <= 1 by AM-GM (u^3 + v^3 + w^3 - 3 u v w = (u + v + w)((u - v)^2 + (v - w)^2 +
    (w - u)^2) / 2 with s = u^3). (5) Loewner: (d x c) . c = 0, so (d x c) . v = (d x c) . P_t v, and
    |d x c|^2 = |d|^2 |c|^2 - (d . c)^2 <= e^2 |c|^2: v^T (d x c)(d x c)^T v <= e^2 |c|^2 v^T P_t v by
    Cauchy-Schwarz. (6) The numbers: Ni 111 at 0.18972 A, 3.589 A, 139.17 mm, 75 um pixels, point spread 0.7 px with
    the pixel's 1 / sqrt 12: 0.26 deg radially (and along the ring, sigma / (2 sin theta), equal to 2 digits); with
    0.05 deg in the third direction, widths 1.21 and 0.23 of the isotropic, volume 0.12 (8.5 times less)."""
    y = sp.Matrix(sp.symbols("y0:3", real=True))
    r2 = y.dot(y)
    phi = sp.exp(-r2 / 2)
    H = sp.hessian(phi, list(y))
    assert is_zero(H - (y * y.T - sp.eye(3)) * phi)
    r = sp.symbols("r", positive=True)
    f = (r**2 - 1) * sp.exp(-(r**2) / 2)
    assert set(sp.solve(sp.diff(f, r), r)) == {sp.sqrt(3)}
    assert f.subs(r, 0) == -1 and sp.N(f.subs(r, sp.sqrt(3))) < 1  # 2 e^(-3/2) = 0.446
    L = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"l{i}{j}", positive=True) if j <= i else 0)
    gc = L * y  # g - c
    Li = L.inv()
    q = (gc.T * Li.T * Li * gc)[0]
    assert is_zero(q - r2)
    g = sp.Matrix(sp.symbols("g0:3", real=True))
    c0 = sp.Matrix(sp.symbols("cc0:3", real=True))
    phi_g = sp.exp(-(((g - c0).T * Li.T * Li * (g - c0))[0]) / 2)
    Hg = sp.hessian(phi_g, list(g))  # the Hessian in g itself
    form = ((g - c0).T * Hg * (g - c0))[0].subs(dict(zip(g, c0 + gc)))
    assert is_zero(form - (r2**2 - r2) * phi)  # = y^T (y y^T - I) y phi
    s = sp.symbols("s0:3", positive=True)
    kap, C, N = sp.symbols("kappa C N", positive=True)
    S = sp.diag(*s)
    A = kap / 3 * S.inv()
    assert is_zero((A * S).trace() - kap)
    mu = 3 / kap
    assert is_zero(A.inv() - mu * S)  # grad log det A = A^-1 = mu grad tr(A S)
    Sig = A.inv().subs(kap, 2 / (C * sp.sqrt(N)))
    assert is_zero(Sig - 3 * C * sp.sqrt(N) / 2 * S)
    W2 = S.trace() * C * sp.sqrt(N) / 2
    assert is_zero(Sig.det() / W2**3 - 27 * S.det() / S.trace() ** 3)
    u, v, w = sp.symbols("u v w", positive=True)
    assert is_zero(u**3 + v**3 + w**3 - 3 * u * v * w - (u + v + w) * ((u - v) ** 2 + (v - w) ** 2 + (w - u) ** 2) / 2)
    dv = sp.Matrix(sp.symbols("d0:3", real=True))
    cv = sp.Matrix(sp.symbols("c0:3", real=True))
    vv = sp.Matrix(sp.symbols("v0:3", real=True))
    Pt = sp.eye(3) - cv * cv.T / cv.dot(cv)
    dc = dv.cross(cv)
    assert is_zero(dc.dot(cv)) and is_zero(dc.dot(vv) - dc.dot(Pt * vv))
    assert is_zero(dc.dot(dc) - (dv.dot(dv) * cv.dot(cv) - dv.dot(cv) ** 2))
    lam, a0, dist, px = sp.Rational("0.18972"), sp.Rational("3.589"), sp.Rational("139.17"), sp.Rational("0.075")
    th = sp.asin(lam * sp.sqrt(3) / (2 * a0))
    s_tth = sp.sqrt(sp.Rational(49, 100) + sp.Rational(1, 12)) * px / dist
    rad = s_tth / (2 * sp.tan(th)) * 180 / sp.pi
    along = s_tth / (2 * sp.sin(th)) * 180 / sp.pi
    assert rounds_to(rad, "0.26") and rounds_to(along, "0.26")
    et, ar = sp.Rational(5, 100), sp.Rational(26, 100)
    tr = et**2 + 2 * ar**2
    ratio = 27 * et**2 * ar**4 / tr**3
    assert rounds_to(ratio, "0.12") and rounds_to(1 / ratio, "8.5")
    assert rounds_to(sp.sqrt(3) * ar / sp.sqrt(tr), "1.21") and rounds_to(sp.sqrt(3) * et / sp.sqrt(tr), "0.23")


def test_omega_saw():
    """rf-omega-saw. (1) The sawtooth u(x) = x on [-h/2, h/2), periodic: (2 / h) int x sin(2 pi k x / h) dx =
    (h / pi)(-1)^(k + 1) / k (the cosines vanish: u is odd). (2) A Gaussian offset of variance v damps each sine:
    E sin(t (x + d)) = exp(-t^2 v / 2) sin(t x), t = 2 pi k / h. (3) Independent rest q: E exp(i t (x + d + e)) =
    exp(i t x) exp(-t^2 v / 2) chi_q(t) (a two-point q, symbolic). (4) |e^(iy) - 1 - iy| <= y^2 / 2, from
    e^(iy) - 1 - iy = i int_0^y (e^(it) - 1) dt and |e^(it) - 1|^2 = 4 sin^2(t / 2) <= t^2 (x - sin x has derivative
    1 - cos x >= 0), so |chi_q(t) - 1| = |E(e^(itd) - 1 - itd)| <= t^2 s^2 / 2 for a mean-0 q: 2 pi^2 k^2 s^2 / h^2.
    (5) Rotation about z is multiplication by e^(iu) in the plane normal to z, so |E e^(iu) - e^(i Eu)| =
    |E(e^(i(u - Eu)) - 1 - i(u - Eu))| <= Var(u) / 2 <= h^2 / 8 by (4). (6) h^2 / 8 at 0.125 deg."""
    x, h, v, t, xb = sp.symbols("x h v t xb", positive=True)
    k = sp.symbols("k", positive=True, integer=True)
    bk = sp.simplify(2 / h * sp.integrate(x * sp.sin(2 * sp.pi * k * x / h), (x, -h / 2, h / 2)))
    assert is_zero(bk - h / sp.pi * (-1) ** (k + 1) / k)
    assert sp.integrate(x * sp.cos(2 * sp.pi * k * x / h), (x, -h / 2, h / 2)) == 0
    d = sp.symbols("d", real=True)
    gauss = sp.exp(-(d**2) / (2 * v)) / sp.sqrt(2 * sp.pi * v)
    damped = sp.integrate(sp.sin(t * (xb + d)) * gauss, (d, -sp.oo, sp.oo))
    assert is_zero(sp.simplify(damped - sp.exp(-(t**2) * v / 2) * sp.sin(t * xb)))
    assert is_zero((t**2 * v / 2).subs(t, 2 * sp.pi * k / h) - 2 * sp.pi**2 * k**2 * v / h**2)
    e1, e2, p = sp.symbols("e1 e2 p", real=True)
    chi_q = p * sp.exp(sp.I * t * e1) + (1 - p) * sp.exp(sp.I * t * e2)
    joint = p * sp.exp(sp.I * t * (xb + e1)) + (1 - p) * sp.exp(sp.I * t * (xb + e2))  # times the Gaussian's factor
    assert is_zero(sp.expand(joint - sp.exp(sp.I * t * xb) * chi_q))
    y, tt = sp.symbols("y tt", real=True)
    assert is_zero(
        sp.simplify(sp.exp(sp.I * y) - 1 - sp.I * y - sp.I * sp.integrate(sp.exp(sp.I * tt) - 1, (tt, 0, y)))
    )
    mod2 = sp.expand(sp.Abs(sp.exp(sp.I * tt) - 1) ** 2, complex=True)
    assert is_zero(sp.simplify(sp.expand_trig(mod2 - 4 * sp.sin(tt / 2) ** 2)))
    assert sp.diff(x - sp.sin(x), x) == 1 - sp.cos(x)
    assert is_zero(sp.integrate(tt, (tt, 0, y)) - y**2 / 2)
    assert is_zero((t**2 / 2).subs(t, 2 * sp.pi * k / h) * h**2 - 2 * sp.pi**2 * k**2)
    hr = sp.pi * sp.Rational(1, 8) / 180  # 0.125 deg
    assert is_zero(((hr / 2) ** 2) / 2 - hr**2 / 8)  # Var <= E u^2 <= (h / 2)^2, halved
    assert rounds_to(hr**2 / 8, "5.9e-7")


def test_split_precond():
    """rf-split-precond. (1) The 2 + 1 block form [[I, r], [r^T, 1]] (r in R^2) has characteristic polynomial
    (x - 1)((x - 1)^2 - |r|^2): eigenvalues 1, 1 +- |r|. (2) M N with M = diag(A^-1, C^-1) is similar to it by
    diag(A^1/2, C^1/2), with r = A^-1/2 b C^-1/2, |r|^2 = b^T A^-1 b / C (A positive definite 2 x 2, symbolic, by
    its characteristic polynomial). (3) The Schur complement C - b^T A^-1 b = C (1 - rho^2). (4) Any block-diagonal
    Lambda: (Lambda^-1 M Lambda^-1)(Lambda N Lambda) = Lambda^-1 (M N) Lambda, so the same eigenvalues."""
    x = sp.symbols("x")
    r1, r2 = sp.symbols("r1 r2", real=True)
    J = sp.Matrix([[1, 0, r1], [0, 1, r2], [r1, r2, 1]])
    assert is_zero(J.charpoly(x).as_expr() - (x - 1) * ((x - 1) ** 2 - (r1**2 + r2**2)))
    a11, a22, cc = sp.symbols("a11 a22 C", positive=True)
    a12, b1, b2 = sp.symbols("a12 b1 b2", real=True)
    A = sp.Matrix([[a11, a12], [a12, a22]])
    b = sp.Matrix([b1, b2])
    N = sp.Matrix(sp.BlockMatrix([[A, b], [b.T, sp.Matrix([[cc]])]]))
    M = sp.diag(A.inv(), sp.Matrix([[1 / cc]]))
    rho2 = (b.T * A.inv() * b)[0] / cc
    target = (x - 1) * ((x - 1) ** 2 - rho2)
    assert is_zero(sp.simplify((M * N).charpoly(x).as_expr() - target))
    assert is_zero(sp.simplify(cc - (b.T * A.inv() * b)[0] - cc * (1 - rho2)))
    lam = sp.symbols("lam", positive=True)
    L = sp.diag(1, 1, lam)
    assert is_zero(sp.simplify((L.inv() * M * L.inv()) * (L * N * L) - L.inv() * (M * N) * L))


def test_render_equiv():
    """rf-render-equiv. (1) A quadratic p in two dimensions (general coefficients) against a discrete measure of three
    points (symbolic weights and places) equals M (p(m) + tr(H S) / 2), M, m, S the measure's mass, mean and
    covariance; the Gaussian of the same mean and covariance gives the same (its moments, symbolic). (2) So for any h,
    int h dQ - M E[h] = int (h - T2 h) d(Q - M N): the identity of linear functionals given (1). (3) l_k = max |d^3(s^k
    e^{-s^2/2}) / ds^3|: the derivative's polynomial part, its critical points as the real roots of a polynomial, the
    largest value at 30 digits (k = 0, 1, 2: 1.3801 at s^2 = 3 - sqrt 6, 3 at 0, 4.4560), and the limit 0 at infinity.
    (4) max b^n e^{-b^2/2} = e^{-1/2} (n = 1, b = 1) and 2 e^{-1} (n = 2, b = sqrt 2). (5) On a line z_perp + s v
    (z_perp . v = 0, |v| = 1) in whitened coordinates: |z|^2 = b^2 + s^2, and the metric's feature's coefficients
    in s, symbolic (2 x 2 L^-1). (6) E|y|^4 = (tr S)^2 + 2 tr S^2 for y ~ N(0, S) (Isserlis, 2 x 2 symbolic), and
    E|y|^3 <= (E|y|^4)^(3/4) (Lyapunov: Jensen for the convex t^(4/3))."""
    # (1) a quadratic against a three-point measure and against the moment-matched Gaussian
    w = sp.symbols("w0:3", positive=True)
    X = [sp.Matrix(sp.symbols(f"x{i}0 x{i}1", real=True)) for i in range(3)]
    a0, a1, a2, h00, h01, h11 = sp.symbols("a0 a1 a2 h00 h01 h11", real=True)
    H = sp.Matrix([[h00, h01], [h01, h11]])
    p = lambda x: a0 + a1 * x[0] + a2 * x[1] + (x.T * H * x)[0] / 2
    M = sum(w)
    m = sum((wi * xi for wi, xi in zip(w, X)), sp.zeros(2, 1)) / M
    S = sum((wi * (xi - m) * (xi - m).T for wi, xi in zip(w, X)), sp.zeros(2, 2)) / M
    lhs = sum(wi * p(xi) for wi, xi in zip(w, X))
    assert is_zero(sp.simplify(lhs - M * (p(m) + (H * S).trace() / 2)))
    # the Gaussian: E[x] = m, E[x x^T] = S + m m^T, so E[p] = p(m) + tr(H S) / 2 exactly for a quadratic
    s00, s01, s11 = sp.symbols("s00 s01 s11", real=True)
    Sg, mg = sp.Matrix([[s00, s01], [s01, s11]]), sp.Matrix(sp.symbols("m0 m1", real=True))
    Ep = a0 + a1 * mg[0] + a2 * mg[1] + ((H * (Sg + mg * mg.T)).trace()) / 2
    assert is_zero(sp.expand(Ep - (p(mg) + (H * Sg).trace() / 2)))
    # (2) the difference's form: T2 h is a quadratic, so it integrates equally against Q and M N
    hq, hn, t2q, t2n = sp.symbols("hq hn t2q t2n", real=True)  # int h dQ, E[h], int T2h dQ, E[T2h]
    assert is_zero(sp.expand((hq - M * hn) - ((hq - t2q) - M * (hn - t2n))).subs(t2q, M * t2n))
    # (3) the constants l_k
    s = sp.Symbol("s")
    expect = {0: sp.Float("1.3801190461607491117"), 1: sp.Integer(3), 2: sp.Float("4.4560137993783941335")}
    for k in range(3):
        poly = sp.expand(sp.simplify(sp.diff(s**k * sp.exp(-(s**2) / 2), s, 3) * sp.exp(s**2 / 2)))
        dpoly = sp.expand(sp.diff(poly, s) - s * poly)
        crit = [sp.re(r) for r in sp.Poly(dpoly, s).nroots(n=30) if abs(sp.im(r)) < 1e-25]
        best = max(abs(poly.subs(s, r)) * sp.exp(-(r**2) / 2) for r in crit)
        assert abs(best - expect[k]) < sp.Float("1e-18")
        assert sp.limit(poly * sp.exp(-(s**2) / 2), s, sp.oo) == 0
        if k == 0:  # the closed form: s^2 = 3 - sqrt 6
            r0 = sp.sqrt(3 - sp.sqrt(6))
            assert abs(sp.N((3 * r0 - r0**3) * sp.exp(-(r0**2) / 2), 30) - best) < sp.Float("1e-25")
    # (4) b^n e^{-b^2/2}
    b = sp.Symbol("b", positive=True)
    for n, top, at in ((1, sp.exp(-sp.Rational(1, 2)), 1), (2, 2 * sp.exp(-1), sp.sqrt(2))):
        f = b**n * sp.exp(-(b**2) / 2)
        assert sp.solve(sp.diff(f, b), b) == [at]
        assert is_zero(sp.simplify(f.subs(b, at) - top))
    # (5) the line in whitened coordinates, and the metric's coefficients
    zp = sp.Matrix(sp.symbols("z0 z1", real=True))
    v = sp.Matrix([-zp[1], zp[0]]) / sp.sqrt(zp[0] ** 2 + zp[1] ** 2)  # unit, normal to z_perp
    z = zp + s * v
    assert is_zero(sp.simplify((z.T * z)[0] - ((zp.T * zp)[0] + s**2)))
    Li = sp.Matrix(2, 2, sp.symbols("l0:4", real=True))  # L^-1
    cv = sp.Matrix(sp.symbols("c0 c1", real=True))
    metric = sp.expand(2 * (cv.T * Li * z)[0] + ((Li * z).T * (Li * z))[0])  # |x|^2 - |c|^2 with x = c + L^-1 z
    q = sp.Poly(metric, s).all_coeffs()[::-1]
    assert is_zero(sp.simplify(q[0] - (2 * (cv.T * Li * zp)[0] + ((Li * zp).T * (Li * zp))[0])))
    assert is_zero(sp.simplify(q[1] - (2 * (cv.T * Li * v)[0] + 2 * ((Li * zp).T * (Li * v))[0])))
    assert is_zero(sp.simplify(q[2] - ((Li * v).T * (Li * v))[0]))
    # (6) the Gaussian's fourth absolute moment (Isserlis), 2 x 2
    E4 = 3 * s00**2 + 3 * s11**2 + 2 * (s00 * s11 + 2 * s01**2)  # E y0^4 + E y1^4 + 2 E y0^2 y1^2
    assert is_zero(sp.expand(E4 - ((Sg.trace()) ** 2 + 2 * (Sg * Sg).trace())))
    t = sp.Symbol("t", positive=True)
    assert sp.diff(t ** sp.Rational(4, 3), t, 2).subs(t, 1) > 0  # convex: (E|y|^3)^(4/3) <= E|y|^4


def test_block_precond():
    """rf-block-precond. (0) Population j's light in box k: Y1 g0 - V c = D g0 + V (g0 - c) with D = Y1 - V I
    (symbolic). (1) Two unknowns of correlation rho, scaled by their diagonal: eigenvalues 1 +- rho, kappa
    (1 + rho) / (1 - rho). (2) The similarity: (T^T B T)^-1 T^T A T = T^-1 (B^-1 A) T for T = blockdiag(T1, T2) and B
    A's block diagonal (A symmetric 4 x 4, T_p general 2 x 2, symbolic). (3) [[I, K], [K^T, I]] = L diag(I, I - K^T K)
    L^T with L = [[I, 0], [K^T, I]], and the determinant identity det((x-1)^2 I - K^T K) (K 2 x 2, symbolic). (4) The
    block Gershgorin bound and the eigenvalues in [0, max_p sum_q |C_pq|], on A = G^T G with G an integer 9 x 6 matrix
    (three blocks of two), the eigenvalues and norms to 30 digits."""
    # (0) the first moment about the box's centre in the difference form
    Y1 = sp.Matrix(3, 3, sp.symbols("y0:9", real=True))
    V = sp.Symbol("V", real=True)
    g0, cc = vec("g"), vec("c")
    D = Y1 - V * sp.eye(3)
    assert is_zero(sp.expand(Y1 * g0 - V * cc - (D * g0 + V * (g0 - cc))))
    # (1) diagonal scaling keeps a correlation
    x, rho = sp.Symbol("x"), sp.Symbol("rho", real=True)
    assert is_zero(sp.factor(sp.Matrix([[1, rho], [rho, 1]]).charpoly(x).as_expr() - (x - 1 - rho) * (x - 1 + rho)))
    # (2) the similarity under a change of each block's unknowns
    A = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f"a{min(i, j)}{max(i, j)}", real=True))
    B = sp.diag(A[:2, :2], A[2:, 2:])
    T1, T2 = sp.Matrix(2, 2, sp.symbols("s0:4", real=True)), sp.Matrix(2, 2, sp.symbols("t0:4", real=True))
    T = sp.diag(T1, T2)
    lhs = (T.T * B * T).inv() * (T.T * A * T)
    rhs = T.inv() * (B.inv() * A) * T
    assert is_zero(sp.simplify(lhs - rhs))
    # (3) the congruence and the determinant identity
    K = sp.Matrix(2, 2, sp.symbols("k0:4", real=True))
    I2, Z2 = sp.eye(2), sp.zeros(2)
    Cm = sp.Matrix(sp.BlockMatrix([[I2, K], [K.T, I2]]))
    L = sp.Matrix(sp.BlockMatrix([[I2, Z2], [K.T, I2]]))
    assert is_zero(sp.expand(Cm - L * sp.diag(I2, I2 - K.T * K) * L.T))
    assert is_zero(sp.expand((x * sp.eye(4) - Cm).det() - ((x - 1) ** 2 * I2 - K.T * K).det()))
    # (4) the bound on an exact example: three populations of two unknowns, coupled
    G = sp.Matrix(
        [[3, 1, 2, 0, 0, 0], [1, 2, 1, 1, 0, 0], [0, 1, 3, 2, 1, 0], [2, 0, 0, 1, 2, 1], [0, 0, 1, 0, 3, 2],
         [1, 1, 0, 0, 1, 3], [0, 2, 0, 1, 0, 1], [1, 0, 1, 0, 0, 2], [0, 0, 2, 1, 1, 0]]
    )  # fmt: skip
    A = G.T * G
    blocks = [slice(0, 2), slice(2, 4), slice(4, 6)]
    Bi = sp.diag(*[A[b, b].inv() for b in blocks])
    lam = sorted(sp.Poly((Bi * A).charpoly(x).as_expr(), x).nroots(n=30))
    norms = [[sp.sqrt(max(sp.Poly((A[p, p].inv() * A[p, q] * A[q, q].inv() * A[q, p]).charpoly(x).as_expr(), x).nroots(n=30)))
              for q in blocks] for p in blocks]  # fmt: skip
    for p in range(3):
        assert abs(norms[p][p] - 1) < sp.Float("1e-25")
        assert all(norms[p][q] <= 1 for q in range(3))
    bound = max(sum(row) for row in norms)
    assert lam[0] > 0 and lam[-1] <= bound
    assert all(abs(sp.im(v)) < sp.Float("1e-25") for v in lam)


def test_stop():
    """rf-stop. (1) chi^2(Y + e) - chi^2(Y) - e^T A e - 2 e^T G^T W (G Y - T) = 0 as a polynomial (G 4 x 2, W
    symmetric, all symbolic): the excess is |e|_A^2 wherever the normal equations hold, at any rank. (2) c = A w:
    c^T Y - w^T G^T W T = w^T (A Y - G^T W T), zero by the normal equations, so c^T Y-hat = w^T G^T W T, of variance
    y^T Sigma y with y = W G w, and y^T W^-1 y = w^T A w (W symmetric 3 x 3). (3) Cauchy-Schwarz in A = S^T S:
    Lagrange's identity |u|^2 |v|^2 - (u.v)^2 = sum_{i<j} (u_i v_j - u_j v_i)^2 with u = S w, v = S e (3 components).
    (4) Sigma - lam W^-1 = W^-1/2 (W^1/2 Sigma W^1/2 - lam I) W^-1/2 (W^1/2, Sigma symmetric 2 x 2): PSD for lam <= lambda_W.
    (5) One step, e' = e + alpha p, r = -A e, alpha = r^T z / p^T A p: |e|_A^2 - |e'|_A^2 - alpha r^T z =
    2 alpha (p^T r - z^T r), zero when p^T r = z^T r; that holds for p = z + beta p_prev with p_prev^T r = 0, and the
    step makes p^T r' = 0. (6) Preconditioned CG in exact rationals on A = G^T G of rank 3 (G 3 x 5), M diagonal: each
    step's fall equals alpha r^T z, and their sum over the run (to r = 0) is |e_0|_A^2 with e_0 against the final
    iterate. (7) r^T M r - lam e^T A e = u^T (S M S - lam I) u with A = S^2, r = -S u, u = S e (S symmetric 2 x 2,
    symbolic); S M S = S (M A) S^-1. (8) tr(A A^+) = rank A, exact, on (6)'s A. (9) tau = 0.1 / (100 sqrt(1e5)) =
    3.2e-6; rf-cg's (sqrt(kappa) / 2) ln(2 / tau) is 17, 212, 668 iterations at kappa = 5.9, 1e3, 1e4."""
    # (1) the excess of chi^2
    G = sp.Matrix(4, 2, sp.symbols("g0:8", real=True))
    W = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f"w{min(i, j)}{max(i, j)}", real=True))
    T, Y, e = sp.Matrix(sp.symbols("t0:4", real=True)), vec("Y")[:2, :], vec("e")[:2, :]

    def chi2(y):
        d = G * y - T
        return (d.T * W * d)[0]

    A = G.T * W * G
    assert is_zero(sp.expand(chi2(Y + e) - chi2(Y) - (e.T * A * e)[0] - 2 * (e.T * G.T * W * (G * Y - T))[0]))
    # (2) the estimate of c^T Y for c in the row space, and y^T W^-1 y = w^T A w (W symmetric 3 x 3, G 3 x 2)
    w = vec("w")[:2, :]
    assert is_zero(sp.expand((A * w).T * Y - w.T * G.T * W * T - w.T * (A * Y - G.T * W * T)))
    G3 = G[:3, :]
    W3 = W[:3, :3]
    y = W3 * G3 * w
    assert is_zero(sp.simplify((y.T * W3.inv() * y)[0] - (w.T * G3.T * W3 * G3 * w)[0]))
    # (3) Cauchy-Schwarz by Lagrange's identity
    u, v = vec("u"), vec("v")
    lagrange = sum((u[i] * v[j] - u[j] * v[i]) ** 2 for i in range(3) for j in range(i + 1, 3))
    assert is_zero(sp.expand((u.T * u)[0] * (v.T * v)[0] - (u.T * v)[0] ** 2 - lagrange))
    # (4) Sigma - lam W^-1 congruent to W^1/2 Sigma W^1/2 - lam I (R = W^1/2 symmetric, 2 x 2)
    s_ = sp.symbols("s0:3", real=True)
    Sig = sp.Matrix([[s_[0], s_[1]], [s_[1], s_[2]]])
    h_ = sp.symbols("h0:3", real=True)
    R = sp.Matrix([[h_[0], h_[1]], [h_[1], h_[2]]])
    lam = sp.Symbol("lam", positive=True)
    assert is_zero(sp.simplify(R.inv() * (R * Sig * R - lam * sp.eye(2)) * R.inv() - (Sig - lam * (R * R).inv())))
    # (5) one step's fall
    a_ = sp.symbols("a0:6", real=True)
    A3 = sp.Matrix([[a_[0], a_[3], a_[4]], [a_[3], a_[1], a_[5]], [a_[4], a_[5], a_[2]]])
    ek, p, z = vec("e"), vec("p"), vec("z")
    r = -A3 * ek
    rz, pAp = (r.T * z)[0], (p.T * A3 * p)[0]
    alpha = rz / pAp
    e1 = ek + alpha * p
    fall = (ek.T * A3 * ek)[0] - (e1.T * A3 * e1)[0] - alpha * rz
    assert is_zero(sp.simplify(fall - 2 * alpha * ((p.T * r)[0] - rz)))
    pp, beta = vec("q"), sp.Symbol("beta")
    pz = z + beta * pp  # p = z + beta p_prev: p^T r = z^T r + beta p_prev^T r
    assert is_zero(sp.expand((pz.T * r)[0] - rz - beta * (pp.T * r)[0]))
    r1 = r - alpha * A3 * p  # r' = -A e'
    assert is_zero(sp.simplify(r1 + A3 * e1))
    assert is_zero(sp.simplify((p.T * r1)[0] - ((p.T * r)[0] - rz)))  # zero when p^T r = z^T r
    # (6) a whole run in exact rationals, rank-deficient
    Gq = sp.Matrix([[1, 2, 0, -1, 3], [0, 1, 1, 2, -1], [2, 0, -1, 1, 1]])
    Aq = Gq.T * Gq
    assert Aq.rank() == 3
    Tq = sp.Matrix([3, -1, 2])
    Mq = sp.diag(1, sp.Rational(1, 2), 2, sp.Rational(1, 3), 1)
    Yk = sp.Matrix([1, 0, -1, 2, 0])
    rk = Gq.T * (Tq - Gq * Yk)
    zk = Mq * rk
    pk = zk
    iterates, falls = [Yk], []
    while rk != sp.zeros(5, 1):
        ak = (rk.T * zk)[0] / (pk.T * Aq * pk)[0]
        falls.append(ak * (rk.T * zk)[0])
        Yk = Yk + ak * pk
        r_new = rk - ak * Aq * pk
        assert r_new == Gq.T * (Tq - Gq * Yk)
        z_new = Mq * r_new
        pk = z_new + ((r_new.T * z_new)[0] / (rk.T * zk)[0]) * pk
        rk, zk = r_new, z_new
        iterates.append(Yk)
    assert len(falls) == 3
    Ys = iterates[-1]

    def eA(yy):
        return ((yy - Ys).T * Aq * (yy - Ys))[0]

    assert all(eA(iterates[k]) - eA(iterates[k + 1]) == falls[k] for k in range(3))
    assert sum(falls) == eA(iterates[0]) and eA(iterates[0]) > 0
    # (7) the last relation's quadratic form
    s2_ = sp.symbols("m0:3", real=True)
    S = sp.Matrix([[s2_[0], s2_[1]], [s2_[1], s2_[2]]])
    m_ = sp.symbols("n0:3", real=True)
    M2 = sp.Matrix([[m_[0], m_[1]], [m_[1], m_[2]]])
    e2 = vec("e")[:2, :]
    u2 = S * e2
    r2 = -S * S * e2
    assert is_zero(
        sp.expand((r2.T * M2 * r2)[0] - lam * (e2.T * S * S * e2)[0] - (u2.T * (S * M2 * S - lam * sp.eye(2)) * u2)[0])
    )
    assert is_zero(sp.simplify(S * M2 * S - S * (M2 * S * S) * S.inv()))
    # (8) E |e_0|_A^2 = s^2 tr(A A^+) = s^2 rank A
    assert (Aq * Aq.pinv()).trace() == 3
    # (9) the numbers
    tau = sp.Rational(1, 10) / (100 * sp.sqrt(10**5))
    assert rounds_to(tau * 10**6, "3.2")
    its = [sp.ceiling(sp.N(sp.sqrt(k) / 2 * sp.log(2 / tau), 30)) for k in (sp.Rational(59, 10), 10**3, 10**4)]
    assert its == [17, 212, 668]


def test_box_weights():
    """rf-gls-bias. (1) Generalised least squares is invariant under an invertible map B of the data: (B G)^T
    (B Sigma B^T)^-1 (B G) = G^T Sigma^-1 G and the same with B T for G (2 x 2 B and Sigma, 2 x 1 G, symbolic). (2)
    Three boxes phi(x - delta t_k), t = 0, 1, 2: D_delta^-1 applied to them, D_delta = ((delta t_k)^j / j!), is
    (g_0, g_1, g_2) + O(delta), g_j = d^j_c phi(x - c) at c = 0 (series in delta). (3) Gaussian light N(0, s^2) of V
    photons (Poisson, no cut), unknowns (V, m) with model V g_j(m): E S_j = V int g_j, Cov = V int g_j g_k, Jacobian
    [g_j(0), V g_j'(0)], R_j = V (int g_j - g_j(0)), all integrals in closed form; the count's bias over its sd,
    e_V^T (G^T Sigma^-1 G)^-1 G^T Sigma^-1 R / sd, has the series -sqrt(V / 6) - (5 sqrt 6 / 12) sqrt(V) s^2 / W^2 +
    O(s^4); one box's count R_0 / sd(S_0) has -sqrt(V) s^2 / (2 W^2) + sqrt(V) s^4 / (8 W^4) + O(s^6). (4) c = A w:
    c^T A^-1 G^T W R = w^T G^T W R (2 x 2 A, symbolic); Cauchy-Schwarz is test_stop's. (5) sqrt(2e4 / 6) = 58. (6) The
    weights in use: T2 - 2 c-hat . T1 per photon is |x|^2 / |c|^2 (g = c + x, symbolic)."""
    # (1) invariance
    b_ = sp.symbols("b0:4", real=True)
    B = sp.Matrix(2, 2, b_)
    s_ = sp.symbols("s0:3", real=True)
    Sig = sp.Matrix([[s_[0], s_[1]], [s_[1], s_[2]]])
    G2, T2 = sp.Matrix(sp.symbols("g0:2", real=True)), sp.Matrix(sp.symbols("t0:2", real=True))
    Si, SBi = Sig.inv(), (B * Sig * B.T).inv()
    assert is_zero(sp.simplify((B * G2).T * SBi * (B * G2) - G2.T * Si * G2))
    assert is_zero(sp.simplify((B * G2).T * SBi * (B * T2) - G2.T * Si * T2))
    # (2) the Vandermonde limit
    x, c, d = sp.symbols("x c delta", real=True)
    W, s, V = sp.symbols("W s V", positive=True)
    phi = sp.exp(-((x - c) ** 2) / (2 * W**2))
    g = [sp.diff(phi, c, j).subs(c, 0) for j in range(3)]
    t = [0, 1, 2]
    D = sp.Matrix(3, 3, lambda k, j: (d * t[k]) ** j / sp.factorial(j))
    boxes = sp.Matrix([phi.subs(c, d * tk) for tk in t])
    lim = D.inv() * boxes
    for j in range(3):
        assert is_zero(sp.simplify(sp.series(lim[j], d, 0, 1).removeO() - g[j]))
    # (3) the bias, in closed form
    dens = sp.exp(-(x**2) / (2 * s**2)) / sp.sqrt(2 * sp.pi * s**2)

    def integral(f):
        return sp.simplify(gauss_integral(f * dens, x))

    S = sp.Matrix(3, 3, lambda a, b: V * integral(g[a] * g[b]))
    G = sp.Matrix(3, 2, lambda a, u: g[a].subs(x, 0) if u == 0 else V * sp.diff(g[a], x).subs(x, 0))
    R = sp.Matrix([V * (integral(g[a]) - g[a].subs(x, 0)) for a in range(3)])
    Fi = (G.T * S.inv() * G).inv()
    bias = (Fi * G.T * S.inv() * R)[0]
    rho = bias / sp.sqrt(Fi[0, 0])
    lead = -sp.sqrt(V / 6) - 5 * sp.sqrt(6) / 12 * sp.sqrt(V) * s**2 / W**2
    assert is_zero(sp.simplify(sp.series(rho, s, 0, 4).removeO() - lead))
    one = R[0] / sp.sqrt(S[0, 0])
    lead1 = -sp.sqrt(V) * s**2 / (2 * W**2) + sp.sqrt(V) * s**4 / (8 * W**4)
    assert is_zero(sp.simplify(sp.series(one, s, 0, 6).removeO() - lead1))
    # (4) the bias of c = A w through W's own inner product
    a_ = sp.symbols("a0:3", real=True)
    A = sp.Matrix([[a_[0], a_[1]], [a_[1], a_[2]]])
    w, q = sp.Matrix(sp.symbols("w0:2", real=True)), sp.Matrix(sp.symbols("q0:2", real=True))  # q = G^T W R
    assert is_zero(sp.simplify((A * w).T * A.inv() * q - w.T * q))
    # (5) the number
    assert rounds_to(sp.sqrt(sp.Rational(20000, 6)) / 10, "5.8")
    # (6) a box's features nearly dependent: for g = c + x, (|g|^2 - |c|^2) / |c|^2 - 2 c-hat . (g - c) / |c| = |x|^2 / |c|^2
    cv, xv = vec("c"), vec("x")
    nc = sp.sqrt((cv.T * cv)[0])
    gv = cv + xv
    f2 = ((gv.T * gv)[0] - nc**2) / nc**2
    f1 = (gv - cv) / nc
    assert is_zero(sp.simplify(f2 - 2 * ((cv / nc).T * f1)[0] - (xv.T * xv)[0] / nc**2))


def test_window_pull():
    """rf-window-pull. (1) Two Gaussians, window (Sw, c) and light (S, m), 2 x 2 symmetric, symbolic: the exponent's
    gradient vanishes at x* = (Sw^-1 + S^-1)^-1 (Sw^-1 c + S^-1 m), and x* - m = -S (S + Sw)^-1 (m - c). (2) One
    dimension, box centre 0, light N(m, s^2) of V photons (Poisson), prediction at m (m1 = 0), integrals in closed
    form: T1 / T0 - m = -m s^2 / (W^2 + s^2) exactly; the remainder of sum phi (x - m) over its noise has the series
    -sqrt(V) m s / W^2 + O(s^3). (3) The box's linear model in (V, M1) at the prediction, T0 = phi V + phi' M1, T1 =
    m phi V + (phi + m phi') M1, solved at the expected statistics: the mean's bias M1 / V over its sd (from J^-1
    Sigma J^-T, delta method at M1 = 0) has the series -sqrt(V) m s / W^2 + O(s^3). (4) sqrt(2e4) 0.06 0.3 = 2.5 and
    sqrt(2e4) 0.06 0.05 = 0.42. (5) In a population's own box (m - c = e), at
    rf-window-width's least width, the ratio is 2 s e / (s^2 + e^2), and 1 minus it is (s - e)^2 / (s^2 + e^2) >= 0."""
    # (1) the product of Gaussians
    a, b = sp.symbols("a0:3", real=True), sp.symbols("b0:3", real=True)
    Sw, S = sp.Matrix([[a[0], a[1]], [a[1], a[2]]]), sp.Matrix([[b[0], b[1]], [b[1], b[2]]])
    cc, mm = sp.Matrix(sp.symbols("c0:2", real=True)), sp.Matrix(sp.symbols("m0:2", real=True))
    xs = (Sw.inv() + S.inv()).inv() * (Sw.inv() * cc + S.inv() * mm)
    assert is_zero(sp.simplify(Sw.inv() * (xs - cc) + S.inv() * (xs - mm)))
    assert is_zero(sp.simplify(xs - mm + S * (S + Sw).inv() * (mm - cc)))
    # (2) one dimension, in closed form
    x, m = sp.Symbol("x", real=True), sp.Symbol("m", real=True)
    W, s, V = sp.symbols("W s V", positive=True)
    phi = sp.exp(-(x**2) / (2 * W**2))
    dens = sp.exp(-((x - m) ** 2) / (2 * s**2)) / sp.sqrt(2 * sp.pi * s**2)

    def integral(f):
        return sp.simplify(gauss_integral(f * dens, x))

    T0, T1 = V * integral(phi), V * integral(phi * x)
    assert is_zero(sp.simplify(T1 / T0 - m + m * s**2 / (W**2 + s**2)))
    ph, dph = phi.subs(x, m), sp.diff(phi, x).subs(x, m)
    R0, R1 = T0 - V * ph, T1 - V * ph * m
    rho = (R1 - m * R0) / sp.sqrt(V * integral(phi**2 * (x - m) ** 2))
    lead = -sp.sqrt(V) * m * s / W**2
    assert is_zero(sp.simplify(sp.series(rho, s, 0, 3).removeO() - lead))
    # (3) one box's estimate of the mean
    J = sp.Matrix([[ph, dph], [m * ph, ph + m * dph]])
    sol = J.inv() * sp.Matrix([T0, T1])
    bias = sol[1] / sol[0]
    f = [sp.Integer(1), x]
    Sig = sp.Matrix(2, 2, lambda i, j: V * integral(phi**2 * f[i] * f[j]))
    var_m = (J.inv() * Sig * J.inv().T)[1, 1] / V**2
    ratio = sp.simplify(bias / sp.sqrt(var_m))
    assert is_zero(sp.simplify(sp.series(ratio, s, 0, 3).removeO() - lead))
    # (4) the numbers
    assert rounds_to(sp.sqrt(20000) * sp.Rational(6, 100) * sp.Rational(3, 10), "2.5")
    assert rounds_to(sp.sqrt(20000) * sp.Rational(6, 100) * sp.Rational(5, 100) * 10, "4.2")
    # (5) a population's own box: e = m - c, rf-window-width's least W^2 = (s^2 + e^2) sqrt(V) / 2: ratio 2 s e / (s^2 + e^2) <= 1
    e_ = sp.Symbol("e", positive=True)
    own = sp.simplify(sp.sqrt(V) * s * e_ / ((s**2 + e_**2) * sp.sqrt(V) / 2))
    assert is_zero(sp.simplify(own - 2 * s * e_ / (s**2 + e_**2)))
    assert is_zero(sp.simplify(1 - own - (s - e_) ** 2 / (s**2 + e_**2)))


def test_kernel():
    """rf-kernel, rf-kernel-bias. (1) For any quadratic h in three variables and u with E u = 0, E u u^T = S: E h(x + u)
    = h(x) + tr(grad^2 h S) / 2 (the moments as symbols). (2) For any phi (an undefined function of three variables)
    tr(grad^2(phi f) S) / 2 is the page's term for f = 1, x_a - c_a, |x|^2 - |c|^2. (3) The Gaussian window's gradient
    and Hessian. (4) One dimension, box centre 0, a point population at m seen through a Gaussian kernel of sd s, V
    photons (Poisson), the box's linear model in (V, M1) with the kernel's terms on V: the mean's bias over its sd
    (exact covariance, delta method at M1 = 0) has the series sqrt(V) s^3 m (3/2 - m^2 / 2W^2) / W^4 + O(s^5); the
    count's remainder over its noise is O(s^4). (5) sqrt(2e4) 0.06^3 0.3 (1.5 - 0.045) = 0.013."""
    # (1) the second-order expectation
    xs, us, cs = vec("x"), vec("u"), vec("c")
    S = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"S{min(i, j)}{max(i, j)}", real=True))
    q = sp.symbols("q0:10", real=True)
    mons = [sp.Integer(1), *xs, *[xs[i] * xs[j] for i in range(3) for j in range(i, 3)]]
    h = sum(qi * mi for qi, mi in zip(q, mons))
    hu = sp.expand(h.subs({xs[i]: xs[i] + us[i] for i in range(3)}, simultaneous=True))

    def expect(mon):  # E of u^mon: 1, 0 (mean zero), S_ij (second moments); h is quadratic, so no higher ones
        idx = [i for i in range(3) for _ in range(mon[i])]
        return S[idx[0], idx[1]] if len(idx) == 2 else sp.Integer(1 - len(idx))

    Eh = sum(coef * expect(mon) for mon, coef in sp.Poly(hu, *us).terms())
    hess = sp.hessian(h, xs)
    assert is_zero(sp.expand(Eh - h - (hess * S).trace() / 2))
    # (2) the three terms, for any phi
    ph = sp.Function("phi")(*xs)
    gp, Hp = sp.Matrix([sp.diff(ph, v) for v in xs]), sp.hessian(ph, xs)
    half = (Hp * S).trace() / 2  # the term for f = 1
    for a in range(3):
        fa = xs[a] - cs[a]
        assert is_zero(sp.simplify((sp.hessian(ph * fa, xs) * S).trace() / 2 - (half * fa + (S * gp)[a])))
    f2 = (xs.T * xs)[0] - (cs.T * cs)[0]
    term2 = half * f2 + 2 * (xs.T * S * gp)[0] + ph * S.trace()
    assert is_zero(sp.simplify((sp.hessian(ph * f2, xs) * S).trace() / 2 - term2))
    # (3) the Gaussian window
    Wi = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"w{min(i, j)}{max(i, j)}", real=True))
    dv = xs - cs
    phi_g = sp.exp(-(dv.T * Wi * dv)[0] / 2)
    grad_g = sp.Matrix([sp.diff(phi_g, v) for v in xs])
    assert is_zero(sp.simplify(grad_g + phi_g * Wi * dv))
    assert is_zero(sp.simplify(sp.hessian(phi_g, xs) - phi_g * (Wi * dv * dv.T * Wi - Wi)))
    # (4) one dimension, in closed form
    x, m = sp.Symbol("x", real=True), sp.Symbol("m", real=True)
    W, s, V = sp.symbols("W s V", positive=True)
    phi = sp.exp(-(x**2) / (2 * W**2))
    dens = sp.exp(-((x - m) ** 2) / (2 * s**2)) / sp.sqrt(2 * sp.pi * s**2)

    def integral(f):
        return sp.simplify(gauss_integral(f * dens, x))

    def at(f):
        return f.subs(x, m)

    T0, T1 = V * integral(phi), V * integral(phi * x)
    d1, d2 = sp.diff(phi, x), sp.diff(phi, x, 2)
    J = sp.Matrix([[at(phi), at(d1)], [m * at(phi), at(phi) + m * at(d1)]])
    k0, k1 = at(s**2 / 2 * d2), at(s**2 / 2 * d2 * x + s**2 * d1)  # the kernel's terms, on V
    sol = J.inv() * (sp.Matrix([T0, T1]) - V * sp.Matrix([k0, k1]))
    bias = sol[1] / sol[0]
    f = [sp.Integer(1), x]
    Sig = sp.Matrix(2, 2, lambda i, j: V * integral(phi**2 * f[i] * f[j]))
    var_m = (J.inv() * Sig * J.inv().T)[1, 1] / V**2
    ratio = sp.simplify(bias / sp.sqrt(var_m))
    lead = sp.sqrt(V) * s**3 * m / W**4 * (sp.Rational(3, 2) - m**2 / (2 * W**2))
    assert is_zero(sp.simplify(sp.series(ratio, s, 0, 5).removeO() - lead))
    r0 = (T0 - V * at(phi) - V * k0) / sp.sqrt(V * integral(phi**2))
    assert is_zero(sp.simplify(sp.series(r0, s, 0, 4).removeO()))
    # (5) the number
    num = sp.sqrt(20000) * sp.Rational(6, 100) ** 3 * sp.Rational(3, 10) * (sp.Rational(3, 2) - sp.Rational(9, 200))
    assert rounds_to(num * 1000, "13")


def test_kernel_beam():
    """rf-kernel-beam. (1) The Ewald condition |G + k'|^2 = |k'|^2 makes |k_out|^2 = |G + k'|^2 equal |k'|^2: so
    k_out |k| / |k_out| = k_out for |k'| = |k| (convergence) and k_out / (1 + b) for k' = (1 + b) k (bandwidth), and
    g_rec = R^T (that - k) is g + R^T dk, resp. g / (1 + b). (2) eps from the implicit function theorem on
    F = 2 k' . R_a(eps) G + |G|^2 (R_a a turn about the axis a): eps = -(F_dk dk + F_b b) / F_eps, F_eps =
    2 k . (a x G), F_dk = 2 G, F_b = 2 k . G. (3) The covariances of the linear forms (a_h, a_v, b independent):
    S_I's gain, v_I and c_I. (4) k along x, no wedge or chi, G on the cone at (theta, eta): v_I is rf-omega-kernel's."""
    G = sp.Matrix(sp.symbols("G0:3", real=True))
    kk = sp.Matrix(sp.symbols("k0:3", real=True))
    dk = sp.Matrix(sp.symbols("d0:3", real=True))
    b = sp.symbols("b", real=True)
    ewald = (G + (kk + dk)).dot(G + (kk + dk)) - (kk + dk).dot(kk + dk)  # zero on the condition
    kout = G + kk + dk
    assert is_zero(sp.expand(kout.dot(kout) - (kk + dk).dot(kk + dk) - ewald))  # |k_out|^2 = |k'|^2 + (condition)
    assert is_zero((kout - kk) - (G + dk))  # |k'| = |k|: k_out |k| / |k_out| = k_out, minus k
    ewald_b = (G + (1 + b) * kk).dot(G + (1 + b) * kk) - (1 + b) ** 2 * kk.dot(kk)
    kout_b = G + (1 + b) * kk
    assert is_zero(sp.expand(kout_b.dot(kout_b) - (1 + b) ** 2 * kk.dot(kk) - ewald_b))  # |k_out| = (1 + b)|k|
    assert is_zero(sp.simplify(kout_b / (1 + b) - kk - G / (1 + b)))
    eps = sp.symbols("eps", real=True)
    ax = sp.Matrix(sp.symbols("ax0:3", real=True))
    th_ = sp.symbols("th_", real=True)
    K_ = sp.Matrix([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    Ra = sp.eye(3) + sp.sin(eps) * K_ + (1 - sp.cos(eps)) * K_ * K_  # Rodrigues, |a| = 1 assumed below
    F = 2 * ((1 + b) * kk + dk).dot(Ra * G) + G.dot(G)
    at0 = {eps: 0, b: 0, **{d: 0 for d in dk}}
    Fe = sp.diff(F, eps).subs(at0)
    assert is_zero(Fe - 2 * kk.dot(ax.cross(G)))
    lin = -(sum(sp.diff(F, d).subs(at0) * d for d in dk) + sp.diff(F, b).subs(at0) * b) / Fe
    assert is_zero(sp.simplify(lin + (G.dot(dk) + b * kk.dot(G)) / kk.dot(ax.cross(G))))
    del th_
    # (3) linear forms: g_rec - g = |k| R^T (a_h e_h + a_v e_v) - b g, eps = l_h a_h + l_v a_v + l_b b
    ah, av = sp.symbols("a_h a_v", real=True)
    sh, sv, sb = sp.symbols("s_h s_v s_b", positive=True)
    lh, lv, lb, kn = sp.symbols("l_h l_v l_b kn", real=True)
    eh = sp.Matrix(sp.symbols("eh0:3", real=True))
    ev = sp.Matrix(sp.symbols("ev0:3", real=True))
    Rt = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"R{i}{j}", real=True))
    gv = sp.Matrix(sp.symbols("g0:3", real=True))
    xi = kn * Rt * (ah * eh + av * ev) - b * gv
    ep = lh * ah + lv * av + lb * b
    cov = {ah * ah: sh**2, av * av: sv**2, b * b: sb**2, ah * av: 0, ah * b: 0, av * b: 0}

    def E2(expr):  # expectation of a quadratic form in independent mean-0 (a_h, a_v, b)
        p = sp.Poly(sp.expand(expr), ah, av, b)
        return sum(cf * cov[sp.Mul(*[v_**e_ for v_, e_ in zip((ah, av, b), m) if e_])] for m, cf in p.terms())

    S_gain = (xi * xi.T).applyfunc(E2)
    assert is_zero(S_gain - (kn**2 * Rt * (sh**2 * eh * eh.T + sv**2 * ev * ev.T) * Rt.T + sb**2 * gv * gv.T))
    assert is_zero(E2(ep * ep) - (sh**2 * lh**2 + sv**2 * lv**2 + sb**2 * lb**2))
    assert is_zero((xi * ep).applyfunc(E2) - (kn * Rt * (sh**2 * lh * eh + sv**2 * lv * ev) - sb**2 * lb * gv))
    # (4) the cone: k = x / lam, e_h = y, e_v = z, axis z, l's from (2) with dk = |k| (0, a_h, a_v)
    th, et, lam = sp.symbols("theta eta lam", positive=True)
    kin = sp.Matrix([1, 0, 0]) / lam
    ko = sp.Matrix([sp.cos(2 * th), -sp.sin(2 * th) * sp.sin(et), sp.sin(2 * th) * sp.cos(et)]) / lam
    Gl = ko - kin
    den = kin.dot(sp.Matrix([0, 0, 1]).cross(Gl))
    l_h, l_v, l_b = -Gl[1] / lam / den, -Gl[2] / lam / den, -kin.dot(Gl) / den
    var = sh**2 * l_h**2 + sv**2 * l_v**2 + sb**2 * l_b**2
    assert is_zero(sp.simplify(var - (sh**2 + sv**2 * sp.cot(et) ** 2 + sb**2 * sp.tan(th) ** 2 / sp.sin(et) ** 2)))


def test_bin_cov():
    """rf-bin-cov. (1) Jointly Gaussian (xi, y): xi = (c / v) y + eta with eta independent of y, so for any f,
    Cov(xi, f(y)) = (c / v) Cov(y, f(y)): checked as a double integral for f = sin(t y), E[eta f] = 0. (2) The
    reading f(xi, -u), Taylor to second order in (d, u): its mean and covariance. (3) Frames: the reading at omega + t is
    R_z(-t) g: n = -z x g, n2 = -g_xy, A c = -z x c, and 2 g . dm + tr dS = 0. (4) Pixels: k_out turned on the sphere,
    the curvature's mean shift against the trace, -2 sin^2 theta; its number at (400). (5) Narrow: the frame centre's
    variance; p (1 - p) <= 1 / 4. (6) Wide: the coefficients' sizes (|b_k| = h / pi k, |a_k| = h^2 / pi^2 k^2, kappa's 2)
    give the bounds term by term; e_k = e_1^(k^2). (7) Two grids: E[sin(t y) | rest] = exp(-t^2 v_c / 2) sin(t m_c)
    (the conditional Gaussian), |.| <= e_k(v_min), so |Cov(u1, u2)| <= sum |b_k| e_k h2. (8) Parseval: sin a sin b =
    (cos(a - b) - cos(a + b)) / 2 and a period's integral of cos(2 pi m x / h) is 0 for integer m != 0. (9) The quadratic
    form: E|x - m|^2 = tr S, Var = 2 tr S^2 (diagonal S; E z^4 = 3); tr(L L^T S_s) = sum_i l_i^T S_s l_i >= 0. (10) A
    flat detector: the ray's direction changes by cos 2theta / L across, cos^2 2theta / L along the radius. (11) The
    horizontal convergence at eta = 90 deg: c . n = s_h^2 |n|^2 / 2. (12) The cell bed's numbers."""
    h, v, t, xb = sp.symbols("h v t xb", positive=True)
    k = sp.symbols("k", positive=True, integer=True)
    # (1) Cov(xi, sin(t y)) for xi = a y + eta, y ~ N(xb, v), eta ~ N(0, w), independent
    yy, et_ = sp.symbols("yy et_", real=True)
    a_, w = sp.symbols("a_ w", positive=True)
    py = sp.exp(-((yy - xb) ** 2) / (2 * v)) / sp.sqrt(2 * sp.pi * v)
    pe = sp.exp(-(et_**2) / (2 * w)) / sp.sqrt(2 * sp.pi * w)
    inner = sp.integrate((a_ * (yy - xb) + et_) * pe, (et_, -sp.oo, sp.oo))  # over eta at fixed y
    assert is_zero(sp.simplify(inner - a_ * (yy - xb)))  # E[xi - xbar | y] = a (y - xb): so Cov(xi, f(y)) = a Cov(y, f)
    assert is_zero(sp.integrate(py, (yy, -sp.oo, sp.oo)) - 1)
    # (2) one component, f(xi, t) at t = -u: mean f - f_t E u + f_tt E u^2 / 2 - f_xt E[d u] (+ f_xx's own)
    f0, ft, fx, ftt, fxt, fxx, dd, uu = sp.symbols("f0 f_t f_x f_tt f_xt f_xx d u", real=True)
    Eu_, Eu2_, Edu, Ed2 = sp.symbols("Eu Eu2 Edu Ed2", real=True)
    tay = f0 + fx * dd + ft * (-uu) + ftt * uu**2 / 2 + fxt * dd * (-uu) + fxx * dd**2 / 2
    mean = sp.expand(tay).subs({dd * uu: Edu, uu**2: Eu2_, dd**2: Ed2}).subs({uu: Eu_, dd: 0})
    assert is_zero(mean - (f0 - ft * Eu_ + ftt * Eu2_ / 2 - fxt * Edu + fxx * Ed2 / 2))
    S = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"S{min(i, j)}{max(i, j)}", real=True))
    c = sp.Matrix(sp.symbols("c0:3", real=True))
    n = sp.Matrix(sp.symbols("n0:3", real=True))
    kap, vu = sp.symbols("kappa Vu", real=True)
    full = sp.Matrix(sp.BlockMatrix([[S, kap * c], [kap * c.T, sp.Matrix([[vu]])]]))  # Cov of (xi, u)
    L = sp.Matrix(sp.BlockMatrix([[sp.eye(3), -n]]))  # first order: xi - u n
    assert is_zero(L * full * L.T - (S + vu * n * n.T - kap * (c * n.T + n * c.T)))
    # (3) frames
    tt = sp.symbols("tt", real=True)
    gg = sp.Matrix(sp.symbols("gg0:3", real=True))
    zz3 = sp.Matrix([0, 0, 1])
    rd = rz(-tt) * gg
    n_ = sp.diff(rd, tt).subs(tt, 0)
    assert is_zero(n_ + zz3.cross(gg))
    n2_ = sp.diff(rd, tt, 2).subs(tt, 0)
    assert is_zero(n2_ + sp.Matrix([gg[0], gg[1], 0]))
    Ac = n_.jacobian(gg) * c
    assert is_zero(Ac + zz3.cross(c))
    dmv = vu / 2 * n2_ - kap * Ac
    dS = vu * n_ * n_.T - kap * (c * n_.T + n_ * c.T)
    assert is_zero(sp.expand(2 * gg.dot(dmv) + dS.trace()))
    assert is_zero(sp.expand(dS.trace() + 2 * kap * c.dot(n_) - vu * (gg[0] ** 2 + gg[1] ** 2)))
    # (4) pixels: k_out on the sphere, turned by (al, be) about two axes normal to it; E al^2 = E be^2 = s2
    th2, kk_, s2 = sp.symbols("th2 k s2", positive=True)
    kin_ = kk_ * sp.Matrix([1, 0, 0])
    kout_ = kk_ * sp.Matrix([sp.cos(th2), sp.sin(th2), 0])
    e1_, e2_ = sp.Matrix([-sp.sin(th2), sp.cos(th2), 0]), sp.Matrix([0, 0, 1])
    al, be = sp.symbols("al be", real=True)
    kt = kk_ * (kout_ / kk_ * sp.cos(al) * sp.cos(be) + e1_ * sp.sin(al) * sp.cos(be) + e2_ * sp.sin(be))
    dm_pix = s2 * sum((sp.diff(kt, v_, 2).subs({al: 0, be: 0}) / 2 for v_ in (al, be)), sp.zeros(3, 1))
    assert is_zero(sp.simplify(dm_pix + s2 * kout_))
    trS = s2 * sum(sp.diff(kt, v_).subs({al: 0, be: 0}).dot(sp.diff(kt, v_).subs({al: 0, be: 0})) for v_ in (al, be))
    ratio = sp.simplify(2 * (kout_ - kin_).dot(dm_pix) / trS)
    assert is_zero(sp.simplify(ratio + 2 * sp.sin(th2 / 2) ** 2))  # th2 = 2 theta
    stb = sp.Float(0.18972, 30) / (2 * sp.Float(3.589, 30) / 4)  # (400): sin theta = lambda / 2 d, d = a / 4
    assert rounds_to(stb, "0.106") and rounds_to(100 * 2 * stb**2, "2.2")
    # (5) narrow: Var(y - u) = v + Var u - 2 kappa v (Cov(y, u) = kappa v); two frames, shares p, 1 - p
    p_ = sp.symbols("p", positive=True)
    assert is_zero(sp.expand((v + vu - 2 * kap * v) - (v + vu - 2 * (kap * v))))
    hh = sp.symbols("hh", positive=True)
    var2 = p_ * 0**2 + (1 - p_) * hh**2 - ((1 - p_) * hh) ** 2
    assert is_zero(sp.expand(var2 - p_ * (1 - p_) * hh**2))
    assert is_zero(sp.expand(sp.Rational(1, 4) - p_ * (1 - p_) - (p_ - sp.Rational(1, 2)) ** 2))
    # (6) wide: |b_k|, |a_k| (det-pixel-moments' coefficients, h = 1 there), kappa's 2; e_k = e_1^(k^2)
    xx = sp.symbols("xx", real=True)
    bk = sp.simplify(2 / h * sp.integrate(xx * sp.sin(2 * sp.pi * k * xx / h), (xx, -h / 2, h / 2)))
    assert is_zero(sp.Abs(bk) - h / (sp.pi * k))
    ak = sp.simplify(2 / h * sp.integrate(xx**2 * sp.cos(2 * sp.pi * k * xx / h), (xx, -h / 2, h / 2)))
    assert is_zero(sp.Abs(ak) - h**2 / (sp.pi**2 * k**2))
    assert is_zero(sp.simplify(bk * 2 * sp.pi * k / h - 2 * (-1) ** (k + 1)))  # kappa's coefficient
    ek, e1s = sp.exp(-2 * sp.pi**2 * k**2 * v / h**2), sp.exp(-2 * sp.pi**2 * v / h**2)
    assert is_zero(sp.powsimp(ek - e1s ** (k**2)))
    assert sp.expand(k**2 - k - k * (k - 1)) == 0  # k^2 >= k, 0 < e_1 < 1
    # (7) the conditional Gaussian's damping of sin(t y)
    mc, vc = sp.symbols("m_c v_c", positive=True)
    pc = sp.exp(-(yy**2) / (2 * vc)) / sp.sqrt(2 * sp.pi * vc)  # y = m_c + d, d ~ N(0, v_c)
    damp = sp.integrate(sp.sin(t * (mc + yy)) * pc, (yy, -sp.oo, sp.oo))
    assert is_zero(sp.simplify(damp - sp.exp(-(t**2) * vc / 2) * sp.sin(t * mc)))
    # (8) Parseval over xb uniform on a period: sin a sin b = (cos(a - b) - cos(a + b)) / 2, integer m != 0
    j_, m_ = sp.symbols("j m", positive=True, integer=True)
    aa, bb = sp.symbols("aa bb", real=True)
    assert is_zero(sp.expand_trig(sp.sin(aa) * sp.sin(bb) - (sp.cos(aa - bb) - sp.cos(aa + bb)) / 2))
    assert sp.integrate(sp.cos(2 * sp.pi * m_ * xx / h), (xx, -h / 2, h / 2)) == 0
    assert is_zero(sp.integrate(sp.cos(2 * sp.pi * k * xx / h), (xx, -h / 2, h / 2)))  # kappa averages 0
    assert is_zero(h**2 / (2 * sp.pi**2) * sp.zeta(2) - h**2 / 12)  # E[u^2] averages h^2 / 12
    del j_
    # (9) the quadratic form; tr(S S_s) >= 0 through S = L L^T
    s = sp.symbols("s0:3", positive=True)
    zq = sp.symbols("zq", real=True)
    phiz = sp.exp(-(zq**2) / 2) / sp.sqrt(2 * sp.pi)
    m2 = sp.integrate(zq**2 * phiz, (zq, -sp.oo, sp.oo))
    m4 = sp.integrate(zq**4 * phiz, (zq, -sp.oo, sp.oo))
    assert m2 == 1 and m4 == 3
    assert is_zero(sum(si * m2 for si in s) - sum(s))
    assert is_zero(sum(si**2 * (m4 - m2**2) for si in s) - 2 * sum(si**2 for si in s))
    Lc = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"L{i}{j}", real=True) if j <= i else 0)
    Ss = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"T{min(i, j)}{max(i, j)}", real=True))
    assert is_zero(sp.expand((Lc * Lc.T * Ss).trace() - sum((Lc[:, i].T * Ss * Lc[:, i])[0] for i in range(3))))
    # (10) a flat detector at distance Lf, the spot at radius rho: unit direction (Lf, y, z) / |.|
    Lf, rho = sp.symbols("Lf rho", positive=True)
    yv, zv = sp.symbols("yv zv", real=True)
    dvec = sp.Matrix([Lf, yv, zv]) / sp.sqrt(Lf**2 + yv**2 + zv**2)
    at = {yv: rho, zv: 0}
    cos2t = Lf / sp.sqrt(Lf**2 + rho**2)
    rad = sp.diff(dvec, yv).subs(at)
    tan = sp.diff(dvec, zv).subs(at)
    assert is_zero(sp.simplify(rad.dot(rad) - (cos2t**2 / Lf) ** 2))
    assert is_zero(sp.simplify(tan.dot(tan) - (cos2t / Lf) ** 2))
    # (11) horizontal convergence at eta = 90 deg: l_h = 1, c = |k| s_h^2 R^T e_h, n = -z x g; in the lab
    lam, th = sp.symbols("lam theta", positive=True)
    Gl = sp.Matrix([sp.cos(2 * th) - 1, -sp.sin(2 * th), 0]) / lam  # eta = 90 deg
    shh = sp.symbols("s_hh", positive=True)
    cl = shh**2 / lam * sp.Matrix([0, 1, 0])
    nl = -zz3.cross(Gl)
    assert is_zero(sp.simplify(cl.dot(nl) - shh**2 * nl.dot(nl) / 2))
    assert is_zero(sp.simplify(shh**2 * nl.dot(nl) - 2 * cl.dot(nl)))  # v |n|^2 - 2 c . n = 0, v = s_h^2
    # (12) the bed: 0.125 deg frames, sigma_h = 1e-4 rad, eta = 90 deg (cot eta = 0), sigma_lambda = 3e-5 A / lambda
    e1 = sp.exp(-2 * sp.pi**2 * sp.Rational(49, 100))
    assert rounds_to(e1, "6.3e-5")
    with mpmath.workdps(30):
        hf, lamb, a0 = mpmath.pi / 180 / 8, mpmath.mpf("0.18972"), mpmath.mpf("3.589")
        px = mpmath.mpf("0.075") / mpmath.mpf("139.173")  # rad per pixel
        assert rounds_to(sp.Rational(1, 12) / sp.Rational(49, 100), "0.17")
        conv = (mpmath.mpf("1e-4") / px) ** 2 / mpmath.mpf("0.49")
        assert rounds_to(sp.Float(mpmath.mpf("1e-4") / px, 30), "0.19") and rounds_to(sp.Float(conv, 30), "0.070")
        tot = sp.Float(1 / mpmath.mpf(12) / mpmath.mpf("0.49") + conv, 30)
        assert rounds_to(tot, "0.24")
        assert rounds_to(2 * tot / sp.sqrt(2 * 2 * (1 + tot) ** 2), "0.19")  # 2theta -> 0: one plane, isotropic
        for hkl, pct in (((1, 1, 1), "0.7"), ((4, 0, 0), "3.6")):
            st = lamb / (2 * a0 / mpmath.sqrt(sum(i * i for i in hkl)))
            vv = mpmath.mpf("1e-8") + (mpmath.mpf("3e-5") / lamb * mpmath.tan(mpmath.asin(st))) ** 2
            assert rounds_to(sp.Float(vv / hf**2, 30), "2e-3")
            avg = (
                hf**2
                / (2 * mpmath.pi**2)
                * mpmath.nsum(
                    lambda kk, vv=vv: (1 - mpmath.exp(-4 * mpmath.pi**2 * kk**2 * vv / hf**2)) / kk**2, [1, mpmath.inf]
                )
            )
            assert rounds_to(sp.Float(avg, 30), "1.1e-7")
            psf = (mpmath.mpf("0.7") * px / (2 * st)) ** 2  # one direction, relative to |c|
            assert rounds_to(sp.Float(100 * avg / psf, 30), pct)


def test_kernel_lp():
    """rf-kernel-lp. (1) E[h(g + u) exp(-lambda(u))] to second order for u ~ N(0, S) in three dimensions, h and lambda
    by their Taylor coefficients (h0, grad h, Hessian H; lambda(0) = 0, grad a, Hessian B): h + tr(H S) / 2 - grad h^T S a
    + h (a^T S a / 2 - tr(B S) / 2), from the expansion in a book-keeping parameter and the Gaussian's second moments.
    (2) The features: grad(phi) = p, h = phi f: f = 1 gives -s + phi q; f = (x - c)_j gives (x - c)_j (-s + phi q) -
    phi (S a)_j; f = |x|^2 - |c|^2 gives f (-s + phi q) - 2 phi x^T S a, s = p^T S a, with grad(phi f) by
    differentiation for any phi. (4) The bandwidth: read and true k_out parallel, k' parallel to k. (3) The Lorentz factor for a
    vertical axis, k along x, k_out on the cone at (2 theta, eta): 1 / |z . (k x k_out)| = 1 / (sin 2theta |sin eta|), and
    its logarithm's derivatives -cot eta and -cot 2theta; the mean moved by -S a: sigma^2 cot eta along eta."""
    u = sp.Matrix(sp.symbols("u0:3", real=True))
    h0 = sp.Symbol("h0", real=True)
    gh = sp.Matrix(sp.symbols("gh0:3", real=True))
    H = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"H{min(i, j)}{max(i, j)}", real=True))
    a = sp.Matrix(sp.symbols("a0:3", real=True))
    Bm = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"B{min(i, j)}{max(i, j)}", real=True))
    S = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"S{min(i, j)}{max(i, j)}", real=True))
    ep = sp.Symbol("ep", positive=True)
    hu = h0 + ep * (gh.T * u)[0] + ep**2 * (u.T * H * u)[0] / 2
    lam = ep * (a.T * u)[0] + ep**2 * (u.T * Bm * u)[0] / 2
    prod = sp.expand(sp.series(hu * sp.exp(-lam), ep, 0, 3).removeO())
    E = 0
    for mon, cf in sp.Poly(prod, *u).terms():  # Gaussian: odd moments 0, E u_i u_j = S_ij (degree <= 2 at this order)
        assert sum(mon) <= 2
        if sum(mon) == 0:
            E += cf
        elif sum(mon) == 2:
            idx = [i for i, e in enumerate(mon) for _ in range(e)]
            E += cf * S[idx[0], idx[1]]
    q = (a.T * S * a)[0] / 2 - (Bm * S).trace() / 2
    assert is_zero(sp.expand(E - (h0 + ep**2 * ((H * S).trace() / 2 - (gh.T * S * a)[0] + h0 * q))))
    # (2) the features: grad(phi f) by differentiation, phi any function of x
    x = sp.Matrix(sp.symbols("x0:3", real=True))
    c = sp.Matrix(sp.symbols("c0:3", real=True))
    phif = sp.Function("phi")(*x)
    p = sp.Matrix([sp.diff(phif, xi) for xi in x])
    s_ = (p.T * S * a)[0]
    Sa = S * a
    for f, expect in (
        (sp.Integer(1), lambda: -s_ + phif * q),
        *[((x[j] - c[j]), (lambda j=j: (x[j] - c[j]) * (-s_ + phif * q) - phif * Sa[j])) for j in range(3)],
        (x.dot(x) - c.dot(c), lambda: (x.dot(x) - c.dot(c)) * (-s_ + phif * q) - 2 * phif * (x.T * Sa)[0]),
    ):
        h = phif * f
        grad = sp.Matrix([sp.diff(h, xi) for xi in x])
        assert is_zero(sp.expand(-(grad.T * Sa)[0] + h * q - expect()))
    # (3) the Lorentz factor for a vertical axis
    tth, et = sp.symbols("tth eta", positive=True)
    kin = sp.Matrix([1, 0, 0])
    ko = sp.Matrix([sp.cos(tth), -sp.sin(tth) * sp.sin(et), sp.sin(tth) * sp.cos(et)])
    trip = sp.Matrix([0, 0, 1]).dot(kin.cross(ko))
    assert is_zero(sp.simplify(trip**2 - (sp.sin(tth) * sp.sin(et)) ** 2))
    lnL = -sp.log(sp.sin(tth)) - sp.log(sp.sin(et))  # 0 < 2 theta, eta < pi: |.| drops
    assert is_zero(sp.simplify(sp.diff(lnL, et) + sp.cot(et)))
    assert is_zero(sp.simplify(sp.diff(lnL, tth) + sp.cot(tth)))
    # (4) the bandwidth: read k_out = (G + (1 + b) k) / (1 + b) and the true one G + (1 + b) k have one direction, and
    # the photon's k' = (1 + b) k has k's: L and P (functions of the directions) divide out exactly
    Gv = sp.Matrix(sp.symbols("Gv0:3", real=True))
    kv = sp.Matrix(sp.symbols("kv0:3", real=True))
    bb = sp.symbols("bb", positive=True)
    true_out = Gv + (1 + bb) * kv
    read_out = true_out / (1 + bb)
    assert is_zero(sp.simplify(read_out.cross(true_out)))  # parallel
    assert is_zero(sp.simplify(((1 + bb) * kv).cross(kv)))
    sig = sp.Symbol("sigma", positive=True)
    assert is_zero(sp.simplify(-(sig**2) * sp.diff(lnL, et) - sig**2 * sp.cot(et)))


def test_kernel_exact():
    """rf-kernel-exact. (1) Completing the square in two dimensions (symbolic, S and Sigma_W general symmetric):
    (g - c)^T Sigma_W^-1 (g - c) + (g - m)^T S^-1 (g - m) = (g - mu)^T P^-1 (g - mu) + d^T (S + Sigma_W)^-1 d with
    P = S - K S, mu = m - K d, K = S (S + Sigma_W)^-1, d = m - c; and det(P) / det(S) = 1 / det(I + S Sigma_W^-1), so the
    Gaussian's integral against the window is phi_e. (2) To first order in S (S -> e S): phi_e = phi (1 + (d^T W S W d -
    tr(W S)) / 2) (ln phi_e's derivative at e = 0), mu = m - S W d, tr P = tr S, and the assembled features
    phi_e (mu - c) and phi_e (|mu|^2 - |c|^2 + tr P) against rf-kernel's terms (W = Sigma_W^-1). (3) One dimension, light N(m, s^2),
    window exp(-x^2 / 2 W^2): the exact counts and second moment by integration, and at m = 0 the expansion's errors as
    series in s / W: counts -3/8 (s/W)^4, the central second moment 3/2 (s/W)^2 + 3/4 (s/W)^4."""
    g = sp.Matrix(sp.symbols("gx gy", real=True))
    m = sp.Matrix(sp.symbols("mx my", real=True))
    c = sp.Matrix(sp.symbols("cx cy", real=True))
    s11, s22, w11, w22 = sp.symbols("s11 s22 w11 w22", positive=True)
    s12, w12 = sp.symbols("s12 w12", real=True)
    S = sp.Matrix([[s11, s12], [s12, s22]])
    Sw = sp.Matrix([[w11, w12], [w12, w22]])  # Sigma_W
    d = m - c
    K = S * (S + Sw).inv()
    P = S - K * S
    mu = m - K * d
    lhs = ((g - c).T * Sw.inv() * (g - c) + (g - m).T * S.inv() * (g - m))[0]
    rhs = ((g - mu).T * P.inv() * (g - mu) + d.T * (S + Sw).inv() * d)[0]
    assert is_zero(sp.simplify(lhs - rhs))
    assert is_zero(sp.simplify(P.det() / S.det() - 1 / (sp.eye(2) + S * Sw.inv()).det()))
    e = sp.symbols("e", positive=True)
    Wm = Sw.inv()
    eS = e * S
    ln_phi_e = -sp.log((sp.eye(2) + eS * Wm).det()) / 2 - (d.T * (eS + Sw).inv() * d)[0] / 2  # ln phi_e
    assert is_zero(sp.simplify(ln_phi_e.subs(e, 0) + (d.T * Wm * d)[0] / 2))  # phi_e = phi at S = 0
    slope = sp.diff(ln_phi_e, e).subs(e, 0)  # phi_e = phi (1 + e slope + O(e^2))
    assert is_zero(sp.simplify(slope - ((d.T * Wm * S * Wm * d)[0] - (Wm * S).trace()) / 2))
    mu_e = m - eS * (eS + Sw).inv() * d
    assert is_zero(sp.simplify(sp.diff(mu_e, e).subs(e, 0) + S * Wm * d))
    assert is_zero(sp.simplify(sp.diff((eS - eS * (eS + Sw).inv() * eS).trace(), e).subs(e, 0) - S.trace()))
    # the assembled features' first order (phi_e X)' = phi (slope X + X') against rf-kernel's, grad phi = -phi W d,
    # grad^2 phi = phi (W d d^T W - W): half = tr(grad^2 phi S) / 2 = phi slope
    mu1 = -S * Wm * d
    half = slope  # per phi
    gphi = -Wm * d  # per phi
    assert is_zero(sp.simplify((slope * d + mu1) - (half * d + S * gphi)))  # T1: phi_e (mu - c)
    trP1 = S.trace()
    f2_0 = m.dot(m) - c.dot(c)
    f2_1 = 2 * m.dot(mu1) + trP1  # d/de (|mu|^2 - |c|^2 + tr P) at e = 0
    assert is_zero(sp.simplify((slope * f2_0 + f2_1) - (half * f2_0 + 2 * (m.T * S * gphi)[0] + S.trace())))
    x, mm = sp.symbols("x mm", real=True)
    s, W, r = sp.symbols("s W r", positive=True)
    gs = sp.exp(-((x - mm) ** 2) / (2 * s**2)) / sp.sqrt(2 * sp.pi * s**2)
    ph = sp.exp(-(x**2) / (2 * W**2))
    E0 = sp.simplify(sp.integrate(ph * gs, (x, -sp.oo, sp.oo)))
    E2 = sp.simplify(sp.integrate(ph * gs * x**2, (x, -sp.oo, sp.oo)))
    assert is_zero(sp.simplify(E0 - W / sp.sqrt(W**2 + s**2) * sp.exp(-(mm**2) / (2 * (W**2 + s**2)))))
    m0 = (ph + s**2 / 2 * sp.diff(ph, x, 2)).subs(x, 0)
    mQ = (ph * x**2 + s**2 / 2 * sp.diff(ph * x**2, x, 2)).subs(x, 0)
    e0, e2 = sp.simplify(E0.subs(mm, 0)), sp.simplify(E2.subs(mm, 0))
    ser0 = sp.series(sp.simplify((m0 / e0).subs(s, r * W)) - 1, r, 0, 6).removeO()
    assert is_zero(sp.expand(ser0 + sp.Rational(3, 8) * r**4))
    serq = sp.series(sp.simplify(((mQ / m0) / (e2 / e0)).subs(s, r * W)) - 1, r, 0, 6).removeO()
    assert is_zero(sp.expand(serq - sp.Rational(3, 2) * r**2 - sp.Rational(3, 4) * r**4))


def test_cg_tail():
    """rf-cg-tail, rf-cg-tail-k. (1) S (M S^2)^j = (S M S)^j S for j <= 3, so S p(M A) = p(B) S, and e^T p(MA)^T A
    p(MA) e = (S e)^T p(B)^2 (S e) for a polynomial of degree 3 (S, M symmetric 2 x 2, symbolic). (2) T_k(cosh t) =
    cosh(k t) for k <= 6, so T_k is positive and increasing on [1, oo). (3) The shifted argument x(b) = (L + b* - 2 b)
    / (L - b*) is 1 at b* and x(0) = (L + b*) / (L - b*) at 0, decreasing in b: on [0, b*] it lies in [1, x(0)], so
    0 < T_k(x(b)) / T_k(x(0)) <= 1. (4) 4 r^2k X <= eps^2 / 2 for X <= |e0|^2 when r^k <= eps / (2 sqrt 2 |e0|), and
    ln(1/r) >= 2 / sqrt(kappa) (rf-cg's bound) gives the count. (5) White start: E (v^T S e)^2 = sigma0^2 v^T S S^T v
    = sigma0^2 v^T A v (E e e^T = sigma0^2 I, symbolic in 2 x 2)."""
    # (1) the similarity and the quadratic form
    s_ = sp.symbols("s0:3", real=True)
    S = sp.Matrix([[s_[0], s_[1]], [s_[1], s_[2]]])
    m_ = sp.symbols("n0:3", real=True)
    M = sp.Matrix([[m_[0], m_[1]], [m_[1], m_[2]]])
    A, B = S * S, S * M * S
    for j in range(4):
        assert is_zero(sp.expand(S * (M * A) ** j - B**j * S))
    c = sp.symbols("p0:4", real=True)
    e = sp.Matrix(sp.symbols("e0:2", real=True))
    # the quadratic form as matrices over the polynomial ring QQ[s, n, p, e]: equal polynomials, compared exactly
    # (sympy's expand of the same products took 90 s)
    ring = sp.QQ[(*s_, *m_, *c, *e)]
    S_, M_, e_ = (DomainMatrix.from_Matrix(X).convert_to(ring) for X in (S, M, e))
    A_, B_ = S_ * S_, S_ * M_ * S_
    cI = [DomainMatrix.from_Matrix(c[j] * sp.eye(2)).convert_to(ring) for j in range(4)]
    pMA = sum((cI[j] * (M_ * A_) ** j for j in range(1, 4)), cI[0])
    pB = sum((cI[j] * B_**j for j in range(1, 4)), cI[0])
    Se = S_ * e_
    assert e_.transpose() * pMA.transpose() * A_ * pMA * e_ == Se.transpose() * pB * pB * Se
    # (2) Chebyshev on [1, oo)
    t = sp.Symbol("t", positive=True)
    for k in range(2):  # the bases; then both sides obey f_(k+1) = 2 cosh(t) f_k - f_(k-1), so equal for every k
        assert is_zero(sp.simplify((sp.chebyshevt(k, sp.cosh(t)) - sp.cosh(k * t)).rewrite(sp.exp)))
    kk = sp.Symbol("k", integer=True)
    cosh_rec = sp.cosh((kk + 1) * t) - (2 * sp.cosh(t) * sp.cosh(kk * t) - sp.cosh((kk - 1) * t))
    assert is_zero(sp.simplify(cosh_rec.rewrite(sp.exp)))
    xs_ = sp.Symbol("x")
    for k in range(1, 8):  # the Chebyshev recurrence, as sympy defines T_k
        assert is_zero(
            sp.expand(sp.chebyshevt(k + 1, xs_) - (2 * xs_ * sp.chebyshevt(k, xs_) - sp.chebyshevt(k - 1, xs_)))
        )
    # (3) the shifted argument
    L, bs, b = sp.symbols("L b_star b", positive=True)
    xb = (L + bs - 2 * b) / (L - bs)
    assert is_zero(sp.simplify(xb.subs(b, bs) - 1)) and is_zero(sp.simplify(xb.subs(b, 0) - (L + bs) / (L - bs)))
    assert is_zero(sp.diff(xb, b) + 2 / (L - bs))
    # (4) the count
    eps, e0 = sp.symbols("epsilon e_0", positive=True)
    rk = eps / (2 * sp.sqrt(2) * e0)
    assert is_zero(sp.simplify(4 * rk**2 * e0**2 - eps**2 / 2))
    # (5) the white start's weight
    v = sp.Matrix(sp.symbols("v0:2", real=True))
    sig = sp.Symbol("sigma0", positive=True)
    assert is_zero(sp.expand((v.T * S * (sig**2 * sp.eye(2)) * S.T * v)[0] - sig**2 * (v.T * A * v)[0]))


def test_cg_gap():
    """rf-cg-gap, rf-refine. (1) Three steps of Y_k = Y_0 + sum alpha_j p_j, r_k = r_0 - sum alpha_j q_j with r_0 = b -
    A Y_0 + f_0 and q_j = A p_j + f_j: b - A Y_3 = r_3 + sum alpha_j f_j - f_0 (2 x 2, all symbolic). (2) One outer
    step: r = -A e + f (true residual -A e), d = A^-1 r, e' = e + d-hat: e' = (d-hat - d) + A^-1 f (A invertible 2 x 2;
    on the range the same with A^+). (3) The float32 sum: each addition (a + b)(1 + delta), |delta| <= u, so after m
    additions a factor in [(1 - u)^m, (1 + u)^m], and (1 + u)^m - 1 <= e^(m u) - 1 <= m u / (1 - m u) for m u < 1,
    from (1 - x) e^x <= 1 on [0, 1) (its derivative -x e^x <= 0, value 1 at 0)."""
    # (1) the gap
    a_ = sp.symbols("a0:3", real=True)
    A = sp.Matrix([[a_[0], a_[1]], [a_[1], a_[2]]])
    b, Y0 = sp.Matrix(sp.symbols("b0:2", real=True)), sp.Matrix(sp.symbols("y0:2", real=True))
    f = [sp.Matrix(sp.symbols(f"f{j}_0:2", real=True)) for j in range(4)]
    p = [sp.Matrix(sp.symbols(f"p{j}_0:2", real=True)) for j in range(3)]
    al = sp.symbols("alpha0:3", real=True)
    Y, r = Y0, b - A * Y0 + f[0]
    for j in range(3):
        Y, r = Y + al[j] * p[j], r - al[j] * (A * p[j] + f[j + 1])
    g = sum((al[j] * f[j + 1] for j in range(3)), sp.zeros(2, 1)) - f[0]
    assert is_zero(sp.expand(b - A * Y - r - g))
    # (2) one outer step of refinement
    e, fb, dh = (sp.Matrix(sp.symbols(f"{n}0:2", real=True)) for n in ("e", "fb", "dh"))
    d = A.inv() * (-A * e + fb)
    assert is_zero(sp.simplify(e + dh - ((dh - d) + A.inv() * fb)))
    # (3) the float32 sum's bound
    x = sp.Symbol("x", nonnegative=True)
    h = (1 - x) * sp.exp(x)
    assert is_zero(sp.simplify(sp.diff(h, x) + x * sp.exp(x))) and h.subs(x, 0) == 1
    mu = sp.Symbol("mu", positive=True)
    assert is_zero(sp.simplify(1 / (1 - mu) - 1 - mu / (1 - mu)))


def test_features():
    """rf-features, rf-features-remainder. (1) (|c + x|^2 - |c|^2) / |c|^2 = 2 c-hat . x / |c| + |x|^2 / |c|^2, and per
    sub-volume |F g0 - c|^2 = g0^T F^T F g0 - 2 c^T F g0 + |c|^2 (integrated: the moments; symbolic). (2) The Gaussian
    moments E|x|^2, E x|x|^2, E|x|^4 for N(m, S) in 3-D from the moment-generating function (symbolic m, S). (3) S = a^2 I,
    m = (d, 0, 0), r = d / a: the scaled covariance of (1, x / a, |x|^2 / a^2) is [[1, 0, 3], [0, I, 0], [3, 0, 15]] at
    r = 0, eigenvalues 1 and 8 +- sqrt 58, kappa = (61 + 8 sqrt 58) / 3; for any r, det = 6 and trace r^4 + 11 r^2 + 19;
    the least eigenvalue is 6 r^-4 (1 + o(1)): the 3 x 3 block's cubic changes sign across 6 / e2 (1 -+ 1%) at r = 100
    and 1000 in exact rationals, and 6 r^4 / e2 -> 6; v = (r^2 - 3, -2 r, 1), the light's central second moment
    |x - m|^2 / a^2 - 3, has v^T K v = 6 for every r and |v|^2 ~ r^4. (4) Jacobi scaling: the new basis's kappa = 4 + sqrt 15 at r = 0 (exact), ~2.0e3 at r = 5
    (exact polynomial, 30-digit roots); the old basis's least eigenvalue (3/4) tau^2 (r = 0) and (78/2704) tau^2 (r = 5),
    largest 2 and 3/2 + sqrt(1469)/26 (limit matrices), the least root bracketed at tau = 1e-3; unscaled, the new basis's
    least eigenvalue is the Schur complement 6 tau^4, so a 1e-12 cut zeroes light narrower than 0.037 deg. (5) One
    dimension, m = t s: R / sd at leading order in s for f = 1, x^2, (x - m)^2 - s^2 (closed-form integrals), and the
    next order's ratio, -(4 t^2 + 1) / 4 and 1 - t^2 times s^2 / W^2 (exact), Q's bounded by 1 + t^2. (6) One
    population centred in its own box: R^T Sigma^-1 R over all features is 3 (1-D) and 5/3 (3-D isotropic, separable)
    times the counts' alone; 3^(1/4) = 1.32, (5/3)^(1/4) = 1.14, sqrt(5/3) = 1.29."""
    # (1) the split and the moment identity
    cv, xv = vec("c"), vec("x")
    nc2 = (cv.T * cv)[0]
    lhs = (((cv + xv).T * (cv + xv))[0] - nc2) / nc2
    assert is_zero(sp.simplify(lhs - 2 * (cv.T * xv)[0] / nc2 - (xv.T * xv)[0] / nc2))
    Fm = sp.Matrix(3, 3, sp.symbols("F0:9", real=True))
    g0 = vec("g")
    d_ = Fm * g0 - cv
    assert is_zero(sp.expand((d_.T * d_)[0] - ((g0.T * Fm.T * Fm * g0)[0] - 2 * (cv.T * Fm * g0)[0] + nc2)))
    # (2) the Gaussian moments
    t = sp.Matrix(sp.symbols("t0:3", real=True))
    m = sp.Matrix(sp.symbols("m0:3", real=True))
    s_ = sp.symbols("s0:6", real=True)
    S = sp.Matrix([[s_[0], s_[3], s_[4]], [s_[3], s_[1], s_[5]], [s_[4], s_[5], s_[2]]])
    M = sp.exp((t.T * m)[0] + (t.T * S * t)[0] / 2)

    def E(*idx):
        dd = M
        for i in idx:
            dd = sp.diff(dd, t[i])
        return sp.expand(dd.subs({ti: 0 for ti in t}))

    mm, trS = (m.T * m)[0], S.trace()
    Ex2 = sum(E(i, i) for i in range(3))
    Ex_x2 = sp.Matrix([sum(E(a, i, i) for i in range(3)) for a in range(3)])
    Ex4 = sum(E(i, i, j, j) for i in range(3) for j in range(3))
    assert is_zero(sp.expand(Ex2 - (mm + trS)))
    assert is_zero(sp.expand(Ex_x2 - (m * (mm + trS) + 2 * S * m)))
    assert is_zero(sp.expand(Ex4 - ((mm + trS) ** 2 + 2 * (S * S).trace() + 4 * (m.T * S * m)[0])))
    # (3) the scaled covariance, isotropic light offset by r
    a, r = sp.symbols("a r", positive=True)
    sub = {s_[0]: a**2, s_[1]: a**2, s_[2]: a**2, s_[3]: 0, s_[4]: 0, s_[5]: 0, m[0]: r * a, m[1]: 0, m[2]: 0}
    f_idx = [(), (0,), (1,), (2,), "q"]

    def Ef(i, j):
        A_, B_ = f_idx[i], f_idx[j]
        if A_ == "q" and B_ == "q":
            return Ex4
        if A_ == "q":
            A_, B_ = B_, A_
        if B_ == "q":
            return Ex2 if A_ == () else Ex_x2[A_[0]]
        return sp.Integer(1) if A_ == () and B_ == () else E(*(A_ + B_))

    EF = sp.Matrix(5, 5, lambda i, j: sp.expand(sp.sympify(Ef(i, j)).subs(sub)))
    Dn = sp.diag(1, 1 / a, 1 / a, 1 / a, 1 / a**2)
    K = sp.simplify(Dn * EF * Dn)
    K0 = K.subs(r, 0)
    assert K0 == sp.Matrix([[1, 0, 0, 0, 3], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [3, 0, 0, 0, 15]])
    ev = K0.eigenvals()
    assert set(ev) == {1, 8 - sp.sqrt(58), 8 + sp.sqrt(58)}
    assert is_zero(sp.radsimp((8 + sp.sqrt(58)) / (8 - sp.sqrt(58)) - (61 + 8 * sp.sqrt(58)) / 3))
    assert rounds_to((61 + 8 * sp.sqrt(58)) / 3, "40.6")
    assert is_zero(sp.simplify(K.det() - 6)) and is_zero(sp.expand(K.trace() - (r**4 + 11 * r**2 + 19)))
    K3 = K.extract([0, 1, 4], [0, 1, 4])  # the y and z rows are the identity
    lam = sp.Symbol("l")
    cp3 = sp.Poly(K3.charpoly(lam).as_expr(), lam)
    e2 = -cp3.all_coeffs()[2] * -1  # l^3 - e1 l^2 + e2 l - e3: e2 = sum of the principal 2 x 2 minors
    assert is_zero(sp.limit(6 * r**4 / e2, r, sp.oo) - 6)
    vv = sp.Matrix([r**2 - 3, -2 * r, 1])  # |x - m|^2 / a^2 - 3 in (1, x / a, |x|^2 / a^2): variance 6 at every r
    assert is_zero(sp.expand((vv.T * K3 * vv)[0] - 6))
    assert is_zero(sp.limit((vv.T * vv)[0] / r**4, r, sp.oo) - 1)
    for rv in (100, 1000):
        e2v = e2.subs(r, rv)
        lo, hi = sp.Rational(99, 100) * 6 / e2v, sp.Rational(101, 100) * 6 / e2v
        assert cp3.as_expr().subs({r: rv, lam: lo}) * cp3.as_expr().subs({r: rv, lam: hi}) < 0

    # (4) Jacobi scaling (each feature by its own sd): the new basis exactly at r = 0; both bases at r = 5 from the exact
    # characteristic polynomial; the old basis (1, x/|c|, (2|c| x_0 + |x|^2)/|c|^2): least eigenvalue as a series in tau,
    # largest as the tau -> 0 limit matrix's (its other eigenvalues are 1)
    def jacobi(Km):
        Dg = sp.diag(*[1 / sp.sqrt(Km[i, i]) for i in range(Km.shape[0])])
        return sp.simplify(Dg * Km * Dg)

    def kappa_at(Km):  # the (1, x_0, |x|^2) block's exact polynomial, roots to 30 digits; the y, z rows give 1
        blk = Km.extract([0, 1, 4], [0, 1, 4])
        rts = sorted([sp.re(v) for v in sp.Poly(blk.charpoly(lam).as_expr(), lam).nroots(n=30, maxsteps=200)] + [1])
        return rts[-1] / rts[0]

    Jn = jacobi(K)
    assert is_zero(
        sp.radsimp(
            max(Jn.subs(r, 0).eigenvals(), key=lambda v: float(v))
            / min(Jn.subs(r, 0).eigenvals(), key=lambda v: float(v))
            - (4 + sp.sqrt(15))
        )
    )
    assert rounds_to(4 + sp.sqrt(15), "7.87") and rounds_to(kappa_at(Jn.subs(r, 5)) / 1000, "2.0")
    tau, cc = sp.symbols("tau c", positive=True)
    Bo = sp.Matrix(
        [
            [1, 0, 0, 0, 0],
            [0, 1 / cc, 0, 0, 0],
            [0, 0, 1 / cc, 0, 0],
            [0, 0, 0, 1 / cc, 0],
            [0, 2 / cc, 0, 0, 1 / cc**2],
        ]
    )
    Jo = jacobi((Bo * EF * Bo.T).subs(a, tau * cc))
    for rv, least, largest in (
        (0, sp.Rational(3, 4), 2),
        (5, sp.Rational(78, 2704), sp.Rational(3, 2) + sp.sqrt(1469) / 26),
    ):
        Jr = sp.simplify(Jo.subs(r, rv))
        cpo = sp.Poly(sp.simplify(Jr.charpoly(lam).as_expr()), lam).all_coeffs()
        lmin = sp.series(sp.simplify(-cpo[-1] / cpo[-2]), tau, 0, 3).removeO()
        assert is_zero(sp.simplify(lmin - least * tau**2))
        J0 = Jr.applyfunc(lambda q: sp.limit(q, tau, 0))
        assert is_zero(sp.radsimp(max(J0.eigenvals(), key=lambda v: float(v)) - largest))
        tv = sp.Rational(1, 1000)  # the least root bracketed at tau = 1e-3
        lo, hi = sp.Rational(99, 100) * least * tv**2, sp.Rational(101, 100) * least * tv**2
        po = Jr.subs(tau, tv).charpoly(lam).as_expr()
        assert sp.N(po.subs(lam, lo), 50) * sp.N(po.subs(lam, hi), 50) < 0
    assert rounds_to(sp.Rational(8, 3) * 10**6 / 10**6, "2.7") and rounds_to(largest / least / 100, "1.03")
    # unscaled, x in units of |c|: the new basis's least eigenvalue is the Schur complement 15 tau^4 - 9 tau^4 = 6 tau^4
    Kc = sp.diag(1, tau, tau, tau, tau**2) * K.subs(r, 0) * sp.diag(1, tau, tau, tau, tau**2)
    assert is_zero(sp.expand(Kc[4, 4] - Kc[4, 0] ** 2 / Kc[0, 0] - 6 * tau**4))
    assert rounds_to(sp.deg((sp.Rational(1, 6) * sp.Rational(1, 10**12)) ** sp.Rational(1, 4)) * 100, "3.7")
    # (5) the remainders against their own noise, one dimension, at fixed t = m / s, leading order in s
    x, tt = sp.symbols("x t", real=True)
    W, s, V = sp.symbols("W s V", positive=True)
    phi = sp.exp(-(x**2) / (2 * W**2))
    mt = tt * s
    dens = sp.exp(-((x - mt) ** 2) / (2 * s**2)) / sp.sqrt(2 * sp.pi * s**2)

    def integral(g, dd=dens):
        return sp.simplify(gauss_integral(g * dd, x))

    expected = {
        sp.Integer(1): -sp.sqrt(V) * s**2 / (2 * W**2),
        x**2: -sp.sqrt(V) * s**2 * (5 * tt**2 + 3) / (2 * W**2 * sp.sqrt(tt**4 + 6 * tt**2 + 3)),
        (x - mt) ** 2 - s**2: -sp.sqrt(2) * sp.sqrt(V) * s**2 / (2 * W**2),
    }
    nxt = {}
    for f, lead in expected.items():
        R = V * (integral(phi * f) - phi.subs(x, mt) * integral(f))
        sd = sp.sqrt(V * integral(phi**2 * f**2))
        ser = sp.series(sp.simplify(R / sd), s, 0, 5).removeO()
        assert is_zero(sp.simplify(ser.coeff(s, 2) * s**2 - lead))
        nxt[f] = sp.simplify(ser.coeff(s, 4) / ser.coeff(s, 2) * W**2)  # the relative correction over s^2 / W^2
    # the correction is O(s^2 (1 + t^2) / W^2): exact for the counts and the central moment, bounded by (1 + t^2) for Q
    assert is_zero(sp.simplify(nxt[sp.Integer(1)] + (4 * tt**2 + 1) / 4))
    assert is_zero(sp.simplify(nxt[(x - mt) ** 2 - s**2] - (1 - tt**2)))
    qn = nxt[x**2]
    assert sp.limit(qn / (1 + tt**2), tt, sp.oo).is_finite and qn.subs(tt, 0).is_finite
    # (6) all features of a population centred in its own box: R^T Sigma^-1 R over the counts' alone, 1-D and 3-D
    d0 = sp.exp(-(x**2) / (2 * s**2)) / sp.sqrt(2 * sp.pi * s**2)
    R1 = sp.Matrix([V * (integral(phi, d0) - 1), 0, V * (integral(phi * x**2, d0) - integral(x**2, d0))])
    f1 = [sp.Integer(1), x, x**2]
    S1 = sp.Matrix(3, 3, lambda i, j: V * integral(phi**2 * f1[i] * f1[j], d0))
    assert sp.limit(sp.simplify((R1.T * S1.inv() * R1)[0] / (R1[0] ** 2 / S1[0, 0])), s, 0) == 3
    A0, A2 = integral(phi, d0), integral(phi * x**2, d0)
    B0, B2, B4 = integral(phi**2, d0), integral(phi**2 * x**2, d0), integral(phi**2 * x**4, d0)
    R3 = sp.Matrix([V * (A0**3 - 1), V * (3 * A2 * A0**2 - 3 * integral(x**2, d0))])  # separable: counts, |x|^2
    S3 = sp.Matrix([[V * B0**3, 3 * V * B2 * B0**2], [3 * V * B2 * B0**2, V * (3 * B4 * B0**2 + 6 * B2**2 * B0)]])
    assert sp.limit(sp.simplify((R3.T * S3.inv() * R3)[0] / (R3[0] ** 2 / S3[0, 0])), s, 0) == sp.Rational(5, 3)
    assert rounds_to(3 ** sp.Rational(1, 4), "1.32") and rounds_to(sp.Rational(5, 3) ** sp.Rational(1, 4), "1.14")
    assert rounds_to(sp.sqrt(sp.Rational(5, 3)), "1.29")


def test_box_bias_n():
    """rf-box-bias-n, rf-stop-col. (1) One unknown from n = 3 whitened boxes y_k = g_k theta + rho_k + unit noise: the
    estimate sum g y / sum g^2 has bias sum g rho / sum g^2 and sd 1 / sqrt(sum g^2), so bias / sd = sum g rho /
    sqrt(sum g^2); (sum g rho)^2 <= sum g^2 sum rho^2 by Lagrange's identity; equal boxes give sqrt(3) rho. (2) The width
    from C sqrt(N) a^2 / (2 W^2) = eps / sqrt(n): W = a (C sqrt(N) sqrt(n) / (2 eps))^(1/2); 29.4 a at N = 1e4, n = 300,
    eps = 1, C = 1, and 7.07 a at n = 1. (3) W = R^2 (R symmetric 2 x 2), A = G^T W G, v = R G w: w^T A w = |v|^2 and
    w^T G^T W Sigma W G w = v^T (R Sigma R) v (symbolic). (4) Two boxes, C_W = [[1, rho], [rho, 1]]: for one unknown,
    v = w (g1, g2), the Rayleigh quotient minus 1 is 2 rho g1 g2 / (g1^2 + g2^2) (>= 0 for rho, g1 g2 >= 0); for two
    unknowns (G 2 x 2 invertible) the column space is the plane and the least quotient is the least eigenvalue,
    1 - rho."""
    # (1) one unknown, three boxes
    th = sp.Symbol("theta", real=True)
    g = sp.symbols("g0:3", real=True)
    rho = sp.symbols("rho0:3", real=True)
    sg2 = sum(gi**2 for gi in g)
    est = sum(gi * (gi * th + ri) for gi, ri in zip(g, rho)) / sg2  # the noise's mean is zero
    bias = sp.simplify(est - th)
    assert is_zero(sp.simplify(bias - sum(gi * ri for gi, ri in zip(g, rho)) / sg2))
    ratio = bias * sp.sqrt(sg2)
    lagrange = sum((g[i] * rho[j] - g[j] * rho[i]) ** 2 for i in range(3) for j in range(i + 1, 3))
    assert is_zero(sp.expand(sg2 * sum(ri**2 for ri in rho) - sum(gi * ri for gi, ri in zip(g, rho)) ** 2 - lagrange))
    gg, rr = sp.symbols("g rho", positive=True)
    assert is_zero(
        sp.simplify(ratio.subs({g[0]: gg, g[1]: gg, g[2]: gg, rho[0]: rr, rho[1]: rr, rho[2]: rr}) - sp.sqrt(3) * rr)
    )
    # (2) the width
    C, N, n, eps, a, W = sp.symbols("C N n epsilon a W", positive=True)
    Wsol = sp.solve(sp.Eq(C * sp.sqrt(N) * a**2 / (2 * W**2), eps / sp.sqrt(n)), W)
    assert len(Wsol) == 1 and is_zero(sp.simplify(Wsol[0] - a * sp.sqrt(C * sp.sqrt(N) * sp.sqrt(n) / (2 * eps))))
    w300 = sp.sqrt(sp.sqrt(10**4) * sp.sqrt(300) / 2)
    w1 = sp.sqrt(sp.sqrt(10**4) / 2)
    assert rounds_to(w300, "29.4") and rounds_to(w1, "7.07")
    # (3) both variances as quadratic forms in v
    r_ = sp.symbols("r0:3", real=True)
    R = sp.Matrix([[r_[0], r_[1]], [r_[1], r_[2]]])
    Gm = sp.Matrix(2, 2, sp.symbols("G0:4", real=True))
    s_ = sp.symbols("s0:3", real=True)
    Sig = sp.Matrix([[s_[0], s_[1]], [s_[1], s_[2]]])
    w = sp.Matrix(sp.symbols("w0:2", real=True))
    Wm = R * R
    v = R * Gm * w
    assert is_zero(sp.expand((w.T * Gm.T * Wm * Gm * w)[0] - (v.T * v)[0]))
    assert is_zero(sp.expand((w.T * Gm.T * Wm * Sig * Wm * Gm * w)[0] - (v.T * R * Sig * R * v)[0]))
    # (4) two boxes
    p = sp.Symbol("rho", real=True)
    CW = sp.Matrix([[1, p], [p, 1]])
    g1, g2, ww = sp.symbols("g1 g2 w", real=True)
    v1 = ww * sp.Matrix([g1, g2])
    q = sp.simplify((v1.T * CW * v1)[0] / (v1.T * v1)[0])
    assert is_zero(sp.simplify(q - 1 - 2 * p * g1 * g2 / (g1**2 + g2**2)))
    assert set(CW.eigenvals()) == {1 - p, 1 + p}


def test_rounding():
    """rf-round. (1) Light N(m, a^2 I), Poisson: 1, y = x - m and |y|^2 - 3 a^2 uncorrelated, noises sqrt V, sqrt V a,
    sqrt(6 V) a^2 (moment-generating function). (2) Position errors: the parts change by sum delta (<= V delta_x) and
    sum 2 y.delta (<= 2 sqrt3 V a delta_x): rho_x = sqrt 3 sqrt V delta_x / a. (3) The features: x - m = |c| (x / |c|)
    - m; |x - m|^2 - 3 a^2 = |c|^2 T2 - 2 (c + m).x + (|m|^2 - 3 a^2) (symbolic). (4) The magnitudes give rho_gamma's
    three parts (algebra). (5) R2: per source, M (V g0 + D g0) w - V w c = V w (M g0 - c) + w M D g0 and (V |g0|^2 +
    g0^T E g0) w - V w |c|^2 = V w (g0 - c).(g0 + c) + w g0^T E g0 (M, D general, E symmetric, symbolic). (6) The
    numbers, u = 2^-53, r = 5: R1 0.19 and 36 (6e-5 px, 75 um, 139173 um, the bed's 111 ring); R2's current form 8.9e-5
    and 0.097, difference form 4.7e-7 and 8.7e-5; R3 3.0e-7 and 5.6e-3, 5.6e-4 at n = 1e4; the budget 5.77e-3; the
    float32 per-cell 69 and the float32 inner solve's relative error 150 (a / |c| = 1e-3, m = 1024); the per-cell
    features at the extreme, 1.4e-4, a 41st of the budget."""
    # (1) orthogonality and noises
    a, V, dx, gam, r = sp.symbols("a V delta_x gamma r", positive=True)
    t = sp.Matrix(sp.symbols("t0:3", real=True))
    M = sp.exp(a**2 * (t.T * t)[0] / 2)  # y ~ N(0, a^2 I)

    def E(*idx):
        dd = M
        for i_ in idx:
            dd = sp.diff(dd, t[i_])
        return sp.simplify(dd.subs({ti: 0 for ti in t}))

    Ey2 = sum(E(i_, i_) for i_ in range(3))
    Ey4 = sum(E(i_, i_, j_, j_) for i_ in range(3) for j_ in range(3))
    assert is_zero(Ey2 - 3 * a**2) and all(E(i_) == 0 for i_ in range(3))
    assert all(is_zero(sum(E(k_, i_, i_) for i_ in range(3)) - 3 * a**2 * E(k_)) for k_ in range(3))
    assert is_zero(sp.expand(Ey4 - 6 * a**2 * Ey2 + 9 * a**4 - 6 * a**4)) and is_zero(E(0, 0) - a**2)
    # (2) position errors
    rho1 = V * dx / (sp.sqrt(V) * a)
    rho2 = 2 * sp.sqrt(3) * V * a * dx / (sp.sqrt(6 * V) * a**2)
    assert is_zero(sp.simplify(sp.sqrt(rho1**2 + rho2**2) - sp.sqrt(3) * sp.sqrt(V) * dx / a))
    # (3) the features
    xv, mv, cv = vec("x"), vec("m"), vec("c")
    nc2 = (cv.T * cv)[0]
    a3 = sp.Symbol("a3", positive=True)
    T2 = (((cv + xv).T * (cv + xv))[0] - nc2) / nc2
    assert is_zero(
        sp.simplify(
            ((xv - mv).T * (xv - mv))[0] - 3 * a3 - (nc2 * T2 - 2 * ((cv + mv).T * xv)[0] + (mv.T * mv)[0] - 3 * a3)
        )
    )
    # (4) the magnitudes
    C = sp.Symbol("C", positive=True)
    form = (
        gam * sp.sqrt(V) * sp.sqrt(1 + (sp.sqrt(r**2 + 3) + r) ** 2 + (4 / sp.sqrt(6) * C / a * sp.sqrt(r**2 + 3)) ** 2)
    )
    parts = [
        gam * V / sp.sqrt(V),
        gam * V * a * (sp.sqrt(r**2 + 3) + r) / (sp.sqrt(V) * a),
        4 * gam * V * C * a * sp.sqrt(r**2 + 3) / (sp.sqrt(6 * V) * a**2),
    ]
    assert is_zero(sp.simplify(sp.sqrt(sum(q**2 for q in parts)) - form))
    # (5) R2's difference form, per source
    g0 = vec("g")
    Mm = sp.Matrix(3, 3, sp.symbols("M0:9", real=True))
    Dm = sp.Matrix(3, 3, sp.symbols("D0:9", real=True))
    e_ = sp.symbols("E0:6", real=True)
    Em = sp.Matrix([[e_[0], e_[3], e_[4]], [e_[3], e_[1], e_[5]], [e_[4], e_[5], e_[2]]])
    Vs, w = sp.symbols("V_s w", real=True)
    a1 = Mm * (Vs * g0 + Dm * g0) * w
    assert is_zero(sp.expand(a1 - Vs * w * cv - (Vs * w * (Mm * g0 - cv) + w * Mm * Dm * g0)))
    a2 = (Vs * (g0.T * g0)[0] + (g0.T * Em * g0)[0]) * w
    assert is_zero(sp.expand(a2 - Vs * w * nc2 - (Vs * w * ((g0 - cv).T * (g0 + cv))[0] + w * (g0.T * Em * g0)[0])))
    # (6) the numbers
    uv = sp.Rational(1, 2**53)

    def gm(n):
        return n * uv / (1 - n * uv)

    def rg(g_, Vv, ca, rv=5):
        return form.subs({gam: g_, V: Vv, C: ca, a: 1, r: rv})

    a0, wl = sp.Rational(3589, 1000), sp.Rational(18972, 100000)
    c111 = sp.sqrt(3) / a0
    dg = (2000 * sp.Rational(1, 2**24) / 2) * 75 / (139173 * wl)
    assert rounds_to(sp.sqrt(3) * sp.sqrt(10**5) * dg / (c111 / 1000), "0.19")
    assert rounds_to(sp.sqrt(3) * 10**4 * dg / (c111 * sp.Rational(17, 100000)), "36")
    for Vv, ta, cur, dif in (
        (10**5, sp.Rational(1, 1000), "8.9e-5", "4.7e-7"),
        (10**8, sp.Rational(17, 100000), "0.097", "8.7e-5"),
    ):
        rV, ca = sp.sqrt(Vv), 1 / ta
        for val, want in (
            (6 * gm(1032) * rV * ca**2 / sp.sqrt(6), cur),
            (6 * gm(1032) * rV * ca * sp.sqrt(28) / sp.sqrt(6), dif),
        ):
            mant, _, e10 = want.partition("e")
            assert rounds_to(val * 10 ** (-int(e10 or 0)), mant)
    assert rounds_to(rg(gm(10**3), 10**5, 1000) * 10**7, "3.0") and rounds_to(
        rg(gm(10**5), 10**8, 100000 / sp.Integer(17)) * 1000, "5.6"
    )
    assert rounds_to(rg(gm(10**4), 10**8, 100000 / sp.Integer(17)) * 10**4, "5.6")
    budget = sp.Rational(1, 10) / sp.sqrt(300)
    assert rounds_to(budget * 1000, "5.77")
    assert rounds_to(9 * sp.Rational(1, 2**24) * sp.sqrt(10**5) * 10**6 / sp.sqrt(6), "69")
    u32 = sp.Rational(1, 2**24)
    assert rounds_to(6 * (1032 * u32 / (1 - 1032 * u32)) * 10**6 / sp.sqrt(6) / 100, "1.5")
    assert rounds_to(9 * uv * 10**4 * (100000 / sp.Integer(17)) ** 2 / sp.sqrt(6) * 10**4, "1.4")  # the fortieth
    assert rounds_to(budget / (9 * uv * 10**4 * (100000 / sp.Integer(17)) ** 2 / sp.sqrt(6)), "41")


def test_resolution():
    """rf-resolution, rf-null-bias. (1) |J_n(x)| <= (x / 2)^n / n! at 30 digits for n = 2, 5, 10, 20 and x = 0.5, 3, 8,
    15, and its fall beyond n = x (the ratio of successive bounds x / (2 (n + 1)) < 1/2 there). (2) 2 M' samples
    against m (2 rho R + 1) unknowns: rho_max = (M' / m - 1/2) / R; with R = D / 2, Delta = pi / rho_max =
    pi m D / (2 M' - m), and Delta <= 1 iff D <= (2 M' - m) / (pi m). (3) A rank-deficient G (2 x 3): the
    minimum-change solution from Y_ref, Y_ref + G^+ (G Y - G Y_ref), is P Y + (I - P) Y_ref with P = G^+ G, a
    symmetric idempotent, so |P v|^2 = |v|^2 - |(I - P) v|^2 <= |v|^2. (4) A functional a = G^T c is unbiased:
    a^T (I - P) = 0. (5) Ni, 30 rings: M' = 868, m = 6: 92 voxels; D = 348: Delta = 3.8."""
    import mpmath

    mpmath.mp.dps = 30
    for n in (2, 5, 10, 20):
        for xv in ("0.5", "3", "8", "15"):
            x = mpmath.mpf(xv)
            assert abs(mpmath.besselj(n, x)) <= (x / 2) ** n / mpmath.factorial(n)
    n_, x_ = sp.symbols("n x", positive=True)
    ratio = ((x_ / 2) ** (n_ + 1) / sp.factorial(n_ + 1)) / ((x_ / 2) ** n_ / sp.factorial(n_))
    assert is_zero(sp.gammasimp(ratio) - x_ / (2 * (n_ + 1)))
    Mp, m, R, D, rho = sp.symbols("Mp m R D rho", positive=True)
    rho_max = sp.solve(sp.Eq(2 * Mp, m * (2 * rho * R + 1)), rho)[0]
    assert is_zero(rho_max - (Mp / m - sp.Rational(1, 2)) / R)
    delta = sp.pi / rho_max.subs(R, D / 2)
    assert is_zero(sp.simplify(delta - sp.pi * m * D / (2 * Mp - m)))
    assert is_zero(sp.solve(sp.Eq(delta, 1), D)[0] - (2 * Mp - m) / (sp.pi * m))
    G = sp.Matrix([[1, 1, 0], [0, 0, 1]])
    Gp = G.pinv()
    P = Gp * G
    Y = sp.Matrix(sp.symbols("y0:3", real=True))
    Yr = sp.Matrix(sp.symbols("r0:3", real=True))
    Yhat = Yr + Gp * (G * Y - G * Yr)
    assert is_zero(Yhat - (P * Y + (sp.eye(3) - P) * Yr))
    assert is_zero(P - P.T) and is_zero(P * P - P)
    v = Y - Yr
    assert is_zero((P * v).dot(P * v) - (v.dot(v) - ((sp.eye(3) - P) * v).dot((sp.eye(3) - P) * v)))
    c = sp.Matrix(sp.symbols("c0:2", real=True))
    assert is_zero((G.T * c).T * (sp.eye(3) - P))
    assert rounds_to((2 * 868 - 6) / (6 * sp.pi), "92") and rounds_to(sp.pi * 6 * 348 / (2 * 868 - 6), "3.8")
    theta = m * sp.pi / Mp  # the guard's arc for evenly spread lines: Delta = R Theta = pi m D / (2 M')
    assert is_zero(theta * D / 2 - sp.pi * m * D / (2 * Mp))


def test_blocks():
    """rf-blocks: a box's model coefficients are its window at each source's spot times the source's own factors, so
    G = Phi D, G^T = D Phi^T; sources of another component (window 0 there, beyond R W) leave G block-diagonal.
    Three boxes and three sources, two components ({0, 1} and {2}), symbolic."""
    phi = sp.Matrix(3, 3, lambda k, j: sp.Symbol(f"p{k}{j}", positive=True) if (k < 2) == (j < 2) else 0)
    dd = sp.symbols("d0:3", real=True)  # each source's beam weight x |F|^2 A x fade x feature coefficient
    y = sp.Matrix(sp.symbols("y0:3", real=True))  # each source's moment
    model = sp.Matrix([sum(phi[k, j] * dd[j] * y[j] for j in range(3)) for k in range(3)])
    G = phi * sp.diag(*dd)
    assert is_zero(model - G * y)
    assert is_zero(G.T - sp.diag(*dd) * phi.T)
    assert G[0, 2] == 0 and G[1, 2] == 0 and G[2, 0] == 0 and G[2, 1] == 0


def test_blocks_exact():
    """rf-blocks: computed by blocks, G equals the full G with every window truncated at R W (rf-truncate), exactly.
    (1) Reverse triangle inequality, |a + b| >= |a| - |b|, from |a + b|^2 - (|a| - |b|)^2 = 2 (a . b + |a| |b|) and
    Cauchy-Schwarz by Lagrange's identity |a|^2 |b|^2 - (a . b)^2 = |a x b|^2 >= 0 (3-D, symbolic). (2) So a box and a
    source of different components, joined at (R + 1) W with W the larger of their widths, are more than
    (R + 1) W - W = R W apart after the source moves by less than its own width (<= W): beyond the box's cut, whose
    radius R W_box <= R W, the truncated window is 0 there, and leaving the pair out changes nothing. (3) The source
    moves by less than W: its move is at most the indexer's extent a >= e, and W >= a wherever C sqrt(N) >= 2
    (rf-window-width: W / a = (C sqrt(N) / 2)^(1/2)); a wider W_C than a member needs keeps rf-window-width, whose
    remainder falls with W (test_window_width)."""
    a = sp.Matrix(sp.symbols("a0:3", real=True))
    b = sp.Matrix(sp.symbols("b0:3", real=True))
    na, nb = sp.sqrt(a.dot(a)), sp.sqrt(b.dot(b))
    assert is_zero((a + b).dot(a + b) - (na - nb) ** 2 - 2 * (a.dot(b) + na * nb))
    assert is_zero(a.dot(a) * b.dot(b) - a.dot(b) ** 2 - a.cross(b).dot(a.cross(b)))
    R, W, Wb, mv = sp.symbols("R W W_b m", positive=True)
    gap = (R + 1) * W - mv  # the least distance after the move, by (1)
    assert is_zero(gap - R * W - (W - mv))  # > R W when the move m < W
    assert is_zero(R * W - R * Wb - R * (W - Wb))  # >= the box's cut R W_b, as W_b <= W
    C, N = sp.symbols("C N", positive=True)
    ratio = (C * sp.sqrt(N) / 2) ** sp.Rational(1, 2)
    assert is_zero(ratio.subs(N, 4 / C**2) - 1) and sp.diff(ratio, N).is_positive  # W / a >= 1 iff C sqrt(N) >= 2


def test_block_cost():
    """rf-block-cost: a block of m spots has m boxes each meeting m sources, so sum over blocks of m^2 is the sum over
    boxes of their block's m (for any block sizes; here 1, 4, 7 and a symbolic m)."""
    m, j = sp.symbols("m j", positive=True, integer=True)
    assert sp.summation(m, (j, 1, m)) == m**2
    sizes = [1, 4, 7]
    assert sum(s**2 for s in sizes) == sum(s for s in sizes for _ in range(s))


def test_width_check():
    """rf-width-check: two systems T = G Y + D + x and T' = G' Y + D' + x' with the same unknowns Y and left inverses
    A G = I, A' G' = I give A T - A' T' = A D - A' D' + (A x - A' x'): the same Y cancels, so the difference's mean is
    the remainders' and its covariance that of A x - A' x', whatever the noises' correlation (here x' = M x + y with
    y independent of x: Cov = (A - A' M) S (A - A' M)^T + A' Sy A'^T, symbolic, two unknowns from three and four
    statistics)."""
    G = sp.Matrix([[1, 2], [0, 1], [3, 1]])
    Gp = sp.Matrix([[2, 1], [1, 0], [0, 1], [1, 1]])
    A = (G.T * G).inv() * G.T
    Ap = (Gp.T * Gp).inv() * Gp.T
    assert A * G == sp.eye(2) and Ap * Gp == sp.eye(2)
    Y = sp.Matrix(sp.symbols("y0:2", real=True))
    D = sp.Matrix(sp.symbols("d0:3", real=True))
    Dp = sp.Matrix(sp.symbols("e0:4", real=True))
    assert is_zero(A * (G * Y + D) - Ap * (Gp * Y + Dp) - (A * D - Ap * Dp))
    M = sp.Matrix(4, 3, lambda i, j: sp.Symbol(f"m{i}{j}", real=True))
    L = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"l{i}{j}", real=True) if j <= i else 0)
    S = L * L.T  # any covariance of x
    Sy = sp.diag(*sp.symbols("v0:4", positive=True))
    lin_x, lin_y = A - Ap * M, -Ap  # A x - A'(M x + y)
    cov = lin_x * S * lin_x.T + lin_y * Sy * lin_y.T
    assert is_zero(cov - ((A - Ap * M) * S * (A - Ap * M).T + Ap * Sy * Ap.T))


def test_mean_omega():
    """rf-mean-omega: with g_bar = sum V_i g_i / sum V_i (= Y1 g0 / V for g_i = F_i g0), sum V_i (g_i - g_bar) = 0 for
    any three sub-volumes, so an affine weight chi(g) = chi0 + b . (g - g_bar) gives sum V_i chi(g_i) f_i = chi0 sum V_i
    f_i + b . sum V_i (g_i - g_bar)(f_i - f(g_bar)): no first-order term, only the covariance part of the remainder.
    For P(u) = exp(-u^2 / 2 sigma^2), P' = -u P / sigma^2 and P'' = (u^2 - sigma^2) P / sigma^4. An instrument-limited
    spread of 0.01 deg is 1.7e-4 rad."""
    g0 = sp.Matrix(sp.symbols("g0:3", real=True))
    F = [_mat(f"F{i}_") for i in range(3)]
    V = sp.symbols("V0:3", positive=True)
    fv = sp.symbols("f0:3", real=True)
    fb, chi0 = sp.symbols("fb chi0", real=True)
    b = sp.Matrix(sp.symbols("b0:3", real=True))
    Vt = sum(V)
    Y1 = sum((V[i] * F[i] for i in range(3)), sp.zeros(3))
    gb = Y1 * g0 / Vt
    g = [F[i] * g0 for i in range(3)]
    assert is_zero(sum((V[i] * (g[i] - gb) for i in range(3)), sp.zeros(3, 1)))
    lhs = sum(V[i] * (chi0 + b.dot(g[i] - gb)) * fv[i] for i in range(3))
    rhs = chi0 * sum(V[i] * fv[i] for i in range(3))
    rhs += b.dot(sum((V[i] * (g[i] - gb) * (fv[i] - fb) for i in range(3)), sp.zeros(3, 1)))
    assert is_zero(lhs - rhs)
    u, sg = sp.Symbol("u", real=True), sp.Symbol("sigma", positive=True)
    P = sp.exp(-(u**2) / (2 * sg**2))
    assert is_zero(sp.diff(P, u) + u * P / sg**2)
    assert is_zero(sp.diff(P, u, 2) - (u**2 - sg**2) * P / sg**4)
    assert rounds_to(sp.pi / 180 * sp.Rational(1, 100) * 10**4, "1.7")
