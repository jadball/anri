"""Proofs for docs/source/theory/phases.rst: phase maps without orientations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import sympy as sp

from anri.maths.utils import float64
from tests.gonio import nscope_frame

from .common import EPS, evaluate, is_zero, rng, tol

TH, ETA = sp.symbols("theta eta", positive=True)


def _k_out(th: sp.Expr, eta: sp.Expr) -> sp.Matrix:
    """Diffracted direction for a beam along x, unit length (:eq:`frm-eta`)."""
    return sp.Matrix([sp.cos(2 * th), -sp.sin(2 * th) * sp.sin(eta), sp.sin(2 * th) * sp.cos(eta)])


# ---------------------------------------------------------------------------------------------- ph-gz


def test_gz():
    """ph-gz: g = k_out - k_in has |g| = 2 sin theta and g_z = |g| cos theta cos eta; and dif-omega's condition
    delta^2 <= R^2 (beam along x, axis z) is u^2 <= cos^2 theta, u = g_z / |g|."""
    g = _k_out(TH, ETA) - sp.Matrix([1, 0, 0])
    assert is_zero(g.dot(g) - 4 * sp.sin(TH) ** 2)
    assert is_zero(g[2] - 2 * sp.sin(TH) * sp.cos(TH) * sp.cos(ETA))
    # dif-omega-harmonic with k~ = x, axis z: alpha^2 + beta^2 = |g_perp|^2, delta = -|g|^2 / 2
    a, b, gz, s = sp.symbols("a b g_z s", real=True)
    k = sp.Matrix([1, 0, 0])
    g_perp = sp.Matrix([a, b, 0])
    alpha, beta = k.dot(g_perp), k.dot(sp.Matrix([0, 0, 1]).cross(g_perp))
    assert is_zero(alpha**2 + beta**2 - (a**2 + b**2))
    # with |g|^2 = a^2 + b^2 + g_z^2 = 4 s^2 (s = sin theta) and u = g_z / (2 s):
    R2 = 4 * s**2 - gz**2
    delta = -(4 * s**2) / 2
    u = gz / (2 * s)
    assert is_zero(R2 - delta**2 - 4 * s**2 * ((1 - s**2) - u**2))


# ---------------------------------------------------------------------------------------------- ph-passages


def test_passages():
    """ph-passages: u uniform on [-1, 1] (density 1/2) and u = cos theta cos eta on each branch give
    p(eta) = cos theta |sin eta| / 2, of integral 2 cos theta; and L p is constant in eta (int-lorentz)."""
    u = sp.cos(TH) * sp.cos(ETA)
    # one branch, eta in (0, pi), where sin eta > 0: du / deta = -cos theta sin eta, so |du / deta| / 2 is p_branch
    assert is_zero(sp.diff(u, ETA) + sp.cos(TH) * sp.sin(ETA))
    p_branch = sp.cos(TH) * sp.sin(ETA) / 2
    total = 2 * sp.integrate(p_branch, (ETA, 0, sp.pi))  # eta > 0 and its mirror eta < 0
    assert is_zero(total - 2 * sp.cos(TH))
    L = 1 / (sp.sin(2 * TH) * sp.sin(ETA))
    assert is_zero(sp.diff(sp.simplify(L * p_branch), ETA))


# ---------------------------------------------------------------------------------------------- ph-turn


def test_turn_sum():
    """ph-turn: alpha cos w + beta sin w = delta has two distinct roots in a turn iff alpha^2 + beta^2 > delta^2 (the
    half-angle quadratic's discriminant is 4 (R^2 - delta^2)); each passage records rho |F|^2 L P w T (int-amp), so
    the turn's sum of I / (L P) over a ring's n reflections is 2 n rho |F|^2 w T."""
    alpha, beta, delta, t = sp.symbols("alpha beta delta t", real=True)
    quad = sp.expand(alpha * (1 - t**2) + beta * 2 * t - delta * (1 + t**2))  # x (1 + t^2), t = tan(w / 2)
    A, B, C = (quad.coeff(t, i) for i in (2, 1, 0))
    assert is_zero(B**2 - 4 * A * C - 4 * (alpha**2 + beta**2 - delta**2))
    rho, F2, L, P, w, T, n = sp.symbols("rho F2 L P w T n", positive=True)
    I_pass = rho * F2 * L * P * w * T
    assert is_zero(n * 2 * (I_pass / (L * P)) - 2 * n * rho * F2 * w * T)


def test_half_turn():
    """ph-turn, half a turn: for -g, alpha and beta change sign and delta = -|g|^2 / 2 does not, so its equation is
    g's with delta -> -delta; and R sin(w + pi + phi) = -R sin(w + phi): -g crosses at g's omegas plus pi."""
    a, b, gz, w, phi, R = sp.symbols("a b g_z omega phi R", real=True)
    k, z = sp.Matrix([1, 0, 0]), sp.Matrix([0, 0, 1])

    def coeffs(g: sp.Matrix) -> tuple:
        g_par = g.dot(z) * z
        g_perp = g - g_par
        return k.dot(g_perp), k.dot(z.cross(g_perp)), -g.dot(g) / 2 - k.dot(g_par)

    al, be, de = coeffs(sp.Matrix([a, b, gz]))
    al2, be2, de2 = coeffs(-sp.Matrix([a, b, gz]))
    assert is_zero(al2 + al) and is_zero(be2 + be) and is_zero(de2 - de)
    assert is_zero(R * sp.sin(w + sp.pi + phi) + R * sp.sin(w + phi))


# ---------------------------------------------------------------------------------------------- ph-coverage


def test_coverage():
    """ph-coverage: with passages of density p (ph-passages), a gap c = 0 on [a, b] in (0, pi) (c = 1 elsewhere)
    keeps the share int p c / int p of a reflection's passages, which is the |sin eta|-weighted mean of c."""
    a, b = sp.symbols("a b", positive=True)
    p = sp.cos(TH) * sp.sin(ETA) / 2  # eta in (0, pi); the mirror branch has no gap
    kept = 2 * sp.integrate(p, (ETA, 0, sp.pi)) - sp.integrate(p, (ETA, a, b))
    share = kept / (2 * sp.integrate(p, (ETA, 0, sp.pi)))
    s = sp.sin(ETA)
    weighted = (2 * sp.integrate(s, (ETA, 0, sp.pi)) - sp.integrate(s, (ETA, a, b))) / (
        2 * sp.integrate(s, (ETA, 0, sp.pi))
    )
    assert is_zero(share - weighted)


def test_mean_coverage_code():
    """mean_coverage against sum c_e |sin eta_e| / sum |sin eta_e| at the bins' centres, exactly in sympy.
    Two sums of n_e terms of size <= 1 and a division: 2 n_e + 4 ulps."""
    from anri.index.phases import mean_coverage

    n_e = 36
    cov = rng(71).integers(0, 9, (3, n_e)) / 8
    s = [sp.Abs(sp.sin(sp.pi * (-180 + (sp.Rational(2 * e + 1, 2)) * 10) / 180)) for e in range(n_e)]
    want = [evaluate(sum(sp.Rational(int(c * 8), 8) * se for c, se in zip(row, s)) / sum(s), {}) for row in cov]
    with float64():
        got = mean_coverage(cov)
    np.testing.assert_allclose(got, want, **tol(1.0, 2 * n_e + 4))


# ---------------------------------------------------------------------------------------------- ph-sinogram


def test_phase_sinogram_code():
    """ph-sinogram: bin_pixels puts a pixel in the interval holding its 2theta (not the nearest window's centre),
    omega bin floor((omega - om0) / b_o) and its row, exactly (small integers); windows merges overlapping and
    touching windows; inverse_lp is |n . (k_in x k)| / P (int-lorentz, int-pol) at the pixel's direction, within
    64 ulps (about 30 operations, |sin eta| >= 0.2)."""
    from anri.index.phases import bin_pixels, inverse_lp, windows

    lo, hi, which = windows([np.array([5.0, 5.25, 8.0])], [np.array([0.125, 0.125, 0.5])])  # 5.0 and 5.25 touch
    np.testing.assert_array_equal(lo, [4.875, 7.5])
    np.testing.assert_array_equal(hi, [5.375, 8.5])
    np.testing.assert_array_equal(which[0], [0, 0, 1])
    lo2, _, which2 = windows([np.array([6.0]), np.array([6.125, 9.0])], [0.125, 0.125])  # two phases share one
    np.testing.assert_array_equal(which2[0], [0])
    np.testing.assert_array_equal(which2[1], [0, 1])
    assert len(lo2) == 2
    # a narrow window beside a wide one: 7.45 is in the wide window though nearer the narrow one's centre
    lo_w, hi_w = np.array([5.0, 7.88]), np.array([7.5, 7.92])
    n_o, n_k, b_o, om0 = 5, 3, 3.0, 2.0
    g = rng(72)
    x = np.stack([g.choice([4.9, 5.5, 7.45, 7.6, 7.9, 8.1], 50), g.uniform(-179, 179, 50), g.uniform(1, 18, 50)], 1)
    val = g.integers(1, 9, 50).astype(float)
    row = g.integers(-1, 4, 50)
    want = np.zeros((2, n_o, n_k))
    for (t, _, o), v, k in zip(x, val, row):
        w = [i for i in range(2) if lo_w[i] <= t < hi_w[i]]
        io = int(np.floor((o - om0) / b_o))
        if w and 0 <= io < n_o and 0 <= k < n_k:
            want[w[0], io, k] += v
    got = bin_pixels(jnp.asarray(x), jnp.asarray(val), jnp.asarray(row, jnp.int32), jnp.asarray(lo_w),
                     jnp.asarray(hi_w), om0, b_o, n_o, n_k)  # fmt: skip
    np.testing.assert_array_equal(np.asarray(got), want.ravel())

    # inverse_lp: beam along x, vertical axis, e_h = y, e_v = z
    pol = 0.9
    geom = {"det_origin_lab": np.array([250.0, -40.0, -30.0]), "s_step_lab": np.array([0.0, 0.0, 0.075]),
            "f_step_lab": np.array([0.0, 0.075, 0.0]), "k_in_lab": np.array([1.0, 0.0, 0.0]),
            "frame": nscope_frame(), "pol_factor": pol, "lorentz": 1.0, "polarisation": 1.0}  # fmt: skip
    slow, fast = g.uniform(0, 800, 12), g.uniform(0, 1000, 12)
    kx, ky, kz = sp.symbols("k0:3", real=True)
    kn = sp.sqrt(kx**2 + ky**2 + kz**2)
    inv_L = sp.Abs(sp.Matrix([0, 0, 1]).dot(sp.Matrix([1, 0, 0]).cross(sp.Matrix([kx, ky, kz]) / kn)))
    P = (1 + pol) / 2 * (1 - (ky / kn) ** 2) + (1 - pol) / 2 * (1 - (kz / kn) ** 2)
    expr = inv_L / P
    want = []
    for s_, f_ in zip(slow, fast):
        p = geom["det_origin_lab"] + s_ * geom["s_step_lab"] + f_ * geom["f_step_lab"]
        want.append(float(evaluate(expr, dict(zip((kx, ky, kz), p)))))
    with float64():
        got = np.asarray(inverse_lp(jnp.asarray(slow), jnp.asarray(fast), jax.tree_util.tree_map(jnp.asarray, geom)))
    np.testing.assert_allclose(got, want, rtol=64 * EPS)


# ---------------------------------------------------------------------------------------------- ph-template


def test_templates_code():
    """templates: M[p, w] = sum over p's rings in w of 2 n |F|^2 c / v^2, against the sum in rationals.
    At most 4 terms of 4 operations each: 32 ulps of the largest entry."""
    from anri.index.phases import templates

    n = [np.array([8, 6, 12]), np.array([4, 8])]
    F2 = [np.array([3.0, 2.5, 1.5]), np.array([7.0, 0.5])]
    c = [np.array([0.75, 0.5, 1.0]), np.array([0.25, 0.875])]
    v = [2.0, 4.0]
    which = [np.array([0, 1, 1]), np.array([1, 2])]
    want = np.zeros((2, 3))
    for p in range(2):
        for r in range(len(n[p])):
            want[p, which[p][r]] += float(sp.Rational(2) * int(n[p][r]) * sp.nsimplify(F2[p][r])
                                          * sp.nsimplify(c[p][r]) / sp.nsimplify(v[p]) ** 2)  # fmt: skip
    got = templates(n, F2, c, v, which, 3)
    np.testing.assert_allclose(got, want, **tol(float(want.max()), 32))


# ---------------------------------------------------------------------------------------------- ph-model, ph-single


def test_single_voxel():
    """ph-single: one voxel, one phase: the Poisson maximum likelihood of rho with mu_b = rho A_b is sum S / sum A, and
    with A_{w o k} = (b_o / 360) a_ok M_w, the rows' shares summing to 1 at every omega and n_o b_o = 360, sum A = sum M:
    rho sum_w M_w = sum S."""
    n_o, n_k, n_w = 3, 2, 2
    rho = sp.symbols("rho", positive=True)
    S = sp.symbols(f"S0:{n_w * n_o * n_k}", positive=True)
    t = sp.symbols(f"t0:{n_o}", positive=True)  # row 0 takes 1 - t, row 1 takes t
    M = sp.symbols(f"M0:{n_w}", positive=True)
    c = sp.Rational(360, n_o) / 360
    A = [c * (1 - t[o] if k == 0 else t[o]) * M[w] for w in range(n_w) for o in range(n_o) for k in range(n_k)]
    ell = sum(s * sp.log(rho * a) - rho * a for s, a in zip(S, A))
    sol = sp.solve(sp.diff(ell, rho), rho)
    assert len(sol) == 1
    assert is_zero(sol[0] - sum(S) / sum(A))
    assert is_zero(sol[0] * sum(M) - sum(S))


def test_project_code():
    """project: sum_v a_ok(v) rho_v, with row floor(f) taking 1 - (f - floor f) and the next row the rest, f the
    voxel's fractional row from find_dty_for_beam_xy; and backproject is its adjoint. Sums of at most 2 Nv terms of
    two operations each: 4 Nv + 8 ulps of the largest sum."""
    from anri.geom.gonio import find_dty_for_beam_xy
    from anri.index.phases import backproject, project
    
    g = rng(73)
    nv, n_o, n_k = 7, 5, 6
    pos = np.concatenate([g.uniform(-2, 2, (nv, 2)), np.zeros((nv, 1))], 1)
    om = (np.arange(n_o) + 0.5) * 72.0
    dd = np.zeros((n_o, n_k))
    k_in = np.array([1.0, 0.0, 0.0])
    rho = g.uniform(0.5, 2, (2, nv))
    want = np.zeros((2, n_o, n_k))
    with float64():
        for o in range(n_o):
            f = (
                np.asarray(
                    find_dty_for_beam_xy(jnp.asarray(pos), jnp.asarray(k_in), om[o], nscope_frame(0.0, 0.0, 0.1))
                )
                + 2.5
            ) / 1.0
            for v in range(nv):
                k0 = int(np.floor(f[v]))
                for k, w in ((k0, 1 - (f[v] - k0)), (k0 + 1, f[v] - k0)):
                    if 0 <= k < n_k:
                        want[:, o, k] += w * rho[:, v]
        geo = (jnp.asarray(k_in), nscope_frame(0.0, 0.0, 0.1), jnp.asarray(-2.5), jnp.asarray(1.0))
        args = (jnp.asarray(pos), jnp.asarray(om), jnp.asarray(dd), geo, n_k)
        got = np.asarray(project(jnp.asarray(rho), *args))
        r = g.uniform(0, 1, (2, n_o, n_k))
        back = np.asarray(backproject(jnp.asarray(r), *args))
    np.testing.assert_allclose(got, want, **tol(float(want.max()), 4 * nv + 8))
    lhs, rhs = float(np.sum(got * r)), float(np.sum(rho * back))
    np.testing.assert_allclose(lhs, rhs, **tol(abs(lhs), 4 * nv * n_o * n_k))
