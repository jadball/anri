"""Proofs of docs/source/theory/diffraction.rst: the Ewald condition, Bragg's law, the omega solutions and their
branches, the diffracted ray, dty in scanning 3DXRD, the ray trace and how a small rotation moves a peak."""

from __future__ import annotations

import jax
import numpy as np
import sympy as sp

from anri.diffract import scatter
from anri.geom import gonio
from anri.io.imaged11 import geometry_frame
from anri.maths.rotation import rmat_from_axis_angle
from anri.maths.utils import float64
from tests.theory.common import (
    EPS,
    agree,
    beam_frame,
    cayley,
    ev,
    evaluate,
    is_zero,
    rng,
    rx,
    ry,
    rz,
    skew,
    tol,
    vec,
)

X = sp.Matrix([1, 0, 0])
Z = sp.Matrix([0, 0, 1])


def test_q_code():
    """dif-laue: k_to_q_lab is k_out - k_in and q_lab_to_k_out its inverse; scale_norm_k and peak_lab_to_k_out give
    wave-vectors of length 1 / lambda, along k and along the ray from origin to peak."""
    r = rng(22)
    lam = 0.29
    for _ in range(3):
        k_in, k_out, peak, origin = (r.normal(size=3) for _ in range(4))
        kin = sp.Matrix([sp.Float(x, 30) for x in k_in])
        kout = sp.Matrix([sp.Float(x, 30) for x in k_out])
        ray = sp.Matrix([sp.Float(a, 30) - sp.Float(b, 30) for a, b in zip(peak, origin)])
        L = sp.Float(lam, 30)
        q = ev(kout - kin, {})
        # one subtraction or addition per component: an ulp of the larger term
        agree(q, scatter.k_to_q_lab, k_in, k_out, **tol(np.abs([k_in, k_out]).max(), 1))
        agree(ev(kout, {}), scatter.q_lab_to_k_out, ev(kout - kin, {}), k_in, **tol(np.abs([k_in, k_out]).max() * 2, 2))
        # a norm (sum of squares and a root) and two quotients: a few ulps of the result, 1 / lambda
        agree(ev(kin / sp.sqrt(kin.dot(kin)) / L, {}), scatter.scale_norm_k, k_in, lam, **tol(1 / lam))
        agree(ev(ray / sp.sqrt(ray.dot(ray)) / L, {}), scatter.peak_lab_to_k_out, peak, origin, lam,
              **tol(1 / lam * (1 + np.abs([peak, origin]).max() / np.linalg.norm(peak - origin))))  # fmt: skip


def test_eta_of_q():
    """frm-eta for Q: Q = k_out - k_in has the angle eta of k_out about any beam, as k_in is along k and e_h, e_v are
    normal to it; and |Q| = 2 sin(theta) / lambda (dif-bragg) gives 2 theta = 2 asin(|Q| lambda / 2)."""
    psi, tilt, lam = sp.symbols("psi tilt lambda", positive=True)
    k, e_h, e_v = beam_frame(psi, tilt)
    o = vec("o")
    q = o - k / lam
    assert is_zero(q.dot(e_h) - o.dot(e_h)) and is_zero(q.dot(e_v) - o.dot(e_v))


def test_q_tth_eta_code():
    """q_lab_to_tth_eta against 2 asin(|Q| lambda / 2) and atan2(-Q . e_h, Q . e_v) (test_eta_of_q), tilted beam."""
    psi, tilt = 0.2, -0.1
    k, e_h, e_v = beam_frame(sp.Float(psi, 30), sp.Float(tilt, 30))
    lam = sp.Float(0.3, 30)
    r = rng(23)
    for _ in range(3):
        tth, eta = sp.rad(sp.Float(r.uniform(2, 40), 30)), sp.rad(sp.Float(r.uniform(-170, 170), 30))
        kout = (sp.cos(tth) * k - sp.sin(tth) * sp.sin(eta) * e_h + sp.sin(tth) * sp.cos(eta) * e_v) / lam  # dif-kout
        q = kout - k / lam
        want = np.array([float(sp.N(sp.deg(2 * sp.asin(sp.sqrt(q.dot(q)) * lam / 2)), 30)),
                         float(sp.N(sp.deg(sp.atan2(-q.dot(e_h), q.dot(e_v))), 30))])  # fmt: skip
        # arcsin has condition tan(theta) in its argument; atan2 of components of size |Q|; degrees up to 180
        th = float(sp.N(tth, 30)) / 2
        t = tol(180.0 * (1 + 1 / np.cos(th)) / abs(np.sin(2 * th)) * np.sin(th))
        agree(want, lambda *z: np.array(scatter.q_lab_to_tth_eta(*z)), ev(q, {}), 0.3, 2.5 * ev(k, {}), **t)


def test_ewald():
    """dif-ewald: |g + k_in|^2 = |k_in|^2 (dif-laue with equal lengths) is 2 (g . k_in + |g|^2 / 2) = 0."""
    g, k = vec("g"), vec("k")
    assert is_zero((g + k).dot(g + k) - k.dot(k) - 2 * (g.dot(k) + g.dot(g) / 2))


def test_bragg():
    """dif-bragg: with 2 theta between k_in and k_out, both of length 1 / lambda, |g| = |k_out - k_in| = 2 sin(theta)
    / lambda."""
    th, eta, lam = sp.symbols("theta eta lambda", positive=True)
    k_in = X / lam
    k_out = sp.Matrix([sp.cos(2 * th), -sp.sin(2 * th) * sp.sin(eta), sp.sin(2 * th) * sp.cos(eta)]) / lam
    g = k_out - k_in
    assert is_zero(g.dot(g) - (2 * sp.sin(th) / lam) ** 2)


def test_bragg_code():
    ds, lam = sp.symbols("d_s lambda", positive=True)
    tth = 2 * sp.deg(sp.asin(lam * ds / 2))
    for d, w in ((0.4, 0.17), (1.1, 0.3), (2.0, 0.9)):
        # degrees up to 180; arcsin has condition 1 / cos(theta)
        agree(evaluate(tth, {ds: d, lam: w}), scatter.ds_to_tth, d, w, **tol(180.0 / np.sqrt(1 - (d * w / 2) ** 2)))


def test_omega_harmonic():
    """dif-omega-harmonic: R_z(omega) turns only g_perp, so k . R_z(omega) g = alpha cos(omega) + beta sin(omega) +
    k . g_par, and dif-ewald (|g| unchanged by the rotation) becomes alpha cos(omega) + beta sin(omega) = delta."""
    g, k = vec("g"), vec("k")
    om = sp.Symbol("omega", real=True)
    g_par = g.dot(Z) * Z
    g_perp = g - g_par
    alpha, beta = k.dot(g_perp), k.dot(Z.cross(g_perp))
    delta = -g.dot(g) / 2 - k.dot(g_par)
    g_om = rz(om) * g
    assert is_zero(g_om.dot(g_om) - g.dot(g))
    ewald = k.dot(g_om) + g_om.dot(g_om) / 2
    assert is_zero(ewald - (alpha * sp.cos(om) + beta * sp.sin(om) - delta))


def _rz(c: sp.Expr, s: sp.Expr) -> sp.Matrix:
    return sp.Matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_scan_frame():
    """dif-scan-frame: for any rotation P, the rotation about a = P z is P R_z P^T (with cos and sin free, so for every
    angle; frm-reduce folds P into L and A), and then k . R_L R_z(q) R_A g_s = (R_L^T k) . R_z(q) (R_A g_s) for any
    matrices R_L, R_A (here with a further rotation Q on each side, as P enters them)."""
    c, s = sp.symbols("c s", real=True)
    P = cayley(vec("p"))
    a = P * Z
    K = skew(a)
    assert is_zero(sp.eye(3) + s * K + (1 - c) * K * K - P * _rz(c, s) * P.T)
    RL, RA, Q = (sp.Matrix(3, 3, sp.symbols(f"{n}:9", real=True)) for n in ("l", "m", "q"))
    k, g = vec("k"), vec("g")
    lhs = k.T * RL * (Q * _rz(c, s) * Q.T) * RA * g
    rhs = (Q.T * RL.T * k).T * _rz(c, s) * (Q.T * RA * g)
    assert sp.expand(lhs[0] - rhs[0]) == 0


def test_omega_amplitude():
    """dif-omega-amplitude: alpha^2 + beta^2 = |g_perp|^2 |k_perp|^2, the parts across the axis z."""
    g, k = vec("g"), vec("k")
    g_perp = g - g.dot(Z) * Z
    k_perp = k - k.dot(Z) * Z
    alpha, beta = k.dot(g_perp), k.dot(Z.cross(g_perp))
    assert is_zero(alpha**2 + beta**2 - g_perp.dot(g_perp) * k_perp.dot(k_perp))


def test_topotomo():
    """dif-topotomo: for g_s = |g| z under a wedge w (beam along x, no chi), alpha = beta = 0 and delta = 0 exactly
    when sin w = -lambda |g| / 2, which is -sin(theta) by Bragg's law (lambda |g| = 2 sin theta); then the Ewald
    condition holds at every omega."""
    w, om = sp.symbols("w omega", real=True)
    lam, G, th = sp.symbols("lambda G theta", positive=True)
    k = X / lam
    g = G * Z
    kt = ry(w).T * k  # dif-scan-frame with R_L = W, P = R_A = I
    g_par = g.dot(Z) * Z
    g_perp = g - g_par
    assert is_zero(kt.dot(g_perp)) and is_zero(kt.dot(Z.cross(g_perp)))
    delta = -g.dot(g) / 2 - kt.dot(g_par)
    assert is_zero(delta - (-G / 2) * (G + 2 * sp.sin(w) / lam))  # zero iff sin w = -lambda G / 2
    bragg = {G: 2 * sp.sin(th) / lam}
    assert is_zero(delta.subs(w, -th).subs(bragg))
    g_lab = ry(-th) * rz(om) * g
    assert is_zero((k.dot(g_lab) + g_lab.dot(g_lab) / 2).subs(bragg))


def omega_solutions() -> tuple:
    al, be, de = sp.symbols("alpha beta delta", real=True)
    R, phi = sp.sqrt(al**2 + be**2), sp.atan2(al, be)
    return (al, be, de), (sp.asin(de / R) - phi, -sp.asin(de / R) - phi - sp.pi)


def test_omega_solutions():
    """dif-omega: both solutions satisfy alpha cos(omega) + beta sin(omega) = delta (when |delta / R| <= 1)."""
    (al, be, de), omegas = omega_solutions()
    for w in omegas:
        assert is_zero(sp.expand_trig(sp.expand(al * sp.cos(w) + be * sp.sin(w) - de)))


def test_clip_cost():
    """Anri's choice in dif-omega: arcsin(1) - arcsin(x) = arccos(x) (their sum has zero derivative and is pi/2 at
    x = 1), which at x = 1 - 1e-6 rounds to the 0.081 degrees diffraction.rst quotes."""
    x = sp.Symbol("x", real=True)
    assert is_zero((sp.asin(x) + sp.acos(x)).diff(x))
    assert sp.asin(1) + sp.acos(1) == sp.asin(1)
    value = sp.N(sp.deg(sp.acos(1 - sp.Rational(1, 10**6))), 30)
    assert sp.Float("0.0805", 30) <= value < sp.Float("0.0815", 30)


def test_branch_sign():
    """The branches (conventions.rst): d/d omega of alpha cos(omega) + beta sin(omega) is R cos(omega + phi), which is
    +R sqrt(1 - (delta/R)^2) at omega_1 and -R sqrt(1 - (delta/R)^2) at omega_2. That derivative is
    k . (z x g(omega)) = g_lab . (k x n): for a beam along x and an untilted axis, -g_y / lambda = sin(2 theta) sin(eta)
    / lambda^2. So omega_1 (etasign = +1) diffracts with eta > 0, omega_2 with eta < 0."""
    (al, be, de), (w1, w2) = omega_solutions()
    R = sp.sqrt(al**2 + be**2)
    om = sp.Symbol("omega", real=True)
    deriv = (al * sp.cos(om) + be * sp.sin(om)).diff(om)
    root = R * sp.sqrt(1 - de**2 / R**2)
    assert is_zero(sp.expand_trig(sp.expand(deriv.subs(om, w1) - root)))
    assert is_zero(sp.expand_trig(sp.expand(deriv.subs(om, w2) + root)))
    th, eta, lam = sp.symbols("theta eta lambda", positive=True)
    g_lab = (sp.Matrix([sp.cos(2 * th), -sp.sin(2 * th) * sp.sin(eta), sp.sin(2 * th) * sp.cos(eta)]) - X) / lam
    g_s, k = vec("g"), X / lam
    assert is_zero((k.dot(rz(om) * g_s)).diff(om) - (rz(om) * g_s).dot(k.cross(Z)))
    assert is_zero(g_lab.dot(k.cross(Z)) - sp.sin(2 * th) * sp.sin(eta) / lam**2)


def random_reflection(r: np.random.Generator, k_in: np.ndarray) -> np.ndarray:
    """A g in the turntable frame that meets the Ewald sphere of k_in during a turn."""
    while True:
        g = r.normal(size=3) * 0.4
        a = k_in @ (g - g[2] * np.array([0, 0, 1.0]))
        b = k_in @ np.cross([0, 0, 1.0], g)
        if abs((-g @ g / 2 - k_in[2] * g[2]) / np.hypot(a, b)) < 0.95:
            return g


def test_omega_code():
    """dif-omega: omega_solns for both branches (wrapped to (-180, 180]) against the proved solutions, beam tilted."""
    (al, be, de), omegas = omega_solutions()
    g, k = vec("g"), vec("k")
    g_par = g.dot(Z) * Z
    sub = {al: k.dot(g - g_par), be: k.dot(Z.cross(g - g_par)), de: -g.dot(g) / 2 - k.dot(g_par)}
    r = rng(10)
    for _ in range(4):
        kv = np.array([1.0, r.normal() * 0.01, r.normal() * 0.01]) / 0.3
        gv = random_reflection(r, kv)
        vals = dict(zip(g, gv))
        vals.update(dict(zip(k, kv)))
        # alpha, beta, delta sum terms up to |k| |g| + |g|^2; omega errs by those over R, times the condition
        # 1 / sqrt(1 - (delta / R)^2) of arcsin, in degrees up to 360 after the shifts
        x = [float(evaluate(sub[q], vals)) for q in (al, be, de)]
        R = np.hypot(x[0], x[1])
        t = tol(np.degrees((kv @ kv + gv @ gv) / R / np.sqrt(1 - (x[2] / R) ** 2)) + 360.0)
        for etasign, w in zip((1.0, -1.0), omegas):
            wv = float(evaluate(w.subs(sub), vals))
            expected = np.degrees(np.arctan2(np.sin(wv), np.cos(wv)))
            agree(expected, lambda *a: scatter.omega_solns(*a)[0], gv, etasign, kv, **t)
            # the core's arcsine and phase, and the branch selected from them
            core = [float(evaluate(sp.asin(de / sp.sqrt(al**2 + be**2)).subs(sub), vals)),
                    float(evaluate(sp.atan2(al, be).subs(sub), vals))]  # fmt: skip
            agree(np.array(core), lambda *a: np.array(scatter.omega_solns_core(*a)[:2]), gv, kv,
                  **tol(np.radians(t["atol"] / (16 * EPS)) * 1.0))  # fmt: skip
            agree(expected, scatter.omega_from_core, *core, etasign, **tol(360.0))
        assert bool(scatter.omega_solns_core(gv, kv)[2])
    # beyond the Ewald sphere (|delta / R| > 1): no solution
    with float64():
        assert not bool(scatter.omega_solns_core(np.array([0.0, 0.0, 3.0]), np.array([1 / 0.3, 0.0, 0.0]))[2])


def test_branch_code():
    """The branches: etasign = +1 gives eta > 0 (beam along x, no tilts), through omega_solns and k_out_to_tth_eta."""
    r = rng(11)
    kv = np.array([1 / 0.3, 0, 0])
    with float64():
        for _ in range(6):
            g = random_reflection(r, kv)
            for etasign in (1.0, -1.0):
                om = scatter.omega_solns(g, etasign, kv)[0]
                k_out = np.asarray(gonio.scan_to_lab(g, geometry_frame(0.0, 0.0, 0.0), om, 0.0)) + kv
                eta = float(scatter.k_out_to_tth_eta(k_out, kv)[1])
                assert np.sign(eta) == etasign


def page_kout(th2: sp.Expr, eta: sp.Expr, frame: tuple) -> sp.Matrix:
    k, e_h, e_v = frame
    return sp.cos(th2) * k + sp.sin(th2) * (-sp.sin(eta) * e_h + sp.cos(eta) * e_v)


def test_kout():
    """dif-kout inverts frm-eta for any beam: k_out is a unit vector with k_out . k = cos(2 theta),
    -k_out . e_h = sin(2 theta) sin(eta) and k_out . e_v = sin(2 theta) cos(eta), so for 0 < 2 theta < 180 degrees
    arccos and atan2 give back 2 theta and eta."""
    th2, eta, psi, tilt = sp.symbols("2theta eta psi tilt", real=True)
    k, e_h, e_v = frame = beam_frame(psi, tilt)
    u = page_kout(th2, eta, frame)
    assert is_zero(u.dot(u) - 1)
    assert is_zero(u.dot(k) - sp.cos(th2))
    assert is_zero(-u.dot(e_h) - sp.sin(th2) * sp.sin(eta))
    assert is_zero(u.dot(e_v) - sp.sin(th2) * sp.cos(eta))


def test_kout_code():
    """dif-kout: tth_eta_to_k_out (scaled to 1 / lambda) for a tilted beam."""
    th2, eta, psi, tilt, lam = sp.symbols("2theta eta psi tilt lambda", real=True)
    frame = beam_frame(psi, tilt)
    k_out = page_kout(sp.rad(th2), sp.rad(eta), frame) / lam
    r = rng(12)
    for _ in range(3):
        vals = {th2: r.uniform(1, 170), eta: r.uniform(-180, 180), psi: r.normal() * 0.1, tilt: r.normal() * 0.1}
        vals[lam] = 0.25
        kin = 2.0 * ev(frame[0], vals)
        # |k_out| = 4; sines and cosines of radians(angle) <= pi
        agree(ev(k_out, vals), scatter.tth_eta_to_k_out, vals[th2], vals[eta], 0.25, kin, **tol(4 * np.pi))


def test_dty():
    """dif-dty: the point o + dty d (frm-reduce, o the point at a dty reading of zero) is on the beam's horizontal line
    k_x y = k_y x when dty = (k_y o_x - k_x o_y) / (k_x d_y - k_y d_x). On the default stack (o = W C R(omega) v -
    (0, y0, 0), d = y) that is y0 + (k_y / k_x) x_lab - y_lab, and for k along x and no tilts
    y0 - (x_s sin(omega) + y_s cos(omega))."""
    o, d = vec("o"), vec("d")
    dty, kx, ky = sp.symbols("dty k_x k_y", real=True)
    sol = sp.solve(sp.Eq(kx * (o[1] + dty * d[1]), ky * (o[0] + dty * d[0])), dty)
    assert len(sol) == 1 and is_zero(sol[0] - (ky * o[0] - kx * o[1]) / (kx * d[1] - ky * d[0]))
    v = vec("v")
    om, w, ch, y0 = sp.symbols("omega w chi y0", real=True)
    lab0 = ry(w) * rx(ch) * rz(om) * v
    default = sol[0].subs(dict(zip(o, lab0 - sp.Matrix([0, y0, 0])))).subs(dict(zip(d, (0, 1, 0))))
    assert is_zero(default - (y0 + ky / kx * lab0[0] - lab0[1]))
    flat = default.subs({w: 0, ch: 0, ky: 0})
    assert is_zero(flat - (y0 - (v[0] * sp.sin(om) + v[1] * sp.cos(om))))


def _frame_case(r: np.random.Generator) -> tuple:
    """A general scan frame, exactly: R_L and R_A rational rotations, rational t_L, t_A and d (d mostly along y), as
    sympy and as the dict anri takes."""
    rat = lambda x: sp.Rational(round(x * 1000), 1000)
    R_L, R_A = (cayley(sp.Matrix([rat(x) for x in r.normal(size=3) * 0.1])) for _ in range(2))
    t_L, t_A = (sp.Matrix([rat(x) for x in r.normal(size=3) * 20]) for _ in range(2))
    d = sp.Matrix([rat(x) for x in r.normal(size=3) * 0.1]) + sp.Matrix([0, 1, 0])
    exact = {"R_L": R_L, "t_L": t_L, "d": d, "R_A": R_A, "t_A": t_A}
    return exact, {k: evaluate(x, {}).reshape(x.shape if x.shape[1] > 1 else (3,)) for k, x in exact.items()}


def test_dty_code():
    """dif-dty: find_dty_for_beam_xy against it for a general frame (frm-reduce), and on ImageD11's stack through
    geometry_frame."""
    v = vec("v")
    om, kx, ky = sp.symbols("omega k_x k_y", real=True)
    r = rng(13)
    for _ in range(3):
        exact, frame = _frame_case(r)
        o = exact["R_L"] * rz(sp.rad(om)) * (exact["R_A"] * v + exact["t_A"]) + exact["t_L"]
        d = exact["d"]
        dty = (ky * o[0] - kx * o[1]) / (kx * d[1] - ky * d[0])
        vals = dict(zip(v, r.normal(size=3) * 50))
        vals.update({om: r.uniform(-180, 180), kx: 3.0, ky: r.normal() * 0.03})
        kin = np.array([3.0, vals[ky], 0.0])
        vs = np.array([vals[x] for x in v])
        # the point's components, each a sum of three products (16 ulps of |v| + |t_A| + |t_L|), times k (3), over
        # the denominator (about 3, d_y near 1): 16 ulps of three times their size
        scale = 3 * (np.abs(vs).max() + np.abs(frame["t_A"]).max() + np.abs(frame["t_L"]).max())
        agree(evaluate(dty, vals), gonio.find_dty_for_beam_xy, vs, kin, vals[om], frame, **tol(scale))
    w, ch, y0 = sp.symbols("w chi y0", real=True)
    lab0 = ry(sp.rad(w)) * rx(sp.rad(ch)) * rz(sp.rad(om)) * v
    dty = y0 + ky / kx * lab0[0] - lab0[1]
    for _ in range(3):
        vals = dict(zip(v, r.normal(size=3) * 50))
        vals.update(
            {om: r.uniform(-180, 180), w: r.normal(), ch: r.normal(), y0: r.normal(), kx: 3.0, ky: r.normal() * 0.03}
        )
        kin = np.array([3.0, vals[ky], 0.0])
        vs = np.array([vals[x] for x in v])
        with float64():
            frame = geometry_frame(vals[w], vals[ch], vals[y0])
        t = tol(np.abs(vs).max() * 3 + abs(vals[y0]))  # rotated components, each a sum of three terms <= |v|
        agree(evaluate(dty, vals), gonio.find_dty_for_beam_xy, vs, kin, vals[om], frame, **t)


def test_column_height():
    """dif-column: the beam's centre line t k_hat passes horizontal distance d along the beam at t = d / cos(a), at
    height d tan(a), with cos(a) = |(k_x, k_y)| for a unit k_hat."""
    psi, a, d = sp.symbols("psi a d", real=True)
    k = sp.Matrix([sp.cos(a) * sp.cos(psi), sp.cos(a) * sp.sin(psi), sp.sin(a)])
    p = k * d / sp.cos(a)
    assert is_zero(p[0] ** 2 + p[1] ** 2 - d**2)
    assert is_zero((p[0] * sp.cos(psi) + p[1] * sp.sin(psi)) - d)
    assert is_zero(p[2] - d * sp.tan(a))


def test_column_code():
    """dif-column: origin_lab raises a column voxel to the beam's height over it; a cube stays at frm-stack."""
    v = vec("v")
    om, psi, a, dty, y0 = sp.symbols("omega psi a dty y0", real=True)
    lab = sp.Matrix([0, dty - y0, 0]) + rz(sp.rad(om)) * v
    d = lab[0] * sp.cos(psi) + lab[1] * sp.sin(psi)
    col = lab + Z * d * sp.tan(a)
    r = rng(14)
    for _ in range(3):
        vals = dict(zip(v, r.normal(size=3) * 50))
        vals.update({om: r.uniform(-180, 180), psi: r.normal() * 0.1, a: r.normal() * 0.05, dty: r.normal(), y0: 0.3})
        kin = 2.0 * np.array(
            [np.cos(vals[a]) * np.cos(vals[psi]), np.cos(vals[a]) * np.sin(vals[psi]), np.sin(vals[a])]
        )
        vs = np.array([vals[x] for x in v])
        with float64():
            args = (vals[om], geometry_frame(0.0, 0.0, vals[y0]), vals[dty])
        t = tol(np.abs(vs).max() * 3 + abs(vals[dty]) + 1.0)  # as frm-stack, plus the rise, smaller than |v|
        agree(ev(col, vals), gonio.origin_lab, vs, kin, *args, True, **t)
        agree(ev(lab, vals), gonio.origin_lab, vs, kin, *args, False, **t)


def test_dty_and_origin_code():
    """dty_and_origin_lab: dif-dty's dty, and dif-column's origin at that dty (frm-stack with wedge and chi), for a
    tilted beam."""
    v = vec("v")
    om, w, ch, y0, psi, a = sp.symbols("omega w chi y0 psi a", real=True)
    k = sp.Matrix([sp.cos(a) * sp.cos(psi), sp.cos(a) * sp.sin(psi), sp.sin(a)])
    lab0 = ry(sp.rad(w)) * rx(sp.rad(ch)) * rz(sp.rad(om)) * v
    dty = y0 + k[1] / k[0] * lab0[0] - lab0[1]
    lab = lab0 + sp.Matrix([0, dty - y0, 0])
    col = lab + Z * (lab[0] * sp.cos(psi) + lab[1] * sp.sin(psi)) * sp.tan(a)
    r = rng(21)
    for _ in range(3):
        vals = dict(zip(v, r.normal(size=3) * 50))
        vals.update({om: r.uniform(-180, 180), w: r.normal(), ch: r.normal(), y0: r.normal(), psi: r.normal() * 0.1,
                     a: r.normal() * 0.05})  # fmt: skip
        kin = 2.0 * ev(k, vals)
        vs = np.array([vals[x] for x in v])
        t = tol(np.abs(vs).max() * 3 + abs(vals[y0]) + 1.0)  # as test_dty_code and test_column_code
        with float64():
            frame = geometry_frame(vals[w], vals[ch], vals[y0])
        agree(float(evaluate(dty, vals)), lambda *z: gonio.dty_and_origin_lab(*z)[0], vs, kin, vals[om], frame, **t)
        agree(ev(col, vals), lambda *z: gonio.dty_and_origin_lab(*z)[1], vs, kin, vals[om], frame, **t)


def test_raytrace():
    """dif-raytrace: Cramer's rule for o + t k = d0 + s_c S + f_c F. The solution is unchanged by scaling k."""
    o, k, d0, S, F = vec("o"), vec("k"), vec("d"), vec("S"), vec("F")
    s_c, f_c, t = sp.symbols("s_c f_c t", real=True)
    sol = sp.solve(list(o + t * k - d0 - s_c * S - f_c * F), [s_c, f_c, t], dict=True)[0]
    n = k.dot(S.cross(F))
    assert is_zero(sol[s_c] - k.dot(F.cross(d0 - o)) / n)
    assert is_zero(sol[f_c] - k.dot((d0 - o).cross(S)) / n)


def test_raytrace_code():
    from anri.geom import detector

    o, k, d0, S, F = vec("o"), vec("k"), vec("d"), vec("S"), vec("F")
    n = k.dot(S.cross(F))
    sf = sp.Matrix([k.dot(F.cross(d0 - o)) / n, k.dot((d0 - o).cross(S)) / n])
    r = rng(15)
    for _ in range(3):
        kv = np.array([1.0, *(r.normal(size=2) * 0.2)])
        vals = {**dict(zip(o, r.normal(size=3) * 100)), **dict(zip(k, kv))}
        vals.update(dict(zip(d0, [150000.0, *(r.normal(size=2) * 1000)])))
        vals.update(dict(zip(S, [0.1, 0.3, 75.0])))
        vals.update(dict(zip(F, [0.2, -75.0, 0.4])))
        arrs = [np.array([vals[x] for x in m]) for m in (k, o, S, F, d0)]
        # numerators sum terms up to |k| |F| |d0 - o| (and |o| for the code's separate origin term); over |n|
        k_, o_, S_, F_, d_ = arrs
        t = tol(np.linalg.norm(k_) * 75.0 * (np.linalg.norm(d_) + np.linalg.norm(o_)) / abs(k_ @ np.cross(S_, F_)))
        agree(ev(sf, vals), lambda *a: np.array(detector.raytrace_to_det(*a)), *arrs, **t)


def centroid_expr(ubi: np.ndarray, pos: np.ndarray, hkl: tuple, etasign: float, lam: sp.Expr, kdir: np.ndarray,
                  ky: sp.Expr, kz: sp.Expr, wedge: float, chi: float, dty: float | None, y0: float, det: tuple,
                  column: bool, delta: sp.MatrixBase | None = None, dom: sp.Expr = 0) -> dict:  # fmt: skip
    """The centroid chain from the page's equations: g = UBI^-1 h (frm-g), turned to first order by a sample-frame
    rotation delta (ps-rotation); k_in along k + k_y e_h + k_z e_v, normalised to 1 / lambda; omega (dif-omega,
    dif-omega-harmonic) for that k_in in the sample frame (frm-stack at omega = 0), plus dom (to differentiate);
    k_out = g_lab + k_in (dif-laue); dty (dif-dty, if None) and the origin (frm-stack, raised for a column by
    dif-column, the beam's k_in); the pixel (dif-raytrace)."""
    F = lambda x: sp.Float(float(x), 30)
    U = sp.Matrix(3, 3, [F(x) for x in np.ravel(ubi)])
    g = U.inv() * sp.Matrix(hkl)
    if delta is not None:
        g = g + delta.cross(g)
    psi, a = sp.atan2(F(kdir[1]), F(kdir[0])), sp.atan2(F(kdir[2]), sp.sqrt(F(kdir[0]) ** 2 + F(kdir[1]) ** 2))
    kh, e_h, e_v = beam_frame(psi, a)
    kin_dir = kh + ky * e_h + kz * e_v
    k_in = kin_dir / sp.sqrt(kin_dir.dot(kin_dir)) / lam
    WC = ry(sp.rad(F(wedge))) * rx(sp.rad(F(chi)))
    k_s = WC.T * k_in
    g_par = g.dot(Z) * Z
    al, be = k_s.dot(g - g_par), k_s.dot(Z.cross(g - g_par))
    de = -g.dot(g) / 2 - k_s.dot(g_par)
    R = sp.sqrt(al**2 + be**2)
    phi = sp.atan2(al, be)
    om_exact = sp.asin(de / R) - phi if etasign > 0 else -sp.asin(de / R) - phi - sp.pi
    # downstream of omega, omega is the symbol dom's value plus its own (dom = 0): its derivatives stay small
    om = (om_exact if delta is not None else sp.N(om_exact, 40)) + dom
    WCR = WC * rz(om)
    k_out = WCR * g + k_in
    v = sp.Matrix([F(x) for x in pos])
    lab0 = WCR * v
    if dty is None:
        dty = sp.Float(y0, 30) + kin_dir[1] / kin_dir[0] * lab0[0] - lab0[1]
    lab = lab0 + sp.Matrix([0, dty - F(y0), 0])
    if column:
        lab = lab + Z * (lab[0] * sp.cos(psi) + lab[1] * sp.sin(psi)) * sp.tan(a)
    Sv, Fv, d0 = (sp.Matrix([F(x) for x in d]) for d in det)
    n = k_out.dot(Sv.cross(Fv))
    sc, fc = k_out.dot(Fv.cross(d0 - lab)) / n, k_out.dot((d0 - lab).cross(Sv)) / n
    return {"centroid": sp.Matrix([sc, fc, sp.deg(om)]), "dty": dty, "k_in": kin_dir, "k_out": k_out, "lab": lab,
            "R": R, "delta": de, "g": g, "n": n, "det": (Sv, Fv, d0)}  # fmt: skip


def centroid_tol(e: dict, dom: sp.Symbol, k: np.ndarray, lam: float) -> tuple:
    """Rounding bounds of the chain in float64: omega as test_omega_code (|k|^2 + |g|^2 over R, times arcsin's
    condition, in degrees, plus 360 for the shifts); the pixel as test_raytrace_code (terms |k_out| |f| (|d0| + |o|)
    over |n|), plus omega's error through d(s, f) / d omega, and the origin's (16 ulps of |o|) over a pixel."""
    ev0 = lambda x: float(sp.N(x.subs(dom, 0), 30))
    gg, R, de = ev0(e["g"].dot(e["g"])), ev0(e["R"]), ev0(e["delta"])
    t_om = 16 * EPS * (np.degrees((1 / lam**2 + gg) / R / np.sqrt(1 - (de / R) ** 2)) + 360.0)
    ds = [abs(ev0(sp.diff(e["centroid"][i], dom))) for i in range(2)]
    Sv, Fv, d0 = (np.array([float(x) for x in v]) for v in e["det"])
    ko, o = ev0(e["k_out"].norm()), np.array([ev0(x) for x in e["lab"]])
    px = min(np.linalg.norm(Sv), np.linalg.norm(Fv))
    t_ray = 16 * EPS * ko * np.linalg.norm(Fv) * (np.linalg.norm(d0) + np.linalg.norm(o)) / abs(ev0(e["n"]))
    t_sf = [t_ray + np.radians(t_om) * d + 16 * EPS * np.linalg.norm(o) / px for d in ds]
    return t_om, t_sf


def centroid_rotation_jacobian(ubi: np.ndarray, pos: np.ndarray, hkl: tuple, etasign: float, lam: float,
                               kdir: np.ndarray, wedge: float, chi: float, dty: float, y0: float, det: tuple,
                               column: bool) -> np.ndarray:  # fmt: skip
    """d(s_c, f_c, omega in degrees) / d delta at delta = 0, for a sample-frame rotation of the lattice (ps-rotation:
    g -> g + delta x g, so dg / d delta = -[g]x), by the chain rule through g and omega: the chain of centroid_expr
    with g and omega as symbols, omega's dependence on g from dif-omega (dif-omega-harmonic in g), each part
    differentiated exactly."""
    F = lambda x: sp.Float(float(x), 30)
    G, w = vec("G"), sp.Symbol("w")
    U = sp.Matrix(3, 3, [F(x) for x in np.ravel(ubi)])
    g0 = U.inv() * sp.Matrix(hkl)
    psi, a = sp.atan2(F(kdir[1]), F(kdir[0])), sp.atan2(F(kdir[2]), sp.sqrt(F(kdir[0]) ** 2 + F(kdir[1]) ** 2))
    kh, _, _ = beam_frame(psi, a)
    k_in = kh / F(lam)
    WC = ry(sp.rad(F(wedge))) * rx(sp.rad(F(chi)))
    k_s = WC.T * k_in
    g_par = G.dot(Z) * Z
    al, be = k_s.dot(G - g_par), k_s.dot(Z.cross(G - g_par))
    de = -G.dot(G) / 2 - k_s.dot(g_par)
    om = sp.asin(de / sp.sqrt(al**2 + be**2)) - sp.atan2(al, be)
    om = om if etasign > 0 else -sp.asin(de / sp.sqrt(al**2 + be**2)) - sp.atan2(al, be) - sp.pi
    at_g = dict(zip(G, g0))
    w0 = sp.N(om.subs(at_g), 40)
    dw_dG = sp.Matrix([[sp.N(sp.diff(om, x).subs(at_g), 30) for x in G]])
    WCR = WC * rz(w)
    k_out = WCR * G + k_in
    lab = WCR * sp.Matrix([F(x) for x in pos]) + sp.Matrix([0, F(dty) - F(y0), 0])
    if column:
        lab = lab + Z * (lab[0] * sp.cos(psi) + lab[1] * sp.sin(psi)) * sp.tan(a)
    Sv, Fv, d0 = (sp.Matrix([F(x) for x in d]) for d in det)
    n = k_out.dot(Sv.cross(Fv))
    sf = sp.Matrix([k_out.dot(Fv.cross(d0 - lab)) / n, k_out.dot((d0 - lab).cross(Sv)) / n])
    at = {**at_g, w: w0}
    dsf_dG = sp.Matrix(2, 3, lambda i, j: sp.N(sp.diff(sf[i], G[j]).subs(at), 30))
    dsf_dw = sp.Matrix([sp.N(sp.diff(sf[i], w).subs(at), 30) for i in range(2)])
    dG = -skew(g0)
    J = sp.Matrix.vstack((dsf_dG + dsf_dw * dw_dG) * dG, dw_dG * dG * 180 / sp.pi)
    return np.array(J.evalf(30).tolist(), float)


def _centroid_case() -> dict:
    """A rotated Fe grain off the axis, a tilted beam and goniometer, and a tilted detector at 150 mm."""
    from anri.crystal.lattice import lpars_to_B
    from anri.geom.detector import detector_basis_vectors_lab, detector_transforms

    pars = {"y_center": 1024.0, "y_size": 75.0, "tilt_y": 2e-3, "z_center": 1030.0, "z_size": 75.0, "tilt_z": -1e-3,
            "tilt_x": 3e-3, "distance": 150e3, "o11": 1, "o12": 0, "o21": 0, "o22": 1}  # fmt: skip
    with float64():
        B = np.asarray(lpars_to_B(np.array([2.8694] * 3 + [90.0] * 3)))
        det = tuple(np.asarray(x) for x in detector_basis_vectors_lab(*detector_transforms(*pars.values())))
    U = np.asarray(evaluate(cayley(sp.Matrix([sp.Rational(2, 10), sp.Rational(-3, 10), sp.Rational(1, 10)])), {}))
    return {"ubi": np.linalg.inv(U @ B), "pos": np.array([20.0, -10.0, 5.0]), "lam": 0.3, "wedge": 1.0, "chi": -2.0,
            "k": np.array([1.0, 0.02, 0.01]), "y0": 0.7, "det": det}  # fmt: skip


def test_divergence_code():
    """hkl_to_k_omega: k_in is k + k_y e_h + k_z e_v (before normalising), and k_out, omega follow dif-laue and
    dif-omega for it, tilted beam and goniometer."""
    from anri.fwd.peak import hkl_to_k_omega

    c = _centroid_case()
    dom = sp.Symbol("dom")
    for hkl, es in (((1, 1, 0), 1.0), ((2, 0, 0), -1.0)):
        e = centroid_expr(c["ubi"], c["pos"], hkl, es, sp.Float(c["lam"], 30), c["k"], sp.Float(2e-4, 30),
                          sp.Float(-3e-4, 30), c["wedge"], c["chi"], None, c["y0"], c["det"], True, dom=dom)  # fmt: skip
        with float64():
            frame = geometry_frame(c["wedge"], c["chi"], c["y0"])
        args = (c["ubi"], np.array(hkl, float), es, c["lam"], c["k"], 2e-4, -3e-4, frame)
        t_om, _ = centroid_tol(e, dom, c["k"], c["lam"])
        # k_in: a unit vector plus small tilts along unit vectors, 16 ulps of 1; k_out: g turned (16 ulps of |g| =
        # 2 sin(theta) / lambda < 2 / lambda) by omega, whose error moves it by |g| times it in radians
        sub = lambda x: x.subs(dom, 0)
        agree(ev(sub(e["k_in"]), {}), lambda *z: hkl_to_k_omega(*z)[0], *args, **tol(1.0))
        t_ko = 16 * EPS * 2 / c["lam"] + 2 / c["lam"] * np.radians(t_om)
        agree(ev(sub(e["k_out"]), {}), lambda *z: hkl_to_k_omega(*z)[1], *args, rtol=0, atol=t_ko)
        om = (float(evaluate(sub(e["centroid"][2]), {})) + 180) % 360 - 180
        agree(om, lambda *z: hkl_to_k_omega(*z)[2], *args, rtol=0, atol=t_om)


def test_centroid_code():
    """get_centroid (column and cube, given dty), get_centroid_scan (dty from dif-dty) and get_centroid_box (dty = y0
    = 0, a cube) against the chain, tilted beam, goniometer and detector, both branches."""
    from anri.fwd.box import get_centroid_box
    from anri.fwd.peak import get_centroid
    from anri.fwd.scan import get_centroid_scan

    c = _centroid_case()
    dom = sp.Symbol("dom")
    L, z = sp.Float(c["lam"], 30), sp.Integer(0)
    with float64():
        frame, frame0 = (geometry_frame(c["wedge"], c["chi"], y0) for y0 in (c["y0"], 0.0))
    for hkl, es in (((1, 1, 0), 1.0), ((2, 0, 0), -1.0), ((2, 1, 1), 1.0)):
        h = np.array(hkl, float)
        args = (c["ubi"], c["pos"], h, es, c["lam"], c["k"], 0.0, 0.0)
        cases = [  # (dty, y0, column) and the call
            ((1.3, c["y0"], True), lambda a=args: get_centroid(*a, frame, 1.3, *c["det"], True)),
            ((1.3, c["y0"], False), lambda a=args: get_centroid(*a, frame, 1.3, *c["det"], False)),
            ((None, c["y0"], True), lambda a=args: get_centroid_scan(*a, frame, *c["det"])),
            ((0.0, 0.0, False), lambda a=args: get_centroid_box(*a, frame0, *c["det"])),
        ]
        for (dty, y0, column), fn in cases:
            e = centroid_expr(c["ubi"], c["pos"], hkl, es, L, c["k"], z, z, c["wedge"], c["chi"], dty, y0, c["det"],
                              column, dom=dom)  # fmt: skip
            t_om, t_sf = centroid_tol(e, dom, c["k"], c["lam"])
            want = [float(evaluate(e["centroid"][i].subs(dom, 0), {})) for i in range(3)]
            want[2] = (want[2] + 180) % 360 - 180
            with float64():
                got, valid = fn()
            assert bool(valid)
            got = np.asarray(got, float)
            for i, t in enumerate([*t_sf, t_om]):
                np.testing.assert_allclose(got[i], want[i], rtol=0, atol=t)
            if dty is None:  # the scan's dty: as test_dty_code, plus omega's error through d dty / d omega
                d = sp.diff(e["dty"], dom).subs(dom, 0)
                t = 16 * EPS * (np.abs(c["pos"]).max() * 3 + abs(c["y0"])) + abs(float(evaluate(d, {}))) * np.radians(
                    t_om
                )
                np.testing.assert_allclose(got[3], float(evaluate(e["dty"].subs(dom, 0), {})), rtol=0, atol=t)


def motion() -> tuple:
    """The peak of g0 = k_out - k_in (beam along x, axis z, lab frame at the diffracting omega) after a rotation
    eps * d: the omega and eta derivatives in eps at 0, from the implicit function theorem on the Ewald condition."""
    th, eta, lam, om, eps = sp.symbols("theta eta lambda omega epsilon", real=True)
    d = vec("d")
    k_in = X / lam
    g0 = (sp.Matrix([sp.cos(2 * th), -sp.sin(2 * th) * sp.sin(eta), sp.sin(2 * th) * sp.cos(eta)]) - X) / lam
    g = rz(om) * (sp.eye(3) + eps * skew(d)) * g0  # first order in eps is exact for the derivative at 0
    ewald = k_in.dot(g) + g0.dot(g0) / 2  # |g| = |g0|: rotations keep it
    at0 = {om: 0, eps: 0}
    d_om = -ewald.diff(eps).subs(at0) / ewald.diff(om).subs(at0)
    k_out = g + k_in
    dk = (k_out.diff(om) * d_om + k_out.diff(eps)).subs(at0)
    k0 = k_out.subs(at0)
    d_eta = (-dk[1] * k0[2] + k0[1] * dk[2]) / (k0[1] ** 2 + k0[2] ** 2)  # d atan2(-k_y, k_z)
    return (th, eta, lam, d, g0), d_om, d_eta, dk


def test_rotation_motion():
    """dif-rotation-motion is the exact first derivative: d omega = -d_z - d_y cot(eta), d eta = d_x - d_y tan(theta)
    / sin(eta), and k_out . x (so 2 theta) does not change."""
    (th, eta, _, d, _), d_om, d_eta, dk = motion()
    assert is_zero(sp.trigsimp(d_om - (-d[2] - d[1] * sp.cot(eta))))
    assert is_zero(sp.trigsimp(d_eta - (d[0] - d[1] * sp.tan(th) / sp.sin(eta))))
    assert is_zero(dk[0])


def test_rotation_motion_consequences():
    """The consequences read off dif-rotation-motion's Jacobian J: an isotropic spread sigma widens a peak by
    sigma / |sin(eta)| in omega and sigma sqrt(1 + tan^2(theta) / sin^2(eta)) in eta (the diagonal of J J^T), and a
    rotation about g itself does not move it (J g0 = 0)."""
    (th, eta, _, _, g0), _, _, _ = motion()
    J = sp.Matrix([[0, -sp.cot(eta), -1], [1, -sp.tan(th) / sp.sin(eta), 0]])
    JJ = J * J.T
    assert is_zero(sp.trigsimp(JJ[0, 0] - 1 / sp.sin(eta) ** 2))
    assert is_zero(JJ[1, 1] - (1 + sp.tan(th) ** 2 / sp.sin(eta) ** 2))
    assert is_zero(sp.expand_trig(J * g0))


def test_rotation_motion_code():
    """dif-rotation-motion against JAX derivatives of omega_solns and k_out_to_tth_eta, for a lattice rotated about lab
    x, y and z at the diffracting omega (beam along x, no tilts)."""
    lam = 0.3
    kv = np.array([1 / lam, 0, 0])
    r = rng(16)

    def peak(eps: jax.Array, g: np.ndarray, om0: jax.Array, axis: np.ndarray, etasign: float) -> jax.Array:
        Rl = rmat_from_axis_angle(axis, jax.numpy.degrees(eps))
        f0 = geometry_frame(0.0, 0.0, 0.0)  # no tilts: the frame is the identity
        g_new = gonio.scan_to_sample(Rl @ gonio.scan_to_lab(g, f0, om0, 0.0), f0, om0, 0.0)
        om = scatter.omega_solns(g_new, etasign, kv)[0]
        k_out = gonio.scan_to_lab(g_new, f0, om, 0.0) + kv
        tth, eta = scatter.k_out_to_tth_eta(k_out, kv)
        return jax.numpy.radians(jax.numpy.stack([om, eta, tth]))

    with float64():
        for _ in range(3):
            g = random_reflection(r, kv)
            for etasign in (1.0, -1.0):
                om0 = scatter.omega_solns(g, etasign, kv)[0]
                tth, eta = scatter.k_out_to_tth_eta(
                    np.asarray(gonio.scan_to_lab(g, geometry_frame(0.0, 0.0, 0.0), om0, 0.0)) + kv, kv
                )
                th, et = np.radians(float(tth)) / 2, np.radians(float(eta))
                expected = np.array([[0, -1 / np.tan(et), -1], [1, -np.tan(th) / np.sin(et), 0], [0, 0, 0]])
                got = np.stack([jax.jacfwd(peak)(0.0, g, om0, ax, etasign) for ax in np.eye(3)], 1)
                # forward-mode derivatives of the same chain: errors of the size of the largest derivative, which
                # grows as 1 / |sin(eta)|, times the 1 / |sin(eta)| amplification of omega's solution
                np.testing.assert_allclose(got, expected, **tol(np.abs(expected).max() / abs(np.sin(et))))
