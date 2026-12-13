"""Proofs of docs/source/theory/parameters.rst: the SI's hc, a group's covariance under a change of units, and the
rotation about the beam (the detector, the goniometer's stack, the polarisation factor), ImageD11's parameters, and
other programs' geometry (a detector placed by vectors, another lab, pyFAI's half pixel, its oriented detector files
and the PONI file anri writes)."""

import json

import numpy as np
import pytest
import sympy as sp

from anri.geom import detector, gonio
from anri.maths.utils import float64
from tests.theory.common import agree, cayley, evaluate, is_zero, rng, rounds_to, rx, ry, rz, tol, vec, write_spline


def test_hc():
    """par-energy: h, c and e are exact in the SI (2019), so hc / e is an exact rational in eV m; times 1e7 it is in
    keV angstrom, and 12.398419843320026 is its float64."""
    h = sp.Rational("6.62607015e-34")  # J s
    c = sp.Integer(299792458)  # m / s
    e = sp.Rational("1.602176634e-19")  # C: J per eV
    hc = h * c / e * sp.Integer(10) ** 10 / sp.Integer(10) ** 3  # eV m -> eV angstrom -> keV angstrom
    assert float(hc) == 12.398419843320026


def test_correlation():
    """par-corr: from a symmetric Sigma = D C D (par-cov), sqrt(Sigma_ii) = sigma_i, the symmetrised quotient is
    C_ik, and the diagonal is 1: the written numbers give Sigma back."""
    s1, s2, s3 = sp.symbols("sigma1 sigma2 sigma3", positive=True)
    c12, c13, c23 = sp.symbols("c12 c13 c23", real=True)
    C = sp.Matrix([[1, c12, c13], [c12, 1, c23], [c13, c23, 1]])
    S = sp.diag(s1, s2, s3) * C * sp.diag(s1, s2, s3)
    su = [sp.sqrt(S[i, i]) for i in range(3)]
    assert all(is_zero(a - b) for a, b in zip(su, (s1, s2, s3)))
    W = sp.Matrix(3, 3, lambda i, k: 1 if i == k else (S[i, k] + S[k, i]) / (2 * su[i] * su[k]))
    assert is_zero(W - C)
    assert is_zero(sp.diag(*su) * W * sp.diag(*su) - S)


def test_correlation_code():
    """anri's correlation equals par-corr evaluated exactly (30 digits) on a float64 covariance that is symmetric only
    to its rounding; its symmetry and unit diagonal are exact."""
    from anri.io import params

    r = rng(31)
    a = r.normal(size=(5, 5)) * np.array([1.5, 0.004, 0.003, 2e-6, 9e-6])  # a fit's scales: um, px, px, rad, rad
    cov = a @ a.T
    cov = cov + np.triu(cov, 1) * 1e-15  # asymmetric at the level of a computed inverse's rounding
    _, c = params.correlation(cov)
    np.testing.assert_array_equal(c, c.T)
    np.testing.assert_array_equal(np.diag(c), 1.0)
    F = lambda x: sp.Float(float(x), 30)
    exact = np.array([[1.0 if i == k else float((F(cov[i, k]) + F(cov[k, i])) / (2 * sp.sqrt(F(cov[i, i]) * F(cov[k, k]))))
                       for k in range(5)] for i in range(5)])  # fmt: skip
    exact_su = np.array([float(sp.sqrt(F(cov[i, i]))) for i in range(5)])
    # su: one correctly rounded sqrt; C: a sum, a sqrt per factor, a product and a quotient, each <= 1/2 ulp, on
    # values <= 1 in magnitude: 4 ulps of 1 bound it (tol's gamma_k with k = 4)
    agree(exact_su, lambda x: params.correlation(x)[0], cov, rtol=2 * float(np.finfo(float).eps), atol=0.0)
    agree(exact, lambda x: params.correlation(x)[1], cov, **tol(1.0, 4))


def test_cov_units():
    """par-cov-units: with Sigma = D C D and J diagonal, J Sigma J^T = D' C' D' with D' = |J| D and C' = s C s,
    s = sgn J. And par-energy's derivative: d lambda / dE = -lambda / E, negative."""
    s1, s2, s3, j1, j2, j3 = sp.symbols("sigma1 sigma2 sigma3 j1 j2 j3", positive=True)
    c12, c13, c23 = sp.symbols("c12 c13 c23", real=True)
    C = sp.Matrix([[1, c12, c13], [c12, 1, c23], [c13, c23, 1]])
    D = sp.diag(s1, s2, s3)
    J = sp.diag(j1, -j2, j3)  # the second quantity's derivative negative (an energy for a wavelength)
    sgn = sp.diag(1, -1, 1)
    D2 = sp.diag(j1 * s1, j2 * s2, j3 * s3)
    assert is_zero(J * D * C * D * J.T - D2 * (sgn * C * sgn) * D2)
    E, hc = sp.symbols("E hc", positive=True)
    lam = hc / E
    assert is_zero(sp.diff(lam, E) + lam / E)


def _det(s, f, zc, yc, pz, py, L, tx, ty, tz, o11, o12, o21, o22) -> sp.Matrix:
    """frm-det, tilts in radians."""
    zy = sp.Matrix([[o11, o12], [o21, o22]]) * sp.Matrix([pz * (s - zc), py * (f - yc)])
    return sp.Matrix([L, 0, 0]) + rx(tx) * ry(ty) * rz(tz) * sp.Matrix([0, zy[1], zy[0]])


def test_roll():
    """par-roll: Q = R_x(alpha) keeps the beam and turns frm-det's detector into the one with tilt_x + alpha. With Q k = k,
    the Ewald condition's |k / lambda + Q g| is |k / lambda + g|, and the meeting of a ray o + t k_out with a plane
    d0 + s S + f F has the same (s, f, t) when o, k_out, d0, S and F all turn by Q."""
    al = sp.Symbol("alpha", real=True)
    sym = sp.symbols("s f z_c y_c p_z p_y L t_x t_y t_z o11 o12 o21 o22", real=True)
    tx = sym[7]
    Q = rx(al)
    k = sp.Matrix([1, 0, 0])
    assert is_zero(Q * k - k)
    assert is_zero(Q * _det(*sym) - _det(*sym).subs(tx, tx + al))
    g, lam = vec("g"), sp.Symbol("lambda", positive=True)
    q = k / lam + Q * g
    q0 = k / lam + g
    assert is_zero(q.dot(q) - q0.dot(q0))
    o, kout, d0, S, F = vec("o"), vec("k"), vec("d"), vec("S"), vec("F")
    s, f, t = sp.symbols("s f t", real=True)
    sol = sp.solve(list(o + t * kout - d0 - s * S - f * F), [s, f, t], dict=True)[0]
    turned = sp.solve(list(Q * (o + t * kout - d0 - s * S - f * F)), [s, f, t], dict=True)[0]
    for x in (s, f, t):
        assert is_zero(turned[x] - sol[x])


def test_roll_stack():
    """par-roll-stack: with n = R_y(w) R_x(c) z (the omega axis) and Q = R_x(alpha), sin alpha = n_y / r and
    cos alpha = n_z / r (r = sqrt(n_y^2 + n_z^2)), Q n = (n_x, 0, r) = R_y(w') z with sin w' = n_x, cos w' = r. So
    M = R_y(w')^T Q R_y(w) R_x(c) is a proper rotation keeping z: a turn about z, which commutes with R_z(omega). Then
    Q (dty y + R_y(w) R_x(c) R_z(omega) v) = dty Q y + R_y(w') R_z(omega) M v."""
    w, c, om, dty = sp.symbols("w c omega dty", real=True)
    v = vec("v")
    z, y = sp.Matrix([0, 0, 1]), sp.Matrix([0, 1, 0])
    n = ry(w) * rx(c) * z
    assert is_zero(n - sp.Matrix([sp.sin(w) * sp.cos(c), -sp.sin(c), sp.cos(w) * sp.cos(c)]))
    r = sp.sqrt(sp.sin(c) ** 2 + sp.cos(w) ** 2 * sp.cos(c) ** 2)
    sa, ca = n[1] / r, n[2] / r
    Q = sp.Matrix([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])  # R_x(alpha)
    sw, cw = n[0], r
    Ryw = sp.Matrix([[cw, 0, sw], [0, 1, 0], [-sw, 0, cw]])  # R_y(w')
    assert is_zero(ca**2 + sa**2 - 1) and is_zero(cw**2 + sw**2 - 1)  # both are rotations: n is a unit vector
    assert is_zero(sa * sp.cos(w) * sp.cos(c) + ca * sp.sin(c))  # tan alpha = -tan c / cos w
    assert is_zero(Q * n - Ryw * z)
    M = Ryw.T * Q * ry(w) * rx(c)
    assert is_zero(M * z - z)
    assert is_zero(M.T * M - sp.eye(3))
    # an orthogonal M with M z = z has third row and column (0, 0, 1); with det 1 its top 2 x 2 block is a turn
    assert is_zero(M[2, :] - sp.Matrix([[0, 0, 1]]))
    assert is_zero(M[0, 0] - M[1, 1]) and is_zero(M[0, 1] + M[1, 0])
    assert is_zero(M * rz(om) - rz(om) * M)
    lhs = Q * (dty * y + ry(w) * rx(c) * rz(om) * v)
    assert is_zero(lhs - (dty * Q * y + Ryw * rz(om) * M * v))


def test_roll_polarisation():
    """par-roll-pol: with a = k_out . e_h and b = k_out . e_v, turning the beam frame by alpha about the beam
    (e_h -> cos e_h + sin e_v, e_v -> -sin e_h + cos e_v) changes int-pol's P at the rate -2 p a b at alpha = 0. As
    (k, e_h, e_v) are orthonormal, a^2 + b^2 = 1 - cos^2 2theta = sin^2 2theta, and sin^2 2theta -+ 2ab = (a -+ b)^2
    >= 0 bounds the rate by p sin^2 2theta. Then the sizes quoted on the page."""
    a, b, p, al, tth = sp.symbols("a b p alpha two_theta", real=True)
    a2 = a * sp.cos(al) + b * sp.sin(al)
    b2 = -a * sp.sin(al) + b * sp.cos(al)
    P = (1 + p) / 2 * (1 - a2**2) + (1 - p) / 2 * (1 - b2**2)
    assert is_zero(sp.diff(P, al).subs(al, 0) + 2 * p * a * b)
    k_out = sp.Matrix([sp.cos(tth), a, b])  # in the orthonormal basis (k, e_h, e_v)
    unit = {b**2: 1 - sp.cos(tth) ** 2 - a**2}
    s2 = sp.sin(tth) ** 2
    assert is_zero((k_out.dot(k_out) - 1).subs(unit))  # a unit vector
    assert is_zero(((a**2 + b**2) - s2).subs(unit))
    for sign in (1, -1):
        assert is_zero((a**2 + b**2 - sign * 2 * a * b) - (a - sign * b) ** 2)
    # the sizes: 1 mrad at 2theta = 20 degrees; dty = 500 um at 1 mrad, vertically and horizontally; 75 um pixels
    assert rounds_to(sp.Rational(1, 1000) * sp.sin(sp.rad(20)) ** 2, "1.2e-4")
    assert rounds_to(500 * sp.sin(sp.Rational(1, 1000)), "0.5")
    assert rounds_to(500 * sp.sin(sp.Rational(1, 1000)) / 75, "0.007")
    assert rounds_to(500 * (1 - sp.cos(sp.Rational(1, 1000))) * 1000, "0.25")  # nm


def _import(p: dict, s_l: sp.Expr) -> dict:
    """par-imaged11 and par-imaged11-chi, angles in radians: ImageD11's parameters to anri's."""
    w, c = -p["wedge"], p["chi"]
    r = sp.sqrt(sp.sin(c) ** 2 + sp.cos(w) ** 2 * sp.cos(c) ** 2)
    return {"L": s_l * p["distance"], "p_y": s_l * p["y_size"], "t_x": p["tilt_x"] + sp.atan(-sp.tan(c) / sp.cos(w)),
            "w": sp.atan2(sp.sin(w) * sp.cos(c), r)}  # fmt: skip


def _export(a: dict, s_l: sp.Expr) -> dict:
    """The inverse, with chi = 0."""
    return {"distance": a["L"] / s_l, "y_size": a["p_y"] / s_l, "tilt_x": a["t_x"], "wedge": -a["w"], "chi": 0}


def test_imaged11_round_trip():
    """par-imaged11, par-imaged11-chi: importing an export gives anri's parameters back (|w| < 90 degrees), and
    exporting an import gives the ImageD11 file back when its chi is zero. With chi != 0 the import's w' and t_x' are
    par-roll-stack's (test_roll_stack): the same geometry."""
    L, py, tx = sp.symbols("L p_y t_x", real=True)
    w = sp.Symbol("w", real=True)
    s_l = sp.Symbol("s_l", positive=True)
    a = {"L": L, "p_y": py, "t_x": tx, "w": w}
    back = _import(_export(a, s_l), s_l)
    assert is_zero(back["L"] - L) and is_zero(back["p_y"] - py) and is_zero(back["t_x"] - tx)
    for w0 in (sp.Rational(-13, 10), sp.Rational(-1, 7), sp.Integer(0), sp.Rational(2, 5), sp.Rational(3, 2)):
        assert is_zero(back["w"].subs(w, w0) - w0)  # atan2(sin w, |cos w|) = w on |w| < pi / 2: sympy does not
        # simplify atan2 under that condition, so exactly at points across it
    d, ys, t, wedge = sp.symbols("distance y_size tilt_x wedge", real=True)
    p = {"distance": d, "y_size": ys, "tilt_x": t, "wedge": wedge, "chi": 0}
    again = _export(_import(p, s_l), s_l)
    assert is_zero(again["distance"] - d) and is_zero(again["y_size"] - ys) and is_zero(again["tilt_x"] - t)
    for w0 in (sp.Rational(-13, 10), sp.Rational(1, 3)):
        assert is_zero(again["wedge"].subs(wedge, w0) - w0)


_ORIENTATIONS = [(1, 0, 0, 1), (-1, 0, 0, 1), (1, 0, 0, -1), (-1, 0, 0, -1),
                 (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, -1, 0), (0, -1, -1, 0)]  # fmt: skip


def test_det_basis():
    """par-det-basis, from frm-det: the steps are frm-det's derivatives in s and f and d_0 its value at (0, 0); for
    every o-matrix u_s x u_f = -det(O) x, so R x = -det(O) R (u_s x u_f) = -det(O) s_hat x f_hat (a rotation keeps
    cross products); R_x R_y R_z has R_13 = sin t_y, (-R_12, R_11) = cos t_y (sin t_z, cos t_z) and (-R_23, R_33) =
    cos t_y (sin t_x, cos t_x); and the linear system's solution is (z_c, y_c, L)."""
    sym = sp.symbols("s f z_c y_c p_z p_y L t_x t_y t_z o11 o12 o21 o22", real=True)
    s, f, zc, yc, pz, py, L, tx, ty, tz, o11, o12, o21, o22 = sym
    v = _det(*sym)
    R = rx(tx) * ry(ty) * rz(tz)
    S_s, S_f, d0 = v.diff(s), v.diff(f), v.subs({s: 0, f: 0})
    assert is_zero(S_s - pz * R * sp.Matrix([0, o21, o11]))
    assert is_zero(S_f - py * R * sp.Matrix([0, o22, o12]))
    x = sp.Matrix([1, 0, 0])
    assert is_zero(d0 - (L * x - zc * S_s - yc * S_f))
    for o in _ORIENTATIONS:
        u_s, u_f = sp.Matrix([0, o[2], o[0]]), sp.Matrix([0, o[3], o[1]])
        det_o = o[0] * o[3] - o[1] * o[2]
        assert is_zero(u_s.cross(u_f) + det_o * x)
    assert is_zero(R[0, 2] - sp.sin(ty))
    assert is_zero(sp.Matrix([-R[0, 1], R[0, 0]]) - sp.cos(ty) * sp.Matrix([sp.sin(tz), sp.cos(tz)]))
    assert is_zero(sp.Matrix([-R[1, 2], R[2, 2]]) - sp.cos(ty) * sp.Matrix([sp.sin(tx), sp.cos(tx)]))
    a, b, c = sp.symbols("a b c", real=True)
    sol = sp.solve(list(a * S_s + b * S_f - c * x + d0), [a, b, c], dict=True)[0]
    assert is_zero(sp.Matrix([sol[a] - zc, sol[b] - yc, sol[c] - L]))


def test_det_basis_code():
    """detector_from_basis against par-det-basis: frm-det's steps and pixel (0, 0) at known parameters, evaluated
    exactly, give the parameters back, for every o-matrix (small tilts: the identity's R turns least). Tolerances:
    lengths through a 3 x 3 solve whose terms are L-sized and whose matrix is well conditioned (unit directions, scaled
    by p: twice L); the centre is a length over p (twice L / p); the sizes are norms of p-sized steps; tilts are atan2
    and arcsin of entries <= 1, after a cross product and a normalisation (4)."""
    sym = sp.symbols("s f z_c y_c p_z p_y L t_x t_y t_z o11 o12 o21 o22", real=True)
    s, f = sym[:2]
    r = rng(3)
    for o in _ORIENTATIONS:
        vals = dict(zip(sym[2:], [1021.3, 987.6, 75.0, 74.0, 150000.0, *(r.normal(size=3) * 0.02), *o]))
        v = _det(*sym)
        steps = [evaluate(v.diff(x).subs(vals), {}).reshape(-1) for x in (s, f)]
        d0 = evaluate(v.subs({s: 0, f: 0}).subs(vals), {}).reshape(-1)
        groups = {("z_center", "y_center"): 2 * 150000.0 / 74.0, ("z_size", "y_size"): 2 * 75.0,
                  ("distance",): 2 * 150000.0, ("tilt_x", "tilt_y", "tilt_z"): 4.0}  # fmt: skip
        names = dict(zip(("z_center", "y_center", "z_size", "y_size", "distance", "tilt_x", "tilt_y", "tilt_z"),
                         sym[2:10]))  # fmt: skip
        for keys, scale in groups.items():
            want = np.array([float(vals[names[k]]) for k in keys])

            def got(*a: object, keys: tuple = keys) -> np.ndarray:
                d = detector.detector_from_basis(*a)
                return np.array([d[k] for k in keys])

            agree(want, got, *steps, d0, **tol(scale))
        out = detector.detector_from_basis(*steps, d0)
        assert (out["o11"], out["o12"], out["o21"], out["o22"]) == o


def test_beam_move():
    """par-beam-move, from frm-stage and frm-gonio: in a stack of a translation, a rotation (any, about a pivot), a
    translation, the scanned rotation and a stage above, a change of a translation's offset below the scanned stage
    moves every point by the offset's change times its axis turned by the rotations below it, whatever the point, the
    scanned and the stage above's coordinates; so does frm-reduce's t_L (L applied to the origin). From frm-det: moving
    the distance and the centre by (c, a, b) moves every pixel by c x - a S_s - b S_f, so the (a, b, c) of
    par-det-basis's system with right-hand side -delta moves every pixel by delta."""
    q1, q3, q5, w, D = sp.symbols("q1 q3 q5 omega Delta", real=True)
    a1, a3, a5, p2, p4, v = vec("a1"), vec("a3"), vec("a5"), vec("p2"), vec("p4"), vec("v")
    R2, R4 = cayley(vec("k2")), cayley(vec("k4")) * rz(w)  # a rotation below, and the scanned one at omega

    def lab(q1: sp.Expr, q3: sp.Expr, x: sp.Matrix = v) -> sp.Matrix:  # frm-gonio: M1 M2 M3 M4 M5 x
        x = x + q5 * a5
        x = p4 + R4 * (x - p4)
        x = x + q3 * a3
        x = p2 + R2 * (x - p2)
        return x + q1 * a1

    assert is_zero(lab(q1 + D, q3) - lab(q1, q3) - D * a1)
    assert is_zero(lab(q1, q3 + D) - lab(q1, q3) - D * R2 * a3)  # d_3 = R_1 R_2 a_3, R_1 = I (a translation)

    def t_L(q1: sp.Expr, q3: sp.Expr) -> sp.Matrix:  # L = M1 M2 M3 T(p4) P applied to the origin
        return p2 + R2 * (q3 * a3 + p4 - p2) + q1 * a1

    assert is_zero(t_L(q1 + D, q3 + D) - t_L(q1, q3) - D * (a1 + R2 * a3))
    sym = sp.symbols("s f z_c y_c p_z p_y L t_x t_y t_z o11 o12 o21 o22", real=True)
    s, f, zc, yc = sym[:4]
    a, b, c = sp.symbols("a b c", real=True)
    pix = _det(*sym)
    S_s, S_f, x = pix.diff(s), pix.diff(f), sp.Matrix([1, 0, 0])
    moved = pix.subs({zc: zc + a, yc: yc + b, sym[6]: sym[6] + c}, simultaneous=True)
    assert is_zero(moved - pix - (c * x - a * S_s - b * S_f))


def test_beam_move_code():
    """beam_shift and translate against par-beam-move. beam_shift: TDXRD's difftz and diffty (translations at the
    floor, no rotation below) changed: the changes times their axes, exactly (products with 0 and 1); a rotation's
    change, or a translation's above omega, refused. translate: the distance and centre solving par-det-basis's
    system for -delta, at 30 digits from frm-det's steps; tolerances as test_det_basis_code's (a 3 x 3 solve of
    L-sized terms: twice L; the centre a length over p: twice L / p)."""
    from anri.geom import instrument

    inst = instrument.load("ESRF_ID11_TDXRD")
    got = instrument.beam_shift(inst, {"difftz": 2.5, "diffty": -14000.0, "diffry": 0.01},
                                {"difftz": 0.0, "diffty": -14303.9, "diffry": 0.01}, "diffrz")  # fmt: skip
    np.testing.assert_array_equal(got, [0.0, -14000.0 + 14303.9, 2.5])
    for changed in ({"diffry": 0.02}, {"samtx": 1.0}):
        with pytest.raises(ValueError, match="not a move of the beam"):
            instrument.beam_shift(inst, changed, {}, "diffrz")
    sym = sp.symbols("s f z_c y_c p_z p_y L t_x t_y t_z o11 o12 o21 o22", real=True)
    s, f = sym[:2]
    names = ("z_center", "y_center", "z_size", "y_size", "distance", "tilt_x", "tilt_y", "tilt_z", "o11", "o12", "o21",
             "o22")  # fmt: skip
    r = rng(5)
    for o in _ORIENTATIONS:
        vals = dict(zip(sym[2:], [1021.3, 987.6, 75.0, 74.0, 150000.0, *(r.normal(size=3) * 0.02), *o]))
        delta = r.normal(size=3) * 300.0
        pix = _det(*sym).subs(vals)
        A = sp.Matrix.hstack(pix.diff(s), pix.diff(f), sp.Matrix([-1, 0, 0]))
        dz, dy, dL = (sp.N(x, 30) for x in A.LUsolve(-sp.Matrix([sp.Float(x, 30) for x in delta])))
        want = {"z_center": vals[sym[2]] + dz, "y_center": vals[sym[3]] + dy, "distance": vals[sym[6]] + dL}
        pars = {k: float(vals[x]) for k, x in zip(names, sym[2:])}
        for keys, scale in ((("z_center", "y_center"), 2 * 150000.0 / 74.0), (("distance",), 2 * 150000.0)):

            def got(p: dict, d: np.ndarray, keys: tuple = keys) -> np.ndarray:
                t = detector.translate(p, d)
                return np.array([t[k] for k in keys])

            agree(np.array([float(want[k]) for k in keys]), got, pars, delta, **tol(scale))


def test_lab_import():
    """par-lab-import: with b = C x and e = C z for any rotation C (Cayley, rational in k), a = alpha b + beta e
    (beta > 0) and n0 = R_x(gamma) z across the beam, M is orthogonal with det 1 and takes b to x, e to n0 and a to
    alpha x + beta n0 (par-lab). A vector q normal to b and a is along e x b, and M q is along n0 x x: the offset
    delta of an axis that misses the beam."""
    k = vec("k")
    g, al = sp.symbols("gamma alpha", real=True)
    be = sp.Symbol("beta", positive=True)
    C = cayley(k)
    x, z = sp.Matrix([1, 0, 0]), sp.Matrix([0, 0, 1])
    b, e = C * x, C * z
    n0 = rx(g) * z
    M = sp.Matrix.hstack(x, n0.cross(x), n0) * sp.Matrix.hstack(b, e.cross(b), e).T
    assert is_zero(M.T * M - sp.eye(3))
    assert is_zero(M.det() - 1)
    assert is_zero(M * b - x) and is_zero(M * e - n0)
    a = al * b + be * e
    assert is_zero(M * a - (al * x + be * n0))
    assert is_zero(e.cross(b).dot(b)) and is_zero(e.cross(b).dot(a))  # e x b is normal to both
    assert is_zero(M * e.cross(b) - n0.cross(x))


def test_lab_import_code():
    """lab_rotation against M = R_x(gamma) C^T (par-lab-import's M for b = C x, e = C z: C^T takes them to x and z,
    R_x(gamma) takes z to n0 and keeps x). Entries <= 1 through two 3 x 3 products and normalisations."""
    r = rng(5)
    for _ in range(3):
        kv = r.normal(size=3) * 0.4
        gv = float(r.choice([0.0, 0.5, -1.2, np.pi / 2, np.pi]))
        k = sp.Matrix([sp.Float(x, 30) for x in kv])
        C = cayley(k)
        b, e = C * sp.Matrix([1, 0, 0]), C * sp.Matrix([0, 0, 1])
        a = sp.Rational(3, 10) * b + sp.Rational(7, 5) * e
        n0 = rx(sp.Float(gv, 30)) * sp.Matrix([0, 0, 1])
        want = evaluate(rx(sp.Float(gv, 30)) * C.T, {})
        args = [evaluate(m, {}).reshape(-1) for m in (b, a, n0)]
        args[2][0] = 0.0  # across the beam exactly
        agree(want, gonio.lab_rotation, *args, **tol(1.0, 32))


def test_half_pixel():
    """par-pyfai-spatial: an undistorted pixel d' has its corners at d' p and (d' + 1) p, so their mean over p, less
    1/2, is d' and the map is zero after the flip (phi(phi(d)) = d); ImageD11's reading (mean over p, less d) is 1/2.
    And the size: half a 75 um pixel at 150 mm is 2.5e-4 rad."""
    d, p, N = sp.symbols("d p N", real=True)
    for flip in (False, True):
        phi = (lambda u: N - 1 - u) if flip else (lambda u: u)
        dp = phi(d)  # pyFAI's index of raw pixel d
        mean = (dp * p + (dp + 1) * p) / 2
        assert is_zero(phi(mean / p - sp.Rational(1, 2)) - d)
        assert is_zero(phi(phi(d)) - d)
    mean = (d * p + (d + 1) * p) / 2
    assert is_zero(mean / p - d - sp.Rational(1, 2))
    assert rounds_to(sp.Rational(1, 2) * 75 / 150000, "2.5e-4")


def test_corner_maps():
    """par-spatial, edf corners: corner k of pixel d sits at its undistorted corner i_k (d or d + 1, Fit2D's and pyFAI's
    coordinates) plus its displacement C_k, so c_k = (i_k + C_k) p. The nexus form with o = 1/2 then gives the mean of
    the four displacements, along each axis; and zero for an undistorted detector."""
    d, p = sp.symbols("d p", real=True)
    C = sp.symbols("C0:4", real=True)
    i = (d, d + 1, d + 1, d)  # the corners' undistorted positions along one axis (two at each edge)
    c = [(i[k] + C[k]) * p for k in range(4)]
    mean = sum(c) / 4
    assert is_zero(mean / p - sp.Rational(1, 2) - d - sum(C) / 4)
    assert is_zero((mean / p - sp.Rational(1, 2) - d).subs({x: 0 for x in C}))


def _lab_points(table: dict, pixels: list) -> np.ndarray:
    """A detector table's pixels in the lab, by frm-det (anri's det_to_lab, checked in test_frames)."""
    from anri.io import params

    p = params.detector_pars(table)
    with float64():
        tr = detector.detector_transforms(*[p[k] for k in ("y_center", "y_size", "tilt_y", "z_center", "z_size",
                                                          "tilt_z", "tilt_x", "distance", "o11", "o12", "o21", "o22")])  # fmt: skip
        return np.array([np.asarray(detector.det_to_lab(s, f, *tr)) for s, f in pixels])


def _pyfai_page(s, f, n, p, poni, L, rot, flip) -> sp.Matrix:
    """par-pyfai: pixel (s, f) of the raw image in anri's lab, micrometres (lengths given in metres)."""
    d = [n[i] - 1 - x if flip[i] else x for i, x in enumerate((s, f))]
    c1, s1, c2, s2, c3, s3 = (g(r) for r in rot for g in (sp.cos, sp.sin))
    R1 = sp.Matrix([[1, 0, 0], [0, c1, s1], [0, -s1, c1]])
    R2 = sp.Matrix([[c2, 0, -s2], [0, 1, 0], [s2, 0, c2]])
    R3 = sp.Matrix([[c3, -s3, 0], [s3, c3, 0], [0, 0, 1]])
    t = R3 * R2 * R1 * sp.Matrix([(d[0] + sp.Rational(1, 2)) * p[0] - poni[0], (d[1] + sp.Rational(1, 2)) * p[1] - poni[1], L])
    return 10**6 * sp.Matrix([t[2], -t[1], t[0]])


def test_pyfai_code(tmp_path):
    """read_poni against par-pyfai: a generic detector's PONI file (version 2.1) for each orientation; the imported
    detector's pixels (frm-det) where par-pyfai puts them. Lengths of ~L = 0.15 m in micrometres, through
    detector_from_basis's solve and frm-det's three products: 64 ulps of L."""
    from anri.io import pyfai

    n, p = (200, 300), (sp.Rational(75, 10**6), sp.Rational(70, 10**6))
    poni, L = (sp.Rational(71, 10**4), sp.Rational(102, 10**4)), sp.Rational(15, 100)
    rot = (sp.Rational(2, 100), sp.Rational(-3, 100), sp.Rational(5, 100))
    pixels = [(3, 7), (150, 120), (190, 280)]
    for orientation, flip in ((1, (True, True)), (2, (True, False)), (3, (False, False)), (4, (False, True))):
        config = {"pixel1": 75e-6, "pixel2": 70e-6, "max_shape": list(n), "orientation": orientation}
        path = tmp_path / f"o{orientation}.poni"
        path.write_text("poni_version: 2.1\nDetector: Detector\nDetector_config: " + json.dumps(config) +
                        "\nDistance: 0.15\nPoni1: 0.0071\nPoni2: 0.0102\nRot1: 0.02\nRot2: -0.03\nRot3: 0.05\n"
                        "Wavelength: 1.5e-11\n")  # fmt: skip
        tables = pyfai.read_poni(str(path), "d")
        assert "spatial" not in tables["detector"]["d"]
        want = np.array([evaluate(_pyfai_page(s, f, n, p, poni, L, rot, flip), {}).reshape(-1) for s, f in pixels])
        np.testing.assert_allclose(_lab_points(tables["detector"]["d"], pixels), want, **tol(150000.0, 64))
        assert tables["beam"]["wavelength"]["value"] == 1.5e-11 * 1e10


def _pyfai_rotation(r1, r2, r3) -> sp.Matrix:
    """par-pyfai's R_3 R_2 R_1."""
    c1, s1, c2, s2, c3, s3 = sp.cos(r1), sp.sin(r1), sp.cos(r2), sp.sin(r2), sp.cos(r3), sp.sin(r3)
    R1 = sp.Matrix([[1, 0, 0], [0, c1, s1], [0, -s1, c1]])
    R2 = sp.Matrix([[c2, 0, -s2], [0, 1, 0], [s2, 0, c2]])
    R3 = sp.Matrix([[c3, -s3, 0], [s3, c3, 0], [0, 0, 1]])
    return R3 * R2 * R1


_FLIP_OF = {1: (True, True), 2: (True, False), 3: (False, False), 4: (False, True)}  # par-pyfai, from its definition


def test_pyfai_oriented():
    """par-pyfai-oriented: raw pixel d, displaced to d + Delta, is at phi(d + Delta) along pyFAI's d' = phi(d), so the
    file's map m(d') = phi(d + Delta) - d' (its mean corner over p, less o and d') is sigma Delta(d), and the index of
    raw pixel d is found again from d' (phi(phi(d)) = d). par-pyfai-raw (orientation 3, raw order): raw pixel d's
    corners at phi(d + Delta) + a (a = 0, 1) have the mean phi(d + Delta) + 1/2, which is where pyFAI's orientation
    3 puts raw pixel d's centre, and sigma (mean - 1/2 - phi(d)) is Delta(d); along a flipped axis the coordinates
    fall by 1 a pixel."""
    d, D, D2, N = sp.symbols("d Delta Delta2 N", real=True)
    for flip, sigma in ((False, 1), (True, -1)):
        phi = (lambda u: N - 1 - u) if flip else (lambda u: u)
        m = phi(d + D) - phi(d)
        assert is_zero(sigma * m - D)
        assert is_zero(phi(phi(d)) - d)
        mean = (phi(d + D) + (phi(d + D) + 1)) / 2
        assert is_zero(mean - (phi(d + D) + sp.Rational(1, 2)))
        assert is_zero(sigma * (mean - sp.Rational(1, 2) - phi(d)) - D)
        step = (phi(d + 1 + D2) + sp.Rational(1, 2)) - mean  # the next raw pixel's centre, less this one's
        assert is_zero(step.subs(D2, D) - sigma)


def test_pyfai_write():
    """par-pyfai-write: R_3 R_2 R_1's entries give its angles (cos r2 > 0), and par-pyfai at the written distance and
    point of normal incidence puts every pixel (s, f) at anri's O + s s_step + f f_step, in each orientation, for any
    rotation R and any O (steps of length 10^6 p along R's columns, as frm-det's are)."""
    r1, r2, r3 = sp.symbols("r1 r2 r3", real=True)
    R = _pyfai_rotation(r1, r2, r3)
    assert is_zero(R[2, 0] - sp.sin(r2))
    assert is_zero(R[2, 1] + sp.cos(r2) * sp.sin(r1)) and is_zero(R[2, 2] - sp.cos(r2) * sp.cos(r1))
    assert is_zero(R[1, 0] - sp.cos(r2) * sp.sin(r3)) and is_zero(R[0, 0] - sp.cos(r2) * sp.cos(r3))
    assert is_zero(R.col(0).cross(R.col(1)) - R.col(2))
    M = sp.Matrix([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    p1, p2, N1, N2, s, f = sp.symbols("p1 p2 N1 N2 s f", positive=True)
    O = sp.Matrix(sp.symbols("O1 O2 O3", real=True))
    for flip in _FLIP_OF.values():
        sig = [-1 if x else 1 for x in flip]
        k = [N - 1 if x else 0 for N, x in zip((N1, N2), flip)]
        s_step, f_step = 10**6 * p1 * sig[0] * M * R.col(0), 10**6 * p2 * sig[1] * M * R.col(1)
        u = R.T * M.T * O / 10**6
        poni = [(k[0] + sp.Rational(1, 2)) * p1 - u[0], (k[1] + sp.Rational(1, 2)) * p2 - u[1]]
        d = [N1 - 1 - s if flip[0] else s, N2 - 1 - f if flip[1] else f]
        t = R * sp.Matrix([(d[0] + sp.Rational(1, 2)) * p1 - poni[0], (d[1] + sp.Rational(1, 2)) * p2 - poni[1], u[2]])
        assert is_zero(10**6 * M * t - (O + s * s_step + f * f_step))


def _oriented_corners(path, dx, dy, p, orientation) -> np.ndarray:
    """par-pyfai-oriented's file, built from its statement: the array's index d' holds raw pixel phi(d'), its corners at
    phi(d + Delta) + {0, 1} along each axis, in metres (float32, as pyFAI's); returns the corners."""
    import h5py

    flip = _FLIP_OF[orientation]
    n = dx.shape
    corners = np.zeros((*n, 4, 3), np.float32)
    for i in range(n[0]):
        for j in range(n[1]):
            s = n[0] - 1 - i if flip[0] else i  # raw pixel of d' = (i, j)
            f = n[1] - 1 - j if flip[1] else j
            u = [s + float(dy[s, f]), f + float(dx[s, f])]
            u = [n[0] - 1 - u[0] if flip[0] else u[0], n[1] - 1 - u[1] if flip[1] else u[1]]
            for c, (a, b) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                corners[i, j, c, 1], corners[i, j, c, 2] = (u[0] + a) * p, (u[1] + b) * p
    with h5py.File(path, "w") as h:
        g = h.create_group("entry_0000/pyFAI/Detector")
        g["pixel_size"], g["pixel_corners"], g["max_shape"], g["orientation"] = [p, p], corners, list(n), orientation
    return corners


def _raw_corners(dx, dy, p, flip) -> np.ndarray:
    """par-pyfai-raw's file of a flipped detector, from its statement: index d holds raw pixel d, its corners at
    phi(d + Delta) + {0, 1} along each axis in pyFAI's corner order, in metres (float32)."""
    n = dx.shape
    corners = np.zeros((*n, 4, 3), np.float32)
    for i in range(n[0]):
        for j in range(n[1]):
            u = [i + float(dy[i, j]), j + float(dx[i, j])]
            w = [n[0] - 1 - u[0] if flip[0] else u[0], n[1] - 1 - u[1] if flip[1] else u[1]]
            for c, (a, b) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                corners[i, j, c, 1], corners[i, j, c, 2] = (w[0] + a) * p, (w[1] + b) * p
    return corners


def test_pyfai_write_code(tmp_path):
    """write_poni against par-pyfai-write: a generic detector's PONI file, read (read_poni) and written again in each
    orientation, is the same file, and par-pyfai at the written values puts the pixels where the detector table does
    (64 ulps of L in micrometres, as test_pyfai_code). With a distortion file in each orientation's frame
    (par-pyfai-oriented): read_poni's maps are the displacements (float32 corners of up to N pixels: 4 N ulps of
    float32); write_poni writes them as the raw-order file of orientation 3 (both float32 from the same maps: 2 ulps
    of N p), whose PONI file is read back with the same maps and the same pixels."""
    import h5py

    from anri.io import pyfai, spatial

    n, p = (20, 30), (sp.Rational(75, 10**6), sp.Rational(70, 10**6))
    given = {"distance": 0.15, "poni1": 0.0071, "poni2": 0.0102, "rot1": 0.02, "rot2": -0.03, "rot3": 0.05}
    pixels = [(3, 7), (15, 12), (19, 29)]
    for orientation, flip in _FLIP_OF.items():
        config = {"pixel1": 75e-6, "pixel2": 70e-6, "max_shape": list(n), "orientation": orientation}
        src = tmp_path / f"o{orientation}.poni"
        src.write_text("poni_version: 2.1\nDetector: Detector\nDetector_config: " + json.dumps(config) +
                       "\nDistance: 0.15\nPoni1: 0.0071\nPoni2: 0.0102\nRot1: 0.02\nRot2: -0.03\nRot3: 0.05\n"
                       "Wavelength: 1.5e-11\n")  # fmt: skip
        tables = pyfai.read_poni(str(src), "d")
        out = pyfai.read_text(pyfai.write_poni(tables, "d", str(tmp_path / f"w{orientation}.poni")))
        assert out["detector"] == "Detector" and out["detector_config"]["orientation"] == orientation
        assert out["detector_config"]["max_shape"] == list(n)
        np.testing.assert_allclose(out["detector_config"]["pixel1"], 75e-6, **tol(75e-6, 4))
        np.testing.assert_allclose(out["detector_config"]["pixel2"], 70e-6, **tol(70e-6, 4))
        for key, value in given.items():
            np.testing.assert_allclose(float(out[key]), value, **tol(0.15 if key == "distance" else 1.0, 64))
        np.testing.assert_allclose(float(out["wavelength"]), 1.5e-11, **tol(1.5e-11, 4))
        written = [sp.Float(out[k], 30) for k in ("poni1", "poni2", "distance", "rot1", "rot2", "rot3")]
        want = np.array([evaluate(_pyfai_page(s, f, n, p, written[:2], written[2], written[3:], flip), {}).reshape(-1)
                         for s, f in pixels])  # fmt: skip
        np.testing.assert_allclose(_lab_points(tables["detector"]["d"], pixels), want, **tol(150000.0, 64))

        r = rng(orientation)
        dx, dy = r.uniform(-0.4, 0.4, n), r.uniform(-0.4, 0.4, n)
        _oriented_corners(str(tmp_path / f"c{orientation}.h5"), dx, dy, 75e-6, orientation)
        src.write_text(src.read_text().replace("Detector: Detector\nDetector_config: " + json.dumps(config),
                                               "Detector: NexusDetector\nDetector_config: " +
                                               json.dumps({"filename": f"c{orientation}.h5", "orientation": orientation})))  # fmt: skip
        tables = pyfai.read_poni(str(src), "d", centre_offset=0.5)
        assert tables["detector"]["d"]["spatial"]["orientation"] == orientation
        got_dx, got_dy = spatial.read(tables["detector"]["d"]["spatial"], shape=n)
        ulp32 = 4 * max(n) * float(np.finfo(np.float32).eps)
        np.testing.assert_allclose(got_dx, dx, rtol=0, atol=ulp32)
        np.testing.assert_allclose(got_dy, dy, rtol=0, atol=ulp32)
        path = pyfai.write_poni(tables, "d", str(tmp_path / f"wd{orientation}.poni"))
        out = pyfai.read_text(path)
        assert out["detector"] == "NexusDetector" and out["detector_config"]["orientation"] == 3
        for key, value in given.items():  # the geometry of the detector's own orientation, its flips in the corners
            np.testing.assert_allclose(float(out[key]), value, **tol(0.15 if key == "distance" else 1.0, 64))
        with h5py.File(out["detector_config"]["filename"], "r") as h:
            back = h["entry_0000/pyFAI/d/pixel_corners"][()]
            assert int(h["entry_0000/pyFAI/d/orientation"][()]) == 3
        np.testing.assert_allclose(back, _raw_corners(dx, dy, 75e-6, flip), rtol=0,
                                   atol=2 * max(n) * 75e-6 * float(np.finfo(np.float32).eps))  # fmt: skip
        again = pyfai.read_poni(path, "d", centre_offset=0.5)["detector"]["d"]
        assert again["spatial"]["orientation"] == 3
        np.testing.assert_allclose(again["orientation"], tables["detector"]["d"]["orientation"], rtol=0, atol=0)
        got_dx, got_dy = spatial.read(again["spatial"], shape=n)
        np.testing.assert_allclose(got_dx, dx, rtol=0, atol=ulp32)
        np.testing.assert_allclose(got_dy, dy, rtol=0, atol=ulp32)
        np.testing.assert_allclose(_lab_points(again, pixels), _lab_points(tables["detector"]["d"], pixels),
                                   **tol(150000.0, 64))  # fmt: skip


def test_dct_code(tmp_path):
    """read_parameters against par-dct and par-lab-import: a DCT HDF5 copy with two detectors, a tilted axis and a
    rotpos off the beam; each imported detector's pixel (s, f) is DCT's pixel (u, v) = (f + 1, s + 1) of gtGeoDet2Lab,
    in mm, times 1000, less the beam's point nearest the axis, turned by M. Lengths of ~1e5 um through the import's
    solve and frm-det: 64 ulps of 2e5."""
    import h5py

    from anri.io import dct

    beam, rotdir = np.array([1.0, 0.0, 0.0]), np.array([0.01, 0.0, -1.0]) / np.hypot(0.01, 1.0)
    rotpos = np.array([0.3, 0.02, 1.0])  # mm: 20 um off the beam along y
    dets = [{"pixelsizeu": 0.0014, "pixelsizev": 0.0014, "detsizeu": 2048.0, "detsizev": 2048.0, "detrefu": 1024.5,
             "detrefv": 1024.5, "detrefpos": np.array([100.0, 0.5, -0.3]), "detdiru": np.array([0.0, -1.0, 0.0]),
             "detdirv": np.array([0.0, 0.0, -1.0])},
            {"pixelsizeu": 0.075, "pixelsizev": 0.075, "detsizeu": 1000.0, "detsizev": 800.0, "detrefu": 500.5,
             "detrefv": 400.5, "detrefpos": np.array([300.0, 10.0, 100.0]),
             "detdiru": np.array([0.0, np.cos(0.01), np.sin(0.01)]), "detdirv": np.array([0.0, -np.sin(0.01), np.cos(0.01)])}]  # fmt: skip
    path = str(tmp_path / "parameters.h5")
    with h5py.File(path, "w") as h:
        h["acq/energy"] = 40.0
        h["labgeo/beamdir"], h["labgeo/rotdir"], h["labgeo/rotpos"] = beam, rotdir, rotpos
        h["labgeo/labunit"] = "mm"
        for i, g in enumerate(dets):
            for k, v in g.items():
                h[f"detgeo/{i + 1:04d}/{k}"] = v
    tables = dct.read_parameters(path, (0.0, 0.0, -1.0))
    M = gonio.lab_rotation(beam, rotdir, (0.0, 0.0, -1.0))
    r = 1000.0 * rotpos
    t = (r @ beam - (rotdir @ beam) * (r @ rotdir)) / (1.0 - (rotdir @ beam) ** 2)
    c = t * beam
    assert abs(tables["gonio"]["axis"]["offset"]["value"] - (M @ (r - c))[1] * -1.0) < 1e-9  # n0 x x = -y
    pixels = [(0, 0), (17, 900), (799, 3)]
    for name, g in zip(("dct_0001", "dct_0002"), dets):
        want = []
        for s, f in pixels:
            u, v = f + 1, s + 1
            lab = g["detrefpos"] + (u - g["detrefu"]) * g["pixelsizeu"] * g["detdiru"]
            lab = lab + (v - g["detrefv"]) * g["pixelsizev"] * g["detdirv"]
            want.append(M @ (1000.0 * lab - c))
        np.testing.assert_allclose(_lab_points(tables["detector"][name], pixels), want, **tol(4e5, 64))
    assert rounds_to(sp.Float(tables["beam"]["wavelength"]["value"], 30) * 40, "12.39841984332003")


def test_imaged11_code():
    """import_pars and export_pars against par-imaged11 and par-imaged11-chi (the _import helper, proved above): the
    lengths scaled by the unit, the tilt_x and the axis; then the export of the import gives the file back with chi
    0, and with chi the same geometry (the detector's pixels and the axis's direction)."""
    from anri.io import imaged11

    pars = {"distance": 150.0, "y_size": 0.075, "z_size": 0.075, "y_center": 1024.3, "z_center": 1011.7,
            "tilt_x": 0.001, "tilt_y": -0.002, "tilt_z": 0.003, "o11": 1, "o12": 0, "o21": 0, "o22": -1,
            "wedge": 0.3, "chi": 0.0, "wavelength": 0.2}  # fmt: skip
    for chi in (0.0, 0.7):
        p = pars | {"chi": chi}
        tables = imaged11.import_pars(p, "mm", "eiger")
        want = _import({k: sp.Float(p[k], 30) for k in ("distance", "y_size", "tilt_x")} |
                       {"wedge": sp.rad(sp.Float(p["wedge"], 30)), "chi": sp.rad(sp.Float(chi, 30))}, 1000)  # fmt: skip
        table = tables["detector"]["eiger"]
        assert abs(table["pose"]["distance"]["value"] - float(want["L"])) <= 4 * 150000.0 * 2.2e-16
        assert abs(table["pose"]["tilts"]["value"][0] - float(want["t_x"])) <= 16 * 2.2e-16
        direction = tables["gonio"]["axis"]["direction"]["value"]
        assert abs(np.arcsin(direction[0]) - float(want["w"])) <= 16 * 2.2e-16 and direction[1] == 0.0
        back = imaged11.export_pars(tables, "eiger", "mm")
        if chi == 0.0:
            for k in ("distance", "y_size", "tilt_x", "wedge", "y_center", "z_center"):
                assert abs(back[k] - p[k]) <= 16 * 2.2e-16 * max(1.0, abs(p[k])), k
        again = imaged11.import_pars(back, "mm", "eiger")
        np.testing.assert_allclose(_lab_points(again["detector"]["eiger"], [(0, 0), (2000, 100)]),
                                   _lab_points(table, [(0, 0), (2000, 100)]), **tol(3e5, 64))  # fmt: skip
    horizontal = imaged11.import_pars(pars, "mm", "eiger", axis=(0.0, 1.0, 0.0))  # ImageD11's z onto y: tilt_x - 90
    assert abs(horizontal["detector"]["eiger"]["pose"]["tilts"]["value"][0] - (0.001 - np.pi / 2)) <= 16 * 2.2e-16
    np.testing.assert_allclose(horizontal["gonio"]["axis"]["direction"]["value"][1:], [np.cos(np.radians(0.3)), 0.0],
                               rtol=0, atol=16 * 2.2e-16)  # fmt: skip


def _bernstein(i: int, t: sp.Expr) -> sp.Expr:
    return sp.binomial(3, i) * t**i * (1 - t) ** (3 - i)


def test_spatial_code(tmp_path):
    """anri.io.spatial.read against par-spatial. A spline with only its end knots (0 and W, four each) is the
    Bernstein polynomial sum c_ij B_i(x / W) B_j(y / W) (fitpack orders c with i along x): evaluated exactly at
    (f + 1/2, s + 1/2), with coefficients that Fit2D's 8 digits hold exactly. A corner file of known corners gives
    their mean over p, less the offset and the pixel. The maps are float32: 16 ulps of float32 of their size."""
    from anri.io import spatial

    W, n = 8, (5, 7)  # a region of 8 x 8 pixels, a detector of 5 x 7
    x, y = sp.symbols("x y", real=True)
    rng_ = rng(11)
    coeffs = {k: [sp.Rational(int(v), 8) for v in rng_.integers(-16, 16, 16)] for k in ("x", "y")}
    poly = {k: sum(c[4 * i + j] * _bernstein(i, x / W) * _bernstein(j, y / W) for i in range(4) for j in range(4))
            for k, c in coeffs.items()}  # fmt: skip
    knots = [0.0] * 4 + [float(W)] * 4
    write_spline(tmp_path / "d.spline", (0.0, 0.0, float(W), float(W)),
                 *[(knots, knots, [float(v) for v in coeffs[k]]) for k in ("x", "y")])  # fmt: skip
    dx, dy = spatial.read({"kind": "spline", "file": str(tmp_path / "d.spline")}, shape=n)
    half = sp.Rational(1, 2)
    for got, k in ((dx, "x"), (dy, "y")):
        want = np.array([[float(poly[k].subs({x: f + half, y: s + half})) for f in range(n[1])] for s in range(n[0])])
        np.testing.assert_allclose(got, want, rtol=0, atol=16 * float(np.finfo(np.float32).eps) * np.abs(want).max())
    # edf corners: maps one larger each way, eighths (exact in float32), give each pixel the mean of its four corners
    import fabio

    C = {k: rng_.integers(-64, 64, (n[0] + 1, n[1] + 1)) / 8 for k in ("x", "y")}
    for k in ("x", "y"):
        fabio.edfimage.edfimage(C[k].astype(np.float64)).write(str(tmp_path / f"c{k}.edf"))
    dx, dy = spatial.read({"kind": "edf", "file": [str(tmp_path / "cx.edf"), str(tmp_path / "cy.edf")]}, shape=n)
    for got, k in ((dx, "x"), (dy, "y")):
        want = np.array([[float(sum(sp.Rational(int(C[k][s + u, f + v] * 8), 8) for u in (0, 1) for v in (0, 1)) / 4)
                          for f in range(n[1])] for s in range(n[0])])  # fmt: skip
        np.testing.assert_array_equal(got, want)  # sums of four eighths over 4: exact
    # corners: pixel (s, f) moved by (a s, b f) from the pixel centred at (s + o, f + o), half a pixel to each side
    import h5py

    p, a, b = 75e-6, 0.01, -0.02
    for o in (0.5, 0.0):
        s, f = np.mgrid[0 : n[0], 0 : n[1]].astype(np.float64)
        cs, cf = s + o + a * s, f + o + b * f
        corners = np.zeros((*n, 4, 3))
        for k, (u, v) in enumerate(((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))):
            corners[:, :, k, 1], corners[:, :, k, 2] = (cs + u) * p, (cf + v) * p
        path = str(tmp_path / f"c{o}.h5")
        with h5py.File(path, "w") as h:
            h["entry_0000/pyFAI/det/pixel_size"] = [p, p]
            h["entry_0000/pyFAI/det/pixel_corners"] = corners
        dx, dy = spatial.read({"kind": "nexus", "file": path, "centre_offset": o}, shape=n)
        atol = 16 * float(np.finfo(np.float32).eps) * n[1]
        np.testing.assert_allclose(dy, a * s, rtol=0, atol=atol)
        np.testing.assert_allclose(dx, b * f, rtol=0, atol=atol)


def _flat(t: dict, prefix: str = "") -> dict:
    """A file's quantities by full name (par-merge's q): a value, or a table with a value, is one quantity."""
    out = {}
    for k, v in t.items():
        if isinstance(v, dict) and "value" not in v:
            out |= _flat(v, f"{prefix}{k}.")
        else:
            out[f"{prefix}{k}"] = v
    return out


def test_merge_code(tmp_path):
    """load against par-merge: P(F) = T(G_1) + ... + T(G_m) over L(F) = L(B_1) u ... u L(B_n) u (F), a file reached
    twice read where first reached, (A + B)(q) = B(q) for q in B, else A(q). Computed here on flat names from each
    file's own quantities, in the order the definition gives, and compared with load's tables and origins, exactly:
    for a chain without a file reached twice, and for one with (a variant building on a file its block names too,
    with a file between them that the second reading would override)."""
    from anri.io import params

    files = {
        "beamline.toml": 'name = "id11"\n[beam]\nwavelength = { value = 0.2, unit = "angstrom" }\n'
                         '[gonio.offsets]\ndty = { value = 0.0, unit = "um" }\n',
        "eiger.toml": 'base = ["beamline.toml"]\n[detector.eiger]\nshape = [2162, 2068]\n'
                      'pixel_size = { value = [75.0, 75.0], unit = "um" }\n',
        "lens.toml": '[beam]\nwavelength = { value = 0.17, unit = "angstrom", source = "fitted" }\n',
        "block.toml": 'base = ["eiger.toml", "lens.toml"]\n[gonio.offsets]\ndty = { value = -12.3, unit = "um" }\n'
                      '[fit]\nn = 4\n',
    }  # fmt: skip
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    bases = {"beamline.toml": [], "eiger.toml": ["beamline.toml"], "lens.toml": [], "block.toml": ["eiger.toml",
             "lens.toml"]}  # fmt: skip
    own = {name: _flat({k: v for k, v in params.tomllib.loads(text).items() if k != "base"})
           for name, text in files.items()}  # fmt: skip

    def P(name: str) -> tuple[dict, dict]:  # par-merge: values and the file each came from
        values, origins = {}, {}
        for b in bases[name]:
            v, o = P(b)
            values, origins = {**values, **v}, {**origins, **o}
        values = {**values, **own[name]}
        origins = {**origins, **{q: str(tmp_path / name) for q in own[name]}}
        return values, origins

    want, want_origins = P("block.toml")
    got = params.load(str(tmp_path / "block.toml"))
    assert _flat(got["tables"]) == want
    assert got["origins"] == want_origins
    assert [p for p, _ in got["files"]] == [str(tmp_path / n) for n in ("beamline.toml", "eiger.toml", "lens.toml",
                                                                          "block.toml")]  # fmt: skip
    assert sorted(n for n, _, _ in got["overrides"]) == ["beam.wavelength", "gonio.offsets.dty"]

    # a file reached twice: lens.toml through block.toml, then again through variant.toml
    more = {"later.toml": '[beam]\nwavelength = { value = 0.18, unit = "angstrom" }\n',
            "variant.toml": 'base = ["lens.toml"]\n[beam]\nbandwidth = { value = 1e-3, unit = "1" }\n',
            "top.toml": 'base = ["block.toml", "later.toml", "variant.toml"]\n'}  # fmt: skip
    for name, text in more.items():
        (tmp_path / name).write_text(text)
    bases |= {"later.toml": [], "variant.toml": ["lens.toml"], "top.toml": ["block.toml", "later.toml", "variant.toml"]}
    own |= {name: _flat({k: v for k, v in params.tomllib.loads(text).items() if k != "base"})
            for name, text in more.items()}  # fmt: skip

    def L(name: str) -> list:  # par-merge's list: the bases' lists, then the file, each file where first reached
        out: list = []
        for b in bases[name]:
            out += [g for g in L(b) if g not in out]
        return out + [name] if name not in out else out

    def fold(names: list) -> tuple[dict, dict]:
        values, origins = {}, {}
        for g in names:
            values = {**values, **own[g]}
            origins = {**origins, **{q: str(tmp_path / g) for q in own[g]}}
        return values, origins

    assert fold(L("block.toml")) == (want, want_origins)  # the two forms agree without a file reached twice
    want, want_origins = fold(L("top.toml"))
    assert want["beam.wavelength"]["value"] == 0.18  # later.toml's: lens.toml is not read again over it
    got = params.load(str(tmp_path / "top.toml"))
    assert _flat(got["tables"]) == want
    assert got["origins"] == want_origins
    assert [p for p, _ in got["files"]] == [str(tmp_path / n) for n in L("top.toml")]


def test_partners_code(tmp_path):
    """load against par-partners on every combination of files for two lenses at one energy (the page's worked
    example, and files that break it), with and without a stage's refitted quantities R ("A stage checks what it
    holds"). The predicate is computed here from the page's definition, on each chain's groups as written (id,
    members, partners, held), and compared with whether load accepts the chain."""
    import fnmatch
    import itertools

    import pytest

    from anri.io import params

    nominal = {"value": 750.0, "unit": "um", "source": "nominal"}
    # each file: its table, the group's id, partners and held, and its quantities' values
    groups = {
        "beam_det": ("beam", "detAl", ["optics.al_crl.convergence", "detector.e.psf.core"],
                     {"detector.e.sensor.thickness": nominal, "beam.wavelength": "rotAl"}, {"bandwidth": 1e-3}),
        "beam_new": ("beam", "detNew", [], {}, {"bandwidth": 2e-3}),
        "al": ("optics.al_crl", "detAl", ["beam.bandwidth", "detector.e.psf.core"], {"beam.wavelength": "rotAl"},
               {"convergence": 6e-5}),
        "si": ("optics.si_lens", "detSi", [], {"beam.bandwidth": "detAl", "detector.e.psf.core": "detAl",
                                               "detector.e.sensor.thickness": nominal}, {"convergence": 8e-5}),
        "psf": ("detector.e.psf", "detAl", ["beam.bandwidth", "optics.al_crl.convergence"],
                {"beam.wavelength": "rotAl"}, {"core": 0.2}),
        "psf_new": ("detector.e.psf", "detNew2", [], {}, {"core": 0.3}),
        "al_setup": ("detector.e.pose", "rotAl", ["beam.wavelength"], {}, {"distance": 1.5e5}),
        "si_setup": ("detector.e.pose", "rotSi", [], {"beam.wavelength": "rotAl"}, {"distance": 1.6e5}),
    }  # fmt: skip
    plain = {"det": ("detector.e.sensor", {"thickness": nominal}),
             "det_thick": ("detector.e.sensor", {"thickness": {**nominal, "value": 500.0}}),
             "motors_setup": ("detector.e.pose", {"distance": {**nominal, "value": 1.55e5}})}  # a start's pose
    wavelength = ("beam", "rotAl", ["detector.e.pose.distance"], {}, {"wavelength": 0.23})  # in every chain

    def text(table, fid, partners, held, values):
        t: dict = {q: v if isinstance(v, dict) else {"value": v, "unit": "1"} for q, v in values.items()}
        if fid is not None:
            t = {"group": {"fitted": f"{fid}.h5", "id": fid, "partners": partners, "held": held}, **t}
        node: dict = {}
        out = node
        for k in table.split("."):
            node[k] = {}
            node = node[k]
        node.update(t)
        return params.dumps_tables(out)

    (tmp_path / "wl.toml").write_text(text(*wavelength))
    for name, g in groups.items():
        (tmp_path / f"{name}.toml").write_text(text(*g))
    for name, (table, values) in plain.items():
        (tmp_path / f"{name}.toml").write_text(text(table, None, [], {}, values))

    def predicate(files: list, refit: tuple = ()) -> bool:  # par-partners, from the page; R = refit
        gs = [wavelength] + [groups[f] for f in files if f in groups]
        merged: dict = {}  # quantity -> (its group's index, or None, and its value)
        for i, (table, _, _, _, values) in enumerate(gs):
            merged |= {f"{table}.{q}": (i, v) for q, v in values.items()}
        for f in files:
            if f in plain:
                merged |= {f"{plain[f][0]}.{q}": (None, v) for q, v in plain[f][1].items()}
        live = {i for i, _ in merged.values() if i is not None}  # groups replaced whole are gone

        def iota(q):
            i = merged[q][0]
            return None if i is None else gs[i][1]

        def sim(i: int, k: int) -> bool:
            gi, gk = gs[i], gs[k]
            mk = [f"{gk[0]}.{q}" for q in gk[4]]
            mi = [f"{gi[0]}.{q}" for q in gi[4]]
            return gi[1] == gk[1] or any(gi[3].get(q) == gk[1] for q in mk) or any(gk[3].get(q) == gi[1] for q in mi)

        def in_r(q: str) -> bool:
            return any(fnmatch.fnmatchcase(q, r) for r in refit)

        for i in live:
            _, _, partners, held, _ = gs[i]
            for q in partners:
                if in_r(q):
                    continue
                if q in merged and (merged[q][0] is None or not sim(i, merged[q][0])):
                    return False
            for q, r in held.items():
                if in_r(q):
                    continue
                if q not in merged:
                    return False
                if isinstance(r, str) and iota(q) != r:
                    return False
                if isinstance(r, dict) and (iota(q) is not None or merged[q][1]["value"] != r["value"]):
                    return False
        return True

    assert predicate(["det", "beam_det", "al", "psf", "al_setup"])  # the worked example's blocks
    assert predicate(["det", "beam_det", "si", "psf", "si_setup"])
    assert not predicate(["det", "motors_setup"])  # the second lens's start: refused as a block,
    assert predicate(["det", "motors_setup"], ("detector.*.pose.distance",))  # accepted by the fit that replaces the pose
    n_ok, n_refit = 0, 0
    for *choice, refit in itertools.product(["det", "det_thick"], ["beam_det", "beam_new"], ["al", "si"],
                                            ["psf", "psf_new"], ["al_setup", "si_setup", "motors_setup"],
                                            [(), ("detector.*.pose.distance",)]):  # fmt: skip
        files = list(choice)
        chain = tmp_path / ("_".join(files) + ".toml")
        chain.write_text("base = [" + ", ".join(f'"{f}.toml"' for f in ["wl", *files]) + "]\n")
        want = predicate(files, refit)
        n_ok += want
        n_refit += want and not predicate(files)
        if want:
            assert params.load(str(chain), refit)["accepted"] == []
        else:
            with pytest.raises(ValueError, match="was fitted"):
                params.load(str(chain), refit)
    assert 0 < n_ok < 96 and n_refit > 0  # both outcomes are reached, and R changes some
