"""Proofs of docs/source/theory/parameters.rst: the SI's hc, a group's covariance under a change of units, and the
rotation about the beam (the detector, the goniometer's stack, the polarisation factor)."""

import sympy as sp

from tests.theory.common import is_zero, rounds_to, rx, ry, rz, vec


def test_hc():
    """par-energy: h, c and e are exact in the SI (2019), so hc / e is an exact rational in eV m; times 1e7 it is in
    keV angstrom, and 12.398419843320026 is its float64."""
    h = sp.Rational("6.62607015e-34")  # J s
    c = sp.Integer(299792458)  # m / s
    e = sp.Rational("1.602176634e-19")  # C: J per eV
    hc = h * c / e * sp.Integer(10) ** 10 / sp.Integer(10) ** 3  # eV m -> eV angstrom -> keV angstrom
    assert float(hc) == 12.398419843320026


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
