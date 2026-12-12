"""Proofs for docs/source/theory/calibration.rst: what the rings and the scan's peaks can determine (tilt_x, distance
against wavelength, wavelength against lattice), the Schur-complement step, and the strain left."""

import jax.numpy as jnp
import numpy as np
import sympy as sp

from tests.gonio import nscope_frame
from tests.theory.common import (
    EPS,
    agree,
    ev,
    evaluate,
    is_zero,
    rng,
    rx,
    ry,
    tol,
)


def _rx(t: sp.Expr) -> sp.Matrix:
    return sp.Matrix([[1, 0, 0], [0, sp.cos(t), -sp.sin(t)], [0, sp.sin(t), sp.cos(t)]])


def _ry(t: sp.Expr) -> sp.Matrix:
    return sp.Matrix([[sp.cos(t), 0, sp.sin(t)], [0, 1, 0], [-sp.sin(t), 0, sp.cos(t)]])


def _rz(t: sp.Expr) -> sp.Matrix:
    return sp.Matrix([[sp.cos(t), -sp.sin(t), 0], [sp.sin(t), sp.cos(t), 0], [0, 0, 1]])


def test_tilt_x_moves_no_ring():
    """frm-det applies R_x last, about the beam through (L, 0, 0): a pixel's v_x and v_y^2 + v_z^2, so its 2theta
    (tan^2 2theta = (v_y^2 + v_z^2) / v_x^2 from the lab origin), do not depend on tilt_x. Rings cannot fit it."""
    L, y, z, tx, ty, tz = sp.symbols("L y z t_x t_y t_z", real=True)
    v = sp.Matrix([L, 0, 0]) + _rx(tx) * _ry(ty) * _rz(tz) * sp.Matrix([0, y, z])
    assert is_zero(sp.diff(v[0], tx))
    assert is_zero(sp.diff(v[1] ** 2 + v[2] ** 2, tx))


def test_tilt_x_code():
    """anri's pixel 2theta is the same at any tilt_x (to the roundings of the tilted pixel's position)."""
    from anri.calib.fit import base_pars
    from anri.calib.rings import pixel_tth_eta
    from anri.maths.utils import float64

    pars = {"y_center": 1049.9, "y_size": 75.0, "tilt_y": 0.01, "z_center": 1116.5, "z_size": 75.0, "tilt_z": -0.02,
            "tilt_x": 0.0, "distance": 150e3, "o11": -1, "o12": 0, "o21": 0, "o22": -1,
            "wavelength": 0.28, "wedge": 0.0, "chi": 0.0}  # fmt: skip
    sc, fc = rng(7).uniform(0, 2000, (2, 5))
    p0 = base_pars(pars)
    p1 = {**p0, "tilt_x": 0.3}
    with float64():
        tth0 = np.asarray(pixel_tth_eta(sc, fc, p0)[0])
    # 2theta = atan2(|v_yz|, v_x) of a position rotated by tilt_x: ~10 roundings in each coordinate, and atan2 of
    # condition ~1 (2theta well away from 0): 32 ulps
    agree(np.asarray(tth0, float), lambda *z: pixel_tth_eta(*z)[0], sc, fc, p1, rtol=32 * EPS, atol=0)


def test_rings_tie_distance_to_wavelength():
    """For an untilted detector, rho = atan(R / L) - 2 asin(lambda d / 2). At the match (R = L tan 2th,
    lambda d = 2 sin th) the columns L drho/dL and lambda drho/dlambda are -sin 2th cos 2th and -2 tan th: their
    ratio is cos^2 th cos 2th = 1 - 3 th^2 + O(th^4). Rings fix L lambda; they separate L from lambda only through
    th^2."""
    R, L, lam, d, th = sp.symbols("R L lambda d theta", positive=True)
    rho = sp.atan(R / L) - 2 * sp.asin(lam * d / 2)
    match = {R: L * sp.tan(2 * th), d: 2 * sp.sin(th) / lam}
    cl = (L * sp.diff(rho, L)).subs(match)
    cw = (lam * sp.diff(rho, lam)).subs(match)
    assert is_zero(cl + sp.sin(2 * th) * sp.cos(2 * th))
    assert is_zero(cw**2 - 4 * sp.tan(th) ** 2)  # and cw < 0: -lambda d / sqrt(1 - (lambda d / 2)^2)
    ratio = sp.cos(th) ** 2 * sp.cos(2 * th)
    assert is_zero(-sp.sin(2 * th) * sp.cos(2 * th) - ratio * (-2 * sp.tan(th)))
    assert is_zero(sp.series(ratio, th, 0, 4).removeO() - (1 - 3 * th**2))


def test_wavelength_lattice_gauge():
    """With k_in = k / lambda (|k| = 1) and g = G / s (lattice scale s), the Ewald condition |k_in + g|^2 = |k_in|^2
    times lambda^2 is 2 t k.G + t^2 |G|^2 with t = lambda / s, and k_out's direction is k + t G: both are killed by
    lambda d/dlambda + s d/ds. Only lambda / s is determined."""
    lam, s = sp.symbols("lambda s", positive=True)
    k = sp.Matrix(sp.symbols("k0:3", real=True))
    G = sp.Matrix(sp.symbols("G0:3", real=True))
    kin, g = k / lam, G / s
    ewald = lam**2 * ((kin + g).dot(kin + g) - kin.dot(kin))
    t = lam / s
    assert is_zero(ewald - (2 * t * k.dot(G) + t**2 * G.dot(G)))
    direction = lam * (kin + g)
    for e in [ewald, *direction]:
        assert is_zero(lam * sp.diff(e, lam) + s * sp.diff(e, s))


# the normal equations of 2 free parameters x and 2 orientations of one parameter each (no coupling between them)
_h = sp.symbols("h0:9", real=True)
_b = sp.Matrix(sp.symbols("b0:4", real=True))
Hxx = sp.Matrix([[_h[0], _h[1]], [_h[1], _h[2]]])
Hxo = sp.Matrix([[_h[3], _h[4]], [_h[5], _h[6]]])  # column o: x's coupling to orientation o
Hoo = sp.diag(_h[7], _h[8])


def _schur(Hxx: sp.Matrix, Hxo: sp.Matrix, Hoo: sp.Matrix, bx: sp.Matrix, bo: sp.Matrix) -> tuple:
    Hinv = Hoo.inv()
    S = Hxx - Hxo * Hinv * Hxo.T
    dx = S.inv() * (-bx + Hxo * Hinv * bo)
    da = -Hinv * (bo + Hxo.T * dx)
    return dx, da


def test_schur_step():
    """cal-schur solves the whole system H (dx, da) = -b: its x rows and its orientation rows both hold."""
    bx, bo = _b[:2, :], _b[2:, :]
    dx, da = _schur(Hxx, Hxo, Hoo, bx, bo)
    assert is_zero(Hxx * dx + Hxo * da + bx)
    assert is_zero(Hxo.T * dx + Hoo * da + bo)


def test_schur_code():
    """anri's _solve is cal-schur, with Levenberg-Marquardt's mu diag(H) on both blocks and 16 eps tr(H_oo) (plus the
    smallest normal number) added to each orientation's diagonal."""
    from anri.calib.fit import _solve

    g = rng(8)
    J = g.integers(-5, 6, (12, 4)).astype(float)  # rational, so the exact step is exact
    J[:6, 3] = J[6:, 2] = 0  # orientation 0 sees peaks 0-5 only, orientation 1 peaks 6-11
    r = g.integers(-5, 6, 12).astype(float)
    H, bv = J.T @ J, J.T @ r
    for mu in (0.0, 0.5):
        hxx, hxo, hoo = (sp.Matrix(x) for x in (H[:2, :2], H[:2, 2:], np.diag(np.diag(H)[2:])))
        m = sp.Rational(mu)
        hxx = hxx + m * sp.diag(*hxx.diagonal())
        ridge = 16 * sp.Float(EPS, 30) * hoo + sp.Float(float(np.finfo(float).tiny), 30) * sp.eye(2)  # hoo diagonal
        hoo = hoo * (1 + m) + ridge
        dx, da = _schur(hxx, hxo, hoo, sp.Matrix(bv[:2]), sp.Matrix(bv[2:]))
        Hc = (H[:2, :2], bv[:2], np.stack([H[:2, 2:3], H[:2, 3:4]]), np.diag(H)[2:, None, None], bv[2:, None])
        # a 2 x 2 solve after eliminating 1 x 1 blocks: a few roundings times the condition of H (computed here)
        rtol = 64 * EPS * np.linalg.cond(H)
        agree(np.array(evaluate(dx, {}), float).ravel(), lambda *z: _solve(*z)[0], Hc, mu, rtol=rtol, atol=0)
        agree(np.array(evaluate(da, {}), float).ravel(), lambda *z: _solve(*z)[1].ravel(), Hc, mu, rtol=rtol,
              atol=0)  # fmt: skip


def _rod(r: sp.Matrix) -> sp.Matrix:
    K = sp.Matrix([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
    return sp.eye(3) + 2 / (1 + r.dot(r)) * (K + K * K)


def test_strain_from_ubi():
    """cal-strain: UBI = B^-1 (R U)^T (I + E) gives K = B UBI = (R U)^T (I + E) and K^T K = (I + E)^2 for any
    rotation (here a Rodrigues one, V^T V = I), so I + E is the positive square root of K^T K."""
    r = sp.Matrix(sp.symbols("r0:3", real=True))
    e = sp.symbols("e0:6", real=True)
    E = sp.Matrix([[e[0], e[5], e[4]], [e[5], e[1], e[3]], [e[4], e[3], e[2]]])
    V = _rod(r)
    assert is_zero(V.T * V - sp.eye(3))
    K = V.T * (sp.eye(3) + E)
    assert is_zero(K.T * K - (sp.eye(3) + E) ** 2)


def test_strain_code():
    """anri's lattice_strain recovers E and U from UBI = B^-1 U^T (I + E), for a cubic and a monoclinic B, strained and
    not."""
    from anri.calib.fit import lattice_strain
    from tests.theory.common import metric, page_B

    g = rng(9)
    r = sp.Matrix([sp.Rational(int(x), 100) for x in g.integers(-30, 30, 3)])
    U = _rod(r)
    E = sp.Matrix(3, 3, lambda i, j: sp.Rational(int(g.integers(-9, 9)), 10**4))
    E = (E + E.T) / 2
    a, b, c, be = sp.Integer(4), sp.Integer(5), sp.Integer(6), sp.rad(95)
    Bm = sp.N(page_B(metric(a, b, c, 0, sp.cos(be), 0), 0), 40)
    for B in (sp.eye(3) / 4, Bm):  # cubic of 4 A (exact), and monoclinic
        Bv = np.array(evaluate(B, {}), float)
        for Ev in (E, sp.zeros(3, 3)):
            ubi = B.inv() * U.T * (sp.eye(3) + Ev)
            ubi_f = np.array(evaluate(ubi, {}), float)[None]
            # ubi and B round once (relative 1 ulp each, of cond(B) in K = B ubi), K^T K and its eigh (backward
            # stable, ~10 ulps of |K|^2 = 1) and the square root: entries of E within 16 ulps of cond(B), absolutely
            t = {"rtol": 0, "atol": 16 * EPS * np.linalg.cond(Bv)}
            agree(np.array(evaluate(Ev, {}), float)[None], lambda *z: lattice_strain(*z)[0], ubi_f, Bv, **t)
            agree(np.array(evaluate(U, {}), float)[None], lambda *z: lattice_strain(*z)[1], ubi_f, Bv, **t)


def test_split_strain():
    """cal-strain's split: E_dev is traceless and E_h I + E_dev = E, for any E."""
    E = sp.Matrix(3, 3, sp.symbols("e0:9", real=True))
    h = E.trace() / 3
    assert is_zero((E - h * sp.eye(3)).trace())


def test_split_strain_code():
    """split_strain against cal-strain's split, and the peak-weighted means over the fitted orientations."""
    from anri.calib.fit import split_strain

    g = rng(25)
    Es = []
    for _ in range(2):
        E = sp.Matrix(3, 3, lambda i, j: sp.Rational(int(g.integers(-99, 99)), 10**5))
        Es.append((E + E.T) / 2)
    n = [10, 30]
    hyd = [E.trace() / 3 for E in Es]
    dev = [E - h * sp.eye(3) for E, h in zip(Es, hyd)]
    Ev = np.array([evaluate(E, {}) for E in Es])
    got = split_strain(Ev, np.array(n))
    # a trace, a third and a subtraction on entries <= 1e-3: a few ulps of them
    t = tol(1e-3)
    np.testing.assert_allclose(got["hydrostatic"], [float(h) for h in hyd], rtol=0, atol=t["atol"])
    np.testing.assert_allclose(got["deviatoric"], [evaluate(d, {}) for d in dev], rtol=0, atol=t["atol"])
    mean_h = sum(ni * h for ni, h in zip(n, hyd)) / sum(n)
    mean_d = sum((ni * d for ni, d in zip(n, dev)), sp.zeros(3, 3)) / sum(n)
    np.testing.assert_allclose(got["mean_hydrostatic"], float(mean_h), rtol=0, atol=t["atol"])
    np.testing.assert_allclose(got["mean_deviatoric"], evaluate(mean_d, {}), rtol=0, atol=t["atol"])


def test_ring_ds_code():
    """ring_ds: bcc iron's rings up to 2 theta max are the distinct d* = |h| / a, h + k + l even, with
    2 asin(lambda d* / 2) <= 2 theta max (dif-bragg); exactly the ones the rule keeps."""
    from anri.calib.rings import ring_ds

    a, lam, tmax = sp.Rational(28665, 10000), sp.Rational(3, 10), 20
    dsmax = 2 * sp.sin(sp.rad(tmax) / 2) / lam
    n2 = sorted({h * h + k * k + l * l for h in range(-9, 10) for k in range(-9, 10) for l in range(-9, 10)
                 if (h + k + l) % 2 == 0 and 0 < h * h + k * k + l * l and sp.sqrt(h * h + k * k + l * l) / a <= dsmax})  # fmt: skip
    want = np.array([float(sp.N(sp.sqrt(m) / a, 30)) for m in n2])
    got = ring_ds(np.array([float(a)] * 3 + [90.0] * 3), 229, float(lam), float(tmax))
    # rings 1e-4 apart are merged; bcc's are further apart. d* = sqrt(h^T G* h): a few ulps of it (test_reflections_code)
    assert len(got) == len(want)
    np.testing.assert_allclose(got, want, **tol(float(want.max())))


def test_mad_factor():
    """1.4826 is 1 / Phi^-1(3/4) rounded: the MAD of a normal distribution over its standard deviation."""
    q = sp.sqrt(2) * sp.erfinv(sp.Rational(1, 2))
    assert is_zero(sp.erf(q / sp.sqrt(2)) - sp.Rational(1, 2))  # Phi(q) = 3/4
    assert round(float(sp.N(1 / q, 30)), 4) == 1.4826


def test_pixel_angle_quoted():
    """One 75 um Eiger pixel at 150 mm subtends 0.03 deg (rounded)."""
    assert round(float(sp.N(sp.deg(sp.atan(sp.Rational(75, 150000))), 30)), 2) == 0.03


def test_ring_residual_code():
    """cal-ring-residual: assign puts each pixel at its nearest ring if within t, unless that ring is closer than 2t
    to a neighbour, and in sector floor((eta + 180) n / 360); ring_offsets is each (ring, sector)'s weighted mean 2theta
    less the ring's 2 asin(lambda d* / 2). The pixels' angles from pixel_tth_eta (test_tilt_x_code); the rest exactly."""
    from fractions import Fraction as Fr

    from anri.calib.fit import base_pars
    from anri.calib.rings import assign, pixel_tth_eta, ring_offsets
    from anri.maths.utils import float64

    pars = {"y_center": 1024.0, "y_size": 75.0, "tilt_y": 1e-3, "z_center": 1030.0, "z_size": 75.0, "tilt_z": -2e-3,
            "tilt_x": 0.0, "distance": 150e3, "o11": 1, "o12": 0, "o21": 0, "o22": 1, "wavelength": 0.3}  # fmt: skip
    g = rng(41)
    px = {"sc": g.uniform(0, 2048, 4000), "fc": g.uniform(0, 2048, 4000), "intensity": g.integers(1, 9, 4000) * 1.0}
    ds = np.array([0.30, 0.45, 0.452, 0.60])  # the middle two closer than 2 t: left out
    tol, n_eta = 0.1, 8
    with float64():
        p = {k: jnp.float64(v) for k, v in base_pars(pars).items()}
        tth, eta = (np.asarray(a) for a in pixel_tth_eta(jnp.asarray(px["sc"]), jnp.asarray(px["fc"]), p))
    t = [float(sp.N(sp.deg(2 * sp.asin(sp.Float(pars["wavelength"], 30) * sp.Float(d, 30) / 2)), 30)) for d in ds]
    used = [all(abs(t[r] - t[q]) > 2 * tol for q in range(len(t)) if q != r) for r in range(len(t))]
    ring = np.full(len(tth), -1)
    for i, x in enumerate(tth):
        r = int(np.argmin([abs(x - y) for y in t]))
        if abs(x - t[r]) < tol and used[r]:
            ring[i] = r
    sector = np.floor((eta + 180.0) * n_eta / 360.0).astype(int)
    a = assign(px, ds, pars, tol, n_eta)
    np.testing.assert_array_equal(a["ring"], ring)
    np.testing.assert_array_equal(a["group"][ring >= 0], (ring * n_eta + sector)[ring >= 0])
    np.testing.assert_array_equal(a["used"], used)
    off = ring_offsets(px, ds, pars, tol, n_eta)
    for r in range(len(t)):
        for j in range(n_eta):
            m = (ring == r) & (sector == j)
            if not m.any():
                assert np.isnan(off["offset"][r, j])
                continue
            w = [Fr(float(v)) for v in px["intensity"][m]]
            mean = sum(wi * Fr(float(x)) for wi, x in zip(w, tth[m])) / sum(w)
            # sums of a few hundred products of 2theta (<= 30 deg) and integers, then a quotient and a subtraction:
            # that many ulps of 30 deg
            assert abs(off["offset"][r, j] - (float(mean) - t[r])) <= 16 * EPS * 30 * m.sum(), (r, j)



def test_origin_gauge():
    """cal-origin-gauge: dif-raytrace's (s_c, f_c) are unchanged when the origin o and the detector's pixel (0, 0) d0
    both move by delta (omega, from dif-ewald, does not involve o). Then frm-det: L, z_center and y_center move d0
    along x and the tilted detector's two pixel axes, three independent directions, so any delta is a change of them."""
    from tests.theory.common import vec

    o, k, d0, S, F, delta = vec("o"), vec("k"), vec("d"), vec("S"), vec("F"), vec("delta")
    s_c, f_c, t = sp.symbols("s_c f_c t", real=True)
    sol = sp.solve(list(o + t * k - d0 - s_c * S - f_c * F), [s_c, f_c, t], dict=True)[0]
    moved = {**{o[i]: o[i] + delta[i] for i in range(3)}, **{d0[i]: d0[i] + delta[i] for i in range(3)}}
    assert is_zero(sol[s_c].subs(moved, simultaneous=True) - sol[s_c])
    assert is_zero(sol[f_c].subs(moved, simultaneous=True) - sol[f_c])
    L, yc, zc, py, pz, tx, ty, tz, s, f = sp.symbols("L y_c z_c p_y p_z t_x t_y t_z s f", real=True)
    o11, o12, o21, o22 = sp.symbols("o11 o12 o21 o22", real=True)
    zy = sp.Matrix([[o11, o12], [o21, o22]]) * sp.Matrix([pz * (s - zc), py * (f - yc)])
    v = sp.Matrix([L, 0, 0]) + _rx(tx) * _ry(ty) * _rz(tz) * sp.Matrix([0, zy[1], zy[0]])
    J = sp.Matrix.hstack(*(sp.diff(v, p) for p in (L, zc, yc)))  # d0's directions (v at pixel 0, 0 and any pixel)
    det = sp.simplify(J.det())
    assert is_zero(det + pz * py * (o11 * o22 - o12 * o21) * sp.cos(ty) * sp.cos(tz))  # non-zero: rank 3


def test_origin_gauge_code():
    """anri's centroid with the origin raised by delta along the rotation axis (the same in the sample and the lab
    for wedge = chi = 0) and the detector's pixel (0, 0) raised by delta equals the centroid without either."""
    from anri.fwd.peak import get_centroid
    from anri.geom.detector import detector_basis_vectors_lab, detector_transforms
    from anri.maths.rotation import rod_to_mat
    from anri.maths.utils import float64

    with float64():
        s_step, f_step, d0 = detector_basis_vectors_lab(*detector_transforms(
            1066.0, 75.0, -1.5e-3, 1121.0, 75.0, 3.9e-3, -1.4e-3, 148785.0, -1, 0, 0, -1))  # fmt: skip
        ubi = np.linalg.inv(np.asarray(rod_to_mat(jnp.asarray([0.3, -0.2, 0.1]))) / 5.43094)
        frame = nscope_frame(0.0, 0.0, 0.0)
        k_in = jnp.asarray([1.0, 0.0, 0.0])
        o = jnp.asarray([6.6, 3.6, 0.0])
        delta = jnp.asarray([0.0, 0.0, 12.7])
        checked = 0
        for hkl in ((1, 1, 1), (2, 2, 0), (3, 1, 1), (4, 0, 0), (3, 3, 1), (4, 2, 2)):
            for etasign in (1.0, -1.0):

                def c(origin, corner, h=hkl, e=etasign):
                    return get_centroid(jnp.asarray(ubi), origin, jnp.asarray(h, float), e, 0.2292765, k_in, 0.0,
                                        0.0, frame, 0.0, s_step, f_step, corner)  # fmt: skip

                c0, ok = (np.asarray(a) for a in c(o, d0))
                if not ok:
                    continue
                checked += 1
                # sc, fc: the ray trace's terms are up to |d0| / pixel (~2000 px); omega does not involve the origin
                scale = float(np.linalg.norm(np.asarray(d0)) / 75.0)
                agree(c0, lambda a, b: c(a, b)[0], o + delta, d0 + delta, **tol(scale, 32))
    assert checked >= 6


def _rodrigues(a: sp.Matrix, w: sp.Expr) -> sp.Matrix:
    """The rotation by w about the unit vector a: I cos w + (1 - cos w) a a^T + sin w [a]_x."""
    ax = sp.Matrix([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return sp.eye(3) * sp.cos(w) + (1 - sp.cos(w)) * a * a.T + sp.sin(w) * ax


def test_rotation_gauge():
    """cal-rot-gauge: for any unit axis a, R(a, w) a = a whatever w (a shift along the axis is constant in the lab);
    for d across the axis (d = a x b, any b), d/dw (R d) = a x (R d), whose length is |d|: not constant unless d = 0.
    Then by cal-origin-gauge only a common shift along the axis trades with the detector."""
    a1, a2, w, dl = sp.symbols("a1 a2 omega delta", real=True)
    b = sp.Matrix(sp.symbols("b1:4", real=True))
    a = sp.Matrix([a1, a2, sp.sqrt(1 - a1**2 - a2**2)])  # any unit axis (with a_z >= 0: the sign is the axis's)
    R = _rodrigues(a, w)

    def zero(e: object) -> bool:
        return is_zero(sp.simplify(sp.expand(e)))

    assert zero(R * a - a)
    assert zero(sp.diff(R * (dl * a), w))
    d = a.cross(b)  # across the axis
    Rd = R * d
    assert zero(sp.diff(Rd, w) - a.cross(Rd))
    # |a x R d|^2 = |R d|^2 - (a . R d)^2, with R d across the axis and as long as d: |d|^2, zero only for d = 0
    assert zero(a.dot(Rd))
    assert zero(Rd.dot(Rd) - d.dot(d))


def test_rotation_gauge_code():
    """anri's origin in the lab, with a wedge and a chi (the axis tilted from z): a sample point moved by delta along
    the stage's axis (z, the sample frame's) moves in the lab by the same vector at every omega, the axis turned by
    the frame's tilts below the rotation (W C z, tests/gonio.py), evaluated exactly."""
    from anri.geom.gonio import origin_lab
    from anri.maths.utils import float64

    wedge, chi, dl = 0.7, -0.4, 12.5  # degrees, degrees, um
    lab_axis = ev(ry(sp.rad(sp.Float(wedge, 30))) * rx(sp.rad(sp.Float(chi, 30))) * sp.Matrix([0, 0, 1]), {})
    with float64():
        frame = nscope_frame(wedge, chi, 0.0)
        k_in = jnp.asarray([1.0, 0.0, 0.0])
        v = jnp.asarray([30.0, -20.0, 5.0])
        for om in (0.0, 37.0, 151.0, 289.0):
            got = np.asarray(origin_lab(v + jnp.asarray([0.0, 0.0, dl]), k_in, om, frame, 0.0, column=False)
                             - origin_lab(v, k_in, om, frame, 0.0, column=False))  # fmt: skip
            # each origin rounds to a few ulps of its size (~40 um, three 3 x 3 products); their difference to twice that
            np.testing.assert_allclose(got, dl * lab_axis, rtol=0, atol=2 * tol(40.0)["atol"])


def test_rings_determine():
    """cal-rings-determine: at an untilted detector, centred, a pixel of a ring at tan 2theta = T in the direction phi
    from the centre (f along cos phi, s along sin phi) has the 2theta derivatives cos^2 2theta (-T / L, -p cos phi / L,
    -p sin phi / L, 0, -T^2 sin phi, T^2 cos phi) in (L, y_c, z_c, tilt_x, tilt_y, tilt_z); the centre and the tilt
    of each harmonic differ only through T^2, their 2 x 2 determinant over two rings cos^2 cos^2 (T_2^2 - T_1^2) p / L;
    over sectors of two rings of different T the five free parameters have rank 5, of one ring rank 3."""
    L, yc, zc, tx, ty, tz, p, s, f = sp.symbols("L y_c z_c t_x t_y t_z p s f", real=True)
    T, Lp, pp = sp.symbols("T L_p p_p", positive=True)
    c = sp.Symbol("c", real=True)
    v = sp.Matrix([L, 0, 0]) + rx(tx) * ry(ty) * _rz(tz) * sp.Matrix([0, p * (f - yc), p * (s - zc)])  # frm-det
    tth = sp.atan(sp.sqrt(v[1] ** 2 + v[2] ** 2) / v[0])  # from the lab origin
    par = (L, yc, zc, tx, ty, tz)
    sn = sp.sqrt(1 - c**2)  # sin phi >= 0; the other half by symmetry, checked in the rank below
    cos2 = 1 / (1 + T**2)
    want = [-T / Lp, -pp * c / Lp, -pp * sn / Lp, 0, -(T**2) * sn, T**2 * c]
    at = {tx: 0, ty: 0, tz: 0, yc: 0, zc: 0}

    def column(q: sp.Symbol) -> sp.Expr:
        d = sp.diff(tth, q).subs(at).subs({f: L * T * c / p, s: L * T * sn / p})
        return d.subs({L: Lp, p: pp})

    for q, w in zip(par, want):
        assert is_zero(sp.simplify(column(q) - cos2 * w))
    T1, T2 = sp.symbols("T_1 T_2", positive=True)
    D = sp.Matrix([[-pp / Lp / (1 + T1**2), T1**2 / (1 + T1**2)], [-pp / Lp / (1 + T2**2), T2**2 / (1 + T2**2)]])
    assert is_zero(D.det() + pp / Lp * (T2**2 - T1**2) / ((1 + T1**2) * (1 + T2**2)))
    # exact ranks over sectors (directions with rational cos and sin), rings at T = 3/4 and 5/12, L = 1000, p = 1
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1), (sp.Rational(3, 5), sp.Rational(4, 5)), (sp.Rational(-4, 5),
            sp.Rational(3, 5)), (sp.Rational(-3, 5), sp.Rational(-4, 5)), (sp.Rational(4, 5), sp.Rational(-3, 5))]  # fmt: skip
    free = (L, yc, zc, ty, tz)
    grads = [sp.diff(tth, q).subs(at) for q in free]

    def rows(Ts: tuple) -> sp.Matrix:
        out = []
        for Tr in Ts:
            for cc, ss in dirs:
                pt = {L: 1000, p: 1, f: 1000 * Tr * cc, s: 1000 * Tr * ss}
                out.append([sp.nsimplify(sp.simplify(g.subs(pt))) for g in grads])
        return sp.Matrix(out)

    from tests.theory.common import rank

    assert rank(rows((sp.Rational(3, 4), sp.Rational(5, 12)))) == 5
    assert rank(rows((sp.Rational(3, 4),))) == 3


def test_rotation_determines():
    """cal-rot-determines: a single rotation's residuals (cal-rot-model; tests/theory/peak_model.py) at 40 digits,
    three Si grains of 8 peaks each, the geometry, the lattice scale and every grain's rotation and translation free:
    rank n - 2, its null space the two gauges (wavelength with the lattice scale, dif-ewald; every grain's height with
    the detector, cal-origin-gauge); in the fit's parametrisation (the scale held, the heights' mean held) full rank;
    one crystal, its height held, full rank. The weakest direction is the distance against the wavelength."""
    import mpmath as mp

    from tests.theory import peak_model as pm

    with mp.workdps(pm.DPS):
        G = 3
        names = [*pm.GEOMETRY, *[(f"a{g}", i) for g in range(G) for i in range(3)],
                 *[(f"t{g}", i) for g in range(G) for i in range(3)]]  # fmt: skip
        rows = []
        for g in range(G):
            r0 = pm.start(10 + g, [0, 0, 0])[2]
            t = [r0.randint(-60, 60), r0.randint(-60, 60), r0.randint(-30, 30)]
            ubi, q, r = pm.start(10 + g, t)
            # this grain's own "a", "t" under its names; the others' columns are zero
            own = {(f"a{g}", i): ("a", i) for i in range(3)} | {(f"t{g}", i): ("t", i) for i in range(3)}
            for d in pm.peaks(q, ubi, r, 8):
                Jp = pm.jacobian(q, d, ubi, [own.get(nm, nm) for nm in names if not isinstance(nm, tuple) or nm in own])
                k = 0
                full = mp.matrix(3, len(names))
                for j, nm in enumerate(names):
                    if not isinstance(nm, tuple) or nm in own:
                        for i in range(3):
                            full[i, j] = Jp[i, k]
                        k += 1
                rows.append(full)
        J = mp.matrix([[R[i, j] for j in range(len(names))] for R in rows for i in range(3)])
        sv = pm.singular(J)
        assert sv[0] < mp.mpf(10) ** -35 and sv[1] < mp.mpf(10) ** -35 and sv[2] > mp.mpf("1e-3")
        ix = {nm: j for j, nm in enumerate(names)}
        q0 = pm.start(0, [0, 0, 0])[1]
        lam_s = mp.matrix(len(names), 1)
        lam_s[ix["lam"]], lam_s[ix["s"]] = q0["lam"], q0["s"]
        # every grain up by 1 um along the axis, and pixel (0, 0) with it: frm-det's dv/dL = x, dv/dy_c = -p R y,
        # dv/dz_c = -p R z solved for a lab shift z
        R = pm._rot(0, q0["tx"]) * pm._rot(1, q0["ty"]) * pm._rot(2, q0["tz"])
        M = mp.matrix([[1 if i == 0 else 0, -pm.P * R[i, 1], -pm.P * R[i, 2]] for i in range(3)])
        dL, dyc, dzc = mp.lu_solve(M, mp.matrix([0, 0, 1]))
        up = mp.matrix(len(names), 1)
        up[ix["L"]], up[ix["yc"]], up[ix["zc"]] = dL, dyc, dzc
        for g in range(G):
            up[ix[(f"t{g}", 2)]] = 1
        for v in (lam_s, up):
            assert mp.norm(J * v) < mp.mpf(10) ** -35 * mp.norm(J) * mp.norm(v)
        # the fit's parametrisation: the scale held, the heights h_g - h_last (their mean held)
        keep = [j for j, nm in enumerate(names) if nm != "s" and not (isinstance(nm, tuple) and nm[0][0] == "t"
                                                                      and nm[1] == 2)]  # fmt: skip
        Jf = mp.matrix([[J[i, j] for j in keep] + [J[i, ix[(f"t{g}", 2)]] - J[i, ix[(f"t{G - 1}", 2)]]
                        for g in range(G - 1)] for i in range(J.rows)])  # fmt: skip
        assert pm.singular(Jf)[0] > mp.mpf("1e-3")
        # the weakest direction of the free set: the distance with the wavelength
        Js = J.copy()
        for j in range(J.cols):
            nrm = mp.sqrt(sum(J[i, j] ** 2 for i in range(J.rows)))
            for i in range(J.rows):
                Js[i, j] /= nrm
        _, S, V = mp.svd_r(Js)
        weak = min(range(len(S)), key=lambda k: S[k] if S[k] > mp.mpf("1e-20") else mp.inf)
        big = {names[j] for j in range(len(names)) if abs(V[weak, j]) > 0.3}
        assert big == {"L", "lam", "s"}
        # one crystal, its height held (the Si cube): the geometry with the wavelength, its rotation and x, y
        ubi, q, r = pm.start(3, [17, -23, 0])
        one = [n for n in pm.GEOMETRY if n != "s"] + [("a", i) for i in range(3)] + [("t", 0), ("t", 1)]
        J1 = mp.matrix([[Jp[i, j] for j in range(len(one))] for d in pm.peaks(q, ubi, r, 12)
                        for Jp in [pm.jacobian(q, d, ubi, one)] for i in range(3)])  # fmt: skip
        assert pm.singular(J1)[0] > mp.mpf("1e-3")


def test_rotation_offsets():
    """cal-rot-offsets: one crystal in a single rotation (tests/theory/peak_model.py, 40 digits), its height held, the
    geometry with the wavelength free, and the offsets of five stages below omega (translations along y and z, then
    rotations about y, x and z): the residuals' Jacobian has exactly four null vectors, each an offset with the
    parameters it trades with, and the tilt about y (the wedge) is determined."""
    import mpmath as mp

    from tests.theory import peak_model as pm

    with mp.workdps(pm.DPS):
        ubi, q, r = pm.start(3, [17, -23, 0])
        names = [n for n in pm.GEOMETRY if n != "s"] + [("a", i) for i in range(3)] + [("t", 0), ("t", 1)]
        names += ["ly", "lz", "wy", "wx", "wz"]
        J = mp.matrix([[Jp[i, j] for j in range(len(names))] for d in pm.peaks(q, ubi, r, 12)
                       for Jp in [pm.jacobian(q, d, ubi, names)] for i in range(3)])  # fmt: skip
        ix = {nm: j for j, nm in enumerate(names)}
        t = q["t"]
        # a translation below omega moves every origin by one lab shift: the detector takes it (cal-origin-gauge)
        R = pm._rot(0, q["tx"]) * pm._rot(1, q["ty"]) * pm._rot(2, q["tz"])
        M = mp.matrix([[1 if i == 0 else 0, -pm.P * R[i, 1], -pm.P * R[i, 2]] for i in range(3)])
        null = []
        for nm, e in (("ly", [0, 1, 0]), ("lz", [0, 0, 1])):
            dL, dyc, dzc = mp.lu_solve(M, mp.matrix(e))
            null.append({nm: 1, "L": dL, "yc": dyc, "zc": dzc})
        null.append({"wx": 1, "tx": 1})  # the axis turned about the beam: the detector turned with it
        # omega's own offset: the crystal turned back about z (Rodrigues a = tan(angle / 2) n), its centre with it
        null.append({"wz": 1, ("a", 2): -mp.mpf(1) / 2, ("t", 0): t[1], ("t", 1): -t[0]})
        for v in null:
            x = mp.matrix(len(names), 1)
            for k, val in v.items():
                x[ix[k]] = val
            assert mp.norm(J * x) < mp.mpf(10) ** -35 * mp.norm(J) * mp.norm(x)
        sv = sorted(pm.singular(J))
        assert sv[3] < mp.mpf(10) ** -35 and sv[4] > mp.mpf("1e-3")
        # with the four held, the wedge determined: full rank
        keep = [j for j, nm in enumerate(names) if nm not in ("ly", "lz", "wx", "wz")]
        Jw = mp.matrix([[J[i, j] for j in keep] for i in range(J.rows)])
        assert pm.singular(Jw)[0] > mp.mpf("1e-3")
