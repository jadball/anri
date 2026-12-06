"""Proofs of docs/source/theory/frames.rst: rotations, lattice metrics and B, the UBI, the goniometer stack, the beam
frame, eta and the detector."""

import numpy as np
import sympy as sp

from anri.crystal import lattice
from anri.geom import beam, detector, gonio, instrument
from anri.io import imaged11
from anri.maths import rotation
from anri.maths.utils import float64
from tests.theory.common import (
    agree,
    beam_frame,
    cayley,
    ev,
    evaluate,
    is_zero,
    metric,
    page_B,
    rng,
    rx,
    ry,
    rz,
    skew,
    tol,
    vec,
)


def test_rotations_right_handed():
    """rot_x, rot_y, rot_z are proper rotations, and right-handed: d R / dt at t = 0 is [e]_x, so R v turns v."""
    t = sp.Symbol("t", real=True)
    for R, e in ((rx(t), (1, 0, 0)), (ry(t), (0, 1, 0)), (rz(t), (0, 0, 1))):
        assert is_zero(R.T * R - sp.eye(3))
        assert sp.simplify(R.det()) == 1
        assert is_zero(R.diff(t).subs(t, 0) - skew(sp.Matrix(e)))


def test_rotations_code():
    for fn, R in ((rotation.rot_x, rx), (rotation.rot_y, ry), (rotation.rot_z, rz)):
        for deg in rng(1).uniform(-180, 180, 3):
            agree(evaluate(R(sp.rad(sp.Float(deg))), {}), fn, deg, **tol(np.pi))  # entries <= 1; radians(deg) <= pi


def test_reciprocal_metric():
    """frm-hkl: with the real vectors as the rows of A, the reciprocal ones are the rows of A^-T, a_i . a*_j = delta_ij,
    and G* = [a*_i . a*_j] = G^-1."""
    A = sp.Matrix(3, 3, sp.symbols("A0:9", real=True))
    Astar = A.inv().T
    assert is_zero(A * Astar.T - sp.eye(3))
    assert is_zero(Astar * Astar.T - (A * A.T).inv())


def test_metric_code():
    """frm-hkl: lpars_to_mt, mt_to_rmt and mt_to_lpars against G, G^-1 and the parameters read back from G."""
    a, b, c, al, be, ga = sp.symbols("a b c alpha beta gamma", positive=True)
    G = metric(a, b, c, sp.cos(sp.rad(al)), sp.cos(sp.rad(be)), sp.cos(sp.rad(ga)))
    back = [sp.sqrt(G[0, 0]), sp.sqrt(G[1, 1]), sp.sqrt(G[2, 2])]
    back += [sp.deg(sp.acos(G[1, 2] / (back[1] * back[2]))), sp.deg(sp.acos(G[0, 2] / (back[0] * back[2])))]
    back += [sp.deg(sp.acos(G[0, 1] / (back[0] * back[1])))]
    for lp in ([4.1, 5.3, 6.7, 81.0, 97.0, 112.0], [3.0, 3.0, 5.0, 90.0, 90.0, 120.0]):
        vals = dict(zip((a, b, c, al, be, ga), lp))
        Gv = evaluate(G, vals)
        Gi = evaluate(G.inv(), vals)
        agree(Gv, lattice.lpars_to_mt, np.array(lp), **tol(np.abs(Gv).max()))
        # an inverse errs by its condition number times its size
        agree(Gi, lattice.mt_to_rmt, Gv, **tol(np.linalg.cond(Gv) * np.abs(Gi).max()))
        # arccos has condition 1 / sin(angle) <= 1 / sin(81 degrees) here, in degrees up to 180
        agree(ev(sp.Matrix(back), vals), lattice.mt_to_lpars, Gv, **tol(2 * 180.0))
        # and back: G from G* (an inverse, as above), and the volume sqrt(det G) (test_volume): det sums six
        # triple products of entries <= |G|, the root halves its relative error
        agree(Gv, lattice.rmt_to_mt, Gi, **tol(np.linalg.cond(Gi) * np.abs(Gv).max()))
        V = float(evaluate(sp.sqrt(G.det()), vals))
        agree(V, lattice.metric_to_volume, Gv, **tol(6 * np.abs(Gv).max() ** 3 / V))


def test_volume():
    """The cell's volume is sqrt(det G): with the real vectors the rows of A, G = A A^T, so det G = (det A)^2 and the
    volume |det A| is its root."""
    A = sp.Matrix(3, 3, sp.symbols("A0:9", real=True))
    assert is_zero((A * A.T).det() - A.det() ** 2)


def test_B_matrix():
    """frm-B: B^T B = G*, for any lattice. Entries (0, 0), (0, 1), (0, 2) and (1, 1) hold by construction (dot products
    in a frame with x along a*, y in the a* b* plane). The other two need two identities in G* = G^-1:

    - (2, 2): (G*_22 - G*_02^2 / G*_00) sin^2(alpha) = 1 / c^2, i.e. c* sin(beta*) sin(alpha) = 1 / c (FABLE's form);
    - (1, 2): Q = G*_12 - G*_01 G*_02 / G*_00 equals B_11 B_12. Their squares are equal, and both have the sign of
      -cos(alpha), since G*_00 G*_12 - G*_01 G*_02 = -G_12 / det G (a minor of the inverse) and det G > 0.
    """
    a, b, c = sp.symbols("a b c", positive=True)
    ca, cb, cg = sp.symbols("c_alpha c_beta c_gamma", real=True)
    G = metric(a, b, c, ca, cb, cg)
    Gs = G.inv()
    assert is_zero(sp.together((Gs[2, 2] - Gs[0, 2] ** 2 / Gs[0, 0]) * (1 - ca**2) - 1 / G[2, 2]))
    Q = Gs[1, 2] - Gs[0, 1] * Gs[0, 2] / Gs[0, 0]
    assert is_zero(
        sp.together(Q**2 - (Gs[1, 1] - Gs[0, 1] ** 2 / Gs[0, 0]) * (Gs[2, 2] - Gs[0, 2] ** 2 / Gs[0, 0]) * ca**2)
    )
    assert is_zero(sp.together((Gs[0, 0] * Gs[1, 2] - Gs[0, 1] * Gs[0, 2]) * G.det() + G[1, 2]))


def test_B_code():
    """frm-B: lpars_to_B and B_matrix against the page's B (exact sympy, reciprocal parameters from G^-1)."""
    from anri.crystal.structure import B_matrix

    for lp in (
        [4.1, 5.3, 6.7, 81.0, 97.0, 112.0],
        [3.0, 3.0, 5.0, 90.0, 90.0, 120.0],
        [5.0, 6.0, 7.0, 90.0, 104.0, 90.0],
    ):
        a, b, c, al, be, ga = [sp.Rational(str(x)) for x in lp]
        Bv = evaluate(
            page_B(metric(a, b, c, sp.cos(sp.rad(al)), sp.cos(sp.rad(be)), sp.cos(sp.rad(ga))), sp.cos(sp.rad(al))), {}
        )
        # B comes from G^-1, so it errs by cond(G) times its size
        t = tol(
            np.linalg.cond(evaluate(metric(a, b, c, sp.cos(sp.rad(al)), sp.cos(sp.rad(be)), sp.cos(sp.rad(ga))), {}))
        )
        t["atol"] *= np.abs(Bv).max()
        agree(Bv, lattice.lpars_to_B, np.array(lp), **t)
        agree(Bv, B_matrix, lp, **t)
        # from both parameter sets, the reciprocal ones exact (read off G^-1)
        G = metric(a, b, c, sp.cos(sp.rad(al)), sp.cos(sp.rad(be)), sp.cos(sp.rad(ga)))
        Gs = G.inv()
        rl = [sp.sqrt(Gs[i, i]) for i in range(3)]
        rl += [sp.deg(sp.acos(Gs[j, k] / (rl[j] * rl[k]))) for j, k in ((1, 2), (0, 2), (0, 1))]
        agree(Bv, lattice.lpars_rlpars_to_B, np.array(lp), ev(sp.Matrix(rl), {}), **t)
        # B^T B is G* (test_B_matrix): products of entries <= |B|
        agree(evaluate(Gs, {}), lattice.B_to_rmt, Bv, **tol(3 * np.abs(Bv).max() ** 2))


def test_ubi():
    """frm-g: UBI = (U B)^-1 = B^-1 U^T takes g back to h (so its rows are a, b, c), and UBI UBI^T = (B^T B)^-1 = G,
    whatever the rotation U."""
    U = cayley(vec("k"))
    B = sp.Matrix([[sp.Symbol(f"B{i}{j}", real=True) if j >= i else 0 for j in range(3)] for i in range(3)])
    UBI = B.inv() * U.T
    assert is_zero(UBI * (U * B) - sp.eye(3))
    assert is_zero(UBI * UBI.T - (B.T * B).inv())


def test_ubi_code():
    k = vec("k")
    U = cayley(k)
    B = sp.Matrix([[0.25, 0.03, -0.02], [0, 0.21, 0.05], [0, 0, 0.18]])
    vals = dict(zip(k, rng(2).normal(size=3)))
    Uv = evaluate(U, vals)
    UBI = evaluate((U * B).inv(), vals)
    Bv = np.array(B, float)
    # an inverse errs by its condition number (that of B, as U is orthogonal) times its size
    agree(UBI, lattice.U_B_to_UBI, Uv, Bv, **tol(np.linalg.cond(Bv) * np.abs(UBI).max()))
    agree(evaluate((U * B).inv() * (U * B).inv().T, vals), lattice.UBI_to_mt, UBI, **tol(np.abs(UBI).max() ** 2))


def stack(v: sp.Matrix, om: sp.Expr, wedge: sp.Expr, chi: sp.Expr, dty: sp.Expr, y0: sp.Expr) -> sp.Matrix:
    """frm-stack, angles in radians."""
    return sp.Matrix([0, dty - y0, 0]) + ry(wedge) * rx(chi) * rz(om) * v


def test_stack_inverse():
    """frm-stack: R^T C^T W^T (v_lab - (0, dty - y0, 0)) undoes it."""
    v = vec("v")
    om, w, ch, dty, y0 = sp.symbols("omega w chi dty y0", real=True)
    lab = stack(v, om, w, ch, dty, y0)
    back = rz(om).T * rx(ch).T * ry(w).T * (lab - sp.Matrix([0, dty - y0, 0]))
    assert is_zero(back - v)


def test_stack_code():
    v = vec("v")
    om, w, ch, dty, y0 = sp.symbols("omega w chi dty y0", real=True)
    lab = stack(v, sp.rad(om), sp.rad(w), sp.rad(ch), dty, y0)
    r = rng(3)
    for _ in range(3):
        vals = dict(zip(v, r.normal(size=3) * 100))
        vals.update(
            {om: r.uniform(-180, 180), w: r.uniform(-2, 2), ch: r.uniform(-2, 2), dty: r.normal(), y0: r.normal()}
        )
        vs = np.array([vals[s] for s in v])
        lv = ev(lab, vals)
        t = tol(np.abs(lv).max() + np.abs(vs).max())  # rotations keep lengths: terms no larger than |v| + |dty - y0|
        with float64():  # frm-reduce's frame of ImageD11's stack: the scanned axis is z, so P is not applied
            frame = imaged11.geometry_frame(vals[w], vals[ch], vals[y0])
        agree(lv, gonio.scan_to_lab, vs, frame, vals[om], vals[dty], **t)
        agree(vs, gonio.scan_to_sample, lv, frame, vals[om], vals[dty], **t)


# The general stack (frm-stage, frm-gonio): a rigid motion is a pair (R, t), v -> R v + t.


def rod(a: sp.Matrix, c: sp.Expr, s: sp.Expr) -> sp.Matrix:
    """frm-stage's rotation about a by an angle of cosine c and sine s (Rodrigues; a rotation when a is a unit)."""
    K = skew(a)
    return sp.eye(3) + s * K + (1 - c) * K * K


def rot_stage(a: sp.Matrix, p: sp.Matrix, c: sp.Expr, s: sp.Expr) -> tuple:
    """frm-stage, rotation: v -> p + R (v - p)."""
    R = rod(a, c, s)
    return R, p - R * p


def trans_stage(a: sp.Matrix, q: sp.Expr) -> tuple:
    """frm-stage, translation: v -> v + q a."""
    return sp.eye(3), q * a


def compose(*motions: tuple) -> tuple:
    """frm-gonio: the product M_1 M_2 ... M_n, bottom stage first (M_n acts first)."""
    R, t = sp.eye(3), sp.zeros(3, 1)
    for Rk, tk in motions:
        R, t = R * Rk, R * tk + t
    return R, t


def is_identity(m: tuple) -> bool:
    return is_zero(m[0] - sp.eye(3)) and is_zero(m[1])


def unit(k: sp.Matrix) -> sp.Matrix:
    """A general unit vector, rational in k: a rotation (cayley) of z."""
    return cayley(k) * sp.Matrix([0, 0, 1])


def test_stage():
    """frm-stage: on the lab axes a rotation stage is rot_x, rot_y, rot_z (right-handed); about a unit axis it is a
    proper rotation; a negated axis is the opposite angle; q and -q undo each other (the inverse)."""
    q = sp.Symbol("q", real=True)
    c, s = sp.cos(q), sp.sin(q)
    for i, r in enumerate((rx, ry, rz)):
        assert is_zero(rod(sp.eye(3)[:, i], c, s) - r(q))
    a, p = unit(vec("k")), vec("p")
    R = rod(a, c, s)
    assert is_zero(R.T * R - sp.eye(3))
    assert is_zero(rod(-a, c, s) - rod(a, c, -s))
    assert is_identity(compose(rot_stage(a, p, c, s), rot_stage(a, p, c, -s)))
    assert is_identity(compose(trans_stage(vec("b"), q), trans_stage(vec("b"), -q)))


def _exact_stack(r: np.random.Generator, kinds: tuple) -> tuple:
    """Exact unit axes (rationals over the square root of their sum of squares) and rational pivots for a stack of
    the given kinds, and the stack of their float values, as anri takes it."""
    axes = []
    for _ in kinds:
        a = sp.Matrix([sp.Rational(int(x), 7) for x in r.integers(-7, 8, 3)])
        a = a if a.norm() != 0 else sp.Matrix([0, 0, 1])
        axes.append(a / a.norm())
    pivots = [sp.Matrix([sp.Rational(int(x), 3) for x in r.integers(-300, 300, 3)]) for _ in kinds]
    A = np.array([[float(x) for x in a] for a in axes])
    P = np.array([[float(x) for x in p] for p in pivots])
    return axes, pivots, P, tuple((turn, tuple(a), tuple(p)) for turn, a, p in zip(kinds, A.tolist(), P.tolist()))


def _exact_motion(axes: list, pivots: list, kinds: tuple, qs: list) -> tuple:
    """frm-gonio, exactly: the stages at coordinates qs (degrees for rotations), composed."""
    stages = [
        rot_stage(a, p, sp.cos(sp.rad(q)), sp.sin(sp.rad(q))) if turn else trans_stage(a, q)
        for a, p, q, turn in zip(axes, pivots, qs, kinds)
    ]
    return compose(*stages)


def _coordinates(r: np.random.Generator, kinds: tuple) -> np.ndarray:
    qv = r.uniform(-180, 180, len(kinds))
    qv[~np.array(kinds)] = r.normal(size=(~np.array(kinds)).sum()) * 100
    return qv


def test_gonio_code():
    """frm-gonio: stack_motion, stack_to_lab and stack_to_sample against compose, for a stack of five stages (three
    rotations with pivots off the origin, two translations), exact axes, at a few coordinates."""
    r = rng(5)
    kinds = (True, False, True, True, False)
    axes, pivots, P, stack = _exact_stack(r, kinds)
    for _ in range(3):
        qv = _coordinates(r, kinds)
        R, t = _exact_motion(axes, pivots, kinds, [sp.Float(float(x), 30) for x in qv])
        v = r.normal(size=3) * 100
        lab = evaluate(R * sp.Matrix(v) + t, {}).reshape(-1)
        # each stage adds a Rodrigues matrix (a few ulps of its unit entries) and a 3 x 3 product (3 ulps), so k stages
        # err by at most 16 k ulps of the largest term: |v| plus 2 |p| per rotation and |q| per translation
        scale = np.abs(v).max() + 2 * np.abs(P[list(kinds)]).max() * 3 + np.abs(qv[~np.array(kinds)]).sum()
        t_ = tol(scale, 16 * len(kinds))
        rot = evaluate(R, {})
        agree(rot, lambda *x: gonio.stack_motion(*x)[0], stack, qv, **tol(1.0, 16 * len(kinds)))
        agree(lab, gonio.stack_to_lab, v, stack, qv, **t_)
        agree(v, gonio.stack_to_sample, lab, stack, qv, **t_)


def test_reduce():
    """frm-reduce: a stack G1, dty, G2, the scanned rotation, G3 (G1, G2, G3 any affine maps; the scanned stage about
    any unit axis a = P z through any pivot p, P a rotation) is dty d + L R_z(q) A, with d = R_G1 a_d,
    L = G1 T(-y0 a_d) G2 T(p) P and A = R_z(o) P^T T(-p) G3, with the scanned stage at its reading q plus its offset
    o (the stage at q, then at o: Rodrigues matrices about one axis multiply as the sum of the angles, with no use of
    c^2 + s^2 = 1); cos and sin of q and o free."""
    c, s, co, so, dty, y0 = sp.symbols("c s c_o s_o dty y0", real=True)
    G1, G2, G3 = ((sp.Matrix(3, 3, sp.symbols(f"{n}:9", real=True)), vec(f"t{n}")) for n in ("g", "h", "m"))
    a_d, p = vec("b"), vec("p")
    P = cayley(vec("k"))
    a = P * sp.Matrix([0, 0, 1])
    rz_ = sp.Matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    I3, z0 = sp.eye(3), sp.zeros(3, 1)
    rz_o = sp.Matrix([[co, -so, 0], [so, co, 0], [0, 0, 1]])
    turned = rot_stage(a, p, c * co - s * so, s * co + c * so)  # the stage at q + o
    assert is_zero(turned[0] - rot_stage(a, p, c, s)[0] * rot_stage(a, p, co, so)[0])
    full = compose(G1, trans_stage(a_d, dty - y0), G2, turned, G3)
    L = compose(G1, trans_stage(a_d, -y0), G2, (I3, p), (P, z0))
    A = compose((rz_o, z0), (P.T, z0), (I3, -p), G3)
    R_L, t_L = L
    R_A, t_A = A
    d = G1[0] * a_d
    assert is_zero(full[0] - R_L * rz_ * R_A)
    assert is_zero(full[1] - (dty * d + R_L * rz_ * t_A + t_L))


def test_reduce_code():
    """frm-reduce: scan_to_lab and scan_to_sample, with scan_frame's L, d and A, against compose (frm-gonio), for a
    five-stage stack (dty the second stage, the fourth scanned), and for one whose scanned axis is -z."""
    r = rng(6)
    kinds = (True, False, True, True, False)
    axes, pivots, P, stack = _exact_stack(r, kinds)
    down = sp.Matrix([0, 0, -1])
    for axes_, stack_ in (
        (axes, stack),
        (axes[:3] + [down] + axes[4:], stack[:3] + ((True, (0.0, 0.0, -1.0), stack[3][2]),) + stack[4:]),
    ):
        for _ in range(2):
            qv = _coordinates(r, kinds)
            y0 = float(r.normal() * 10)
            dty = qv[1] + y0
            R, t = _exact_motion(axes_, pivots, kinds, [sp.Float(float(x), 30) for x in qv])
            v = r.normal(size=3) * 100
            lab = evaluate(R * sp.Matrix(v) + t, {}).reshape(-1)
            q0 = qv.copy()
            q0[1] = -y0
            q0[3] = float(r.uniform(-180, 180))  # the scanned stage's offset: its reading is qv[3] - q0[3]
            with float64():
                frame = gonio.scan_frame(stack_, q0, 3, 1)
            # scan_frame composes the stack in two parts (as stack_motion: 16 ulps a stage) and a turn of z, then
            # scan_to_lab three products: the same bound as test_gonio_code, two stages longer
            scale = (
                np.abs(v).max() + 2 * np.abs(P[list(kinds)]).max() * 3 + np.abs(qv[~np.array(kinds)]).sum() + abs(dty)
            )
            t_ = tol(scale, 16 * (len(kinds) + 2))
            agree(lab, gonio.scan_to_lab, v, frame, qv[3] - q0[3], dty, **t_)
            agree(v, gonio.scan_to_sample, lab, frame, qv[3] - q0[3], dty, **t_)


def test_layer():
    """frm-layer: with nu = k x d (normal to dty, so dty drops out), the height nu . v_lab is (R_z(q)^T n) . u + c, with
    n = R_L^T nu, c = nu . t_L; on u = (w, h), h = -c / n_z, it is (R_z(q)^T n) . (w, 0), and its square is at most
    |w|^2 (n_x^2 + n_y^2) = |w|^2 sin^2 tau for a unit n (Cauchy-Schwarz: the in-plane part of R_z(q)^T n has the
    length of n's, as R_z keeps z)."""
    q, dty = sp.symbols("q dty", real=True)
    k, d, t_L, u = vec("k"), vec("d"), vec("t"), vec("u")
    R_L = cayley(vec("r"))
    nu = k.cross(d)
    assert is_zero(nu.dot(d))
    lab = dty * d + R_L * rz(q) * u + t_L
    n = R_L.T * nu
    c = nu.dot(t_L)
    m = rz(q).T * n
    assert is_zero(nu.dot(lab) - (m.dot(u) + c))
    assert is_zero(m[2] - n[2])
    w1, w2 = sp.symbols("w1 w2", real=True)
    on = sp.Matrix([w1, w2, -c / n[2]])
    height = nu.dot(lab.subs(dict(zip(u, on))))
    assert is_zero(height - (m[0] * w1 + m[1] * w2))
    assert is_zero(m[0] ** 2 + m[1] ** 2 - (n[0] ** 2 + n[1] ** 2))
    # (m_x w1 + m_y w2)^2 + (m_x w2 - m_y w1)^2 = (m_x^2 + m_y^2)(w1^2 + w2^2): Cauchy-Schwarz in the plane
    assert is_zero((m[0] * w1 + m[1] * w2) ** 2 + (m[0] * w2 - m[1] * w1) ** 2
                   - (n[0] ** 2 + n[1] ** 2) * (w1**2 + w2**2))  # fmt: skip


def test_layer_stack():
    """frm-layer-stack: a translation T(D a) below every stage of frm-reduce adds D a to t_L, so c gains D nu . a and h
    loses D nu . a / n_z; one above every stage is A T(D a), so t_A gains D R_A a, and the sample point v - D a is now
    where v was: the layer's sample points move by -D a."""
    D = sp.Symbol("D", real=True)
    a, t_L, t_A, v = vec("a"), vec("t"), vec("s"), vec("v")
    R_L, R_A = cayley(vec("r")), cayley(vec("e"))
    nu = vec("nu")
    n = R_L.T * nu
    h = lambda t: -nu.dot(t) / n[2]
    R_L2, t_L2 = compose(trans_stage(a, D), (R_L, t_L))
    assert is_zero(R_L2 - R_L)
    assert is_zero(h(t_L2) - (h(t_L) - D * nu.dot(a) / n[2]))
    R_A2, t_A2 = compose((R_A, t_A), trans_stage(a, D))
    assert is_zero(R_A2 - R_A)
    assert is_zero(t_A2 - (t_A + D * R_A * a))
    assert is_zero((R_A2 * (v - D * a) + t_A2) - (R_A * v + t_A))


def test_stage_carried():
    """frm-carry: a rigid motion G carries a stage to the same stage about the carried axis, through the carried
    pivot: G M(a, p, q) G^-1 = M(R_G a, G p, q), and G T(a, q) G^-1 = T(R_G a, q), for any axis a."""
    a, p, t = vec("a"), vec("p"), vec("t")
    c, s, q = sp.symbols("c s q", real=True)
    Rg = cayley(vec("k"))
    G, G_inv = (Rg, t), (Rg.T, -Rg.T * t)  # cayley(k) is orthogonal, so its transpose is its inverse
    for m, carried in (
        (rot_stage(a, p, c, s), rot_stage(Rg * a, Rg * p + t, c, s)),
        (trans_stage(a, q), trans_stage(Rg * a, q)),
    ):
        lhs = compose(G, m, G_inv)
        assert is_zero(lhs[0] - carried[0]) and is_zero(lhs[1] - carried[1])


def test_stack_reduces():
    """frm-stack is frm-gonio with four stages from the floor up: dty (a translation along y, zero offset y0),
    wedge (about y), chi (about x) and omega (about z), all pivots at the origin."""
    v = vec("v")
    om, w, ch, dty, y0 = sp.symbols("omega w chi dty y0", real=True)
    o, e = sp.zeros(3, 1), sp.eye(3)
    R, t = compose(
        trans_stage(e[:, 1], dty - y0),
        rot_stage(e[:, 1], o, sp.cos(w), sp.sin(w)),
        rot_stage(e[:, 0], o, sp.cos(ch), sp.sin(ch)),
        rot_stage(e[:, 2], o, sp.cos(om), sp.sin(om)),
    )
    assert is_zero(R * v + t - stack(v, om, w, ch, dty, y0))
    # frm-reduce with omega scanned: P = I, L = (W C, -y0 y), d = y, A the identity
    assert is_zero(dty * e[:, 1] + ry(w) * rx(ch) * rz(om) * v - y0 * e[:, 1] - stack(v, om, w, ch, dty, y0))


def _instrument_motion(inst: dict, coords: list) -> tuple:
    """frm-gonio for an instrument file's stages, exactly: stage k at coords[k] (radians)."""
    stages = []
    for st, q in zip(inst["stages"], coords):
        a = sp.Matrix([sp.nsimplify(x) for x in st["axis"]])
        if st["kind"] == "rotation":
            p = sp.Matrix([sp.nsimplify(x) for x in st.get("pivot", (0, 0, 0))])
            stages.append(rot_stage(a, p, sp.cos(q), sp.sin(q)))
        else:
            stages.append(trans_stage(a, q))
    return compose(*stages)


# the stages an S3DXRD scan turns and steps on each instrument (the roles omega and dty)
SCANS = {"NSCOPE": ("rot", "dty"), "TDXRD": ("diffrz", "diffty"), "ID03": ("omega", "diffty")}


def _stack_coords(inst: dict, scan: tuple, om, w, ch, y) -> list:
    """Each stage's coordinate for frm-stack's omega, wedge, chi and dty - y0: omega on the scan's omega motor, y on
    its dty motor, w and ch on the one rotation about +-y and the one about +-x below omega, each signed by its axis
    (R(-a, q) = R(a, -q)); every other stage at zero."""
    names = [s["name"] for s in inst["stages"]]
    k_om, k_y = (names.index(m) for m in scan)
    coords: list = [0] * len(names)
    coords[k_om] = om
    coords[k_y] = sp.nsimplify(inst["stages"][k_y]["axis"][1]) * y
    for i, value in ((1, w), (0, ch)):
        tilt = [k for k in range(k_om) if inst["stages"][k]["kind"] == "rotation"
                and abs(inst["stages"][k]["axis"][i]) == 1]  # fmt: skip
        assert len(tilt) == 1, inst["name"]
        coords[tilt[0]] = sp.nsimplify(inst["stages"][tilt[0]]["axis"][i]) * value
    return coords


def test_instruments():
    """The instruments: with every motor but omega and dty at zero, and the tilts below omega about y and x at wedge
    and chi (signed by their axes), each is frm-stack."""
    v = vec("v")
    om, w, ch, dty, y0 = sp.symbols("omega w chi dty y0", real=True)
    for name in instrument.INSTRUMENTS:
        inst = instrument.load(name)
        R, t = _instrument_motion(inst, _stack_coords(inst, SCANS[name], om, w, ch, dty - y0))
        assert is_zero(R * v + t - stack(v, om, w, ch, dty, y0)), name


def test_instruments_code():
    """The instruments: instrument.readings (every other motor read as zero, or not given) plus those offsets by stage
    name (instrument.offsets), through instrument.frame, with scan_to_lab, against frm-stack."""
    v = vec("v")
    om, w, ch, dty, y0 = sp.symbols("omega w chi dty y0", real=True)
    lab = stack(v, sp.rad(om), sp.rad(w), sp.rad(ch), dty, y0)
    r = rng(12)
    for name in instrument.INSTRUMENTS:
        inst = instrument.load(name)
        zeros = {s["motor"]: 0.0 for s in inst["stages"] if s["motor"]}
        for positions in (None, zeros):
            vals = dict(zip(v, r.normal(size=3) * 100))
            vals.update({om: r.uniform(-180, 180), w: r.uniform(-2, 2), ch: r.uniform(-2, 2), dty: r.normal() * 10,
                         y0: r.normal() * 10})  # fmt: skip
            vs = np.array([vals[s] for s in v])
            lv = ev(lab, vals)
            coords = _stack_coords(inst, SCANS[name], 0, vals[w], vals[ch], -vals[y0])
            by_name = {st["name"]: float(c) for st, c in zip(inst["stages"], coords) if c != 0}
            with float64():
                q = np.zeros(len(coords)) if positions is None else instrument.readings(inst, positions, SCANS[name])
                frame = instrument.frame(inst, q + np.asarray(instrument.offsets(inst, by_name)), *SCANS[name])
            # a stage at zero is exact (Rodrigues at 0 is I; a translation by 0 adds 0), so as test_reduce_code with
            # the four stages of frm-stack: 16 ulps a stage, and scan_to_lab's three products
            t_ = tol(np.abs(lv).max() + np.abs(vs).max(), 16 * (4 + 2))
            agree(lv, gonio.scan_to_lab, vs, frame, vals[om], vals[dty], **t_)
            agree(vs, gonio.scan_to_sample, lv, frame, vals[om], vals[dty], **t_)


def test_axis_tilt():
    """frm-axis-tilt: for a unit a_o and q_t the angle about a_t from u to w (their parts across a_t), the tilt
    R(a_t, q_t) takes a_o to n whenever a_t . n = a_t . a_o and |n| = 1. Dot and cross products and the Rodrigues
    matrix keep their form under a rotation of the frame, so a_t = z loses no generality. Every such n is a_o turned
    about z, by an angle of cosine (1 - t^2) / (1 + t^2) and sine 2t / (1 + t^2) (all rational). u and w have one length,
    so cos q_t = u . w / |u|^2 and sin q_t = a_t . (u x w) / |u|^2 (atan2's angle), and Rodrigues gives R a_o = n.
    The dty offset: the axis at a dty reading of zero is at -y0 a_d; with a_d = +-e and -y0 a_d = delta e, -y0 =
    delta a_d . e."""
    a_t, a_o = sp.Matrix([0, 0, 1]), unit(vec("j"))
    t = sp.Symbol("t", real=True)
    c, s_ = (1 - t**2) / (1 + t**2), 2 * t / (1 + t**2)
    n = sp.Matrix([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) * a_o
    assert is_zero(a_t.dot(n) - a_t.dot(a_o)) and is_zero(n.dot(n) - 1)
    u, w = a_o - a_t.dot(a_o) * a_t, n - a_t.dot(n) * a_t
    uu = u.dot(u)
    assert is_zero(w.dot(w) - uu)
    cq, sq = u.dot(w) / uu, a_t.dot(u.cross(w)) / uu
    assert is_zero(cq**2 + sq**2 - 1)  # an angle: atan2 of (sq, cq) has this cosine and sine
    assert is_zero(rod(a_t, cq, sq) * a_o - n)
    delta = sp.Symbol("delta", real=True)
    e = unit(vec("m"))
    for sign in (1, -1):
        a_d = sign * e
        y0 = -sign * delta  # the solution of -y0 a_d = delta e
        assert is_zero(-y0 * a_d - delta * e)
        assert is_zero(-y0 - delta * a_d.dot(e))


def test_axis_tilt_code():
    """frm-axis-tilt: instrument.axis_offsets on each instrument, its tilt about y from an axis in the plane of x and z,
    against the angle atan2(n_x, n_z) about +y signed by the stage's axis (exact for a_t = +-y, a_o = z), and dty's
    offset against delta a_d . (z x x) = delta a_d . y."""
    r = rng(13)
    tilts = {"NSCOPE": "tilt_y", "TDXRD": "diffry", "ID03": "mu"}
    for name in instrument.INSTRUMENTS:
        inst = instrument.load(name)
        om, dty = SCANS[name]
        st = inst["stages"]
        for _ in range(3):
            ang, delta = float(r.uniform(-5, 5)), float(r.normal() * 30)
            n = np.array([np.sin(np.radians(ang)), 0.0, np.cos(np.radians(ang))])
            got = instrument.axis_offsets(inst, n, om, tilts[name], dty, delta)
            sign = st[instrument.index(inst, tilts[name])]["axis"][1]
            exact = sign * float(sp.atan2(sp.Float(n[0], 30), sp.Float(n[2], 30)) * 180 / sp.pi)
            # u = z and w = n exactly (a_t = +-y, n_y = 0), so a_t . (u x w) = +-n_x and u . w = n_z exactly: atan2 errs
            # by an ulp of the angle, and degrees by one product and the constant 180 / pi's rounding
            assert abs(got[tilts[name]] - exact) <= tol(abs(exact), 4)["atol"], name
            assert got[dty] == delta * st[instrument.index(inst, dty)]["axis"][1], name


def test_path_ewald():
    """frm-path-ewald: |k + R g|^2 - |k|^2 = 2 k . R g + |g|^2 for a rotation R; for one rotation R_L R_z(q) R_A it is
    alpha cos q + beta sin q + gamma, with R_z(q) = z z^T + cos q (I - z z^T) + sin q [z]_x."""
    q = sp.Symbol("q", real=True)
    k, g = vec("k"), vec("g")
    R = cayley(vec("r"))
    assert is_zero((k + R * g).dot(k + R * g) - k.dot(k) - (2 * k.dot(R * g) + g.dot(g)))
    z = sp.Matrix([0, 0, 1])
    assert is_zero(rz(q) - (z * z.T + sp.cos(q) * (sp.eye(3) - z * z.T) + sp.sin(q) * skew(z)))
    R_L, R_A = cayley(vec("l")), cayley(vec("a"))
    u, w = R_L.T * k, R_A * g
    alpha = 2 * u.dot((sp.eye(3) - z * z.T) * w)
    beta = 2 * u.dot(z.cross(w))
    gamma = 2 * u.dot(z) * z.dot(w) + g.dot(g)
    f = 2 * k.dot(R_L * rz(q) * R_A * g) + g.dot(g)
    assert is_zero(f - (alpha * sp.cos(q) + beta * sp.sin(q) + gamma))


def test_path_omega():
    """frm-path-omega: d/dt R(a, q(t)) = q' [a]_x R for a unit axis a; Q [a]_x Q^T = [Q a]_x for a rotation Q; so for
    two stages d/dt (R_1 R_2) (R_1 R_2)^T = [q_1' a_1 + q_2' R_1 a_2]_x (and by induction for any number)."""
    t = sp.Symbol("t", real=True)
    q1, q2 = sp.Function("q1")(t), sp.Function("q2")(t)
    a = unit(vec("k"))
    R = rod(a, sp.cos(q1), sp.sin(q1))
    assert is_zero(R.diff(t) - q1.diff(t) * skew(a) * R)
    Q, b = cayley(vec("m")), vec("b")
    assert is_zero(Q * skew(b) * Q.T - skew(Q * b))
    e = sp.eye(3)
    for a1, a2 in ((e[:, 2], e[:, 0]), (e[:, 1], e[:, 2])):  # lab axes: exact trigonometry
        R1, R2 = rod(a1, sp.cos(q1), sp.sin(q1)), rod(a2, sp.cos(q2), sp.sin(q2))
        Rt = R1 * R2
        omega = q1.diff(t) * a1 + q2.diff(t) * R1 * a2
        assert is_zero(Rt.diff(t) * Rt.T - skew(omega))


def test_path_lorentz():
    """frm-path-lorentz: d/dt sqrt(k^2 + f) = f' / (2 k) where f = 0; k_in . (w x (k_out - k_in)) = w . (k_out x k_in);
    so 2k / |f'| = k / |w . (k_out x k_in)| = 1 / (k |w . (k_in_hat x k_out_hat)|) for |k_out| = |k_in| = k."""
    t = sp.Symbol("t", real=True)
    kk = sp.Symbol("k", positive=True)
    f = sp.Function("f")(t)
    fp = sp.Symbol("fp", real=True)  # the rate of f at the crossing
    rate = sp.sqrt(kk**2 + f).diff(t).subs(f.diff(t), fp)
    assert is_zero(rate.subs(f, 0) - fp / (2 * kk))
    k_in, k_out, w = vec("i"), vec("o"), vec("w")
    assert is_zero(k_in.dot(w.cross(k_out - k_in)) - w.dot(k_out.cross(k_in)))
    # with k_in = k a and k_out = k b for unit a, b: w . (k_out x k_in) = k^2 w . (b x a), and 2k / |2 k^2 w.(b x a)|
    a, b = unit(vec("p")), unit(vec("s"))
    assert is_zero(w.dot((kk * b).cross(kk * a)) - kk**2 * w.dot(b.cross(a)))
    assert is_zero(w.dot(b.cross(a)) + w.dot(a.cross(b)))  # |w . (b x a)| = |w . (a x b)|


def test_pivot():
    """frm-pivot: a rotation about a pivot p is the rotation about the origin, then the constant translation
    (I - R) p, which is perpendicular to the axis."""
    a, p = unit(vec("k")), vec("p")
    q = sp.Symbol("q", real=True)
    c, s = sp.cos(q), sp.sin(q)
    R = rod(a, c, s)
    lhs, rhs = rot_stage(a, p, c, s), compose(trans_stage((sp.eye(3) - R) * p, 1), rot_stage(a, sp.zeros(3, 1), c, s))
    assert is_zero(lhs[0] - rhs[0]) and is_zero(lhs[1] - rhs[1])
    assert is_zero(a.T * (sp.eye(3) - R) * p)


def test_gauge_above_omega():
    """frm-gauge: with constant stages A above omega, a grain (U, x) gives the same lab reflections and positions as
    (R_A U, A x) on a stack without them; an omega zero offset o moves into A as a rotation by -o about z."""
    om, w, ch, dty, y0, o = sp.symbols("omega w chi dty y0 o", real=True)
    e, z0 = sp.eye(3), sp.zeros(3, 1)

    def below(omega: sp.Expr) -> tuple:
        return compose(
            trans_stage(e[:, 1], dty - y0),
            rot_stage(e[:, 1], z0, sp.cos(w), sp.sin(w)),
            rot_stage(e[:, 0], z0, sp.cos(ch), sp.sin(ch)),
            rot_stage(e[:, 2], z0, sp.cos(omega), sp.sin(omega)),
        )

    A = (cayley(vec("k")), vec("t"))  # any constant rigid motion: the stages above omega, at fixed motors
    U, b, x = cayley(vec("u")), vec("b"), vec("x")  # b = B h, the reflection in the crystal Cartesian frame
    full, plain = compose(below(om), A), below(om)
    assert is_zero(full[0] * U * b - plain[0] * (A[0] * U) * b)
    assert is_zero(full[0] * x + full[1] - (plain[0] * (A[0] * x + A[1]) + plain[1]))
    shifted = compose(below(om - o), A)
    moved = compose(below(om), rot_stage(e[:, 2], z0, sp.cos(o), -sp.sin(o)), A)
    assert is_zero(shifted[0] - moved[0]) and is_zero(shifted[1] - moved[1])


def test_beam_frame():
    """The beam frame: k, e_h, e_v are orthonormal and right-handed (e_h x e_v = k), e_h is horizontal, and for a
    beam along x they are y and z."""
    psi, tilt = sp.symbols("psi tilt", real=True)
    k, e_h, e_v = beam_frame(psi, tilt)
    M = sp.Matrix.hstack(k, e_h, e_v)
    assert is_zero(M.T * M - sp.eye(3))
    assert is_zero(e_h.cross(e_v) - k)
    assert e_h[2] == 0
    assert is_zero(sp.Matrix.hstack(*beam_frame(0, 0)) - sp.eye(3))


def test_beam_frame_code():
    psi, tilt = sp.symbols("psi tilt", real=True)
    k, e_h, e_v = beam_frame(psi, tilt)
    for p, t in rng(4).uniform(-0.5, 0.5, (3, 2)):
        vals = {psi: p, tilt: t}
        kv = ev(k, vals)
        for i, e in enumerate((k, e_h, e_v)):
            agree(ev(e, vals), lambda x, i=i: beam.beam_basis(x)[i], 3.7 * kv, **tol(1.0))  # unit vectors


def test_eta_code():
    """frm-eta: k_out_to_tth_eta against arccos(k_out . k) and atan2(-k_out . e_h, k_out . e_v), for a tilted beam."""
    from anri.diffract import scatter

    psi, tilt = sp.symbols("psi tilt", real=True)
    kout = vec("o")
    k, e_h, e_v = beam_frame(psi, tilt)
    u = kout / sp.sqrt(kout.dot(kout))
    angles = sp.Matrix([sp.deg(sp.acos(u.dot(k))), sp.deg(sp.atan2(-u.dot(e_h), u.dot(e_v)))])
    r = rng(5)
    for _ in range(4):
        vals = {psi: r.uniform(-0.3, 0.3), tilt: r.uniform(-0.3, 0.3)}
        vals.update(dict(zip(kout, r.normal(size=3))))
        o = np.array([vals[s] for s in kout])
        expected = ev(angles, vals)
        # degrees up to 180; arccos has condition 1 / sin(2 theta), atan2 of a unit vector's components has 1
        t = tol(180.0 / abs(np.sin(np.radians(expected[0]))))
        agree(expected, lambda x, kk: np.array(scatter.k_out_to_tth_eta(x, kk)), o, ev(k, vals), **t)


def test_omatrix_code():
    """frm-omatrix: detector_orientation_matrix puts o in the top-left corner and maps (s, f, 0) to (z_det, y_det, 0)."""
    o = rng(6).choice([-1.0, 0.0, 1.0], 4)
    expected = np.array([[o[0], o[1], 0], [o[2], o[3], 0], [0, 0, 1.0]])
    agree(expected, detector.detector_orientation_matrix, *o, **tol(0.0))  # exact copies


def det_symbols() -> tuple:
    return sp.symbols("s f z_c y_c p_z p_y L t_x t_y t_z o11 o12 o21 o22", real=True)


def page_det(s, f, zc, yc, pz, py, L, tx, ty, tz, o11, o12, o21, o22) -> sp.Matrix:
    """frm-det, tilts in radians."""
    zy = sp.Matrix([[o11, o12], [o21, o22]]) * sp.Matrix([pz * (s - zc), py * (f - yc)])
    return sp.Matrix([L, 0, 0]) + rx(tx) * ry(ty) * rz(tz) * sp.Matrix([0, zy[1], zy[0]])


def test_detector_factors():
    """frm-det is detector_transforms' product R_det P O S applied to (s - z_c, f - y_c, 0), plus (L, 0, 0), with P the
    permutation taking (z', y', 0) to (0, y', z'). Its pixel steps are its derivatives in s and f (constant: the
    detector is a plane), which detector_basis_vectors_lab returns."""
    s, f, zc, yc, pz, py, L, tx, ty, tz, o11, o12, o21, o22 = sym = det_symbols()
    O3 = sp.Matrix([[o11, o12, 0], [o21, o22, 0], [0, 0, 1]])
    P = sp.Matrix([[0, 0, 1], [0, 1, 0], [1, 0, 0]])
    S = sp.diag(pz, py, 1)
    code = rx(tx) * ry(ty) * rz(tz) * P * O3 * S * sp.Matrix([s - zc, f - yc, 0]) + sp.Matrix([L, 0, 0])
    page = page_det(*sym)
    assert is_zero(code - page)
    trans = rx(tx) * ry(ty) * rz(tz) * P * O3 * S
    assert is_zero(page.diff(s) - trans[:, 0])
    assert is_zero(page.diff(f) - trans[:, 1])


def test_detector_code():
    sym = det_symbols()
    s, f, zc, yc, pz, py, L, tx, ty, tz, o11, o12, o21, o22 = sym
    page = page_det(*sym)
    r = rng(7)
    for o in ([1, 0, 0, 1], [-1, 0, 0, -1], [0, 1, -1, 0]):
        vals = dict(zip(sym, [r.uniform(0, 2000), r.uniform(0, 2000), 1024.3, 1011.7, 75.0, 74.0, 150000.0]))
        vals.update(dict(zip((tx, ty, tz), r.normal(size=3) * 0.01)))
        vals.update(dict(zip((o11, o12, o21, o22), o)))
        pars = [vals[x] for x in (yc, py, ty, zc, pz, tz, tx, L, o11, o12, o21, o22)]
        with float64():
            tr = detector.detector_transforms(*pars)
        lab = ev(page, vals)
        t = tol(np.abs(lab).max())  # terms no larger than L
        agree(lab, detector.det_to_lab, vals[s], vals[f], *tr, **t)
        # back in pixels: the inverse of R P O S has condition p_z / p_y and scales lab lengths by 1 / p_y
        agree(np.array([vals[s], vals[f]]), detector.lab_to_det, *lab, *tr, **tol(np.abs(lab).max() / 74.0 * 75 / 74))
        tilts = (vals[tx], vals[ty], vals[tz])
        R = evaluate(rx(tx) * ry(ty) * rz(tz), vals)
        agree(R, detector.detector_rotation_matrix, *tilts, **tol(1.0))  # three rotations of entries <= 1
        steps = [ev(page.diff(x), vals) for x in (s, f)] + [ev(page.subs({s: 0, f: 0}), vals)]
        for i in range(3):
            agree(steps[i], lambda *a, i=i: detector.detector_basis_vectors_lab(*a)[i], *tr, **t)


def _rq(w: sp.Expr, v: sp.MatrixBase) -> sp.Matrix:
    """frm-quat's R(q)."""
    return (w**2 - v.dot(v)) * sp.eye(3) + 2 * v * v.T + 2 * w * skew(v)


def _rr(r: sp.MatrixBase) -> sp.Matrix:
    """frm-quat's R(r)."""
    K = skew(r)
    return sp.eye(3) + 2 / (1 + r.dot(r)) * (K + K * K)


def _hamilton(a: sp.MatrixBase, b: sp.MatrixBase) -> sp.Matrix:
    av, bv = sp.Matrix(a[1:]), sp.Matrix(b[1:])
    return sp.Matrix([a[0] * b[0] - av.dot(bv), *(a[0] * bv + b[0] * av + av.cross(bv))])


def test_quaternion():
    """frm-quat. (1) R(q) at q = (cos t/2, sin t/2 n) is Rodrigues' I + sin t [n]x + (1 - cos t) [n]x^2, the
    exponential (test_peak_shape.py::test_axis_angle). (2) R(r) at r = v / w is R(q) / |q|^2: the same rotation. (3)
    For any quaternions, R(ab) = R(a) R(b) (each side homogeneous of degree 2 in a and in b, so it holds for unit ones).
    (4) 2 a / (1 + tr R) recovers r; Shepperd's identities recover q."""
    t = sp.Symbol("t", real=True)
    a3 = vec("a")
    n = a3 / sp.sqrt(a3.dot(a3))
    K = skew(n)
    rod = sp.eye(3) + sp.sin(t) * K + (1 - sp.cos(t)) * K * K
    assert is_zero(_rq(sp.cos(t / 2), sp.sin(t / 2) * n) - rod)
    w = sp.Symbol("w", positive=True)
    v = vec("v")
    q2 = w**2 + v.dot(v)
    assert is_zero(_rr(v / w) - _rq(w, v) / q2)
    A, B = sp.Matrix(sp.symbols("a0:4", real=True)), sp.Matrix(sp.symbols("b0:4", real=True))
    ab = _hamilton(A, B)
    RA, RB, RAB = (_rq(q[0], sp.Matrix(q[1:])) for q in (A, B, ab))
    assert is_zero(RAB - RA * RB)  # homogeneous of degree 2 in each: the normalisations multiply
    r = vec("r")
    R = _rr(r)
    axial = sp.Matrix([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    assert is_zero(2 * axial / (1 + R.trace()) - r)
    # Shepperd's identities for a unit q, written homogeneously (R(q) / |q|^2)
    R = _rq(w, v) / q2
    assert is_zero((1 + R.trace()) * q2 - 4 * w**2)
    for i in range(3):
        assert is_zero((1 + 2 * R[i, i] - R.trace()) * q2 - 4 * v[i] ** 2)
    assert is_zero((R[2, 1] - R[1, 2]) * q2 - 4 * w * v[0])
    assert is_zero((R[1, 0] + R[0, 1]) * q2 - 4 * v[0] * v[1])


def test_quaternion_code():
    """quat_to_mat, rod_to_mat, quat_mul, mat_to_rod and mat_to_quat against frm-quat, at rational quaternions (each
    of Shepperd's four branches, and a half turn, w = 0)."""
    qs = [sp.Matrix(q) for q in ([3, 1, -2, 1], [1, 4, 1, -2], [1, -1, 5, 2], [1, 2, -1, 6], [0, 1, 2, 2])]
    qs = [q / sp.sqrt(q.dot(q)) for q in qs]
    qv = np.array([ev(q, {}) for q in qs])
    R = np.array([evaluate(_rq(q[0], sp.Matrix(q[1:])), {}) for q in qs])
    # entries are sums of a few products of components <= 1: 16 ulps
    agree(R, rotation.quat_to_mat, qv, **tol(1.0))
    rods = [sp.Matrix(q[1:]) / q[0] for q in qs[:4]]
    agree(np.array([evaluate(_rr(r), {}) for r in rods]), rotation.rod_to_mat, np.array([ev(r, {}) for r in rods]),
          **tol(1.0 + max(float(sp.N(r.norm(), 30)) for r in rods)))  # fmt: skip
    prods = [_hamilton(a, b) for a, b in zip(qs, qs[1:])]
    agree(np.array([ev(p, {}) for p in prods]), rotation.quat_mul, qv[:-1], qv[1:], **tol(4.0))
    # mat_to_rod: R's entries round once; the axial part and 1 + trace = 4 / (1 + |r|^2) each by a few ulps, so r
    # errs by (1 + |r|^2) times them, relative to |r| as well
    for r, Rv in zip(rods, R[:4]):
        rv, rn = ev(r, {}), float(sp.N(r.norm(), 30))
        agree(rv, rotation.mat_to_rod, Rv, **tol((1 + rn**2) * (1 + rn)))
    # mat_to_quat: Shepperd's best-conditioned root (its component >= 1/2) and quotients by it: a few ulps; w >= 0
    want = np.array([q * (1 if q[0] >= 0 else -1) for q in qv])
    agree(want, rotation.mat_to_quat, R, **tol(4.0))
