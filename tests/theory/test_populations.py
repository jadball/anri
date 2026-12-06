"""Proofs for docs/source/theory/populations.rst: the mean of a population, its spread as sig_rot, the grouping
radius, the disc mask, the reconstruction's filter and the directions a voxel is seen from."""

import numpy as np
import sympy as sp

from tests.gonio import nscope_frame
from tests.theory.common import (
    EPS,
    agree,
    cayley,
    evaluate,
    is_zero,
    rng,
    skew,
    tol,
    vec,
)


def _rz(a: sp.Expr) -> sp.Matrix:
    return sp.Matrix([[sp.cos(a), -sp.sin(a), 0], [sp.sin(a), sp.cos(a), 0], [0, 0, 1]])


def test_mean_of_coaxial_rotations():
    """pop-mean for rotations about one axis: sum w_i Rz(a_i) = Rz(phi) diag(rho, rho, W), with rho = |(C, S)|,
    C = sum w cos a, S = sum w sin a, W = sum w. The second factor is symmetric positive definite, so Rz(phi) is the
    polar factor of the sum: the closest rotation, phi = atan2(S, C)."""
    w = sp.symbols("w0:3", positive=True)
    a = sp.symbols("a0:3", real=True)
    C = sum(wi * sp.cos(ai) for wi, ai in zip(w, a))
    S = sum(wi * sp.sin(ai) for wi, ai in zip(w, a))
    rho = sp.sqrt(C**2 + S**2)
    M = sum((wi * _rz(ai) for wi, ai in zip(w, a)), sp.zeros(3, 3))
    polar = sp.Matrix([[C / rho, -S / rho, 0], [S / rho, C / rho, 0], [0, 0, 1]])  # Rz(atan2(S, C))
    assert is_zero(M - polar * sp.diag(rho, rho, sum(w)))


def test_mean_rotation_code():
    """anri's mean_rotation of rotations about z is Rz(atan2(S, C))."""
    from anri.maths.rotation import mean_rotation

    g = rng(6)
    av, wv = g.uniform(-0.3, 0.3, 3), g.uniform(0.2, 1.0, 3)
    a, w = sp.symbols("a0:3"), sp.symbols("w0:3")
    C = sum(wi * sp.cos(ai) for wi, ai in zip(w, a))
    S = sum(wi * sp.sin(ai) for wi, ai in zip(w, a))
    vals = {**dict(zip(a, av)), **dict(zip(w, wv))}
    want = evaluate(_rz(sp.atan2(S, C)), vals)
    U = np.array([np.asarray(evaluate(_rz(x), {}), float) for x in map(sp.Float, av)])
    # an SVD of a well-conditioned 3 x 3 sum (singular values rho, rho, W of similar size): backward stable, a few
    # tens of ulps in the entries, which are <= 1
    agree(want, mean_rotation, U, wv, rtol=0, atol=64 * EPS)


def test_mean_of_symmetric_pairs():
    """pop-mean for any rotation R and rotations V_j (Cayley, about any axes, by less than 90 degrees): the pairs
    R V_j and R V_j^T, weighted w_j each, sum to R P with P = sum w_j (V_j + V_j^T). V + V^T = 2 c I + 2 (1 - c) n n^T
    (c the cosine of V's angle, n its axis), whose eigenvalues 2c, 2c and 2 are positive: P is symmetric positive
    definite, so R is the sum's polar factor, its closest rotation."""
    k = vec("k")
    V = cayley(k)
    kk = k.dot(k)
    c = (1 - kk) / (1 + kk)  # cos(2 atan |k|)
    n = k / sp.sqrt(kk)
    assert is_zero(V + V.T - 2 * c * sp.eye(3) - 2 * (1 - c) * n * n.T)
    assert is_zero((V + V.T) * n - 2 * n)  # eigenvalue 2 along the axis; 2c across it (the identity above)


def test_mean_rotation_general_code():
    """anri's mean_rotation of symmetric pairs about three axes is R (test_mean_of_symmetric_pairs)."""
    from anri.maths.rotation import mean_rotation

    g = rng(13)
    R = cayley(sp.Matrix([sp.Rational(int(x), 10) for x in g.integers(-9, 9, 3)]))
    Vs = [cayley(sp.Matrix([sp.Rational(int(x), 20) for x in g.integers(-9, 9, 3)])) for _ in range(3)]
    w = [sp.Rational(int(x), 10) for x in g.integers(2, 10, 3)]
    U = np.array([evaluate(R * M, {}) for V in Vs for M in (V, V.T)])
    wv = np.repeat(np.array(w, float), 2)
    P = evaluate(sum((wi * (V + V.T) for wi, V in zip(w, Vs)), sp.zeros(3, 3)), {})
    sv = np.linalg.eigvalsh(P)
    # the sum rounds by a few ulps of |M|_F = |P|_F, the SVD is backward stable, and the polar factor moves by at most
    # 2 / (sigma_2 + sigma_3) times the change in the sum (Higham, Functions of Matrices, theorem 8.9)
    t = tol(2 * np.linalg.norm(P) / (sv[0] + sv[1]))
    agree(evaluate(R, {}), mean_rotation, U, wv, **t)


def test_rotation_angle_of_cayley():
    """The rotation cayley(k) turns by theta = 2 atan |k| about k: its trace is 1 + 2 cos(theta) and its axial part
    (R - R^T) / 2 is sin(theta) [k / |k|]x, which rotation_angle reads with atan2."""
    k = vec("k")
    R = cayley(k)
    kk = k.dot(k)
    cos_t, sin_t = (1 - kk) / (1 + kk), 2 * sp.sqrt(kk) / (1 + kk)
    assert is_zero(R.trace() - 1 - 2 * cos_t)
    assert is_zero((R - R.T) / 2 - sin_t * skew(k / sp.sqrt(kk)))


def test_rotation_angle_code():
    """rotation_angle against 2 atan |k|, from 1e-8 rad to near 180 degrees."""
    from anri.maths.rotation import rotation_angle

    d = rng(14).normal(size=3)
    d /= np.linalg.norm(d)
    ks = [sp.Matrix([sp.nsimplify(x) for x in d]) * sp.Rational(s) for s in ("1/200000000", "1/100", "1/2", "40")]
    R = np.array([evaluate(cayley(k), {}) for k in ks])
    want = np.array([float(sp.N(2 * sp.atan(sp.sqrt(k.dot(k))), 30)) for k in ks])
    # R's entries round once (<= 1); atan2 of (|axial|, (trace - 1) / 2), a unit pair, moves by at most the change in
    # either: a few ulps, absolute
    agree(want, rotation_angle, R, **tol(1.0))


def _cubic_ops() -> list:
    """The 24 rotations of the cube: signed permutation matrices of determinant 1, exactly."""
    import itertools

    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = sp.zeros(3, 3)
            for i, (j, sg) in enumerate(zip(perm, signs)):
                M[i, j] = sg
            if M.det() == 1:
                out.append(M)
    return out


def test_closest_equivalent_code():
    """closest_equivalent, disorientation and to_fundamental_zone against their definitions, with exact rotations and
    the cube's 24 rotations: the equivalent U S with the largest trace(U_ref^T U S) (the smallest angle,
    test_rotation_angle_of_cayley: trace = 1 + 2 cos), its angle, the least angle over S, and U's own least."""
    from anri.crystal.orientation import closest_equivalent, disorientation, to_fundamental_zone

    ops = _cubic_ops()
    opsv = np.array([evaluate(S, {}) for S in ops])
    g = rng(16)
    R = [cayley(sp.Matrix([sp.Rational(int(x), 7) for x in g.integers(-9, 9, 3)])) for _ in range(3)]
    Uref = cayley(sp.Matrix([sp.Rational(1, 9), sp.Rational(-1, 5), sp.Rational(2, 11)]))

    def angle(M: sp.Matrix) -> sp.Expr:  # atan2(|axial|, (trace - 1) / 2), test_rotation_angle_of_cayley
        ax = sp.Matrix([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) / 2
        return sp.atan2(sp.sqrt(ax.dot(ax)), (M.trace() - 1) / 2)

    want_U, want_a, want_dis, want_fz = [], [], [], []
    for U in R:
        tr = [(Uref.T * U * S).trace() for S in ops]
        best = U * ops[max(range(24), key=lambda k: tr[k])]
        want_U.append(evaluate(best, {}))
        want_a.append(float(sp.N(angle(Uref.T * best), 30)))
        want_dis.append(float(sp.N(sp.deg(min((angle(Uref.T * U * S) for S in ops), key=lambda e: sp.N(e))), 30)))
        fz = U * ops[max(range(24), key=lambda k: (U * ops[k]).trace())]
        want_fz.append(evaluate(fz, {}))
    Uv = np.array([evaluate(U, {}) for U in R])
    Urv = evaluate(Uref, {})
    # products of rotations (entries <= 1) and atan2 of a unit pair: a few ulps (as test_rotation_angle_code); the
    # disorientation in degrees, up to 63
    agree(np.array(want_U), lambda *z: closest_equivalent(*z)[0], np.broadcast_to(Urv, Uv.shape), Uv, opsv, **tol(3.0))
    agree(np.array(want_a), lambda *z: closest_equivalent(*z)[1], np.broadcast_to(Urv, Uv.shape), Uv, opsv, **tol(3.0))
    agree(np.array(want_dis), disorientation, np.broadcast_to(Urv, Uv.shape), Uv, opsv, **tol(3.0 * 180 / np.pi))
    agree(np.array(want_fz), to_fundamental_zone, Uv, opsv, **tol(3.0))


def test_isotropic_rms_angle():
    """A rotation vector with independent components of standard deviation sigma has E|delta|^2 = 3 sigma^2: the
    rms angle is sqrt(3) sigma, so sig_rot = spread / sqrt(3)."""
    from sympy.stats import E, Normal

    s = sp.symbols("sigma", positive=True)
    X = [Normal(f"x{i}", 0, s) for i in range(3)]
    assert is_zero(E(sum(x**2 for x in X)) - 3 * s**2)


def test_radius_quoted():
    """A plain fit of a 2.5 deg grid groups within 1.8 x 2.5 = 4.5 deg; a fit with levels (0.1 deg) within one bin."""
    from anri.index.populations import radius

    assert sp.Rational(18, 10) * sp.Rational(25, 10) == sp.Rational(9, 2)
    assert radius(2.5) == 4.5
    assert radius(0.1) == 1.0


def test_disc_fraction():
    """A voxel at r > r_disc is within r_disc of the axis's row, |r cos u| <= r_disc, over the fraction
    (pi - 2 arccos(r_disc / r)) / pi = (2 / pi) arcsin(r_disc / r) of a turn: cos u in [-x, x] for u in
    [arccos x, pi - arccos x] and its mirror."""
    x = sp.symbols("x", positive=True)
    frac = 2 * (sp.pi - 2 * sp.acos(x)) / (2 * sp.pi)
    assert is_zero((frac - 2 / sp.pi * sp.asin(x)).rewrite(sp.asin))


def test_disc_half_turn():
    """A voxel within the farther end b of the scan (r <= b, nearer end a < b) is in a scanned row,
    -a <= -r cos u <= b, whenever cos u <= 0: at least half a turn, and for every direction one of u, u + pi."""
    u = sp.symbols("u", real=True)
    assert is_zero(sp.cos(u + sp.pi) + sp.cos(u))


def test_disc_mask_code():
    """disc_mask: the voxels within r of the axis, r the distance from y0 to the nearer end of the scanned dty range,
    or to the farther end over a full turn with y0 inside the range (test_disc_half_turn), plus the pad; exactly, on
    recon_positions' grid."""
    from anri.geom.scan import recon_positions
    from anri.index.data import B_O
    from anri.index.mask import disc_mask

    for dty0, n_rows, y0, n_o, pad in ((-5.0, 11, 0.0, 0, 0.0), (-8.0, 11, 0.0, round(360 / B_O), 0.0),
                                       (-8.0, 11, 0.0, round(180 / B_O), 0.0), (-5.0, 11, 2.0, 0, 1.5),
                                       (-8.0, 11, 3.0, round(360 / B_O), 0.0)):  # fmt: skip
        scan = {"dty0": dty0, "ystep": 1.0, "n_rows": n_rows, "n_o": n_o, "b_o": B_O}
        lo, hi = dty0 - 0.5, dty0 - 0.5 + n_rows
        near, far = min(y0 - lo, hi - y0), max(y0 - lo, hi - y0)
        r = (far if n_o * B_O >= 360 and near >= 0 else near) + pad
        nr = 21
        pos = np.asarray(recon_positions(nr, 1.0))
        want = (np.hypot(pos[:, 0], pos[:, 1]) <= r).reshape(nr, nr)
        np.testing.assert_array_equal(disc_mask(scan, y0, nr, pad=pad), want)


def test_ramp_filter():
    """The Hamming-windowed ramp, |f| (0.54 + 0.46 cos 2 pi f), is the ramp |f| at low frequency and 0.08 |f| at
    Nyquist (f = 1/2): the window's value 0.54 - 0.46."""
    f = sp.symbols("f", real=True)
    H = sp.Abs(f) * (sp.Rational(54, 100) + sp.Rational(46, 100) * sp.cos(2 * sp.pi * f))
    assert H.subs(f, 0) == 0 and sp.limit(H / sp.Abs(f), f, 0) == 1
    assert H.subs(f, sp.Rational(1, 2)) == sp.Rational(8, 100) / 2


def test_ramp_filter_code():
    """ramp_filter: each projection continued to nf = 2^ceil(log2 2n) (extend), multiplied in the discrete Fourier
    domain by the Hamming-windowed ramp at frequencies k / nf (folded), and cut back to n; against the DFT written out
    as sums."""
    from anri.index.mask import extend, ramp_filter

    x = rng(37).normal(size=(2, 11))
    n = x.shape[1]
    nf = 2 ** int(np.ceil(np.log2(2 * n)))
    fr = np.array([k / nf if k < nf / 2 else (k - nf) / nf for k in range(nf)])
    H = np.abs(fr) * (0.54 + 0.46 * np.cos(2 * np.pi * fr))
    jj, kk = np.meshgrid(np.arange(nf), np.arange(nf), indexing="ij")
    W = np.exp(-2j * np.pi * jj * kk / nf)
    xp = extend(x, nf)  # itself checked by test_extend_code
    want = np.real((xp @ W) * H @ np.conj(W) / nf)[:, :n]
    # two transforms of nf terms each: nf ulps of sum |x| (the filter is at most 1/2), for the FFT and for the sums
    t = 2 * nf * EPS * np.abs(xp).sum(1).max()
    np.testing.assert_allclose(ramp_filter(x), want, rtol=0, atol=t)


def test_truncation_tail():
    """pop-truncation: the ramp's kernel -1/(2 pi^2 s^2) over a missing part m = a past the end R gives
    -a / (2 pi^2 (R - s)) at s < R; a missing part b (t - R) over a length L, 0 at the end, gives
    -b / (2 pi^2) [ln((R + L - s) / (R - s)) - L / (R + L - s)], only logarithmic as s -> R."""
    a, b, L, d = sp.symbols("a b L d", positive=True)  # d = R - s > 0
    R, s, t = sp.symbols("R s t", real=True)
    k = -1 / (2 * sp.pi**2)
    jump = k * sp.integrate(a / (t - s) ** 2, (t, R, sp.oo)).subs(s, R - d)
    assert is_zero(jump - (-a / (2 * sp.pi**2 * d)))
    slope = k * sp.integrate((b * (t - R) / (t - s) ** 2).subs(s, R - d), (t, R, R + L))
    assert is_zero(slope - k * b * (sp.log((L + d) / d) - L / (L + d)))
    assert sp.limit(slope / sp.log(d), d, 0, "+") == b / (2 * sp.pi**2)


def test_extend_code():
    """extend: the p = nf - n new rows, j = 1..p: x[n-1] w(j / (h + 1)) for j <= h = p // 2, then
    x[0] w((p + 1 - j) / (p - h + 1)), w(u) = (1 + cos pi u) / 2; written out row by row. The rows round the ends
    meet the projection's values: no jump."""
    from anri.index.mask import extend

    x = rng(41).normal(size=(3, 7))
    for nf in (16, 19):
        n, p = x.shape[1], nf - x.shape[1]
        h = p // 2
        want = np.zeros((3, nf))
        want[:, :n] = x
        for j in range(1, p + 1):
            u = j / (h + 1) if j <= h else (p + 1 - j) / (p - h + 1)
            want[:, n - 1 + j] = (x[:, -1] if j <= h else x[:, 0]) * 0.5 * (1 + np.cos(np.pi * u))
        np.testing.assert_allclose(extend(x, nf), want, rtol=0, atol=4 * EPS * np.abs(x).max())


def test_seen_code():
    """seen: with no tilt and the beam along x a voxel (x, y) is at dty = y0 - (x sin omega + y cos omega)
    (find_dty_for_beam_xy); it is in a scanned row when that lies within half a step beyond the first and last rows.
    The fraction of omega bins (half a turn), or of directions omega, omega + 180 with either in a row (full turn);
    exactly, with no voxel within 1e-4 of an end."""
    import jax.numpy as jnp

    from anri.index.mask import seen

    pos = np.stack(np.meshgrid(np.arange(-9, 10) * 1.0 + 0.3, np.arange(-9, 10) * 1.0 - 0.2), -1).reshape(-1, 2)
    pos = np.concatenate([pos, np.zeros((len(pos), 1))], 1)
    y0, dty0, ystep, n_k = 0.137, -5.0, 1.0, 11
    for n_o, full in ((90, False), (180, True)):
        om = -90.0 + (np.arange(n_o) + 0.5) * (360.0 if full else 180.0) / n_o
        a = np.radians(om)[:, None]
        dty = y0 - (pos[None, :, 0] * np.sin(a) + pos[None, :, 1] * np.cos(a))
        lo, hi = dty0 - 0.5 * ystep, dty0 + (n_k - 0.5) * ystep
        assert np.min(np.minimum(np.abs(dty - lo), np.abs(dty - hi))) > 1e-4
        inside = (dty >= lo) & (dty <= hi)
        if full:
            inside = inside[: n_o // 2] | inside[n_o // 2 :]
        got = seen(jnp.asarray(om), jnp.asarray(pos), nscope_frame(0.0, 0.0, y0), dty0, ystep, n_k, full)
        # the counts exactly (XLA may divide by multiplying with the reciprocal: the fraction is the count / k to an ulp)
        np.testing.assert_array_equal(np.round(np.asarray(got, float) * len(inside)), inside.sum(0))
