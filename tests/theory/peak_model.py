"""A crystal's peaks in a single rotation, at 40 digits: the model behind the rank proofs of calibration.rst
(cal-rot-determines) and detector.rst (det-pencil-determines).

A peak's residual is cal-rot-model's, written the other way round: from its pixel and omega, the ray from its source to
the pixel (frm-det) gives k_out, and s UBI Q(a)^T R_z(omega)^T W^T (k_out - k_in) its Miller indices (dif-laue), W the
stages below omega. Where the
data (sc, fc, omega) are the model's, F(data, params) = h, and by the implicit function theorem the data's Jacobian in
the parameters is -(dF/d data)^-1 dF/d params, a 3 x 3 inverse per peak: the two have the same rank. Derivatives are
complex steps, Im F(x + iH) / H with H = 1e-30, whose error O(H^2) is below the working precision.
"""

from __future__ import annotations

import random
from collections.abc import Callable

import mpmath as mp

DPS = 40
H = mp.mpf(10) ** -30
P = 50  # the pixel, um
GEOMETRY = ("L", "yc", "zc", "tx", "ty", "tz", "lam", "s")
# a diamond-cubic crystal's reflections (Si), |h|^2 <= 24
HKL = [(h, k, l) for h in range(-4, 5) for k in range(-4, 5) for l in range(-4, 5)
       if h % 2 == k % 2 == l % 2 and (h + k + l) % 4 != 2 and 0 < h * h + k * k + l * l <= 24]  # fmt: skip
# the geometry (um, pixels, radians, angstrom), the beam along x (by, bz its direction's tilts), its source on the
# axis (xs: along the beam), and the offsets (radians) of three rotations below omega, as an instrument's stack from
# the floor up (frm-reduce): ly, lz (um) translations along y and z, then wy about y (the wedge), wx about x (the
# beam), wz about z (omega's own axis)
BASE = {"L": 200000, "yc": 1024, "zc": 1000, "tx": "0.01", "ty": "-0.02", "tz": "0.0142857", "lam": "0.2", "s": 1,
        "by": 0, "bz": 0, "xs": 0, "ly": 0, "lz": 0, "wy": 0, "wx": 0, "wz": 0}  # fmt: skip


def _rot(axis: int, t: object) -> mp.matrix:
    c, s = mp.cos(t), mp.sin(t)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = mp.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def rod(r: list) -> mp.matrix:
    """A Rodrigues vector's rotation (anri.maths.rotation.rod_to_mat)."""
    r = mp.matrix(r)
    rr = r[0] ** 2 + r[1] ** 2 + r[2] ** 2
    K = mp.matrix([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
    return mp.eye(3) + 2 / (1 + rr) * (K + r * r.T - rr * mp.eye(3))


def residual(q: dict, d: tuple, ubi: mp.matrix) -> mp.matrix:
    """The peak's Miller indices from its data d = (sc, fc, omega) and the parameters q."""
    sc, fc, w = d
    v = mp.matrix([q["L"], 0, 0]) + _rot(0, q["tx"]) * _rot(1, q["ty"]) * _rot(2, q["tz"]) * mp.matrix(
        [0, P * (fc - q["yc"]), P * (sc - q["zc"])])  # frm-det, o = identity  # fmt: skip
    n = mp.matrix([1, q["by"], q["bz"]]) / mp.sqrt(1 + q["by"] ** 2 + q["bz"] ** 2)
    W = _rot(1, q["wy"]) * _rot(0, q["wx"]) * _rot(2, q["wz"])  # the stages below omega (frm-reduce's L)
    o = mp.matrix([0, q["ly"], q["lz"]]) + W * _rot(2, w) * mp.matrix(q["t"]) + q["xs"] * n
    e = v - o
    k = e / (q["lam"] * mp.sqrt(e[0] ** 2 + e[1] ** 2 + e[2] ** 2)) - n / q["lam"]
    return q["s"] * ubi * rod(q["a"]).T * _rot(2, w).T * W.T * k


def cstep(f: Callable, x0: object) -> mp.matrix:
    """df/dx at the real x0, by the complex step."""
    y = f(mp.mpc(x0, H))
    return mp.matrix([mp.im(y[i]) / H for i in range(len(y))])


def start(seed: int, t: list) -> tuple:
    """A crystal (UBI of Si, a random orientation) at the source t (sample frame), and its parameters."""
    r = random.Random(seed)
    ubi = mp.mpf("5.43") * rod([mp.mpf(r.randint(-40, 40)) / 100 for _ in range(3)]).T
    q = {**{k: mp.mpf(v) for k, v in BASE.items()}, "a": [mp.mpf(0)] * 3, "t": [mp.mpf(x) for x in t]}
    return ubi, q, r


def peaks(q: dict, ubi: mp.matrix, r: random.Random, n: int) -> list:
    """n of the crystal's peaks on a 2048 x 2048 detector (both branches, beam along x), chosen at random."""
    gs = mp.inverse(q["s"] * ubi * rod(q["a"]).T)
    R = _rot(0, q["tx"]) * _rot(1, q["ty"]) * _rot(2, q["tz"])
    out = []
    for h in HKL:
        g = gs * mp.matrix(h)
        A, B, C = g[0], g[1], -q["lam"] * (g[0] ** 2 + g[1] ** 2 + g[2] ** 2) / 2  # dif-ewald: (R_z(w) g)_x = C
        rho = mp.sqrt(A * A + B * B)
        if abs(C) > rho:
            continue
        for sgn in (1, -1):
            w = mp.atan2(-B, A) + sgn * mp.acos(C / rho)
            kout = _rot(2, w) * g + mp.matrix([1 / q["lam"], 0, 0])
            o = _rot(2, w) * mp.matrix(q["t"])
            M = mp.matrix(3, 3)
            for i in range(3):
                M[i, 0], M[i, 1], M[i, 2] = kout[i], -R[i, 1], -R[i, 2]
            mu, yp, zp = mp.lu_solve(M, mp.matrix([q["L"] - o[0], -o[1], -o[2]]))
            sc, fc = zp / P + q["zc"], yp / P + q["yc"]
            if mu > 0 and 0 < sc < 2048 and 0 < fc < 2048:
                out.append((sc, fc, w))
    r.shuffle(out)
    return out[:n]


def jacobian(q: dict, d: tuple, ubi: mp.matrix, names: list) -> mp.matrix:
    """dF/dq [3, len(names)] of one peak; a name is a key of q, or ("a" or "t", i)."""
    cols = []
    for nm in names:

        def f(x: object, nm: object = nm) -> mp.matrix:
            qq: dict = {**q, "a": list(q["a"]), "t": list(q["t"])}
            if isinstance(nm, tuple):
                qq[nm[0]][nm[1]] = x
            else:
                qq[nm] = x
            return residual(qq, d, ubi)

        cols.append(cstep(f, q[nm[0]][nm[1]] if isinstance(nm, tuple) else q[nm]))
    return mp.matrix([[c[i] for c in cols] for i in range(3)])


def singular(J: mp.matrix) -> list:
    """J's singular values, each column scaled to unit norm first (the rank is unchanged), increasing."""
    Js = J.copy()
    for j in range(J.cols):
        n = mp.sqrt(sum(J[i, j] ** 2 for i in range(J.rows)))
        for i in range(J.rows):
            Js[i, j] = J[i, j] / n
    return sorted(mp.svd_r(Js, compute_uv=False))
