"""The rotation axis (y0) and the sample's drift, from the histogram: Friedel pairs over a full turn, else the edges.

:func:`measure` is the one way anri measures y0 (:ref:`theory_indexing`, "The rotation axis and the sample's drift"):
the pairs' mismatch on a grid (:func:`mismatch`), then the row-by-row fit below from its minimum, and the sample's edges
(:func:`from_edges`) as a check, or alone over half a turn.

Over a full turn every ray is measured twice: at dty and omega, and at 2 y0 - dty and omega + 180, where each
reflection's Friedel mate lights (ring, 180 - eta). Row k's twin is the mirrored row k'. Row k really sat at its
nominal dty plus ``ddty[k, omega]`` (:func:`anri.index.occupancy.system`), so with a trial y0 the pair's projection,
mirrored, is the row's shifted by

    m(k, omega) = ddty[k, omega] + ddty[k', omega + 180] + 2 (y0 - y0_true).

A drift of the sample against the rotation axis (it creeps on its pin, the stack above the rotation warms) moves
row k by ``ddty[k, omega] = s_k sin(omega) + c_k cos(omega)``, and the rows are measured in turn, so the drift is a
function of the row. The pairs give y0 (from the constant of m) and s_k - s_k', c_k - c_k': the part of the drift
that is odd about the time row y0 was measured. The even part (and a constant, which is a shift of the whole map) is
not seen by the pairs; a fit of the map sees it.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike


def _pair_shift(H4: jax.Array, k: jax.Array, kk: jax.Array, m0: jax.Array, o1: jax.Array, o2: jax.Array,
                je: jax.Array, use_e: jax.Array, om: jax.Array, ystep: float) -> tuple:  # fmt: skip
    """One Gauss-Newton step for one row: the change of m = a + b sin + c cos that best maps the pair on the row.

    ``kk`` is the mirrored row (fractional) at m = 0 and ``m0`` [n_pairs] the current m; returns the change, its
    normal matrix and the per-omega estimates (numerator, denominator) for an error bar.
    """
    n_k = H4.shape[3]
    x = kk - m0 / ystep  # where the pair is read: P(2 y0 - y - m)
    i0 = jnp.clip(jnp.floor(x).astype(jnp.int32), 1, n_k - 3)
    w = x - i0

    def at(i: jax.Array) -> jax.Array:  # the Friedel mates (180 - eta, omega + 180) in row i[omega]
        return H4[:, je[:, None], o2[None, :], i[None, :]]

    pm, p0, p1, p2 = at(i0 - 1), at(i0), at(i0 + 1), at(i0 + 2)
    Pv = (1 - w) * p0 + w * p1
    dP = ((1 - w) * (p1 - pm) + w * (p2 - p0)) / (2 * ystep)  # dP / d(its dty)
    A = H4[:, :, o1, k]  # [ring, eta, n_pairs]
    # A(y) = P(2 y0 - y - m - dm) ~ Pv - dm dP: least squares for dm, per omega
    e = use_e[None, :, None]
    num = jnp.sum(jnp.where(e, (Pv - A) * dP, 0.0), (0, 1))
    den = jnp.sum(jnp.where(e, dP * dP, 0.0), (0, 1))
    B = jnp.stack([jnp.ones_like(om), jnp.sin(om), jnp.cos(om)], 1)
    N = (B * den[:, None]).T @ B
    beta = jnp.linalg.solve(N + 1e-30 * jnp.eye(3), B.T @ num)
    sig = jnp.sum(jnp.where(e, A, 0.0))
    return beta, N, num, den, sig


def friedel_shifts(H: ArrayLike, n_rings: int, scan: dict, y0: float, etacut: float, n_iter: int = 5,
                   min_frac: float = 0.05, max_shift: float = 10.0) -> dict:  # fmt: skip
    """Fit, row by row, the shift m(omega) = a + b sin(omega) + c cos(omega) between each row and its Friedel pairs.

    Gauss-Newton: the pair is read again at the current shift each iteration, so shifts of a few rows are not
    underestimated as by one linearised step.

    Parameters
    ----------
    H, n_rings, scan
        The fit histogram ``H[ring, eta, omega, row]`` (1 x 1 deg) and its scan (:func:`anri.index.stages.load_histogram`);
        offsets already known (``scan["ddty"]``: fly and helical scans) are taken into account, so the shift is what
        remains
    y0
        Trial y0 (mirrors the rows)
    etacut
        Only eta bins with ``|sin(eta)|`` above this
    n_iter
        Gauss-Newton iterations
    min_frac
        Rows whose paired bins hold less than this x the brightest row's counts are left out (NaN): past the
        sample's edges there is nothing to pair
    max_shift
        Rows whose shift reaches this many dty steps at any omega are left out (NaN): not converged

    Returns
    -------
    dict
        "dty" [n_rows], "coef" [n_rows, 3] (a, b, c, in the units of dty; NaN where the row has no pair or too few
        counts), "err" [n_rows, 3] (from the scatter over omega), "mirror" [n_rows] (the paired row, fractional)
    """
    from .data import scan_bins

    b_e, b_o, n_e, n_o = scan_bins(scan)
    n_k = scan["n_rows"]
    half = round(180.0 / b_o)
    if n_o <= half:
        msg = f"the scan covers {n_o * b_o:.1f} deg: Friedel pairs need more than half a turn"
        raise ValueError(msg)
    if n_e % 2:
        msg = f"{n_e} eta bins: Friedel pairs need an even number"
        raise ValueError(msg)
    H4 = jnp.asarray(H).reshape(n_rings, n_e, n_o, n_k)
    eta = -180.0 + (np.arange(n_e) + 0.5) * b_e
    use_e = jnp.asarray(np.abs(np.sin(np.radians(eta))) > etacut)
    je = jnp.asarray((n_e // 2 - 1 - np.arange(n_e)) % n_e)  # 180 - eta
    o1 = np.arange(n_o - half)
    o2 = o1 + half
    om = jnp.asarray(np.radians(scan["om0"] + (o1 + 0.5) * b_o))
    dty = scan["dty0"] + np.arange(n_k) * scan["ystep"]
    mirror = (2 * y0 - dty - scan["dty0"]) / scan["ystep"]
    ok = (mirror >= 1) & (mirror <= n_k - 3) & (np.arange(n_k) >= 1) & (np.arange(n_k) <= n_k - 2)
    rows = np.flatnonzero(ok)
    ystep = float(scan["ystep"])
    o1j, o2j = jnp.asarray(o1), jnp.asarray(o2)
    Bm = jnp.stack([jnp.ones_like(om), jnp.sin(om), jnp.cos(om)], 1)
    known = jnp.zeros((n_k, n_o), H4.dtype) if scan.get("ddty") is None else jnp.asarray(scan["ddty"], H4.dtype)

    @jax.jit
    def run(H4: jax.Array, known: jax.Array, rows: jax.Array, kks: jax.Array) -> tuple:
        def one(args: tuple) -> tuple:
            k, kk = args
            i0 = jnp.clip(jnp.floor(kk).astype(jnp.int32), 0, n_k - 2)
            w = kk - i0  # offsets already known, of the row and of its pair (read between two rows, as the pair is)
            m_known = known[k, o1j] + (1 - w) * known[i0, o2j] + w * known[i0 + 1, o2j]
            coef = jnp.zeros(3, H4.dtype)
            for _ in range(n_iter):
                beta, N, num, den, sig = _pair_shift(H4, k, kk, m_known + Bm @ coef, o1j, o2j, je, use_e, om, ystep)
                coef = coef + beta
            # error bar: the scatter of the per-omega estimates about the fit, at the last step
            good = den > 0
            r = jnp.where(good, num / jnp.where(good, den, 1.0) - Bm @ beta, 0.0)
            s2 = jnp.sum(den * r**2) / jnp.maximum(jnp.sum(good) - 3, 1)
            err = jnp.sqrt(jnp.diag(jnp.linalg.inv(N + 1e-30 * jnp.eye(3))) * s2)
            return coef, err, sig

        return jax.lax.map(one, (rows, kks))

    coef, err, sig = jax.device_get(run(H4, known, jnp.asarray(rows), jnp.asarray(mirror[rows], H4.dtype)))
    out_c = np.full((n_k, 3), np.nan)
    out_e = np.full((n_k, 3), np.nan)
    sig = np.asarray(sig)
    keep = (sig >= min_frac * sig.max()) & (np.abs(coef[:, 0]) + np.hypot(coef[:, 1], coef[:, 2]) < max_shift * ystep)
    out_c[rows[keep]] = coef[keep]
    out_e[rows[keep]] = err[keep]
    return {"dty": dty, "coef": out_c, "err": out_e, "mirror": mirror}


def from_pairs(shifts: dict, y0: float, max_err: float = 0.5) -> dict:
    """Return the rotation axis and each row's drift (its part odd about row y0's time) from :func:`friedel_shifts`.

    Row k and its mirror k' measure the same pairs from both ends: their (b, c) should be opposite, and the two are
    averaged. Rows with no estimate, or one less certain than ``max_err`` (units of dty), hold their nearest
    neighbour's drift.

    Returns
    -------
    dict
        "y0" (y0 - a / 2, a's error-weighted median over the measured rows), "y0_err", "s" and "c" [n_rows] (``ddty = s sin(omega) + c
        cos(omega)``), "err" [n_rows] (each one's error), "measured" [n_rows] (False where held from a neighbour),
        "a" [n_rows] (each row's constant: it varies with the row if the stage drifts across the beam, or with a
        wrong mirror)
    """
    coef, err, mirror = shifts["coef"], shifts["err"], shifts["mirror"]
    n_k = len(coef)
    a = coef[:, 0]
    good = np.isfinite(a) & (err[:, 0] > 0)
    if not good.any():
        msg = "no row has a Friedel pair with enough counts: is the scan a full turn, and is y0 within it?"
        raise ValueError(msg)
    order = np.argsort(a[good])
    wa = (1.0 / err[good, 0] ** 2)[order]
    a_med = float(a[good][order][np.searchsorted(np.cumsum(wa), 0.5 * wa.sum())])  # weighted median
    y0_new = y0 - 0.5 * a_med
    mad = 1.4826 * float(np.median(np.abs(a[good] - a_med)))
    y0_err = 0.5 * mad / np.sqrt(good.sum())  # rows as independent: a lower bound

    def mirrored(v: np.ndarray) -> np.ndarray:  # v at the mirrored row, linearly between rows
        x = np.clip(mirror, 0, n_k - 1)
        i0 = np.clip(np.floor(x).astype(int), 0, n_k - 2)
        w = x - i0
        return (1 - w) * v[i0] + w * v[i0 + 1]

    # m's (b, c) = ddty(k) - ddty(k') (sin, cos parts); from row k' it is the opposite: average, then halve (odd)
    out = {}
    for i, name in ((1, "s"), (2, "c")):
        d_k, e_k = coef[:, i], err[:, i]
        d_m, e_m = -mirrored(d_k), mirrored(e_k)
        both = np.isfinite(d_k) & np.isfinite(d_m)
        wk, wm = 1 / np.maximum(e_k, 1e-12) ** 2, 1 / np.maximum(e_m, 1e-12) ** 2
        d = np.where(both, (wk * np.nan_to_num(d_k) + wm * np.nan_to_num(d_m)) / (wk + wm),
                     np.where(np.isfinite(d_k), d_k, d_m))  # fmt: skip
        e = np.where(both, 1 / np.sqrt(wk + wm), np.where(np.isfinite(d_k), e_k, e_m))
        out[name], out[name + "_err"] = 0.5 * d, 0.5 * e
    err_r = np.hypot(out["s_err"], out["c_err"])
    measured = np.isfinite(out["s"]) & np.isfinite(out["c"]) & (err_r <= max_err)
    if not measured.any():
        msg = f"no row's drift is measured better than {max_err:g}"
        raise ValueError(msg)
    idx = np.flatnonzero(measured)
    near = idx[np.clip(np.searchsorted(idx, np.arange(n_k)), 0, len(idx) - 1)]  # hold the nearest measured row
    left = idx[np.clip(np.searchsorted(idx, np.arange(n_k)) - 1, 0, len(idx) - 1)]
    near = np.where(np.abs(left - np.arange(n_k)) < np.abs(near - np.arange(n_k)), left, near)
    s, c = out["s"][near], out["c"][near]
    return {"y0": float(y0_new), "y0_err": float(y0_err), "s": s, "c": c, "err": np.where(measured, err_r, np.nan),
            "measured": measured, "a": a}  # fmt: skip


def roughness(s: np.ndarray, c: np.ndarray, err: np.ndarray, measured: np.ndarray, gap: int = 3,
              n_sigma: float = 5.0) -> dict:  # fmt: skip
    """Check that a drift is sensible: that it changes from row to row only by its noise, and where it jumps.

    A drift is slow: between neighbouring measured rows it should change by about its noise, so the ratio of the rms
    change to the noise is ~1 for a drift smooth on the scale of a row. A sudden change (a slip, or a bad row) is a
    jump: the drift ``gap`` rows on differs by more than ``n_sigma`` times the noise. Not between neighbours: the
    Friedel pairs are read between two rows, which spreads a slip over about two rows.

    Returns
    -------
    dict
        "ratio" (rms row-to-row change / that of the noise), "jumps" (row indices, the later of each pair; a jump
        shows on up to ``gap`` + 1 consecutive rows), "max_jump" (the largest change over ``gap`` rows, units of dty),
        "total" (the drift's range over the measured rows, 2nd to 98th percentile: noisy rows at the sample's edges
        do not inflate it)
    """
    idx = np.flatnonzero(measured)
    if len(idx) <= gap:
        return {"ratio": float("nan"), "jumps": np.zeros(0, int), "max_jump": float("nan"), "total": float("nan")}
    v = np.stack([s[idx], c[idx]], 1)
    e = err[idx]
    step = np.hypot(*np.diff(v, axis=0).T)
    noise = np.sqrt(e[1:] ** 2 + e[:-1] ** 2)
    jump = np.hypot(*(v[gap:] - v[:-gap]).T)
    noise_g = np.sqrt(e[gap:] ** 2 + e[:-gap] ** 2)
    total = float(np.hypot(*(np.percentile(v, 98, axis=0) - np.percentile(v, 2, axis=0))))
    return {"ratio": float(np.sqrt(np.mean(step**2) / np.mean(noise**2))),
            "jumps": idx[gap:][jump > n_sigma * noise_g], "max_jump": float(jump.max()), "total": total}  # fmt: skip


def smooth(v: np.ndarray, err: np.ndarray, measured: np.ndarray, window: int) -> np.ndarray:
    """Smooth a drift: its running mean over ``window`` rows, each measured row weighted by 1 / err^2.

    The fit takes each row's offset from the row nearest each voxel (:func:`anri.index.occupancy.system`), which is
    exact only for offsets that change little from one row to the next: a row whose offset differs from its
    neighbours' by d (in rows) changes its sensitivity by ~d. A drift's per-row noise must be averaged away first.
    """
    w = np.where(measured & np.isfinite(v), 1.0 / np.maximum(err, 1e-12) ** 2, 0.0)
    k = np.ones(window)
    num = np.convolve(np.where(w > 0, v, 0.0) * w, k, "same")
    den = np.convolve(w, k, "same")
    out = np.where(den > 0, num / np.maximum(den, 1e-300), np.nan)
    idx = np.flatnonzero(np.isfinite(out))
    return out[idx[np.clip(np.searchsorted(idx, np.arange(len(v))), 0, len(idx) - 1)]] if len(idx) else out


def mismatch(H: ArrayLike, n_rings: int, scan: dict, etacut: float, min_rows: int | None = None) -> dict:
    """Return the Friedel pairs' mismatch D at every y0 of the half-step grid (:eq:`idx-y0-mismatch`).

    At y0 = dty0 + j ystep / 2 row k's mirror is row j - k exactly: no interpolation, and no start. One jitted kernel,
    mapped over j (:func:`jax.lax.map`). Offsets already known (``scan["ddty"]``) are not taken into account: they
    move a pair by less than the minimum's width, which the fine fit (:func:`friedel_shifts`) then follows.

    Parameters
    ----------
    H, n_rings, scan, etacut
        As :func:`friedel_shifts`
    min_rows
        y0s whose rows with a mirror are fewer than this are left out (NaN); default a quarter of the rows

    Returns
    -------
    dict
        "y0" [2 n_rows - 1] the grid, "D" (NaN where left out), "rows" (the rows with a mirror at each)
    """
    from .data import scan_bins

    b_e, b_o, n_e, n_o = scan_bins(scan)
    n_k = scan["n_rows"]
    half = round(180.0 / b_o)
    if n_o <= half:
        msg = f"the scan covers {n_o * b_o:.1f} deg: Friedel pairs need more than half a turn"
        raise ValueError(msg)
    if n_e % 2:
        msg = f"{n_e} eta bins: Friedel pairs need an even number"
        raise ValueError(msg)
    eta = -180.0 + (np.arange(n_e) + 0.5) * b_e
    use = np.flatnonzero(np.abs(np.sin(np.radians(eta))) > etacut)
    mate = (n_e // 2 - 1 - use) % n_e  # 180 - eta
    o1 = np.arange(n_o - half)
    H4 = jnp.asarray(H).reshape(n_rings, n_e, n_o, n_k)
    A = H4[:, use][:, :, o1]  # [ring, eta, omega, row]
    P = H4[:, mate][:, :, o1 + half]  # their Friedel mates, the row not yet mirrored
    js = np.arange(2 * n_k - 1)
    rows = np.minimum(js, 2 * (n_k - 1) - js) + 1

    @jax.jit
    def run(A: jax.Array, P: jax.Array, js: jax.Array) -> tuple:
        k = jnp.arange(n_k)

        def one(j: jax.Array) -> tuple:
            km = j - k
            ok = (km >= 0) & (km < n_k)
            Pm = P[..., jnp.clip(km, 0, n_k - 1)]
            num = jnp.sum(jnp.where(ok, (A - Pm) ** 2, 0.0))
            den = jnp.sum(jnp.where(ok, A**2 + Pm**2, 0.0))
            return num, den

        return jax.lax.map(one, js)

    num, den = (np.asarray(v, np.float64) for v in jax.device_get(run(A, P, jnp.asarray(js, jnp.int32))))
    keep = (rows >= (max(n_k // 4, 2) if min_rows is None else min_rows)) & (den > 0)
    D = np.where(keep, num / np.where(den > 0, den, 1.0), np.nan)
    return {"y0": scan["dty0"] + js * scan["ystep"] / 2, "D": D, "rows": rows}


def from_edges(H: ArrayLike, n_rings: int, scan: dict, frac: float = 0.05) -> dict:
    """Fit y0 to the middle of the sample's projection, between its edges, at every omega.

    A point fixed in the sample traces y0 + b sin(omega) + c cos(omega) in the sinogram, and so does the middle between
    the first and last rows above frac x the projection's maximum (interpolated between rows). It needs the whole
    sample within the scan, not a full turn (:ref:`theory_indexing`, "The rotation axis and the sample's drift").

    Returns
    -------
    dict
        "sinogram" [n_o, n_rows] (all rings and eta), "omega", "dty", "middle" [n_o] (NaN where the projection is
        below 5% of the brightest), "y0", "fit" [n_o] (the fitted curve) and "edge" (the brighter end row's intensity /
        the brightest row's; above ~0.1 the sample may reach past the scan)
    """
    from .data import scan_bins

    _, b_o, n_e, n_o = scan_bins(scan)
    nk, step = scan["n_rows"], scan["ystep"]
    sino = np.asarray(H).reshape(n_rings, n_e, n_o, nk).sum((0, 1))  # [omega, row]
    dty_c = scan["dty0"] + np.arange(nk) * step
    om_c = scan["om0"] + (np.arange(n_o) + 0.5) * b_o
    w = sino.sum(1)
    good = w > 0.05 * w.max()

    def middle(p: np.ndarray) -> float:
        thr = frac * p.max()
        k = np.flatnonzero(p > thr)
        i0, i1 = k[0], k[-1]
        lo = dty_c[i0] - step * (p[i0] - thr) / max(p[i0] - (p[i0 - 1] if i0 > 0 else 0.0), 1e-30)
        hi = dty_c[i1] + step * (p[i1] - thr) / max(p[i1] - (p[i1 + 1] if i1 < nk - 1 else 0.0), 1e-30)
        return 0.5 * (lo + hi)

    mids = np.array([middle(p) if g else np.nan for p, g in zip(sino, good)])
    B = np.stack([np.ones(len(om_c)), np.sin(np.radians(om_c)), np.cos(np.radians(om_c))], 1)
    coef = np.linalg.lstsq(B[good], mids[good], rcond=None)[0]
    row = sino.sum(0)
    return {"sinogram": sino, "omega": om_c, "dty": dty_c, "middle": mids, "y0": float(coef[0]), "fit": B @ coef,
            "edge": float(max(row[0], row[-1]) / row.max())}  # fmt: skip


def measure(H: ArrayLike, n_rings: int, scan: dict, etacut: float, window: int = 31, n_sigma: float = 5.0) -> dict:
    """Measure y0 and, over a full turn, the drift: the one way anri measures the rotation axis.

    (:ref:`theory_indexing`, "The rotation axis and the sample's drift".) Over a full turn: the pairs' mismatch on the
    half-step grid (:func:`mismatch`), then the row-by-row fit from its minimum (:func:`friedel_shifts`,
    :func:`from_pairs`), its drift checked (:func:`roughness`) and smoothed over ``window`` rows for the fit
    (:func:`smooth`: per-row values are too noisy to apply as they are). Over less: the sample's edges
    (:func:`from_edges`), which are always given as a check.

    Returns
    -------
    dict
        "y0", "y0_err" (None from the edges), "source" ("pairs" or "edges"), "edges" (:func:`from_edges`'s),
        "warnings" (list of str), "dty" [n_rows] the rows' nominal dty; over a full turn also "mismatch"
        (:func:`mismatch`'s), "y0_start" (its minimum), "shifts" (:func:`friedel_shifts`'s), :func:`from_pairs`'s keys
        with "s" and "c" smoothed ("s_row", "c_row": each row's own), "window" and "roughness"
    """
    from .data import scan_bins

    _, b_o, _, n_o = scan_bins(scan)
    edges = from_edges(H, n_rings, scan)
    dty = scan["dty0"] + np.arange(scan["n_rows"]) * scan["ystep"]
    warn = []
    if edges["edge"] > 0.1:
        warn.append(f"the end rows hold {edges['edge'] * 100:.0f}% of the brightest: the sample may reach past the "
                    "scan, and its edges' y0 is not to be trusted")  # fmt: skip
    if n_o * b_o < 360.0 - 1e-6:
        return {"y0": edges["y0"], "y0_err": None, "source": "edges", "edges": edges, "warnings": warn, "dty": dty}
    mis = mismatch(H, n_rings, scan, etacut)
    D = mis["D"]
    ok = np.flatnonzero(np.isfinite(D))
    best = int(ok[np.argmin(D[ok])])
    start = float(mis["y0"][best])
    if best in (ok[0], ok[-1]):
        warn.append(f"the pairs' mismatch is least at the end of its range (y0 {start:.5g}): y0 may be beyond it")
    if D[best] > 0.5 * float(np.median(D[ok])):
        warn.append(f"the pairs' mismatch has a shallow minimum ({D[best]:.3g} against a median of "
                    f"{np.median(D[ok]):.3g}): the pairs barely agree anywhere")  # fmt: skip
    shifts = friedel_shifts(H, n_rings, scan, start, etacut)
    p = from_pairs(shifts, start)
    if edges["edge"] <= 0.1 and abs(p["y0"] - edges["y0"]) > scan["ystep"]:
        warn.append(f"the pairs' y0 {p['y0']:.5g} and the edges' {edges['y0']:.5g} differ by more than a row step")
    rough = roughness(p["s"], p["c"], p["err"], p["measured"], n_sigma=n_sigma)
    s_sm, c_sm = (smooth(p[k], p["err"], p["measured"], window) for k in ("s", "c"))
    return {**p, "s": s_sm, "c": c_sm, "s_row": p["s"], "c_row": p["c"], "window": int(window), "source": "pairs",
            "edges": edges, "warnings": warn, "mismatch": mis, "y0_start": start, "shifts": shifts, "dty": dty,
            "roughness": rough}  # fmt: skip


def resolve(y0: float | str | None, given: float | None, measure: Callable[[], dict] | None) -> tuple:
    """Return a stage's y0 by anri's rule: the number given, else the parameter file's, else measured.

    (:ref:`theory_indexing`, "The rotation axis and the sample's drift".) ``y0`` is a stage's option (a number,
    "measure", or None), ``given`` minus the parameter file's offset on ``dty`` (None without one), and ``measure``
    measures it (:func:`measure`; None where the stage has no histogram to measure from). The DataSet's is never read.

    Returns
    -------
    tuple
        (y0, source, measured): source "given", "parameter file" or "measured"; measured :func:`measure`'s result
        (None unless measured)
    """
    if isinstance(y0, str) and y0 != "measure":
        msg = f'y0 is a number, "measure" or None, not {y0!r}'
        raise ValueError(msg)
    if y0 is not None and y0 != "measure":
        return float(y0), "given", None
    if y0 is None and given is not None:
        return float(given), "parameter file", None
    if measure is None:
        msg = ("no y0: give it, or an offset on dty in the parameter file (python -m anri.calib params writes the index "
               "fit's measured y0 into the block)")  # fmt: skip
        raise ValueError(msg)
    m = measure()
    return float(m["y0"]), "measured", m


def offsets(s: np.ndarray, c: np.ndarray, scan: dict) -> np.ndarray:
    """Each (row, omega bin)'s dty offset from a drift: ``s sin(omega) + c cos(omega)``, [n_rows, n_o] (as ``ddty``)."""
    from .data import scan_bins

    _, b_o, _, n_o = scan_bins(scan)
    om = np.radians(scan["om0"] + (np.arange(n_o) + 0.5) * b_o)
    return s[:, None] * np.sin(om)[None] + c[:, None] * np.cos(om)[None]
