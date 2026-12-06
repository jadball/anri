"""The numbers behind each choice of the indexer's options, for notebooks, workflow widgets or logs.

Pure functions of a dataset (:func:`anri.index.stages.open_dataset`) or of the stages' outputs; they draw nothing. The plots
of :mod:`anri.index.plots` draw them, and return functions that redraw for other values of an option.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from .data import pixel_cake, reachable_eta, ring_table, ring_widths, sample_groups, scan_bins
from .search import GRID_STEPS, grid_chance, prune


def ring_profile_cake(dset: dict, n_rings: int = 10, step: float = 0.002, n_eta: int = 180,
                      merge: float = 1e-4) -> dict:  # fmt: skip
    """Measure the 2theta profile and the (2theta, eta) cake on the scans the histogram stage measures ring widths on.

    Parameters
    ----------
    dset
        From :func:`anri.index.stages.open_dataset`: its phase, whose CIF gives the structure factors listed (none:
        ``|F|^2 = 1``)
    n_rings
        Rings shown (the first ones), to choose those used from
    step
        2theta bin width (degrees), as :func:`anri.index.data.ring_profile`
    n_eta
        eta bins over 360 degrees
    merge
        Reflections within this in d* (1 / angstrom) are one ring, as the histogram stage's ``ring_merge``

    Returns
    -------
    dict
        "rings" (:func:`anri.index.data.ring_table` of n_rings), "tth" [n_t] bin centres, "profile" [n_t], "cake" [n_t,
        n_eta], "lo", "step", "hkl", "multiplicity", "F2" (per ring: a representative hkl, the number of reflections,
        their mean ``|F|^2``), "gap" (to the next ring) and "n_scans"
    """
    structure = dset["phases"][dset["phase"]]["structure"]
    rings = ring_table(dset["lattice"], dset["space_group"], dset["geo"]["wavelength"], n_rings, structure, merge)
    lo = float(rings["tth"][0]) - 0.5
    n_t = int(np.ceil((float(rings["tth"][-1]) + 0.5 - lo) / step))
    scans = sample_groups(dset["groups"])
    C = pixel_cake(dset["stream"](scans), dset["geom"], lo, step, n_t, dset["chunk"], n_eta)
    ring_of_h = rings["ring_j"][::2]
    n = len(rings["tth"])
    hkl = [tuple(int(v) for v in sorted(np.abs(rings["hkls"][ring_of_h == r][0]), reverse=True)) for r in range(n)]
    return {"rings": rings, "tth": lo + (np.arange(n_t) + 0.5) * step, "profile": C.sum(1), "cake": C, "lo": lo,
            "step": step, "hkl": hkl, "multiplicity": [int(np.sum(ring_of_h == r)) for r in range(n)],
            "F2": [float(rings["F2"][ring_of_h == r].mean()) for r in range(n)], "gap": np.diff(rings["tth"]),
            "n_scans": len(scans)}  # fmt: skip


def ring_windows(cake: dict, rings: int | list[int], tth_tol: float | None = None) -> dict:
    """Return the 2theta windows of the rings used, as the histogram stage sets them.

    As in the stage, each ring's width is measured between its true neighbours (every ring up to the last one used,
    :func:`anri.index.data.ring_widths`), so a window does not reach into a ring that is not used.

    Parameters
    ----------
    cake
        From :func:`ring_profile_cake`, showing at least the rings used
    rings
        Number of rings used (the first ones), or a list of ring indices (0 for the lowest 2theta), as the histogram
        stage's ``rings``
    tth_tol
        Tolerance (degrees), or None: measured per ring, ``|offset| + half-width``

    Returns
    -------
    dict
        "index" (of each ring used), "offset", "half_width", "tolerance", "counts" (in each window), "overlap" (the
        window meets a neighbour's, used or not, measured the same way) and "fraction" (of the intensity up to the
        last ring used that falls in a window); all per ring used
    """
    index = np.arange(rings) if isinstance(rings, (int, np.integer)) else np.unique(np.asarray(list(rings), int))
    tth_all, prof, x = cake["rings"]["tth"], cake["profile"], cake["tth"]
    if len(index) == 0 or index[0] < 0 or index[-1] >= len(tth_all):
        msg = f"rings {rings}: indices from 0 to {len(tth_all) - 1} (the rings the cake shows)"
        raise ValueError(msg)
    off, hw = ring_widths(prof, cake["lo"], cake["step"], tth_all[: index[-1] + 1])
    off_n, hw_n = ring_widths(prof, cake["lo"], cake["step"], tth_all)  # every ring shown, for the neighbours
    tol_n = np.abs(off_n) + hw_n if tth_tol is None else np.full(len(tth_all), tth_tol)
    off, hw = off[index], hw[index]
    tol = np.abs(off) + hw if tth_tol is None else np.full(len(index), tth_tol)
    inside = np.zeros(len(x), bool)
    counts = []
    for t, w in zip(tth_all[index], tol):
        win = np.abs(x - t) < w
        inside |= win
        counts.append(float(prof[win].sum()))
    gap = cake["gap"]
    overlap = [bool((r > 0 and w + tol_n[r - 1] > gap[r - 1]) or (r < len(gap) and w + tol_n[r + 1] > gap[r]))
               for r, w in zip(index, tol)]  # fmt: skip
    used = x < tth_all[index[-1]] + 0.5
    return {"index": index, "offset": off, "half_width": hw, "tolerance": tol, "counts": counts, "overlap": overlap,
            "fraction": float(prof[inside].sum() / max(prof[used].sum(), 1e-30))}  # fmt: skip


def _h4(H: np.ndarray, n_rings: int, scan: dict) -> np.ndarray:
    """Return the fit histogram as [ring, eta, omega, row] on the host."""
    _, _, n_e, n_o = scan_bins(scan)
    return np.asarray(H).reshape(n_rings, n_e, n_o, scan["n_rows"])


def _centres(scan: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the dty row centres and the omega bin centres of the fit histogram."""
    dty_c = scan["dty0"] + np.arange(scan["n_rows"]) * scan["ystep"]
    _, b_o, _, n_o = scan_bins(scan)
    om_c = scan["om0"] + (np.arange(n_o) + 0.5) * b_o
    return dty_c, om_c


def row_profile(H: np.ndarray, n_rings: int, scan: dict) -> dict:
    """Return the intensity per dty row and per omega bin, and each row against the mean of its neighbours.

    Steps from row to row mean the flux changed between the rows' scans (normalise with a monitor); a slow drift along
    omega is beam decay; sharp spikes are single strong spots.

    Returns
    -------
    dict
        "dty" [n_rows] row centres, "row" [n_rows] intensity, "omega" [n_o] bin centres, "per_omega" [n_o],
        "jump" [n_rows] row / mean of its neighbours (NaN at the ends and in rows below 5% of the brightest)
    """
    H4 = _h4(H, n_rings, scan)
    row, om = H4.sum((0, 1, 2)), H4.sum((0, 1, 3))
    nb = np.convolve(row, [0.5, 0.0, 0.5], "same")
    lit = row > 0.05 * row.max()
    lit[[0, -1]] = False
    dty_c, om_c = _centres(scan)
    return {"dty": dty_c, "row": row, "omega": om_c, "per_omega": om,
            "jump": np.where(lit, row / np.maximum(nb, 1e-30), np.nan)}  # fmt: skip


def y0_from_edges(H: np.ndarray, n_rings: int, scan: dict, frac: float = 0.05) -> dict:
    """Fit y0 to the middle of the sample's projection, between its edges, at every omega.

    A point fixed in the sample traces y0 + b sin(omega) + c cos(omega) in the sinogram. The middle between the first
    and last rows above frac x the projection's maximum (interpolated between rows) is much steadier than the
    intensity-weighted mean dty, which jumps as grains light up and go dark. Both need the whole sample within the
    scan.

    Returns
    -------
    dict
        "sinogram" [n_o, n_rows] (all rings and eta), "omega", "dty", "middle" and "mean" [n_o] (NaN where the
        projection is below 5% of the brightest), "y0" (from the middles), "y0_mean" (from the means), "fit" [n_o]
        (the fitted curve) and "edge" (the brighter end row's intensity / the brightest row's; above ~0.1 the sample
        may extend past the scan)
    """
    sino = _h4(H, n_rings, scan).sum((0, 1))  # [omega, row]
    dty_c, om_c = _centres(scan)
    w = sino.sum(1)
    good = w > 0.05 * w.max()
    step, nk = scan["ystep"], scan["n_rows"]

    def middle(p: np.ndarray) -> float:
        thr = frac * p.max()
        k = np.flatnonzero(p > thr)
        i0, i1 = k[0], k[-1]
        lo = dty_c[i0] - step * (p[i0] - thr) / max(p[i0] - (p[i0 - 1] if i0 > 0 else 0.0), 1e-30)
        hi = dty_c[i1] + step * (p[i1] - thr) / max(p[i1] - (p[i1 + 1] if i1 < nk - 1 else 0.0), 1e-30)
        return 0.5 * (lo + hi)

    mids = np.array([middle(p) if g else np.nan for p, g in zip(sino, good)])
    mean = np.where(good, sino @ dty_c / np.maximum(w, 1e-30), np.nan)
    A = np.stack([np.ones(len(om_c)), np.sin(np.radians(om_c)), np.cos(np.radians(om_c))], 1)
    coef = np.linalg.lstsq(A[good], mids[good], rcond=None)[0]
    coef_mean = np.linalg.lstsq(A[good], mean[good], rcond=None)[0]
    row = sino.sum(0)
    return {"sinogram": sino, "omega": om_c, "dty": dty_c, "middle": mids, "mean": mean, "y0": float(coef[0]),
            "y0_mean": float(coef_mean[0]), "fit": A @ coef, "edge": float(max(row[0], row[-1]) / row.max())}  # fmt: skip


def lit_curve(H_lit: np.ndarray, n_rings: int, scan: dict, cuts: np.ndarray | None = None) -> dict:
    """Return how much of the lit histogram is lit, and how much intensity it holds, as the lit cut rises.

    A good cut is near the elbow, where the lit area falls fast and the intensity held slowly: the sparser the lit
    map, the fewer wrong orientations match by chance; but a high cut drops weak spots (small grains).

    Returns
    -------
    dict
        "median" (the median non-empty bin), "cuts" (x the median), "area" and "held" (fractions at each cut),
        "per_ring" [n_rings, n_e, n_o] the histogram
    """
    Hs = np.asarray(H_lit).reshape(n_rings, scan["n_e"], scan["n_o"])
    vals = np.sort(Hs.ravel())
    med = float(np.median(vals[vals > 0]))
    cum = np.concatenate([[0.0], np.cumsum(vals, dtype=np.float64)])
    cuts = np.logspace(-1, 2, 61) if cuts is None else np.asarray(cuts)
    idx = np.searchsorted(vals, cuts * med, side="right")
    return {"median": med, "cuts": cuts, "area": 1 - idx / vals.size, "held": 1 - cum[idx] / cum[-1], "per_ring": Hs}


def eta_profile(H_lit: np.ndarray, n_rings: int, scan: dict) -> dict:
    """Return the intensity per eta bin, all rings: what an eta cut removes.

    Reflections at ``|sin eta|`` <= etacut are not used: near eta = 0 and 180 degrees a small rotation moves a spot by
    up to 1 / ``|sin eta|`` times as far in omega.

    Returns
    -------
    dict
        "eta" [n_e] bin centres, "profile" [n_e]
    """
    Hs = np.asarray(H_lit).reshape(n_rings, scan["n_e"], scan["n_o"])
    return {"eta": -180.0 + (np.arange(scan["n_e"]) + 0.5) * scan["b_e"], "profile": Hs.sum((0, 2))}


def grid_chances(d: dict, lit: dict, steps: tuple = GRID_STEPS, max_orientations: float = 4e6, seed: int = 0,
                 log: Callable = print) -> dict:  # fmt: skip
    """Return the chance completeness of every grid step, drawn as :func:`anri.index.search.choose_grid` draws it.

    Parameters
    ----------
    d
        From :func:`anri.index.stages.load_histogram`
    lit
        From :func:`anri.index.search.lit_map`
    steps
        Grid steps (degrees), coarsest first
    max_orientations
        Skip steps with more orientations than this (estimated from the coarsest)
    seed
        As choose_grid

    Returns
    -------
    dict
        step: (chance completeness, orientations, worst-case distance), for the steps not skipped
    """
    rng = np.random.default_rng(seed)
    out = {}
    for s in steps:
        if out and out[steps[0]][1] * (steps[0] / s) ** 3 > max_orientations:
            log(f"grid {s} deg: skipped, ~{out[steps[0]][1] * (steps[0] / s) ** 3 / 1e6:.0f}M orientations")
            continue
        out[s] = grid_chance(s, d["ops"], d["B"], d["rings"], d["geom"], lit, rng)
        log(f"grid {s} deg: {out[s][1]} orientations, up to {out[s][2]:.2f} deg from the truth; chance completeness "
            f"{out[s][0]:.2f}")  # fmt: skip
    return out


def grid_deviances(d: dict, lit: dict, steps: tuple, etacut: float, min_lr: float = 25.0, keep: int = 100000,
                   censor: float | None = None, log: Callable = print) -> dict:  # fmt: skip
    """Fit the orientations above chance of each grid step to the row-summed data: how fine a grid the fit needs.

    The deviance falls as the grid gets finer while the grid limits the fit, and flattens where the data no longer
    tell finer grids apart. About one orientation fit (:func:`anri.index.orientations.fit`) per step. censor: as
    :func:`anri.index.stages.stage_filter` (None: measured, :func:`anri.index.occupancy.censor_level`). ``d`` holds the
    data as recorded (:func:`anri.index.stages.load_histogram` without etacut); as in the filter, only the eta bins in
    reach of this ``etacut`` are fitted (:eq:`idx-reachable`).

    Returns
    -------
    dict
        step: (orientations fitted, deviance, orientations with likelihood ratio above min_lr)
    """
    import anri.crystal

    from . import orientations
    from .occupancy import censor_level, deviance

    if censor is None:
        censor = censor_level(d["H"])[0]
    sc = d["scan"]
    bins = (*scan_bins(sc), sc["om0"])
    reach = jnp.asarray(reachable_eta(bins[0], bins[2], etacut))[None, :, None]
    data = d["H"].reshape(-1, sc["n_rows"]).sum(1).reshape(d["n_rings"], bins[2], bins[3])
    data = jnp.where(reach, data, 0.0).reshape(-1)
    bg = None  # raw frames: the background, summed and cut as the data
    if d.get("bg") is not None:
        bg = jnp.where(
            reach, jnp.asarray(d["bg"]).reshape(-1, sc["n_rows"]).sum(1).reshape(d["n_rings"], bins[2], bins[3]), 0.0
        ).reshape(-1)
    out = {}
    for s in steps:
        U, delta = anri.crystal.orientation.orientation_grid(s, d["ops"])
        _, comp, info = prune(U, delta, d["B"], d["rings"], d["geom"], lit, None, keep)
        fitted = np.flatnonzero(comp > info["chance"])
        _, lr, mu = orientations.fit(data, U[fitted], d["B"], d["rings"], d["geom"], bins, etacut,
                                     log=lambda m: None, censor=censor, return_model=True, bg=bg)  # fmt: skip
        out[s] = (len(fitted), float(deviance(data, jnp.asarray(mu), censor)), int(np.sum(lr > min_lr)))
        log(f"grid {s} deg: {out[s][0]} orientations above chance; deviance {out[s][1]:.5g}; {out[s][2]} with "
            f"likelihood ratio > {min_lr:g}")  # fmt: skip
    return out


def nearest_stronger(U: np.ndarray, lr: np.ndarray, ops: np.ndarray, top: int = 5000) -> dict:
    """Return each of the strongest orientations' misorientation to the nearest one with a higher likelihood ratio.

    A grain shows as one strong orientation far from anything stronger (a peak), with a halo of weaker ones a grid
    step or two from it.

    Parameters
    ----------
    U, lr
        Orientations and their likelihood ratios (a filter stage file's fitted ones)
    ops
        Laue-group rotations
    top
        How many of the strongest

    Returns
    -------
    dict
        "order" [top] indices into U, strongest first; "distance" [top] degrees (180 for the strongest)
    """
    from anri.maths.rotation import mat_to_quat

    order = np.argsort(lr)[::-1][: min(len(lr), top)]
    q = mat_to_quat(U[order]).astype(np.float32)  # [M, 4]
    qs = mat_to_quat(U[order][:, None] @ ops[None]).astype(np.float32)  # [M, S, 4]
    dist = np.full(len(order), 180.0)
    for s0 in range(0, len(order), 256):
        c = np.abs(np.einsum("ik,jsk->ijs", q[s0 : s0 + 256], qs)).max(2)  # cos(half the misorientation)
        c[np.arange(c.shape[0])[:, None] <= np.arange(len(order))[None] - s0] = -1.0  # only stronger ones
        dist[s0 : s0 + 256] = np.degrees(2 * np.arccos(np.clip(c.max(1), -1.0, 1.0)))
    dist[0] = 180.0
    return {"order": order, "distance": dist}


def convergence_recorder(n_iter: int | None, snapshots: tuple = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000),
                         log: Callable = print) -> tuple[Callable, dict]:  # fmt: skip
    """Return a callback for :func:`anri.index.stages.stage_fit` that records how the occupancy fit converges, and its record.

    The map is snapshotted at the iterations in ``snapshots`` below ``n_iter``, and at ``n_iter``; with ``n_iter``
    None (until converged), at those in ``snapshots`` the fit reaches.

    Returns
    -------
    callback, record
        Pass callback to the fit. record then holds "deviance" (per iteration) and "moved" (iteration: the share of
        each fitted voxel's occupancy that moved between orientations since the previous snapshot, per iteration;
        padded past the voxels fitted, which :func:`anri.index.plots.plot_convergence` cuts off)
    """
    snap = sorted({i for i in snapshots if n_iter is None or i < n_iter} | ({n_iter} if n_iter else set()))
    record: dict = {"deviance": [], "moved": {}}
    last: dict = {"f": None, "it": 0}

    def callback(it: int, f: object, dev: float) -> None:
        record["deviance"].append(float(dev))
        if it in snap:
            fj = jnp.asarray(f)
            pb = fj / jnp.maximum(fj.sum(1, keepdims=True), 1e-30)
            if last["f"] is not None:
                pa = last["f"] / jnp.maximum(last["f"].sum(1, keepdims=True), 1e-30)
                record["moved"][it] = np.asarray(0.5 * jnp.abs(pb - pa).sum(1)) / (it - last["it"])
            last.update(f=fj, it=it)
            log(f"  iteration {it}: deviance {dev:.5g}")

    return callback, record


def candidate_shares(f: np.ndarray, voxels: np.ndarray, max_voxels: int = 200000) -> np.ndarray:
    """Return each voxel's occupancy, sorted, as shares of its total, to see whether voxels wanted more candidates.

    Parameters
    ----------
    f
        [Nv, cand] occupancies (a fit stage file)
    voxels
        [Nv] the voxels to look at (e.g. the occupied ones); at most max_voxels of them, evenly sampled

    Returns
    -------
    np.ndarray
        [n, cand] shares, largest first
    """
    iv = np.flatnonzero(voxels)
    iv = iv[:: max(1, len(iv) // max_voxels)]
    return np.sort(f[iv], 1)[:, ::-1] / np.maximum(f[iv].sum(1, keepdims=True), 1e-30)


def ring_ratios(H: np.ndarray, model: np.ndarray, n_rings: int, scan: dict, etacut: float) -> np.ndarray:
    """Return the fitted / measured intensity of each ring, over the eta bins the fit models."""
    b_e, _, n_e, _ = scan_bins(scan)
    eta_c = -180.0 + (np.arange(n_e) + 0.5) * b_e
    use = np.abs(np.sin(np.radians(eta_c))) > etacut
    return _h4(model, n_rings, scan)[:, use].sum((1, 2, 3)) / np.maximum(_h4(H, n_rings, scan)[:, use].sum((1, 2, 3)),
                                                                         1e-30)  # fmt: skip


def back_projection(d: dict, y0: float, nr: int | None = None, ddty: ArrayLike | None = None) -> np.ndarray:
    """Reconstruct the whole sample from a histogram stage file's data, for a y0 (as :func:`anri.index.mask.reconstruct`).

    From the file's sinogram at the frames' omega step (``d["H_sino"]``) where it has one, else the fit's histogram
    (1 degree bins: about R / ystep views would be needed, so beyond ~ystep / 1 deg from the axis, 14 um for a
    0.25 um step, the image is streaked by too few views). A full turn is stitched (:func:`anri.index.mask.stitch_turn`).

    Parameters
    ----------
    d
        From :func:`anri.index.stages.load_histogram`
    y0
        dty where the rotation axis is in the beam
    nr
        Voxels per side (default: the grid the fit uses, the histogram stage's ``d["grid"]``); fix it to compare y0
        values on one grid
    ddty
        [n_rows, n_o] each row's offset per omega bin of the fit's histogram (1 deg), in place of the scan's: e.g. a
        drift (:func:`anri.index.drift.offsets`, added to the scan's own); each projection is resampled onto the
        nominal rows from where its rows really were (:func:`anri.index.mask.shift_rows`)

    Returns
    -------
    np.ndarray
        [nr, nr] image in reconstruction order
    """
    from .data import set_y0
    from .mask import reconstruct, shift_rows

    sc = d["scan"]
    scan = set_y0(sc, d["gonio"], y0)
    dd = None if ddty is None else np.asarray(ddty, np.float32)
    if dd is not None:
        scan["ddty"] = dd
    if nr is None:  # as the fit stage: the histogram stage's grid (with --grid-pad)
        nr = d["grid"]["n"]
    # the frames' omega step: the fit's per-bin exposure does not apply
    sino = np.asarray(d["H_sino"])
    b_s = float(d["sino_omega_step"])
    plain = {k: v for k, v in scan.items() if k not in ("exposure", "ddty")}
    if dd is not None:  # the offsets of each frame's 1 deg bin
        _, b_o, _, n_o = scan_bins(sc)
        o = np.clip(((np.arange(sino.shape[0]) + 0.5) * b_s // b_o).astype(int), 0, n_o - 1)
        log_sino = shift_rows(np.log1p(sino), dd[:, o], sc["ystep"])  # reconstruct takes log1p
        sino = np.expm1(np.maximum(log_sino, 0.0))
    return reconstruct(sino.ravel(), 1, 1, sino.shape[0], plain, b_s, nr)


MATERIAL = 0.05  # phase_maps: a voxel holds material if its total volume is at least this x the 99th percentile


def phase_maps(phases_file: str, fit_file: str | None = None) -> dict:
    """Read a phase map (:func:`anri.index.stages.stage_phases`), and set the indexer's map beside it.

    Parameters
    ----------
    phases_file
        A phases stage file
    fit_file
        Optional: a fit stage file on the same voxel grid. Its mask is then the sample, and its total occupancy per
        voxel is set beside the main (first) phase's volume, on one scale

    Returns
    -------
    dict
        "names" [n_p]; "rho" [n_p, n, n]; "total" and "material" [n, n], the sample (the fit's mask with a fit, else
        the phase map's own mask, else the voxels holding at least ``MATERIAL`` x the 99th percentile of the total
        volume); "fraction" [n_p, n, n]
        and "unexplained" [n_w, n, n] (the share of the light through each voxel the model leaves out), both NaN
        outside the sample; "windows" [n_w] labels; "left_out" [n_w] (each window's light the model leaves out, a
        share of its data). With a fit, also "main" [n, n] (the main phase's volume) and "indexed" [n, n] (the fit's
        occupancy times one factor, the ratio of their sums over the fit's mask), both divided by the volume's 99th
        percentile there, and "indexed_mask" [n, n] (the fit's mask)
    """
    import h5py

    from anri.io.provenance import read_provenance

    prov_names = list(read_provenance(phases_file)["resolved"]["phases"])
    with h5py.File(phases_file, "r") as h:
        names = list(h["phase"].keys())
        rho, frac, unexp = h["rho"][()], h["fraction"][()], h["unexplained"][()]
        lo, hi = h["window_lo"][()], h["window_hi"][()]
        S, mu = h["S"][()], h["model"][()]
        fitted = h["mask"][()] if "mask" in h else None
        held = {n: (h[f"phase/{n}/window"][()], h[f"phase/{n}/tth"][()]) for n in names}
    labels = []
    for i in range(len(lo)):
        parts = [f"{n} {t:.2f}" for n in prov_names for w, t in zip(*held[n]) if w == i]
        labels.append(f"{lo[i]:.2f}-{hi[i]:.2f}: " + ", ".join(parts))
    total = rho.sum(0)
    # the sample: the phase map's own mask, else where the volume is
    material = fitted if fitted is not None else total >= MATERIAL * np.percentile(total, 99)
    out = {"names": prov_names, "rho": rho, "fraction": np.where(material[None], frac, np.nan), "total": total,
           "material": material, "unexplained": unexp, "windows": labels,
           "left_out": 1.0 - mu.sum((1, 2)) / np.maximum(S.sum((1, 2)), 1e-30)}  # fmt: skip
    if fit_file is not None:
        with h5py.File(fit_file, "r") as h:
            tot, sel = h["f"][()].sum(1), h["mask"][()]
        nr = rho.shape[1]
        if tot.size != nr * nr:
            msg = f"{fit_file}: {int(np.sqrt(tot.size))} voxels per side, the phase map {nr}: not the same grid"
            raise ValueError(msg)
        main = rho[0].ravel()
        scale = main[sel].sum() / max(tot[sel].sum(), 1e-30)  # one factor: the occupancy's units on the volume's
        norm = max(np.percentile(main[sel], 99), 1e-30)
        out["indexed"] = (tot * scale / norm).reshape(nr, nr)
        out["main"] = (main / norm).reshape(nr, nr)
        out["indexed_mask"] = sel.reshape(nr, nr)
        # the sample is the fit's mask: fractions and the light left out only there
        out["material"] = sel.reshape(nr, nr)
        out["fraction"] = np.where(out["material"][None], frac, np.nan)
        out["unexplained"] = np.where(out["material"][None], unexp, np.nan)
    return out


def lattice_fit(lattice_file: str) -> dict:
    """Read a lattice stage file for :func:`anri.index.plots.plot_lattice`: the pattern, the fit and each phase's lines.

    Parameters
    ----------
    lattice_file
        A :func:`anri.index.stages.stage_lattice` file

    Returns
    -------
    dict
        "tth", "intensity", "sigma", "model", "background" [N]; "normalised" [N] (data less model over the esd);
        "phases": name -> its group's attributes ("lattice", "lattice_esd", "lattice_start", "scale", "widths",
        "file") and lines ("hkl", "tth", "sigma", "area", "isolated", "tth_free", "strain", "strain_esd")
    """
    import h5py

    with h5py.File(lattice_file, "r") as h:
        out = {k: h[k][()] for k in ("tth", "intensity", "sigma", "model", "background")}
        out["phases"] = {}
        for n, g in h["phases"].items():
            out["phases"][n] = {**{k: g.attrs[k] for k in g.attrs}, **{k: g[k][()] for k in g}}
    out["normalised"] = (out["intensity"] - out["model"]) / out["sigma"]
    return out
