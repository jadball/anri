"""The indexer's histograms from raw detector frames: exact Poisson counts and a measured background.

Two passes over the frames (:doc:`/theory/raw`). The first reads a sample of the scans: the rings' 2theta profile
(their tolerances), the background's shape in eta, and dead pixels. The second reads every frame and sums it into
each ring cell (ring, eta bin), each 2theta bin of its profile, and the flank bands beside the rings. Each frame's
profile gives its background (:func:`fit_profiles`), spread into the cells by the eta shape
(:func:`cell_background`); the frames' sums are then binned like the sparse pixels (:func:`bin_frames`).

Decompressing the frames is the cost: worker processes read and reduce them
(:func:`anri.io.imaged11.reduce_raw_frames`), and only the compact per-frame sums come back.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import partial
from multiprocessing.connection import Connection

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from jax.typing import ArrayLike

import anri.utils
from anri.geom.scan import dty_to_row
from anri.maths.utils import float64

from .data import frame_flux, omega_bin, pixel_angles, ring_widths, sample_groups

BG_STEP = 0.02  # deg 2theta: the background profile's bins (raw-background)
BG_Z = 3.0  # one-sided exclusion of lines from the profile, in standard deviations (raw-clip-bias)
BG_WINDOW = (
    0.5  # deg 2theta: a ring's window excluded from the background fit, at most (half the gap to its neighbours)
)
BG_MEDIAN = 0.5  # deg 2theta: half-width of the running median the lines are found against (raw-profile-fit)
PROFILE_STEP = 0.002  # deg 2theta: the sampled frames' profile for the ring tolerances (as ring_profile)
FRAMES_PER_TASK = 96  # frames per worker task
AHEAD = 4  # tasks per worker read ahead of the next one owed to put (read_frames)
FIT_CHUNK = 2048  # profiles per call of the profile fit (one compile)
RING_MERGE = 1e-4  # 1 / angstrom: the phase's reflections this close in d* are one ring (as ring_table's default)


# ----------------------------------------------------------------------------------------------------------- pixels
def pixel_tth_eta(geom: dict, shape: tuple, spatial: tuple | None = None, rows: int = 256) -> tuple:
    """[n_slow * n_fast] 2theta and eta (deg, float32) of every pixel's centre, distortion-corrected as the data.

    As :func:`anri.index.data.pixel_angles` on the positions :func:`anri.io.imaged11.stream_sparse` gives sparse
    pixels, so raw and sparse pixels land in the same cells.
    """
    n_s, n_f = shape
    tth, eta = np.empty(n_s * n_f, np.float32), np.empty(n_s * n_f, np.float32)
    for s0 in range(0, n_s, rows):
        s, f = np.mgrid[s0 : min(s0 + rows, n_s), 0:n_f]
        ps, pf = s.ravel().astype(np.float32), f.ravel().astype(np.float32)
        if spatial is not None:
            ps, pf = ps + spatial[1][s, f].ravel(), pf + spatial[0][s, f].ravel()
        x = np.asarray(pixel_angles(jnp.asarray(ps), jnp.asarray(pf), jnp.zeros(len(ps), jnp.float32), geom))
        tth[s0 * n_f : s0 * n_f + len(ps)], eta[s0 * n_f : s0 * n_f + len(ps)] = x[:, 0], x[:, 1]
    return tth, eta


def ring_cells(tth: np.ndarray, eta: np.ndarray, ring_tth: ArrayLike, ring_tol: ArrayLike, b_e: float,
               n_e: int) -> np.ndarray:  # fmt: skip
    """Return each pixel's ring cell ``ring * n_e + eta bin``, -1 outside every ring.

    The rule of :func:`anri.index.data.histogram`: the nearest ring, if within its tolerance.
    """
    rt = np.asarray(ring_tth, np.float32)
    tol = np.broadcast_to(np.asarray(ring_tol, np.float32), rt.shape)
    n_r = len(rt)
    i = np.clip(np.searchsorted(rt, tth), 1, max(n_r - 1, 1))
    ring = np.where(np.abs(tth - rt[i - 1]) < np.abs(tth - rt[i % n_r]), i - 1, i % n_r)
    ok = np.abs(tth - rt[ring]) < tol[ring]
    ie = np.floor((eta + np.float32(180.0)) / np.float32(b_e)).astype(np.int64) % n_e
    return np.where(ok, ring * n_e + ie, -1).astype(np.int32)


def flank_cells(tth: np.ndarray, eta: np.ndarray, ring_tth: ArrayLike, ring_tol: ArrayLike, all_tth: ArrayLike,
                b_e: float, n_e: int) -> np.ndarray:  # fmt: skip
    """Return each pixel's flank cell ``ring * n_e + eta bin``, -1 elsewhere.

    A flank pixel is between one and two tolerances from a ring used, and more than the largest tolerance from every
    ring of the phase (``all_tth``).
    """
    rt, tol = np.asarray(ring_tth, float), np.asarray(ring_tol, float)
    near = np.zeros(len(tth), bool)
    for t in np.asarray(all_tth, float):
        near |= np.abs(tth - t) <= tol.max()
    ie = np.floor((eta + 180.0) / b_e).astype(np.int64) % n_e
    out = np.full(len(tth), -1, np.int32)
    for r, (t, w) in enumerate(zip(rt, tol)):
        d = np.abs(tth - t)
        m = (d > w) & (d <= 2 * w) & ~near
        out[m] = (r * n_e + ie[m]).astype(np.int32)
    return out


def _table(pos: np.ndarray, idx: np.ndarray, n: int, per_frame: bool, value: str) -> dict:
    return {"pos": pos.astype(np.int64), "idx": idx.astype(np.int32), "n": int(n), "per_frame": per_frame,
            "value": value}  # fmt: skip


# ------------------------------------------------------------------------------------------------------------ frames
def dataset_frames(ds: dict, bin_dty: np.ndarray, ybinedges: ArrayLike, gridstep: int) -> dict:
    """Return the raw frames a DataSet holds, in its order: each one's group, frame number in the group, omega and row.

    A DataSet scan is a group of the master file ("1.1") or a slice of one ("1.1::[0:480]"); its frames are those
    with a finite omega and dty. ``bin_dty`` [scans, frames] is the dty that bins frames into rows.
    """
    om = np.asarray(ds["omega"], float)
    group, frame, scan, index = [], [], [], []
    for i, sc in enumerate(ds["scans"]):
        name, _, rest = str(sc).partition("::[")
        a = int(rest.rstrip("]").split(":")[0]) if rest else 0
        f = np.flatnonzero(np.isfinite(om[i]) & np.isfinite(np.asarray(bin_dty[i], float)))
        group += [name] * len(f)
        frame.append(a + f)
        scan.append(np.full(len(f), i))
        index.append(f)
    scan_, index_ = np.concatenate(scan), np.concatenate(index)
    row = dty_to_row(np.asarray(bin_dty, float)[scan_, index_], np.asarray(ybinedges, float), gridstep)
    return {"group": np.asarray(group), "frame": np.concatenate(frame), "scan": scan_, "index": index_,
            "omega": om[scan_, index_], "row": row.astype(np.int32)}  # fmt: skip


def skipped_frames(fr: dict, path: str, log: Callable) -> np.ndarray:
    """[frames] True for the frames of ``fr`` listed in the file ``path`` (lines "<scan group> <frame>", # comments)."""
    listed: dict = {}
    with open(path) as f:
        for line in f:
            w = line.split("#")[0].split()
            if w:
                listed.setdefault(w[0], set()).add(int(w[1]))
    skip = np.zeros(len(fr["frame"]), bool)
    for g, frames in listed.items():
        in_g = np.flatnonzero(fr["group"] == g)
        skip[in_g[np.isin(fr["frame"][in_g], list(frames))]] = True
    n_listed = sum(len(v) for v in listed.values())
    names = ", ".join(f"{g} {f}" for g, f in zip(fr["group"][skip], fr["frame"][skip]))
    log(f"skipped frames: {int(skip.sum())} of the {n_listed} listed in {path} are in the dataset, not read and left "
        f"out of the exposure: {names}")  # fmt: skip
    return skip


def _tasks(fr: dict, select: np.ndarray, size: int = FRAMES_PER_TASK) -> list:
    """Split the selected frames (indices into ``fr``) into runs of consecutive frames of one group."""
    out, i = [], 0
    sel = np.asarray(select)
    while i < len(sel):
        j = i + 1
        while (j < len(sel) and j - i < size and fr["group"][sel[j]] == fr["group"][sel[i]]
               and fr["frame"][sel[j]] == fr["frame"][sel[j - 1]] + 1):  # fmt: skip
            j += 1
        out.append((int(sel[i]), str(fr["group"][sel[i]]), int(fr["frame"][sel[i]]), int(fr["frame"][sel[j - 1]]) + 1))
        i = j
    return out


_WORKER: dict = {}


def _init(masterfile: str, tables: list, kw: dict) -> None:
    _WORKER.update(masterfile=masterfile, tables=tables, kw=kw)


def _reduce(task: tuple) -> tuple:
    from anri.io.imaged11 import reduce_raw_frames

    start, group, a, b = task
    return start, reduce_raw_frames(_WORKER["masterfile"], group, a, b, _WORKER["tables"], **_WORKER["kw"])


def _serve(conn: Connection, masterfile: str, tables: list, kw: dict) -> None:
    """Reduce each task received on ``conn`` (a reading process) and send back (True, outputs) or (False, traceback)."""
    import traceback

    _init(masterfile, tables, kw)
    while True:
        task = conn.recv()
        if task is None:
            return
        try:
            conn.send((True, _reduce(task)[1]))
        except Exception:  # noqa: BLE001  (any failure goes back to the parent, which stops the run naming the task)
            conn.send((False, traceback.format_exc()))


def read_frames(masterfile: str, tasks: list, tables: list, workers: int, put: Callable, log: Callable, label: str,
                **kw: object) -> None:  # fmt: skip
    """Run :func:`anri.io.imaged11.reduce_raw_frames` over the tasks in ``workers`` processes.

    Each task's outputs go to ``put(start, outputs)`` in the tasks' order, so that nothing is held twice; at most
    ``AHEAD`` per worker are read ahead of the next one owed. A worker that dies (e.g. a corrupt compressed chunk
    crashing the decompressor) or raises stops the run with its task named.

    The workers are spawned processes, each with its own pipe: no ``multiprocessing`` queue or lock, whose named
    semaphores live in /dev/shm, which the cluster's nodes do not keep (a worker then dies starting up and a
    ``ProcessPoolExecutor`` hangs).
    """
    from multiprocessing import get_context
    from multiprocessing.connection import wait

    t0, n_frames = time.perf_counter(), sum(t[3] - t[2] for t in tasks)
    done, step = 0, max(1, len(tasks) // 10)
    ctx = get_context("spawn")  # spawn, not fork: the parent has JAX's threads running
    procs, conns = [], []
    for _ in range(max(1, min(workers, len(tasks)))):
        here, there = ctx.Pipe()
        p = ctx.Process(target=_serve, args=(there, masterfile, tables, kw), daemon=True)
        p.start()
        there.close()
        procs.append(p)
        conns.append(here)
    busy: dict = {}  # worker -> task index
    ready: dict = {}  # task index -> outputs, waiting for the earlier ones
    nxt, owed = 0, 0
    limit = AHEAD * len(procs)
    try:
        while owed < len(tasks):
            for w in range(len(procs)):  # keep every free worker busy, within the read-ahead limit
                if w not in busy and nxt < len(tasks) and nxt < owed + limit:
                    conns[w].send(tasks[nxt])
                    busy[w] = nxt
                    nxt += 1
            for obj in wait([conns[w] for w in busy] + [procs[w].sentinel for w in busy]):
                w = conns.index(obj) if obj in conns else [p.sentinel for p in procs].index(obj)
                if w not in busy:
                    continue
                if obj is procs[w].sentinel and not conns[w].poll():
                    procs[w].join()
                    g, a, b = tasks[busy[w]][1:]
                    msg = f"{label}: a reading process died (exit code {procs[w].exitcode}) on {g} frames {a}..{b - 1}"
                    raise RuntimeError(msg)
                ok, out = conns[w].recv()
                if not ok:
                    g, a, b = tasks[busy[w]][1:]
                    msg = f"{label}: reading {g} frames {a}..{b - 1} failed:\n{out}"
                    raise RuntimeError(msg)
                ready[busy.pop(w)] = out
            while owed in ready:
                put(tasks[owed][0], ready.pop(owed))
                done += tasks[owed][3] - tasks[owed][2]
                owed += 1
                if owed % step == 0 or owed == len(tasks):
                    dt = time.perf_counter() - t0
                    log(f"{label}: {done} / {n_frames} frames, {dt:.0f} s ({done / max(dt, 1e-9):.0f} frames/s)")
    finally:
        for c in conns:
            try:
                c.send(None)
            except OSError:
                pass
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        for c in conns:
            c.close()


# ------------------------------------------------------------------------------------------------- background fits
def spline_basis(t0: float, n_t: int, h: float, knot: float) -> np.ndarray:
    """[n_t, K] cubic B-splines with knots ``knot`` apart over the profile's bins (centres t0 + (i + 1/2) h)."""
    from scipy.interpolate import BSpline

    x = t0 + (np.arange(n_t) + 0.5) * h
    lo, hi = t0, t0 + n_t * h
    n_in = max(1, int(np.ceil((hi - lo) / knot)))
    inner = np.linspace(lo, hi, n_in + 1)
    t = np.concatenate([[lo] * 3, inner, [hi] * 3])
    return BSpline.design_matrix(np.clip(x, lo, hi), t, 3).toarray()


def _running_median(r: jax.Array, half: int) -> jax.Array:
    """[n, T] each bin's median of r (NaN: no value) over +-half bins; NaN where the window holds no value.

    The same values as ``nanmedian`` over the stacked windows, bit for bit, without sorting each window: each row's
    window is kept sorted (NaN as +inf, at the end) along a scan over the bins, the value leaving removed and the one
    entering inserted, so a step is a few passes over 2 half + 1 values rather than a sort of them.
    """
    n, T = r.shape
    W = 2 * half + 1
    x = jnp.pad(jnp.where(jnp.isnan(r), jnp.inf, r), ((0, 0), (half, half + 1)), constant_values=jnp.inf)
    j = jnp.arange(W)
    end = jnp.full((n, 1), jnp.inf, r.dtype)

    def median(s: jax.Array) -> jax.Array:
        c = jnp.sum(jnp.isfinite(s), -1)
        lo = jnp.take_along_axis(s, jnp.maximum((c - 1) // 2, 0)[:, None], -1)[:, 0]
        hi = jnp.take_along_axis(s, (c // 2)[:, None], -1)[:, 0]
        return jnp.where(c > 0, lo + (hi - lo) * 0.5, jnp.nan)  # nanmedian's own arithmetic

    def step(s: jax.Array, i: jax.Array) -> tuple:
        leave, enter = x[:, i], x[:, i + W]
        pos = jnp.argmax(s == leave[:, None], -1)[:, None]
        s = jnp.where(j < pos, s, jnp.concatenate([s[:, 1:], end], 1))
        k = jnp.sum(s < enter[:, None], -1)[:, None]
        s = jnp.where(j < k, s, jnp.where(j == k, enter[:, None], jnp.concatenate([s[:, :1], s[:, :-1]], 1)))
        return s, median(s)

    s0 = jnp.sort(x[:, :W], -1)
    _, m = jax.lax.scan(step, s0, jnp.arange(T - 1))
    return jnp.concatenate([median(s0)[:, None], m.T], 1)


@partial(jax.jit, static_argnames=("grow", "half"))
def _fit_chunk(P: jax.Array, N: jax.Array, Bm: jax.Array, w: jax.Array, base: jax.Array, z: float, rel: float,
               grow: int, half: int) -> tuple:  # fmt: skip
    T, K = Bm.shape
    N = jnp.broadcast_to(N, P.shape)
    w = jnp.broadcast_to(w, P.shape)
    keep0 = jnp.broadcast_to(~base, P.shape)
    # the start: the running median of the rate, off the phase's rings (no narrow line can move it)
    med = _running_median(jnp.where(keep0 & (N > 0), P / jnp.maximum(N, 1e-30), jnp.nan), half)
    ok = ~jnp.isnan(med)
    S0 = N * jnp.where(ok, med, 0.0)
    line = keep0 & ok & ((P - S0) > z * jnp.sqrt(S0 + (rel * S0) ** 2))  # raw-profile-fit's exclusion
    c = jnp.pad(jnp.cumsum(line.astype(jnp.int32), 1), ((0, 0), (1, 0)))
    i = jnp.arange(T)
    keep = keep0 & ~((c[:, jnp.clip(i + grow + 1, 0, T)] - c[:, jnp.clip(i - grow, 0, T)]) > 0)
    # one weighted least-squares fit on the bins kept
    W = jnp.where(keep, w, 0.0)
    A = jnp.einsum("tk,nt,tl->nkl", Bm, W * N * N, Bm)
    rhs = jnp.einsum("tk,nt->nk", Bm, W * N * P)
    empty = jnp.diagonal(A, axis1=1, axis2=2) <= 0
    A = A + jnp.eye(K, dtype=A.dtype) * empty[:, :, None]  # no data under a spline: its coefficient is 0
    coef = jnp.linalg.solve(A, rhs[:, :, None])[:, :, 0]
    return coef, jnp.any(empty, 1), jnp.mean(keep, 1), jnp.sum(line, 1)


def fit_profiles(P: ArrayLike, N: ArrayLike, Bm: np.ndarray, w: ArrayLike, base: np.ndarray, grow: int, half: int,
                 rel: float, z: float = BG_Z, chunk: int = FIT_CHUNK, mesh: Mesh | None = None,
                 log: Callable | None = None) -> dict:  # fmt: skip
    """Fit each 2theta profile's background, lines excluded by width (:eq:`raw-profile-fit`).

    A bin is a line when it stands above the running median of the rate (over +-``half`` bins, off ``base``) by
    more than z times its spread, Poisson and the background's own scatter ``rel`` together; it and the bins within
    ``grow`` of it are left out, and the spline is fitted once, by weighted least squares, to the rest.

    Parameters
    ----------
    P
        [n, T] counts per 2theta bin
    N
        [T] or [n, T] measured pixels per bin
    Bm
        [T, K] the basis: splines (:func:`spline_basis`) or any K functions of 2theta
    w
        [T] or [n, T] weights, the inverse Poisson variance of a typical profile
    base
        [T] bins always excluded (the phase's rings)
    grow
        Bins excluded on each side of a line
    half
        The running median's half-width, bins
    rel
        The background's relative scatter from bin to bin beyond Poisson (:func:`profile_scatter`)
    z
        The threshold, in standard deviations
    chunk
        Profiles per call (one compile), rounded up to a multiple of the devices
    mesh
        The devices a chunk's profiles are split over (default :func:`anri.utils.mesh`: every device). The profiles
        are independent: another mesh or chunk finds the same lines and keeps the same bins, and its coefficients
        agree to float32 rounding (each program's shape can sum in another order).
    log
        Progress, about every 10% of the chunks

    Returns
    -------
    dict
        "coef" [n, K], "empty" [n] (a spline without data: its coefficient set to 0), "kept" [n] (share of bins
        used), "lines" [n] (bins found above the median)
    """
    P = np.asarray(P, np.float32)
    n, T = P.shape
    Nf, wf = np.asarray(N, np.float32), np.asarray(w, np.float32)
    mesh = anri.utils.mesh() if mesh is None else mesh
    nd = mesh.size
    rows, rep = NamedSharding(mesh, PartitionSpec("d")), NamedSharding(mesh, PartitionSpec())
    Bj, base_j = jax.device_put(jnp.asarray(Bm, jnp.float32), rep), jax.device_put(jnp.asarray(base), rep)
    chunk = -(-min(chunk, n) // nd) * nd  # each device the same share of every chunk
    n_chunks = -(-n // chunk)
    every = max(1, n_chunks // 10)
    t0 = time.perf_counter()
    outs = []
    for i, s in enumerate(range(0, n, chunk)):
        m = min(chunk, n - s)

        def pad(a: np.ndarray, m: int = m, s: int = s) -> jax.Array:
            b = np.zeros((chunk, T), np.float32)
            b[:m] = a[s : s + m]
            return jax.device_put(b, rows)

        Nc = pad(Nf) if Nf.ndim == 2 else jax.device_put(Nf, rep)
        wc = pad(wf) if wf.ndim == 2 else jax.device_put(wf, rep)
        outs.append((m, _fit_chunk(pad(P), Nc, Bj, wc, base_j, float(z), float(rel), int(grow), int(half))))
        if i >= 2:  # at most three chunks in flight: the next is copied while one runs, and the inputs stay small
            jax.block_until_ready(outs[i - 2][1])
        if log is not None and n_chunks > 1 and ((i + 1) % every == 0 or i + 1 == n_chunks):
            jax.block_until_ready(outs[-1][1])
            log(f"background fit: {i + 1} of {n_chunks} chunks of {chunk} profiles on {nd} devices, "
                f"{time.perf_counter() - t0:.0f} s")  # fmt: skip
    coef, empty, kept, lines = (np.concatenate([np.asarray(r[k])[:m] for m, r in outs]) for k in range(4))
    return {"coef": coef, "empty": empty, "kept": kept, "lines": lines}


def profile_scatter(P: ArrayLike, N: ArrayLike, base: np.ndarray, half: int) -> tuple[float, float]:
    """Return the relative bin-to-bin scatter of a profile's rate beyond Poisson, and its Poisson part.

    The robust spread (1.4826 x the median absolute deviation) of the rate about its running median, off the phase's
    rings, less the Poisson spread in quadrature: what a smooth background cannot follow (weak lines, structure).
    Measured on the sampled frames' summed profile, where Poisson is small, and used by every fit
    (:func:`fit_profiles`' ``rel``; :eq:`raw-profile-fit`).
    """
    P, N = np.asarray(P, float), np.asarray(N, float)
    r = np.where(~base & (N > 0), P / np.maximum(N, 1e-30), np.nan)
    med = np.asarray(_running_median(jnp.asarray(r[None], jnp.float32), half))[0]
    ok = np.isfinite(r) & np.isfinite(med) & (med > 0) & (P > 0)
    spread = 1.4826 * np.median(np.abs(r[ok] / med[ok] - 1))
    poisson = float(np.median(1.0 / np.sqrt(P[ok])))
    return float(np.sqrt(max(spread**2 - poisson**2, 0.0))), poisson


def eta_shape(R: np.ndarray, N_et: np.ndarray) -> np.ndarray:
    """Return [n_e, T] the background's relative size per eta bin (:eq:`raw-eta-shape`).

    From the rates per pixel R [n_e, T] (negative rates clipped to 0) and the measured pixels per bin N_et [n_e, T].
    """
    R = np.maximum(np.asarray(R, float), 0.0)
    N_et = np.asarray(N_et, float)
    den = (N_et * R).sum(0)
    return np.where(den > 0, R * N_et.sum(0) / np.where(den > 0, den, 1.0), 0.0)


def cell_kernel(g: np.ndarray, n_cell_t: np.ndarray, n_e: int) -> np.ndarray:
    """Return [n_cells, T] the eta shape times the cells' pixels per 2theta bin (:eq:`raw-background`).

    A frame's background in each cell is its rate profile times this.
    """
    e = np.arange(n_cell_t.shape[0]) % n_e
    return np.asarray(g, float)[e] * np.asarray(n_cell_t, float)


@jax.jit
def cell_background(L: jax.Array, kernel: jax.Array) -> jax.Array:
    """[n, n_cells] each frame's background counts per cell from its rate per pixel L [n, T] (:eq:`raw-background`)."""
    return L @ kernel.T


# ------------------------------------------------------------------------------------------------------------- binning
@partial(jax.jit, static_argnames=("n_seg",))
def _segment(x: jax.Array, seg: jax.Array, n_seg: int) -> jax.Array:
    return jax.ops.segment_sum(x, jnp.where(seg >= 0, seg, n_seg), n_seg + 1)[:n_seg]


def bin_frames(X: ArrayLike, seg: ArrayLike, n_seg: int, chunk: int = 4096) -> np.ndarray:
    """Sum per-frame rows X [n, m] into segments: [n_seg, m]; frames with seg -1 are left out (:eq:`raw-sum`)."""
    X, seg = np.asarray(X, np.float32), np.asarray(seg, np.int32)
    out = jnp.zeros((n_seg, X.shape[1]), jnp.float32)
    for s in range(0, len(X), chunk):
        m = min(chunk, len(X) - s)
        xb = np.zeros((chunk, X.shape[1]), np.float32)
        sb = np.full(chunk, -1, np.int32)
        xb[:m], sb[:m] = X[s : s + m], seg[s : s + m]
        out = out + _segment(jnp.asarray(xb), jnp.asarray(sb), n_seg)
    return np.asarray(out)


def to_histogram(acc: np.ndarray, n_o: int, n_k: int, n_r: int, n_e: int) -> np.ndarray:
    """[n_o * n_k, n_r * n_e] segment sums (segment o n_k + k) -> the histogram's flat H[ring, eta, omega, row]."""
    return np.ascontiguousarray(acc.reshape(n_o, n_k, n_r, n_e).transpose(2, 3, 0, 1)).reshape(-1)


def merge_eta(X: np.ndarray, n_r: int, n_e: int, r_e: int) -> np.ndarray:
    """[n, n_r * n_e] per-cell rows -> [n, n_r * n_e / r_e]: eta bins summed in groups of r_e."""
    return X.reshape(len(X), n_r, n_e // r_e, r_e).sum(3).reshape(len(X), -1)


# -------------------------------------------------------------------------------------------------------------- driver
def raw_histograms(
    d: dict, ring_t: dict, good: np.ndarray, tth_tol: float | None, saturation: float | None, monitor: str | None,
    bg_knot: float, workers: int, sino_step: float, log: Callable, detector: str = "eiger",
    monitor_average: str = "frame", skip_frames: str | None = None,
) -> dict:  # fmt: skip
    """Both passes over the raw frames of a dataset opened by :func:`anri.index.stages.open_dataset`.

    Returns the ring tolerances, the measured pixels (dead ones removed), the histograms (lit, fit, sinogram), their
    background, the flank estimate, the saturated bins, each (row, omega bin)'s exposure and the background fits'
    record. See :func:`anri.index.stages.stage_histogram` (``data="raw"``).
    """
    import h5py

    ds, sc, geom = d["ds"], d["scan"], d["geom"]
    master = ds["masterfile"]
    n_e, n_o, n_k = sc["n_e"], sc["n_o"], sc["n_rows"]
    b_e, b_o, r_e, r_o = sc["b_e"], sc["b_o"], sc["r_e"], sc["r_o"]
    shape = good.shape
    bin_dty = d["frame_dty"] if d["dty_source"] == "frames" else ds["dty"]
    fr = dataset_frames(ds, bin_dty, ds["ybinedges"], d["gridstep"])
    n_fr = len(fr["frame"])
    log(f"raw frames: {n_fr} in {len(ds['scans'])} DataSet scans, {master}; {workers} reading processes")
    skip = skipped_frames(fr, skip_frames, log) if skip_frames else np.zeros(n_fr, bool)

    t1 = time.perf_counter()
    tth, eta = pixel_tth_eta(geom, shape, d["spatial"])
    log(f"pixel angles: {time.perf_counter() - t1:.0f} s")
    tth_used_all = np.asarray(ring_t["tth_all"], float)  # every ring up to the last used: the ring widths' neighbours
    used = np.asarray(ring_t["tth"], float)
    # the background's profile: the rings used, a knot interval beyond, within what the detector measures
    on = good.ravel() & np.isfinite(tth)
    t0 = max(float(used.min()) - bg_knot, float(tth[on].min()))
    t_hi = min(float(used.max()) + bg_knot, float(tth[on].max()))
    n_t = int(np.ceil((t_hi - t0) / BG_STEP))
    # every ring of the phase in the profile's range, not only up to the last one used (ring_table's tth_all)
    from anri.crystal.structure import reflections, rings
    from anri.diffract.scatter import ds_to_tth

    wl = float(d["geo"]["wavelength"])
    ds_hi = 2 * np.sin(np.radians(t_hi + 1.0) / 2) / wl
    with float64():
        refl = reflections(d["lattice"], d["space_group"], wl, ds_hi)
        all_tth = np.asarray(ds_to_tth(rings(refl["ds"], RING_MERGE)[1], wl), float)
    tb = np.floor((tth - t0) / BG_STEP).astype(np.int64)
    tb = np.where((tb >= 0) & (tb < n_t), tb, -1)
    ie = np.floor((eta + np.float32(180.0)) / np.float32(b_e)).astype(np.int64) % n_e

    # ---- pass 1: a sample of the scans
    lo_f = float(tth_used_all.min()) - 0.5
    n_f = int(np.ceil((float(used.max()) + 0.5 - lo_f) / PROFILE_STEP))
    fb = np.floor((tth - lo_f) / PROFILE_STEP).astype(np.int64)
    sel_scans = sample_groups(list(range(len(ds["scans"]))))
    sel = np.flatnonzero(np.isin(fr["scan"], sel_scans) & ~skip)
    m_f = on & (fb >= 0) & (fb < n_f)
    m_q = on & (tb >= 0)
    tables = [_table(np.flatnonzero(m_f), fb[m_f], n_f, False, "counts_unsaturated"),
              _table(np.flatnonzero(m_q), ie[m_q] * n_t + tb[m_q], n_e * n_t, False, "counts_unsaturated")]  # fmt: skip
    acc1 = [np.zeros(n_f), np.zeros(n_e * n_t), np.zeros(good.size)]

    def put1(_start: int, outs: tuple) -> None:
        for a, o in zip(acc1, outs):
            a += o

    read_frames(master, _tasks(fr, sel), tables, workers, put1, log, "pass 1 (sampled scans)", detector=detector,
                saturation=saturation, count_max=True)  # fmt: skip
    prof, Q, at_max = acc1[0], acc1[1].reshape(n_e, n_t), acc1[2]
    dead = (at_max >= len(sel)) & good.ravel()
    if dead.any():
        log(f"dead pixels: {int(dead.sum())} at the largest value in every sampled frame, added to the mask")
        good = good & ~dead.reshape(shape)
        on = on & ~dead
    _, hw0 = ring_widths(prof, lo_f, PROFILE_STEP, tth_used_all)  # provisional: background from each window's edge

    # ---- the background of the sampled frames' profile
    tc = t0 + (np.arange(n_t) + 0.5) * BG_STEP
    tbo = np.where(on, tb, -1)
    N_t = np.bincount(tbo[tbo >= 0], minlength=n_t).astype(float)
    N_et = np.bincount((ie * n_t + tbo)[tbo >= 0], minlength=n_e * n_t).reshape(n_e, n_t).astype(float)
    Bm = spline_basis(t0, n_t, BG_STEP, bg_knot)
    half = round(BG_MEDIAN / BG_STEP)
    q_all = Q.sum(0, keepdims=True)
    used_i = np.argmin(np.abs(all_tth[:, None] - used[None]), 0)  # each ring used, among all the phase's

    def exclusion(w_used: np.ndarray) -> np.ndarray:  # the phase's rings: the used ones' windows, the widest elsewhere
        w = np.full(len(all_tth), w_used.max())
        w[used_i] = w_used
        out = np.zeros(n_t, bool)
        for t, wi in zip(all_tth, w):
            out |= np.abs(tc - t) < wi + BG_STEP
        return out

    def sampled_fit(base: np.ndarray, grow: int) -> tuple:
        support = (Bm * (N_t * ~base)[:, None]).sum(0)
        if np.any(support <= 0):
            k = np.flatnonzero(support <= 0)
            msg = (f"the background's splines {k.tolist()} (knots {bg_knot} deg apart from {t0:.3f} deg) have no "
                   "bin left between the phase's rings: use fewer rings or a smaller bg_knot")  # fmt: skip
            raise ValueError(msg)
        rel, poisson = profile_scatter(q_all[0], N_t, base, half)
        f = fit_profiles(q_all, N_t, Bm, 1.0 / np.maximum(N_t, 1.0), base, grow, half, rel)
        if f["empty"].any():
            msg = ("the sampled frames' background profile: the line exclusion left a spline without data; look at "
                   "the profile before using raw frames here (fewer rings, another bg_knot)")  # fmt: skip
            raise ValueError(msg)
        return np.maximum(f["coef"] @ Bm.T, 0.0)[0], rel, poisson, f

    # 1. the background with the provisional windows; 2. the tolerances net of it; 3. the background again, with them
    hw_used = hw0[ring_t["index"]]
    grow = int(np.ceil(hw_used.min() / BG_STEP))  # a line's own width: the narrowest ring's
    lbar, *_ = sampled_fit(exclusion(hw_used), grow)
    m_f = on & (fb >= 0) & (fb < n_f)
    N_f = np.bincount(fb[m_f], minlength=n_f).astype(float)
    tf = lo_f + (np.arange(n_f) + 0.5) * PROFILE_STEP
    off, hw = ring_widths(prof, lo_f, PROFILE_STEP, tth_used_all, background=N_f * np.interp(tf, tc, lbar))
    off, hw = off[ring_t["index"]], hw[ring_t["index"]]
    tol = np.abs(off) + hw if tth_tol is None else np.full(len(used), tth_tol)
    log(f"ring widths from {len(sel)} frames of {len(sel_scans)} scans, net of the fitted background: offset / "
        "half-width (95%) / tolerance, deg: "
        + "; ".join(f"{o:+.3f} / {w:.3f} / {t:.3f}" for o, w, t in zip(off, hw, tol))
        + " (net of each window's edge, as for sparse data: " + ", ".join(f"{w:.3f}" for w in hw_used) + ")")  # fmt: skip
    base = exclusion(tol)
    grow = int(np.ceil(tol.min() / BG_STEP))
    lbar, rel, poisson, first = sampled_fit(base, grow)
    log(f"sampled profile: scatter from bin to bin beyond Poisson {rel * 100:.2f}% (Poisson {poisson * 100:.2f}%); "
        f"{int(first['lines'][0])} bins of lines found, {first['kept'][0] * 100:.0f}% of bins kept")  # fmt: skip

    # ---- the cells
    n_r = len(used)
    n_c = n_r * n_e
    cell = np.where(on, ring_cells(tth, eta, used, tol, b_e, n_e), -1)
    flank = np.where(on, flank_cells(tth, eta, used, tol, all_tth, b_e, n_e), -1)
    mc = (cell >= 0) & (tbo >= 0)
    n_cell_t = np.bincount(cell[mc].astype(np.int64) * n_t + tbo[mc], minlength=n_c * n_t).reshape(n_c, n_t)
    n_cell = np.bincount(cell[cell >= 0], minlength=n_c).astype(float)
    n_flank = np.bincount(flank[flank >= 0], minlength=n_c).astype(float)
    if np.any((cell >= 0) & (tbo < 0)):
        msg = "a ring cell reaches outside the background's profile (the rings at the detector's edge?)"
        raise ValueError(msg)
    w_t = 1.0 / np.maximum(N_t * lbar, 1e-6)
    # each eta bin: the mean profile times a straight line in 2theta (raw-eta-shape)
    u = (tc - (t0 + 0.5 * n_t * BG_STEP)) / (0.5 * n_t * BG_STEP)
    Be = lbar[:, None] * np.stack([np.ones(n_t), u], 1)
    eta_fit = fit_profiles(Q, N_et, Be, 1.0 / np.maximum(N_et * lbar, 1e-6), base, grow, half, rel)
    R = eta_fit["coef"] @ Be.T
    no_data = eta_fit["empty"]
    R[no_data] = lbar  # no measured pixel off the rings in this eta bin: g = 1
    g = eta_shape(R, N_et)
    kern = jnp.asarray(cell_kernel(g, n_cell_t, n_e), jnp.float32)
    on_rings = n_cell_t.reshape(n_r, n_e, n_t).sum(0) > 0
    log(f"background profile: 2theta {t0:.3f} .. {t0 + n_t * BG_STEP:.3f} deg in {n_t} bins of {BG_STEP}, "
        f"{Bm.shape[1]} splines {bg_knot} deg apart, {base.mean() * 100:.0f}% of bins on the phase's rings; eta shape "
        f"from the sampled frames: g on the rings' pixels {g[on_rings].min():.3f} .. {g[on_rings].max():.3f}, "
        f"{int(no_data.sum())} eta bins without data off the rings (g = 1)")  # fmt: skip

    # ---- pass 2: every frame
    m_c, m_t, m_fl = cell >= 0, tbo >= 0, flank >= 0
    tables = [_table(np.flatnonzero(m_c), cell[m_c], n_c, True, "counts"),
              _table(np.flatnonzero(m_t), tbo[m_t], n_t, True, "counts_unsaturated"),
              _table(np.flatnonzero(m_fl), flank[m_fl], n_c, True, "counts")]  # fmt: skip
    if saturation is not None:
        tables.append(_table(np.flatnonzero(m_c), cell[m_c], n_c, True, "saturated"))
    C = np.zeros((n_fr, n_c), np.float32)
    P = np.zeros((n_fr, n_t), np.float32)
    FL = np.zeros((n_fr, n_c), np.float32)
    sat_frame, sat_cell, sat_n = [], [], []  # rare: kept as a list of (frame, cell, pixels)

    def put2(start: int, outs: tuple) -> None:
        m = len(outs[0])
        C[start : start + m], P[start : start + m], FL[start : start + m] = outs[0], outs[1], outs[2]
        if len(outs) > 3:
            f_, c_ = np.nonzero(outs[3])
            sat_frame.append(start + f_)
            sat_cell.append(c_)
            sat_n.append(outs[3][f_, c_])

    read_frames(master, _tasks(fr, np.flatnonzero(~skip)), tables, workers, put2, log, "pass 2 (every frame)",
                detector=detector, saturation=saturation)  # fmt: skip

    t1 = time.perf_counter()
    fit = fit_profiles(P, N_t, Bm, w_t, base, grow, half, rel, log=log)
    bad = np.flatnonzero(fit["empty"])
    if len(bad):  # a spline without data in a frame: the mean profile, scaled by one amplitude, instead
        amp = fit_profiles(P[bad], N_t, lbar[:, None], w_t, base, grow, half, rel)
        fit["coef"][bad] = amp["coef"] * np.linalg.lstsq(Bm, lbar, rcond=None)[0][None, :]
    fit["coef"][skip] = 0.0  # skipped frames: never read (their rows of P are zeros), and left out of the bins below
    log(f"background fits: {n_fr} frames, {time.perf_counter() - t1:.0f} s; a spline without data in "
        f"{fit['empty'].mean() * 100:.2f}% (those: the mean profile scaled); bins of lines per frame "
        f"{np.median(fit['lines']):.0f} (median), bins used {np.median(fit['kept']) * 100:.0f}%")  # fmt: skip

    # ---- the frames' bins
    with float64():
        o_lit = np.asarray(omega_bin(jnp.asarray(fr["omega"]), sc["om0"], b_o)).astype(np.int64)
        o_fit = np.asarray(omega_bin(jnp.asarray(fr["omega"]), sc["om0"], b_o * r_o)).astype(np.int64)
        n_os = max(1, round(n_o * b_o / sino_step))
        o_s = np.asarray(omega_bin(jnp.asarray(fr["omega"]), sc["om0"], sino_step)).astype(np.int64)
    k, n_O = fr["row"].astype(np.int64), n_o // r_o
    ok = k >= 0
    seg_lit = np.where(ok & (o_lit >= 0) & (o_lit < n_o), o_lit, -1)
    seg_fit = np.where(ok & (o_fit >= 0) & (o_fit < n_O), o_fit * n_k + k, -1)
    seg_s = np.where(ok & (o_s >= 0) & (o_s < n_os), o_s * n_k + k, -1)
    mon = np.ones(n_fr)
    if monitor:
        with h5py.File(master, "r") as h:
            vals = {gname: np.asarray(h[f"{gname}/measurement/{monitor}"][()], float) for gname in set(fr["group"])}
        m_raw = np.array([vals[gname][f] for gname, f in zip(fr["group"], fr["frame"])])
        if monitor_average == "scan":  # raw-monitor-scan: each scan's mean, flagged scans interpolated; no frame left out
            mon = frame_flux(m_raw, fr["scan"], ds["scans"], monitor, log)  # in the model's exposure; data stay counts
        else:
            good_f = m_raw > 0
            mon = np.where(good_f, m_raw / m_raw[good_f].mean(), 0.0)
            for s_ in (seg_lit, seg_fit, seg_s):
                s_[~good_f] = -1
            log(f"monitor {monitor}: flux per frame {mon[good_f].min():.3f} .. {mon[good_f].max():.3f} of the mean, in "
                f"the model's exposure (data stay counts); {int((~good_f).sum())} frames without flux left out")  # fmt: skip
    if skip.any():  # skipped frames: out of every bin and of the exposure, as frames without flux
        for s_ in (seg_lit, seg_fit, seg_s):
            s_[skip] = -1
        mon = np.where(skip, 0.0, mon)

    t1 = time.perf_counter()
    H_lit = np.zeros((n_o, n_c), np.float32)
    bg_lit = np.zeros((n_o, n_c), np.float32)
    H = np.zeros((n_O * n_k, n_c // r_e), np.float32)
    bg = np.zeros((n_O * n_k, n_c // r_e), np.float32)
    H_fl = np.zeros((n_O * n_k, n_c // r_e), np.float32)
    sino_net = np.zeros((n_os * n_k, 1), np.float32)
    ratio = np.where(n_flank > 0, n_cell / np.maximum(n_flank, 1.0), 0.0).astype(np.float32)
    Bj = jnp.asarray(Bm, jnp.float32)
    for s in range(0, n_fr, FIT_CHUNK):
        e_ = min(s + FIT_CHUNK, n_fr)
        L = jnp.asarray(fit["coef"][s:e_]) @ Bj.T
        b = np.asarray(cell_background(L, kern))
        c = C[s:e_]
        H_lit += bin_frames(c, seg_lit[s:e_], n_o)
        bg_lit += bin_frames(b, seg_lit[s:e_], n_o)
        H += bin_frames(merge_eta(c, n_r, n_e, r_e), seg_fit[s:e_], n_O * n_k)
        bg += bin_frames(merge_eta(b, n_r, n_e, r_e), seg_fit[s:e_], n_O * n_k)
        H_fl += bin_frames(merge_eta(FL[s:e_] * ratio, n_r, n_e, r_e), seg_fit[s:e_], n_O * n_k)
        sino_net += bin_frames((c - b).sum(1, keepdims=True), seg_s[s:e_], n_os * n_k)
    sat_bins = None
    if saturation is not None:
        f_ = np.concatenate(sat_frame) if sat_frame else np.zeros(0, np.int64)
        c_ = np.concatenate(sat_cell) if sat_cell else np.zeros(0, np.int64)
        seg = seg_fit[f_]
        ring_, e_ = c_ // n_e, (c_ % n_e) // r_e
        flat = ((ring_ * (n_e // r_e) + e_) * n_O + seg // n_k) * n_k + seg % n_k  # H[ring, eta, omega, row]
        sat_bins = np.unique(flat[seg >= 0]).astype(np.int64)
        n_sat = int(sum(x.sum() for x in sat_n))
        log(f"saturated (>= {saturation:g} counts): {n_sat} pixels in {len(sat_bins)} of the fit's bins")
    with float64():
        from .data import dty_offsets

        x_scan = np.zeros(np.shape(ds["omega"]))
        x_scan[fr["scan"], fr["index"]] = mon
        fdty = d["frame_dty"] if d["frame_dty"] is not None else ds["dty"]
        ddty, expo = dty_offsets(fdty, ds["omega"], ds["ybinedges"], d["gridstep"], sc["om0"], b_o * r_o, n_O,
                                 sc["dty0"], sc["ystep"], bin_dty, return_exposure=True,
                                 frame_weight=x_scan)  # fmt: skip
    log(f"binned: {time.perf_counter() - t1:.0f} s; background {bg.sum() / max(H.sum(), 1) * 100:.1f}% of the "
        f"rings' counts; flank estimate / model {H_fl.sum() / max(bg.sum(), 1):.3f}")  # fmt: skip
    return {"tol": tol, "offset": off, "half_width": hw, "good": good,
            "H_lit": to_histogram(H_lit, n_o, 1, n_r, n_e), "bg_lit": to_histogram(bg_lit, n_o, 1, n_r, n_e),
            "H": to_histogram(H, n_O, n_k, n_r, n_e // r_e), "bg": to_histogram(bg, n_O, n_k, n_r, n_e // r_e),
            "flank": to_histogram(H_fl, n_O, n_k, n_r, n_e // r_e), "H_sino": sino_net.reshape(n_os, n_k),
            "sino_step": float(n_o * b_o / n_os), "saturated": sat_bins, "ddty": ddty, "exposure": expo,
            "background": {"t0": t0, "step": BG_STEP, "knot": bg_knot, "basis": Bm, "coef": fit["coef"],
                           "exclude": base, "eta_shape": g, "n_t": N_t, "profile_frames": P,
                           "lines": fit["lines"], "empty": fit["empty"], "kept": fit["kept"], "scatter": rel,
                           "frame_scan": fr["scan"], "frame_index": fr["index"], "monitor": mon}}  # fmt: skip
