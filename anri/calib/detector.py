"""The detector stage's fit: the beam's spreads and the detector's point spread, from a calibrated crystal's spots.

(Theory page, detector: "The detector stage", :eq:`det-fit`, :eq:`det-rate`.)

Every spot of an undeformed crystal, calibrated first by a single rotation (UBI and centre), is rendered by
:func:`anri.fwd.render.render_peaks` in a window of raw frames and pixels around it, and the windows are fitted
together (Poisson). Shared: the bandwidth, the two convergences, the point spread (a core, a wing and the wing's
fraction) and the crystal's shape along the beam (a cube of known side: the turn of its faces about the one along a
crystal axis, and the beam's height in it). Each spot: its intensity, its background and a small shift of its centre
in (sc, fc, omega). Each spot's light comes from :data:`NODES` points along the beam's chord through the cube
(Gauss-Legendre: :eq:`det-spot-move`); the sensor's depth kernel and the distortion are the renderer's.

:func:`fit_spots` fits; :func:`peak_rate` predicts each spot's instantaneous peak rate (:eq:`det-rate`), from which
the stage keeps the spots inside the counter's linear range.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from anri.fwd.render import _peak_cov, render_peaks
from anri.geom.gonio import scan_to_sample

NODES = 4  # Gauss-Legendre points along the beam (moments of the chord's box exact to order 7)
SHARED = ("bandwidth", "ky", "kz", "core", "wing", "fraction", "turn", "height")
PER_SPOT = ("intensity", "background", "d_sc", "d_fc", "d_omega")
TOL = 1e-3  # the fit stops when a step gains less log-likelihood than this
CHUNK = 8  # spots per step of the likelihood's map (memory: the renderer's cells of CHUNK x NODES x 2 peaks)


def cube_normals(ubi: jax.Array, axis: int, turn: jax.Array) -> jax.Array:
    """Return the [3, 3] unit normals (columns) of a cube's faces in the sample frame.

    One is along the crystal's real-space axis ``axis`` (a row of the UBI), the others turned by ``turn`` (radians)
    about it from the next crystal axis.
    """
    n1 = ubi[axis] / jnp.linalg.norm(ubi[axis])
    m = ubi[(axis + 1) % 3] - jnp.dot(ubi[(axis + 1) % 3], n1) * n1
    m = m / jnp.linalg.norm(m)
    n2 = jnp.cos(turn) * m + jnp.sin(turn) * jnp.cross(n1, m)
    return jnp.stack([n1, n2, jnp.cross(n1, n2)], 1)


def cube_chord(o: jax.Array, b: jax.Array, normals: jax.Array, side: float) -> tuple:
    """Return where the line o + s b (o relative to the cube's centre) enters and leaves a cube: (s_in, s_out).

    The cube has this side and these face normals (columns); s_out <= s_in where the line misses it.
    """
    nb, no = normals.T @ b, normals.T @ o
    nb = jnp.where(nb >= 0, jnp.maximum(nb, 1e-12), jnp.minimum(nb, -1e-12))
    a, c = (-side / 2 - no) / nb, (side / 2 - no) / nb
    return jnp.max(jnp.minimum(a, c)), jnp.min(jnp.maximum(a, c))


def chord_nodes(omega: jax.Array, centre: jax.Array, normals: jax.Array, side: float, geom: dict,
                dty: float) -> tuple:  # fmt: skip
    """Return the beam's chord through the cube at each spot's omega, as :data:`NODES` Gauss-Legendre points.

    Returns
    -------
    tuple
        Points [n, NODES, 3] (sample frame) and their weights [n, NODES] (summing to the chord's length / its length:
        1 where the beam crosses the cube, 0 where it misses), and the chord's length [n]
    """
    x, w = np.polynomial.legendre.leggauss(NODES)

    def one(om: jax.Array) -> tuple:
        o = scan_to_sample(jnp.zeros(3), geom["frame"], om, dty)
        b = scan_to_sample(geom["k_in_lab"], geom["frame"], om, dty) - o
        s0, s1 = cube_chord(o - centre, b, normals, side)
        length = jnp.maximum(s1 - s0, 0.0)
        s = 0.5 * (s0 + s1) + 0.5 * length * jnp.asarray(x)
        return o + s[:, None] * b, jnp.asarray(w) / 2 * (length > 0), length

    return jax.vmap(one)(omega)


def _shared(theta: jax.Array) -> dict:
    """Return the shared parameters from the fit's vector.

    The sds of the bandwidth (d lambda / lambda), the convergences (rad) and the point spread's core and wing (px),
    the wing's fraction, the cube's turn (rad) and the beam's height in it (um).
    """
    e = jnp.exp(theta[:5])
    return {"bandwidth": e[0], "ky": e[1], "kz": e[2], "core": e[3], "wing": e[4],
            "fraction": jax.nn.sigmoid(theta[5]), "turn": theta[6], "height": theta[7]}  # fmt: skip


def _model_chunk(theta: jax.Array, spots: jax.Array, d: dict, c: dict, window: tuple, det_shape: tuple) -> jax.Array:
    """Return the expected counts [C, n_cells] of one chunk of spots (:eq:`det-fit`)."""
    p = _shared(theta)
    n = spots.shape[0]
    normals = cube_normals(d["ubi"], d["axis"], p["turn"])
    centre = d["centre"] + jnp.array([0.0, 0.0, 1.0]) * p["height"]
    pos, w, _ = chord_nodes(c["omega"], centre, normals, d["side"], d["geom"], d["dty"])
    ent = {"ubi": jnp.broadcast_to(d["ubi"], (n * NODES, 3, 3)), "pos": pos.reshape(-1, 3),
           "density": w.reshape(-1), "offset": jnp.repeat(spots[:, 2:5], NODES, 0)}  # fmt: skip
    e = jnp.arange(n * NODES)
    h = jnp.repeat(jnp.arange(n), NODES)
    br = jnp.repeat(c["branch"], NODES)
    org = tuple(jnp.repeat(x, NODES, 0) for x in c["origin"])
    g = {**d["geom"], "sig_wavelength": d["geom"]["wavelength"] * p["bandwidth"], "sig_ky": p["ky"],
         "sig_kz": p["kz"]}  # fmt: skip
    R = []
    for s in (p["core"], p["wing"]):
        v = render_peaks(e, h, br, ent, c["hkl"], jnp.ones(n), {**g, "sig_psf": s}, d["row"], window, det_shape,
                         org)[2]  # fmt: skip
        R.append(v.reshape(n, NODES, -1).sum(1))
    shape = (1 - p["fraction"]) * R[0] + p["fraction"] * R[1]
    return jnp.exp(spots[:, :1]) * shape + jnp.exp(spots[:, 1:2])


def _chunk_scores(theta: jax.Array, s: jax.Array, c: dict, n: jax.Array, good: jax.Array, d: dict, window: tuple,
                  det_shape: tuple) -> tuple:  # fmt: skip
    """Return one chunk's half deviance, and per spot its score [C, 13] and Fisher information [C, 13, 13].

    Over the shared parameters, then the spot's own (:data:`PER_SPOT`). Each cell's term is lam - n + n log(n / lam)
    (zero when lam = n: the same minimum as :eq:`det-fit`, on the scale of the number of cells); its derivative in a
    parameter p is (1 - n / lam) dlam/dp, and the Poisson Fisher information sum dlam/dp dlam/dq / lam. A spot's cells
    depend on its own parameters only, so one forward Jacobian over the shared ones and a shift of every spot's own
    gives every block.
    """
    ns = theta.shape[0]

    def model(z: jax.Array) -> jax.Array:
        return _model_chunk(z[:ns], s + z[ns:], d, c, window, det_shape)

    z = jnp.concatenate([theta, jnp.zeros(s.shape[1])])
    lam = jnp.maximum(model(z), 1e-12)
    J = jax.jacfwd(model)(z)  # [C, cells, ns + 5]
    nll = jnp.sum(jnp.where(good, lam - n + jax.scipy.special.xlogy(n, n) - n * jnp.log(lam), 0.0))
    r = jnp.where(good, 1.0 - n / lam, 0.0)
    w = jnp.where(good, 1.0 / lam, 0.0)
    return nll, jnp.einsum("jc,jck->jk", r, J), jnp.einsum("jc,jck,jcl->jkl", w, J, J)


def _solve(g: np.ndarray, F: np.ndarray, n_shared: int, mu: float) -> tuple:
    """Return the damped Fisher-scoring step (shared [n_shared], each spot's [N, 5]) and the shared Schur complement.

    g [N, n_shared + 5] and F [N, n_shared + 5, n_shared + 5] are each spot's score and information; the shared
    parameters' are the sums of their first n_shared. Each block's diagonal is raised by mu times itself
    (Levenberg-Marquardt). A spot's parameter that changes no cell (an omega offset of a spot crossing well inside one
    frame) has a zero row: the block's pseudo-inverse leaves it unmoved and uncoupled.
    """
    ns = n_shared
    A = F[:, :ns, :ns].sum(0)
    A = A + mu * np.diag(np.diag(A))
    B = F[:, ns:, :ns]  # [N, 5, ns]
    D = F[:, ns:, ns:]
    D = D + mu * np.eye(D.shape[1]) * np.diagonal(D, axis1=1, axis2=2)[:, None, :]
    Dinv = np.linalg.pinv(D, hermitian=True)
    gs = g[:, ns:]
    DB = Dinv @ B  # [N, 5, ns]
    S = A - np.einsum("jki,jkl->il", B, DB)
    rhs = g[:, :ns].sum(0) - np.einsum("jki,jk->i", DB, gs)
    dt = -np.linalg.pinv(S, hermitian=True) @ rhs  # a shared parameter that changes no cell is left unmoved
    ds = -np.einsum("jkl,jl->jk", Dinv, gs + B @ dt)
    return dt, ds, S


def _chunked(x: np.ndarray, n_chunks: int) -> np.ndarray:
    """[n, ...] padded (with copies of the first) to n_chunks x CHUNK and reshaped [n_chunks, CHUNK, ...]."""
    x = np.asarray(x)
    pad = n_chunks * CHUNK - len(x)
    return np.concatenate([x, np.repeat(x[:1], pad, 0)]).reshape(n_chunks, CHUNK, *x.shape[1:])


def _group(counts: np.ndarray, good: np.ndarray, spots: dict, idx: np.ndarray) -> dict:
    """One group's spots, chunked for :func:`_nll`; padded spots have no measured cells."""
    n_chunks = -(-len(idx) // CHUNK)
    real = np.zeros(n_chunks * CHUNK, bool)
    real[: len(idx)] = True
    real = real.reshape(n_chunks, CHUNK)
    chunk = {"hkl": _chunked(spots["hkl"][idx].astype(float), n_chunks),
             "branch": _chunked(spots["branch"][idx], n_chunks), "omega": _chunked(spots["omega"][idx], n_chunks),
             "origin": tuple(_chunked(np.asarray(x)[idx], n_chunks) for x in spots["origin"])}  # fmt: skip
    return {"window": tuple(counts.shape[1:]), "n": len(idx), "n_chunks": n_chunks, "real": real,
            "chunks": jax.tree_util.tree_map(jnp.asarray, chunk),
            "counts": jnp.asarray(_chunked(counts[idx].reshape(len(idx), -1).astype(float), n_chunks)),
            "good": jnp.asarray(_chunked(good[idx].reshape(len(idx), -1), n_chunks) & real[..., None])}  # fmt: skip


def fit_spots(groups: list, crystal: dict, geom: dict, row: dict, det_shape: tuple, start: dict,
              max_iter: int = 100, log: Callable | None = None) -> dict:  # fmt: skip
    """Fit the beam's spreads, the point spread and the crystal's chord to spots in windows of raw frames.

    (Theory page, detector: :eq:`det-fit`; "What the fit determines, and what it must be given".)

    Parameters
    ----------
    groups
        Groups of spots, each with its own window shape (e.g. spots crossing in a frame, and the slow ones near the
        rotation axis), each a dict: "counts" and "good" [n, F, S, W] (raw counts of each spot's window and which cells
        are measured: the detector's mask, frames in the scan), "hkl" [n, 3], "branch" [n] (0, 1: etasign +1, -1),
        "omega" [n] (degrees, where it diffracts: its chord's omega), its window's origin "origin" = (first frame [n]
        in the row's sorted order, first slow pixel [n, F], first fast pixel [n, F])
        (:func:`anri.fwd.render.render_peaks`), and optionally "use" [n], which spots to fit (default all)
    crystal
        "ubi" [3, 3], "centre" [3] (sample frame: the rotation's fitted position), "side" (um), "axis" (0, 1 or 2:
        the crystal axis normal to one of its faces) and "dty" (the rotation's)
    geom, row
        As :func:`anri.fwd.render.render_row`: the geometry with the sensor's kernel and the distortion (raw pixels),
        and a beam wide against the crystal (its chord stands for the pencil beam); the scan's frames
    det_shape
        (n_slow, n_fast)
    start
        Starting values of :data:`SHARED`: sds of the bandwidth (d lambda / lambda) and convergences (rad), core and
        wing (px), fraction, turn (rad), height (um)
    max_iter, log
        Fisher-scoring iterations (each one forward Jacobian of every window); progress messages

    Returns
    -------
    dict
        Each of :data:`SHARED` and its standard error (``<name>_se``); "correlation" [8, 8], of the shared parameters
        in the fit's own parametrisation (logs of the spreads, the fraction's logit), from the Fisher information at
        the optimum with each spot's parameters profiled out; per group "spots" [n, 5] (:data:`PER_SPOT`, NaN where
        not used) and "lam" [n, F, S, W] (the model); "nll" (the half deviance: the negative log-likelihood less its
        saturated value), "n_spots", "converged", "iterations"
    """
    log = log or (lambda m: None)
    d = {"ubi": jnp.asarray(crystal["ubi"]), "centre": jnp.asarray(crystal["centre"]), "side": float(crystal["side"]),
         "axis": int(crystal["axis"]), "dty": float(crystal["dty"]), "geom": geom, "row": row}  # fmt: skip
    idxs = [np.flatnonzero(np.ones(len(gr["hkl"]), bool) if gr.get("use") is None else gr["use"]) for gr in groups]
    data = tuple(_group(gr["counts"], gr["good"], gr, ix) for gr, ix in zip(groups, idxs))
    theta0 = np.array([np.log(start["bandwidth"]), np.log(start["ky"]), np.log(start["kz"]), np.log(start["core"]),
                       np.log(start["wing"]), np.log(start["fraction"] / (1 - start["fraction"])), start["turn"],
                       start["height"]])  # fmt: skip
    n_shared = len(theta0)
    @jax.jit
    def models(theta: jax.Array, sps: tuple) -> tuple:
        return tuple(jax.lax.map(lambda a, w=g["window"]: _model_chunk(theta, a[0], d, a[1], w, det_shape),
                                 (sp, g["chunks"])) for sp, g in zip(sps, data))  # fmt: skip

    # each spot's start: the background its counts' median, the intensity the rest over the unit-intensity model
    sp0 = []
    unit = models(jnp.asarray(theta0), tuple(jnp.zeros((g["n_chunks"], CHUNK, 5)) for g in data))
    for g, u in zip(data, unit):
        u = np.asarray(u).reshape(g["n_chunks"] * CHUNK, -1) - 1.0  # the background exp(0) = 1 removed
        cnt = np.asarray(g["counts"]).reshape(len(u), -1)
        gd = np.asarray(g["good"]).reshape(len(u), -1)
        bg = np.array([np.median(c[k]) if k.any() else 0.0 for c, k in zip(cnt, gd)])
        tot = np.array([max((c[k] - b).sum(), 1.0) for c, k, b in zip(cnt, gd, bg)])
        s = np.zeros((len(u), 5))
        s[:, 0] = np.log(tot / np.maximum(u.sum(1), 1e-30))
        s[:, 1] = np.log(np.maximum(bg, 1e-3))
        sp0.append(s.ravel())
    sps = tuple(jnp.asarray(x.reshape(g["n_chunks"], CHUNK, 5)) for x, g in zip(sp0, data))

    @jax.jit
    def scores(theta: jax.Array, sps: tuple) -> tuple:
        out = [jax.lax.map(lambda a, w=g["window"]: _chunk_scores(theta, a[0], a[1], a[2], a[3], d, w, det_shape),
                           (sp, g["chunks"], g["counts"], g["good"])) for sp, g in zip(sps, data)]  # fmt: skip
        nll = sum(jnp.sum(o[0]) for o in out)
        g = jnp.concatenate([o[1].reshape(-1, n_shared + 5) for o in out])
        F = jnp.concatenate([o[2].reshape(-1, n_shared + 5, n_shared + 5) for o in out])
        return nll, g, F

    def evaluate(theta: np.ndarray, sps: tuple) -> tuple:
        v, g, F = scores(jnp.asarray(theta), sps)
        return float(v), np.asarray(g), np.asarray(F)

    # Fisher scoring, Levenberg-Marquardt damped, each spot's parameters eliminated by the Schur complement: invariant
    # to each parameter's scale (a spot's intensity and offsets have curvatures from 1e3 to 1e9). Stops when a step
    # gains less than TOL in log-likelihood.
    theta = theta0.copy()
    nll, g, F = evaluate(theta, sps)
    mu, converged, it = 1e-3, False, 0
    while it < max_iter:
        it += 1
        dt, ds, _ = _solve(g, F, n_shared, mu)
        sps_new, k = [], 0
        for sp in sps:
            m = sp.shape[0] * CHUNK
            sps_new.append(sp + jnp.asarray(ds[k : k + m].reshape(sp.shape)))
            k += m
        trial = evaluate(theta + dt, tuple(sps_new))
        if not np.isfinite(trial[0]) or trial[0] >= nll:
            mu *= 10.0
            if mu > 1e8:
                break
            continue
        gain = nll - trial[0]
        theta, sps, (nll, g, F) = theta + dt, tuple(sps_new), trial
        mu = max(mu / 10.0, 1e-9)
        log(f"iteration {it}: half deviance {nll:.8g} (-{gain:.3g}), " + ", ".join(
            f"{k} {float(v):.4g}" for k, v in _shared(jnp.asarray(theta)).items()))  # fmt: skip
        if gain < TOL:
            converged = True
            break
    _, _, S = _solve(g, F, n_shared, 0.0)
    try:
        cov = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        cov = np.full((n_shared, n_shared), np.nan)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    corr = cov / np.outer(se, se)
    theta = jnp.asarray(theta)
    p = {k: float(v) for k, v in _shared(theta).items()}
    out = dict(p)
    for i, k in enumerate(SHARED):  # each value's standard error, from that of its parametrisation
        out[f"{k}_se"] = float(se[i] * (p[k] if i < 5 else p[k] * (1 - p[k]) if i == 5 else 1.0))
    lams = models(theta, sps)
    out["groups"] = []
    for gr, g, ix, sp, lam in zip(groups, data, idxs, sps, lams):
        per = np.full((len(gr["hkl"]), 5), np.nan)
        per[ix] = np.asarray(sp).reshape(-1, 5)[: g["n"]]
        per[:, :2] = np.exp(per[:, :2])
        full = np.full(gr["counts"].shape, np.nan)
        full[ix] = np.asarray(lam).reshape(-1, *g["window"])[: g["n"]]
        out["groups"].append({"spots": per, "lam": full})
    out.update({"correlation": corr, "nll": nll, "n_spots": int(sum(g["n"] for g in data)), "converged": converged,
                "iterations": it})  # fmt: skip
    log(f"{out['n_spots']} spots: " + ", ".join(f"{k} {p[k]:.4g} ({out[k + '_se']:.2g})" for k in SHARED)
        + f"; {'converged' if converged else 'not converged'} after {it} iterations")  # fmt: skip
    return out


def peak_rate(lam: np.ndarray, background: np.ndarray, sig_omega: np.ndarray, exposure: float,
              step: float) -> np.ndarray:  # fmt: skip
    """Each spot's instantaneous peak rate, counts per second in its brightest pixel (:eq:`det-rate`).

    Parameters
    ----------
    lam
        [n, F, S, W] the fitted model of each spot's window
    background
        [n] its fitted background per cell
    sig_omega
        [n] its omega spread from the beam, degrees (:func:`omega_spread`)
    exposure, step
        The frames' exposure (s) and omega step (degrees)
    """
    C = np.nanmax(np.nansum(lam - background[:, None, None, None], 1), (1, 2))
    sig_t = np.asarray(sig_omega) * exposure / step
    return C / (np.sqrt(2 * np.pi) * sig_t)


def omega_spread(ubi: np.ndarray, centre: np.ndarray, hkl: np.ndarray, branch: np.ndarray, geom: dict, dty: float,
                 bandwidth: float, ky: float, kz: float) -> np.ndarray:  # fmt: skip
    """Each spot's omega standard deviation (degrees) from the beam's spreads (:func:`anri.fwd.render._peak_cov`)."""
    g = {**geom, "sig_wavelength": geom["wavelength"] * bandwidth, "sig_ky": ky, "sig_kz": kz}
    es = jnp.asarray(1.0 - 2.0 * np.asarray(branch, float))
    cov = jax.jit(jax.vmap(lambda h, e: _peak_cov(jnp.asarray(ubi), jnp.asarray(centre), h, e, dty, g)))(
        jnp.asarray(hkl, float), es)  # fmt: skip
    return np.sqrt(np.asarray(cov)[:, 2])
