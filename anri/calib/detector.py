"""The detector stage's fit: the beam's spreads and the detector's point spread, from a calibrated crystal's spots.

(Theory page, detector: "The detector stage", :eq:`det-fit`, :eq:`det-rate`.)

Every spot of an undeformed crystal, calibrated first by a single rotation (UBI and centre), is rendered by
:func:`anri.fwd.render.render_peaks` in a window of raw frames and pixels around it, and the windows are fitted
together (Poisson). Shared: the bandwidth, the two convergences, the point spread (a core, a wing and the wing's
fraction) and the crystal's chord along the beam as a function of omega (its path length, any convex shape:
:func:`length_at`). Each spot: its intensity, its background and a small shift of its centre
in (sc, fc, omega). Each spot's light comes from :data:`NODES` points along the beam
(Gauss-Legendre over the chord: :eq:`det-spot-move`); the sensor's depth kernel and the distortion are the renderer's.

:func:`fit_spots` fits; :func:`peak_rate` predicts each spot's instantaneous peak rate (:eq:`det-rate`), from which
the stage keeps the spots inside the counter's linear range.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from anri.fwd.render import _peak_cov, render_peaks
from anri.geom.gonio import scan_to_sample

NODES = 4  # Gauss-Legendre points along the chord (the box's moments exact to order 7)
SHARED = ("bandwidth", "ky", "kz", "core", "wing", "fraction", "length")  # "length": the chord at each knot (um)
PER_SPOT = ("intensity", "background", "d_sc", "d_fc", "d_omega")
TOL = 5e-3  # the joint fit stops when its undamped step predicts less gain than this: every parameter within 0.1 SE (det-stop)
WARM_TOL, WARM_ITER = 1.0, 30  # the spots-only warm start: it stops at a gain below 1 in log-likelihood, or 30 steps
CHUNK = 8  # spots per step of the likelihood's map (memory: the renderer's cells of CHUNK x NODES x 2 peaks)


def length_at(omega: jax.Array, knots: jax.Array, log_length: jax.Array) -> jax.Array:
    """Return the crystal's chord along the beam (um) at each omega (degrees).

    Linear in log between the knots (increasing omegas, degrees: the scan's range, evenly), constant beyond the ends.
    One knot is one length at every omega (a crystal of circular section about the axis, or any crystal's mean).
    """
    if knots.shape[0] == 1:
        return jnp.broadcast_to(jnp.exp(log_length[0]), jnp.shape(omega))
    u = jnp.interp(omega, knots, jnp.arange(knots.shape[0], dtype=omega.dtype))
    i = jnp.clip(jnp.floor(u).astype(int), 0, knots.shape[0] - 2)
    f = u - i
    return jnp.exp((1 - f) * log_length[i] + f * log_length[i + 1])


def beam_nodes(omega: jax.Array, centre: jax.Array, length: jax.Array, geom: dict, dty: float) -> tuple:
    """Return the sources along the beam at each spot's omega, as :data:`NODES` Gauss-Legendre points.

    Uniform over a chord of ``length`` [n] (um) along the beam's line in the sample frame, centred where the line
    passes closest to ``centre`` (where along the beam is each spot's offset's: only the chord's length matters).

    Returns
    -------
    tuple
        Points [n, NODES, 3] (sample frame) and their weights [n, NODES] (summing to 1)
    """
    x, w = np.polynomial.legendre.leggauss(NODES)

    def one(om: jax.Array, L: jax.Array) -> tuple:
        o = scan_to_sample(jnp.zeros(3), geom["frame"], om, dty)
        b = scan_to_sample(geom["k_in_lab"], geom["frame"], om, dty) - o
        b = b / jnp.linalg.norm(b)
        s0 = jnp.dot(centre - o, b)
        return o + (s0 + 0.5 * L * jnp.asarray(x))[:, None] * b, jnp.asarray(w) / 2

    return jax.vmap(one)(omega, length)


def _shared(theta: jax.Array) -> dict:
    """Return the shared parameters from the fit's vector.

    The sds of the bandwidth (d lambda / lambda), the convergences (rad) and the point spread's core and wing (px),
    the wing's fraction, and the crystal's chord along the beam at each knot (um).
    """
    e = jnp.exp(theta[:5])
    return {"bandwidth": e[0], "ky": e[1], "kz": e[2], "core": e[3], "wing": e[4],
            "fraction": jax.nn.sigmoid(theta[5]), "length": jnp.exp(theta[6:])}  # fmt: skip


def _model_chunk(theta: jax.Array, spots: jax.Array, d: dict, c: dict, window: tuple, det_shape: tuple) -> jax.Array:
    """Return the expected counts [C, n_cells] of one chunk of spots (:eq:`det-fit`)."""
    p = _shared(theta)
    n = spots.shape[0]
    pos, w = beam_nodes(c["omega"], d["centre"], length_at(c["omega"], d["knots"], theta[6:]), d["geom"], d["dty"])
    ent = {"ubi": jnp.broadcast_to(d["ubi"], (n * NODES, 3, 3)), "pos": pos.reshape(-1, 3),
           "density": w.reshape(-1), "offset": jnp.repeat(spots[:, 2:5], NODES, 0)}  # fmt: skip
    e = jnp.arange(n * NODES)
    h = jnp.repeat(jnp.arange(n), NODES)
    br = jnp.repeat(c["branch"], NODES)
    org = tuple(jnp.repeat(x, NODES, 0) for x in c["origin"])
    g = {**d["geom"], "sig_wavelength": d["geom"]["wavelength"] * p["bandwidth"], "sig_ky": p["ky"],
         "sig_kz": p["kz"]}  # fmt: skip

    def rendered(s: jax.Array) -> jax.Array:
        v = render_peaks(e, h, br, ent, c["hkl"], jnp.ones(n), {**g, "sig_psf": s}, d["row"], window, det_shape,
                         org)[2]  # fmt: skip
        return v.reshape(n, NODES, -1).sum(1)

    R = jax.vmap(rendered)(jnp.stack([p["core"], p["wing"]]))  # batched, not looped: one copy of the renderer compiled
    shape = (1 - p["fraction"]) * R[0] + p["fraction"] * R[1]
    return jnp.exp(spots[:, :1]) * shape + jnp.exp(spots[:, 1:2])


def _chunk_scores(theta: jax.Array, s: jax.Array, c: dict, n: jax.Array, good: jax.Array, d: dict, window: tuple,
                  det_shape: tuple) -> tuple:  # fmt: skip
    """Return per spot its half deviance [C], score [C, 13] and Fisher information [C, 13, 13], and the model.

    Over the shared parameters, then the spot's own (:data:`PER_SPOT`). Each cell's term is lam - n + n log(n / lam)
    (zero when lam = n: the same minimum as :eq:`det-fit`, on the scale of the number of cells), computed as
    n (r - log1p(r)) with r = (lam - n) / n (lam where n = 0): its rounding is that of lam - n, not of n log n
    (:eq:`det-stop`); the spots' sums are added on the host in float64. Its derivative in a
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
    pos = n > 0
    rr = (lam - n) / jnp.where(pos, n, 1.0)
    dev = jnp.where(pos, n * (rr - jnp.log1p(rr)), lam)
    nll = jnp.sum(jnp.where(good, dev, 0.0), axis=1)
    r = jnp.where(good, 1.0 - n / lam, 0.0)
    w = jnp.where(good, 1.0 / lam, 0.0)
    return nll, jnp.einsum("jc,jck->jk", r, J), jnp.einsum("jc,jck,jcl->jkl", w, J, J), lam


def _solve(g: np.ndarray, F: np.ndarray, n_shared: int, mu: float, held: np.ndarray) -> tuple:
    """Return the damped Fisher-scoring step (shared [n_shared], each spot's [N, 5]) and the shared Schur complement.

    g [N, n_shared + 5] and F [N, n_shared + 5, n_shared + 5] are each spot's score and information; the shared
    parameters' are the sums of their first n_shared. Each block's diagonal is raised by mu times itself
    (Levenberg-Marquardt). A spot's parameter that the data do not place within its window (``held`` [N, 5],
    :func:`_held`) has its row and column zeroed: the block's pseudo-inverse leaves it unmoved and uncoupled.
    """
    ns = n_shared
    keep = np.concatenate([np.ones((len(g), ns), bool), ~held], 1)
    g = np.where(keep, g, 0.0)
    F = np.where(keep[:, :, None] & keep[:, None, :], F, 0.0)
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
    return dt, np.where(held, 0.0, ds), S  # exactly unmoved (the pseudo-inverse leaves rounding there)


def _held(F: np.ndarray, span: np.ndarray) -> np.ndarray:
    """Return [N, 5]: which of each spot's parameters to hold.

    Its offsets (sc, fc, omega) whose information F [N, 5, 5] puts their standard error, the others held, beyond the
    window's span [N, 3] in that coordinate (theory page, detector, after :eq:`det-stop`).
    """
    held = np.zeros((len(F), 5), bool)
    held[:, 2:] = np.diagonal(F, axis1=1, axis2=2)[:, 2:] * span**2 < 1.0
    return held


def _rounding_floor(F: np.ndarray, held: np.ndarray, x: np.ndarray, u: float) -> float:
    """Return the half deviance's rounding floor (theory page, detector, after :eq:`det-stop`).

    Each spot's centre, computed at its absolute position x [N, 3] (slow and fast pixel, omega in degrees) to a
    relative rounding u, moves by u x, which changes the half deviance by the sum of F_kk (u x_k)^2 / 2 over its
    offsets not held (F [N, 5, 5] each spot's information).
    """
    Fd = np.diagonal(F, axis1=1, axis2=2)[:, 2:]
    return float(0.5 * np.sum(np.where(held[:, 2:], 0.0, Fd * (u * x) ** 2)))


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


# the shared values a fit may hold, by name, as rows of theta (SHARED's order); "length" is every knot's chord
HOLD = {"bandwidth": slice(0, 1), "convergence": slice(1, 3), "psf": slice(3, 6), "length": slice(6, None)}


def parametrisation(n_shared: int, one_convergence: bool = False, hold: tuple = ()) -> np.ndarray:
    """Return P, the shared parameters theta [n_shared] as P times those fitted: theta = theta0 + P dphi.

    One convergence makes the logs of ky and kz one fitted parameter; each held value (:data:`HOLD`) has no fitted
    parameter, so a step leaves it at its start.
    """
    P = np.eye(n_shared)
    if one_convergence:
        P[2, 1] = 1.0
        P = np.delete(P, 2, axis=1)
    rows = [i for h in hold for i in range(n_shared)[HOLD[h]]]
    return P[:, ~np.any(P[rows] != 0, axis=0)] if rows else P


def fit_spots(groups: list, crystal: dict, geom: dict, row: dict, det_shape: tuple, start: dict,
              knots: int = 25, max_iter: int = 100, one_convergence: bool = False, hold: tuple = (),
              log: Callable | None = None) -> dict:  # fmt: skip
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
        "ubi" [3, 3], "centre" [3] (sample frame: the rotation's fitted position) and "dty" (the rotation's)
    geom, row
        As :func:`anri.fwd.render.render_row`: the geometry with the sensor's kernel and the distortion (raw pixels),
        and a beam wide against the crystal (its chord stands for the pencil beam); the scan's frames
    det_shape
        (n_slow, n_fast)
    start
        Starting values of :data:`SHARED`: sds of the bandwidth (d lambda / lambda) and convergences (rad), core and
        wing (px), fraction, and the chord along the beam (um: one number, or one per knot)
    knots
        Knots of the chord along the beam in omega, evenly over the scan's range (:func:`length_at`)
    one_convergence
        Fit one convergence for both directions (ky = kz, started at their starts' geometric mean): the optics'
        whole-beam spread when a round lens is filled alike in both (theory page, detector: "What the fit
        determines, and what it must be given")
    hold
        Shared values held at their starts, of :data:`HOLD`: "bandwidth", "convergence", "psf" (fitted on another
        rotation: theory page, parameters, "Partners and held values"), "length" (the chord at every knot, at
        ``start["length"]``: theory page, detector, "The detector stage"); their standard errors are 0
    max_iter, log
        Fisher-scoring iterations of the joint fit (each one forward Jacobian of every window), after a warm start of
        each spot's own parameters (at most :data:`WARM_ITER`); progress messages

    Returns
    -------
    dict
        Each of :data:`SHARED` and its standard error (``<name>_se``; "length" [knots] the chord along the beam at
        each knot, at omega "knots" degrees); "correlation" [6 + knots, 6 + knots], of the shared parameters in the fit's
        own parametrisation (logs of the spreads and lengths, the fraction's logit), from the Fisher information at
        the optimum with each spot's parameters profiled out; per group "spots" [n, 5] (:data:`PER_SPOT`, NaN where
        not used) and "lam" [n, F, S, W] (the model); "nll" (the half deviance: the negative log-likelihood less its
        saturated value), "n_spots", "converged" and "reason" (why it stopped), "decrement" (the gain the last
        undamped step predicted) and "floor" (the half deviance's rounding there: :eq:`det-stop`), "n_held" (spots'
        offsets held: not placed within their windows), "iterations"
    """
    log = log or (lambda m: None)
    om = np.asarray(row["omega_sorted"])
    knot_omega = np.linspace(om.min(), om.max(), knots)
    # the arrays enter the jitted functions as arguments, never as constants of their closures: XLA folds constants
    # at compile time, and the distortion maps (72 MB) and the windows took the compile from minutes to far longer;
    # the scan's row too (its omega edges were fused as constants into many of XLA:GPU's kernels)
    spatial = geom.get("spatial")
    geom_s = {k: v for k, v in geom.items() if k != "spatial"}

    def with_arrays(big: tuple) -> dict:
        g = geom_s if big[0] is None else {**geom_s, "spatial": big[0]}
        return {"ubi": big[1], "centre": big[2], "dty": float(crystal["dty"]), "geom": g, "row": big[5],
                "knots": big[3]}  # fmt: skip
    # every spot is kept and those not used are masked (no measured cells: no information, left unmoved), so the
    # shapes, and with them the compiled program, are the same whichever spots are used: a refit of fewer spots comes
    # from the compilation cache
    uses = [np.ones(len(gr["hkl"]), bool) if gr.get("use") is None else np.asarray(gr["use"], bool) for gr in groups]
    data = tuple(_group(gr["counts"], np.asarray(gr["good"], bool) & u[:, None, None, None], gr,
                        np.arange(len(gr["hkl"]))) for gr, u in zip(groups, uses))  # fmt: skip
    theta0 = np.array([np.log(start["bandwidth"]), np.log(start["ky"]), np.log(start["kz"]), np.log(start["core"]),
                       np.log(start["wing"]), np.log(start["fraction"] / (1 - start["fraction"])),
                       *np.log(np.broadcast_to(start["length"], (knots,)))])  # fmt: skip
    n_shared = len(theta0)
    unknown = set(hold) - set(HOLD)
    if unknown or (one_convergence and "convergence" in hold):
        msg = f"hold: {sorted(unknown)} not of {sorted(HOLD)}" if unknown else "one_convergence with the convergence held"
        raise ValueError(msg)
    # the fitted parameters: theta = theta0 + P dphi; one convergence makes ky's and kz's logs one parameter
    if one_convergence:
        theta0[1] = theta0[2] = 0.5 * (theta0[1] + theta0[2])
    P = parametrisation(n_shared, one_convergence, tuple(hold))
    n_fit = P.shape[1]
    T = np.zeros((n_shared + 5, n_fit + 5))
    T[:n_shared, :n_fit] = P
    T[n_shared:, n_fit:] = np.eye(5)
    big = (None if spatial is None else tuple(jnp.asarray(x) for x in spatial), jnp.asarray(crystal["ubi"]),
           jnp.asarray(crystal["centre"]), jnp.asarray(knot_omega),
           tuple((g["chunks"], g["counts"], g["good"]) for g in data),
           {k: jnp.asarray(v) for k, v in row.items()})  # fmt: skip

    @jax.jit
    def _scores(theta: jax.Array, sps: tuple, big: tuple) -> tuple:
        d = with_arrays(big)
        out = [jax.lax.map(lambda a, w=g["window"]: _chunk_scores(theta, a[0], a[1], a[2], a[3], d, w, det_shape),
                           (sp, *arr)) for sp, g, arr in zip(sps, data, big[4])]  # fmt: skip
        nll = jnp.concatenate([o[0].reshape(-1) for o in out])
        g = jnp.concatenate([o[1].reshape(-1, n_shared + 5) for o in out])
        F = jnp.concatenate([o[2].reshape(-1, n_shared + 5, n_shared + 5) for o in out])
        return nll, g, F, tuple(o[3] for o in out)

    def evaluate(theta: np.ndarray, sps: tuple) -> tuple:
        v, g, F, lams = _scores(jnp.asarray(theta), sps, big)
        g, F = np.asarray(g) @ T, T.T @ np.asarray(F) @ T  # the score and information of the fitted parameters
        return float(np.sum(np.asarray(v, np.float64))), g, F, lams

    # each spot's start: the background its counts' median, the intensity the rest over the unit-intensity model (one
    # evaluation of the same program the fit uses: no second one to compile)
    sp0 = []
    unit = evaluate(theta0, tuple(jnp.zeros((g["n_chunks"], CHUNK, 5)) for g in data))[3]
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
    # each spot's window in its offsets (sc, fc, omega): pixels, pixels and the window's frames in degrees
    step = float(np.median(np.abs(np.diff(om)))) if len(om) > 1 else 1.0
    # and its centre's absolute position (slow and fast pixel, omega), which the model's rounding is relative to
    xabs = np.concatenate([_chunked(np.stack([np.asarray(gr["origin"][1])[:, g["window"][0] // 2] + g["window"][1] / 2,
                                              np.asarray(gr["origin"][2])[:, g["window"][0] // 2] + g["window"][2] / 2,
                                              np.abs(np.asarray(gr["omega"], float))], 1), g["n_chunks"]).reshape(-1, 3)
                           for gr, g in zip(groups, data)])  # fmt: skip
    span = np.concatenate([np.broadcast_to([g["window"][1], g["window"][2], g["window"][0] * step],
                                           (g["n_chunks"] * CHUNK, 3)) for g in data]).astype(float)  # fmt: skip

    # Fisher scoring, Levenberg-Marquardt damped, each spot's parameters eliminated by the Schur complement: invariant
    # to each parameter's scale (a spot's intensity and offsets have curvatures from 1e3 to 1e9). The joint fit stops
    # when the undamped step's predicted gain is below TOL (:eq:`det-stop`); the warm start, only a start (the joint
    # fit moves every spot's parameters too), at a gain below WARM_TOL or WARM_ITER steps
    theta = theta0.copy()
    nll, g, F, lams = evaluate(theta, sps)
    it, converged, reason, decrement, floor = 0, False, "", np.nan, np.nan  # max_iter bounds the joint phase
    u = float(np.finfo(np.asarray(lams[0]).dtype).eps) / 2  # the model's unit roundoff: float32 unless under x64
    # first each spot's own parameters with the shared ones held (their starts are rough: a joint step from there
    # moves the shared ones to make up for them), then all together
    for joint in (False, True):
        mu, k_phase = 1e-3, 0
        reason = f"{max_iter} iterations" if joint else ""
        while (k_phase < max_iter) if joint else (k_phase < WARM_ITER):
            held = _held(F[:, n_fit:, n_fit:], span)
            if joint:
                dt, ds, _ = _solve(g, F, n_fit, 0.0, held)
                decrement = -0.5 * (g[:, :n_fit].sum(0) @ dt + np.sum(g[:, n_fit:] * ds))
                floor = _rounding_floor(F[:, n_fit:, n_fit:], held, xabs, u)
                if decrement < max(TOL, floor):  # below the floor no step can be seen to gain
                    converged = True
                    reason = (f"predicted gain {decrement:.2g} below {TOL:g}" if decrement < TOL else
                              f"predicted gain {decrement:.2g} below the model's rounding {floor:.2g}")  # fmt: skip
                    break
            k_phase += 1
            it += 1
            dt, ds, _ = _solve(g, F, n_fit, mu, held)
            dt = P @ dt
            if not joint:
                Fs = F[:, n_fit:, n_fit:] * ~held[:, :, None] * ~held[:, None, :]
                Fs = Fs + mu * np.eye(5) * np.diagonal(Fs, axis1=1, axis2=2)[:, None, :]
                ds = -np.einsum("jkl,jl->jk", np.linalg.pinv(Fs, hermitian=True), np.where(held, 0.0, g[:, n_fit:]))
                ds = np.where(held, 0.0, ds)
                dt = np.zeros_like(dt)
            sps_new, k = [], 0
            for sp in sps:
                m = sp.shape[0] * CHUNK
                sps_new.append(sp + jnp.asarray(ds[k : k + m].reshape(sp.shape)))
                k += m
            trial = evaluate(theta + dt, tuple(sps_new))
            # a step to where the score or the information is not finite (a spread driven towards zero, its log to
            # minus infinity) is refused like one that loses likelihood
            finite = np.isfinite(trial[0]) and np.all(np.isfinite(trial[1])) and np.all(np.isfinite(trial[2]))
            if not finite or trial[0] >= nll:
                mu *= 10.0
                if mu > 1e8:
                    reason = "no step lowers the half deviance" + (
                        f" (predicted gain {decrement:.2g}, the model's rounding {floor:.2g})" if joint else "")
                    break
                continue
            gain = nll - trial[0]
            theta, sps, (nll, g, F, lams) = theta + dt, tuple(sps_new), trial
            mu = max(mu / 10.0, 1e-9)
            log(f"iteration {it}{'' if joint else ' (spots only)'}: half deviance {nll:.8g} (-{gain:.3g}), " + ", ".join(
                f"{k} {float(v):.4g}" if v.ndim == 0 else f"{k} {np.round(np.asarray(v), 1)}"
                for k, v in _shared(jnp.asarray(theta)).items()))  # fmt: skip
            if not joint and gain < WARM_TOL:
                break
    held = _held(F[:, n_fit:, n_fit:], span)
    _, _, S = _solve(g, F, n_fit, 0.0, held)
    try:
        cov = P @ np.linalg.inv(S) @ P.T
    except np.linalg.LinAlgError:
        cov = np.full((n_shared, n_shared), np.nan)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(se, se)  # NaN in a held value's row and column
    theta = jnp.asarray(theta)
    p = {k: np.asarray(v, np.float64) for k, v in _shared(theta).items()}
    out: dict = {k: float(v) if v.ndim == 0 else v for k, v in p.items()}
    for i, k in enumerate(SHARED[:6]):  # each value's standard error, from that of its parametrisation
        out[f"{k}_se"] = float(se[i] * (p[k] if i < 5 else p[k] * (1 - p[k])))
    out["length_se"] = se[6:] * p["length"]
    out["knots"] = knot_omega
    out["groups"] = []
    for gr, g, u, sp, lam in zip(groups, data, uses, sps, lams):
        per = np.asarray(sp).reshape(-1, 5)[: g["n"]].copy()
        per[:, :2] = np.exp(per[:, :2])
        per[~u] = np.nan
        full = np.asarray(lam).reshape(-1, *g["window"])[: g["n"]].copy()
        full[~u] = np.nan
        out["groups"].append({"spots": per, "lam": full})
    out.update({"correlation": corr, "nll": nll, "n_spots": int(sum(u.sum() for u in uses)), "converged": converged,
                "reason": reason, "decrement": float(decrement), "floor": float(floor),
                "n_held": int(held.sum()), "iterations": it})  # fmt: skip
    log(f"{out['n_spots']} spots: " + ", ".join(f"{k} {out[k]:.4g} ({out[k + '_se']:.2g})" for k in SHARED[:6])
        + f", length {np.round(out['length'], 1)} um; {'converged' if converged else 'not converged'} after {it} "
        f"iterations: {reason}; {int(held.sum())} offsets held")  # fmt: skip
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


def quasi_continuous(mode: str | None) -> bool | None:
    """Whether a filling mode is quasi-continuous for a photon counter (theory page, detector: "The detector stage").

    Uniform, 7/8+1 and the 28 x 12 + 1 hybrid (bunches 2.84 ns apart in their trains): True. The 16- and 4-bunch
    modes, where a pixel counts at most once per bunch: False. Anything else, or None (not recorded): None, unknown.
    """
    if mode is None:
        return None
    m = re.sub(r"\s+", " ", mode.lower().replace("\u00d7", "x"))
    if re.search(r"\b(4|16)[ -]?bunch", m):
        return False
    if "uniform" in m or "7/8" in m or "hybrid" in m or re.search(r"\b28 ?x ?12\b", m):
        return True
    return None


def below_rate(rate: np.ndarray, max_rate: float) -> tuple:
    """Choose the spots the detector stage fits again: those with a prediction (:eq:`det-rate`) below max_rate.

    Returns ``(use, none)``: ``use`` the spots whose predicted rate is positive, finite and below ``max_rate``,
    ``none`` those with no prediction (the model leaves the window dark: a rate at or below zero, or not finite).
    """
    rate = np.asarray(rate, float)
    none = ~(np.isfinite(rate) & (rate > 0))
    return ~none & (rate < max_rate), none


def omega_spread(ubi: np.ndarray, centre: np.ndarray, hkl: np.ndarray, branch: np.ndarray, geom: dict, dty: float,
                 bandwidth: float, ky: float, kz: float) -> np.ndarray:  # fmt: skip
    """Each spot's omega standard deviation (degrees) from the beam's spreads (:func:`anri.fwd.render._peak_cov`)."""
    g = {**geom, "sig_wavelength": geom["wavelength"] * bandwidth, "sig_ky": ky, "sig_kz": kz}
    es = jnp.asarray(1.0 - 2.0 * np.asarray(branch, float))
    cov = jax.jit(jax.vmap(lambda h, e: _peak_cov(jnp.asarray(ubi), jnp.asarray(centre), h, e, dty, g)))(
        jnp.asarray(hkl, float), es)  # fmt: skip
    return np.sqrt(np.asarray(cov)[:, 2])
