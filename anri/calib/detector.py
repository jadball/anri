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

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from anri.fwd.render import _peak_cov, render_peaks
from anri.geom.gonio import scan_to_sample

NODES = 4  # Gauss-Legendre points along the chord (the box's moments exact to order 7)
SHARED = ("bandwidth", "ky", "kz", "core", "wing", "fraction", "length")  # "length": the chord at each knot (um)
PER_SPOT = ("intensity", "background", "d_sc", "d_fc", "d_omega")
TOL = 1e-3  # the fit stops when a step gains less log-likelihood than this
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
    """Return one chunk's half deviance, per spot its score [C, 13] and Fisher information [C, 13, 13], and the model.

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
    sat = jax.scipy.special.xlogy(jnp.maximum(n, 0.0), jnp.maximum(n, 0.0))  # n < 0: photon-equivalent ADU (det-quasi)
    nll = jnp.sum(jnp.where(good, lam - n + sat - n * jnp.log(lam), 0.0))
    r = jnp.where(good, 1.0 - n / lam, 0.0)
    w = jnp.where(good, 1.0 / lam, 0.0)
    return nll, jnp.einsum("jc,jck->jk", r, J), jnp.einsum("jc,jck,jcl->jkl", w, J, J), lam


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


def quasi_counts(y: np.ndarray, a: float, b: float) -> np.ndarray:
    """Return ADU as photon-equivalent counts, whose Poisson likelihood is the quasi-likelihood of V = a mu + b.

    (Theory page, detector: :eq:`det-quasi`.) ``y`` the pixel values (ADU), ``a`` the variance's slope (ADU) and ``b``
    its intercept (ADU^2). :func:`adu` is the inverse, for the model.
    """
    return np.asarray(y) / a + b / a**2


def adu(lam: np.ndarray, a: float, b: float) -> np.ndarray:
    """Return photon-equivalent counts (a model's) as ADU: the inverse of :func:`quasi_counts` (:eq:`det-quasi`)."""
    return a * np.asarray(lam) - b / a


def photon_transfer(y: np.ndarray, mu: np.ndarray, start: tuple, n_iter: int = 20) -> tuple:
    """Fit the variance's slope and intercept, V = a mu + b, to the squared residuals of a fitted model, in ADU.

    (Theory page, detector: "An integrating detector", :eq:`det-adu-flat`.) Least squares of (y - mu)^2 on (mu, 1),
    weighted by 1 / V^2, V from the last iteration's (a, b) (from ``start`` first); it stops when (a, b) change by
    less than 1e-6 of themselves.

    Parameters
    ----------
    y, mu
        [n] the measured cells and the model's mean there (ADU)
    start
        (a, b): the first weights' variance

    Returns
    -------
    tuple
        (a, b) and their standard errors (a Gaussian residual's: Var(r^2) = 2 V^2)
    """
    y, mu = np.asarray(y, np.float64), np.asarray(mu, np.float64)
    r2 = (y - mu) ** 2
    X = np.stack([mu, np.ones_like(mu)], 1)
    ab = np.asarray(start, np.float64)
    cov = np.full((2, 2), np.nan)
    for _ in range(n_iter):
        V = X @ ab
        w = 1.0 / np.maximum(V, 1e-6 * np.median(np.abs(V))) ** 2  # a cell where V <= 0 weighed as a near-zero V
        A = X.T @ (w[:, None] * X)
        new = np.linalg.solve(A, X.T @ (w * r2))
        cov = 2.0 * np.linalg.inv(A)
        done = np.all(np.abs(new - ab) <= 1e-6 * np.abs(new))
        ab = new
        if done:
            break
    return (float(ab[0]), float(ab[1])), (float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1])))


def sandwich(g: np.ndarray, F: np.ndarray, n_shared: int) -> np.ndarray:
    """Return the shared parameters' robust covariance, the sandwich over spots (:eq:`det-sandwich`).

    g [N, n_shared + k] and F [N, n_shared + k, n_shared + k] are each spot's score and information (shared first, then
    its own k), as :func:`_solve` takes them. Each spot's own parameters are eliminated: S is the Schur complement and
    each spot's score u_shared - B^T D^-1 u_own; a spot with no information adds nothing.
    """
    ns = n_shared
    B = F[:, ns:, :ns]
    Dinv = np.linalg.pinv(F[:, ns:, ns:], hermitian=True)
    DB = Dinv @ B
    S = F[:, :ns, :ns].sum(0) - np.einsum("jki,jkl->il", B, DB)
    u = g[:, :ns] - np.einsum("jki,jk->ji", DB, g[:, ns:])
    Sinv = np.linalg.inv(S)
    return Sinv @ (u.T @ u) @ Sinv


def _parameter_map(theta0: np.ndarray, one_convergence: bool, fixed: dict) -> tuple:
    """Return the start of the shared parameters and the map P from the fitted ones (theta = theta0 + P dphi).

    One convergence ties ky's log to kz's (both start at their mean); a fixed parameter is set to its value and has no
    column, so no step moves it.
    """
    bad = set(fixed) - set(SHARED[:6])
    if bad:
        msg = f"cannot fix {sorted(bad)}: only {list(SHARED[:6])}"
        raise ValueError(msg)
    if one_convergence and len({"ky", "kz"} & set(fixed)) == 1:
        msg = "one convergence ties ky to kz: fix both or neither"
        raise ValueError(msg)
    out = [k for k, v in fixed.items() if not (0 < v < 1 if k == "fraction" else v > 0)]
    if out:
        msg = f"fixed {out} out of range: spreads > 0, the fraction in (0, 1)"
        raise ValueError(msg)
    theta0 = np.array(theta0, float)
    P = np.eye(len(theta0))
    if one_convergence:
        theta0[1] = theta0[2] = 0.5 * (theta0[1] + theta0[2])
        P[2, 1] = 1.0
        P = np.delete(P, 2, axis=1)
    for k, v in fixed.items():
        i = SHARED.index(k)
        theta0[i] = np.log(v / (1 - v)) if k == "fraction" else np.log(v)
    held = [SHARED.index(k) for k in fixed]
    return theta0, (P[:, ~np.any(P[held] != 0, axis=0)] if held else P)


def fit_spots(groups: list, crystal: dict, geom: dict, row: dict, det_shape: tuple, start: dict,
              knots: int = 25, max_iter: int = 100, one_convergence: bool = False, fixed: dict | None = None,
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
    fixed
        Shared parameters held at given values, not fitted: names of :data:`SHARED` but "length", in the units of
        ``start`` (e.g. the bandwidth and convergences carried over from another detector's fit of the same beam).
        Their standard errors are 0 and their correlations NaN. With ``one_convergence``, ky and kz are fixed both
        or neither
    max_iter, log
        Fisher-scoring iterations of the joint fit (each one forward Jacobian of every window), after a warm start of
        each spot's own parameters (at most :data:`WARM_ITER`); progress messages

    Returns
    -------
    dict
        Each of :data:`SHARED` and its standard error (``<name>_se``; "length" [knots] the chord along the beam at
        each knot, at omega "knots" degrees); "correlation" [6 + knots, 6 + knots], of the shared parameters in the fit's
        own parametrisation (logs of the spreads and lengths, the fraction's logit), from the Fisher information at
        the optimum with each spot's parameters profiled out; the same from the sandwich over spots
        (``<name>_se_robust``, "correlation_robust": :func:`sandwich`, :eq:`det-sandwich`); per group "spots" [n, 5] (:data:`PER_SPOT`, NaN where
        not used) and "lam" [n, F, S, W] (the model); "nll" (the half deviance: the negative log-likelihood less its
        saturated value), "n_spots", "converged", "iterations", "fixed" (the names held)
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
    fixed = dict(fixed or {})
    theta0, P = _parameter_map(theta0, one_convergence, fixed)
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
        nll = sum(jnp.sum(o[0]) for o in out)
        g = jnp.concatenate([o[1].reshape(-1, n_shared + 5) for o in out])
        F = jnp.concatenate([o[2].reshape(-1, n_shared + 5, n_shared + 5) for o in out])
        return nll, g, F, tuple(o[3] for o in out)

    def evaluate(theta: np.ndarray, sps: tuple) -> tuple:
        v, g, F, lams = _scores(jnp.asarray(theta), sps, big)
        g, F = np.asarray(g) @ T, T.T @ np.asarray(F) @ T  # the score and information of the fitted parameters
        return float(v), g, F, lams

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


    # Fisher scoring, Levenberg-Marquardt damped, each spot's parameters eliminated by the Schur complement: invariant
    # to each parameter's scale (a spot's intensity and offsets have curvatures from 1e3 to 1e9). Stops when a step
    # gains less than TOL in log-likelihood; the warm start, only a start (the joint fit moves every spot's parameters
    # too), at WARM_TOL or WARM_ITER: a few spots with weakly determined offsets can creep for many steps.
    theta = theta0.copy()
    nll, g, F, lams = evaluate(theta, sps)
    it, converged = 0, False  # it counts both phases; max_iter bounds the joint one
    # first each spot's own parameters with the shared ones held (their starts are rough: a joint step from there
    # moves the shared ones to make up for them), then all together
    for joint in (False, True):
        mu, done, k_phase = 1e-3, False, 0
        while (k_phase < max_iter) if joint else (k_phase < WARM_ITER):
            k_phase += 1
            it += 1
            dt, ds, _ = _solve(g, F, n_fit, mu)
            dt = P @ dt
            if not joint:
                ds = -np.einsum("jkl,jl->jk", np.linalg.pinv(F[:, n_fit:, n_fit:] + mu * np.eye(5) * np.diagonal(
                    F[:, n_fit:, n_fit:], axis1=1, axis2=2)[:, None, :], hermitian=True), g[:, n_fit:])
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
                    break
                continue
            gain = nll - trial[0]
            theta, sps, (nll, g, F, lams) = theta + dt, tuple(sps_new), trial
            mu = max(mu / 10.0, 1e-9)
            log(f"iteration {it}{'' if joint else ' (spots only)'}: half deviance {nll:.8g} (-{gain:.3g}), " + ", ".join(
                f"{k} {float(v):.4g}" if v.ndim == 0 else f"{k} {np.round(np.asarray(v), 1)}"
                for k, v in _shared(jnp.asarray(theta)).items()))  # fmt: skip
            if gain < (TOL if joint else WARM_TOL):
                done = True
                break
        converged = done and joint
    _, _, S = _solve(g, F, n_fit, 0.0)
    try:
        cov = P @ np.linalg.inv(S) @ P.T
    except np.linalg.LinAlgError:
        cov = np.full((n_shared, n_shared), np.nan)
    try:
        cov_r = P @ sandwich(g, F, n_fit) @ P.T
    except np.linalg.LinAlgError:
        cov_r = np.full((n_shared, n_shared), np.nan)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    se_r = np.sqrt(np.clip(np.diag(cov_r), 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(se, se)  # NaN for a fixed parameter (0 / 0)
        corr_r = cov_r / np.outer(se_r, se_r)
    theta = jnp.asarray(theta)
    p = {k: np.asarray(v, np.float64) for k, v in _shared(theta).items()}
    out: dict = {k: float(v) if v.ndim == 0 else v for k, v in p.items()}
    for i, k in enumerate(SHARED[:6]):  # each value's standard error, from that of its parametrisation
        jac = p[k] if i < 5 else p[k] * (1 - p[k])
        out[f"{k}_se"], out[f"{k}_se_robust"] = float(se[i] * jac), float(se_r[i] * jac)
    out["length_se"], out["length_se_robust"] = se[6:] * p["length"], se_r[6:] * p["length"]
    out["knots"] = knot_omega
    out["groups"] = []
    for gr, g, u, sp, lam in zip(groups, data, uses, sps, lams):
        per = np.asarray(sp).reshape(-1, 5)[: g["n"]].copy()
        per[:, :2] = np.exp(per[:, :2])
        per[~u] = np.nan
        full = np.asarray(lam).reshape(-1, *g["window"])[: g["n"]].copy()
        full[~u] = np.nan
        out["groups"].append({"spots": per, "lam": full})
    out.update({"correlation": corr, "correlation_robust": corr_r, "nll": nll, "n_spots": int(sum(u.sum() for u in uses)), "converged": converged,
                "iterations": it, "fixed": sorted(fixed, key=SHARED.index)})  # fmt: skip
    log(f"{out['n_spots']} spots: " + ", ".join(f"{k} {out[k]:.4g} ({out[k + '_se']:.2g})" for k in SHARED[:6])
        + f", length {np.round(out['length'], 1)} um" + (f" ({', '.join(out['fixed'])} fixed)" if fixed else "")
        + "; {'converged' if converged else 'not converged'} after {it} "
        "iterations")  # fmt: skip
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
