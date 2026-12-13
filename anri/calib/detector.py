"""The detector stage's fit: the beam's spreads and the detector's point spread, from a calibrated crystal's spots.

(Theory page, detector: "The detector stage", :eq:`det-fit`, :eq:`det-rate`.)

Every spot of an undeformed crystal, calibrated first by a single rotation (UBI and centre), is rendered by
:func:`anri.fwd.render.render_peaks` in a window of raw frames and pixels around it, and the windows are fitted
together (Poisson). Shared: the bandwidth, the two convergences, the point spread (a core, a wing and the wing's
fraction) and the crystal's chord along the beam as a function of omega (its path length, any convex shape:
:func:`length_at`). Each spot: its intensity, its background and a small shift of its centre on the detector (sc, fc);
its omega is the crystal's (:eq:`det-omega-zero`). Each spot's light comes from :data:`NODES` points along the beam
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

from anri.calib.fit import eigen_note
from anri.fwd import response
from anri.fwd.render import _centroid, _peak_cov, render_peaks
from anri.geom.gonio import scan_to_lab, scan_to_sample
from anri.maths.utils import EIGEN_MIN, EIGEN_ZERO, float64, least_determined

NODES = 4  # Gauss-Legendre points along the chord, and along each edge of a box crystal (moments exact to order 7)
SHARED = ("bandwidth", "ky", "kz", "core", "wing", "fraction", "length")  # "length": the chord at each knot (um)
# SHARED is the default fit's; shared_names gives every fit's: a phosphor's halo (det-halo) has the core and the halo's
# share ("fraction") in place of core, wing and fraction, and a crystal in a box beam the shape of its covariance,
# "shape" (4: det-box-cov, the numbers that turn with omega; its vertical variance and horizontal mean held), in place
# of the chord's knots
BOX_CONVERGENCE = 1e-6  # rad: a box beam's convergence without an optics table, the source's angular size (det-box)
# a phosphor's K-fluorescence halo (det-halo): the sds (px) of the Gaussians fitted to it, and the quadrature's nodes
PER_SPOT = ("intensity", "background", "d_sc", "d_fc")  # no omega: a spot's is the crystal's (det-omega-zero)
TOL = 1e-3  # converged: a step gains less log-likelihood than this, or the Newton decrement is below it (det-stop)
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


def box_cov(log_size: jax.Array, shape: jax.Array) -> jax.Array:
    """Return a box crystal's covariance (sample frame, um^2), :eq:`det-box-cov`.

    (a^2 / 12) [[1 + u1, u2, u3], [u2, 1 - u1, u4], [u3, u4, 1]]: ``log_size`` the log of a (um), held; ``shape`` [4]
    (u1, u2, u3, u4), the numbers that turn with omega (:eq:`det-box-determines`). Its vertical variance C_zz and its
    horizontal mean (C_xx + C_yy) / 2 are a^2 / 12 whatever the shape: the data cannot tell them from the point
    spread's.
    """
    u1, u2, u3, u4 = (shape[k] for k in range(4))
    one = jnp.ones_like(u1)
    return jnp.exp(2 * log_size) / 12 * jnp.array([[one + u1, u2, u3], [u2, one - u1, u4], [u3, u4, one]])


def box_edges(cov: np.ndarray) -> np.ndarray:
    """Return the edges of the box of covariance ``cov`` (um^2), along its principal axes: columns [3, 3], um."""
    lam, V = np.linalg.eigh(np.asarray(cov, np.float64))
    return V * np.sqrt(12 * np.clip(lam, 0, None))[None, :]


def box_reach(centre: np.ndarray, edges: np.ndarray, omega: np.ndarray, frame: dict, dty: float) -> np.ndarray:
    """Return how far a box crystal reaches across the beam at each omega, [n, 2] (um).

    The largest abs(y) and abs(z) in the lab of its corners (the beam's centre at 0), its edges the columns of
    ``edges`` (um), about ``centre`` (sample frame) (:eq:`det-box`).
    """
    corners = np.asarray(centre) + (np.array(np.meshgrid(*[[-0.5, 0.5]] * 3, indexing="ij")).reshape(3, -1).T
                                    @ np.asarray(edges).T)  # fmt: skip
    lab = jax.vmap(lambda om: jax.vmap(lambda v: scan_to_lab(v, frame, om, dty))(jnp.asarray(corners)))(
        jnp.asarray(omega))  # [n, 8, 3]
    return np.abs(np.asarray(lab)[..., 1:]).max(1)


def psf_names(halo: bool, blur: bool = False, slow: bool = False) -> tuple:
    """Return the point spread's shared parameters: core, core_slow, blur, then the halo's share or wing, fraction.

    core_slow: :eq:`det-psf-slow`; blur: :eq:`det-blur`.
    """
    return ("core", *(("core_slow",) if slow else ()), *(("blur",) if blur else ()),
            *(("fraction",) if halo else ("wing", "fraction")))  # fmt: skip


def shared_names(box: bool, halo: bool, knots: int, blur: bool = False, slow: bool = False) -> list:
    """Return the shared parameters' names in the fit's order (theta's rows)."""
    crystal = [f"shape[{k}]" for k in range(4)] if box else [f"length[{k}]" for k in range(knots)]
    return ["bandwidth", "ky", "kz", *psf_names(halo, blur, slow), *crystal]


def _shared(theta: jax.Array, box: bool = False, halo: bool = False, blur: bool = False, slow: bool = False) -> dict:
    """Return the shared parameters from the fit's vector.

    The sds of the bandwidth (d lambda / lambda), the convergences (rad) and the point spread's core (px; along the
    fast axis with ``slow``, then its sd along the slow axis, :eq:`det-psf-slow`), then with ``blur`` the spread of light made at a phosphor's incident face (px, :eq:`det-blur`), then the wing (px) and its
    fraction, or with ``halo`` the halo's share (:eq:`det-halo`), and the crystal's chord along the beam at each knot
    (um), or with ``box`` the shape of its covariance, u's four numbers (:eq:`det-box-cov`). Each is the exp of its
    row, the fraction the logistic of its row, the shape its rows as they are.
    """
    e = jnp.exp(theta[:3])
    out = {"bandwidth": e[0], "ky": e[1], "kz": e[2]}
    for i, name in enumerate(psf_names(halo, blur, slow)):
        out[name] = jax.nn.sigmoid(theta[3 + i]) if name == "fraction" else jnp.exp(theta[3 + i])
    o = 3 + len(psf_names(halo, blur, slow))
    if box:
        return {**out, "shape": theta[o : o + 4]}
    return {**out, "length": jnp.exp(theta[o:])}


def _model_chunk(theta: jax.Array, spots: jax.Array, d: dict, c: dict, window: tuple, det_shape: tuple) -> jax.Array:
    """Return the expected counts [C, n_cells] of one chunk of spots (:eq:`det-fit`)."""
    halo = d["halo"] is not None
    p = _shared(theta, d["box"], halo, d["blur"], d["slow"])
    o = 3 + len(psf_names(halo, d["blur"], d["slow"]))  # the crystal's parameters start here
    n = spots.shape[0]
    if d["box"]:  # the whole crystal: one source at its centre with its covariance, at every omega (det-box-cov)
        pos = jnp.broadcast_to(d["centre"], (n, 1, 3))
        w = jnp.ones((n, 1), pos.dtype)
    else:
        pos, w = beam_nodes(c["omega"], d["centre"], length_at(c["omega"], d["knots"], theta[o:]), d["geom"], d["dty"])
    k = pos.shape[1]  # sources per spot
    ent = {"ubi": jnp.broadcast_to(d["ubi"], (n * k, 3, 3)), "pos": pos.reshape(-1, 3),
           "density": w.reshape(-1),  # (d_sc, d_fc, 0): no omega offset (det-omega-zero)
           "offset": jnp.repeat(jnp.concatenate([spots[:, 2:4], jnp.zeros_like(spots[:, :1])], 1), k, 0)}
    if d["box"]:
        ent["pos_cov"] = jnp.broadcast_to(box_cov(d["log_size"], theta[o : o + 4]), (n * k, 3, 3))
    e = jnp.arange(n * k)
    h = jnp.repeat(jnp.arange(n), k)
    br = jnp.repeat(c["branch"], k)
    org = tuple(jnp.repeat(x, k, 0) for x in c["origin"])
    g = {**d["geom"], "sig_wavelength": d["geom"]["wavelength"] * p["bandwidth"], "sig_ky": p["ky"],
         "sig_kz": p["kz"], **({"sensor_blur": p["blur"]} if d["blur"] else {}),
         **({"sig_psf_slow2": p["core_slow"] ** 2 - p["core"] ** 2} if d["slow"] else {})}  # det-psf-slow  # fmt: skip

    def rendered(s: jax.Array) -> jax.Array:
        v = render_peaks(e, h, br, ent, c["hkl"], jnp.ones(n), {**g, "sig_psf": s}, d["row"], window, det_shape,
                         org)[2]  # fmt: skip
        return v.reshape(n, k, -1).sum(1)

    share, sds = response.psf_mixture(p["core"], p["fraction"], p.get("wing"), d["halo"])  # det-psf-mix, det-halo-psf
    if d["taper"] is not None:  # each spot's own shares on the same sds (det-taper)
        share, sds = response.taper_mixture(share, sds, c["tau"], d["taper"])
    R = jax.vmap(rendered)(sds)  # batched, not looped: one copy of the renderer compiled
    shape = jnp.einsum("jk,kjc->jc" if d["taper"] is not None else "k,kjc->jc", share, R)
    return jnp.exp(spots[:, :1]) * shape + jnp.exp(spots[:, 1:2])


def _deviance(lam: jax.Array, n: jax.Array) -> jax.Array:
    """Return each cell's half deviance, lam - n + n log(n / lam), rounded to ~eps (|lam - n| + itself) (:eq:`det-stop`).

    For n > 0 and lam >= n / 2 it is n (x - log1p(x)) with x = (lam - n) / n: written as lam - n + n log n - n log lam,
    a cell of n ~ 1e4 photon-equivalent counts cancels terms of ~1e5 to an O(1) result, losing ~1e-2 in float32. For
    lam < n / 2, lam - n + n log(n / lam) (1 + x would cancel there; the term is large). For n <= 0
    (photon-equivalent ADU below zero, :eq:`det-quasi`) it is lam - n - n log lam, the saturated term taken as 0.
    """
    pos = n > 0
    m = jnp.where(pos, n, 1.0)
    x = (lam - n) / m  # > -1 where n > 0 (lam > 0)
    near = n * (x - jnp.log1p(jnp.maximum(x, -0.5)))  # lam >= n / 2: no cancellation but x - log1p(x)'s own
    far = lam - n + n * jnp.log(m / lam)  # lam < n / 2: 1 + x would cancel; the term is large there
    return jnp.where(pos, jnp.where(x >= -0.5, near, far), lam - n - n * jnp.log(lam))


def _chunk_scores(theta: jax.Array, s: jax.Array, c: dict, n: jax.Array, good: jax.Array, d: dict, window: tuple,
                  det_shape: tuple) -> tuple:  # fmt: skip
    """Return one chunk's half deviance per cell, and per spot its score, information, model and rounding scale.

    The score is [C, ns + k], the Fisher information [C, ns + k, ns + k] (k = len(PER_SPOT)), and the rounding scale the sum of each cell's scale
    squared (:eq:`det-stop`).

    Over the shared parameters, then the spot's own (:data:`PER_SPOT`). Each cell's term is lam - n + n log(n / lam)
    (zero when lam = n: the same minimum as :eq:`det-fit`, on the scale of the number of cells; :func:`_deviance`); its derivative in a
    parameter p is (1 - n / lam) dlam/dp, and the Poisson Fisher information sum dlam/dp dlam/dq / lam. A spot's cells
    depend on its own parameters only, so one forward Jacobian over the shared ones and a shift of every spot's own
    gives every block.
    """
    ns = theta.shape[0]

    def model(z: jax.Array) -> jax.Array:
        return _model_chunk(z[:ns], s + z[ns:], d, c, window, det_shape)

    z = jnp.concatenate([theta, jnp.zeros(s.shape[1])])
    lam = jnp.maximum(model(z), 1e-12)
    J = jax.jacfwd(model)(z)  # [C, cells, ns + len(PER_SPOT)]
    terms = jnp.where(good, _deviance(lam, n), 0.0)  # summed on the host in float64 (det-stop)
    r = jnp.where(good, 1.0 - n / lam, 0.0)
    w = jnp.where(good, 1.0 / lam, 0.0)
    sc = jnp.abs(lam - n) + jnp.abs(terms) + jnp.where(n > 0, 0.0, jnp.abs(n * jnp.log(lam)))
    r2 = jnp.sum(jnp.where(good, sc**2, 0.0), axis=1)  # each spot's sum of the terms' rounding scale, squared
    return terms, jnp.einsum("jc,jck->jk", r, J), jnp.einsum("jc,jck,jcl->jkl", w, J, J), lam, r2


def _damped(D: np.ndarray, mu: float, floor: np.ndarray) -> np.ndarray:
    """Return blocks D [..., k, k] damped as :eq:`det-damping`: mu times their diagonal plus the floor [k] (1 / s^2)."""
    return D + mu * np.eye(D.shape[-1]) * (np.diagonal(D, axis1=-2, axis2=-1) + floor)[..., None, :]


def _solve(g: np.ndarray, F: np.ndarray, n_shared: int, mu: float, floor: np.ndarray | None = None) -> tuple:
    """Return the damped Fisher-scoring step (shared [n_shared], each spot's [N, k]) and the shared Schur complement.

    g [N, n_shared + k] and F [N, n_shared + k, n_shared + k] are each spot's score and information; the shared
    parameters' are the sums of their first n_shared. Each block is damped as :eq:`det-damping` (Levenberg-Marquardt,
    mu times its diagonal plus a floor), ``floor`` [n_shared + k] the shared then a spot's 1 / s^2 (default ones), so a
    parameter that changes the cells little (a faint spot's log intensity) moves at most ~ its score s^2 / mu. One
    that changes no cell has a zero row: undamped, the block's pseudo-inverse leaves it unmoved and uncoupled.
    """
    ns = n_shared
    floor = np.ones(F.shape[-1]) if floor is None else np.asarray(floor, float)
    A = _damped(F[:, :ns, :ns].sum(0), mu, floor[:ns])
    B = F[:, ns:, :ns]  # [N, k, ns]
    D = _damped(F[:, ns:, ns:], mu, floor[ns:])
    Dinv = np.linalg.pinv(D, hermitian=True)
    gs = g[:, ns:]
    DB = Dinv @ B  # [N, k, ns]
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
    if spots.get("taper") is not None:  # each spot's shares through a taper's kernel (det-taper)
        chunk["tau"] = _chunked(np.asarray(spots["taper"], float)[idx], n_chunks)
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


# the shared values a fit may hold, by name ("shape": a box crystal's u, det-box-cov, whose size is always held;
# "length": every knot's chord)
HOLD = ("bandwidth", "convergence", "psf", "shape", "length")


def hold_rows(name: str, halo: bool = False, box: bool = False, blur: bool = False, slow: bool = False,
              knots: int = 0) -> tuple:  # fmt: skip
    """Return the rows of theta (:func:`shared_names`' order) of a held value of :data:`HOLD`."""
    o = 3 + len(psf_names(halo, blur, slow))
    rows = {"bandwidth": (0,), "convergence": (1, 2), "psf": tuple(range(3, o))}
    if box:
        rows["shape"] = tuple(range(o, o + 4))
    else:
        rows["length"] = tuple(range(o, o + knots))
    if name not in rows:
        msg = f"hold {name!r}: of {sorted(rows)}" + (" (length: a chord's knots only)" if box else
                                                     " (shape: a box crystal's only)")
        raise ValueError(msg)
    return rows[name]


def parametrisation(n_shared: int, one_convergence: bool = False, hold: tuple = (), halo: bool = False,
                    box: bool = False, blur: bool = False, slow: bool = False) -> np.ndarray:  # fmt: skip
    """Return P, the shared parameters theta [n_shared] as P times those fitted: theta = theta0 + P dphi.

    One convergence makes the logs of ky and kz one fitted parameter; each held value (:data:`HOLD`,
    :func:`hold_rows`) has no fitted parameter, so a step leaves it at its start.
    """
    P = np.eye(n_shared)
    if one_convergence:
        P[2, 1] = 1.0
        P = np.delete(P, 2, axis=1)
    knots = 0 if box else n_shared - 3 - len(psf_names(halo, blur, slow))
    rows = [i for h in hold for i in hold_rows(h, halo, box, blur, slow, knots)]
    return P[:, ~np.any(P[rows] != 0, axis=0)] if rows else P


def fit_spots(groups: list, crystal: dict, geom: dict, row: dict, det_shape: tuple, start: dict,
              knots: int = 25, max_iter: int = 100, one_convergence: bool = False, hold: tuple = (),
              log: Callable | None = None, box: bool = False, halo: tuple | None = None,
              blur: bool = False, taper: np.ndarray | None = None, slow: bool = False) -> dict:  # fmt: skip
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
        Starting values of the shared parameters (:func:`shared_names`): sds of the bandwidth (d lambda / lambda)
        and convergences (rad), the core (px), the wing (px) and its fraction, or with ``halo`` the halo's share as
        "fraction", with ``slow`` "core_slow" (px), with ``blur`` "blur" (px), and the chord along the beam (um: one number, or one per knot), or with
        ``box`` the crystal's size (um: the edge of the cube of its volume, held: :eq:`det-box-cov`)
    knots
        Knots of the chord along the beam in omega, evenly over the scan's range (:func:`length_at`); not with ``box``
    box
        The crystal in a box beam, wholly lit (:eq:`det-box-cov`): one source at its centre with its covariance, the
        shape of which is fitted in place of the chord, its size held at ``start["length"]``; the core fitted is
        conditional on that size (:eq:`det-box-degenerate`)
    halo
        A phosphor's K-fluorescence halo in place of the wing (:eq:`det-halo`): (shares [m], sds [m] px), its kernel
        as a mixture of Gaussians (:func:`anri.fwd.response.halo_mixture`); each is convolved with the core, and the halo holds
        "fraction" of the light
    blur
        A phosphor's light spread by depth (:eq:`det-blur`), its sd at the incident face fitted as "blur": geom
        needs the "sensor"
    taper
        A fibre-optic taper's Gaussians' sds [j] (pixels, :eq:`det-taper`), held: each group then has "taper" [n, j],
        each spot's shares on them (:func:`anri.fwd.response.taper_shares`); the point spread fitted is the one on
        the taper's axis
    slow
        A core wider along one pixel axis (:eq:`det-psf-slow`): "core" is then its sd along the fast axis, and
        "core_slow" (px) along the slow axis is fitted too
    one_convergence
        Fit one convergence for both directions (ky = kz, started at their starts' geometric mean): the optics'
        whole-beam spread when a round lens is filled alike in both (theory page, detector: "What the fit
        determines, and what it must be given")
    hold
        Shared values held at their starts, of :data:`HOLD`: "bandwidth", "convergence", "psf" (fitted on another
        rotation: theory page, parameters, "Partners and held values"), with ``box`` "shape" (the crystal's
        covariance a cube's), without it "length" (the chord at every knot, at ``start["length"]``: theory page, detector,
        "The detector stage"); their standard errors are 0
    max_iter, log
        Fisher-scoring iterations of the joint fit (each one forward Jacobian of every window), after a warm start of
        each spot's own parameters (at most :data:`WARM_ITER`); progress messages

    Returns
    -------
    dict
        Each shared parameter (:func:`shared_names`) and its standard error (``<name>_se``; "length" [knots] the chord along the beam at
        each knot, at omega "knots" degrees; with ``box`` instead "shape" [4], "size" (held, um), "cov" [3, 3] the
        crystal's covariance (um^2, sample frame) and "edges" [3, 3] those of the box of that covariance, columns
        along its principal axes, um); "correlation" [n, n], of the shared parameters in the fit's own
        parametrisation (logs of the spreads and lengths, the fraction's logit, the shape), from the Fisher information at
        the optimum with each spot's parameters profiled out; "eigen" the smallest eigenvalue of the fitted
        parameters' correlation matrix and "eigen_vector" its eigenvector, by fitted parameter (names joined by "="
        where one fitted parameter moves several), "determined" and "weak" (:func:`anri.calib.fit.determined`)
        (theory page, detector: "What the fit determines, and what it must be given"); the same from the sandwich over
        spots (``<name>_se_robust``, "correlation_robust": :func:`sandwich`, :eq:`det-sandwich`); per group "spots"
        [n, 4]
        (:data:`PER_SPOT`, NaN where not used) and "lam" [n, F, S, W] (the model); "nll" (the half deviance: the
        negative log-likelihood less its saturated value), "n_spots", "converged", "iterations", "stop" (what ended
        the joint fit: "gain", "decrement", "damping" or "iterations"), "decrement" (the shared parameters' Newton
        decrement at the end, the spots' profiled out: converged below TOL), "decrement_all" (with the spots' too),
        "step_left" (each shared parameter's undamped step left, in its standard errors) and "rounding" (the half
        deviance's rounding scale, :eq:`det-stop`)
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
                "knots": big[3], "box": box, "log_size": big[6], "halo": halo, "blur": blur, "slow": slow,
                "taper": None if taper is None else tuple(float(w) for w in taper)}  # fmt: skip
    # every spot is kept and those not used are masked (no measured cells: no information, left unmoved), so the
    # shapes, and with them the compiled program, are the same whichever spots are used: a refit of fewer spots comes
    # from the compilation cache
    uses = [np.ones(len(gr["hkl"]), bool) if gr.get("use") is None else np.asarray(gr["use"], bool) for gr in groups]
    data = tuple(_group(gr["counts"], np.asarray(gr["good"], bool) & u[:, None, None, None], gr,
                        np.arange(len(gr["hkl"]))) for gr, u in zip(groups, uses))  # fmt: skip
    knots = 1 if box else knots
    # a box crystal's size: the edge of the cube of its volume (det-box-cov), the geometric mean of edges given
    edges0 = np.broadcast_to(np.asarray(start["length"], float), (3,))
    size = float(edges0[0]) if np.all(edges0 == edges0[0]) else float(np.exp(np.mean(np.log(edges0))))
    log_size = float(np.log(size)) if box else 0.0
    if knots > 1:  # a knot with no spot between its neighbours has no information: the system is singular
        om_used = np.concatenate([np.asarray(gr["omega"])[u] for gr, u in zip(groups, uses)])
        edges = np.r_[knot_omega[0] - 1, knot_omega, knot_omega[-1] + 1]
        empty = [k for k in range(knots) if not np.any((om_used > edges[k]) & (om_used < edges[k + 2]))]
        if empty:
            msg = (f"{len(empty)} of {knots} knots have no spot within a knot's spacing (at omega "
                   f"{np.round(knot_omega[empty], 1).tolist()} deg): give fewer knots")
            raise ValueError(msg)
    hb = halo is not None
    if (taper is not None) != all(gr.get("taper") is not None for gr in groups):
        msg = "a taper's widths and every group's spots' shares on them (\"taper\"), both or neither"
        raise ValueError(msg)
    if blur and "sensor" not in geom:
        msg = "a phosphor's spread by depth (blur) needs the sensor's absorption length and thickness"
        raise ValueError(msg)
    theta0 = np.array([np.log(start["bandwidth"]), np.log(start["ky"]), np.log(start["kz"]), np.log(start["core"]),
                       *([np.log(start["core_slow"])] if slow else []), *([np.log(start["blur"])] if blur else []), *([] if hb else [np.log(start["wing"])]),
                       np.log(start["fraction"] / (1 - start["fraction"])),
                       *([0.0] * 4 if box
                         else np.log(np.broadcast_to(start["length"], (knots,))))])  # fmt: skip
    n_shared = len(theta0)
    unknown = (set(hold) - set(HOLD)) | (set(hold) & ({"length"} if box else {"shape"}))
    if unknown or (one_convergence and "convergence" in hold):
        msg = f"hold: {sorted(unknown)} not of {sorted(HOLD)}" if unknown else "one_convergence with the convergence held"
        raise ValueError(msg)
    # the fitted parameters: theta = theta0 + P dphi; one convergence makes ky's and kz's logs one parameter
    if one_convergence:
        theta0[1] = theta0[2] = 0.5 * (theta0[1] + theta0[2])
    P = parametrisation(n_shared, one_convergence, tuple(hold), hb, box, blur, slow)
    n_fit = P.shape[1]
    n_own = len(PER_SPOT)
    T = np.zeros((n_shared + n_own, n_fit + n_own))
    T[:n_shared, :n_fit] = P
    T[n_shared:, n_fit:] = np.eye(n_own)
    big = (None if spatial is None else tuple(jnp.asarray(x) for x in spatial), jnp.asarray(crystal["ubi"]),
           jnp.asarray(crystal["centre"]), jnp.asarray(knot_omega),
           tuple((g["chunks"], g["counts"], g["good"]) for g in data),
           {k: jnp.asarray(v) for k, v in row.items()}, jnp.asarray(log_size))  # fmt: skip

    @jax.jit
    def _scores(theta: jax.Array, sps: tuple, big: tuple) -> tuple:
        d = with_arrays(big)
        out = [jax.lax.map(lambda a, w=g["window"]: _chunk_scores(theta, a[0], a[1], a[2], a[3], d, w, det_shape),
                           (sp, *arr)) for sp, g, arr in zip(sps, data, big[4])]  # fmt: skip
        g = jnp.concatenate([o[1].reshape(-1, n_shared + n_own) for o in out])
        F = jnp.concatenate([o[2].reshape(-1, n_shared + n_own, n_shared + n_own) for o in out])
        r2 = sum(jnp.sum(o[4]) for o in out)
        return tuple(o[0] for o in out), g, F, tuple(o[3] for o in out), r2

    def evaluate(theta: np.ndarray, sps: tuple) -> tuple:
        terms, g, F, lams, r2 = _scores(jnp.asarray(theta), sps, big)
        g, F = np.asarray(g) @ T, T.T @ np.asarray(F) @ T  # the score and information of the fitted parameters
        v = float(sum(np.sum(np.asarray(t, np.float64)) for t in terms))  # in float64: float32 adds ~eps v log2(cells)
        noise[0] = float(np.finfo(np.float32).eps) * np.sqrt(float(r2))  # the half deviance's rounding (det-stop)
        return v, g, F, lams

    noise = [0.0]  # the half deviance's rounding (det-stop), set by each evaluation

    # each spot's start: the background its counts' median, the intensity the rest over the unit-intensity model (one
    # evaluation of the same program the fit uses: no second one to compile)
    sp0 = []
    unit = evaluate(theta0, tuple(jnp.zeros((g["n_chunks"], CHUNK, n_own)) for g in data))[3]
    for g, u in zip(data, unit):
        u = np.asarray(u).reshape(g["n_chunks"] * CHUNK, -1) - 1.0  # the background exp(0) = 1 removed
        cnt = np.asarray(g["counts"]).reshape(len(u), -1)
        gd = np.asarray(g["good"]).reshape(len(u), -1)
        bg = np.array([np.median(c[k]) if k.any() else 0.0 for c, k in zip(cnt, gd)])
        tot = np.array([max((c[k] - b).sum(), 1.0) for c, k, b in zip(cnt, gd, bg)])
        s = np.zeros((len(u), n_own))
        s[:, 0] = np.log(tot / np.maximum(u.sum(1), 1e-30))
        s[:, 1] = np.log(np.maximum(bg, 1e-3))
        sp0.append(s.ravel())
    sps = tuple(jnp.asarray(x.reshape(g["n_chunks"], CHUNK, n_own)) for x, g in zip(sp0, data))

    # Fisher scoring, Levenberg-Marquardt damped, each spot's parameters eliminated by the Schur complement: invariant
    # to each parameter's scale (a spot's intensity and offsets have curvatures from 1e3 to 1e9). Stops when a step
    # gains less than TOL in log-likelihood; the warm start, only a start (the joint fit moves every spot's parameters
    # too), at WARM_TOL or WARM_ITER: a few faint spots can creep for many steps.
    # the damping's floor (det-damping): 1 / s^2, s one unit of a log, the logit or a pixel: ones
    floor = np.ones(n_fit + n_own)

    def decrement(g: np.ndarray, F: np.ndarray) -> tuple:
        """Return the Newton decrement g' F^-1 g / 2 (det-stop) of the shared parameters, and of all.

        The shared parameters' has the spots' profiled out; each is the half deviance the undamped step would gain.
        """
        dt, ds, _ = _solve(g, F, n_fit, 0.0)
        whole = -0.5 * (g[:, :n_fit].sum(0) @ dt + np.sum(g[:, n_fit:] * ds))
        Dinv = np.linalg.pinv(F[:, n_fit:, n_fit:], hermitian=True)
        own = 0.5 * np.einsum("jk,jkl,jl->", g[:, n_fit:], Dinv, g[:, n_fit:])  # each spot's alone, the shared held
        return float(whole - own), float(whole)

    theta = theta0.copy()
    nll, g, F, lams = evaluate(theta, sps)
    it, converged, stop = 0, False, "iterations"  # it counts both phases; max_iter bounds the joint one
    # first each spot's own parameters with the shared ones held (their starts are rough: a joint step from there
    # moves the shared ones to make up for them), then all together
    for joint in (False, True):
        mu, k_phase, stop = 1e-3, 0, "iterations"
        while (k_phase < max_iter) if joint else (k_phase < WARM_ITER):
            k_phase += 1
            it += 1
            dt, ds, _ = _solve(g, F, n_fit, mu, floor)
            dt = P @ dt
            if not joint:
                ds = -np.einsum("jkl,jl->jk", np.linalg.pinv(_damped(F[:, n_fit:, n_fit:], mu, floor[n_fit:]),
                                                             hermitian=True), g[:, n_fit:])  # fmt: skip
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
                if mu > 1e8:  # no damped step gains: at the minimum, to the half deviance's rounding, or stuck
                    stop = "damping"
                    break
                continue
            gain = nll - trial[0]
            theta, sps, (nll, g, F, lams) = theta + dt, tuple(sps_new), trial
            mu = max(mu / 10.0, 1e-9)
            log(f"iteration {it}{'' if joint else ' (spots only)'}: half deviance {nll:.8g} (-{gain:.3g}), " + ", ".join(
                f"{k} {float(v):.4g}" if v.ndim == 0 else f"{k} {np.round(np.asarray(v), 1)}"
                for k, v in _shared(jnp.asarray(theta), box, hb, blur, slow).items()))  # fmt: skip
            if gain < (TOL if joint else WARM_TOL):
                stop = "gain"
                break
            if joint and decrement(g, F)[0] < TOL:
                stop = "decrement"
                break
    dec, dec_all = decrement(g, F)
    # converged: the shared parameters' decrement below TOL, whatever ended the fit (a gain below TOL from a damped
    # step, or every damped step refused at the half deviance's rounding, is not by itself a minimum)
    converged = dec < TOL
    dt_left, _, S = _solve(g, F, n_fit, 0.0)
    # the undamped step left, in standard errors, by parameter (of theta: a fitted one moves its columns' entries)
    z_left = np.abs(P @ (dt_left / np.sqrt(np.abs(np.diag(np.linalg.pinv(S, hermitian=True))))))
    names = shared_names(box, hb, knots, blur, slow)
    o = 3 + len(psf_names(hb, blur, slow))  # the crystal's parameters start here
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
        corr = cov / np.outer(se, se)  # NaN in a held value's row and column
        corr_r = cov_r / np.outer(se_r, se_r)
    fit_names = ["=".join(names[i] for i in np.flatnonzero(P[:, j])) for j in range(n_fit)]
    eig, eig_vec = least_determined(S)
    theta = jnp.asarray(theta)
    p = {k: np.asarray(v, np.float64) for k, v in _shared(theta, box, hb, blur, slow).items()}
    out: dict = {k: float(v) if v.ndim == 0 else v for k, v in p.items()}
    for i, k in enumerate(names[:o]):  # each value's standard error, from that of its parametrisation (log or logit)
        jac = p[k] * (1 - p[k]) if k == "fraction" else p[k]
        out[f"{k}_se"], out[f"{k}_se_robust"] = float(se[i] * jac), float(se_r[i] * jac)
    if box:
        out["shape_se"], out["shape_se_robust"] = se[o : o + 4], se_r[o : o + 4]
        out["size"] = size
        with float64():
            out["cov"] = np.asarray(box_cov(jnp.asarray(log_size), jnp.asarray(p["shape"])), np.float64)
        out["edges"] = box_edges(out["cov"])
    else:
        out["length_se"], out["length_se_robust"] = se[o:] * p["length"], se_r[o:] * p["length"]
        out["knots"] = knot_omega
    if hb:
        out["halo"] = (np.asarray(halo[0], np.float64), np.asarray(halo[1], np.float64))
    out["groups"] = []
    for gr, g, u, sp, lam in zip(groups, data, uses, sps, lams):
        per = np.asarray(sp).reshape(-1, n_own)[: g["n"]].copy()
        per[:, :2] = np.exp(per[:, :2])
        per[~u] = np.nan
        full = np.asarray(lam).reshape(-1, *g["window"])[: g["n"]].copy()
        full[~u] = np.nan
        out["groups"].append({"spots": per, "lam": full})
    out.update({"correlation": corr, "correlation_robust": corr_r, "nll": nll,
                "n_spots": int(sum(u.sum() for u in uses)), "converged": converged, "iterations": it,
                "stop": stop, "decrement": dec, "decrement_all": dec_all, "rounding": noise[0],
                "eigen": eig, "eigen_vector": {k: float(v) for k, v in zip(fit_names, eig_vec)},
                "determined": bool(eig >= EIGEN_ZERO), "weak": bool(eig < EIGEN_MIN),
                "step_left": {k: float(v) for k, v in zip(names, z_left)}})  # fmt: skip
    log(f"{out['n_spots']} spots: " + ", ".join(f"{k} {out[k]:.4g} ({out[k + '_se']:.2g})" for k in names[:o])
        + (f", the box of the crystal's covariance {np.round(np.linalg.norm(out['edges'], axis=0), 1)} um (its "
           f"size held at {out['size']:.4g} um)" if box
           else f", length {np.round(out['length'], 1)} um") + (f" ({', '.join(hold)} held)" if hold else "")
        + f"; {'converged' if converged else 'not converged'} after {it} iterations (stopped by {stop}; Newton "
        f"decrement {dec:.2g} shared, {dec_all:.2g} with the spots', half deviance rounding {noise[0]:.2g})"
        + ("" if converged else "; the step left, in standard errors: " + ", ".join(
            f"{names[i]} {z_left[i]:.2g}" for i in np.argsort(-z_left)[:3])))  # fmt: skip
    big_parts = ", ".join(f"{fit_names[i]} {eig_vec[i]:+.2f}" for i in np.argsort(-np.abs(eig_vec))[:4])
    log(f"the correlation matrix's smallest eigenvalue {eig:.2g}, along {big_parts}" + eigen_note(eig))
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


def omega_centre(ubi: np.ndarray, centre: np.ndarray, hkl: np.ndarray, branch: np.ndarray, geom: dict,
                 dty: float) -> np.ndarray:  # fmt: skip
    """Each spot's predicted omega (degrees): its centroid's (:func:`anri.fwd.render._centroid`), at the mean beam."""
    es = jnp.asarray(1.0 - 2.0 * np.asarray(branch, float))
    zero = jnp.zeros((), jnp.asarray(ubi).dtype)  # not a Python 0.0, as _peak_cov's
    mu = jax.jit(jax.vmap(lambda h, e: _centroid(jnp.asarray(ubi), jnp.asarray(centre), h, e, geom["wavelength"], zero,
                                                 zero, dty, geom)[0]))(jnp.asarray(hkl, float), es)  # fmt: skip
    return np.asarray(mu)[:, 2]


def edge_distance(omega: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Signed distance (degrees) from each omega to the nearest edge of the frames' exposed ranges [lo, hi).

    Positive where a frame recorded that omega, negative in a gap between the ranges (:eq:`ps-frame-range`, a
    shutter's delay :eq:`ps-shutter`). Angles are compared modulo 360; ranges that are not finite are ignored.
    """
    ok = np.isfinite(lo) & np.isfinite(hi)
    lo, hi = np.asarray(lo, float)[ok], np.asarray(hi, float)[ok]
    om = np.asarray(omega, float)[:, None]
    near = np.min(np.abs((om - np.concatenate([lo, hi])[None] + 180.0) % 360.0 - 180.0), 1)
    inside = np.any((om - lo[None]) % 360.0 < (hi - lo)[None], 1)
    return np.where(inside, near, -near)


def omega_spread(ubi: np.ndarray, centre: np.ndarray, hkl: np.ndarray, branch: np.ndarray, geom: dict, dty: float,
                 bandwidth: float, ky: float, kz: float) -> np.ndarray:  # fmt: skip
    """Each spot's omega standard deviation (degrees) from the beam's spreads (:func:`anri.fwd.render._peak_cov`)."""
    g = {**geom, "sig_wavelength": geom["wavelength"] * bandwidth, "sig_ky": ky, "sig_kz": kz}
    es = jnp.asarray(1.0 - 2.0 * np.asarray(branch, float))
    cov = jax.jit(jax.vmap(lambda h, e: _peak_cov(jnp.asarray(ubi), jnp.asarray(centre), h, e, dty, g)))(
        jnp.asarray(hkl, float), es)  # fmt: skip
    return np.sqrt(np.asarray(cov)[:, 2])
