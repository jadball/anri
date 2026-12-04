"""Phase maps without orientations: each phase's volume in every voxel, from its rings summed over eta and a turn.

Theory page, phases. The pixels are binned into a sinogram per 2theta window (:func:`sinogram`), each divided by its
Lorentz x polarisation factor; over a whole turn a voxel then puts the same light into each window whatever its
orientation (ph-turn). The model spreads that light evenly over omega (ph-model), and each phase's volume per voxel is
fitted by MLEM with the indexer's SQUAREM and stopping rule (:func:`fit`). No orientation enters, so the map shows
where each phase is even where the indexer found no grain of it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.diffract.factors import lorentz, polarisation
from anri.geom.gonio import default_frame, sample_to_lab

from .data import omega_bin, pixel_angles
from .mask import voxel_rows
from .occupancy import BIN_BLOCK, MAX_ITER, RTOL, censored_ratio, deviance, squarem, step_decrease


def mean_coverage(cov: ArrayLike) -> np.ndarray:
    """Return each ring's expected recorded share over random orientations (:eq:`ph-coverage`).

    Parameters
    ----------
    cov
        [n_rings, n_e] measured share of each ring in eta bins of 360 / n_e from -180 deg
        (:func:`anri.index.data.detector_coverage`)

    Returns
    -------
    np.ndarray
        [n_rings] the shares weighted by ``|sin eta|`` at the bins' centres
    """
    cov = np.asarray(cov, float)
    n_e = cov.shape[1]
    s = np.abs(np.sin(np.radians(-180.0 + (np.arange(n_e) + 0.5) * 360.0 / n_e)))
    return (cov * s).sum(1) / s.sum()


def windows(tth: list, tol: list) -> tuple[np.ndarray, np.ndarray, list]:
    """Merge every ring's 2theta window into disjoint intervals (:eq:`ph-sinogram`).

    Parameters
    ----------
    tth, tol
        One array per phase: its rings' 2theta, and their tolerances (a scalar or one per ring), deg

    Returns
    -------
    lo, hi: np.ndarray
        [n_w] the intervals' edges, sorted; overlapping or touching windows, of any phases, are one interval
    which: list
        One int array per phase: the interval holding each of its rings
    """
    t_all = np.concatenate([np.asarray(t, float).ravel() for t in tth])
    w_all = np.concatenate([np.broadcast_to(np.asarray(w, float), np.shape(t)).ravel() for t, w in zip(tth, tol)])
    lo_r, hi_r = t_all - w_all, t_all + w_all
    lo, hi, win = [], [], np.empty(len(t_all), int)
    for i in np.argsort(lo_r, kind="stable"):
        if lo and lo_r[i] <= hi[-1]:
            hi[-1] = max(hi[-1], hi_r[i])
        else:
            lo.append(lo_r[i])
            hi.append(hi_r[i])
        win[i] = len(lo) - 1
    split = np.cumsum([np.size(t) for t in tth])[:-1]
    return np.asarray(lo), np.asarray(hi), np.split(win, split)


def templates(n_refl: list, F2: list, cbar: list, volume: list, which: list, n_w: int) -> np.ndarray:
    """Return each phase's light per unit volume in each window over a turn (:eq:`ph-template`).

    Parameters
    ----------
    n_refl, F2, cbar
        One array per phase, one entry per ring: its reflections (Friedel mates apart), ``|F|^2`` (electrons^2 per
        cell, the ring's mean) and expected recorded share (:func:`mean_coverage`)
    volume
        Each phase's cell volume (angstrom^3)
    which
        Each ring's window (:func:`windows`)
    n_w
        Number of windows

    Returns
    -------
    np.ndarray
        [n_phases, n_w]
    """
    M = np.zeros((len(volume), n_w))
    for p, (n, f, c, v, w) in enumerate(zip(n_refl, F2, cbar, volume, which)):
        np.add.at(M[p], np.asarray(w), 2.0 * np.asarray(n) * np.asarray(f) * np.asarray(c) / v**2)
    return M


@partial(jax.jit, static_argnames=("n_o", "n_k"))
def bin_pixels(
    x: jax.Array, val: jax.Array, row: jax.Array, lo: jax.Array, hi: jax.Array, om0: float, b_o: float, n_o: int,
    n_k: int,
) -> jax.Array:  # fmt: skip
    """Bin pixels into ``S[window, omega, row]`` (flattened), by the interval holding each pixel's 2theta.

    Parameters
    ----------
    x
        [N, 3] (2theta, eta, omega) from :func:`anri.index.data.pixel_angles`
    val, row
        [N] the values (already divided by L P) and dty rows; row -1 is dropped
    lo, hi
        [n_w] the windows (:func:`windows`)
    om0, b_o, n_o, n_k
        First omega bin edge, its width (deg), and the numbers of omega bins and rows

    Returns
    -------
    jax.Array
        [n_w * n_o * n_k]
    """
    n = lo.shape[0] * n_o * n_k
    w = jnp.searchsorted(lo, x[:, 0], side="right") - 1
    io = omega_bin(x[:, 2], om0, b_o)
    ok = (w >= 0) & (x[:, 0] < hi[jnp.clip(w, 0)]) & (io >= 0) & (io < n_o) & (row >= 0) & (row < n_k)
    idx = jnp.where(ok, (w * n_o + io) * n_k + row, n)
    return jax.ops.segment_sum(jnp.where(ok, val, 0.0), idx, n + 1)[:-1]


@jax.jit
def inverse_lp(slow: jax.Array, fast: jax.Array, geom: dict) -> jax.Array:
    """Return ``1 / (L P)`` of pixels (:eq:`ph-sinogram`), at their direction from the lab origin.

    L and P as :func:`anri.index.search.predict` takes them (``geom["lorentz"]``, ``geom["polarisation"]``: 1 or 0),
    the axis tilted by wedge and chi. 0 where L is infinite (``sin eta = 0``, a vertical axis).
    """
    p = geom["det_origin_lab"] + slow[:, None] * geom["s_step_lab"] + fast[:, None] * geom["f_step_lab"]
    k_in = geom["k_in_lab"]
    axis = sample_to_lab(jnp.array([0.0, 0.0, 1.0], p.dtype), 0.0, geom["wedge"], geom["chi"], 0.0, 0.0)

    def one(k: jax.Array) -> jax.Array:
        lo_ = jnp.where(geom.get("lorentz", 1.0) > 0, lorentz(k_in, k, axis), 1.0)
        po = jnp.where(geom.get("polarisation", 1.0) > 0, polarisation(k_in, k, geom["pol_factor"]), 1.0)
        return 1.0 / (lo_ * po)

    w = jax.vmap(one)(p)
    return jnp.where(jnp.isfinite(w), w, 0.0)


def sinogram(
    chunks: Iterable, geom: dict, lo: ArrayLike, hi: ArrayLike, om0: float, b_o: float, n_o: int, n_k: int,
    chunk: int,
) -> np.ndarray:  # fmt: skip
    """Stream pixels into the phase sinogram (:eq:`ph-sinogram`): each divided by its L P, binned by :func:`bin_pixels`.

    Parameters
    ----------
    chunks
        Iterable of (slow, fast, omega, row, value) NumPy arrays of at most ``chunk`` pixels each, as
        :func:`anri.index.data.histogram_pixels` takes
    geom
        Geometry dict (:func:`anri.index.data.pixel_angles`, with "wedge", "chi" and "pol_factor")
    lo, hi, om0, b_o, n_o, n_k
        See :func:`bin_pixels`
    chunk
        Pixels per call (chunks are padded to it, so one compile)

    Returns
    -------
    np.ndarray
        [n_w, n_o, n_k]
    """
    lo_j, hi_j = jnp.asarray(lo, jnp.float32), jnp.asarray(hi, jnp.float32)
    out = jnp.zeros(len(lo_j) * n_o * n_k, jnp.float32)
    for item in chunks:
        slow, fast, omega, row, value = item[:5]
        m = len(value)

        def pad(a: ArrayLike, dt: type = np.float32, fill: float = 0, m: int = m) -> jax.Array:
            b = np.full(chunk, fill, dt)  # a fresh array per chunk, as histogram_pixels
            b[:m] = a
            return jnp.asarray(b)

        s, f = pad(slow), pad(fast)
        x = pixel_angles(s, f, pad(omega), geom)
        out = out + bin_pixels(x, pad(value) * inverse_lp(s, f, geom), pad(row, np.int32, -1), lo_j, hi_j, om0, b_o,
                               n_o, n_k)  # fmt: skip
    return np.asarray(out).reshape(len(lo_j), n_o, n_k)


@partial(jax.jit, static_argnames=("n_k",))
def project(rho: jax.Array, pos: jax.Array, om: jax.Array, ddty: jax.Array, geo: tuple, n_k: int) -> jax.Array:
    """Project volumes onto rows at each omega: ``sum_v a_ok(v) rho_pv`` (:eq:`ph-model` without M, x and b_o / 360).

    Parameters
    ----------
    rho
        [n_p, Nv] volumes per phase and voxel
    pos
        [Nv, 3] voxel positions (sample frame)
    om
        [n_o] omega bin centres (deg)
    ddty
        [n_o, n_k] each row's dty offset in each omega bin (0: a step scan)
    geo
        (k_in_lab, wedge, chi, y0, dty0, ystep)
    n_k
        Rows

    Returns
    -------
    jax.Array
        [n_p, n_o, n_k]
    """
    k_in, wedge, chi, y0, dty0, ystep = geo
    frame = default_frame(wedge, chi, y0)

    def step(_: None, od: tuple) -> tuple:
        o, d = od
        k0, t = voxel_rows(pos, k_in, o, d, frame, dty0, ystep, n_k)
        acc = jnp.zeros((rho.shape[0], n_k + 1), rho.dtype)
        for dk, wk in ((0, 1.0 - t), (1, t)):
            k = k0 + dk
            acc = acc.at[:, jnp.where((k >= 0) & (k < n_k), k, n_k)].add(rho * wk.astype(rho.dtype))
        return None, acc[:, :n_k]

    _, P = jax.lax.scan(step, None, (om, ddty))
    return jnp.moveaxis(P, 0, 1)


@partial(jax.jit, static_argnames=("n_k",))
def backproject(r: jax.Array, pos: jax.Array, om: jax.Array, ddty: jax.Array, geo: tuple, n_k: int) -> jax.Array:
    """Back-project onto voxels, the adjoint of :func:`project`: [n_p, n_o, n_k] -> [n_p, Nv]."""
    k_in, wedge, chi, y0, dty0, ystep = geo
    frame = default_frame(wedge, chi, y0)

    def step(acc: jax.Array, rod: tuple) -> tuple:
        ro, o, d = rod
        k0, t = voxel_rows(pos, k_in, o, d, frame, dty0, ystep, n_k)

        def at(k: jax.Array) -> jax.Array:
            return jnp.where((k >= 0) & (k < n_k), ro[:, jnp.clip(k, 0, n_k - 1)], 0.0)

        return acc + ((1.0 - t) * at(k0) + t * at(k0 + 1)).astype(acc.dtype), None

    acc, _ = jax.lax.scan(step, jnp.zeros((r.shape[0], pos.shape[0]), r.dtype), (jnp.moveaxis(r, 1, 0), om, ddty))
    return acc


@partial(jax.jit, static_argnames=("n_k",))
def model(rho: jax.Array, M: jax.Array, scale: jax.Array, pos: jax.Array, om: jax.Array, ddty: jax.Array, geo: tuple,
          n_k: int) -> jax.Array:  # fmt: skip
    """Compute the model sinogram (:eq:`ph-model`): [n_w, n_o, n_k]. ``scale`` [n_o, n_k] is b_o / 360 x the exposure."""
    return jnp.einsum("pw,pok->wok", M, project(rho, pos, om, ddty, geo, n_k)) * scale


@partial(jax.jit, static_argnames=("n_k",))
def adjoint(r: jax.Array, M: jax.Array, scale: jax.Array, pos: jax.Array, om: jax.Array, ddty: jax.Array, geo: tuple,
            n_k: int) -> jax.Array:  # fmt: skip
    """Apply the adjoint of :func:`model`: [n_w, n_o, n_k] -> [n_p, Nv]."""
    return backproject(jnp.einsum("pw,wok->pok", M, r * scale), pos, om, ddty, geo, n_k)


def fit(
    S: ArrayLike, M: ArrayLike, scale: ArrayLike, pos: ArrayLike, om: ArrayLike, ddty: ArrayLike, geo: tuple,
    n_iter: int | None = MAX_ITER, rtol: float = RTOL, log: Callable = print,
) -> tuple[np.ndarray, np.ndarray, dict]:  # fmt: skip
    """Fit each phase's volume in every voxel by MLEM, accelerated by SQUAREM (:eq:`ph-model`, :func:`squarem`).

    Plain Poisson MLEM on the weighted sums (a quasi-likelihood, theory page phases), from a uniform start.

    Parameters
    ----------
    S
        [n_w, n_o, n_k] the phase sinogram (:func:`sinogram`)
    M
        [n_p, n_w] the phases' templates (:func:`templates`)
    scale
        [n_o, n_k] b_o / 360 times each (omega bin, row)'s exposure
    pos, om, ddty, geo
        See :func:`project`
    n_iter, rtol
        SQUAREM's cap and stopping rule (:func:`anri.index.occupancy.squarem`)
    log
        Progress messages

    Returns
    -------
    rho: np.ndarray
        [n_p, Nv] volumes
    mu: np.ndarray
        [n_w, n_o, n_k] the model at the fit
    info: dict
        How the fit ended (:func:`anri.index.occupancy.squarem`)
    """
    S, M, scale = (jnp.asarray(a, jnp.float32) for a in (S, M, scale))
    pos, om, ddty = jnp.asarray(pos, jnp.float32), jnp.asarray(om, jnp.float32), jnp.asarray(ddty, jnp.float32)
    geo = tuple(jnp.asarray(g, jnp.float32) for g in geo)
    n_k = S.shape[2]
    args = (M, scale, pos, om, ddty, geo, n_k)
    norm = jnp.maximum(adjoint(jnp.ones_like(S), *args), 1e-30)
    d = S.ravel()
    block = min(BIN_BLOCK, 1 << int(np.ceil(np.log2(max(d.size, 2)))))  # a small sinogram is not padded to BIN_BLOCK

    def step(f: jax.Array) -> tuple:
        mu = model(f, *args).ravel()
        f_new = f * adjoint(censored_ratio(d, mu, 0.0, block=block).reshape(S.shape), *args) / norm
        dev, dec = np.asarray(jnp.stack([deviance(d, mu, 0.0, block=block), step_decrease(f, f_new, norm)]))
        return f_new, float(dev), float(dec)

    f0 = jnp.full(norm.shape, float(jnp.sum(S) / jnp.sum(norm)), jnp.float32)
    t0 = time.perf_counter()
    rho, info = squarem(step, f0, n_iter, log, label="phase MLEM", rtol=rtol)
    info["seconds"] = time.perf_counter() - t0
    return np.asarray(rho), np.asarray(model(rho, *args)), info


def unexplained(S: ArrayLike, mu: ArrayLike, pos: ArrayLike, om: ArrayLike, ddty: ArrayLike, geo: tuple) -> np.ndarray:
    """Return, per window and voxel, the share of the light on the rays through the voxel that the model leaves out.

    A back-projection, not a reconstruction: ``B[max(S - mu, 0)] / B[S]`` with B the back-projection
    (:func:`backproject`), so a missed grain shows as a bright spot blurred along its rays. 0 where no light passes.

    Returns
    -------
    np.ndarray
        [n_w, Nv]
    """
    S, mu = jnp.asarray(S, jnp.float32), jnp.asarray(mu, jnp.float32)
    pos, om, ddty = jnp.asarray(pos, jnp.float32), jnp.asarray(om, jnp.float32), jnp.asarray(ddty, jnp.float32)
    geo = tuple(jnp.asarray(g, jnp.float32) for g in geo)
    n_k = S.shape[2]
    num = backproject(jnp.maximum(S - mu, 0.0), pos, om, ddty, geo, n_k)
    den = backproject(S, pos, om, ddty, geo, n_k)
    return np.asarray(jnp.where(den > 0, num / jnp.maximum(den, 1e-30), 0.0))
