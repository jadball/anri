"""Orientation populations per voxel from fitted occupancies."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.crystal.orientation import closest_equivalent
from anri.maths.rotation import mean_rotation, rotation_angle

from .data import B_E, B_O, R_E, R_O

N_POP = 4  # populations per voxel at most


def radius(orientation_step: float, fit_bin: float = max(B_E * R_E, B_O * R_O)) -> float:
    """Return the population radius (deg) for a fit of orientations orientation_step apart, on bins of fit_bin (deg).

    The larger of what the data resolve and what the orientations' spacing smears:

    - one bin of the fit's histogram (fit_bin, the wider of eta and omega; 1 deg by default): a misorientation moves spots by about as much in eta or omega, so
      populations closer than a bin share bins in every reflection and the data cannot tell them apart;
    - 1.8 x orientation_step: one orientation between the fitted ones is shared among its neighbours, up to sqrt(3)
      steps apart.

    A fit with levels (0.1 deg) gets the bin; a plain fit of a 2.5 deg grid, 4.5 deg.
    """
    return max(fit_bin, 1.8 * orientation_step)


@partial(jax.jit, static_argnames=("m", "p"))
def _populations(
    f: jax.Array, cand: jax.Array, U_list: jax.Array, ops: jax.Array, radius: float, eps: float, m: int, p: int
) -> tuple:
    def one(fv: jax.Array, cv: jax.Array) -> tuple:
        total = jnp.maximum(jnp.sum(fv), 1e-30)
        fm, i = jax.lax.top_k(fv, m)
        Um = U_list[cv[i]]  # [m, 3, 3]
        valid = fm > eps * fm[0]  # relative to the largest, so an occupied voxel always seeds a population
        assigned = jnp.full(m, -1)
        out = []
        for q in range(p):
            free = valid & (assigned < 0)
            seed = jnp.argmax(free)  # the most occupied free candidate (they are sorted)
            aligned, ang = closest_equivalent(Um[seed], Um, ops)  # each candidate's equivalent closest to the seed
            member = free & free[seed] & (ang <= radius)
            assigned = jnp.where(member, q, assigned)
            w = jnp.where(member, fm, 0.0)
            sw = jnp.sum(w)
            mean = mean_rotation(aligned, w)
            a = rotation_angle(mean.T @ aligned)
            out.append((sw / total, mean, jnp.sqrt(jnp.sum(w * a**2) / jnp.maximum(sw, 1e-30)), jnp.sum(member)))
        frac, mean, spread, n = (jnp.stack(x) for x in zip(*out))
        order = jnp.argsort(-frac)  # largest first: a population of several candidates can outweigh the first seed
        return frac[order], mean[order], spread[order], n[order]

    return jax.vmap(one)(f, cand)


def group(
    f: ArrayLike,
    cand: ArrayLike,
    U_list: ArrayLike,
    ops: ArrayLike,
    radius_deg: float,
    p: int = 4,
    m: int | None = None,
    eps: float = 0.02,
    vb: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group each voxel's occupied candidate orientations into up to p populations.

    A voxel's candidates above ``eps`` x its most occupied one are grouped greedily: the most occupied
    free candidate seeds a population, and every free candidate within ``radius_deg`` of it (over the Laue group) joins.
    Each population gets its share of the voxel's occupancy, the occupancy-weighted mean of its members (aligned to
    the seed over the symmetry, then projected back to a rotation) and their weighted rms misorientation from that
    mean. Populations closer than the radius come out as one, with a larger spread: what the data cannot separate is
    reported as a mean and a spread. The spread includes the orientation grid's own spacing (one orientation between
    grid points shares itself among the nearby points), so it is an upper bound.

    Parameters
    ----------
    f, cand
        [Nv, K] occupancies and orientation indices, from :func:`anri.index.occupancy.fit_occupancy`
    U_list
        [Nq, 3, 3] the orientations that cand indexes
    ops
        [n, 3, 3] Laue-group rotations, from :func:`anri.crystal.orientation.laue_rotations`
    radius_deg
        Largest misorientation from a population's seed, e.g. :func:`radius`
    p
        Populations per voxel at most
    m
        Candidates considered per voxel, the most occupied (default: all). Fractions are shares of the voxel's whole
        occupancy, so fewer than a fit leaves per voxel under-reports a population spread over many candidates (a
        fit's later levels spread a grain over many children)
    eps
        Smallest occupancy considered, as a fraction of the voxel's most occupied candidate
    vb
        Voxels per call (default: 2^18 / m, a few hundred MB)

    Returns
    -------
    fraction: np.ndarray
        [Nv, p] share of each voxel's occupancy (0 where absent), largest first; the other outputs in the same order
    U: np.ndarray
        [Nv, p, 3, 3] mean orientations
    spread: np.ndarray
        [Nv, p] rms misorientation from the mean, degrees
    n: np.ndarray
        [Nv, p] candidates in each population
    """
    f, cand = np.asarray(f, np.float32), np.asarray(cand, np.int32)
    U_list, ops = jnp.asarray(U_list, jnp.float32), jnp.asarray(ops, jnp.float32)
    radius = float(np.radians(radius_deg))
    nv = f.shape[0]
    m = f.shape[1] if m is None else min(m, f.shape[1])
    vb = max(1, (1 << 18) // m) if vb is None else vb
    out = []
    for s0 in range(0, nv, vb):
        fb, cb = f[s0 : s0 + vb], cand[s0 : s0 + vb]
        n = len(fb)
        pad = vb - n if nv > vb else 0
        res = _populations(
            jnp.pad(fb, ((0, pad), (0, 0))), jnp.pad(cb, ((0, pad), (0, 0))), U_list, ops, radius, eps, m, p
        )
        out.append([np.asarray(x)[:n] for x in res])
    frac, U, spread, n = (np.concatenate(x) for x in zip(*out))
    return frac, U, np.degrees(spread), n


def select_occupied(tot: np.ndarray, mask: np.ndarray, occupied: float) -> np.ndarray:
    """Return the voxels in the mask above occupied x the 99th percentile of the total occupancy in the mask.

    Parameters
    ----------
    tot
        [Nv] each voxel's total occupancy
    mask
        [Nv] the voxels fitted
    occupied
        See :func:`anri.index.stages.stage_populations`
    """
    return mask & (tot > occupied * np.percentile(tot[mask], 99))


def select_populations(tot: np.ndarray, mask: np.ndarray, frac: np.ndarray, occupied: float,
                       min_frac: float) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Return the occupied voxels and the populations reported in them.

    Parameters
    ----------
    tot
        [Nv] each voxel's total occupancy
    mask
        [Nv] the voxels fitted
    frac
        [Nv, P] each population's fraction of its voxel (:func:`anri.index.populations.group`)
    occupied, min_frac
        See :func:`anri.index.stages.stage_populations`

    Returns
    -------
    occupied, present: np.ndarray
        [Nv] voxels in the mask above occupied x the 99th percentile of the total occupancy in the mask; [Nv, P]
        populations holding at least min_frac in occupied voxels (the main one always)
    """
    occ = select_occupied(tot, mask, occupied)
    present = (frac >= min_frac) & occ[:, None]
    present[:, 0] = occ  # the main population always
    return occ, present


def occupancy_weighted(rgb: np.ndarray, occupancy: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    """Colours dimmed by occupancy: rgb x occupancy / its percentile over occupied voxels, clipped to [0, 1].

    Parameters
    ----------
    rgb
        [..., 3] colours, e.g. an IPF map
    occupancy
        [...] total occupancy per voxel
    percentile
        Occupancy that gets full brightness, as a percentile of the occupied voxels' (default 99)

    Returns
    -------
    np.ndarray
        [..., 3] dimmed colours
    """
    occupancy = np.asarray(occupancy, float)
    scale = np.percentile(occupancy[occupancy > 0], percentile) if np.any(occupancy > 0) else 1.0
    return np.asarray(rgb, float) * np.clip(occupancy / scale, 0.0, 1.0)[..., None]
