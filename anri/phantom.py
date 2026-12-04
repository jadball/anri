"""2D and 3D phantom microstructures on a reconstruction grid, for testing indexing and refinement.

The phantom follows the microstructures Anri targets (see ``AGENTS.md``): grains, each split into cells that are
misoriented a little from the grain (dislocation cells, solidification cells), and annealing twins as lamellae with
sharp boundaries. Optionally, as in deformed metals: cell orientations that accumulate from cell to cell like a
random walk, an intrinsic orientation spread inside each cell, and grains bent about one axis, so that peaks smear
into arcs (bananas). Orientations are piecewise constant on a fine grid, so a phantom voxel smaller than the scan step
puts several orientations in one scan voxel.

Grains are the cells of a Laguerre tessellation of seed points (:func:`laguerre`; equal weights give Voronoi cells):
uniform seeds, or seeds with a hard core and a spread of sizes (:func:`seeds`), as in well-sorted granular rocks.
Pores, and an elastic strain per grain, are optional.

A 2D map is one n x n layer in reconstruction order (see :func:`anri.geom.scan.recon_positions`); a 3D map is nz such
layers, layer k at sample height z = (k - (nz - 1) / 2) x step.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from jax.typing import ArrayLike

if TYPE_CHECKING:
    from ImageD11.sinograms.tensor_map import TensorMap

from anri.geom.scan import recon_positions
from anri.maths.rotation import random_rotations, rmat_from_axis_angle, small_rotations
from anri.maths.utils import float64


def _axis_angle(axis: ArrayLike, angle_deg: ArrayLike) -> np.ndarray:
    """:func:`anri.maths.rotation.rmat_from_axis_angle` on the host, in float64: [..., 3] axes, [...] angles (deg)."""
    with float64():
        return np.asarray(rmat_from_axis_angle(np.asarray(axis, float), np.asarray(angle_deg, float)))


def laguerre(pos: ArrayLike, seeds: ArrayLike, weights: ArrayLike | None = None, chunk: int = 2**20) -> tuple:
    """Label points by their Laguerre (power) cell: the seed i that minimises the power ``|x - s_i|^2 - w_i``.

    Without weights this is the Voronoi tessellation (the nearest seed). A weight is the square of a radius: a seed
    with a larger weight claims a larger cell. The search lifts each seed to one more dimension, ``(s_i, sqrt(W -
    w_i))`` with ``W = max w``, so that the squared distance from ``(x, 0)`` to it is the power plus ``W``: the nearest
    lifted seed (a k-d tree) is the Laguerre cell's. A cell can be empty, if its seed's neighbours outweigh it.

    Parameters
    ----------
    pos
        [N, d] points
    seeds
        [M, d] seed positions
    weights
        [M] weights (squared lengths, in the units of pos), default all equal
    chunk
        Points per query of the tree

    Returns
    -------
    label: np.ndarray
        [N] index of each point's seed
    power: np.ndarray
        [N] ``|x - s|^2 - w`` to that seed
    """
    from scipy.spatial import KDTree

    pos, seeds = np.asarray(pos, float), np.asarray(seeds, float)
    w = np.zeros(len(seeds)) if weights is None else np.asarray(weights, float)
    top = float(np.max(w))
    tree = KDTree(np.column_stack([seeds, np.sqrt(top - w)]))
    label = np.empty(len(pos), np.int64)
    power = np.empty(len(pos))
    for s in range(0, len(pos), chunk):
        q = pos[s : s + chunk]
        d, i = tree.query(np.column_stack([q, np.zeros(len(q))]))
        label[s : s + chunk], power[s : s + chunk] = i, d**2 - top
    return label, power


def seeds(
    n: int, half: ArrayLike, rng: np.random.Generator, radii: ArrayLike | None = None, hard_core: float = 0.0
) -> np.ndarray:
    """Draw n seed points in the box ``[-half, half]`` (2 or 3 dimensions), independent or with a hard core.

    Without a hard core the seeds are independent and uniform. With one they are placed by random sequential
    addition: seeds arrive uniformly and one is kept only if it is at least ``hard_core * (r_i + r_j)`` from every
    kept seed j. The radii ``r`` are the seeds' sizes (default: all equal, the radius of a ball or disk of the box's
    volume over n); ``hard_core`` is then the core's fraction of that radius, and the cores fill ``hard_core^d`` of
    the box. Random sequential addition jams at about 0.38 of the volume in 3D and 0.55 of the area in 2D, so keep
    ``hard_core`` below about 0.6. Seeds are placed in rounds, each trying every seed not yet placed, in the order of
    the radii given (sort them descending to place large grains first), and the i-th seed returned has radius
    ``radii[i]``.

    Parameters
    ----------
    n
        Number of seeds
    half
        [d] half-widths of the box, centred on the origin
    rng
        Random generator
    radii
        [n] seed radii (any scale: only their ratios and ``hard_core`` matter, with the box's size)
    hard_core
        Smallest distance between seeds i and j, as a fraction of ``r_i + r_j``

    Returns
    -------
    np.ndarray
        [n, d] seed positions
    """
    half = np.asarray(half, float)
    if hard_core <= 0:
        return rng.uniform(-half, half, (n, len(half)))
    from scipy.spatial import KDTree

    d = len(half)
    unit = np.pi if d == 2 else 4 * np.pi / 3
    r = np.full(n, (np.prod(2 * half) / (n * unit)) ** (1 / d)) if radii is None else np.asarray(radii, float)
    r = r * (np.prod(2 * half) / (unit * np.sum(r**d))) ** (1 / d)  # space-filling: the balls' volumes sum to the box's
    core = hard_core * r
    todo = np.arange(n)  # the seeds not yet placed, in order
    out = np.empty((n, d))
    placed = np.zeros(n, bool)
    for _ in range(1000):
        if len(todo) == 0:
            return out
        cand = rng.uniform(-half, half, (len(todo), d))
        c = core[todo]
        ok = np.ones(len(todo), bool)
        if placed.any():  # against the seeds already placed
            kept = np.flatnonzero(placed)
            tree = KDTree(out[kept])
            near = tree.query_ball_point(cand, c + core[kept].max())
            for i, nb in enumerate(near):
                if nb and np.any(np.linalg.norm(out[kept[nb]] - cand[i], axis=1) < c[i] + core[kept[nb]]):
                    ok[i] = False
        if ok.sum() > 1:  # among this round's candidates, in order: a later one loses to an earlier one kept
            idx = np.flatnonzero(ok)
            pairs = KDTree(cand[idx]).query_pairs(2 * c[idx].max(), output_type="ndarray")
            if len(pairs):
                a, b = idx[pairs.min(1)], idx[pairs.max(1)]
                clash = np.linalg.norm(cand[a] - cand[b], axis=1) < c[a] + c[b]
                order = np.argsort(b[clash], kind="stable")
                a, b = a[clash][order], b[clash][order]
                js, starts = np.unique(b, return_index=True)
                for j, rivals in zip(js, np.split(a, starts[1:])):  # increasing j: earlier rivals are settled first
                    if np.any(ok[rivals]):
                        ok[j] = False
        out[todo[ok]] = cand[ok]
        placed[todo[ok]] = True
        todo = todo[~ok]
    msg = f"placed only {n - len(todo)} of {n} seeds with hard_core {hard_core}: lower it"
    raise ValueError(msg)


def brownian_field(xy: ArrayLike, step: float, scale: float, rms_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Sample a 2D or 3D Brownian random field of rotation vectors: increments grow like a random walk with distance.

    Each of the 3 components is an independent Gaussian field whose increments have variance proportional to distance
    (spectrum ~ 1 / k^(d + 1) in d dimensions), made by FFT on a grid of spacing ``step`` (twice the points' extent, so
    it does not wrap) and scaled so that points ``scale`` apart differ by ``rms_deg`` rms per component. The grid holds
    3 m^d complex numbers, m about twice the extent over ``step``: in 3D, choose ``step`` near the scale of interest.

    Parameters
    ----------
    xy
        [N, d] points, d = 2 or 3
    step
        Grid spacing
    scale
        Distance at which the rms difference is ``rms_deg``
    rms_deg
        Rms difference per component at ``scale``, degrees
    rng
        Random generator

    Returns
    -------
    np.ndarray
        [N, 3] rotation vectors at the points (nearest grid node), degrees
    """
    xy = np.asarray(xy, float)
    d = xy.shape[1]
    lo = xy.min(0)
    m = int(2 * np.ceil(np.ptp(xy, 0).max() / step + 2))
    freqs = np.meshgrid(*[np.fft.fftfreq(m, step)] * d, indexing="ij")
    k = np.hypot(*freqs) if d == 2 else np.sqrt(sum(f**2 for f in freqs))
    amp = np.where(k > 0, k, np.inf) ** (-(d + 1) / 2)
    noise = rng.normal(size=(3,) + (m,) * d) + 1j * rng.normal(size=(3,) + (m,) * d)
    f = np.real(np.fft.ifftn(noise * amp, axes=tuple(range(1, d + 1))))  # [3, m, ...]
    lag = max(1, round(scale / step))
    d2 = np.mean((f[:, lag:] - f[:, :-lag]) ** 2)  # mean square increment at the scale, per component
    f *= rms_deg / np.sqrt(d2)
    idx = np.round((xy - lo) / step).astype(int).T
    return f[(slice(None), *idx)].T


def polycrystal(
    n: int,
    step: float,
    radius: float,
    n_grains: int,
    cell_size: float = 1.5,
    cell_spread_deg: float = 0.3,
    twin_grains: int = 1,
    twin_axis: tuple[float, float, float] = (1.0, 1.0, 1.0),
    twin_angle_deg: float = 60.0,
    twin_period: float = 5.0,
    twin_thickness: float = 2.0,
    cell_walk_deg: float = 0.0,
    cell_sig_deg: float = 0.0,
    bend_grains: int = 0,
    bend_deg: float = 1.0,
    nz: int | None = None,
    size_sigma: float = 0.0,
    hard_core: float = 0.0,
    porosity: float = 0.0,
    strain_rms: float = 0.0,
    seed: int = 0,
) -> dict:
    """Make a disk- or cylinder-shaped polycrystal of grains with misoriented cells and twin lamellae.

    The sample is a disk (2D) or, with ``nz``, a cylinder of nz layers about the z axis. Its grains are the Laguerre
    cells (:func:`laguerre`) of ``n_grains`` seeds in the sample's bounding box, with random orientations. By default
    the seeds are uniform and the cells Voronoi cells, which gives a wide spread of grain sizes. ``hard_core`` and
    ``size_sigma`` make them more regular (:func:`seeds`): seeds kept apart, each with a radius from a lognormal
    distribution whose square is its Laguerre weight, so that grains take sizes near their seeds' (equivalent
    diameters spread by about ``size_sigma``, in log). Grains on the surface are cut by it.

    ``porosity`` empties that fraction of the sample: a point is a pore if its power to its seed (:func:`laguerre`) is
    above a cut, so each grain is its cell intersected with a ball about its seed, of radius ``sqrt(w + cut)``, and
    pores sit where grains meet, as between the rounded grains of a sandstone. The cut is the power's quantile over the
    sample, so the porosity is met to a voxel.

    Each grain is split into Voronoi cells of about ``cell_size`` (across grain boundaries alike), each turned from its
    grain by a small random rotation. The ``twin_grains`` largest grains carry twin lamellae: the twin is the grain
    turned by ``twin_angle_deg`` about the crystal direction ``twin_axis`` (60 degrees about <111> is the Sigma3 twin
    of FCC metals), in lamellae ``twin_thickness`` thick every ``twin_period`` with the twin plane normal to that axis.

    Three options make orientation vary along the rays, as in deformed metals (all off by default):

    - **Accumulating cells** (``cell_walk_deg``): on top of its own random rotation, each cell is turned by a random
      field sampled at the cell's seed, whose increments grow like a random walk with distance (a Brownian field,
      each rotation-vector component independent). Two cells ``cell_size`` apart differ by ``cell_walk_deg`` rms per
      component, cells ``d`` apart by ``cell_walk_deg * sqrt(d / cell_size)``. Cells stay constant inside, with sharp
      boundaries.
    - **Intrinsic spread** (``cell_sig_deg``): the standard deviation of each component of a small rotation spread
      inside every voxel (dislocations within a cell, and what the beam height averages), returned as a "sig_rot" map
      in radians, as the renderer takes it (:func:`anri.fwd.render.render_row`).
    - **Bent grains** (``bend_grains``): that many grains (the largest after the twinned ones) turn steadily about one
      random axis along one random direction, by ``bend_deg`` per ``radius`` of distance, about the grain's centre:
      lattice curvature with one dominant axis.

    ``strain_rms`` gives each grain an elastic strain, returned per grain as "strain" and applied by :func:`tensormap`:
    ``e = strain_rms (G + G^T) / 2`` with G a matrix of independent unit Gaussians, in the sample frame. Its
    distribution is the same in every frame (diagonal components of standard deviation ``strain_rms``, off-diagonal
    ``strain_rms / sqrt 2``).

    Cells are made only if they turn something (``cell_spread_deg`` or ``cell_walk_deg``); otherwise each grain is one
    cell. Each option draws from its own random stream, so a phantom without them is the same as before they existed.
    A 3D phantom holds about 120 bytes per voxel, and :func:`tensormap` about as much again.

    Parameters
    ----------
    n
        Grid of n x n voxels per layer (reconstruction order)
    step
        Voxel size
    radius
        Disk or cylinder radius, same units as step
    n_grains
        Number of grains (seeds)
    cell_size
        Typical cell size
    cell_spread_deg
        Standard deviation of each component of a cell's rotation from its grain, degrees
    twin_grains
        How many grains are twinned
    twin_axis, twin_angle_deg
        The twin rotation, about a crystal direction
    twin_period, twin_thickness
        Lamella spacing and thickness
    cell_walk_deg
        Rms difference per rotation-vector component between cells ``cell_size`` apart, from the accumulating field,
        degrees
    cell_sig_deg
        Intrinsic spread inside each voxel, degrees (standard deviation per rotation-vector component)
    bend_grains
        How many grains are bent
    bend_deg
        Bend of those grains: degrees of rotation per ``radius`` of distance along the bend direction
    nz
        Layers of a 3D phantom (None: a 2D disk). Layer k is at z = (k - (nz - 1) / 2) x step
    size_sigma
        Standard deviation of the log of the seeds' radii (0: equal sizes, Voronoi cells)
    hard_core
        Smallest distance between seeds, as a fraction of their radii's sum (0: independent seeds), see :func:`seeds`
    porosity
        Fraction of the sample that is pore
    strain_rms
        Standard deviation of each grain's diagonal strain components
    seed
        Random seed

    Returns
    -------
    dict
        Maps of shape [n, n] (2D) or [nz, n, n] (3D), each layer in reconstruction order: "U" [..., 3, 3] (crystal to
        sample; NaN outside and in pores), "grain" and "cell" (-1 outside and in pores), "twin" and "inside" (bool:
        voxels holding crystal); "pos" [N, 3], the voxel positions, layer by layer; with ``cell_sig_deg``, "sig_rot"
        (radians, NaN outside); and with ``strain_rms``, "strain" [n_grains, 3, 3], each grain's strain
    """
    rng = np.random.default_rng(seed)
    d = 2 if nz is None else 3
    layer = np.asarray(recon_positions(n, step), float)
    pos = layer if nz is None else np.concatenate([layer + [0.0, 0.0, (k - (nz - 1) / 2) * step] for k in range(nz)])
    x = pos[:, :d]
    half = np.array([radius, radius, (nz or 1) * step / 2][:d])
    sample = np.linalg.norm(pos[:, :2], axis=1) <= radius
    radii = weights = None
    if size_sigma > 0:  # sizes and the hard core draw from their own stream
        radii = np.sort(np.exp(size_sigma * np.random.default_rng([seed, 3]).normal(size=n_grains)))[::-1]
    if hard_core > 0:
        g_seeds = seeds(n_grains, half, np.random.default_rng([seed, 4]), radii, hard_core)
    else:
        g_seeds = seeds(n_grains, half, rng)
    if radii is not None:
        unit = np.pi if d == 2 else 4 * np.pi / 3
        r = radii * (np.prod(2 * half) / (unit * np.sum(radii**d))) ** (1 / d)  # space-filling radii
        weights = r**2
    grain, power = laguerre(x, g_seeds, weights)
    inside = sample.copy()
    if porosity > 0:
        inside &= power <= np.quantile(power[sample], 1 - porosity)
    U_g = random_rotations(n_grains, rng)
    if cell_spread_deg > 0 or cell_walk_deg > 0:
        volume = np.pi * radius**2 if nz is None else np.pi * radius**2 * nz * step
        n_cells = max(1, int(volume / cell_size**d))
        cell_seeds = rng.uniform(-half, half, (n_cells, d))
        cell = laguerre(x, cell_seeds)[0]
        U = small_rotations(n_cells, cell_spread_deg, rng)[cell] @ U_g[grain]
    else:
        cell_seeds, cell = np.empty((0, d)), grain.copy()
        U = U_g[grain]
    twin = np.zeros(len(x), bool)
    axis_c = np.asarray(twin_axis, float) / np.linalg.norm(twin_axis)
    largest = np.argsort(np.bincount(grain[inside], minlength=n_grains))[::-1]
    for g in largest[:twin_grains]:
        normal = U_g[g] @ axis_c  # the twin plane's normal in the sample frame
        if nz is None:  # spacing along the plane's trace in the disk
            dist = x @ normal[:2] / max(np.linalg.norm(normal[:2]), 1e-6)
        else:
            dist = x @ normal
        t = (grain == g) & (np.mod(dist, twin_period) < twin_thickness)
        U[t] = _axis_angle(normal, twin_angle_deg) @ U[t]
        twin |= t
    rng2 = np.random.default_rng([seed, 1])  # their own stream, so the rest is unchanged
    if cell_walk_deg > 0:
        walk = brownian_field(cell_seeds, step if nz is None else cell_size / 2, cell_size, cell_walk_deg, rng2)
        angle = np.linalg.norm(walk, axis=1)
        U = _axis_angle(walk + (angle == 0)[:, None], angle)[cell] @ U
    if bend_grains > 0:
        order = [g for g in largest if g not in set(largest[:twin_grains].tolist())]
        for g in order[:bend_grains]:
            m = grain == g
            axis = rng2.normal(size=3)
            if nz is None:
                phi = rng2.uniform(0.0, 2 * np.pi)
                direction = np.array([np.cos(phi), np.sin(phi)])
            else:
                direction = rng2.normal(size=3)
                direction /= np.linalg.norm(direction)
            dist = (x[m] - x[m & inside].mean(0)) @ direction
            U[m] = _axis_angle(np.broadcast_to(axis, (m.sum(), 3)), bend_deg * dist / radius) @ U[m]
    U[~inside] = np.nan
    shape = (n, n) if nz is None else (nz, n, n)
    out = {}
    if cell_sig_deg > 0:
        out["sig_rot"] = np.where(inside, np.radians(cell_sig_deg), np.nan).reshape(shape)
    if strain_rms > 0:
        G = np.random.default_rng([seed, 2]).normal(size=(n_grains, 3, 3))
        out["strain"] = strain_rms * (G + np.swapaxes(G, 1, 2)) / 2
    return {
        **out,
        "U": U.reshape(*shape, 3, 3),
        "grain": np.where(inside, grain, -1).reshape(shape),
        "cell": np.where(inside, cell, -1).reshape(shape),
        "twin": (twin & inside).reshape(shape),
        "inside": inside.reshape(shape),
        "pos": pos,
    }


def _chunked(f: Callable, arrays: tuple, n: int, chunk: int) -> np.ndarray:
    """Apply f to rows [0, n) of the arrays, chunk rows at a time, padding the last chunk so every call has one shape."""
    out = []
    for s in range(0, n, chunk):
        idx = np.minimum(np.arange(s, s + chunk), n - 1)
        out.append(np.asarray(f(*(a[idx] for a in arrays)))[: min(chunk, n - s)])
    return np.concatenate(out) if out else np.empty(0)


def tensormap(
    ph: dict, lattice_parameters: ArrayLike, spacegroup: int, phase_name: str, step: float, chunk: int = 2**18,
    ipf: bool = True,
) -> TensorMap:  # fmt: skip
    """Turn a phantom from :func:`polycrystal` into a single-phase ImageD11 TensorMap, with its truth maps.

    Parameters
    ----------
    ph
        Output of :func:`polycrystal`
    lattice_parameters
        a, b, c, alpha, beta, gamma
    spacegroup
        Space group number
    phase_name
        Name of the phase
    step
        Voxel size, as passed to :func:`polycrystal`
    chunk
        Voxels per call when computing UBIs and misorientations
    ipf
        Add ImageD11's inverse pole figure colours along sample x, y and z ("ipf_x", "ipf_y", "ipf_z":
        ``TensorMap.get_ipf_maps``), the usual way to look at a map (e.g. in ParaView, ``TensorMap.to_paraview``).
        When every grain has one UBI, each grain is coloured once (``unitcell.get_ipf_colour_from_ubi``, the same
        colours): seconds rather than minutes for a large grain map

    Returns
    -------
    TensorMap
        ``ImageD11.sinograms.tensor_map.TensorMap`` of shape (1, n, n) (2D) or (nz, n, n) (3D) with "UBI" (strained
        by the grain's "strain", if the phantom has one: ``UBI = (U B)^-1 (I + e)``, the lattice vectors stretched by
        I + e), "phase_ids" (0 inside, -1 outside and in pores), "density" (1 inside, 0 outside and in pores: the
        renderer's weight, :func:`anri.io.imaged11.entries_from_tensormap`), "labels" (grain), "cell", "twin" (int8)
        and "misorientation": each voxel's disorientation in degrees from its grain's mean orientation (taken over the
        grain's non-twin voxels); "sig_rot" (radians) if the phantom has an intrinsic spread; and the IPF colours
    """
    import jax

    from anri.crystal.lattice import U_B_to_UBI
    from anri.crystal.orientation import disorientation, laue_rotations
    from anri.crystal.structure import B_matrix, symmetry_matrices
    from anri.io.imaged11 import tensormap_from_recon
    from anri.maths.rotation import mean_rotation

    B = np.asarray(B_matrix(np.asarray(lattice_parameters, float)))
    ops = laue_rotations(symmetry_matrices(int(spacegroup)), B)
    shape = ph["inside"].shape
    inside, grain, twin = ph["inside"].ravel(), ph["grain"].ravel(), ph["twin"].ravel()
    U = ph["U"].reshape(-1, 3, 3)
    n_g = int(grain.max(initial=-1)) + 1
    # each grain's mean orientation: the sum of its rotations, projected (over its non-twin voxels if it has any)
    sums = np.zeros((2, n_g, 9))
    counts = np.zeros((2, n_g))
    for t, m in enumerate((inside & ~twin, inside)):
        counts[t] = np.bincount(grain[m], minlength=n_g)
        for c in range(9):
            sums[t, :, c] = np.bincount(grain[m], U[m].reshape(-1, 9)[:, c], minlength=n_g)
    total = np.where(counts[0][:, None] > 0, sums[0], sums[1]).reshape(n_g, 1, 3, 3)
    with float64():  # grain spreads are small: a plain mean of the rotations
        mean_g = np.asarray(jax.vmap(mean_rotation)(total, np.ones((n_g, 1))))
    idx = np.flatnonzero(inside)
    mis = np.full(len(U), np.nan)
    mis[idx] = _chunked(lambda a, b: disorientation(a, b, ops), (U[idx], mean_g[grain[idx]]), len(idx), chunk)
    ubi = np.full_like(U, np.nan)
    with float64():  # phantom strains are ~1e-5: keep UBI in float64
        ubi[idx] = _chunked(lambda u: U_B_to_UBI(u, B), (U[idx],), len(idx), chunk)
    if "strain" in ph:
        ubi[idx] = ubi[idx] @ (np.eye(3) + ph["strain"][grain[idx]])
    maps = {
        "UBI": ubi.reshape(*shape, 3, 3),
        "phase_ids": np.where(ph["inside"], 0, -1),
        "density": ph["inside"].astype(float),
        "labels": ph["grain"],
        "cell": ph["cell"],
        "twin": ph["twin"].astype(np.int8),
        "misorientation": mis.reshape(shape),
    }
    if "sig_rot" in ph:
        maps["sig_rot"] = ph["sig_rot"]
    first = np.full(n_g, -1)  # one voxel of each grain
    first[grain[idx][::-1]] = idx[::-1]
    per_grain = ipf and np.array_equal(ubi[idx], ubi[first[grain[idx]]])
    if per_grain:  # one UBI per grain: colour each grain once, as TensorMap.get_ipf_maps colours each voxel
        from ImageD11.unitcell import unitcell

        cell = unitcell(list(np.asarray(lattice_parameters, float)), int(spacegroup))
        present = first >= 0
        for axis, letter in zip(np.eye(3), "xyz"):
            rgb_g = np.zeros((n_g, 3))
            rgb_g[present] = cell.get_ipf_colour_from_ubi(ubi[first[present]], axis)
            rgb = np.zeros((len(U), 3))
            rgb[idx] = rgb_g[grain[idx]]
            maps[f"ipf_{letter}"] = rgb.reshape(*shape, 3)
    tmap = tensormap_from_recon(maps, lattice_parameters, spacegroup, phase_name, step, layered=len(shape) == 3)
    if ipf and not per_grain:
        tmap.get_ipf_maps()
    return tmap
