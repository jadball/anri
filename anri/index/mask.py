"""A sample mask on the indexer's voxel grid: the sample's support in the projections, the scanned disc, or a polygon.

The default (:func:`support_mask`) keeps the voxels whose row is lit at every omega the scan covers them: a voxel in
air has some omega where the beam through it misses the sample. Within the scanned dty range that is the sample's
convex hull, wherever the beam reaches it, also outside the disc it sees at every omega (:func:`disc_mask`), so a
sample larger than the disc is fitted whole instead of piling its intensity onto the disc's edge. A quick
reconstruction (:func:`reconstruct`, as ImageD11's ``tomo_2_map``: log intensities, filtered back-projection) can be
thresholded instead (Otsu, then the convex hull, as ImageD11's ``threshold_mask``), or a mask drawn by hand
(:func:`draw_mask`, as ImageD11's ``InteractiveMask``). Images are in reconstruction order, so ``mask.ravel()`` lines
up with the voxels of :func:`anri.geom.scan.recon_positions`.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from scipy.ndimage import median_filter

from anri.geom.gonio import find_dty_for_beam_xy
from anri.geom.scan import recon_positions, regrid, sino_shift_and_pad
from anri.io.imaged11 import geometry_frame

from .data import scan_beam

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def ramp_filter(sino: ArrayLike) -> np.ndarray:
    """Filter each projection (row of ``sino`` [omega, dty]) along dty with a Hamming-windowed ramp.

    As ImageD11's ``run_iradon`` with ``filter_name="hamming"``, for filtered back-projection (Kak and Slaney,
    1988) [1]_, but each projection is continued past its ends (:func:`extend`) rather than by zeros: a sample larger
    than the scanned rows is cut off there, and the ramp filter turns a cut into a tail that streaks the image.

    References
    ----------
    .. [1] Kak, A.C., Slaney, M., 1988. Principles of Computerized Tomographic Imaging. IEEE Press, New York. Reprinted
       2001, SIAM, Philadelphia. https://doi.org/10.1137/1.9780898719277
    """
    sino = np.asarray(sino, float)
    n = sino.shape[1]
    nf = 2 ** int(np.ceil(np.log2(2 * n)))
    fr = np.fft.fftfreq(nf)
    filt = np.abs(fr) * (0.54 + 0.46 * np.cos(2 * np.pi * fr))
    return np.real(np.fft.ifft(np.fft.fft(extend(sino, nf), axis=1) * filt, axis=1))[:, :n]


def extend(sino: ArrayLike, nf: int) -> np.ndarray:
    """Continue each projection [omega, n] to nf rows, periodically: from its last row down to 0, then up to its first.

    The p = nf - n new rows fall by a half cosine, w(u) = (1 + cos pi u) / 2: the first h = p // 2 from the last row's
    value, x[n-1] w(j / (h + 1)) at j = 1..h, the rest up to the first row's, x[0] w((p + 1 - j) / (p - h + 1)) at
    j = h+1..p. The projection then has no jump at either end (nor where the period wraps round).
    """
    sino = np.asarray(sino, float)
    n = sino.shape[1]
    p = nf - n
    h = p // 2
    j = np.arange(1, p + 1)
    w = np.where(j <= h, 0.5 * (1 + np.cos(np.pi * j / (h + 1))), 0.0)
    v = np.where(j > h, 0.5 * (1 + np.cos(np.pi * (p + 1 - j) / (p - h + 1))), 0.0)
    return np.concatenate([sino, sino[:, -1:] * w + sino[:, :1] * v], 1)


def voxel_rows(pos: jax.Array, k_in: jax.Array, o: jax.Array, d: jax.Array, frame: dict, dty0: float, ystep: float,
               n_k: int) -> tuple[jax.Array, jax.Array]:  # fmt: skip
    """Return the row below each voxel's beam position at omega ``o``, and how far towards the next.

    The voxel at ``pos`` [Nv, 3] is in the beam at the dty of :func:`anri.geom.gonio.find_dty_for_beam_xy` in the
    scan's ``frame`` (:func:`anri.io.imaged11.geometry_frame`); ``d`` [n_k] is each row's offset from its nominal dty at
    this omega (0 for a step scan). Linear between the two rows: row ``k0`` takes ``1 - t``, row ``k0 + 1`` takes
    ``t`` (rows outside ``[0, n_k)`` take nothing).

    Returns
    -------
    k0, t: jax.Array
        [Nv] each
    """
    fk = (find_dty_for_beam_xy(pos, k_in, o, frame) - dty0) / ystep
    fk = fk - d[jnp.clip(jnp.round(fk).astype(jnp.int32), 0, n_k - 1)] / ystep
    k0 = jnp.floor(fk).astype(jnp.int32)
    return k0, fk - k0


@jax.jit
def backproject(
    sino: jax.Array, om_deg: jax.Array, pos: jax.Array, y0: float, dty0: float, ystep: float,
    ddty: jax.Array | None = None, k_in_lab: ArrayLike | None = None, wedge: float = 0.0, chi: float = 0.0,
) -> jax.Array:  # fmt: skip
    """Back-project a sinogram [omega, row] onto voxels at ``pos`` [Nv, 3], linearly between rows.

    A voxel is in the beam at the dty of :func:`anri.geom.gonio.find_dty_for_beam_xy` (beam ``k_in_lab``, rotation axis
    tilted by ``wedge`` and ``chi``), as in :func:`anri.index.occupancy.system`; ``ddty`` [row, omega] is each row's offset
    from its nominal dty (fly, helical scans: :func:`anri.index.data.dty_offsets`).
    """
    frame = geometry_frame(wedge, chi, y0)
    n_k = sino.shape[1]
    dd = jnp.zeros((sino.shape[0], n_k), sino.dtype) if ddty is None else jnp.asarray(ddty, sino.dtype).T

    def step(acc: jax.Array, so: tuple) -> tuple:
        row, o, d = so
        k0, t = voxel_rows(pos, k_in, o, d, frame, dty0, ystep, n_k)

        def at(k: jax.Array) -> jax.Array:
            return jnp.where((k >= 0) & (k < n_k), row[jnp.clip(k, 0, n_k - 1)], 0.0)

        return acc + ((1 - t) * at(k0) + t * at(k0 + 1)).astype(acc.dtype), None

    k_in = jnp.asarray((1.0, 0.0, 0.0) if k_in_lab is None else k_in_lab)  # default: along lab x
    acc, _ = jax.lax.scan(step, jnp.zeros(pos.shape[0], jnp.float32), (sino, jnp.asarray(om_deg), dd))
    return acc / sino.shape[0]


def reconstruct(H: ArrayLike, n_rings: int, n_e: int, n_o: int, scan: dict, b_o: float, nr: int) -> np.ndarray:
    """Reconstruct the whole sample from the indexer's histogram, for a mask (or to check y0).

    Parameters
    ----------
    H
        [n_rings * n_e * n_o * n_rows] histogram, rows last (:func:`anri.index.data.histogram_pixels`)
    n_rings, n_e, n_o
        Its rings, eta bins and omega bins
    scan
        "y0", "dty0", "ystep", "n_rows", "om0" and optionally "ddty" (as :func:`anri.index.occupancy.system`)
    b_o
        Omega bin width (degrees)
    nr
        Voxels per side of the reconstruction grid (:func:`anri.geom.scan.recon_positions`)

    Returns
    -------
    np.ndarray
        [nr, nr] image in reconstruction order
    """
    from anri.geom.scan import recon_positions

    H4 = np.asarray(H).reshape(n_rings, n_e, n_o, scan["n_rows"])
    if "exposure" in scan:  # bins with fewer or more frames than a full one: scaled to one
        ex = np.asarray(scan["exposure"]).T  # [omega, row]
        H4 = H4 / np.where(ex > 0, ex, 1.0)
    sino = np.log1p(H4).sum((0, 1))  # [omega, row]
    om = scan["om0"] + (np.arange(n_o) + 0.5) * b_o
    dty0, ddty = scan["dty0"], scan.get("ddty")
    if n_o * b_o >= 360.0 - 1e-6:  # a full turn: one projection per direction, both halves joined
        if ddty is not None:  # the rows where they really were (fly scans, a drift), before the halves are joined
            sino, ddty = shift_rows(sino, ddty, scan["ystep"]), None
        sino, om, dty0 = stitch_turn(sino, om, scan["y0"], scan["dty0"], scan["ystep"])
    pos = jnp.asarray(recon_positions(nr, scan["ystep"]), jnp.float32)
    k_in, wedge, chi = scan_beam(scan)
    rec = backproject(jnp.asarray(ramp_filter(sino), jnp.float32), jnp.asarray(om, jnp.float32), pos,
                      scan["y0"], dty0, scan["ystep"], ddty, k_in, wedge, chi)  # fmt: skip
    return np.asarray(rec).reshape(nr, nr)


def shift_rows(sino: ArrayLike, ddty: ArrayLike, ystep: float) -> np.ndarray:
    """Resample each projection onto the nominal rows, from where its rows really were.

    Row k at omega bin o was at its nominal dty + ``ddty[k, o]`` (fly scans, a drift: as
    :func:`anri.index.occupancy.system`); each projection is interpolated linearly at the nominal rows from those
    positions (held at its ends).

    Parameters
    ----------
    sino
        [n_o, n_rows] projections
    ddty
        [n_rows, n_o] each row's offset per omega bin, in the units of dty
    ystep
        dty step

    Returns
    -------
    np.ndarray
        [n_o, n_rows]
    """
    sino = jnp.asarray(sino, jnp.float32)
    k = jnp.arange(sino.shape[1], dtype=jnp.float32)
    x = k[None, :] + jnp.asarray(ddty, jnp.float32).T / ystep  # [n_o, n_rows] where each row really was, in rows
    return np.asarray(jax.vmap(lambda xo, so: jnp.interp(k, xo, so))(x, sino))


def stitch_turn(sino: ArrayLike, om: ArrayLike, y0: float, dty0: float, ystep: float) -> tuple:
    """Join a full turn's projections at omega and omega + 180 into one projection per direction, symmetric about y0.

    The ray at row dty and omega is the ray at row 2 y0 - dty and omega + 180, so the two halves of a turn are two
    measurements of the same projections, mirrored about y0. Filtering each as it is goes wrong when a half does not
    cover the sample: a half-sample scan (dty from one edge to just past the axis) is cut off sharply near y0, the ramp
    filter turns the cut into a spike, and back-projecting it from every direction makes a bright centre and radial
    streaks. Joined, each projection runs from -m to m steps about y0 (m: the farther end of the scan), each row the
    mean of the measurements there (one past the axis, two where both halves have it), 0 where neither has it.

    Parameters
    ----------
    sino
        [n_o, n_rows] projections over a full turn, rows at dty0 + k ystep
    om
        [n_o] their omegas (degrees), evenly spaced
    y0, dty0, ystep
        The rotation axis's dty, and the rows'

    Returns
    -------
    sino, om, dty0
        [n_o - k, 2 m + 1] joined projections (k the bins in 180 degrees), their omegas, and their first row's dty
    """
    sino, om = np.asarray(sino, float), np.asarray(om, float)
    n_o, n_rows = sino.shape
    k = round(180.0 / float(np.median(np.diff(om))))
    dty = dty0 + np.arange(n_rows) * ystep
    m = int(np.ceil(np.abs(dty - y0).max() / ystep - 1e-9))
    full = y0 + np.arange(-m, m + 1) * ystep
    out = np.zeros((n_o - k, len(full)))
    cnt = np.zeros_like(out)
    for o in range(n_o - k):
        for v in (
            np.interp(full, dty, sino[o], left=np.nan, right=np.nan),  # this omega
            np.interp(2 * y0 - full, dty, sino[o + k], left=np.nan, right=np.nan),
        ):  # omega + 180, mirrored
            ok = np.isfinite(v)
            out[o, ok] += v[ok]
            cnt[o, ok] += 1
    return np.where(cnt > 0, out / np.maximum(cnt, 1), 0.0), om[: n_o - k], float(full[0])


@jax.jit
def support(
    sino: jax.Array, om_deg: jax.Array, pos: jax.Array, y0: float, dty0: float, ystep: float,
    ddty: jax.Array | None = None, k_in_lab: ArrayLike | None = None, wedge: float = 0.0, chi: float = 0.0,
) -> jax.Array:  # fmt: skip
    """Smallest value of a sinogram [omega, row] along each voxel's rows, over the omegas the scan covers it.

    The same rows as :func:`backproject` (linearly between two); omegas where the voxel is outside the scanned rows
    are skipped. A voxel the scan never covers gets 0.
    """
    frame = geometry_frame(wedge, chi, y0)
    n_k = sino.shape[1]
    dd = jnp.zeros((sino.shape[0], n_k), sino.dtype) if ddty is None else jnp.asarray(ddty, sino.dtype).T

    def step(acc: jax.Array, so: tuple) -> tuple:
        row, o, d = so
        k0, t = voxel_rows(pos, k_in, o, d, frame, dty0, ystep, n_k)
        inside = (k0 >= 0) & (k0 + 1 < n_k)
        v = (1 - t) * row[jnp.clip(k0, 0, n_k - 1)] + t * row[jnp.clip(k0 + 1, 0, n_k - 1)]
        return jnp.where(inside, jnp.minimum(acc, v.astype(acc.dtype)), acc), None

    k_in = jnp.asarray((1.0, 0.0, 0.0) if k_in_lab is None else k_in_lab)
    acc, _ = jax.lax.scan(step, jnp.full(pos.shape[0], jnp.inf, jnp.float32), (sino, jnp.asarray(om_deg), dd))
    return jnp.where(jnp.isfinite(acc), acc, 0.0)


@partial(jax.jit, static_argnames=("n_k", "full_turn"))
def seen(
    om_deg: jax.Array, pos: jax.Array, y0: float, dty0: float, ystep: float, n_k: int, full_turn: bool = False,
    ddty: jax.Array | None = None, k_in_lab: ArrayLike | None = None, wedge: float = 0.0, chi: float = 0.0,
) -> jax.Array:  # fmt: skip
    """Fraction of directions from which each voxel at ``pos`` [Nv, 3] is in a scanned row.

    A voxel is in a scanned row at omega when its beam position lies between the first and last rows, half a step
    beyond each (as :func:`disc_mask`), with the rows of :func:`backproject`. Over half a turn each omega bin is one
    direction; over a full turn (``full_turn``: an even number of bins) omega and omega + 180 are the same direction,
    seen if either is.
    """
    frame = geometry_frame(wedge, chi, y0)
    n_o = om_deg.shape[0]
    om = jnp.asarray(om_deg)
    dd = jnp.zeros((n_o, n_k), jnp.float32) if ddty is None else jnp.asarray(ddty, jnp.float32).T
    k_in = jnp.asarray((1.0, 0.0, 0.0) if k_in_lab is None else k_in_lab)

    def inside(o: jax.Array, d: jax.Array) -> jax.Array:
        k0, t = voxel_rows(pos, k_in, o, d, frame, dty0, ystep, n_k)
        return (k0 + t >= -0.5) & (k0 + t <= n_k - 0.5)

    k = n_o // 2 if full_turn else n_o
    pair = (om[:k], dd[:k], om[k : 2 * k], dd[k : 2 * k]) if full_turn else (om, dd, om, dd)

    def step(acc: jax.Array, x: tuple) -> tuple:
        o1, d1, o2, d2 = x
        return acc + (inside(o1, d1) | inside(o2, d2)), None

    acc, _ = jax.lax.scan(step, jnp.zeros(pos.shape[0], jnp.int32), pair)
    return jnp.where(acc == k, 1.0, acc / k)  # every direction exactly 1 (XLA may divide by multiplying by 1 / k)


def support_mask(
    H: ArrayLike, n_rings: int, n_e: int, n_o: int, scan: dict, b_o: float, nr: int, level: float = 0.03,
    median_omega: int = 5,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Mask of the sample: the voxels whose row is lit at every omega the scan covers them (its convex hull).

    Each omega's projection (the histogram summed over rings and eta, per row) is scaled to its 99th-percentile row
    and median-filtered along omega; a voxel is sample if its scaled row stays above ``level`` at every omega it is
    scanned at
    (:func:`support`). Then, as :func:`threshold_mask`, the largest region and its convex hull. Absorption only dims
    the rows through a thick sample (here never below ~10%), so it does not cut into the support.

    Parameters
    ----------
    H, n_rings, n_e, n_o, scan, b_o, nr
        As :func:`reconstruct`
    level
        Fraction of an omega's bright rows below which a row has missed the sample
    median_omega
        Omega bins of the median filter applied to each row first (a few bins: removes isolated dark bins, keeps the
        sample's edge)

    Returns
    -------
    mask, image: np.ndarray
        [nr, nr] bool and the support values (smallest scaled row), in reconstruction order
    """
    H4 = np.asarray(H).reshape(n_rings, n_e, n_o, scan["n_rows"])
    if "exposure" in scan:
        ex = np.asarray(scan["exposure"]).T
        H4 = H4 / np.where(ex > 0, ex, 1.0)
    sino = H4.sum((0, 1))  # [omega, row]
    sino = sino / np.maximum(np.percentile(sino, 99, axis=1, keepdims=True), 1e-30)
    # a single dark (omega, row) bin would cut a line through the mask; the sample's edge is smooth in omega
    sino = median_filter(sino, size=(median_omega, 1), mode="wrap")
    om = scan["om0"] + (np.arange(n_o) + 0.5) * b_o
    pos = jnp.asarray(recon_positions(nr, scan["ystep"]), jnp.float32)
    k_in, wedge, chi = scan_beam(scan)
    img = np.asarray(support(jnp.asarray(sino, jnp.float32), jnp.asarray(om, jnp.float32), pos, scan["y0"],
                             scan["dty0"], scan["ystep"], scan.get("ddty"), k_in, wedge, chi)).reshape(nr, nr)  # fmt: skip
    return threshold_mask(img, level), img


def otsu(values: ArrayLike, n_bins: int = 256) -> float:
    """Otsu's threshold of some values: the cut that best separates them into two classes.

    The cut that maximises the between-class variance (Otsu, 1979) [1]_.

    References
    ----------
    .. [1] Otsu, N., 1979. A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man,
       and Cybernetics 9, 62–66. https://doi.org/10.1109/TSMC.1979.4310076
    """
    values = np.asarray(values, float).ravel()
    h, e = np.histogram(values, n_bins)
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    s = np.cumsum(h * c)
    m0 = s / np.maximum(w0, 1)
    m1 = (s[-1] - s) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def threshold_mask(image: ArrayLike, threshold: float | None = None) -> np.ndarray:
    """Mask of the sample: the convex hull of the largest connected region above a threshold (default Otsu's).

    As ImageD11's ``threshold_mask``, but only the largest region (8-connected) goes into the hull: a few noisy
    pixels above the threshold away from the sample would otherwise stretch the hull over them.

    Parameters
    ----------
    image
        [ny, nx] reconstruction, e.g. from :func:`reconstruct`
    threshold
        Pixels above this are sample; default :func:`otsu` of the image

    Returns
    -------
    np.ndarray
        [ny, nx] bool
    """
    from scipy import ndimage
    from scipy.spatial import Delaunay

    image = np.asarray(image, float)
    t = otsu(image) if threshold is None else threshold
    lab, n = ndimage.label(image > t, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(image.shape, bool)
    above = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])  # the largest region
    pts = np.argwhere(above)
    if len(pts) < 3:
        return above
    grid = np.indices(image.shape).reshape(2, -1).T
    hull = (Delaunay(pts).find_simplex(grid, tol=1e-6) >= 0).reshape(image.shape)
    return hull | above  # pixel centres on the hull's edges, and the region's own pixels


def disc_mask(scan: dict, y0: float, nr: int, pad: float = 0.0) -> np.ndarray:
    """Mask of the voxels the scan sees from every direction: within reach of the scanned dty range round the axis.

    A voxel at distance r from the rotation axis is in the beam at dty = y0 - r cos(omega - phi). Over half a turn
    (scan["n_o"] scan["b_o"] < 360, or no "n_o") it must stay within the rows' range, from dty0 - ystep / 2 to
    dty0 + (n_rows - 1/2) ystep, at every omega: r at most the distance from y0 to the nearer end. Over a full turn
    a voxel within the distance from y0 to the farther end is in a scanned row for at least half the turn, every
    direction once: a half-sample scan (dty from one edge of the sample to just past the axis) reconstructs the
    whole sample, and the nearer end (a few um past the axis) would leave only the middle. The voxels further out
    are seen from some directions only, so the data hardly constrain them: MLEM can give them large occupancies that
    explain almost nothing.

    Parameters
    ----------
    scan
        The histogram's scan ("dty0", "ystep", "n_rows", and "n_o" and "b_o", its omega bins, for a full turn)
    y0
        dty where the rotation axis is in the beam
    nr
        Voxels per side (:func:`anri.index.mask.voxel_grid`)
    pad
        Grow the disc by this (sample units): a sample a little larger than the disc is then fitted whole, instead of
        its outer part's intensity piling onto the disc's edge. A voxel at radius r is in the beam over a fraction
        (2 / pi) asin(r_disc / r) of the rotation (e.g. 2/3 at r = 1.15 r_disc), so a modest pad stays well
        constrained

    Returns
    -------
    np.ndarray
        [nr, nr] bool, in reconstruction order
    """
    lo = scan["dty0"] - 0.5 * scan["ystep"]
    near_far = (y0 - lo, lo + scan["n_rows"] * scan["ystep"] - y0)
    full_turn = "n_o" in scan and scan["n_o"] * scan["b_o"] >= 360.0 - 1e-6
    r_max = (max(near_far) if full_turn and min(near_far) >= 0 else min(near_far)) + pad
    pos = np.asarray(recon_positions(nr, scan["ystep"]))
    return (np.hypot(pos[:, 0], pos[:, 1]) <= r_max).reshape(nr, nr)


def save_mask(path: str, mask: ArrayLike, step: float) -> None:
    """Save a mask in reconstruction order with its voxel size (an .npz), for :func:`load_mask`."""
    np.savez(path, mask=np.asarray(mask, bool), step=float(step))


def load_mask(path: str, n: int, step: float, log: Callable = print) -> np.ndarray:
    """Load a mask onto an n x n grid of voxels of ``step``, centred on the rotation axis.

    An .npz from :func:`save_mask` carries its voxel size, which must be ``step``; a bare .npy (e.g. an ImageD11
    mask, on its reconstruction grid) is taken to have voxels of ``step``. Either is cropped or padded about the
    axis to n x n (:func:`anri.geom.scan.regrid`).
    """
    if str(path).endswith(".npz"):
        z = np.load(path)
        mask, mstep = z["mask"], float(z["step"])
        if abs(mstep - step) > 1e-6 * step:
            msg = f"mask {path} has voxels of {mstep:g}, the grid {step:g}"
            raise ValueError(msg)
    else:
        mask = np.load(path)
    mask = np.asarray(mask, bool)
    if mask.shape != (n, n):
        log(f"mask {path}: {mask.shape[0]} x {mask.shape[1]} voxels, centred onto the {n} x {n} grid")
        mask = regrid(mask, n, fill=False)
    return mask


def polygon_mask(shape: tuple, vertices: ArrayLike) -> np.ndarray:
    """Mask [ny, nx] of the pixels inside a polygon given by (x, y) = (column, row) vertices."""
    from matplotlib.path import Path

    yy, xx = np.indices(shape)
    inside = Path(np.asarray(vertices, float)).contains_points(np.stack([xx.ravel(), yy.ravel()], 1))
    return inside.reshape(shape)


def draw_mask(image: ArrayLike, ax: Axes | None = None) -> Callable[[], np.ndarray]:
    """Draw the sample's outline on an image; returns a function that gives the mask of what was drawn.

    As ImageD11's ``InteractiveMask``: click the polygon's corners on the image, close it on the first corner, and
    move corners by dragging. Call the returned function (``get_mask()``) once done, e.g. in the next notebook cell.
    Needs an interactive matplotlib backend (``%matplotlib widget`` in Jupyter).

    Parameters
    ----------
    image
        [ny, nx] image, e.g. from :func:`reconstruct`, shown with ``origin="lower"``
    ax
        Axes to draw on (default: a new figure)

    Returns
    -------
    Callable
        ``get_mask() -> [ny, nx] bool``: inside the polygon (all False until one is drawn)
    """
    from matplotlib import pyplot as plt
    from matplotlib.widgets import PolygonSelector

    image = np.asarray(image)
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    ax.imshow(image, origin="lower", cmap="gray")
    ax.set_title("click the sample's outline; close it on the first corner")
    verts: list = []

    def on_select(v: object, *_: object) -> None:  # called with the polygon's (x, y) vertices
        verts[:] = [tuple(p) for p in np.asarray(v)]

    selector = PolygonSelector(ax, on_select)

    def get_mask() -> np.ndarray:
        if len(verts) < 3:
            return np.zeros(image.shape, bool)
        return polygon_mask(image.shape, np.asarray(verts))

    # the selector must stay alive as long as the figure
    get_mask.selector = selector  # ty: ignore[missing-attribute]
    return get_mask


def voxel_grid(scan: dict, y0: float, grid_pad: float = 0.0) -> int:
    """Return NR: the indexer's voxel grid is NR x NR, centred on the rotation axis, as ImageD11 pads its recons.

    ``grid_pad`` (sample units) adds voxels on every side, for a sample reaching past the scanned dty range: its
    outer part is in the beam over part of the rotation only, but it exists, and would otherwise pile its intensity
    onto the grid's edge. An ImageD11 mask on the unpadded grid lines up with the padded one's middle.
    """
    _, pad = sino_shift_and_pad(y0, scan["n_rows"], scan["dty0"], scan["ystep"])
    return scan["n_rows"] + pad + 2 * int(np.ceil(grid_pad / scan["ystep"] - 1e-9))
