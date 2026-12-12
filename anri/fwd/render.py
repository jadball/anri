"""Render peaks from a voxel map into sparse detector pixels, one dty row (one rotation scan) at a time.

A map is a flat list of entries (position, UBI, density), so several orientations per voxel are allowed.
A grain map (e.g. from DCT: a label volume and one UBI per grain) gives each entry a grain index into a table of UBIs
instead (:func:`grain_entries`). It renders the same pixels; only the selection of the peaks that reach a row is done
per grain first, which is where a uniform orientation per grain saves time.
Each peak is an (entry, hkl, branch) triple. Its (slow, fast, omega) centroid is :func:`anri.fwd.peak.get_centroid`,
with the voxel at its real position for the row's dty, and its covariance comes from propagating the beam's spreads
through it with :func:`anri.fwd.peak.make_propagator`.

The beam is described by its profile across it, horizontally and vertically: each a flat top of some width,
blurred by a Gaussian (a pure Gaussian with zero width). A pencil beam is narrow both ways, a line beam wide one
way, a box beam wide both ways. Voxels are either columns (2D maps: the beam's vertical profile integrates out)
or cubes (3D maps). See :func:`anri.geom.beam.beam_weight`.

Absorption along the incoming and diffracted paths through the sample is modelled when the entries carry their
optical depth to the sample's edge (:func:`add_absorption`), with the same paths as the indexer
(:mod:`anri.geom.paths`).

Pixel values are differentiable with respect to the map. Which pixels a peak touches is not:
window placement is computed from rounded centroids.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import ndtr
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from jax.typing import ArrayLike

try:
    from jax import shard_map
except ImportError:  # JAX < 0.6, e.g. 0.4.30, the last release for Python 3.9
    from functools import partial

    from jax.experimental.shard_map import shard_map as _shard_map

    # Old JAX has no replication rule for while loops (the splat's fori_loop over a traced count). Every out_spec
    # here is split over "d", none replicated, so the check has nothing to verify.
    shard_map = partial(_shard_map, check_rep=False)

import anri.utils
from anri.diffract.factors import lorentz_polarisation
from anri.geom.beam import beam_offsets, beam_weight
from anri.geom.gonio import nearest_omega, scan_to_lab
from anri.geom.paths import attenuation_map, edge_distances, ray_directions, transmission
from anri.maths.rotation import skew
from anri.maths.utils import bin_fractions, exponential_slices, fusion_barrier, truncated_moments

from .peak import get_centroid, hkl_to_k_omega, make_propagator

# Smallest batch per device that render_row compiles (see there)
_MIN_BATCH = 1024

# Elements of the (sc, fc, omega) covariance that the renderer uses
_COV_ELEMS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

# Added to the variances so that a peak with no instrumental broadening still renders (pixels, pixels, degrees).
_VAR_FLOOR = (1e-4, 1e-4, 1e-8)


def _frame(geom: dict) -> dict:
    """Return the scan's frame, at its y0: the geometry dict's "frame" (:func:`anri.geom.instrument.gonio_frame`)."""
    return geom["frame"]


def _centroid(
    ubi: jax.Array, pos: jax.Array, hkl: jax.Array, etasign: ArrayLike, wavelength: ArrayLike, ky: ArrayLike,
    kz: ArrayLike, dty: ArrayLike, geom: dict,
) -> tuple[jax.Array, jax.Array]:  # fmt: skip
    """:func:`anri.fwd.peak.get_centroid` with the geometry dict: (sc, fc, omega) of a peak, and whether it diffracts."""
    return get_centroid(
        ubi, pos, hkl, etasign, wavelength, geom["k_in_lab"], ky, kz, _frame(geom), dty,
        geom["s_step_lab"], geom["f_step_lab"], geom["det_origin_lab"], jnp.logical_not(geom["voxel_3d"]),
    )  # fmt: skip


# Covariance of (sc, fc, omega) from the wavelength, ky and kz spreads. The voxel's extent and the beam profile
# enter through beam_weight instead.
_propagate = make_propagator(_centroid, argnums=(4, 5, 6), has_aux=True, out_elems=_COV_ELEMS)


def _centroid_rotated(
    ubi: jax.Array, pos: jax.Array, hkl: jax.Array, etasign: ArrayLike, rotvec: jax.Array, dty: ArrayLike, geom: dict
) -> tuple[jax.Array, jax.Array]:
    """Return the centroid with the lattice turned by a small sample-frame rotation (rotation vector, radians).

    UB -> R UB, so UBI -> UBI R^T, with R = I + [rotvec]x: exact to first order, which is all the propagation uses.
    """
    return _centroid(
        ubi @ (jnp.eye(3, dtype=ubi.dtype) + skew(rotvec)).T, pos, hkl, etasign, geom["wavelength"], 0.0, 0.0, dty, geom
    )


# Covariance of (sc, fc, omega) from an entry's intrinsic orientation spread (sample frame): isotropic (a diagonal
# input, one JVP per component), or a full 3 x 3 covariance (any symmetric S: linear in S)
_propagate_rotation = make_propagator(_centroid_rotated, argnums=(4,), has_aux=True, out_elems=_COV_ELEMS)
_propagate_rotation_full = make_propagator(_centroid_rotated, argnums=(4,), has_aux=True, diagonal=False,
                                           out_elems=_COV_ELEMS)  # fmt: skip
# Covariance of (sc, fc, omega) from an entry's spread in position (sample frame, um^2, [3, 3]): a crystal wholly lit by
# a box beam carried by its covariance (theory page, detector: det-box-cov); linear in it
_propagate_position_full = make_propagator(_centroid, argnums=(1,), has_aux=True, diagonal=False, out_elems=_COV_ELEMS)


def _peak_cov(
    ubi: jax.Array,
    pos: jax.Array,
    hkl: jax.Array,
    etasign: ArrayLike,
    dty: ArrayLike,
    geom: dict,
    sig_rot: ArrayLike | None = None,
    pos_cov: ArrayLike | None = None,
) -> jax.Array:
    """[6] elements of the (sc, fc, omega) covariance, in the order of _COV_ELEMS.

    sig_rot: the entry's intrinsic orientation spread over a small sample-frame rotation vector: a scalar, the standard
    deviation of each component (radians, isotropic), or [3, 3], its covariance (radians^2). It enters linearly, as
    J S J^T. None (the default) leaves it out entirely, at no cost.

    pos_cov: [3, 3] the covariance of the entry's sources about pos (sample frame, um^2), as J C J^T with J the
    centroid's Jacobian in pos (theory page, detector: :eq:`det-box-cov`). None (the default) leaves it out.
    """
    cov_in = jnp.diag(jnp.array([geom["sig_wavelength"], geom["sig_ky"], geom["sig_kz"]]) ** 2)
    zero = jnp.zeros((), ubi.dtype)  # not a Python 0.0: the propagator's primals would be float64 under x64
    cov = _propagate(ubi, pos, hkl, etasign, geom["wavelength"], zero, zero, dty, geom, cov_in)
    if sig_rot is not None:
        sig = jnp.asarray(sig_rot, ubi.dtype)
        if sig.ndim == 2:  # a [3, 3] covariance
            cov = cov + _propagate_rotation_full(ubi, pos, hkl, etasign, jnp.zeros(3, ubi.dtype), dty, geom, sig)
        else:  # an isotropic sd
            rot_in = jnp.eye(3, dtype=ubi.dtype) * sig**2
            cov = cov + _propagate_rotation(ubi, pos, hkl, etasign, jnp.zeros(3, ubi.dtype), dty, geom, rot_in)
    if pos_cov is not None:
        cov = cov + _propagate_position_full(ubi, pos, hkl, etasign, geom["wavelength"], zero, zero, dty, geom,
                                             jnp.asarray(pos_cov, ubi.dtype))  # fmt: skip
    return cov


def _peak_factors(
    ubi: jax.Array, hkl: jax.Array, etasign: ArrayLike, geom: dict, ext: tuple | None = None
) -> jax.Array:
    """Lorentz x polarisation for one peak; with ext, its reflection's (x, X, gaussian), also extinction."""
    frame = _frame(geom)
    k_in, k_out, _, _ = hkl_to_k_omega(ubi, hkl, etasign, geom["wavelength"], geom["k_in_lab"], 0.0, 0.0, frame)
    return lorentz_polarisation(k_in, k_out, frame, geom["pol_factor"], ext)


@partial(jax.jit, static_argnames=("det_shape",))
def select_peaks(
    ubi: jax.Array,
    pos: jax.Array,
    hkls: jax.Array,
    geom: dict,
    row: dict,
    margin: jax.Array,
    det_shape: tuple[int, int],
) -> jax.Array:
    """Mask of the (entry, hkl, branch) peaks that can put intensity into this dty row.

    Parameters
    ----------
    ubi, pos
        [Ne, 3, 3] and [Ne, 3] for a chunk of map entries
    hkls
        [Nh, 3] hkls of the entries' phase
    geom
        Geometry dict, see :func:`render_row`
    row
        Row dict, see :func:`render_row`
    margin
        [5] how far outside the row a centroid may be and still contribute: (sc, fc, omega), and how far a voxel
        may be from the beam's centre line, across it horizontally and vertically (vertically only for cubes)
    det_shape
        (n_slow, n_fast) detector shape

    Returns
    -------
    mask: jax.Array
        [Ne, Nh, 2] bool, branch 0 is etasign +1
    """
    dty = row["dty_mid"]

    def one(u: jax.Array, p: jax.Array, h: jax.Array, etasign: jax.Array) -> jax.Array:
        cen, valid = get_centroid(
            u, p, h, etasign, geom["wavelength"], geom["k_in_lab"], 0.0, 0.0, _frame(geom), dty,
            geom["s_step_lab"], geom["f_step_lab"], geom["det_origin_lab"],
            jnp.logical_not(geom["voxel_3d"]),
        )  # fmt: skip
        return _keep(cen, valid, p, geom, row, margin, det_shape)

    both = jax.vmap(one, in_axes=(None, None, None, 0))
    return jax.vmap(jax.vmap(both, in_axes=(None, None, 0, None)), in_axes=(0, 0, None, None))(
        ubi, pos, hkls, jnp.array([1.0, -1.0], pos.dtype)
    )


def _in_omega(omega: jax.Array, row: dict, margin: jax.Array) -> jax.Array:
    """Whether a peak at omega (degrees, any turn) is within the row's omega range, give or take margin[2]."""
    om = nearest_omega(omega, row["omega_mid"])
    return (om > row["omega_min"] - margin[2]) & (om < row["omega_max"] + margin[2])


def _keep(
    centroid: jax.Array, valid: jax.Array, pos: jax.Array, geom: dict, row: dict, margin: jax.Array,
    det_shape: tuple[int, int],
) -> jax.Array:  # fmt: skip
    """Whether one peak, centroid (sc, fc, omega) of the voxel at pos, can put intensity into the row (see select_peaks)."""
    sc, fc, om = centroid
    across, height, _, _ = beam_offsets(scan_to_lab(pos, _frame(geom), om, row["dty_mid"]), geom["k_in_lab"])
    # within the omega margin an off-axis voxel moves across the beam by up to |p_xy| x margin (radians)
    near_h = jnp.abs(across) < margin[3] + jnp.hypot(pos[0], pos[1]) * jnp.radians(margin[2])
    near_v = jnp.abs(height) < margin[4]
    return (
        valid
        & (sc > -margin[0]) & (sc < det_shape[0] - 1 + margin[0])
        & (fc > -margin[1]) & (fc < det_shape[1] - 1 + margin[1])
        & _in_omega(om, row, margin)
        & near_h & (near_v | ~geom["voxel_3d"])
    )  # fmt: skip


@partial(jax.jit, static_argnames=("window", "det_shape"))
def render_peaks(
    entry: jax.Array,
    hkl_idx: jax.Array,
    branch: jax.Array,
    entries: dict,
    hkls: jax.Array,
    F2: jax.Array,
    geom: dict,
    row: dict,
    window: tuple[int, int, int],
    det_shape: tuple[int, int],
    origins: tuple | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Render a fixed-size batch of peaks into sparse contributions for one dty row.

    The peak is a Gaussian in (sc, fc, omega) with the propagated covariance. Its mass in each
    (frame, slow, fast) cell of the window is approximated by conditioning: the omega marginal over
    the frame, then slow given omega within the frame, then fast given slow within the row, with omega
    integrated out within the frame. Each step conditions on the within-cell (truncated) mean and variance.
    This keeps the slow-fast and detector-omega correlations, and the centroid of peaks narrower than a
    frame or pixel.

    Parameters
    ----------
    entry, hkl_idx, branch
        [B] int indices of the peaks: map entry, row of ``hkls``, and 0 / 1 for etasign +1 / -1
    entries
        Map entries, see :func:`render_row`; here also optionally "offset" [N, 3], a shift of each entry's peaks'
        centres in (sc, fc, omega) (pixels, pixels, degrees), as a fit frees each spot's centre, and "pos_cov"
        [N, 3, 3], the covariance of each entry's sources about its "pos" (sample frame, um^2: a crystal wholly lit by a
        box beam, :eq:`det-box-cov`)
    hkls, F2
        [Nh, 3] hkls and [Nh] structure factors squared
    geom, row
        See :func:`render_row`
    window
        Static (n_frames, n_slow, n_fast) window size, each odd
    det_shape
        Static (n_slow, n_fast) detector shape
    origins
        Optional window origins, as from :func:`window_origins`: the first frame [B] (sorted-omega order) and each
        frame's first slow and fast pixel [B, n_frames]. By default each peak's window is centred on it, so the
        cells it covers jump as it moves; fixed origins keep the values smooth in the parameters (for a refiner)

    Returns
    -------
    frame: jax.Array
        [B, W] int32 frame index within the row (in file order), -1 where unused
    pixel: jax.Array
        [B, W] int32 pixel index slow * n_fast + fast
    value: jax.Array
        [B, W] intensity, 0 where unused
    captured: jax.Array
        [B] fraction of each peak's Gaussian that fell inside its window (before the dty weight)
    """
    fr, px, val, cap, _, _ = _render_peaks(
        entry, hkl_idx, branch, entries, hkls, F2, geom, row, window, det_shape, origins
    )
    return fr, px, val, cap


def window_origins(
    entry: jax.Array,
    hkl_idx: jax.Array,
    branch: jax.Array,
    entries: dict,
    hkls: jax.Array,
    F2: jax.Array,
    geom: dict,
    row: dict,
    window: tuple[int, int, int],
    det_shape: tuple[int, int],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Window origins :func:`render_peaks` chooses for these peaks: centred on each peak at the given parameters.

    Returns
    -------
    tuple
        First frame [B] (sorted-omega order), and each frame's first slow and fast pixel [B, n_frames]
    """
    return _render_peaks(entry, hkl_idx, branch, entries, hkls, F2, geom, row, window, det_shape, None)[5]


def _peak_shape(
    ubi: jax.Array, pos: jax.Array, hkl: jax.Array, etasign: ArrayLike, sig_rot: jax.Array | None, row: dict, geom: dict,
    pos_cov: jax.Array | None = None,
) -> tuple:
    """Return a peak's centroid, covariance and whether it diffracts: the expensive, geometric part of rendering.

    Returns
    -------
    mu: jax.Array
        [3] (slow, fast, omega), omega before wrapping into the row's range
    shape: tuple
        (ss, ff, oo, sf, so, fo): variances and covariances, with the detector's point spread and floors added
    valid: jax.Array
        Whether the reflection diffracts
    """
    dty_row = row["dty_mid"]
    centroid, valid = _centroid(ubi, pos, hkl, etasign, geom["wavelength"], 0.0, 0.0, dty_row, geom)
    cov = _peak_cov(ubi, pos, hkl, etasign, dty_row, geom, sig_rot, pos_cov)
    # detector point spread adds to the slow and fast variances (pixels^2)
    psf2 = geom["sig_psf"] ** 2
    slow2 = geom.get("sig_psf_slow2", 0.0)  # a core wider along the slow axis: sigma_s^2 - sigma_f^2 (det-psf-slow)
    om2 = geom.get("sig_omega", 0.0) ** 2  # optional extra omega spread (degrees), e.g. to smooth a refinement
    shape = (cov[0] + psf2 + slow2 + _VAR_FLOOR[0], cov[1] + psf2 + _VAR_FLOOR[1], cov[2] + om2 + _VAR_FLOOR[2],
             cov[3], cov[4], cov[5])  # fmt: skip
    return centroid, shape, valid


def _window_cells(
    mu: jax.Array,
    shape: tuple,
    org: tuple | None,
    row: dict,
    window: tuple[int, int, int],
    det_shape: tuple[int, int],
    moments: bool = False,
) -> tuple:
    """Integrate a peak's Gaussian over the (frame, slow, fast) cells of its window: the cheap part of rendering.

    Parameters
    ----------
    mu, shape
        Centroid and covariance, from :func:`_peak_shape`
    org
        Window origin (first frame, and each frame's first slow and fast pixel), or None: centred on the peak
    row, window, det_shape
        As for :func:`render_peaks`
    moments
        Also return the mean and variance of (slow, fast, omega) within each cell (e.g. for an EM refinement)

    Returns
    -------
    tuple
        frac [wo, ws, wf] (fraction of the Gaussian in each cell), inside [wo, ws, wf] (cells on the detector and in
        the row), fclip [wo] (sorted frame of each window frame, clipped), rows [wo, ws], cols [wo, wf], om_fr [wo]
        (mean omega of the mass in each frame, unwrapped), in_range (the share of the peak's omega profile within the
        scan's omega range), the origin (jo, i0, j0) and the light beyond the window's faces (:func:`_faces`); with
        moments, also mean and var [wo, ws, wf, 3] (slow, fast, omega within each cell; omega unwrapped as om_fr)
    """
    wo, ws, wf = window
    ns, nf = det_shape
    mu_s, mu_f, mu_o = mu
    ss, ff, oo, sf, so, fo = shape
    omega_peak = mu_o  # before wrapping
    mu_o = nearest_omega(mu_o, row["omega_mid"])

    # Window origin: no gradient through which cells a peak touches
    if org is None:
        jo = jnp.searchsorted(row["omega_edges"], jax.lax.stop_gradient(mu_o)) - 1 - wo // 2
    else:
        jo = org[0]
    frames = jo + jnp.arange(wo)  # [wo] in sorted-omega order
    nfr = row["omega_sorted"].shape[0]
    fclip = jnp.clip(frames, 0, nfr - 1)

    # omega over each frame: mass, and the mean and variance of omega within the frame. Conditioning on the
    # within-frame mean (not the frame centre) keeps peaks much narrower than a frame at their true position.
    p_o, m_o, v_o = truncated_moments(row["omega_lo"][fclip], row["omega_hi"][fclip], mu_o, jnp.sqrt(oo))  # [wo]
    # over each frame's own range (ps-frame-range): its cell where the frames tile the scan
    # the barriers below keep each stage's small arrays ([wo], [wo, ws]) as arrays: without them XLA:GPU's priority
    # fusion copied their ndtr chains into every consumer's kernel and re-costed those kernels after each merge, ~25 s
    # a step, which took the detector fit's compile past 20 minutes. They change no value, and save recomputing the
    # chains per cell.
    p_o, m_o, v_o = fusion_barrier((p_o, m_o, v_o))
    d_o = m_o - mu_o

    # slow | omega in the frame
    slope = so / oo
    mu_s_o = mu_s + slope * d_o  # [wo]
    sd_s_o = jnp.sqrt(ss - so**2 / oo + slope**2 * v_o)  # [wo]

    # Each frame's pixel window is centred on the peak's mean position in that frame, so a peak that moves
    # across the detector with omega (broad in omega, e.g. near eta = 0) stays inside its window
    if org is None:
        i0 = jnp.round(jax.lax.stop_gradient(mu_s_o)).astype(int) - ws // 2  # [wo]
        j0 = jnp.round(jax.lax.stop_gradient(mu_f + fo / oo * d_o)).astype(int) - wf // 2  # [wo]
    else:
        i0, j0 = org[1], org[2]
    rows = i0[:, None] + jnp.arange(ws)  # [wo, ws]
    cols = j0[:, None] + jnp.arange(wf)  # [wo, wf]
    p_s, m_s, v_s = truncated_moments(rows - 0.5, rows + 0.5, mu_s_o[:, None], sd_s_o[:, None])  # [wo, ws]
    p_s, m_s, v_s = fusion_barrier((p_s, m_s, v_s))

    # fast | slow in the row, omega in the frame. Within the frame, omega is taken as N(m_o, v_o) and slow | omega
    # is Gaussian, so (slow, omega) are jointly Gaussian there: integrate omega out given slow, then average over
    # the row. Holding omega at m_o instead ignores that the row tells us where omega is within the frame, which
    # matters for peaks narrower in omega than a frame (most of them).
    det = ss * oo - so**2
    g_s = (sf * oo - fo * so) / det  # regression of fast on slow and omega
    g_o = (fo * ss - sf * so) / det
    var_f_so = ff - (g_s * sf + g_o * fo)  # variance of fast given slow and omega
    k = slope * v_o / sd_s_o**2  # [wo] slope of E[omega | slow] within the frame
    var_o_s = v_o * (1.0 - k * slope)  # [wo] variance of omega given slow within the frame
    e_o = m_o[:, None] + k[:, None] * (m_s - mu_s_o[:, None])  # [wo, ws] E[omega | slow] at the row's mean slow
    mu_f_so = mu_f + g_s * (m_s - mu_s) + g_o * (e_o - mu_o)  # [wo, ws]
    dfds = g_s + g_o * k  # [wo] slope of E[fast | slow] within the frame
    sd_f_so = jnp.sqrt(var_f_so + g_o**2 * var_o_s[:, None] + dfds[:, None] ** 2 * v_s)  # [wo, ws]
    mu_f_so, sd_f_so = fusion_barrier((mu_f_so, sd_f_so))
    p_f = bin_fractions(
        cols[:, None, :] - 0.5, cols[:, None, :] + 0.5, mu_f_so[..., None], sd_f_so[..., None]
    )  # [wo, ws, wf]

    frac = p_o[:, None, None] * p_s[:, :, None] * p_f  # [wo, ws, wf]
    inside = (
        (frames >= 0)[:, None, None] & (frames < nfr)[:, None, None]
        & (rows >= 0)[:, :, None] & (rows < ns)[:, :, None]
        & (cols >= 0)[:, None, :] & (cols < nf)[:, None, :]
    )  # fmt: skip

    sd_o = jnp.sqrt(oo)
    in_range = ndtr((row["omega_above"][-1] - mu_o) / sd_o) - ndtr((row["omega_below"][0] - mu_o) / sd_o)
    faces = _faces(jo, i0, j0, mu_o, sd_o, p_o, mu_s_o, sd_s_o, p_s, mu_f_so, sd_f_so, row, window)
    out = (frac, inside, fclip, rows, cols, omega_peak + d_o, in_range, (jo, i0, j0), faces)
    if not moments:
        return out
    _, m_f, v_f = truncated_moments(
        cols[:, None, :] - 0.5, cols[:, None, :] + 0.5, mu_f_so[..., None], sd_f_so[..., None]
    )
    shp = frac.shape
    mean = jnp.stack([jnp.broadcast_to(m_s[:, :, None], shp), m_f,
                      jnp.broadcast_to((omega_peak + d_o)[:, None, None], shp)], -1)  # fmt: skip
    var = jnp.stack([jnp.broadcast_to(v_s[:, :, None], shp), v_f, jnp.broadcast_to(v_o[:, None, None], shp)], -1)
    return (*out, mean, var)


def _faces(
    jo: jax.Array, i0: jax.Array, j0: jax.Array, mu_o: jax.Array, sd_o: jax.Array, p_o: jax.Array, mu_s: jax.Array,
    sd_s: jax.Array, p_s: jax.Array, mu_f: jax.Array, sd_f: jax.Array, row: dict, window: tuple[int, int, int],
) -> tuple:  # fmt: skip
    """Return the light of a peak's factorised Gaussian beyond each face of its window (theory page: ps-faces).

    Faces, in this order: the scan's frames below the window and above it; in each window frame, the rows below its
    row window and above it (every column); and, within its rows, the columns below its column window and above it.
    Each is a tail of the Gaussian the window's cells are cut from (the omega marginal; slow given the frame, mu_s,
    sd_s [wo]; fast given the row and frame, mu_f, sd_f [wo, ws]), so the cells beyond a face sum to it exactly
    (det-pixel's telescoping). With the window's own cells and the light outside the scan's omega range, they make up
    the whole Gaussian.

    Returns
    -------
    tuple
        omega [2] (frames below, above: bounds, exact where the frames tile the scan), per_frame [wo, 4] (rows below, above, columns below, above; 0 in window frames
        beyond the scan's ends), and decay [6]: per face, the largest ratio over its Gaussians of the light beyond the
        face moved one cell further out to the light beyond it (ps-face-reach), 0 where a face has no light
    """
    wo, ws, wf = window
    below, above, m = row["omega_below"], row["omega_above"], row["omega_cover"]  # B_k, A_k, m (ps-faces)
    nfr = below.shape[0] - 1
    frames = jo + jnp.arange(wo)
    real = (frames >= 0) & (frames < nfr)
    out = jnp.arange(2.0)  # the face, and one cell further out

    def ratio(t: jax.Array, w: jax.Array) -> jax.Array:
        """Return the largest t1 / t0 of tails t [..., 2] (at the face, one cell out) whose Gaussian has weight w > 0."""
        ok = (w > 0) & (t[..., 0] > 0)
        return jnp.max(jnp.where(ok, t[..., 1] / jnp.where(ok, t[..., 0], 1.0), 0.0))

    # omega: the scan's frames below the window's first frame, and above its last; bounds on the light they record,
    # m times the light over the range they span (equal where the frames tile the scan)
    lo, hi = jnp.clip(jo, 0, nfr), jnp.clip(jo + wo, 0, nfr)
    t_lo = m * bin_fractions(below[0], below[jnp.maximum(lo - out.astype(int), 0)], mu_o, sd_o)  # [2]
    t_hi = m * bin_fractions(above[jnp.minimum(hi + out.astype(int), nfr)], above[nfr], mu_o, sd_o)
    # slow given the frame: every row below i0 and above i0 + ws - 1 (tails by ndtr, accurate far out, no infinities)
    t_s_lo = ndtr(((i0 - 0.5)[:, None] - out - mu_s[:, None]) / sd_s[:, None])  # [wo, 2]
    t_s_hi = ndtr((mu_s[:, None] - (i0 + ws - 0.5)[:, None] - out) / sd_s[:, None])
    # fast given the row and frame, within the window's rows
    t_f_lo = ndtr(((j0 - 0.5)[:, None, None] - out - mu_f[..., None]) / sd_f[..., None])  # [wo, ws, 2]
    t_f_hi = ndtr((mu_f[..., None] - (j0 + wf - 0.5)[:, None, None] - out) / sd_f[..., None])
    w_s = jnp.where(real, p_o, 0.0)  # [wo] each frame's slow Gaussian's weight
    w_f = w_s[:, None] * p_s  # [wo, ws] each row's fast Gaussian's weight
    per_frame = jnp.stack([w_s * t_s_lo[:, 0], w_s * t_s_hi[:, 0], jnp.sum(w_f * t_f_lo[..., 0], 1),
                           jnp.sum(w_f * t_f_hi[..., 0], 1)], 1)  # fmt: skip
    one = jnp.ones((), t_lo.dtype)
    decay = jnp.stack([ratio(t_lo, one), ratio(t_hi, one), ratio(t_s_lo, w_s), ratio(t_s_hi, w_s), ratio(t_f_lo, w_f),
                       ratio(t_f_hi, w_f)])  # fmt: skip
    return jnp.stack([t_lo[0], t_hi[0]]), per_frame, decay


SENSOR_SLICES = 4  # Gaussians standing for a thick sensor's depth kernel (anri.maths.utils.exponential_slices)


def _sensor_kernel(mu: jax.Array, geom: dict) -> tuple:
    """Return a thick sensor's depth kernel for a peak at detector position mu[:2] (slow, fast pixels).

    geom "sensor" = (attenuation coefficient, thickness) in the lab's length units (1 / um, um). A photon reaching the sensor at angle phi to its normal is absorbed after a path s ~ Exp(attenuation), or passes
    through at s = thickness / cos(phi); it is counted where it stops, s sin(phi) further along the in-plane direction
    of its ray. The diffracted ray is taken from the lab origin (the sample: microns from it, the detector ~0.1 m).

    Returns
    -------
    tuple
        Offsets r [SENSOR_SLICES] and variances v [SENSOR_SLICES] (pixels, along u) of the kernel's slices, the mean
        removed, the unit direction u [2] (slow, fast), and each slice's isotropic variance w [SENSOR_SLICES]
        (pixels^2): with geom "sensor_blur" (beta, pixels: the sd of light made at the incident face), a phosphor's
        light spread by depth (:eq:`det-blur`), else zero. The mean shift (mean depth x tan(phi)) is left out: a
        geometry calibrated on spots or rings measured with this sensor already holds it. For a detector normal to the
        beam it equals moving the detector back by the mean depth only to first order in phi: they differ by
        (sin phi - tan phi) / mu (theory page, detector; -0.3 um at 2theta = 10 deg and 1 / mu = 111 um).
    """
    s_step, f_step = geom["s_step_lab"], geom["f_step_lab"]
    p = geom["det_origin_lab"] + mu[0] * s_step + mu[1] * f_step
    k = p / jnp.linalg.norm(p)
    n = jnp.cross(s_step, f_step)
    n = n / jnp.linalg.norm(n)
    cos_phi = jnp.abs(jnp.dot(n, k))
    d = k - jnp.dot(n, k) * n  # the ray's in-plane part, per unit path (length sin(phi))
    A = jnp.stack([s_step, f_step], 1)  # [3, 2]: pixels to lab
    G, b = A.T @ A, A.T @ d  # pixels per unit path: G d_pix = b, solved by hand (no custom_linear_solve under shard_map
    det = G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0]  # in JAX 0.4.30, which has no replication rule for it)
    d_pix = jnp.stack([G[1, 1] * b[0] - G[0, 1] * b[1], G[0, 0] * b[1] - G[1, 0] * b[0]]) / det
    L = jnp.linalg.norm(d_pix)
    u = d_pix / jnp.maximum(L, 1e-12)
    mu_abs, thick = geom["sensor"][0], geom["sensor"][1]
    r, v = exponential_slices(L / mu_abs, L * thick / jnp.maximum(cos_phi, 1e-6), SENSOR_SLICES)
    w = jnp.zeros_like(v)
    if "sensor_blur" in geom:  # light spreading on its way to the output face, by depth (det-blur)
        m_l, v_l = exponential_slices(1 / mu_abs, thick / jnp.maximum(cos_phi, 1e-6), SENSOR_SLICES)  # path, um
        w = (geom["sensor_blur"] / thick) ** 2 * ((thick - m_l * cos_phi) ** 2 + v_l * cos_phi**2)
    return r - jnp.mean(r), v, u, w


NEWTON_STEPS = 3  # for the inverse distortion (:func:`_undistort`)


def _undistort(mu_c: jax.Array, geom: dict) -> tuple:
    """Return the raw pixel whose corrected position is mu_c, and the inverse of the distortion's Jacobian there.

    geom "spatial" = (dx, dy) [n_slow, n_fast] (:func:`anri.io.imaged11.read_spatial`): the raw pixel (row, col) is at
    (row + dy, col + dx) on the ideal detector, c(x) = x + d(x). Solves c(x0) = mu_c (NEWTON_STEPS Newton
    steps: quadratic, and exact in one where the map is affine over the step) with d interpolated bilinearly (affine
    along each axis within a pixel cell, with a cross term: Newton still converges, theory page, detector), and returns x0 [2] and A^-1 [2, 2], A = I + grad d(x0). A peak's Gaussian on the ideal detector is then, on the raw pixels, centred at x0
    with its detector block mapped by A^-1 (exact for a map that is affine over the peak's window).
    """
    dx, dy = (jnp.asarray(m, mu_c.dtype) for m in geom["spatial"])

    def d(x: jax.Array) -> jax.Array:
        c = [x[0:1], x[1:2]]
        return jnp.concatenate([jax.scipy.ndimage.map_coordinates(dy, c, order=1, mode="nearest"),
                                jax.scipy.ndimage.map_coordinates(dx, c, order=1, mode="nearest")])  # fmt: skip

    def inv_jac(x: jax.Array) -> jax.Array:
        """(I + grad d(x))^-1, the 2 x 2 inverse by hand (as _sensor_kernel: shard_map in JAX 0.4.30)."""
        A = jnp.eye(2, dtype=mu_c.dtype) + jax.jacfwd(d)(x)
        det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
        return jnp.stack([jnp.stack([A[1, 1], -A[0, 1]]), jnp.stack([-A[1, 0], A[0, 0]])]) / det

    x = mu_c - d(mu_c)
    for _ in range(NEWTON_STEPS):  # Newton on x + d(x) = mu_c: exact in one step where the map is affine
        x = x - inv_jac(x) @ (x + d(x) - mu_c)
    return x, inv_jac(x)


def _map_shape(shape: tuple, T: jax.Array) -> tuple:
    """Map a peak's (ss, ff, oo, sf, so, fo) detector coordinates by T [2, 2]: T S T^T and T c."""
    ss, ff, oo, sf, so, fo = shape
    S = T @ jnp.stack([jnp.stack([ss, sf]), jnp.stack([sf, ff])]) @ T.T
    c = T @ jnp.stack([so, fo])
    return (S[0, 0], S[1, 1], oo, S[0, 1], c[0], c[1])


def _sensor_cells(
    mu_det: jax.Array,
    mu: jax.Array,
    shape: tuple,
    org: tuple | None,
    row: dict,
    window: tuple[int, int, int],
    det_shape: tuple[int, int],
    geom: dict,
) -> tuple:
    """:func:`_window_cells`, with the thick sensor's depth kernel when geom has "sensor" (:func:`_sensor_kernel`).

    The kernel is a mixture of SENSOR_SLICES Gaussians, each the peak's shifted by r_k u and widened by v_k u u^T on
    the detector, all integrated over one window (that of the whole kernel's covariance). mu_det is the peak's own
    detector position (for the kernel's direction and size); mu is where it is rendered (a splat kernel renders at
    its tile's origin). With geom "spatial", both are in corrected (ideal detector) pixels, and the peak is rendered on
    the raw pixels through :func:`_undistort`.
    """
    Ainv = None
    if "spatial" in geom:  # render on the raw pixels: the peak mapped through the inverse distortion
        x0, Ainv = _undistort(mu_det[:2], geom)
        mu = jnp.concatenate([mu[:2] + (x0 - mu_det[:2]), mu[2:]])
        shape = _map_shape(shape, Ainv)
    if "sensor" not in geom:
        return _window_cells(mu, shape, org, row, window, det_shape)
    r, v, u, w = _sensor_kernel(mu_det, geom)  # on the ideal detector (corrected pixels)
    iso = jnp.eye(2, dtype=u.dtype)  # the identity on the ideal detector (det-blur)
    if Ainv is not None:
        u = Ainv @ u  # the kernel's direction in raw pixels (no longer of unit length: r u and v u u^T stay right)
        iso = Ainv @ Ainv.T
    ss, ff, oo, sf, so, fo = shape

    def widened(var: jax.Array, wk: jax.Array) -> tuple:
        return (ss + var * u[0] ** 2 + wk * iso[0, 0], ff + var * u[1] ** 2 + wk * iso[1, 1], oo,
                sf + var * u[0] * u[1] + wk * iso[0, 1], so, fo)  # fmt: skip

    out = _window_cells(mu, widened(jnp.mean(v + r**2), jnp.mean(w)), org, row, window, det_shape)

    def slice_cells(rk: jax.Array, vk: jax.Array, wk: jax.Array) -> tuple:
        mk = jnp.stack([mu[0] + rk * u[0], mu[1] + rk * u[1], mu[2]])
        cells = _window_cells(mk, widened(vk, wk), out[7], row, window, det_shape)
        return cells[0], cells[8][1], cells[8][2]

    # a mixture over one window: cells and faces add, each face's decay is the largest. Batched over the slices, not
    # a Python loop: one copy of the window's code in the compiled program instead of SENSOR_SLICES
    frac, per_frame, decay = jax.vmap(slice_cells)(r, v, w)
    frac, per_frame, decay = frac.sum(0) / SENSOR_SLICES, per_frame.sum(0) / SENSOR_SLICES, decay.max(0)
    return (frac, *out[1:8], (out[8][0], per_frame, decay))  # omega is not changed: its faces are the window's


FOLD_STEPS = 8  # Newton evaluations for the fold's centre (:func:`_beam_fold`)
STEP_LIMIT = 5.0  # in sd of the profile: a guard where the log-weight is not concave


def _beam_fold(pos: jax.Array, mu: jax.Array, shape: tuple, row: dict, geom: dict) -> tuple:
    """Fold the beam's variation over a peak's omega profile into its Gaussian.

    A voxel off the axis moves across the beam while it diffracts. log(beam weight) along the scan's path (dty at each
    omega, :func:`_dty_at`), to second order in omega about the maximum of the profile times the weight (autodiff, any
    beam profile; Newton's method, theory page, intensity: int-fold-centre), multiplies the (slow, fast, omega)
    Gaussian: omega gets a new mean and variance, (slow, fast) keep their regression on omega. Returns the new centroid
    and shape, the integral of the expansion over the old profile (the peak's beam weight), and the expansion's
    centre and coefficients (c, log weight, slope, curvature) for each frame's residual. Exact within frames for a
    Gaussian beam and a voxel moving linearly across it.
    """
    ss, ff, oo, sf, so, fo = shape
    om_c = mu[2]

    def log_beam(o: jax.Array) -> jax.Array:
        lab = scan_to_lab(pos, _frame(geom), o, _dty_at(o, row))
        w = beam_weight(lab, o, geom)
        return jnp.log(jnp.maximum(w, jnp.finfo(w.dtype).tiny))  # tiny of the dtype: 1e-300 is 0 in float32

    one = jnp.ones_like(om_c)

    def expand(c: jax.Array) -> tuple:
        # value, slope and curvature in one forward-over-forward pass: a third of the program reverse mode traced
        # (the beam model is large, and this was half of render_peaks' compile time)
        (lb, beta), (_, gam) = jax.jvp(lambda o: jax.jvp(log_beam, (o,), (one,)), (c,), (one,))
        # far outside the beam its weight underflows to 0 and the derivatives are not finite: no fold (per-frame
        # weights). Curvature clamped: at a kink of a square voxel's chord through the beam (wherever the square
        # lines up with it, every 90 degrees) the point curvature can come out large and positive; the fold may
        # narrow the profile, never widen it. Any error of the expansion is corrected at frame resolution by each
        # frame's residual (render peaks).
        beta = jnp.where(jnp.isfinite(beta), beta, 0.0)
        gam = jnp.where(jnp.isfinite(gam), jnp.minimum(gam, 0.0), 0.0)
        return lb, beta, gam

    # Newton's method for the maximum of the profile times the weight (int-fold-centre), each step at most five of the
    # profile's sd. One evaluation per step, in a loop (one copy of the beam's program): the expansion kept is the
    # last one evaluated, a step short of the end
    sd = jnp.sqrt(oo)

    def newton(_: int, carry: tuple) -> tuple:
        c = carry[4]
        lb, beta, gam = expand(c)
        step = (beta - (c - om_c) / oo) / (1.0 / oo - gam)
        out = (c, lb, beta, gam, c + jnp.clip(step, -STEP_LIMIT * sd, STEP_LIMIT * sd))
        return tuple(x.astype(om_c.dtype) for x in out)  # the row's float64 arrays must not promote a float32 peak

    zero = jnp.zeros_like(om_c)
    c, lb, beta, gam, _ = jax.lax.fori_loop(0, FOLD_STEPS, newton, (om_c, zero, zero, zero, om_c))
    dl = om_c - c  # the same quadratic about the profile's centre (int-fold-shift)
    lb_m, beta_m = lb + beta * dl + 0.5 * gam * dl**2, beta + gam * dl
    oo_b = 1.0 / (1.0 / oo - gam)
    d = oo_b * beta_m  # the profile's centre moves by this
    ks, kf = so / oo, fo / oo  # regression of slow and fast on omega
    shrink = oo - oo_b
    mu_b = jnp.stack([mu[0] + ks * d, mu[1] + kf * d, mu[2] + d])
    shape_b = (ss - ks * ks * shrink, ff - kf * kf * shrink, oo_b, sf - ks * kf * shrink, ks * oo_b, kf * oo_b)
    weight = jnp.exp(lb_m + 0.5 * beta_m**2 * oo_b) * jnp.sqrt(oo_b / oo)
    return mu_b, shape_b, weight, (c, lb, beta, gam)


def _dty_at(omega: jax.Array, row: dict) -> jax.Array:
    """Return the dty the scan had at omega (any turn).

    Within each frame, its reading (at the frame's centre) moved at the frame's rate, as omega and dty both move
    uniformly in time (theory page, intensity: int-dty-motion).
    """
    om = nearest_omega(omega, row["omega_mid"])
    # scan_unrolled, not the default while loop: the beam fold calls this inside its Newton loop under vmap, and XLA
    # in JAX 0.4.30 (Python 3.9) segfaults compiling that nested loop. Same index, so the same result.
    i = jnp.searchsorted(row["omega_edges"], om, method="scan_unrolled")
    f = jnp.clip(i - 1, 0, row["omega_sorted"].shape[0] - 1)
    return row["dty_sorted"][f] + row["dty_rate_sorted"][f] * (om - row["omega_sorted"][f])


def _frame_weights(pos: jax.Array, om_fr: jax.Array, fclip: jax.Array, row: dict, geom: dict) -> jax.Array:
    """Per frame of a window: the beam's profile over the voxel, and transmission.

    At the mean omega of the peak's mass within each frame, and the dty the scan had there (its path within the
    frame, :func:`_dty_at`): a peak spread in omega (e.g. by sig_rot) diffracts at different omegas, where an
    off-axis voxel sits at a different place across the beam, and dty moves within a frame where it moves.
    """
    off = nearest_omega(om_fr - row["omega_sorted"][fclip], 0.0)  # within the frame: om_fr may be in another turn
    dty = row["dty_sorted"][fclip] + row["dty_rate_sorted"][fclip] * off
    frame = _frame(geom)
    lab = jax.vmap(lambda o, d: scan_to_lab(pos, frame, o, d))(om_fr, dty)  # [wo, 3]
    w_beam = jax.vmap(beam_weight, in_axes=(0, 0, None))(lab, om_fr, geom)
    per_frame = w_beam * row["transmission_sorted"][fclip]  # [wo]

    return per_frame


def _transmission(
    depth: jax.Array, ubi: jax.Array, hkl: jax.Array, etasign: ArrayLike, omega: jax.Array, geom: dict
) -> jax.Array:
    """Fraction of a peak's intensity that survives absorption, at each omega (e.g. per window frame).

    ``depth`` [n_phi] is the entry's optical depth to the sample's edge (:func:`add_absorption`); the paths go back
    along the incoming beam and along the diffracted ray, from the voxel at that omega.
    """
    frame = _frame(geom)
    _, k_out, _, _ = hkl_to_k_omega(ubi, hkl, etasign, geom["wavelength"], geom["k_in_lab"], 0.0, 0.0, frame)
    k_out = jnp.broadcast_to(k_out, omega.shape + (3,))
    d_in, d_out = ray_directions(geom["k_in_lab"], k_out, omega, frame)
    return transmission(depth[None], d_in[None], d_out[None], 1.0)[0].astype(omega.dtype)


def _render_peaks(
    entry: jax.Array,
    hkl_idx: jax.Array,
    branch: jax.Array,
    entries: dict,
    hkls: jax.Array,
    F2: jax.Array,
    geom: dict,
    row: dict,
    window: tuple[int, int, int],
    det_shape: tuple[int, int],
    origins: tuple | None,
    faces: bool = False,
) -> tuple:
    """:func:`render_peaks`, also returning each peak's share of its omega profile in the scan and the window origins.

    With faces, also the light beyond each face of each peak's window (:func:`_faces`' order): as a fraction of its
    Gaussian [B, 6] (the units of captured), in the units of value [B, 6] (each frame's rows and columns weighted by
    that frame's weight, the frames beyond the window by the weight of the window's end frame), and each face's
    decay [B, 6].
    """
    nf = det_shape[1]
    nfr = row["omega_sorted"].shape[0]

    def one(e: jax.Array, h: jax.Array, br: jax.Array, org: tuple | None) -> tuple:
        ubi, pos, hkl = _entry_ubi(entries, e), entries["pos"][e], hkls[h]
        etasign = 1.0 - 2.0 * br
        sig = entries["sig_rot"][e] if "sig_rot" in entries else None
        pc = entries["pos_cov"][e] if "pos_cov" in entries else None  # det-box-cov: a crystal by its covariance
        mu, shape, valid = _peak_shape(ubi, pos, hkl, etasign, sig, row, geom, pc)
        if "offset" in entries:  # a fitted shift of the centre (sc, fc, omega): anri.calib.detector.fit_spots
            mu = mu + entries["offset"][e]
        # the beam's variation within the peak's omega profile folded into its Gaussian; each frame keeps the
        # residual of the true weight (its own dty, any profile) against that expansion, at its mean omega
        mu, shape, beam, (c, lb, beta, gam) = _beam_fold(pos, mu, shape, row, geom)
        frac, inside, fclip, rows, cols, om_fr, in_range, origin, (f_o, f_fr, decay) = _sensor_cells(
            mu, mu, shape, org, row, window, det_shape, geom
        )
        d_fr = om_fr - c
        log_q = lb + beta * d_fr + 0.5 * gam * d_fr**2
        fw = _frame_weights(pos, om_fr, fclip, row, geom)
        # not clipped: a row at the beam's edge takes its light from the profile's tail, where the residual is large.
        # Where it overflows the folded profile has no mass, and value's isfinite below gives no light
        log_fw = jnp.log(jnp.maximum(fw, jnp.finfo(fw.dtype).tiny))
        per_frame = beam * jnp.exp(log_fw - log_q) * (fw > 0)
        if "optical_depth" in entries:
            per_frame = per_frame * _transmission(entries["optical_depth"][e], ubi, hkl, etasign, om_fr, geom)
        ext = None
        if "extinction" in entries:  # per reflection of the phase: (x [Nh], X [Nh], gaussian)
            ext = (entries["extinction"][0][h], entries["extinction"][1][h], entries["extinction"][2])
        amp = entries["density"][e] * F2[h] * _peak_factors(ubi, hkl, etasign, geom, ext)
        value = amp * per_frame[:, None, None] * frac
        # frames holding none of the peak's mass (far in its tail, e.g. rows a voxel barely reaches) give 0 / 0 in the
        # truncated moments: no light there
        value = jnp.where(jnp.isfinite(value), value, 0.0)
        use = inside & valid
        value = jnp.where(use, value, 0.0)
        frame_out = jnp.where(use, row["order"][fclip][:, None, None], -1)
        pixel = rows[:, :, None] * nf + cols[:, None, :]
        pixel_out = jnp.where(use, pixel, 0)
        frames = origin[0] + jnp.arange(window[0])
        real = (frames >= 0) & (frames < nfr)
        captured = jnp.sum(jnp.where(real[:, None, None], frac, 0.0))  # frames past the scan's ends are clipped copies
        out = (frame_out.ravel(), pixel_out.ravel(), value.ravel(), captured, in_range, origin)
        if not faces:
            return out
        face = jnp.concatenate([f_o, jnp.sum(f_fr, 0)])
        w = jnp.where(jnp.isfinite(per_frame), amp * per_frame, 0.0)  # [wo] each frame's light per unit of Gaussian
        ends = jnp.clip(jnp.stack([-origin[0], nfr - 1 - origin[0]]), 0, window[0] - 1)  # the first and last real frame
        light = jnp.concatenate([f_o * w[ends], jnp.sum(f_fr * w[:, None], 0)])
        return (*out, (face, jnp.where(valid, light, 0.0), decay))

    return jax.vmap(one, in_axes=(0, 0, 0, None if origins is None else 0))(entry, hkl_idx, branch, origins)


@jax.jit
def _compact(frame: jax.Array, pixel: jax.Array, value: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Move the contributions that are kept (frame >= 0, value > 0) to the front, without sorting.

    Returns fixed-size arrays plus the number of kept leading entries. Duplicates are not merged here. Used on CPUs,
    where XLA's sort is several times slower than NumPy's, so :func:`_merge` would cost more than it saves.
    """
    frame, pixel, value = frame.ravel(), pixel.ravel(), value.ravel()
    keep = (frame >= 0) & (value > 0)
    n = frame.shape[0]
    target = jnp.where(keep, jnp.cumsum(keep) - 1, n)  # n is out of bounds, so dropped
    frame = jnp.zeros_like(frame).at[target].set(frame, mode="drop")
    pixel = jnp.zeros_like(pixel).at[target].set(pixel, mode="drop")
    value = jnp.zeros_like(value).at[target].set(value, mode="drop")
    return frame, pixel, value, jnp.sum(keep)


@partial(jax.jit, static_argnames=("npix",))
def _merge(
    frame: jax.Array, pixel: jax.Array, value: jax.Array, npix: int = 0
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:  # fmt: skip
    """Drop unused cells and zeros, then sum duplicate (frame, pixel)s: sorted, unique ones first.

    The merge on the device (GPUs), per batch; :func:`_merge_host` is the same merge on the host, across batches and
    devices (and the only one on CPUs, where XLA's sort is ~3x slower than NumPy's). The two must agree (tested).
    Neighbouring voxels light up the same pixels, so a batch has many duplicates (~100x for a grain). Merging them
    here means only the unique pixels go to the host. Returns fixed-size arrays plus the number of leading entries
    that are used. With ``npix`` (pixels per frame, static), the caller promises frame x npix + pixel < 2^31 - 1:
    the sort is then on that one int32 key, which XLA:GPU sorts by radix (~3x faster than two keys); same result.
    """
    frame, pixel, value = frame.ravel(), pixel.ravel(), value.ravel()
    keep = (frame >= 0) & (value > 0)
    last = jnp.iinfo(jnp.int32).max  # dropped entries sort to the end
    if npix:
        key, value = jax.lax.sort((jnp.where(keep, frame * npix + pixel, last), jnp.where(keep, value, 0.0)),
                                  num_keys=1)  # fmt: skip
        frame, pixel = jnp.where(key != last, key // npix, last), jnp.where(key != last, key % npix, last)
    else:
        frame, pixel, value = jax.lax.sort(
            (jnp.where(keep, frame, last), jnp.where(keep, pixel, last), jnp.where(keep, value, 0.0)), num_keys=2
        )
    n = frame.shape[0]
    new = jnp.ones(n, bool).at[1:].set((frame[1:] != frame[:-1]) | (pixel[1:] != pixel[:-1])) & (frame != last)
    unique = jnp.cumsum(new) - 1  # index of each entry's unique (frame, pixel)
    first = jnp.where(new, unique, n)  # n is out of bounds, so dropped
    value = jnp.zeros_like(value).at[jnp.where(frame != last, unique, n)].add(value, mode="drop")
    frame = jnp.zeros_like(frame).at[first].set(frame, mode="drop")
    pixel = jnp.zeros_like(pixel).at[first].set(pixel, mode="drop")
    return frame, pixel, value, jnp.sum(new)


@partial(jax.jit, donate_argnums=(0, 1, 2))
def _append(buf_f: jax.Array, buf_p: jax.Array, buf_v: jax.Array, off: jax.Array, frame: jax.Array,
            pixel: jax.Array, value: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:  # fmt: skip
    """Copy a batch's sparse pixels into the buffers at off (all of them: the next batch overwrites past its count)."""
    f = jax.lax.dynamic_update_slice(buf_f, frame.ravel().astype(buf_f.dtype), (off,))
    p = jax.lax.dynamic_update_slice(buf_p, pixel.ravel().astype(buf_p.dtype), (off,))
    v = jax.lax.dynamic_update_slice(buf_v, value.ravel().astype(buf_v.dtype), (off,))
    return f, p, v


@partial(jax.jit, static_argnames=("npix",))
def _merge_first(frame: jax.Array, pixel: jax.Array, value: jax.Array, n: jax.Array, npix: int = 0) -> tuple:
    """:func:`_merge` of the first n entries; the rest are dropped."""
    keep = jnp.arange(frame.shape[0]) < n
    return _merge(jnp.where(keep, frame, -1), pixel, jnp.where(keep, value, 0.0), npix)


def _merge_device(items: list, npix: int = 0) -> tuple:
    """Merge batches of sparse pixels on one device into one: unique (frame, pixel)s, sorted, values summed.

    ``items`` are (frame, pixel, value, count) device arrays, each batch's first count entries used (as
    :func:`_merge` and :func:`_render_sharded` leave them). One transfer of the counts to the host, then the batches
    copied into one buffer (a power of 2 in size, so few compiles) and :func:`_merge` on it. Returns the same,
    one item. ``npix`` as :func:`_merge`.
    """
    counts = [int(np.asarray(c).sum()) for c in jax.device_get([it[3] for it in items])]
    total = sum(counts)
    # a batch is copied whole: room for the last one's tail. A power of 2: the merge's sort compiles per size, and
    # calls' totals vary more than 8 sizes per octave would absorb
    cap = 1 << int(total + max(it[0].size for it in items) - 1).bit_length()
    buf = (jnp.full(cap, -1, jnp.int32), jnp.zeros(cap, jnp.int32), jnp.zeros(cap, items[0][2].dtype))
    off = 0
    for (f, p, v, _), c in zip(items, counts):
        if c:
            buf = _append(*buf, jnp.int32(off), f, p, v)
            off += c
    return _merge_first(*buf, off, npix)


def _merge_host(
    frame: np.ndarray, pixel: np.ndarray, value: np.ndarray, npix: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum duplicate (frame, pixel)s on the host: unique ones, sorted by (frame, pixel).

    The host side of :func:`_merge` (same result), with NumPy's sort on one int64 key, frame x npix + pixel.

    Parameters
    ----------
    frame, pixel, value
        [N] contributions (all used: :func:`_compact` or :func:`_merge` has dropped the rest)
    npix
        Pixels per frame (n_slow x n_fast)

    Returns
    -------
    frame, pixel, value: np.ndarray
        [M] unique (frame, pixel)s (int32) and their summed values
    """
    key = np.asarray(frame).astype(np.int64) * npix + np.asarray(pixel)
    # timsort: each batch merged on a GPU arrives sorted, and merging those runs is ~3x faster than sorting afresh
    # (10M keys in 30 runs: 0.27 s against 0.75 s); unsorted keys (CPUs) cost the same either way
    order = np.argsort(key, kind="stable")
    key, value = key[order], np.asarray(value)[order]
    new = np.ones(key.size, bool)
    new[1:] = key[1:] != key[:-1]
    starts = np.flatnonzero(new)
    frame, pixel = np.divmod(key[starts], npix)
    return frame.astype(np.int32), pixel.astype(np.int32), np.add.reduceat(value, starts)


def make_row(
    omega: np.ndarray, dty: np.ndarray, transmission: np.ndarray | None = None, omega_range: np.ndarray | None = None
) -> dict:  # fmt: skip
    """Build the row dict for :func:`render_row` from one scan's per-frame motor positions.

    Parameters
    ----------
    omega, dty
        [nframes] omega (degrees, frame centres) and dty for each frame, in file order
    transmission
        [nframes] optional transmission factor per frame (default 1)
    omega_range
        [nframes, 2] optional omega at each frame's start and stop, in file order, either way round (theory page,
        peak shape: ps-frame-range): what each frame recorded, gaps and overlaps included (a CCD's readout, an
        interlaced scan). Default: the frames tile the scan (ps-edges)

    Returns
    -------
    dict
        Frames sorted by omega ("omega_sorted", "omega_edges", "dty_sorted", "dty_rate_sorted", "transmission_sorted",
        and "order", each sorted frame's index in file order), and the row's range and middle in omega and dty
        ("omega_min", "omega_max", "omega_mid", "dty_min", "dty_max", "dty_mid"). "dty_rate_sorted" is dty's rate
        of change with omega within each frame, from the readings' differences between frames (theory page,
        intensity: int-dty-rate): each reading is taken as the frame's centre, dty and omega moving uniformly in time;
        0 where dty is constant over the row. "omega_edges" [nframes + 1] are the cells that place windows
        (ps-edges); what each frame recorded is "omega_lo", "omega_hi" [nframes] (sorted order), with, for the
        window's faces (ps-faces), "omega_below" [nframes + 1] (B_k, the furthest the frames before k reach),
        "omega_above" [nframes + 1] (A_k, the earliest the frames from k on start) and "omega_cover" (m, the most
        frames holding one omega)
    """
    omega = np.asarray(omega, dtype=float)
    dty = np.asarray(dty, dtype=float)
    if transmission is None:
        transmission = np.ones_like(omega)
    order = np.argsort(omega, kind="stable")
    om = omega[order]
    mids = 0.5 * (om[1:] + om[:-1])
    edges = np.concatenate([[om[0] - (mids[0] - om[0])], mids, [om[-1] + (om[-1] - mids[-1])]])
    if omega_range is None:
        lo, hi = edges[:-1], edges[1:]
    else:
        rng_ = np.asarray(omega_range, dtype=float)[order]
        lo, hi = rng_.min(1), rng_.max(1)
    below = np.concatenate([[lo.min()], np.maximum.accumulate(hi)])  # B_k = max_{j < k} b_j, B_0 = A_0
    above = np.concatenate([np.minimum.accumulate(lo[::-1])[::-1], [hi.max()]])  # A_k = min_{j >= k} a_j, A_n = B_n
    # m: sweep the ends, a frame ending where another starts not overlapping it (ends first at a tie)
    ev = np.concatenate([np.stack([lo, np.ones_like(lo)], 1), np.stack([hi, -np.ones_like(hi)], 1)])
    ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]
    cover = float(np.max(np.cumsum(ev[:, 1])))
    rate = np.zeros_like(om)
    h = np.diff(om)
    if om.size > 1 and np.all(h > 0):  # central differences of the readings (theory page: int-dty-rate)
        dy = np.diff(dty[order])
        rate[[0, -1]] = dy[[0, -1]] / h[[0, -1]]
        hm, hp = h[:-1], h[1:]
        rate[1:-1] = (hm**2 * dy[1:] + hp**2 * dy[:-1]) / (hp * hm * (hp + hm))
    return {
        "omega_sorted": jnp.asarray(om),
        "omega_edges": jnp.asarray(edges),
        "dty_sorted": jnp.asarray(dty[order]),
        "dty_rate_sorted": jnp.asarray(rate),
        "transmission_sorted": jnp.asarray(np.asarray(transmission, dtype=float)[order]),
        "order": jnp.asarray(order.astype(np.int32)),
        "omega_lo": jnp.asarray(lo),
        "omega_hi": jnp.asarray(hi),
        "omega_below": jnp.asarray(below),
        "omega_above": jnp.asarray(above),
        "omega_cover": cover,
        "omega_min": float(min(edges[0], below[0])),
        "omega_max": float(max(edges[-1], above[-1])),
        "omega_mid": float(0.5 * (min(edges[0], below[0]) + max(edges[-1], above[-1]))),
        "dty_min": float(dty.min()),
        "dty_max": float(dty.max()),
        "dty_mid": float(0.5 * (dty.min() + dty.max())),
    }


def grain_entries(
    labels: ArrayLike, grain_ubi: ArrayLike, step: float, density: ArrayLike | None = None,
    origin: ArrayLike | None = None,
) -> dict:  # fmt: skip
    """Map entries for :func:`render_row` from a grain map: a label volume and one UBI per grain (e.g. from DCT).

    Every voxel of a grain shares its UBI, so the grain has no orientation spread and one strain. The entries are the
    volume itself, 4 bytes a voxel, not a list of voxels: :func:`to_device` lists the voxels on the device (sorted by
    grain, as :func:`grain_voxels` does on the host), and :func:`render_row` finds the peaks that reach a row grain by
    grain, which is much cheaper than voxel by voxel.

    Parameters
    ----------
    labels
        [nx, ny, nz] (cubes, a 3D map: set ``geom["voxel_3d"]``) or [nx, ny] (columns, a 2D map) int grain label of each
        voxel, indexing ``grain_ubi``; negative for no grain (empty). Index (i, j, k) is the voxel at sample x, y, z
        = origin + (i, j, k) x step; axes are the sample frame's, not ImageD11's reconstruction order
    grain_ubi
        [G, 3, 3] UBI of each grain (anri's conventions, as everywhere: :mod:`anri.crystal`)
    step
        Voxel size, in the units of dty
    density
        Optional [nx, ny, nz] (or [nx, ny]) density of each voxel, or one value for all, default 1
    origin
        [3] sample position of voxel (0, 0, 0) (default: the volume centred on the origin, the rotation axis:
        -(n - 1) / 2 x step on each axis, and z = 0 for a 2D map)

    Returns
    -------
    dict
        "labels" [nx, ny, nz] (int32; a 2D map gets nz = 1), "origin" [3], "step" and "grain_ubi" [G, 3, 3]; and
        "density" [nx, ny, nz] if given
    """
    labels = np.asarray(labels).astype(np.int32)
    grain_ubi = np.asarray(grain_ubi, float)
    if labels.max(initial=-1) >= len(grain_ubi):
        msg = f"labels go up to {labels.max()}, but there are only {len(grain_ubi)} UBIs"
        raise ValueError(msg)
    flat = labels.ndim == 2
    if flat:
        labels = labels[:, :, None]
    if origin is None:  # the volume centred on the rotation axis
        centre = [-(n - 1) / 2 * step for n in labels.shape[:2]] + [0.0 if flat else -(labels.shape[2] - 1) / 2 * step]
        origin = np.array(centre)
    out = {"labels": labels, "origin": np.asarray(origin, float), "step": float(step), "grain_ubi": grain_ubi}
    if density is not None:
        d = np.asarray(density, float)
        out["density"] = d if d.ndim == 0 else d.reshape(labels.shape)
    return out


def grain_voxels(entries: dict) -> dict:
    """List the voxels of a grain map's volume (:func:`grain_entries`) on the host, sorted by grain.

    Voxels of one grain keep their order in the volume (C order), as :func:`to_device` lists them on the device.

    Returns
    -------
    dict
        "pos" [N, 3], "density" [N], "grain" [N] (int32) for the N labelled voxels, and "grain_ubi" [G, 3, 3]
    """
    labels = np.asarray(entries["labels"])
    flat = labels.ravel()
    idx = np.flatnonzero(flat >= 0)
    idx = idx[np.argsort(flat[idx], kind="stable")]
    ijk = np.stack(np.unravel_index(idx, labels.shape), 1)
    pos = np.asarray(entries["origin"], float) + ijk * float(entries["step"])
    dens = np.broadcast_to(np.asarray(entries.get("density", 1.0), float), labels.shape).ravel()[idx]
    return {"pos": pos, "density": dens, "grain": flat[idx].astype(np.int32), "grain_ubi": np.asarray(entries["grain_ubi"])}


def grain_volume(pos: ArrayLike, grain: ArrayLike, grain_ubi: ArrayLike, step: float,
                 density: ArrayLike | None = None) -> dict:  # fmt: skip
    """Return a grain map's voxels (positions on a grid of spacing step) as its volume, :func:`grain_entries`'s form.

    The inverse of :func:`grain_voxels`: the volume is the voxels' bounding box, empty elsewhere.
    """
    pos = np.asarray(pos, float)
    if len(pos) == 0:  # no voxel: an empty volume
        return grain_entries(np.full((0, 0, 0), -1, np.int32), grain_ubi, step, None, np.zeros(3))
    lo = pos.min(0)
    ijk = np.round((pos - lo) / step).astype(np.int64)
    labels = np.full(ijk.max(0) + 1, -1, np.int32)
    labels[tuple(ijk.T)] = np.asarray(grain)
    dens = None
    if density is not None and not np.all(np.asarray(density) == 1):
        dens = np.zeros(labels.shape)
        dens[tuple(ijk.T)] = np.asarray(density, float)
    return grain_entries(labels, grain_ubi, step, dens, lo)


@partial(jax.jit, static_argnames=("det_shape", "mesh"))
def _select_sharded(
    ubi: jax.Array,
    pos: jax.Array,
    hkls: jax.Array,
    geom: dict,
    row: dict,
    margin: jax.Array,
    det_shape: tuple[int, int],
    mesh: Mesh,
) -> jax.Array:
    """:func:`select_peaks` with the entries split across the devices of ``mesh``."""

    def local(u: jax.Array, p: jax.Array, h: jax.Array, g: dict, r: dict, m: jax.Array) -> jax.Array:
        return select_peaks(u, p, h, g, r, m, det_shape)

    specs = (P("d"), P("d"), P(), P(), P(), P())
    return shard_map(local, mesh=mesh, in_specs=specs, out_specs=P("d"))(ubi, pos, hkls, geom, row, margin)


@jax.jit
def _grain_candidates(grain_ubi: jax.Array, hkls: jax.Array, geom: dict, row: dict, margin: jax.Array) -> jax.Array:
    """[G, Nh, 2] whether each (grain, hkl, branch) diffracts within the row's omega range, give or take margin[2].

    A peak's omega does not depend on where its voxel is, so this is select_peaks's omega test for every voxel of the
    grain at once. One grain at a time (lax.map): a [G, Nh] vmap would hold every intermediate for every pair.
    """

    def one(u: jax.Array) -> jax.Array:
        def per_hkl(h: jax.Array) -> jax.Array:
            def branch(etasign: jax.Array) -> jax.Array:
                _, _, omega, valid = hkl_to_k_omega(
                    u, h, etasign, geom["wavelength"], geom["k_in_lab"], 0.0, 0.0, _frame(geom)
                )
                return valid & _in_omega(omega, row, margin)

            return jax.vmap(branch)(jnp.array([1.0, -1.0], u.dtype))

        return jax.vmap(per_hkl)(hkls)

    return jax.lax.map(one, grain_ubi)


@partial(jax.jit, static_argnames=("det_shape", "mesh"))
def _select_pairs_sharded(
    entry: jax.Array,
    hkl_idx: jax.Array,
    branch: jax.Array,
    entries: dict,
    hkls: jax.Array,
    geom: dict,
    row: dict,
    margin: jax.Array,
    det_shape: tuple[int, int],
    mesh: Mesh,
) -> tuple[jax.Array, jax.Array]:
    """[B] the select_peaks mask of a list of (entry, hkl, branch) peaks, and [B, 2] their (sc, fc), on ``mesh``."""

    def local(e: jax.Array, h: jax.Array, b: jax.Array, ent: dict, hk: jax.Array, g: dict, r: dict, m: jax.Array
              ) -> tuple[jax.Array, jax.Array]:  # fmt: skip
        def one(ei: jax.Array, hi: jax.Array, bi: jax.Array) -> tuple[jax.Array, jax.Array]:
            pos = ent["pos"][ei]
            cen, valid = _centroid(_entry_ubi(ent, ei), pos, hk[hi], 1.0 - 2.0 * bi, g["wavelength"], 0.0, 0.0,
                                   r["dty_mid"], g)  # fmt: skip
            return _keep(cen, valid, pos, g, r, m, det_shape), cen[:2]

        return jax.vmap(one)(e, h, b)

    specs = (P("d"),) * 3 + (P(),) * 5
    return shard_map(local, mesh=mesh, in_specs=specs, out_specs=(P("d"), P("d")))(
        entry, hkl_idx, branch, entries, hkls, geom, row, margin
    )


def _select_grains(
    entries: dict, hkls: jax.Array, geom: dict, row: dict, margin: jax.Array, det_shape: tuple[int, int], mesh: Mesh,
    select_chunk: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Return the peaks select_peaks keeps, for a grain map: (entry, hkl, branch), each [P] int32.

    First the (grain, hkl, branch)s that diffract within the row's omega range, once per grain; then the detector and
    beam tests for each voxel of those grains only. The same peaks as select_peaks on every (entry, hkl) pair.

    Also returns each peak's spot [P] (int32: its (grain, hkl, branch), numbered from 0; a spot's peaks are
    consecutive) and its (sc, fc) [P, 2] at the row's middle dty.
    """
    nd = mesh.size
    n_grains = entries["grain_ubi"].shape[0]
    g_c, h_c, b_c = (x.astype(np.int32) for x in np.nonzero(np.asarray(_grain_candidates(
        entries["grain_ubi"], hkls, geom, row, margin))))  # fmt: skip

    # every voxel of each candidate's grain: entries sorted by grain, so a grain's voxels are one slice. Entries from
    # to_device are sorted already; others are sorted here, on every call
    counts, is_sorted = (np.asarray(x) for x in _grain_counts(entries["grain"], n_grains))
    starts = np.cumsum(counts) - counts
    n_c = counts[g_c]
    which = np.repeat(np.arange(g_c.size), n_c)  # candidate of each pair
    local = np.arange(which.size) - np.repeat(np.cumsum(n_c) - n_c, n_c)  # voxel within its grain
    e = (starts[g_c][which] + local).astype(np.int32)
    if not is_sorted:
        e = np.argsort(np.asarray(entries["grain"]), kind="stable").astype(np.int32)[e]
    h, b = h_c[which], b_c[which]

    ent = {k: entries[k] for k in ("grain", "grain_ubi", "pos")}
    cp = max(nd, select_chunk // nd * nd)  # a fixed size: one compile
    keep = np.zeros(e.size, bool)
    det = np.zeros((e.size, 2))
    for start in range(0, e.size, cp):
        stop = min(start + cp, e.size)
        idx = np.arange(start, start + cp) % e.size  # padding repeats real pairs, then is discarded
        mask, cen = _select_pairs_sharded(e[idx], h[idx], b[idx], ent, hkls, geom, row, margin, det_shape, mesh)
        keep[start:stop] = np.asarray(mask)[: stop - start]
        det[start:stop] = np.asarray(cen)[: stop - start]
    # number the spots kept: which is sorted, so a new spot starts wherever it changes (np.unique would sort it)
    which = which[keep]
    new = np.ones(which.size, bool)
    new[1:] = which[1:] != which[:-1]
    spot = (np.cumsum(new) - 1).astype(np.int32)
    return e[keep], h[keep], b[keep], spot, det[keep]


@partial(jax.jit, static_argnames=("n_grains",))
def _grain_counts(grain: jax.Array, n_grains: int) -> tuple[jax.Array, jax.Array]:
    """Return the number of entries of each grain [n_grains], and whether the entries are sorted by grain."""
    return jnp.bincount(grain, length=n_grains), jnp.all(grain[1:] >= grain[:-1])


@partial(jax.jit, static_argnames=("n_grains",))
def _grain_boxes(pos: jax.Array, grain: jax.Array, n_grains: int) -> tuple[jax.Array, jax.Array]:
    """Return each grain's lowest and highest voxel centre, [n_grains, 3] each (inf and -inf for an empty grain)."""
    lo = jnp.full((n_grains, 3), jnp.inf, pos.dtype).at[grain].min(pos)
    hi = jnp.full((n_grains, 3), -jnp.inf, pos.dtype).at[grain].max(pos)
    return lo, hi


@jax.jit
def _spot_bounds(grain_ubi: jax.Array, lo: jax.Array, hi: jax.Array, hkls: jax.Array, g: jax.Array, h: jax.Array,
                 b: jax.Array, geom: dict, row: dict) -> tuple[jax.Array, jax.Array]:  # fmt: skip
    """Return the lowest and highest (sc, fc) [S, 2] of the voxel peaks of each spot (grain g, hkl h, branch b).

    Every voxel of a grain diffracts a reflection at one omega, so along one k_out, and its centroid is where a
    straight ray from its position at that omega meets the detector's plane: an affine function of its position. So
    the centroids of the 8 corners of the grain's box bound those of all its voxels.
    """
    corners = np.array(list(np.ndindex(2, 2, 2)), bool)  # [8, 3]: which corners take the box's high side

    def one(gi: jax.Array, hi_: jax.Array, bi: jax.Array) -> tuple[jax.Array, jax.Array]:
        pts = jnp.where(corners, hi[gi], lo[gi])  # [8, 3]
        cen = jax.vmap(lambda p: _centroid(grain_ubi[gi], p, hkls[hi_], 1.0 - 2.0 * bi, geom["wavelength"], 0.0, 0.0,
                                           row["dty_mid"], geom)[0][:2])(pts)  # fmt: skip
        return cen.min(0), cen.max(0)

    return jax.vmap(one)(g, h, b)


def _splat_spots(
    entries: dict, hkls: jax.Array, geom: dict, row: dict, margin: jax.Array, det_shape: tuple[int, int]
) -> dict:  # fmt: skip
    """Return the spots of a grain map that can reach the row, for splat: per spot only, never per voxel peak.

    A spot is a (grain, hkl, branch) that diffracts within the row's omega range (:func:`_grain_candidates`, once per
    grain) and whose voxels' centroids, bounded by its grain's box (:func:`_spot_bounds`), can reach the detector
    give or take margin[:2]. Every voxel of its grain is one of its peaks: no voxel is tested on the host, as
    :func:`_select_grains` does, so a voxel outside the beam (weight 0) or off the detector (its pixels dropped) is
    rendered for nothing; the pixels are the same.

    Returns
    -------
    dict
        Per spot [S]: "grain", "hkl", "branch", "start" and "count" (its grain's slice of the entries sorted by grain,
        via "perm" if the entries are not sorted: perm [N], or None), "ref" (the entry of the grain's first voxel,
        whose peak's window stands for the spot's), "origin" [S, 2] (the tile's first pixel) and "tile" (its size, a
        power of 2, at least 8)
    """
    n_grains = entries["grain_ubi"].shape[0]
    g, h, b = (x.astype(np.int32) for x in np.nonzero(np.asarray(_grain_candidates(
        entries["grain_ubi"], hkls, geom, row, margin))))  # fmt: skip
    if "grain_count" in entries:  # from to_device: sorted, counts and boxes known
        counts, perm = np.asarray(entries["grain_count"]), None
        lo, hi = entries["grain_lo"], entries["grain_hi"]
    else:
        counts, is_sorted = (np.asarray(x) for x in _grain_counts(entries["grain"], n_grains))
        perm = None if is_sorted else np.argsort(np.asarray(entries["grain"]), kind="stable").astype(np.int32)
        lo, hi = _grain_boxes(entries["pos"], entries["grain"], n_grains)
    starts = np.cumsum(counts) - counts
    n = g.size
    size = 1 << max(10, int(n - 1).bit_length())  # a power of 2: few shapes
    pad = np.arange(size) % max(n, 1)
    low, high = (np.asarray(x)[:n] for x in _spot_bounds(entries["grain_ubi"], lo, hi, hkls, g[pad], h[pad], b[pad],
                                                           geom, row))  # fmt: skip
    m = np.asarray(margin)[:2]
    ok = (counts[g] > 0) & np.all(high >= -m, 1) & np.all(low <= np.asarray(det_shape) - 1 + m, 1)
    g, h, b, low, high = g[ok], h[ok], b[ok], low[ok], high[ok]
    origin = np.floor(low).astype(np.int32)
    extent = high - origin
    tile = np.maximum(8, 1 << np.ceil(np.log2(np.floor(extent.max(1)) + 2)).astype(int))
    ref = starts[g] if perm is None else perm[starts[g]]
    return {"grain": g, "hkl": h, "branch": b, "start": starts[g].astype(np.int64), "count": counts[g].astype(np.int64),
            "ref": ref.astype(np.int32), "origin": origin, "tile": tile, "perm": perm}  # fmt: skip


@partial(jax.jit, static_argnames=("window", "det_shape", "mesh"))
def _render_sharded(
    entry: jax.Array,
    hkl_idx: jax.Array,
    branch: jax.Array,
    live: jax.Array,
    entries: dict,
    hkls: jax.Array,
    F2: jax.Array,
    geom: dict,
    row: dict,
    window: tuple[int, int, int],
    det_shape: tuple[int, int],
    mesh: Mesh,
) -> tuple:
    """:func:`render_peaks` then :func:`_merge` (GPUs) or :func:`_compact` (CPUs), split across the devices of ``mesh``.

    Pixels shared between devices or batches (and on CPUs, all duplicates) are merged on the host. Also returns each
    peak's captured, in_range, and the light beyond each face of its window and its decay (:func:`_faces`).
    """
    reduce = _compact if mesh.devices.flat[0].platform == "cpu" else _merge

    def local(
        e: jax.Array,
        h: jax.Array,
        b: jax.Array,
        lv: jax.Array,
        ent: dict,
        hk: jax.Array,
        f2: jax.Array,
        g: dict,
        r: dict,
    ) -> tuple:
        frame, pixel, value, captured, in_range, _, (face, _, decay) = _render_peaks(
            e, h, b, ent, hk, f2, g, r, window, det_shape, None, faces=True
        )
        value = jnp.where(lv[:, None], value, 0.0)
        frame, pixel, value, count = reduce(frame, pixel, value)
        return frame, pixel, value, count[None], captured, in_range, face, decay

    specs = (P("d"),) * 4 + (P(),) * 5
    return shard_map(local, mesh=mesh, in_specs=specs, out_specs=(P("d"),) * 8)(
        entry, hkl_idx, branch, live, entries, hkls, F2, geom, row
    )


def _valid_from_shards(x: jax.Array, count: np.ndarray, per_shard: int) -> np.ndarray:
    """Copy the first count[k] elements of each device's shard of x to the host.

    The slice on the device is rounded up to a power of 2 (at most the shard) and cut to count[k] on the host: a slice
    of each new length would compile again, and the counts change from batch to batch.
    """
    out = []
    for shard in sorted(x.addressable_shards, key=lambda sh: sh.index[0].start or 0):
        k = (shard.index[0].start or 0) // per_shard
        c = int(count[k])
        n = min(1 << max(c - 1, 0).bit_length(), per_shard)  # at most 2 x the elements needed
        data = shard.data if n == per_shard else shard.data[:n]
        out.append(np.asarray(data)[:c])
    return np.concatenate(out)


@jax.jit
def _omega_sigma(entries: dict, hkls: jax.Array, e: jax.Array, h: jax.Array, b: jax.Array, geom: dict, row: dict
                 ) -> jax.Array:  # fmt: skip
    """Return the standard deviation in omega (degrees) of each peak, as render_peaks spreads it."""
    dty_row = row["dty_mid"]

    def one(ei: jax.Array, hi: jax.Array, bi: jax.Array) -> jax.Array:
        sig = entries["sig_rot"][ei] if "sig_rot" in entries else None
        cov = _peak_cov(_entry_ubi(entries, ei), entries["pos"][ei], hkls[hi], 1.0 - 2.0 * bi, dty_row, geom, sig)
        return jnp.sqrt(cov[2] + geom.get("sig_omega", 0.0) ** 2 + _VAR_FLOOR[2])

    return jax.vmap(one)(e, h, b)


def _select_margin(window: tuple[int, int, int], row: dict, geom: dict, dtype: jnp.dtype) -> jax.Array:
    """Return the [5] margins for select_peaks.

    How far outside the row a centroid may be and still contribute, (slow, fast, omega) in pixels and degrees, and
    how far a voxel's centre may be from the beam's centre line, across it horizontally and vertically.
    """
    wo, ws, wf = window
    ostep = float(np.max(np.diff(np.asarray(row["omega_edges"]))))
    cos_alpha = float(beam_offsets(jnp.zeros(3), jnp.asarray(geom["k_in_lab"]))[3])  # the beam's tilt
    size = float(geom["voxel_size"])
    dty_range = float(row["dty_max"]) - float(row["dty_min"])  # frames of a row may have different dty
    dty_range += float(np.max(np.abs(np.asarray(row["dty_rate_sorted"])))) * ostep  # and it moves within a frame
    across = float(geom["width_beam"]) / 2 + 4 * float(geom["sig_beam"]) + size + dty_range
    vertical = (float(geom["width_beam_v"]) / 2 + 4 * float(geom["sig_beam_v"])) / cos_alpha + size
    return jnp.array([ws // 2 + 1, wf // 2 + 1, (wo // 2 + 1) * ostep, across, vertical], dtype=dtype)


def _entry_ubi(entries: dict, e: ArrayLike) -> jax.Array:
    """UBI of entry e (or entries [B]): its own, or its grain's."""
    if "grain" in entries:
        return entries["grain_ubi"][entries["grain"][e]]
    return entries["ubi"][e]


def _as_jax(entries: dict, hkls: ArrayLike, F2: ArrayLike, geom: dict, row: dict) -> tuple:
    """Convert the renderer's inputs to JAX arrays, in the dtype of the entries' UBIs.

    Arrays already converted (:func:`to_device`) are used as they are: no copy, no transfer.
    """
    return (*_phase_jax(entries, hkls, F2), jax.tree.map(jnp.asarray, geom), jax.tree.map(jnp.asarray, row))


# Map entry keys with one value per entry (first axis), which to_device reorders
_PER_ENTRY = ("pos", "density", "grain", "ubi", "sig_rot", "optical_depth")


def to_device(entries: dict, hkls: ArrayLike, F2: ArrayLike) -> tuple[dict, jax.Array, jax.Array]:
    """Put one phase's map entries, hkls and ``|F|^2`` on the device once, for many calls of :func:`render_row`.

    :func:`render_row` takes host arrays too, but then copies the whole map to the device on every call (every row,
    or every chunk of frames of a box beam's rotation). A grain map's entries are also sorted by grain (stably), so
    that each grain's voxels are one slice: otherwise every call sorts them on the host. The rendered pixels are
    the same; only the entries' order (their indices) changes.

    The entries, a grain map's grains and the hkls are padded to sizes of at most 8 per octave (:func:`_bucket`, at
    most 1/8 more), so that maps of similar sizes (e.g. the slabs of one sample) share every compiled function: the
    sizes are part of each compiled shape, and a new one compiles for minutes. Padding never diffracts: its UBIs and
    hkls are NaN (no Ewald solution, so never selected), its densities and ``|F|^2`` 0, and a grain map's padding
    entries form a padding grain of their own, after the real ones.

    Parameters
    ----------
    entries, hkls, F2
        One phase, as :func:`render_row` takes it

    Returns
    -------
    tuple
        (entries, hkls, F2) as JAX arrays, in the dtype of the entries' UBIs
    """
    if "labels" in entries:  # a grain map's volume: the voxels are listed on the device
        return _volume_to_device(entries, hkls, F2)
    n = len(np.asarray(entries["pos"]))
    if "grain" in entries:
        grain = np.asarray(entries["grain"])
        if np.any(grain[1:] < grain[:-1]):
            perm = np.argsort(grain, kind="stable")
            entries = {k: np.asarray(v)[perm] if k in _PER_ENTRY and np.ndim(v) > 0 and np.shape(v)[0] == n else v
                       for k, v in entries.items()}  # fmt: skip
    n_pad = _bucket(n)
    out = {}
    for k, v in entries.items():
        v = np.asarray(v)
        if k in _PER_ENTRY and v.ndim > 0 and v.shape[0] == n:  # one value per entry: pad the entries
            fill = np.nan if k == "ubi" else 0
            if k == "grain":
                fill = len(entries["grain_ubi"])  # the padding grain
            v = np.concatenate([v, np.full((n_pad - n, *v.shape[1:]), fill, v.dtype)])
        elif k == "grain_ubi":  # the grains, and at least one padding grain (NaN: it never diffracts)
            v = np.concatenate([v, np.full((_bucket(len(v) + 1) - len(v), 3, 3), np.nan, v.dtype)])
        out[k] = v
    hkls, F2 = _pad_hkls(hkls, F2, entries, out)
    return _grain_stats(*_phase_jax(out, hkls, F2))


def _pad_hkls(hkls: ArrayLike, F2: ArrayLike, entries: dict, out: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pad hkls (NaN), F2 (0) and the entries' "extinction", per reflection (into out), to a size from _bucket."""
    hkls, F2 = np.asarray(hkls, float), np.asarray(F2, float)
    n_h = _bucket(len(hkls))
    if "extinction" in entries:  # per reflection: padded with the hkls
        x, X, gaussian = entries["extinction"]
        out["extinction"] = tuple(np.concatenate([np.asarray(a, float), np.zeros(n_h - len(hkls))]) for a in (x, X)) + (
            gaussian,
        )
    return np.concatenate([hkls, np.full((n_h - len(hkls), 3), np.nan)]), np.concatenate([F2, np.zeros(n_h - len(F2))])


def _grain_stats(ent: dict, hkls: jax.Array, F2: jax.Array) -> tuple[dict, jax.Array, jax.Array]:
    """Add each grain's count and box to a grain map's entries on the device, once per map, not on every splat call."""
    if "grain" in ent:
        n_g = ent["grain_ubi"].shape[0]
        ent["grain_count"] = _grain_counts(ent["grain"], n_g)[0]
        ent["grain_lo"], ent["grain_hi"] = _grain_boxes(ent["pos"], ent["grain"], n_g)
    return ent, hkls, F2


@partial(jax.jit, static_argnames=("n_pad", "has_density"))
def _expand_volume(labels: jax.Array, dims: jax.Array, origin: jax.Array, step: jax.Array, n_empty: jax.Array,
                   n: jax.Array, pad_grain: jax.Array, density: jax.Array, n_pad: int, has_density: bool) -> tuple:  # fmt: skip
    """List a flat label volume's voxels on the device, sorted by grain (stably), padded to n_pad.

    ``labels`` is the volume's labels in C order, padded with -1 (empty) to a size from _bucket; ``dims`` its [3]
    shape, ``n_empty`` the empty voxels (padding included) and ``n`` the labelled ones, as data: one compile per pair
    of sizes, not per volume. Returns pos [n_pad, 3], grain [n_pad] (padding: pad_grain) and density [n_pad]
    (padding: 0).
    """
    iota = jnp.arange(labels.shape[0], dtype=jnp.int32)
    lab, idx = jax.lax.sort((labels, iota), num_keys=1, is_stable=True)  # empty (-1) first
    lab = jax.lax.dynamic_slice(jnp.concatenate([lab, jnp.full(n_pad, -1, lab.dtype)]), (n_empty,), (n_pad,))
    idx = jax.lax.dynamic_slice(jnp.concatenate([idx, jnp.zeros(n_pad, idx.dtype)]), (n_empty,), (n_pad,))
    real = jnp.arange(n_pad) < n
    ijk = jnp.stack([idx // (dims[1] * dims[2]), (idx // dims[2]) % dims[1], idx % dims[2]], 1)
    pos = jnp.where(real[:, None], origin + ijk.astype(origin.dtype) * step, 0.0)
    dens = density[idx] if has_density else jnp.ones(n_pad, origin.dtype)
    return pos, jnp.where(real, lab, pad_grain), jnp.where(real, dens, 0.0)


def _volume_to_device(entries: dict, hkls: ArrayLike, F2: ArrayLike) -> tuple[dict, jax.Array, jax.Array]:
    """:func:`to_device` for a grain map's volume (:func:`grain_entries`): its voxels listed on the device."""
    labels = np.asarray(entries["labels"], np.int32)
    flat = labels.ravel()
    n_total, n = flat.size, int(np.count_nonzero(flat >= 0))
    nb, n_pad = _bucket(n_total), _bucket(n)
    grain_ubi = np.asarray(entries["grain_ubi"], float)
    n_g = len(grain_ubi)
    grain_ubi = np.concatenate([grain_ubi, np.full((_bucket(n_g + 1) - n_g, 3, 3), np.nan)])  # padding grains
    ubi = jnp.asarray(grain_ubi)
    dtype = ubi.dtype
    d = np.asarray(entries.get("density", 1.0), float)  # a volume, or one value for every voxel
    has_density = d.ndim > 0
    density = jnp.zeros(1, dtype)
    if has_density:
        density = jnp.asarray(np.concatenate([d.ravel(), np.zeros(nb - n_total)]), dtype=dtype)
    pos, grain, dens = _expand_volume(
        jnp.asarray(np.concatenate([flat, np.full(nb - n_total, -1, np.int32)])), jnp.asarray(labels.shape, jnp.int32),
        jnp.asarray(entries["origin"], dtype), jnp.asarray(entries["step"], dtype), jnp.int32(nb - n), jnp.int32(n),
        jnp.int32(n_g), density, n_pad, has_density,
    )  # fmt: skip
    out: dict = {"grain_ubi": ubi, "grain": grain, "pos": pos, "density": dens if has_density else dens * float(d)}
    hkls, F2 = _pad_hkls(hkls, F2, entries, out)
    if "extinction" in out:
        x, X, gaussian = out["extinction"]
        out["extinction"] = (jnp.asarray(x, dtype=dtype), jnp.asarray(X, dtype=dtype), jnp.asarray(bool(gaussian)))
    return _grain_stats(out, jnp.asarray(hkls, dtype=dtype), jnp.asarray(F2, dtype=dtype))


def _bucket(n: int) -> int:
    """Return the smallest size m x 2^k (m from 9 to 16) at least n: 8 sizes per octave, at most 1/8 padding."""
    if n <= 16:
        return max(int(n), 1)
    step = 1 << ((int(n) - 1).bit_length() - 4)
    return -(-int(n) // step) * step


def _phase_jax(entries: dict, hkls: ArrayLike, F2: ArrayLike) -> tuple[dict, jax.Array, jax.Array]:
    """One phase's entries, hkls and ``|F|^2`` as JAX arrays, in the dtype of the entries' UBIs (see :func:`_as_jax`).

    A grain map's volume (:func:`grain_entries`) is listed voxel by voxel on the host (:func:`grain_voxels`): give
    it to :func:`to_device` instead to list it on the device, once.
    """
    if "labels" in entries:
        entries = {**grain_voxels(entries), **{k: v for k, v in entries.items() if k == "extinction"}}
    if ("ubi" in entries) == ("grain" in entries) or ("grain" in entries) != ("grain_ubi" in entries):
        msg = 'give entries either "ubi" (one per entry) or "grain" and "grain_ubi" (one per grain), see render_row'
        raise ValueError(msg)
    if "grain" in entries:
        ubi = jnp.asarray(entries["grain_ubi"])
        out: dict = {"grain_ubi": ubi, "grain": jnp.asarray(entries["grain"], dtype=jnp.int32)}
    else:
        ubi = jnp.asarray(entries["ubi"])
        out: dict = {"ubi": ubi}
    dtype = ubi.dtype
    out["pos"] = jnp.asarray(entries["pos"], dtype=dtype)
    out["density"] = jnp.asarray(entries["density"], dtype=dtype)
    if "sig_rot" in entries:  # only when given, so renders without it compile and cost the same as before
        sig = jnp.asarray(entries["sig_rot"], dtype=dtype)  # sd [N] (or a scalar), or covariance [N, 3, 3] (or [3, 3])
        out["sig_rot"] = jnp.broadcast_to(sig, out["pos"].shape[:1] + ((3, 3) if sig.ndim >= 2 else ()))
    if "optical_depth" in entries:  # likewise: absorption only when asked for (add_absorption)
        out["optical_depth"] = jnp.asarray(entries["optical_depth"], dtype=jnp.float32)
    if "extinction" in entries:  # likewise, per reflection of the phase
        x, X, gaussian = entries["extinction"]
        out["extinction"] = (jnp.asarray(x, dtype=dtype), jnp.asarray(X, dtype=dtype), jnp.asarray(bool(gaussian)))
    for k in ("grain_count", "grain_lo", "grain_hi"):  # per grain, from to_device
        if k in entries:
            out[k] = jnp.asarray(entries[k])
    return out, jnp.asarray(hkls, dtype=dtype), jnp.asarray(F2, dtype=dtype)


def row_peaks(
    entries: dict, hkls: jax.Array, geom: dict, row: dict, det_shape: tuple[int, int], window: tuple[int, int, int],
    max_frames: int | None = None, mesh: Mesh | None = None, select_chunk: int = 2**20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:  # fmt: skip
    """Return the peaks of one phase that can reach a dty row, and the window size each gets, as :func:`render_row`.

    Parameters
    ----------
    entries, hkls, geom, row
        As :func:`render_row` (JAX arrays, in the entries' dtype)
    det_shape, window, max_frames, mesh, select_chunk
        See :func:`render_row`

    Returns
    -------
    entry, hkl, branch: np.ndarray
        [P] int32 indices of the peaks: map entry, row of ``hkls``, and 0 / 1 for etasign +1 / -1
    peak_class: np.ndarray
        [P] index into classes of each peak's window
    classes: list
        Frames per window, smallest first (window[0], 2 window[0] + 1, ... up to max_frames)
    """
    mesh = anri.utils.mesh() if mesh is None else mesh
    nd = mesh.size
    pos = entries["pos"]
    n_entries, n_hkls = pos.shape[0], hkls.shape[0]
    classes = _window_classes(window, max_frames)
    margin = _select_margin((classes[-1],) + tuple(window[1:]), row, geom, pos.dtype)
    if "grain" in entries:
        e, h, b = _select_grains(entries, hkls, geom, row, margin, det_shape, mesh, select_chunk)[:3]
    else:
        ubi = entries["ubi"]
        # no larger than the map, to a power of 2: still one size (one compile) for every row of a map, and a small
        # map is not padded to select_chunk pairs
        ce = max(nd, min(select_chunk // n_hkls, 1 << (n_entries - 1).bit_length()) // nd * nd)
        found = []
        for start in range(0, n_entries, ce):
            stop = min(start + ce, n_entries)
            idx = np.arange(start, start + ce) % n_entries  # padding repeats real entries, then is discarded
            mask = _select_sharded(ubi[idx], pos[idx], hkls, geom, row, margin, det_shape, mesh)
            e, h, b = np.nonzero(np.asarray(mask)[: stop - start])
            found.append((e + start, h, b))
        e = np.concatenate([f[0] for f in found]).astype(np.int32)
        h = np.concatenate([f[1] for f in found]).astype(np.int32)
        b = np.concatenate([f[2] for f in found]).astype(np.int32)
    return e, h, b, _peak_classes(entries, hkls, e, h, b, geom, row, classes), classes


def _window_classes(window: tuple[int, int, int], max_frames: int | None) -> list:
    """Frames per window, smallest first: window[0], 2 window[0] + 1, ... up to max_frames (see render_row)."""
    classes = [window[0]]
    if max_frames is not None:
        while 2 * classes[-1] + 1 <= max_frames:
            classes.append(2 * classes[-1] + 1)
    return classes


def _peak_classes(
    entries: dict, hkls: jax.Array, e: np.ndarray, h: np.ndarray, b: np.ndarray, geom: dict, row: dict, classes: list
) -> np.ndarray:
    """[P] index into classes of each peak's window: the fewest frames that hold +-3.5 sigma of it in omega."""
    n_peaks = e.size
    peak_class = np.zeros(n_peaks, np.int32)
    if len(classes) > 1 and n_peaks > 0:
        ostep = float(np.median(np.diff(np.asarray(row["omega_edges"]))))
        chunk = 2**16  # fixed size: one compile
        pad = -n_peaks % chunk
        ehb = [jnp.asarray(np.pad(x, (0, pad))) for x in (e, h, b)]
        sig_frames = (
            np.concatenate(
                [
                    np.asarray(_omega_sigma(entries, hkls, *(x[i : i + chunk] for x in ehb), geom, row))
                    for i in range(0, n_peaks + pad, chunk)
                ]
            )[:n_peaks]
            / ostep
        )
        needed = 2 * np.ceil(3.5 * sig_frames + 0.5) + 1
        peak_class = np.minimum(np.searchsorted(np.asarray(classes), needed), len(classes) - 1).astype(np.int32)
    return peak_class


# Voxel peaks per device per call of _splat_add: a fixed size, so the number of voxels never compiles a new shape.
# Spots per device per call of _splat_kernels: on GPUs always 4096, one shape per window class; on CPUs the smallest
# of 64, 256, 1024 and 4096 that holds a window class's spots, as padding costs there. A call's kernels are ~ 4 x wo
# x ws x wf bytes a spot (25 MB at 4096 x 31 x 7 x 7): a box beam's ~1e5 spots a call take tens of calls, not
# thousands, each with its own transfers to the host, while on CPUs a DCT map's tens of spots a call are not padded
# to thousands
_SPLAT_CHUNK = 2**15
# Voxel peaks per step of _splat_add's loop on GPUs, where each step costs ~0.1 ms to launch whatever its size (at 2^15,
# 270k steps took 35 s of a 1 um DCT scan): with every frame's weight (x wo frames: ~20 bytes a voxel peak and frame),
# and on the factored path (one frame)
_SPLAT_CHUNK_GPU = 2**17
_SPLAT_CHUNK_GPU_FLAT = 2**20
# Sparse pixels a splat render on one GPU holds before merging them there (bytes: frame, pixel and value, 12 a pixel)
_DEVICE_MERGE_BYTES = 2**31
_SPLAT_SPOTS = (2**6, 2**8, 2**10, 2**12)


def _flat_spot(ent: dict, e: jax.Array, om_fr: jax.Array, fclip: jax.Array, g: dict, r: dict) -> jax.Array:
    """Whether entry e's grain stays in the beam's flat top over a spot's window frames.

    If it does, the spot's voxels can be added factored (:func:`_splat_add`): every voxel has the reference voxel's
    frame weights. The beam's weight is
    log-concave in the lab position, so if it is at its central value at the grain box's 8 corners in every frame, it
    is throughout the box. False without boxes (not from :func:`to_device`) or with absorption (per voxel).
    """
    if "grain_lo" not in ent or "optical_depth" in ent:
        return jnp.zeros((), bool)
    corners = np.array(list(np.ndindex(2, 2, 2)), bool)
    gi = ent["grain"][e]
    pts = jnp.where(corners, ent["grain_hi"][gi], ent["grain_lo"][gi])  # [8, 3]
    w = jax.vmap(lambda p: _frame_weights(p, om_fr, fclip, r, g))(pts)  # [8, wo]
    w_centre = _frame_weights(jnp.zeros(3, pts.dtype), om_fr, fclip, r, g)  # on the beam's centre line: its maximum
    return jnp.all(w >= w_centre * (1.0 - 1e-6))


@partial(jax.jit, static_argnames=("window", "det_shape", "mesh"))
def _splat_kernels(
    spot_entry: jax.Array, spot_hkl: jax.Array, spot_branch: jax.Array, spot_origin: jax.Array, entries: dict,
    hkls: jax.Array, F2: jax.Array, geom: dict, row: dict, window: tuple[int, int, int], det_shape: tuple[int, int],
    mesh: Mesh,
) -> tuple:  # fmt: skip
    """Each spot's kernel: one peak's window cells, for a point at its tile's cell (0, 0), times ``|F|^2`` and Lorentz x pol.

    A peak's omega and covariance are the same for every voxel of a grain (to ~ voxel offset / detector distance), so
    one peak, the spot's reference voxel's, stands for all.

    Parameters
    ----------
    spot_entry, spot_hkl, spot_branch
        [nd S] each spot's reference peak: an entry of the grain, hkl and branch
    spot_origin
        [nd S, 2] int pixel (slow, fast) of each spot's tile cell (0, 0)
    window
        Kernel window (frames, slow, fast), static

    Returns
    -------
    tuple
        kernel [nd S, wo, ws, wf]; each window frame's sorted frame (fclip) and mean omega (om_fr), and first slow and
        fast pixel of the kernel at cell (0, 0) (i0, j0), [nd S, wo] each; which window frames are in the scan
        [nd S, wo]; captured and in_range [nd S], as render_peaks gives them; the light beyond each face of the
        kernel's window and its decay [nd S, 6] (:func:`_faces`); whether the spot can be added factored [nd S]
        (:func:`_flat_spot`); the Jacobian [nd S, 2, 3] of the spot's detector centroid (slow, fast) in the voxel's
        position and its value at the origin [nd S, 2], for :func:`_splat_add`
    """
    wo = window[0]
    nfr = row["omega_sorted"].shape[0]

    def local(se: jax.Array, sh: jax.Array, sb: jax.Array, so: jax.Array, ent: dict, hk: jax.Array, f2: jax.Array,
              g: dict, r: dict) -> tuple:  # fmt: skip
        def one(e: jax.Array, h: jax.Array, br: jax.Array, o: jax.Array) -> tuple:
            ubi, hkl, etasign = _entry_ubi(ent, e), hk[h], 1.0 - 2.0 * br
            sig = ent["sig_rot"][e] if "sig_rot" in ent else None
            pc = ent["pos_cov"][e] if "pos_cov" in ent else None
            mu_det, shape, valid = _peak_shape(ubi, ent["pos"][e], hkl, etasign, sig, r, g, pc)
            mu = jnp.stack([o[0].astype(mu_det.dtype), o[1].astype(mu_det.dtype), mu_det[2]])
            frac, _, fclip, _, _, om_fr, in_range, (jo, i0, j0), (f_o, f_fr, decay) = _sensor_cells(
                mu_det, mu, shape, None, r, window, det_shape, g
            )
            frames = jo + jnp.arange(wo)
            real = (frames >= 0) & (frames < nfr)
            captured = jnp.sum(jnp.where(real[:, None, None], frac, 0.0))
            kernel = jnp.where(real[:, None, None] & valid, frac * f2[h] * _peak_factors(ubi, hkl, etasign, g), 0.0)
            face = jnp.concatenate([f_o, jnp.sum(f_fr, 0)])

            # the spot's centroid is affine in the voxel's position (see _spot_bounds): its value at the origin and its
            # (exact) Jacobian, for _splat_add, rather than the Ewald solution and the ray for every voxel
            def cen2(p: jax.Array) -> jax.Array:
                return _centroid(ubi, p, hkl, etasign, g["wavelength"], 0.0, 0.0, r["dty_mid"], g)[0][:2]

            zero = jnp.zeros(3, ent["pos"].dtype)
            jac, c0 = jax.jacfwd(cen2)(zero), cen2(zero)
            flat = _flat_spot(ent, e, om_fr, fclip, g, r)
            return kernel, fclip, om_fr, i0, j0, real, captured, in_range, face, decay, flat, jac, c0

        return jax.vmap(one)(se, sh, sb, so)

    specs = (P("d"),) * 4 + (P(),) * 5
    return shard_map(local, mesh=mesh, in_specs=specs, out_specs=(P("d"),) * 13)(
        spot_entry, spot_hkl, spot_branch, spot_origin, entries, hkls, F2, geom, row
    )


@partial(jax.jit, static_argnames=("shape", "dtype", "mesh"))
def _splat_tiles(shape: tuple, dtype: Any, mesh: Mesh) -> jax.Array:  # noqa: ANN401
    """Zeroed tiles [nd S, wo, tile, tile], split across the devices of ``mesh``."""
    return jax.lax.with_sharding_constraint(jnp.zeros(shape, dtype), jax.sharding.NamedSharding(mesh, P("d")))


@partial(jax.jit, static_argnames=("use_perm", "flat", "mesh"), donate_argnums=(0,))
def _splat_add(
    tiles: jax.Array, spot_hkl: jax.Array, spot_branch: jax.Array, spot_origin: jax.Array, fclip: jax.Array,
    om_fr: jax.Array, jac: jax.Array, c0: jax.Array, start: jax.Array, count: jax.Array, live: jax.Array,
    perm: jax.Array, entries: dict, hkls: jax.Array, geom: dict, row: dict, use_perm: bool, flat: bool, mesh: Mesh,
) -> jax.Array:  # fmt: skip
    """Add every voxel peak of the live spots onto their tiles: each voxel's weight per frame, on the 4 pixels around it.

    Bilinear sharing keeps each voxel's intensity and centroid. Per spot [nd x S]: its grain's slice of the entries
    sorted by grain (``start``, ``count``; through ``perm`` [N] if ``use_perm``) and whether it is added (``live``).
    Each device numbers its live spots' voxel peaks 0, 1, ... (a cumulative sum of the counts, so at most 2^31 - 1:
    the caller splits larger batches) and works through them a chunk at a time in one loop on the device (_SPLAT_CHUNK;
    on GPUs _SPLAT_CHUNK_GPU, or _SPLAT_CHUNK_GPU_FLAT on the factored path), so no voxel peak is ever listed on the
    host. With ``flat`` (static; the caller's promise that :func:`_splat_kernels` found every live spot flat), the
    factored path, else every voxel's weight per frame: each compiled program holds one of the two loops. The other
    per-spot inputs, among them each spot's affine centroid (``jac``, ``c0``: a voxel at p lands at jac p + c0), are
    as from :func:`_splat_kernels`.
    """

    def local(t: jax.Array, sh: jax.Array, sb: jax.Array, so: jax.Array, fc: jax.Array, om: jax.Array,
              jac: jax.Array, c0: jax.Array, st: jax.Array, cn: jax.Array, lv: jax.Array, pm: jax.Array, ent: dict,
              hk: jax.Array, g: dict, r: dict) -> jax.Array:  # fmt: skip
        n = jnp.where(lv, cn, 0)
        cum = jnp.cumsum(n)  # voxel peaks up to and including each spot
        total = cum[-1]
        ref = pm[st] if use_perm else st  # each spot's grain's first entry

        def one(e: jax.Array, k: jax.Array) -> tuple:
            # where the voxel's peak lands, and its weight in each frame of its spot's window
            ubi, hkl, etasign, pos = _entry_ubi(ent, e), hk[sh[k]], 1.0 - 2.0 * sb[k], ent["pos"][e]
            cen = jac[k] @ pos + c0[k]
            w = ent["density"][e] * _frame_weights(pos, om[k], fc[k], r, g)
            if "optical_depth" in ent:
                w = w * _transmission(ent["optical_depth"][e], ubi, hkl, etasign, om[k], g)
            u = cen[:2] - so[k].astype(cen.dtype)
            u0 = jnp.floor(u)
            return w, u0.astype(jnp.int32), u - u0

        gpu = mesh.devices.flat[0].platform != "cpu"
        chunk_full = _SPLAT_CHUNK_GPU if gpu else _SPLAT_CHUNK
        chunk_flat = _SPLAT_CHUNK_GPU_FLAT if gpu else _SPLAT_CHUNK

        def items(i: jax.Array, chunk: int) -> tuple:
            """Voxel peaks i * chunk, ...: their spots, entries, and which are real."""
            idx = i * chunk + jnp.arange(chunk, dtype=cum.dtype)
            ok = idx < total
            k = jnp.minimum(jnp.searchsorted(cum, idx, side="right"), cum.shape[0] - 1)  # each voxel peak's spot
            e = jnp.where(ok, st[k] + idx - (cum[k] - n[k]), 0)  # its entry
            return k, (pm[e] if use_perm else e), ok

        def body(i: jax.Array, t: jax.Array) -> jax.Array:
            k, e, ok = items(i, chunk_full)
            w, u0, d = jax.vmap(one)(e, k)
            w = jnp.where(ok[:, None], w, 0.0)  # [chunk, wo]
            fr = jnp.arange(w.shape[1])[None, :]
            for a in (0, 1):
                for c in (0, 1):
                    share = (d[:, 0] if a else 1.0 - d[:, 0]) * (d[:, 1] if c else 1.0 - d[:, 1])
                    t = t.at[k[:, None], fr, (u0[:, 0] + a)[:, None], (u0[:, 1] + c)[:, None]].add(
                        w * share[:, None], mode="drop"
                    )
            return t

        if not flat:
            return jax.lax.fori_loop(0, (total + chunk_full - 1) // chunk_full, body, t)

        # Every live spot's grain stays in the beam's flat top over its window (_flat_spot): every voxel has the
        # reference voxel's frame weights, so each voxel adds its density once, on a single frame, and the frames are
        # its weights times that (4 adds a voxel instead of 4 per frame)
        w_ref = jax.vmap(lambda e, o, f: _frame_weights(ent["pos"][e], o, f, r, g))(ref, om, fc)  # [S, wo]

        def body_flat(i: jax.Array, t2: jax.Array) -> jax.Array:
            k, e, ok = items(i, chunk_flat)
            cen = jax.vmap(lambda e_, k_: jac[k_] @ ent["pos"][e_] + c0[k_])(e, k)
            u = cen - so[k].astype(cen.dtype)
            u0 = jnp.floor(u)
            d = u - u0
            u0 = u0.astype(jnp.int32)
            w = jnp.where(ok, ent["density"][e], 0.0)
            for a in (0, 1):
                for c in (0, 1):
                    share = (d[:, 0] if a else 1.0 - d[:, 0]) * (d[:, 1] if c else 1.0 - d[:, 1])
                    t2 = t2.at[k, u0[:, 0] + a, u0[:, 1] + c].add(w * share, mode="drop")
            return t2

        n_flat = (total + chunk_flat - 1) // chunk_flat
        t2 = jax.lax.fori_loop(0, n_flat, body_flat, jnp.zeros_like(t[:, 0]))  # from t: varying over devices
        return t + t2[:, None] * w_ref[:, :, None, None].astype(t.dtype)

    specs = (P("d"),) * 11 + (P(),) * 5
    return shard_map(local, mesh=mesh, in_specs=specs, out_specs=P("d"))(
        tiles, spot_hkl, spot_branch, spot_origin, fclip, om_fr, jac, c0, start, count, live, perm, entries, hkls,
        geom, row,
    )


@partial(jax.jit, static_argnames=("det_shape", "mesh", "compact"))
def _splat_out(
    tiles: jax.Array, kernel: jax.Array, i0: jax.Array, j0: jax.Array, fclip: jax.Array, real: jax.Array,
    spot_live: jax.Array, row: dict, det_shape: tuple[int, int], mesh: Mesh, compact: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:  # fmt: skip
    """Convolve every frame of every tile with its spot's kernel, and return the sparse pixels, as _render_sharded does.

    A full convolution (correlation with the kernel flipped): a voxel at tile cell (u, v) puts the kernel's cell
    (a, b) of frame k at pixel (i0[k] + u + a, j0[k] + v + b). The pixels are merged (:func:`_merge`, GPUs) or only
    compacted (:func:`_compact`, CPUs, or ``compact``: merged later, once, by :func:`_merge_device`).
    """
    reduce = _compact if compact or mesh.devices.flat[0].platform == "cpu" else _merge
    ns, nf = det_shape

    def local(t: jax.Array, kern: jax.Array, i0: jax.Array, j0: jax.Array, fc: jax.Array, re: jax.Array,
              sl: jax.Array, r: dict) -> tuple:  # fmt: skip
        n_spots, wo, tile, _ = t.shape
        ws, wf = kern.shape[2:]
        out = jax.lax.conv_general_dilated(
            t.reshape(1, n_spots * wo, tile, tile),
            kern[:, :, ::-1, ::-1].reshape(n_spots * wo, 1, ws, wf),
            (1, 1),
            ((ws - 1, ws - 1), (wf - 1, wf - 1)),
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
            feature_group_count=n_spots * wo,
        ).reshape(n_spots, wo, tile + ws - 1, tile + wf - 1)
        rows = i0[:, :, None] + jnp.arange(tile + ws - 1)  # [S, wo, H]
        cols = j0[:, :, None] + jnp.arange(tile + wf - 1)  # [S, wo, W]
        inside = (
            (re & sl[:, None])[:, :, None, None]
            & ((rows >= 0) & (rows < ns))[:, :, :, None]
            & ((cols >= 0) & (cols < nf))[:, :, None, :]
        )
        frame = jnp.where(inside, r["order"][fc][:, :, None, None], -1)
        pixel = jnp.where(inside, rows[:, :, :, None] * nf + cols[:, :, None, :], 0)
        frame, pixel, value, count = reduce(frame, pixel, jnp.where(inside, out, 0.0))
        return frame, pixel, value, count[None]

    specs = (P("d"),) * 7 + (P(),)
    return shard_map(local, mesh=mesh, in_specs=specs, out_specs=(P("d"),) * 4)(
        tiles, kernel, i0, j0, fclip, real, spot_live, row
    )


def _at_least(frame: np.ndarray, pixel: np.ndarray, value: np.ndarray, min_value: float) -> tuple:
    """Return the sparse pixels whose value is at least min_value."""
    keep = value >= min_value
    return frame[keep], pixel[keep], value[keep]


def _check_splat(entries: dict) -> None:
    """Raise unless the entries (as JAX arrays) can be rendered with splat: a grain map, one sig_rot per grain."""
    if "grain" not in entries:
        msg = 'splat needs a grain map: entries with "grain" and "grain_ubi" (grain_entries)'
        raise ValueError(msg)
    n_grains = entries["grain_ubi"].shape[0]
    sig = entries.get("sig_rot")
    cols = [] if sig is None else sig.reshape(sig.shape[0], -1).T  # sd [N] or covariance [N, 3, 3]: each element
    if any(bool(_varies_in_grain(c, entries["grain"], n_grains)) for c in cols):
        msg = "splat shares one kernel per spot: sig_rot must be the same for every voxel of a grain"
        raise ValueError(msg)


@partial(jax.jit, static_argnames=("n_grains",))
def _varies_in_grain(x: jax.Array, grain: jax.Array, n_grains: int) -> jax.Array:
    """Whether x [N] differs between two entries of one grain (on the device: the host's np.minimum.at is slow)."""
    lo = jnp.full(n_grains, jnp.inf, x.dtype).at[grain].min(x)
    hi = jnp.full(n_grains, -jnp.inf, x.dtype).at[grain].max(x)
    return jnp.any(hi > lo)


def _shard_pixels(frame: jax.Array, pixel: jax.Array, value: jax.Array, count: jax.Array, per_shard: int) -> tuple:
    """Return the sparse pixels each device kept, on the host (see :func:`_valid_from_shards`)."""
    counts = np.asarray(count)
    return tuple(_valid_from_shards(x, counts, per_shard) for x in (frame, pixel, value))


def _render_windows(
    sel: np.ndarray, window: tuple[int, int, int], peaks: tuple, entries: dict, hkls: jax.Array, F2: jax.Array,
    geom: dict, row: dict, det_shape: tuple[int, int], mesh: Mesh, batch: int, stats: dict,
) -> list:  # fmt: skip
    """Render the peaks sel (indices into peaks, (entry, hkl, branch)), each integrated over its own window.

    In fixed-size batches split over the devices. Small problems use smaller batches: 1024 peaks per device times a
    power of 4, so a scan compiles few shapes. Each compile takes seconds, and XLA:GPU takes up to a minute for very
    small batches. Padding peaks are marked not live. Fills stats "captured", "in_range", "face_light" and "face_decay"
    at sel, and returns each batch's sparse pixels.
    """
    nd = mesh.size
    per_device = _MIN_BATCH
    while per_device < -(-sel.size // nd):
        per_device *= 4
    per_device = min(max(batch // nd, 1), per_device)
    size = per_device * nd
    parts = []
    for start in range(0, sel.size, size):
        these = sel[start : start + size]
        idx = [np.pad(x[these], (0, size - these.size)) for x in peaks]
        live = np.arange(size) < these.size
        fr, px, val, count, cap, inr, face, decay = _render_sharded(
            *idx, live, entries, hkls, F2, geom, row, window, det_shape, mesh
        )
        parts.append(_shard_pixels(fr, px, val, count, per_device * window[0] * window[1] * window[2]))
        stats["captured"][these] = np.asarray(cap)[: these.size]
        stats["in_range"][these] = np.asarray(inr)[: these.size]
        stats["face_light"][these] = np.asarray(face)[: these.size]
        stats["face_decay"][these] = np.asarray(decay)[: these.size]
    return parts


def _render_spots(
    sel: np.ndarray, window: tuple[int, int, int], cells_per_peak: int, spots: dict, sink: Callable, compact: bool,
    entries: dict, hkls: jax.Array, F2: jax.Array, geom: dict, row: dict, det_shape: tuple[int, int], mesh: Mesh,
    batch: int, stats: dict,
) -> None:  # fmt: skip
    """Render the spots sel (indices into spots, from :func:`_splat_spots`) whole, as render_row's splat, one window.

    First every spot's kernel and per-frame values, at its reference voxel, up to _SPLAT_SPOTS[-1] per device at a
    time (on the host: they are small). Then, for each tile size, nd x S spots at a time, S a power of 4 whose window
    cells are at most about as many as ``batch`` peaks of ``cells_per_peak`` cells would use without splat, the last
    batch padded (on GPUs the largest such S, so that a scan compiles each (window, tile) once; on CPUs the smallest
    that holds the spots): their tiles (:func:`_splat_tiles`), every voxel peak of their grains added onto them on the
    device (:func:`_splat_add`, once per 2^30 voxel peaks per device), then the convolution (:func:`_splat_out`).
    Fills stats "captured", "in_range", "face_light" and "face_decay" at sel (each spot's kernel's), and gives each
    batch's sparse pixels, on the device, to sink(frame, pixel, value, count, per_shard): merged, or with ``compact``
    only compacted (the sink merges them).
    """
    nd = mesh.size
    h, b, origin, tile, ref = (spots[k] for k in ("hkl", "branch", "origin", "tile", "ref"))
    use_perm = spots["perm"] is not None
    perm = jnp.asarray(spots["perm"]) if use_perm else jnp.zeros(1, jnp.int32)
    wo, ws, wf = window
    kern = [[] for _ in range(13)]
    # GPUs: always the largest size, one shape per window class (a class with few spots in one call and many in the
    # next would compile again, for 10-30 s). CPUs: the smallest that holds the spots, padding costs there
    cpu = mesh.devices.flat[0].platform == "cpu"
    size = nd * next((s for s in _SPLAT_SPOTS if nd * s >= sel.size or not cpu), _SPLAT_SPOTS[-1])
    for a in range(0, sel.size, size):
        these = np.resize(sel[a : a + size], size)  # padding repeats spots, then is discarded
        out = _splat_kernels(ref[these], h[these], b[these], origin[these], entries, hkls, F2, geom, row, window,
                             det_shape, mesh)  # fmt: skip
        for x, y in zip(kern, out):
            x.append(np.asarray(y)[: min(size, sel.size - a)])
    kern = [np.concatenate(x) for x in kern]
    place = np.zeros(h.size, int)
    place[sel] = np.arange(sel.size)  # each spot's row in kern
    for t in np.unique(tile[sel]).tolist():
        sel_t = sel[tile[sel] == t]
        cells = wo * (t + ws - 1) * (t + wf - 1)
        fit = max(1, (batch // nd) * cells_per_peak // cells)  # spots per device the memory allows
        # GPUs: always that many, one shape per (window, tile) whatever the number of spots (padded tiles cost little,
        # a new shape seconds of compiling). CPUs: the smallest power of 4 that holds the spots, as convolving padded
        # tiles costs there (a DCT map's few large tiles: 1.6x slower padded)
        need = -(-sel_t.size // nd) if mesh.devices.flat[0].platform == "cpu" else fit
        per_device = 1
        while per_device < need and 4 * per_device <= fit:
            per_device *= 4
        per_shard = per_device * cells
        for start in range(0, sel_t.size, per_device * nd):
            chunk = sel_t[start : start + per_device * nd]
            spot = np.pad(chunk, (0, per_device * nd - chunk.size))  # padding repeats spot 0, not live
            spot_live = np.arange(spot.size) < chunk.size
            kernel, fclip, om_fr, i0, j0, real, cap, inr, face, decay, flat, jac, c0 = (x[place[spot]] for x in kern)
            flat = bool(np.all(flat | ~spot_live))  # the factored path's program, if every live spot allows it
            tiles = _splat_tiles((spot.size, wo, t, t), kernel.dtype, mesh)
            # the voxel peaks, numbered per device on the device: in groups of at most 2^30 per device (int32)
            n_c = np.where(spot_live, spots["count"][spot], 0).reshape(nd, per_device)
            group = ((np.cumsum(n_c, 1) - n_c) >> 30).ravel()
            for gr in range(int(group.max()) + 1):
                tiles = _splat_add(tiles, h[spot], b[spot], origin[spot], fclip, om_fr, jac, c0,
                                   spots["start"][spot].astype(np.int32), spots["count"][spot].astype(np.int32),
                                   spot_live & (group == gr), perm, entries, hkls, geom, row, use_perm, flat,
                                   mesh)  # fmt: skip
            sink(*_splat_out(tiles, kernel, i0, j0, fclip, real, spot_live, row, det_shape, mesh, compact), per_shard)
            for k, v in (("captured", cap), ("in_range", inr), ("face_light", face), ("face_decay", decay)):
                stats[k][chunk] = v[: chunk.size]


def render_row(
    entries: dict,
    hkls: np.ndarray,
    F2: np.ndarray,
    geom: dict,
    row: dict,
    det_shape: tuple[int, int],
    window: tuple[int, int, int] = (3, 7, 7),
    batch: int = 2**16,
    select_chunk: int = 2**20,
    min_value: float = 1e-3,
    mesh: Mesh | None = None,
    max_frames: int | None = None,
    splat: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Render all peaks of one phase that reach one dty row into sparse pixels.

    Work is split across the devices of ``mesh`` (default :func:`anri.utils.mesh`): all GPUs,
    or all XLA CPU devices set up by :func:`anri.utils.setup`.

    Parameters
    ----------
    entries
        Dict with "ubi" [N, 3, 3], "pos" [N, 3] (sample frame, same length units as dty)
        and "density" [N], for map entries of a single phase. A grain map (one orientation per grain, e.g. from DCT)
        gives "grain" [N] (int, each entry's grain) and "grain_ubi" [G, 3, 3] (each grain's UBI) instead of "ubi",
        see :func:`grain_entries`: the same pixels as with "ubi" = grain_ubi[grain], with the peaks that reach the row
        found per grain first. Optionally "sig_rot": each entry's intrinsic orientation spread over a small
        sample-frame rotation vector, either [N] (or a scalar), the standard deviation (radians) of each component,
        isotropic, or [N, 3, 3] (or [3, 3]), its covariance (radians^2), anisotropic. It widens the entry's peaks in omega and on the detector through the same
        linearised propagation as the beam's spreads, so it suits spreads up to a few degrees. Widen ``window``
        (pixels) for spreads that move spots by several pixels. Optionally "optical_depth" [N, n_phi]
        (:func:`add_absorption`): absorption along the incoming and diffracted paths, at each frame's omega.
        Optionally "extinction" ``(x [Nh], X [Nh], gaussian)``, per reflection of the phase, not per entry
        (:func:`anri.diffract.factors.extinction_parameters`, from the absolute ``|F|^2``): each peak's polarisation
        factor then becomes :func:`anri.diffract.factors.polarisation_extinction`.
    hkls, F2
        [Nh, 3] hkls of that phase and [Nh] their structure factors squared
    geom
        Dict with "wavelength", "k_in_lab" [3], "y0", "frame" (the scan's frame at that y0:
        :func:`anri.geom.instrument.gonio_frame`),
        "s_step_lab", "f_step_lab", "det_origin_lab" [3] (from :func:`anri.geom.detector.detector_basis_vectors_lab`),
        "sig_wavelength", "sig_ky", "sig_kz", "sig_beam", "sig_psf" (detector point spread, pixels), "voxel_size"
        and "pol_factor"; optionally "sig_omega", an extra spread of every peak in omega (degrees, default 0),
        "sensor", (attenuation coefficient, thickness) of a thick sensor in the lab's length units (e.g. 1 / um, um):
        each spot smeared outward by where its photons stop (:func:`_sensor_kernel`; the mean shift left to the
        calibration; SENSOR_SLICES renders of each window),
        "sensor_blur", with "sensor": a phosphor's light spread by depth, the sd (pixels) of light made at the
        incident face, linear in the distance to the output face (:eq:`det-blur`),
        "sig_psf_slow2", a core wider along the slow axis than the fast: sigma_s^2 - sigma_f^2 (pixels^2) added to
        every component's slow variance (:eq:`det-psf-slow`; default 0, a round core),
        "spatial", (dx, dy) [n_slow, n_fast] detector distortion maps (:func:`anri.io.imaged11.read_spatial`): the
        peaks are rendered on the raw pixels, each through the local inverse of the distortion (:func:`_undistort`),
        as a measured detector records them, and
        "psf_mix", ((fraction, sd), ...): a detector point spread that is a mixture of Gaussians (fractions summing
        to 1, sd in pixels), in place of "sig_psf". Rendering is linear in intensity, so each component is rendered
        with its own sd and its share of the intensity, and the pixels summed before ``min_value`` applies. E.g. a
        photon-counting CdTe detector: a sharp core and a wing of about a pixel from fluorescence, measured on
        isolated spots. Each extra component costs one more render
    row
        From :func:`make_row`
    det_shape
        (n_slow, n_fast)
    window
        (n_frames, n_slow, n_fast) window per peak, each odd
    batch
        Maximum number of peaks rendered at once, over all devices
    select_chunk
        Approximate number of (entry, hkl) pairs per call to :func:`select_peaks`
    min_value
        Pixels whose value, summed over every peak of the row, is below this are dropped. Each peak's own share of a
        pixel is never cut: many weak voxels can light one pixel well above it
    mesh
        Devices to use, default :func:`anri.utils.mesh`
    max_frames
        If set, peaks broad in omega get more frames: each peak's window has the fewest frames out of
        window[0], 2 window[0] + 1, ... (up to max_frames) that hold +-3.5 sigma of it in omega, and each size is
        rendered in its own batches. Default None: every peak gets window[0] frames.
    splat
        For a grain map only: render each spot, a (grain, hkl, branch), as a whole. Every voxel's peak in a spot has the
        same omega and, to ~ (voxel offset / detector distance), the same covariance, so the spot is each voxel's weight
        (density x beam x absorption, per frame) added bilinearly at its own (sc, fc) onto a tile of pixels, then
        convolved once with the window (frames, slow, fast) of one peak, taken at the spot's first voxel. Much cheaper
        per voxel than integrating each peak over its window. The bilinear sharing keeps each voxel's intensity and
        centroid, and widens it by at most 1/4 pixel^2 (less than a detector's point spread, usually); a voxel larger
        than a pixel is a point, as without splat (``sig_psf`` stands in for its footprint). sig_rot, if given, must
        be the same for every voxel of a grain. Spots are found per grain (omega) and bounded by their grain's box
        (detector), and every voxel of a spot's grain is added on the device: no voxel peak is listed on the host,
        so maps of ~1e9 voxels fit, and voxels outside the beam or off the detector are added for nothing (weight 0,
        pixels dropped). stats gains "n_spots", and its per-peak arrays ("captured", "in_range", "face_light",
        "face_decay", "window_frames") are per spot; "n_peaks" counts every voxel of every spot. Tiles are as large
        as the spot (a power of 2 in pixels): ``batch`` sets how many spots render at once through the window cells
        they hold, about as many as ``batch`` peaks without splat

    Returns
    -------
    frame, pixel, value: np.ndarray
        Sparse pixels sorted by (frame, pixel), with duplicates summed
    stats: dict
        "n_peaks" rendered; per peak, "captured" (the fraction of its Gaussian in its window, over the scan's frames;
        with "psf_mix", of its mixture)
        and "in_range" (the fraction of its omega profile within the scan's omega range: below 0.5 for the peaks
        selected beyond the ends of the scan); "window_frames" with max_frames. ``captured / in_range`` is the share
        of what the scan sees that the window holds. "face_light" [n_peaks, 6]: the fraction of the Gaussian (as
        captured) beyond each face of the window, in the order: the scan's frames below the window, above it; then,
        summed over the window's frames, the rows below each frame's row window, above it (every column), and,
        within the window's rows, the columns below, above. ``captured + face_light.sum(1) == in_range``. With
        "psf_mix" or "sensor", the components' sum by their shares. "face_decay" [n_peaks, 6]: per face, the largest
        ratio over the face's Gaussians of the light beyond the face moved one cell out to the light beyond it, so
        that the light beyond n more cells is at most face_light x face_decay^n (equal frame widths). With splat,
        both are each spot's kernel's
    """
    mesh = anri.utils.mesh() if mesh is None else mesh
    psf_mix = geom.get("psf_mix")
    if psf_mix is not None:
        psf_mix = [(float(f), float(sd)) for f, sd in psf_mix]
        if abs(sum(f for f, _ in psf_mix) - 1.0) > len(psf_mix) * np.finfo(float).eps:  # 1, to the sum's rounding
            msg = f'geom "psf_mix" fractions must sum to 1, not {sum(f for f, _ in psf_mix)}'
            raise ValueError(msg)
        geom = {k: v for k, v in geom.items() if k != "psf_mix"}
    entries, hkls_j, F2_j, geom, row_j = _as_jax(entries, hkls, F2, geom, row)
    dtype = entries["pos"].dtype
    _, ws, wf = window

    # 1. Which peaks can reach this row, and the window size of each (with splat, of each spot)
    if splat:  # spots only: (grain, hkl, branch), their grains' slices of the entries, tiles; no voxel peak listed
        _check_splat(entries)
        classes = _window_classes(window, max_frames)
        margin = _select_margin((classes[-1], ws, wf), row_j, geom, dtype)
        spots = _splat_spots(entries, hkls_j, geom, row_j, margin, det_shape)
        n_rows = spots["hkl"].size  # stats are per spot
        n_peaks = int(spots["count"].sum())
    else:
        e, h, b, cls, classes = row_peaks(entries, hkls_j, geom, row_j, det_shape, window, max_frames, mesh,
                                          select_chunk)  # fmt: skip
        n_rows = n_peaks = e.size
    stats = {"n_peaks": n_peaks, "captured": np.zeros(n_rows), "in_range": np.zeros(n_rows),
             "face_light": np.zeros((n_rows, 6)), "face_decay": np.zeros((n_rows, 6))}  # fmt: skip
    if splat:
        stats["n_spots"] = n_rows
    if n_rows == 0:
        empty = np.zeros(0, np.int32)
        return empty, empty, np.zeros(0), stats
    if splat:  # each spot's window class, from its reference voxel's peak
        cls = _peak_classes(entries, hkls_j, spots["ref"], spots["hkl"], spots["branch"], geom, row_j, classes)

    # 2. Render one window size at a time (and, with "psf_mix", one point-spread component at a time). Splat on one
    # GPU keeps the batches' pixels there and merges them there (held merged past _DEVICE_MERGE_BYTES); otherwise
    # each batch goes to the host
    parts = []
    on_device = splat and mesh.size == 1 and mesh.devices.flat[0].platform != "cpu"
    held: list = []
    cells = row_j["omega_sorted"].shape[0] * det_shape[0] * det_shape[1]
    npix = det_shape[0] * det_shape[1] if cells < 2**31 - 1 else 0  # the merge's one-key sort, when the keys fit

    def sink(frame: jax.Array, pixel: jax.Array, value: jax.Array, count: jax.Array, per_shard: int) -> None:
        if not on_device:
            parts.append(_shard_pixels(frame, pixel, value, count, per_shard))
            return
        held.append((frame, pixel, value, count))
        if sum(it[0].size for it in held) * 12 > _DEVICE_MERGE_BYTES:
            held[:] = [_merge_device(held, npix)]

    for frac, sd in psf_mix or [(1.0, None)]:
        ent_k, geom_k, stats_k = entries, geom, stats
        if psf_mix is not None:  # the same arrays and shapes: no new compile per component
            ent_k = {**entries, "density": entries["density"] * frac}
            geom_k = {**geom, "sig_psf": jnp.asarray(sd, dtype=jnp.asarray(geom["sig_psf"]).dtype)}
            stats_k = {**stats, **{k: np.zeros_like(stats[k]) for k in ("captured", "in_range", "face_light",
                                                                         "face_decay")}}  # fmt: skip
        args = (ent_k, hkls_j, F2_j, geom_k, row_j, det_shape, mesh, batch, stats_k)
        for k, wo_k in enumerate(classes):
            sel = np.flatnonzero(cls == k)
            if sel.size == 0:
                continue
            if splat:
                _render_spots(sel, (wo_k, ws, wf), window[0] * ws * wf, spots, sink, on_device, *args)
            else:
                parts += _render_windows(sel, (wo_k, ws, wf), (e, h, b), *args)
        if psf_mix is not None:  # a peak's captured fraction and face light: its components', by their shares of the
            stats["captured"] += frac * stats_k["captured"]  # intensity (one window: the point spread moves no origin)
            stats["face_light"] += frac * stats_k["face_light"]
            stats["face_decay"] = np.maximum(stats["face_decay"], stats_k["face_decay"])
            stats["in_range"] = stats_k["in_range"]

    # 3. Merge batches and devices: sort by (frame, pixel), sum duplicates, then drop the pixels below min_value
    if on_device and not held:
        frame, pixel, value = np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    elif on_device:
        f, p, v, n = _merge_device(held, npix)
        n = np.asarray([int(n)])
        frame, pixel, value = (_valid_from_shards(x, n, x.size) for x in (f, p, v))
    else:
        frame, pixel, value = (np.concatenate(x) for x in zip(*parts))
        frame, pixel, value = _merge_host(frame, pixel, value, det_shape[0] * det_shape[1])
    frame, pixel, value = _at_least(frame, pixel, value, min_value)
    if len(classes) > 1:
        frames = np.asarray(classes)[cls]
        stats["window_frames"] = frames
    return frame, pixel, value, stats


def add_absorption(
    phases: list, step: float, mu: ArrayLike | None = None, mu_map: ArrayLike | None = None, n_phi: int = 360,
    chunk: int = 2**18,
) -> list:  # fmt: skip
    """Give every map entry its optical depth to the sample's edge, so that :func:`render_row` models absorption.

    The sample is a slice of attenuation coefficients, the same above and below it (:mod:`anri.geom.paths`). It is
    built from the map itself (:func:`anri.geom.paths.attenuation_map`: every voxel holding entries is full, of its
    phases in proportion to their densities), one slice per layer of a 3D map; or given, e.g. from an absorption
    tomography, and then used for every layer. Diffracted rays leave the slice at an angle, so a 3D map's layers are
    each treated as a prism: paths through the layers above and below are not followed.

    Parameters
    ----------
    phases
        [(entries, hkls, F2), ...] one per phase, as :func:`render_phases` takes them
    step
        Voxel size of the map (and of mu_map), in the units of the entries' positions
    mu
        [n_phases] attenuation coefficient of each phase (1 / the units of step, as
        :func:`anri.crystal.structure.attenuation` gives it), to build the sample from the map
    mu_map
        [n, n] attenuation coefficients instead (1 / the units of step), reconstruction order, centred on the rotation
        axis (:func:`anri.geom.scan.recon_positions`)
    n_phi
        Directions in the slice: each entry gets n_phi float32 (1.4 kB for 360), so lower it for very large maps
    chunk
        Entries per call to :func:`anri.geom.paths.edge_distances` (a fixed size: one compile). Each call sums the
        whole slice along every direction, so fewer, larger calls are cheaper; a call holds [n_phi, chunk] float32

    Returns
    -------
    list
        The phases, each entries dict with "optical_depth" [N, n_phi] added
    """
    if (mu is None) == (mu_map is None):
        msg = "give mu (one per phase) or mu_map, not both"
        raise ValueError(msg)
    pos = [np.asarray(e["pos"], float) for e, _, _ in phases]
    allpos = np.concatenate(pos)
    z = allpos[:, 2] if allpos.shape[1] > 2 else np.zeros(len(allpos))
    layer = np.round(z / step).astype(int)
    if mu_map is None:
        mu = np.broadcast_to(np.asarray(mu, float), (len(phases),))
        mus = np.concatenate([np.full(len(p), m) for p, m in zip(pos, mu)])
        dens = np.concatenate([np.asarray(e["density"], float) for e, _, _ in phases])
        n = attenuation_map(allpos, mus, dens, step).shape[0]  # one grid for every layer: one compile
    depth = np.zeros((len(allpos), n_phi), np.float32)
    largest = int(np.max(np.unique(layer, return_counts=True)[1]))
    chunk = min(chunk, max(1024, 1 << (largest - 1).bit_length()))  # small maps: a small fixed size
    for k in np.unique(layer):
        sel = np.flatnonzero(layer == k)
        m = mu_map if mu_map is not None else attenuation_map(allpos[sel], mus[sel], dens[sel], step, n)
        m = jnp.asarray(m, jnp.float32)
        for a in range(0, sel.size, chunk):
            idx = sel[a : a + chunk]
            p = np.zeros((chunk, 2), np.float32)
            p[: idx.size] = allpos[idx, :2]
            depth[idx] = np.asarray(edge_distances(m, step, jnp.asarray(p), n_phi))[: idx.size]
    starts = np.cumsum([0] + [len(p) for p in pos])
    return [({**e, "optical_depth": depth[a:b]}, h, f) for (e, h, f), a, b in zip(phases, starts[:-1], starts[1:])]


def render_phases(
    phases: list,
    geom: dict,
    row: dict,
    det_shape: tuple[int, int],
    min_value: float = 1e-3,
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Render the peaks of several phases that reach one dty row, summed into one set of sparse pixels.

    Each phase is rendered by :func:`render_row`; where phases light the same pixel, their intensities add.

    Parameters
    ----------
    phases
        [(entries, hkls, F2), ...] one per phase, as :func:`render_row` takes them
    geom, row, det_shape
        See :func:`render_row`
    min_value
        Pixels whose value, summed over every phase, is below this are dropped (see :func:`render_row`)
    **kwargs
        Passed on to :func:`render_row` (window, max_frames, batch, ...)

    Returns
    -------
    frame, pixel, value, stats
        As :func:`render_row`, over every phase: "n_peaks" summed, "captured", "in_range", "face_light", "face_decay"
        (and "window_frames") concatenated, phase by phase
    """
    if len(phases) == 1:
        entries, hkls, F2 = phases[0]
        return render_row(entries, hkls, F2, geom, row, det_shape, min_value=min_value, **kwargs)
    out = [render_row(entries, hkls, F2, geom, row, det_shape, min_value=0.0, **kwargs) for entries, hkls, F2 in phases]
    frame, pixel, value = _merge_host(np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]),
                                      np.concatenate([o[2] for o in out]), det_shape[0] * det_shape[1])  # fmt: skip
    frame, pixel, value = _at_least(frame, pixel, value, min_value)
    stats = {"n_peaks": sum(o[3]["n_peaks"] for o in out)}
    for k in ("captured", "in_range", "face_light", "face_decay"):
        stats[k] = np.concatenate([o[3][k] for o in out])
    if all("window_frames" in o[3] for o in out):
        stats["window_frames"] = np.concatenate([o[3]["window_frames"] for o in out])
    return frame, pixel, value, stats


def check_render(
    entries: dict,
    hkls: np.ndarray,
    geom: dict,
    row: dict,
    det_shape: tuple[int, int],
    window: tuple[int, int, int] = (3, 7, 7),
    n_peaks: int = 100,
    n_samples: int = 100_000,
    n_entries: int = 1000,
    seed: int = 0,
) -> dict:
    """Check rendered peaks against a Monte Carlo simulation of the beam spreads.

    For a random sample of peaks of the row, samples wavelength, ky and kz from their Gaussian spreads, pushes
    every sample through the forward model (with the voxel at its real position), adds the detector point spread
    and the renderer's variance floor, and histograms the (slow, fast, omega) positions into the peak's window
    cells. :func:`render_peaks` linearises the forward model and integrates the resulting Gaussian over the cells
    approximately, so this checks both approximations, for your own map and geometry.

    Only peaks whose whole window is on the detector and inside the scan are compared.

    Parameters
    ----------
    entries, hkls, geom, row, det_shape, window
        As for :func:`render_row`
    n_peaks
        Number of peaks to check
    n_samples
        Monte Carlo samples per peak. The noise in a cell's fraction is about sqrt(fraction / n_samples).
    n_entries
        Number of map entries to pick peaks from, at random
    seed
        Random seed

    Returns
    -------
    result: dict
        Per checked peak: "entry", "hkl" (row of ``hkls``) and "branch" (0 for etasign +1), "max_cell_error" (largest
        absolute difference between rendered and Monte Carlo fraction of the peak in any cell), "captured" (fraction
        of the rendered Gaussian inside the window) and "captured_mc" (fraction of the Monte Carlo samples inside it)
    """
    rng = np.random.default_rng(seed)
    n_hkls = np.shape(hkls)[0]
    ents, hkls_j, ones, geom, row_j = _as_jax(
        {**entries, "density": np.ones(len(entries["pos"]))}, hkls, np.ones(n_hkls), geom, row
    )  # unit density and |F|^2: only the fractions in the cells matter
    pos = ents["pos"]
    dtype = pos.dtype
    wo, ws, wf = window

    # 1. Peaks of a random subset of entries that reach this row
    sub = rng.choice(pos.shape[0], size=min(n_entries, pos.shape[0]), replace=False)
    margin = _select_margin(window, row, geom, dtype)
    ubi = _entry_ubi(ents, jnp.asarray(sub))
    e, h, b = np.nonzero(np.asarray(select_peaks(ubi, pos[sub], hkls_j, geom, row_j, margin, det_shape)))
    pick = rng.choice(e.size, size=min(n_peaks, e.size), replace=False)
    e, h, b = sub[e[pick]].astype(np.int32), h[pick].astype(np.int32), b[pick].astype(np.int32)

    # 2. Rendered fraction of each peak in each cell (the per-peak factors are constant over a window)
    frame, pixel, value, captured = (
        np.asarray(x) for x in render_peaks(e, h, b, ents, hkls_j, ones, geom, row_j, window, det_shape)
    )
    frame, pixel, value = (x.reshape(-1, wo, ws, wf) for x in (frame, pixel, value))
    total = value.sum(axis=(1, 2, 3))
    whole = (frame >= 0).all(axis=(1, 2, 3)) & (total > 0)

    # 3. Monte Carlo: beam spreads through the forward model, then point spread and floor
    def centroid(
        u: jax.Array,
        p: jax.Array,
        q: jax.Array,
        etasign: jax.Array,
        wavelength: jax.Array,
        ky: jax.Array,
        kz: jax.Array,
    ) -> jax.Array:
        return _centroid(u, p, q, etasign, wavelength, ky, kz, dty_row, geom)[0]

    dty_row = row["dty_mid"]
    sample = jax.jit(jax.vmap(centroid, in_axes=(None, None, None, None, 0, 0, 0)))
    sd_beam = np.array([float(geom["sig_wavelength"]), float(geom["sig_ky"]), float(geom["sig_kz"])])
    psf2 = float(geom["sig_psf"]) ** 2
    sd_extra = np.sqrt(
        [psf2 + float(geom.get("sig_psf_slow2", 0.0)) + _VAR_FLOOR[0], psf2 + _VAR_FLOOR[1],
         float(geom.get("sig_omega", 0.0)) ** 2 + _VAR_FLOOR[2]]
    )
    sorted_index = np.argsort(np.asarray(row["order"]))  # file-order frame -> sorted-omega frame
    lo_all, hi_all = np.asarray(row["omega_lo"]), np.asarray(row["omega_hi"])
    omega_mid = row["omega_mid"]
    keep, err, cap_mc = [], [], []
    for i in np.flatnonzero(whole):
        spreads = rng.standard_normal((n_samples, 3)) * sd_beam
        wavelength = float(geom["wavelength"]) + spreads[:, 0]
        x = np.array(
            sample(
                _entry_ubi(ents, e[i]),
                pos[e[i]],
                hkls_j[h[i]],
                1.0 - 2.0 * b[i],
                wavelength,
                spreads[:, 1],
                spreads[:, 2],
            )
        )
        x += rng.standard_normal((n_samples, 3)) * sd_extra
        x[:, 2] = nearest_omega(x[:, 2], omega_mid)
        jo = sorted_index[frame[i, 0, 0, 0]]
        mc = np.zeros((wo, ws, wf))
        for j in range(wo):  # each frame has its own pixel window, and records its own omega range (ps-frame-range)
            if not 0 <= jo + j < lo_all.size:
                continue
            in_frame = (x[:, 2] >= lo_all[jo + j]) & (x[:, 2] < hi_all[jo + j])
            s0, f0 = divmod(int(pixel[i, j, 0, 0]), det_shape[1])
            cells = [s0 - 0.5 + np.arange(ws + 1), f0 - 0.5 + np.arange(wf + 1)]
            mc[j] = np.histogram2d(x[in_frame, 0], x[in_frame, 1], bins=cells)[0] / n_samples
        rendered = value[i] / total[i] * captured[i]
        keep.append(i)
        err.append(np.abs(rendered - mc).max())
        cap_mc.append(mc.sum())
    keep = np.asarray(keep, dtype=int)
    return {
        "entry": e[keep],
        "hkl": h[keep],
        "branch": b[keep],
        "max_cell_error": np.asarray(err),
        "captured": captured[keep],
        "captured_mc": np.asarray(cap_mc),
    }


def _free_memory(devices: list) -> tuple[float, bool]:
    """Free memory per device in bytes, and whether the devices share the host's memory (CPU devices)."""
    if devices[0].platform == "cpu":
        import psutil

        return psutil.virtual_memory().available / len(devices), True
    free = [d.memory_stats()["bytes_limit"] - d.memory_stats()["bytes_in_use"] for d in devices]
    return float(min(free)), False


def guess_batch_size(
    entries: dict,
    hkls: np.ndarray,
    F2: np.ndarray,
    geom: dict,
    row: dict,
    det_shape: tuple[int, int],
    window: tuple[int, int, int] = (3, 7, 7),
    mesh: Mesh | None = None,
    memory_fraction: float = 0.25,
) -> int:
    """Largest ``batch`` for :func:`render_row` whose render step fits in a fraction of the free memory.

    Compiles the render step for two small batches (nothing is rendered) and reads XLA's memory analysis to get
    the bytes per peak, then fits as many peaks as ``memory_fraction`` of the free memory allows: on GPUs, of the
    least free device; on CPU, of the host memory shared by the CPU devices, counting the host copy of each
    batch's output too. Precision matters: float64 needs about twice the memory of float32. Selecting the peaks
    (``select_chunk`` in :func:`render_row`) needs memory too, a few hundred MB by default, which is not counted.

    Parameters
    ----------
    entries, hkls, F2, geom, row, det_shape, window, mesh
        As for :func:`render_row`
    memory_fraction
        Fraction of the free memory to use. The default leaves room for other users of a shared machine.

    Returns
    -------
    batch: int
        A power of two times the number of devices, at least 64 peaks per device
    """
    mesh = anri.utils.mesh() if mesh is None else mesh
    nd = mesh.size
    entries, hkls_j, F2_j, geom, row_j = _as_jax(entries, hkls, F2, geom, row)

    def sizes(per_device: int) -> tuple[int, int]:
        idx = [jax.ShapeDtypeStruct((per_device * nd,), jnp.int32)] * 3
        live = jax.ShapeDtypeStruct((per_device * nd,), jnp.bool_)
        compiled = _render_sharded.lower(
            *idx, live, entries, hkls_j, F2_j, geom, row_j, window, det_shape, mesh
        ).compile()
        m = compiled.memory_analysis()
        if m is None:
            msg = "XLA gives no memory analysis on this backend: pass batch to render_row yourself"
            raise RuntimeError(msg)
        total = m.temp_size_in_bytes + m.argument_size_in_bytes + m.output_size_in_bytes - m.alias_size_in_bytes
        return total, m.output_size_in_bytes

    (total1, out1), (total2, out2) = sizes(1024), sizes(2048)
    per_peak = (total2 - total1) / 1024
    if per_peak <= 0:  # e.g. jaxlib 0.4.28 on macOS reports the same sizes for any batch
        msg = "XLA's memory analysis doesn't scale with the batch on this backend: pass batch to render_row yourself"
        raise RuntimeError(msg)
    fixed = total1 - 1024 * per_peak
    free, host = _free_memory(list(mesh.devices.flat))
    if host:
        per_peak += (out2 - out1) / 1024  # render_row copies each batch's output to the host
    per_device = int((memory_fraction * free - fixed) // per_peak)
    per_device = 1 << max(6, per_device.bit_length() - 1)  # largest power of two that fits, at least 64
    return per_device * nd
