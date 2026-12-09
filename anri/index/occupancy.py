"""Occupancy of orientations per voxel, fitted to the histogrammed data by MLEM.

The data are linear in the sample's density over position and orientation: ``d = A f``, with ``f[v, q]`` the
occupancy of orientation q in voxel v. ``A`` puts each predicted reflection of q at its (eta, omega) and in the dty
row where voxel v sits at that omega. Fitting every voxel jointly handles overlap between voxels on the same rays.

Occupancies are sparse: each voxel keeps K candidate orientations (``f [Nv, K]`` and ``cand [Nv, K]``, indices into
the orientation list), and the work runs over blocks of voxels, so memory is set by the block size, not by the
number of voxels times orientations.
"""

from __future__ import annotations

import time
from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammainc, gammaincc, gammaln, xlogy
from jax.typing import ArrayLike

from anri.geom.beam import beam_basis, chord_lookup, chord_table, chord_table_error, chord_weight
from anri.geom.gonio import find_dty_for_beam_xy, wrap_omega
from anri.geom.paths import edge_distances, ray_directions, transmission
from anri.geom.scan import recon_positions
from anri.io.imaged11 import PIXELS_IN_SPOT

from .data import coverage_at, eta_omega_corners, omega_bin, scan_beam

_TINY = 1e-30  # below this a regularised gamma is taken from its series (float32's smallest normal is 1.2e-38)


def _log_pmf(k: jax.Array, mu: jax.Array) -> jax.Array:
    """Compute log P(n = k), n ~ Poisson(mu > 0), for a real k >= 0, without cancellation at large k.

    k log mu - mu - log Gamma(k + 1) subtracts numbers of size k log k to leave one of order log k: in float32 that
    loses everything at k ~ 1e5. Written as -bd0(k, mu) - log(2 pi k) / 2 - stirlerr(k) instead, with
    bd0 = k log(k / mu) + mu - k and stirlerr(k) = log Gamma(k + 1) - (k + 1/2) log k + k - log(2 pi) / 2, each
    computed directly in its small form (theory page, likelihood).

    References
    ----------
    .. [1] Olver, F.W.J., Olde Daalhuis, A.B., Lozier, D.W., Schneider, B.I., Boisvert, R.F., Clark, C.W., Miller,
       B.R., Saunders, B.V., Cohl, H.S., McClain, M.A. (Eds.), 2026. NIST Digital Library of Mathematical Functions,
       Release 1.2.8 of 2026-09-15. https://dlmf.nist.gov/ (Stirling's series, 5.11.1; its error bound for real
       positive arguments, 5.11(ii))
    """
    kk = jnp.maximum(k, 1.0)
    # Stirling's series to k^-9: the first omitted term is below 2.3e-16 for k >= 15 ([1]_, 5.11.1 and 5.11(ii))
    stirlerr = (1 / 12 - (1 / 360 - (1 / 1260 - (1 / 1680 - 1 / (1188 * kk**2)) / kk**2) / kk**2) / kk**2) / kk
    v = (kk - mu) / (kk + mu)
    v2 = v * v
    series = sum(v2**j / (2 * j + 1) for j in range(1, 9))  # 2 k sum_j v^(2j+1) / (2j+1): |v| < 0.1, v^18 < 1e-18
    bd0 = jnp.where(jnp.abs(v) < 0.1, (kk - mu) * v + 2 * kk * v * series, kk * jnp.log(kk / mu) + mu - kk)
    loader = -bd0 - 0.5 * jnp.log(2 * jnp.pi * kk) - stirlerr
    return jnp.where(k >= 15, loader, xlogy(k, mu) - mu - gammaln(k + 1))


def censored_below(mu: jax.Array, censor: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Return log P(n <= censor) + mu and E[n | n <= censor] / mu, for n ~ Poisson(mu), per bin.

    ``+ mu`` keeps the large -mu out of the logarithm, so differences between two models stay exact (the likelihood
    ratio). For an integer c, P(n <= c) e^mu = sum over j <= c of mu^j / j!, summed as logs. For a real c, by
    continuity P(n <= c) = Q(c + 1, mu), the regularised upper incomplete gamma; where it underflows,
    Q(c + 1, mu) = P(n = c) S with S = sum over k <= ceil(c) of c (c - 1) ... (c - k + 1) / mu^k, in error by less
    than its first omitted term. The ratio is 1 - P(n = c) / P(n <= c) (theory page, likelihood).
    """
    c = jnp.asarray(censor, mu.dtype)
    n = jnp.ceil(c).astype(jnp.int32) + 1  # terms of either sum
    log_mu = jnp.log(jnp.maximum(mu, _TINY))
    log_pmf_mu = jnp.where(c > 0, c * log_mu, 0.0) - gammaln(c + 1)  # log P(n = c) + mu

    def exact(j: jax.Array, s: jax.Array) -> jax.Array:  # log sum of mu^j / j!, j = 0 .. c
        return jnp.logaddexp(s, jnp.where(mu > 0, j * log_mu, -jnp.inf) - gammaln(j + 1.0))

    log_sum = jax.lax.fori_loop(1, n, exact, jnp.zeros_like(mu))
    eps = jnp.finfo(mu.dtype).eps

    def real(log_sum: jax.Array) -> jax.Array:  # a real c: Q(c + 1, mu), or P(n = c) S in its deep tail
        q = gammaincc(c + 1, mu)
        deep = q < _TINY
        x = jnp.where(deep, mu, 1.0)

        def more(st: tuple) -> jax.Array:  # at least ceil(c) terms (the bound needs k > c - 1), then to float precision
            k, t, s = st
            return (k < n) | ((k < 1000) & jnp.any(jnp.abs(t) > eps * jnp.abs(s)))

        def tail(st: tuple) -> tuple:
            k, t, s = st
            t = t * (c - k + 1) / x
            return k + 1, t, s + t

        one = jnp.ones_like(mu)
        t0 = jnp.where(deep, one, 0.0)  # bins outside the deep tail don't use S: no terms, so they never hold the loop
        _, _, S = jax.lax.while_loop(more, tail, (jnp.ones((), jnp.int32), t0, one))
        return jnp.where(deep, log_pmf_mu + jnp.log(S), jnp.log(jnp.where(deep, 1.0, q)) + mu)

    # an integer c (0 included: plain Poisson) needs only the exact sum; gammaincc, most of the cost, is skipped
    log_q_mu = jax.lax.cond(c == jnp.floor(c), lambda s: s, real, log_sum)
    log_q_mu = jnp.where((mu > 0) | (c > 0), log_q_mu, 0.0)
    return log_q_mu, 1.0 - jnp.exp(jnp.where(mu > 0, log_pmf_mu, jnp.where(c > 0, -jnp.inf, 0.0)) - log_q_mu)


def saturated_above(mu: jax.Array, d: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return log P(n >= d) and E[n | n >= d] / mu, for n ~ Poisson(mu) and d > 0, per bin.

    Continued to a real d by P(n >= d) = P(d, mu), the regularised lower incomplete gamma. Below
    mu = d + 10 sqrt(d): P(d, mu) = P(n = d) T, T = sum over k >= 0 of mu^k / ((d + 1) ... (d + k)), a series of positive
    terms summed until the geometric bound on what is left falls below float precision; then the ratio is
    1 + d / (mu T), with nothing cancelling. Above, P(d, mu) is within 1e-23 of 1 and is taken from the regularised
    gamma (theory page, likelihood).
    """
    mus = jnp.maximum(mu, _TINY)
    series = mu < d + 10 * jnp.sqrt(d)
    x = jnp.where(series, mus, 0.0)
    eps = jnp.finfo(mu.dtype).eps

    def more(st: tuple) -> jax.Array:  # the terms after k are at most t r / (1 - r), r = x / (d + k + 1), once r < 1
        k, t, T, _ = st
        r = x / (d + k + 1)
        left = jnp.where(r < 1, t * r / jnp.maximum(1 - r, eps), jnp.inf)
        return (k < 10**6) & jnp.any(left > eps * T)

    def term(st: tuple) -> tuple:  # compensated (Kahan) sum: hundreds of terms near mu = d
        k, t, T, comp = st
        t = t * x / (d + k + 1)
        y = t - comp
        T_new = T + y
        return k + 1, t, T_new, (T_new - T) - y

    one = jnp.ones_like(mu)
    _, _, T, _ = jax.lax.while_loop(more, term, (jnp.zeros((), jnp.int32), one, one, jnp.zeros_like(mu)))
    p = gammainc(d, mu)
    log_p = jnp.where(series, _log_pmf(d, mus) + jnp.log(T), jnp.log(jnp.where(series, 1.0, p)))
    ratio = jnp.where(series, 1.0 + d / (mus * T), 1.0 + jnp.exp(_log_pmf(d - 1, mus) - log_p))
    return log_p, ratio


BIN_BLOCK = 1 << 22  # bins per block of the censored terms: their temporaries are ~16 arrays of a block, not of H
RTOL = 1e-6  # squarem's default: the deviance still to fall, relative to the deviance (likelihood: lik-scale)
MAX_ITER = 1000  # SQUAREM iterations at most, a guard on cost (stopping there first is a filter)


def _by_blocks(fn: Callable, d: jax.Array, mu: jax.Array, block: int) -> jax.Array:
    """Apply ``fn(d, mu, valid)`` to [n] bins in blocks of ``block`` (padded with empty bins, ``valid`` False there).

    ``censored_below`` works on every bin at once: its loops carry and its branches evaluate full-size arrays, ~16
    of them, which on a full-resolution histogram (z45: 4.2e8 bins) is 25 GiB. In blocks the memory is one block's.
    Returns ``fn``'s outputs stacked over the blocks, [n_blocks, ...].
    """
    n = d.shape[0]
    nb = -(-n // block)
    pad = nb * block - n
    valid = jnp.arange(nb * block).reshape(nb, block) < n
    d_b, mu_b = (jnp.pad(x, (0, pad)).reshape(nb, block) for x in (d, mu))
    return jax.lax.map(lambda t: fn(*t), (d_b, mu_b, valid))


def _ratio(d: jax.Array, mu: jax.Array, censor: ArrayLike) -> jax.Array:  # censored_ratio without the saturated bins
    _, r_empty = censored_below(mu, censor)
    return jnp.where(mu > 0, jnp.where(d > 0, d / jnp.maximum(mu, 1e-30), r_empty), 0.0)


def _term(d: jax.Array, mu: jax.Array, censor: ArrayLike) -> jax.Array:  # deviance per bin, without saturated bins
    log_q_mu, _ = censored_below(mu, censor)
    return jnp.where(d > 0, d * jnp.log(jnp.maximum(d, 1e-30) / jnp.maximum(mu, 1e-30)) - d + mu, mu - log_q_mu)


@partial(jax.jit, static_argnames=("block",))
def censored_ratio(
    d: jax.Array, mu: jax.Array, censor: float, saturated: jax.Array | None = None, block: int = BIN_BLOCK
) -> jax.Array:
    """Compute the MLEM ratio E[n | data] / mu per bin, with empty and saturated bins censored.

    d / mu where data were recorded; the censored expectations where they were not (empty bins: n <= ``censor``) or
    are a lower bound (``saturated``: indices of the bins holding a saturated pixel, n >= d).

    This is the EM step for the censored Poisson likelihood whose deviance :func:`deviance` computes, so the two are
    one objective. ``censor = 0``: empty bins are zeros (ratio 0), plain MLEM. Computed in blocks of ``block`` bins
    (:func:`_by_blocks`); the result does not depend on it.
    """
    n = d.shape[0]
    r = _by_blocks(lambda db, mb, _: _ratio(db, mb, censor), d, mu, block).reshape(-1)[:n]
    if saturated is not None:
        _, r_sat = saturated_above(mu[saturated], d[saturated])
        r = r.at[saturated].set(jnp.where(mu[saturated] > 0, r_sat, 0.0))
    return r


@partial(jax.jit, static_argnames=("block",))
def deviance(
    d: jax.Array, mu: jax.Array, censor: float, saturated: jax.Array | None = None, block: int = BIN_BLOCK
) -> jax.Array:
    """Compute the deviance of the censored Poisson likelihood.

    The Poisson deviance of recorded bins, -2 log P(n <= ``censor``) for empty bins, and -2 log P(n >= d) for bins
    holding a saturated pixel (``saturated``: their indices).

    ``censor = 0``: the plain Poisson deviance. :func:`censored_ratio` is its EM step. Summed in blocks of ``block``
    bins (:func:`_by_blocks`): the block changes only the order of the float sum. A saturated bin's term replaces its
    ordinary one: the ordinary terms of those bins are subtracted and theirs added.
    """
    total = jnp.sum(_by_blocks(lambda db, mb, v: jnp.sum(jnp.where(v, _term(db, mb, censor), 0.0)), d, mu, block))
    if saturated is not None:
        log_p, _ = saturated_above(mu[saturated], d[saturated])
        total = total - jnp.sum(_term(d[saturated], mu[saturated], censor)) - jnp.sum(log_p)
    return 2.0 * total


@jax.jit
def _smallest_recorded(H: jax.Array) -> jax.Array:
    return jnp.min(jnp.where(H > 0, H, jnp.inf))


def censor_level(H: ArrayLike, pixels_in_spot: int = PIXELS_IN_SPOT) -> tuple[float, float]:
    """Return the censoring level of the segmentation, from the data: pixels_in_spot x the smallest recorded pixel.

    ImageD11's segmentation keeps a pixel above its cut only in a spot of at least ``pixels_in_spot`` such pixels in
    one frame, so a spot holding less than ``pixels_in_spot`` x (cut + 1) counts is never recorded. Pixels are binned
    whole, so the smallest non-empty bin is one pixel at the cut + 1, monitor-normalised. A spot spread thinner (a
    smeared tail) can hide more: this is the least an empty bin can hide. The segmentation's ``pixels_in_spot`` is
    not in the sparse file: ImageD11's default unless given.

    Parameters
    ----------
    H
        The histogram stage's per-row histogram
    pixels_in_spot
        The segmentation's pixels per spot

    Returns
    -------
    censor, smallest
        Counts per bin (0 if nothing was recorded), and the smallest recorded pixel
    """
    smallest = float(_smallest_recorded(jnp.asarray(H)))
    if not np.isfinite(smallest):
        return 0.0, 0.0
    return pixels_in_spot * smallest, smallest


def _chord_exact(voxel: float, sigma: float, width: float, u: jax.Array, omega: jax.Array) -> jax.Array:
    return chord_weight(u, omega, voxel, sigma, width)


def system(
    eta: jax.Array,
    om: jax.Array,
    use: jax.Array,
    w: jax.Array,
    ring_j: jax.Array,
    pos: jax.Array,
    scan: dict,
    b_e: float,
    b_o: float,
    n_e: int,
    n_o: int,
    n_beam: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Entries of the system matrix: (cell index, weight) for voxels and predictions.

    A prediction (eta, omega) is spread bilinearly over the 2 x 2 nearest (eta, omega) bins, and over the dty rows by
    where the voxel sits at that omega (lab y = x sin(omega) + y cos(omega)). Parallax is ignored.

    - ``n_beam = 0``: linearly over the 2 nearest rows.
    - ``n_beam > 0``: over the n_beam rows nearest to the voxel, each weighted by the beam's profile across dty
      integrated over the voxel's chord at that omega (as :func:`anri.geom.beam.beam_weight`, for a beam along lab x):
      a Gaussian of ``scan["sig_beam"]`` blurring a flat top of ``scan["width_beam"]``, over a square voxel of
      side ``scan["voxel"]``. The weights are scaled to sum to about 1 over the rows. Each weight is evaluated at
      the prediction's omega, so a voxel off the rotation axis moves across the beam with omega. With
      ``scan["beam_table"]`` (:func:`beam_table`) the weight is read from that table (:eq:`idx-chord-table`).

    Parameters
    ----------
    eta, om, use, w
        [1 or Nv, Q, Nj] predictions (degrees), whether to use them, and their weights. A leading 1 means the same
        orientations for every voxel; Nv, each voxel's own.
    ring_j
        [Nj] ring of each prediction
    pos
        [Nv, 3] voxel positions in the sample frame; or [Nv, 3 + n_phi], each followed by its distances to the
        sample's edge (:func:`anri.geom.paths.edge_distances`): every weight is then scaled by the transmission along
        the incoming and the diffracted paths (:func:`anri.geom.paths.transmission`), with ``scan["mu"]`` and
        ``scan["ring_tth"]``
    scan
        "y0", "frame" (:func:`anri.index.data.set_y0`), "dty0", "ystep", "n_rows" and "om0": the rows are at dty =
        dty0 + k ystep; optionally "ddty" [n_rows,
        n_o], each row's offset from that per omega bin (fly, helical scans: :func:`anri.index.data.dty_offsets`), and
        "exposure" [n_rows, n_o] (or [n_rows, 1], per row), each (row, omega bin)'s frames relative to a full one; "coverage" [n_rings, n_c],
        the coverage on n_c eta bins, taken where each prediction lands (:func:`anri.index.data.coverage_at`): from
        :func:`anri.index.data.point_coverage`, or each (ring, eta bin)'s measured share
        (:func:`anri.index.data.detector_coverage`) for files without it; with a beam profile also
        "sig_beam", "width_beam" and "voxel" (:func:`beam_rows`)
    b_e, b_o, n_e, n_o
        Bin widths and counts of the histogram in eta and omega
    n_beam
        Rows per prediction for the beam profile (static); 0 for the 2-row linear model

    Returns
    -------
    index, weight: jax.Array
        [Nv, Q, Nj, 8] each (4 n_beam with a beam profile); unused corners have index -1
    """
    n_k = scan["n_rows"]
    real = jnp.isfinite(pos[:, 2])  # padding (:func:`pad_voxels`) has no entries
    use = use & real[:, None, None]
    pos = jnp.where(real[:, None], pos, 0.0)
    k_in, frame = scan_beam(scan)
    if pos.shape[1] > 3:  # absorption: each voxel's edge distances follow its position
        k, e_h, e_v = beam_basis(k_in)
        tth = jnp.radians(jnp.asarray(scan["ring_tth"]))[ring_j][..., None]
        er = jnp.radians(eta)[..., None]
        k_out = jnp.cos(tth) * k + jnp.sin(tth) * (-jnp.sin(er) * e_h + jnp.cos(er) * e_v)  # [1 or Nv, Q, Nj, 3]
        d_in, d_out = ray_directions(k_in, k_out, om, frame)
        w = w * transmission(pos[:, 3:], d_in, d_out, scan["mu"])
        pos = pos[:, :3]
    dty = find_dty_for_beam_xy(pos[:, None, None, :], k_in, om, frame)
    fk = (dty - scan["dty0"]) / scan["ystep"]  # the row whose beam is centred on the voxel
    if "ddty" in scan:  # rows not at their nominal dty (fly, helical scans): the beam's real dty in this omega bin
        io = jnp.clip(omega_bin(wrap_omega(om, scan["om0"]), scan["om0"], b_o), 0, n_o - 1)
        kh = jnp.clip(jnp.round(fk).astype(jnp.int32), 0, n_k - 1)
        fk = fk - scan["ddty"][kh, io] / scan["ystep"]
    if n_beam == 0:
        k0 = jnp.floor(fk).astype(jnp.int32)
        tk = fk - k0
        rows = ((0, 1.0 - tk), (1, tk))
    else:
        k0 = jnp.round(fk).astype(jnp.int32) - n_beam // 2
        norm = scan["ystep"] / scan["voxel"] ** 2  # the chord weight integrates to voxel^2 over dty
        psi = jnp.degrees(jnp.arctan2(k_in[1], k_in[0]))  # the beam sees the voxel turned by omega - psi
        if "beam_table" in scan:  # read from the level's table (idx-chord-table)
            chord = partial(chord_lookup, scan["beam_table"], scan["beam_u_max"])
        else:
            chord = partial(_chord_exact, scan["voxel"], scan["sig_beam"], scan["width_beam"])
        # not below 0: in float32 the chord's four-term difference can cancel slightly below it
        rows = tuple(
            (dk, norm * jnp.maximum(chord((k0 + dk - fk) * scan["ystep"], om - psi), 0.0)) for dk in range(n_beam)
        )
    if "coverage" in scan:  # measured or not where the prediction lands (idx-coverage), once per prediction
        w = w * coverage_at(scan["coverage"], ring_j, eta)
    idx, wt = [], []
    for ie, io, we, wo, inside in eta_omega_corners(eta, om, scan["om0"], b_e, b_o, n_e, n_o):
        for dk, wk in rows:
            kk = k0 + dk
            good = use & inside & (kk >= 0) & (kk < n_k)
            if "exposure" in scan:  # frames in this (row, omega bin), relative to a full one
                ex = scan["exposure"]  # [n_k, n_o], or [n_k, 1] per row
                wk = wk * ex[jnp.clip(kk, 0, n_k - 1), jnp.clip(io, 0, ex.shape[1] - 1)]
            cell = ((ring_j[None, None, :] * n_e + ie) * n_o + io) * n_k + kk
            idx.append(jnp.where(good, cell, -1))
            wt.append(jnp.where(good, w * we * wo * wk, 0.0))
    return jnp.stack(idx, -1), jnp.stack(wt, -1)


def beam_rows(scan: dict) -> int:
    """Rows a voxel's beam profile reaches (odd): the voxel's half diagonal, half the flat top and 3 sigma each side.

    Parameters
    ----------
    scan
        "ystep", "sig_beam" (standard deviation of the beam across dty), "width_beam" (its flat top) and "voxel"

    Returns
    -------
    int
        n_beam for :func:`system`, e.g. as the fifth element of ``dims``
    """
    reach = 3.0 * scan["sig_beam"] + 0.5 * scan["width_beam"] + scan["voxel"] / np.sqrt(2.0)
    return 2 * int(np.ceil(reach / scan["ystep"])) + 1


TABLE_TOL = 1e-5  # bound on a row weight's error from the table (idx-chord-table)
TABLE_MAX = 2**24  # entries; beyond this the weight is evaluated exactly


def beam_table(scan: dict, n_beam: int, tol: float = TABLE_TOL) -> dict:
    """Return the scan with its beam profile tabulated for :func:`system` (:eq:`idx-chord-table`).

    Each of the table's sizes is the smallest power of two in points that keeps its half of the bound on a row's
    weight below ``tol / 2``. A table that would need more than ``TABLE_MAX`` entries is not built: the scan is
    returned without one, and :func:`system` evaluates the weight exactly. Any table already in the scan (e.g. from
    a finer level, :func:`anri.index.data.coarsen_scan`) is replaced.

    Parameters
    ----------
    scan
        "ystep", "sig_beam", "width_beam" and "voxel" (:func:`beam_rows`)
    n_beam
        Rows per prediction (:func:`beam_rows`)
    tol
        Bound on a row weight's error; the rows' weights sum to about 1

    Returns
    -------
    dict
        The scan with "beam_table" [n_u, n_omega] and "beam_u_max", or without them
    """
    out = {k: x for k, x in scan.items() if k not in ("beam_table", "beam_u_max")}
    u_max = (n_beam // 2 + 0.5) * scan["ystep"]
    args = (float(scan["voxel"]), float(scan["sig_beam"]), float(scan["width_beam"]))
    norm = scan["ystep"] / args[0] ** 2
    e_u, e_o = (norm * e for e in chord_table_error(u_max, (2, 2), *args))  # at one step over the range
    # the error falls as the step squared: (n - 1)^2 >= e / (tol / 2)
    shape = tuple(int(2 ** np.ceil(np.log2(1 + np.ceil(np.sqrt(e / (tol / 2)))))) for e in (e_u, e_o))
    shape = tuple(max(n, 2) for n in shape)
    if shape[0] * shape[1] > TABLE_MAX:
        return out
    out["beam_table"] = chord_table(u_max, shape, *args)
    out["beam_u_max"] = u_max
    return out


def block_voxels(q: int, n_j: int, budget_bytes: float, n_corners: int = 8) -> int:
    """Voxels per block (a power of 2) so that one block's system entries for q orientations take ~budget_bytes.

    Counts ~32 bytes per corner of each (voxel, orientation, prediction): index and weight, temporaries and gathers.
    8 corners for the 2-row model, 4 n_beam with a beam profile (:func:`system`).

    Parameters
    ----------
    q
        Orientations per voxel handled at once
    n_j
        Predictions per orientation
    budget_bytes
        Memory for one block
    n_corners
        System entries per prediction

    Returns
    -------
    int
        Voxels per block
    """
    return int(2 ** max(0, np.floor(np.log2(budget_bytes / (32 * n_corners * q * n_j)))))


def pad_voxels(pos: ArrayLike, vb: int) -> jax.Array:
    """Pad voxel positions to a multiple of vb with voxels at z = NaN, which :func:`system` gives no entries.

    Not voxels far away: one at (1e6, 1e6) is on the axis's ray at omega = 135 and 315 degrees, and takes intensity.

    Parameters
    ----------
    pos
        [Nv, C] positions (C = 3, or 3 + n_phi with edge distances, see :func:`system`)
    vb
        Block size

    Returns
    -------
    jax.Array
        [ceil(Nv / vb) vb, C] positions
    """
    pos = jnp.asarray(pos, jnp.float32)
    pad = jnp.zeros((-pos.shape[0] % vb, pos.shape[1]), pos.dtype).at[:, 2].set(jnp.nan)
    return jnp.concatenate([pos, pad])


def add_cells(acc: jax.Array, idx: jax.Array, val: jax.Array) -> jax.Array:
    """Return acc [n_cells] with val added at the cells idx (any shape, the same as val's); idx -1 is no cell."""
    n = acc.shape[0]
    return acc + jax.ops.segment_sum(val.ravel().astype(acc.dtype), jnp.where(idx >= 0, idx, n).ravel(), n + 1)[:-1]


def take_cells(r: jax.Array, idx: jax.Array) -> jax.Array:
    """Return r [n_cells] at the cells idx (any shape); 0 where idx is -1 (no cell)."""
    return jnp.where(idx >= 0, r[jnp.clip(idx, 0)], 0.0)


def _chunks(a: jax.Array, qc: int) -> jax.Array:
    return a.reshape(-1, qc, *a.shape[1:])


@partial(jax.jit, static_argnames=("n_cells", "dims", "qc"))
def _ones_block(
    pos_b: jax.Array, pred: tuple, ring_j: jax.Array, scan: dict, dims: tuple, n_cells: int, qc: int
) -> jax.Array:
    """Compute A 1 from one block of voxels, every orientation at unit occupancy."""

    def step(acc: jax.Array, ch: tuple) -> tuple:
        e, o, u, w = ch
        idx, wt = system(e[None], o[None], u[None], w[None], ring_j, pos_b, scan, *dims)
        return add_cells(acc, idx, wt), None  # wt may be float64 (jax_enable_x64): added as acc's dtype

    acc, _ = jax.lax.scan(step, jnp.zeros(n_cells, jnp.float32), tuple(_chunks(p, qc) for p in pred))
    return acc


def _scores(r: jax.Array, ch: tuple, ring_j: jax.Array, pos_b: jax.Array, scan: dict, dims: tuple) -> tuple:
    """Return ``A^T r`` and ``A^T 1`` [vb, qc] of one chunk of orientations ``ch`` for a block of voxels.

    One reduction over the pair ``(w r, w)``: with two, XLA writes the system entries to memory and reads them back
    (pricing on AP1_1: 7.0 s per block against 1.7 s). The sums differ from two separate ones by rounding only.
    """
    e, o, u, w = ch
    idx, wt = system(e[None], o[None], u[None], w[None], ring_j, pos_b, scan, *dims)
    nd = jnp.sum(wt[..., None] * jnp.stack([take_cells(r, idx), jnp.ones_like(wt)], -1), (2, 3))
    return nd[..., 0], nd[..., 1]


@partial(jax.jit, static_argnames=("dims", "qc", "k"))
def _top_block(
    r: jax.Array, pos_b: jax.Array, pred: tuple, ring_j: jax.Array, scan: dict, dims: tuple, qc: int, k: int
) -> tuple:
    """Compute A^T r / A^T 1 for one block of voxels and every orientation, and keep each voxel's top k."""

    def one(ch: tuple) -> jax.Array:
        num, den = _scores(r, ch, ring_j, pos_b, scan, dims)
        return num / jnp.maximum(den, 1e-30)

    s = jax.lax.map(one, tuple(_chunks(p, qc) for p in pred))  # [Nq / qc, vb, qc]
    val, ind = jax.lax.top_k(jnp.moveaxis(s, 0, 1).reshape(pos_b.shape[0], -1), k)
    return val, ind.astype(jnp.int32)


def candidates(
    d: jax.Array, pred: tuple, ring_j: jax.Array, pos: jax.Array, scan: dict, dims: tuple, k: int, vb: int,
    qc: int = 16, log: Callable = print, bg: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:  # fmt: skip
    """Pick each voxel's k best orientations by the first MLEM update from unit occupancy.

    ``f1 = A^T(d / A 1) / A^T 1``: two passes over every (voxel, orientation), in blocks of vb voxels. Dividing by
    ``A 1`` down-weights crowded cells, as MLEM does.

    Parameters
    ----------
    d
        [n_cells] histogram
    pred
        (eta, om, use, w), each [Nq, Nj] with Nq a multiple of qc
    ring_j
        [Nj] ring of each prediction
    pos
        [Nv, 3] positions, Nv a multiple of vb (:func:`pad_voxels`)
    scan, dims
        Rows and (b_e, b_o, n_e, n_o), see :func:`system`
    k
        Candidates per voxel
    vb, qc
        Voxels per block and orientations per chunk
    log
        Progress messages
    bg
        [n_cells] a known background: the start is then the uniform occupancy c whose signal holds the data's net
        total, ``c = sum(d - b) / sum(A 1)``, and ``f1 = c A^T(d / (c A 1 + b)) / A^T 1`` (:eq:`lik-candidates-background`)

    Returns
    -------
    f1, cand: jax.Array
        [Nv, k] first-update occupancies and orientation indices
    """
    n_cells = d.shape[0]
    blocks = pos.reshape(-1, vb, pos.shape[-1])
    t0 = time.perf_counter()
    a1 = jnp.zeros(n_cells, jnp.float32)
    for b in blocks:
        a1 = a1 + _ones_block(b, pred, ring_j, scan, dims, n_cells, qc)
    jax.block_until_ready(a1)
    log(f"  candidates: A 1 over {blocks.shape[0]} blocks of {vb} voxels: {time.perf_counter() - t0:.1f} s")
    t0 = time.perf_counter()
    if bg is None:
        r = jnp.where(a1 > 0, d / jnp.maximum(a1, 1e-30), 0.0)
    else:  # c A^T(d / (c A 1 + b)): the same ranking as the update from c 1
        c = jnp.maximum(jnp.sum(d - bg), 0.0) / jnp.maximum(jnp.sum(a1), 1e-30)
        r = jnp.where(a1 > 0, c * d / jnp.maximum(c * a1 + bg, 1e-30), 0.0)
        log(f"  candidates: start c = {float(c):.4g} per orientation (signal = the data's total less the background)")
    out = [_top_block(r, b, pred, ring_j, scan, dims, qc, k) for b in blocks]
    f1, cand = jnp.concatenate([o[0] for o in out]), jnp.concatenate([o[1] for o in out])
    jax.block_until_ready(cand)
    log(f"  candidates: top {k} per voxel: {time.perf_counter() - t0:.1f} s")
    return f1, cand


@partial(jax.jit, static_argnames=("dims", "qc", "k"))
def _price_block(
    r: jax.Array, f_b: jax.Array, cand_b: jax.Array, pos_b: jax.Array, pred: tuple, ring_j: jax.Array, scan: dict,
    dims: tuple, qc: int, k: int,
) -> tuple:  # fmt: skip
    """Score ``S = A^T r / A^T 1`` of every (voxel, orientation) of one block at a fit, and each voxel's best k non-candidates.

    Theory page, coarse to fine: ls-kkt, ls-gain. ``r`` is the bins' EM ratio at the fit. A candidate at zero
    occupancy counts as a non-candidate: MLEM cannot move it. One chunk of qc orientations at a time, with a running
    top k, so memory does not grow with the orientations.
    """
    vb, dt = pos_b.shape[0], r.dtype
    held = jnp.where(f_b > 0, cand_b, -1)  # [vb, K]

    def chunk(carry: tuple, ch: tuple) -> tuple:
        sv, si, s_all = carry
        p, c = ch
        num, den = _scores(r, p, ring_j, pos_b, scan, dims)  # [vb, qc]
        q = c * qc + jnp.arange(qc, dtype=jnp.int32)
        s = (num / jnp.maximum(den, 1e-30)).astype(dt)  # wt may be float64 (jax_enable_x64)
        out = jnp.any(held[:, :, None] == q[None, None, :], 1) | (den <= 0)  # candidates, and columns seeing nothing
        s_all = jnp.maximum(s_all, jnp.max(jnp.where(den > 0, s, -jnp.inf), 1))
        v, i = jax.lax.top_k(jnp.concatenate([sv, jnp.where(out, -jnp.inf, s)], 1), k)
        ids = jnp.concatenate([si, jnp.broadcast_to(q, (vb, qc))], 1)
        return (v, jnp.take_along_axis(ids, i, 1), s_all), None

    init = (jnp.full((vb, k), -jnp.inf, dt), jnp.zeros((vb, k), jnp.int32), jnp.full(vb, -jnp.inf, dt))
    chunks = tuple(_chunks(p, qc) for p in pred)
    (sv, si, s_all), _ = jax.lax.scan(chunk, init, (chunks, jnp.arange(chunks[0].shape[0], dtype=jnp.int32)))
    return sv, si, s_all


@partial(jax.jit, static_argnames=("eps", "drop"))
def _assign(f: jax.Array, cand: jax.Array, sv: jax.Array, si: jax.Array, eps: float, drop: float) -> tuple:
    """Put each voxel's non-candidates scoring above 1 + eps into its free slots (empty, or holding < drop of it).

    Each starts at a tenth of the voxel's mean occupancy: the start changes how fast MLEM gets there, not where
    (the likelihood is concave), and MLEM cannot move an occupancy from 0.
    """

    def one(f_v: jax.Array, c_v: jax.Array, s_v: jax.Array, i_v: jax.Array) -> tuple:
        share = f_v / jnp.maximum(jnp.sum(f_v), 1e-30)
        free = (c_v < 0) | (share < drop)
        slots = jnp.argsort(jnp.where(free, share, jnp.inf))[: s_v.shape[0]]  # free slots first, the emptiest first
        want = s_v > 1.0 + eps  # top_k sorted the scores, largest first
        n = jnp.minimum(jnp.sum(free), jnp.sum(want))
        use = jnp.arange(s_v.shape[0]) < n
        start = jnp.maximum(0.1 * jnp.sum(f_v) / jnp.maximum(jnp.sum(f_v > 0), 1), 1e-30)
        c_new = c_v.at[slots].set(jnp.where(use, i_v, c_v[slots]))
        f_new = f_v.at[slots].set(jnp.where(use, start, f_v[slots]))
        return c_new, f_new, n, jnp.sum(want) > jnp.sum(free)

    return jax.vmap(one)(f, cand, sv, si)


PRICE_NEW = 8  # slots added per voxel per pricing round
PRICE_DROP = 1e-4  # a slot holding less than this share of its voxel is free
PRICE_UNEXPLAINED = 1e20  # the ratio of a recorded bin the model leaves empty: infinite, kept finite in float32


def price(
    d: jax.Array, mu: jax.Array, f: jax.Array, cand: jax.Array, pred: tuple, ring_j: jax.Array, pos: jax.Array,
    scan: dict, dims: tuple, vb: int, qc: int = 16, censor: float = 0.0, saturated: jax.Array | None = None,
    eps: float = 1e-4, k_new: int = PRICE_NEW, drop: float = PRICE_DROP, background: bool = False,
) -> tuple:  # fmt: skip
    """Price every orientation of every voxel at a fit: the certificate of ls-kkt, and the candidates to add.

    A fit converged on its candidates is the maximum likelihood over every orientation of ``pred`` if and only if no
    other orientation's score ``S = A^T rho / A^T 1`` exceeds 1 (theory page, coarse to fine: ls-kkt). Adding N
    photons of an orientation lowers the deviance by at most ``2 (S - 1) N`` (ls-gain), so ``max S - 1 <= eps`` says
    no orientation outside the candidates could lower it by more than 2 eps per photon it explains. Each voxel's
    non-candidates above ``1 + eps``, the highest first, take its free slots. One pass over every (voxel,
    orientation), as :func:`candidates`.

    Parameters
    ----------
    d, mu
        [n_cells] histogram and the fit's model ``A f`` (``A f + b`` with a background)
    f, cand
        [Nv, K] the fit's occupancies and orientation indices, Nv a multiple of vb
    pred, ring_j, pos, scan, dims, vb, qc
        As :func:`candidates`
    censor, saturated
        As :func:`mlem`
    eps
        The certificate's precision: non-candidates scoring above 1 + eps are violators, and are added
    k_new
        At most this many added per voxel per pass
    drop
        Slots holding less than this share of their voxel are free
    background
        mu holds a known background: ls-gap is not derived for it, and "gap" is None

    Returns
    -------
    cand, f0: jax.Array
        [Nv, K] the candidates with the additions, and starting occupancies
    stats: dict
        "max_score" (the largest S - 1 of any non-candidate: <= eps is the certificate), "violating" (voxels with a
        non-candidate above 1 + eps), "added", "no_slot" (voxels whose violators found no free slot), "gap" (ls-gap's
        bound on the deviance from the optimum over every orientation; plain Poisson only, else None)
    """
    # light where the model has none: the likelihood's gradient is infinite there (log 0), so any column reaching
    # such a bin scores without bound. MLEM's ratio sets it to 0, which is harmless to MLEM and fatal to pricing
    r = jnp.where((mu <= 0) & (d > 0), PRICE_UNEXPLAINED, censored_ratio(d, mu, censor, saturated))
    nv, K = cand.shape
    k = min(k_new, K, pred[0].shape[0])
    out = [
        _price_block(r, f[b : b + vb], cand[b : b + vb], pos[b : b + vb], pred, ring_j, scan, dims, qc, k)
        for b in range(0, nv, vb)
    ]
    sv, si, s_all = (jnp.concatenate([o[i] for o in out]) for i in range(3))
    c_new, f_new, n_add, no_slot = _assign(f, cand, sv, si, float(eps), float(drop))
    s_max = jnp.maximum(1.0, jnp.max(s_all))
    gap = 2.0 * (jnp.sum(d) * jnp.log(s_max) + jnp.sum(mu) - jnp.sum(d))
    vals = np.asarray(
        jnp.stack([jnp.max(sv[:, 0]) - 1.0, jnp.sum(sv[:, 0] > 1.0 + eps), jnp.sum(n_add), jnp.sum(no_slot), gap])
    )
    plain = censor == 0 and (saturated is None or np.size(saturated) == 0) and not background
    stats = {"max_score": float(vals[0]), "violating": int(vals[1]), "added": int(vals[2]),
             "no_slot": int(vals[3]), "gap": float(vals[4]) if plain else None}  # fmt: skip
    return c_new, f_new, stats


def price_message(stats: dict, eps: float) -> str:
    """One line on a pricing pass, for the log."""
    gap = "" if stats["gap"] is None else f"; deviance at most {stats['gap']:.3g} from the optimum (ls-gap)"
    head = (
        f"certificate holds: no orientation outside the candidates could lower the deviance by more than "
        f"{2 * max(stats['max_score'], 0.0):.3g} per photon"
        if stats["violating"] == 0
        else f"{stats['violating']} voxels have an orientation outside their candidates scoring above 1 + {eps:g} "
        f"(largest score - 1: {stats['max_score']:.3g})"
    )
    return f"pricing: {head}; {stats['added']} added, {stats['no_slot']} voxels out of slots{gap}"


@partial(jax.jit, static_argnames=("n_cells", "dims", "vb"))
def forward(
    f: jax.Array, cand: jax.Array, pred: tuple, ring_j: jax.Array, pos: jax.Array, scan: dict, dims: tuple,
    n_cells: int, vb: int,
) -> jax.Array:  # fmt: skip
    """Forward-project occupancies: ``A f``.

    Parameters
    ----------
    f, cand
        [Nv, K] occupancies and orientation indices, Nv a multiple of vb
    pred
        (eta, om, use, w), each [Nq, Nj]
    ring_j, pos, scan, dims
        See :func:`system`
    n_cells
        Size of the histogram
    vb
        Voxels per block

    Returns
    -------
    jax.Array
        [n_cells] predicted histogram
    """
    k = f.shape[1]

    def step(acc: jax.Array, ch: tuple) -> tuple:
        fb, cb, pb = ch
        e, o, u, w = (p[cb] for p in pred)
        idx, wt = system(e, o, u, w, ring_j, pb, scan, *dims)  # [vb, K, Nj, 8]
        return add_cells(acc, idx, fb[:, :, None, None] * wt), None

    xs = (f.reshape(-1, vb, k), cand.reshape(-1, vb, k), pos.reshape(-1, vb, pos.shape[-1]))
    acc, _ = jax.lax.scan(step, jnp.zeros(n_cells, f.dtype), xs)
    return acc


@partial(jax.jit, static_argnames=("dims", "vb"))
def backward(
    r: jax.Array, cand: jax.Array, pred: tuple, ring_j: jax.Array, pos: jax.Array, scan: dict, dims: tuple, vb: int
) -> jax.Array:
    """Back-project a histogram onto each voxel's candidates: ``A^T r``.

    Parameters
    ----------
    r
        [n_cells] histogram (e.g. the ratio of data to prediction)
    cand
        [Nv, K] orientation indices, Nv a multiple of vb
    pred, ring_j, pos, scan, dims, vb
        See :func:`forward`

    Returns
    -------
    jax.Array
        [Nv, K]
    """
    k = cand.shape[1]

    def one(ch: tuple) -> jax.Array:
        cb, pb = ch
        e, o, u, w = (p[cb] for p in pred)
        idx, wt = system(e, o, u, w, ring_j, pb, scan, *dims)
        return jnp.sum(wt * take_cells(r, idx), (2, 3))

    return jax.lax.map(one, (cand.reshape(-1, vb, k), pos.reshape(-1, vb, pos.shape[-1]))).reshape(-1, k)


@jax.jit
def step_decrease(f: jax.Array, f_new: jax.Array, norm: jax.Array) -> jax.Array:
    """First-order decrease of the deviance along one MLEM update ``f -> f_new``: ``2 sum norm (f_new - f)^2 / f``.

    ``norm`` is the update's ``A^T 1``. The update is ``M^-1`` times the log-likelihood's gradient in the metric
    ``M = diag(norm / f)``, so this is the deviance's directional derivative along it, with the sign changed
    (theory page, likelihood: lik-converged): a sum of non-negative terms, with none of the cancellation of a
    difference of two deviances. Occupancies at 0 stay at 0 and add nothing.
    """
    df = f_new - f
    return 2.0 * jnp.sum(jnp.where(f > 0, norm * df * df / jnp.where(f > 0, f, 1.0), 0.0))


def remaining_deviance(delta0: float, delta1: float) -> float:
    """Estimate how much further the deviance falls, from two consecutive MLEM updates' :func:`step_decrease`.

    Near the optimum a mode contracted by rho per update has ``delta1 / delta0 = rho^2`` and has
    ``delta1 / (2 (1 - rho))`` of deviance left after the second update (theory page, likelihood: lik-converged).
    Infinite while the decrease does not fall (rho >= 1). An estimate, not a bound: with several modes, rho is a
    weighted mean of theirs, and the slowest is underestimated.
    """
    if delta1 <= 0.0:
        return 0.0
    if delta0 <= 0.0 or delta1 >= delta0:
        return float("inf")
    return delta1 / (2.0 * (1.0 - (delta1 / delta0) ** 0.5))


@jax.jit
def _squarem_point(f: jax.Array, f1: jax.Array, f2: jax.Array, step_max: float) -> tuple[jax.Array, jax.Array]:
    """SQUAREM's extrapolation from f and two MLEM steps f1, f2 (r = f1 - f and v = f2 - 2 f1 + f fused, not stored)."""
    nr = jnp.sqrt(jnp.sum((f1 - f) ** 2))
    nv = jnp.sqrt(jnp.sum((f2 - 2.0 * f1 + f) ** 2))
    a = jnp.clip(-nr / jnp.maximum(nv, 1e-30), -step_max, -1.0)  # never shorter than plain MLEM
    # not below 1e-3 of f2: MLEM multiplies, so an occupancy at 0 could never come back
    return jnp.maximum(f - 2.0 * a * (f1 - f) + a * a * (f2 - 2.0 * f1 + f), 1e-3 * f2), a


def _next_cap(cap: float, refused: float, length: float, taken: bool) -> tuple[float, float]:
    """SQUAREM's cap on the step length -a after a step of ``length``, and the refused length it remembers.

    A refused step caps the next at a quarter of it, and is remembered. A step taken at the cap raises the cap 4 x, but
    at most to the geometric mean of the cap and the remembered length, which doubles at each such step so that an old
    refusal fades. Below the cap nothing changes. Raising the cap straight back 4 x went back to the length just refused,
    every second iteration (theory page, likelihood: SQUAREM's safeguards).
    """
    if not taken:
        return max(1.0, length / 4), length
    if length >= cap * (1 - 1e-6):
        return min(4 * cap, (cap * refused) ** 0.5), 2 * refused
    return cap, refused


def squarem(
    step: Callable, f: jax.Array, n_iter: int | None = None, log: Callable = print, label: str = "MLEM",
    callback: Callable | None = None, rtol: float = RTOL,
) -> tuple[jax.Array, dict]:  # fmt: skip
    """Iterate an MLEM update ``step``, accelerated by SQUAREM, until it converges (or ``n_iter`` iterations, if given).

    Each iteration is a SQUAREM step (Varadhan and Roland, 2008) [1]_: two MLEM updates f1, f2
    from f; the point ``f - 2 a r + a^2 v`` with ``r = f1 - f``, ``v = f2 - 2 f1 + f`` and ``a = -norm(r) / norm(v)``
    (at most -1: never shorter than plain MLEM), kept above 1e-3 f2 (MLEM multiplies: an occupancy at 0 could never
    come back); and one more MLEM update from there. If the point fits worse than f1, f2 is kept instead, so the
    deviance never rises. After a step is refused, the step length -a is capped (:func:`_next_cap`): at a quarter of
    the refused step, raised after a step taken at the cap but not straight back to the refused length. Uncapped, near convergence -a grew to
    50-60 (the point f + 100 r + 2500 v, wrecked by the clamp): every step was refused, a third of each iteration
    wasted, and the next proposed as long a step again (Renk_a of ihma936: iterations 6-10 of 10 all refused). An
    iteration costs 3 MLEM updates and goes about as far as 10 or more. It holds at most four copies of f at once. Used
    by the voxel fit (:func:`mlem`) and the global orientation fit (:func:`anri.index.orientations.fit`).

    Convergence: the two plain MLEM updates of each iteration give the deviance still to fall,
    :func:`remaining_deviance` of their :func:`step_decrease`. The fit stops once that is at most ``rtol`` times the
    deviance, and the deviance fell by at most as much (or 8 float32 ulps of it) over the iteration, on two
    iterations running (the estimate alone can be fooled: the first iteration after a start sees only the fast modes,
    and SQUAREM's alternating steps make it swing). Relative, so that it means the same in any units of the data
    (theory page, likelihood: lik-scale, lik-fall). Stopping at ``n_iter`` first is a filter, reported as not
    converged; ``n_iter`` is a guard on cost.

    Parameters
    ----------
    step
        One MLEM update: ``step(f) -> (f_new, deviance of f, step_decrease(f, f_new, A^T 1))``, both floats on the host
    f
        Starting occupancies (any shape)
    n_iter
        At most this many SQUAREM iterations (3 MLEM updates each); None: until converged
    log
        Progress messages, one per iteration: its SQUAREM step length, whether the step was taken, the deviance, and
        the estimated deviance still to fall
    label
        Name of the fit in the messages
    callback
        Called as ``callback(iteration, f, deviance)`` after each iteration (1, 2, ...), with the deviance before its
        last MLEM update, e.g. to record the fit's progress
    rtol
        Stop once the estimated deviance still to fall is at most this times the deviance; 0: run all ``n_iter``
        (unless exactly converged), and with ``n_iter`` None, until exactly converged

    Returns
    -------
    f: jax.Array
        The occupancies
    info: dict
        "iterations" run, "remaining" (the estimated deviance still to fall after the last; inf if none ran or the
        decrease did not fall), "deviance" (after the last), "converged" (remaining <= rtol x deviance, twice)

    References
    ----------
    .. [1] Varadhan, R., Roland, C., 2008. Simple and globally convergent methods for accelerating the convergence of
       any EM algorithm. Scandinavian Journal of Statistics 35, 335–353.
       https://doi.org/10.1111/j.1467-9469.2007.00585.x
    """
    step_max, refused = float("inf"), float("inf")  # no cap until a step is refused
    remaining, it, below, dev, dev_prev = float("inf"), 0, 0, float("inf"), float("inf")
    while n_iter is None or it < n_iter:
        it += 1
        f1, _, delta0 = step(f)
        f2, dev1, delta1 = step(f1)
        remaining = remaining_deviance(delta0, delta1)  # at f1: f ends no worse than f2 or fn, each below f1
        fx, a = _squarem_point(f, f1, f2, step_max)
        del f1  # at most 4 copies of the occupancies at once
        fn, devx, _ = step(fx)
        del fx
        taken = devx <= dev1
        f, dev = (fn, devx) if taken else (f2, dev1)  # never worse than plain MLEM
        del fn, f2
        if callback is not None:
            callback(it, f, dev)
        # every iteration: the deviances are on the host already, and a is a scalar computed before devx
        length = float(-a)
        log(f"  {label} {it} (SQUAREM step {length:.1f}{'' if taken else ', not taken'}): deviance {dev:.6g}, "
            f"~{remaining:.3g} to go")  # fmt: skip
        # the estimate, twice running (the first iteration after a start sees the fast modes only), and the deviance's
        # own fall over the iteration, to within rtol of it or its float32 resolution (8 ulps: lik-fall)
        target = rtol * abs(dev)
        fell = dev_prev - dev
        settled = fell <= max(target, 8.0 * float(np.spacing(np.float32(abs(dev)))))
        dev_prev = dev
        below = below + 1 if (remaining <= target and settled) else 0
        if below >= 2:
            break
        step_max, refused = _next_cap(step_max, refused, length, taken)
    return f, {"iterations": it, "remaining": remaining, "deviance": dev, "converged": below >= 2}


def convergence_message(label: str, info: dict, rtol: float) -> str:
    """One line on how a :func:`squarem` fit ended, for the log (and so the stage's provenance)."""
    rel = info["remaining"] / max(abs(info["deviance"]), 1e-30)
    if info["converged"]:
        return (f"{label}: converged in {info['iterations']} iterations (~{info['remaining']:.3g} of deviance "
                f"{info['deviance']:.6g} to go, {rel:.2g} of it <= {rtol:g})")  # fmt: skip
    return (
        f"{label}: NOT converged after {info['iterations']} iterations (~{info['remaining']:.3g} of deviance "
        f"{info['deviance']:.6g} to go, {rel:.2g} of it; rtol {rtol:g}): stopped early, a filter; raise the iterations"
    )


def mlem(
    d: jax.Array, cand: jax.Array, pred: tuple, ring_j: jax.Array, pos: jax.Array, scan: dict, dims: tuple,
    f0: jax.Array, n_iter: int | None, vb: int, log: Callable = print, censor: float = 0.0, callback: Callable | None = None,
    saturated: jax.Array | None = None, rtol: float = RTOL, bg: jax.Array | None = None,
) -> tuple[jax.Array, dict]:  # fmt: skip
    """Fit occupancies by MLEM (``f <- f A^T(d / (A f + b)) / A^T 1``), accelerated by SQUAREM (:func:`squarem`).

    MLEM is the EM algorithm of emission tomography (Shepp and Vardi, 1982 [1]_; Lange and Carson, 1984 [2]_).

    An iteration costs 3 MLEM updates and goes about as far as 10 or more: thin features (twins one or two voxels
    thick) converge long after the deviance flattens. Empty bins are censored above ``censor`` (counts per bin,
    :func:`censored_ratio`); 0 for plain Poisson.

    Parameters
    ----------
    d
        [n_cells] histogram
    cand, pred, ring_j, pos, scan, dims, vb
        See :func:`forward`
    f0
        [Nv, K] starting occupancies
    n_iter
        At most this many SQUAREM iterations (3 MLEM updates each); None: until converged (:func:`squarem`)
    log
        Progress messages
    censor
        Empty bins censored above this many counts per bin
    callback
        See :func:`squarem`
    saturated
        Indices of the bins holding a saturated pixel, censored from above (:func:`censored_ratio`)
    rtol
        Convergence: the estimated deviance still to fall, relative to the deviance (:func:`squarem`)
    bg
        [n_cells] a known background b, added to the model (raw frames: :eq:`lik-background`); None: none

    Returns
    -------
    f: jax.Array
        [Nv, K] occupancies
    info: dict
        How the fit ended (:func:`squarem`)

    References
    ----------
    .. [1] Shepp, L.A., Vardi, Y., 1982. Maximum likelihood reconstruction for emission tomography. IEEE Transactions on
       Medical Imaging 1, 113–122. https://doi.org/10.1109/TMI.1982.4307558
    .. [2] Lange, K., Carson, R., 1984. EM reconstruction algorithms for emission and transmission tomography. Journal
       of Computer Assisted Tomography 8, 306–316.
    """
    n_cells = d.shape[0]
    norm = jnp.maximum(backward(jnp.ones(n_cells, d.dtype), cand, pred, ring_j, pos, scan, dims, vb), 1e-30)

    def step(f: jax.Array) -> tuple:  # one MLEM update; the deviance it started from, and its decrease (one transfer)
        mu = forward(f, cand, pred, ring_j, pos, scan, dims, n_cells, vb)
        mu = mu if bg is None else mu + bg
        f_new = f * backward(censored_ratio(d, mu, censor, saturated), cand, pred, ring_j, pos, scan, dims, vb) / norm
        dev, dec = np.asarray(jnp.stack([deviance(d, mu, censor, saturated), step_decrease(f, f_new, norm)]))
        return f_new, float(dev), float(dec)

    return squarem(step, f0, n_iter, log, callback=callback, rtol=rtol)


@partial(jax.jit, static_argnames=("k2",))
def _inherit(near9: jax.Array, f_c: jax.Array, cand_c: jax.Array, k2: int) -> tuple:
    def one(nb: jax.Array) -> tuple:
        c, w = cand_c[nb].ravel(), f_c[nb].ravel()  # the neighbourhood's candidates and coarse occupancies
        own = jnp.arange(c.size) < cand_c.shape[1]  # entries of the nearest coarse voxel (nb[0]), which holds the voxel
        o = jnp.argsort(c)
        c, w, own = c[o], w[o], own[o]
        dup = jnp.concatenate([jnp.array([False]), c[1:] == c[:-1]])
        seg = jnp.cumsum(~dup) - 1  # which orientation each entry is, in sorted order
        w_max = jax.ops.segment_max(w, seg, num_segments=c.size)[seg]  # its largest occupancy in any neighbour
        w_own = jax.ops.segment_sum(jnp.where(own, w, 0.0), seg, num_segments=c.size)  # in the nearest, per orientation
        # the nearest coarse voxel's orientations first, then the neighbours' (boundaries the coarse fit misplaced)
        key = w_max + jnp.where(w_own[seg] > 0, jnp.max(w) + 1.0, 0.0)
        v, i = jax.lax.top_k(jnp.where(dup | (c < 0), -jnp.inf, key), k2)  # each orientation once, no empty slot
        ok = v > -jnp.inf  # fewer than k2 orientations in the neighbourhood: -1
        taken = jnp.zeros(c.size, bool).at[seg[i]].max(ok)  # max: an unused slot may point at a taken one's duplicate
        lost = jnp.sum(jnp.where(taken, 0.0, w_own)) / jnp.maximum(jnp.sum(w_own), 1e-30)
        return jnp.where(ok, c[i], -1), jnp.where(ok, w_max[i], 0.0), lost

    return jax.vmap(one)(near9)


def inherit_candidates(
    pos: ArrayLike, pos_c: ArrayLike, f_c: ArrayLike, cand_c: ArrayLike, k2: int, vb: int = 1 << 14
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidates for fine voxels from a coarse fit: what the nearest coarse voxel and its 8 neighbours occupied.

    Parameters
    ----------
    pos
        [Nv, 3] fine voxel positions
    pos_c
        [Nc, 3] coarse voxel positions
    f_c, cand_c
        [Nc, K] coarse occupancies and orientation indices (-1: none)
    k2
        Candidates per fine voxel: first the nearest coarse voxel's orientations (it holds the fine voxel), then the
        neighbours', each group the most occupied first (an orientation in several neighbours by its largest
        occupancy). Ranking by occupancy alone let a neighbour's main grain push out the voxel's own minor ones
    vb
        Fine voxels per call (padded: one compile)

    Returns
    -------
    cand, f0: np.ndarray
        [Nv, k2] orientation indices, each once (-1 in the last slots where the neighbourhood holds fewer than k2),
        and each one's largest occupancy in the neighbourhood (0 for an empty slot): starting occupancies for
        :func:`fit_occupancy`'s given
    lost: np.ndarray
        [Nv] the share of the nearest coarse voxel's occupancy on orientations that did not fit in k2
    """
    from scipy.spatial import KDTree

    pos = np.asarray(pos)[:, :2]
    pos_c = np.asarray(pos_c)[:, :2]
    tree = KDTree(pos_c)  # the 9 nearest by a tree: sorting every distance was minutes on big maps
    n9 = min(9, len(pos_c))
    f_c, cand_c = jnp.asarray(f_c), jnp.asarray(cand_c)
    vb = min(vb, len(pos))
    cs, fs, ls = [], [], []
    for s0 in range(0, len(pos), vb):
        _, near = tree.query(pos[s0 : s0 + vb], k=n9)
        near = np.asarray(near, np.int32).reshape(-1, n9)
        n = len(near)
        c, f, lost = _inherit(jnp.asarray(np.pad(near, ((0, vb - n), (0, 0)))), f_c, cand_c, k2)
        cs.append(np.asarray(c)[:n])
        fs.append(np.asarray(f)[:n])
        ls.append(np.asarray(lost)[:n])
    return np.concatenate(cs), np.concatenate(fs).astype(np.float32), np.concatenate(ls)


def coarse_positions(pos: ArrayLike, step: float) -> np.ndarray:
    """Return the voxels of a grid of the given step that lie within 0.75 of a step of any of the given voxels.

    The grid is :func:`anri.geom.scan.recon_positions`'s, centred on the rotation axis, wide enough to cover pos.

    Parameters
    ----------
    pos
        [Nv, 3] voxel positions (e.g. the fit's voxels in the mask)
    step
        The coarse grid's step

    Returns
    -------
    np.ndarray
        [Nc, 3] positions
    """
    from scipy.spatial import KDTree

    xy = np.asarray(pos)[:, :2]
    n = 2 * int(np.ceil(float(np.abs(xy).max()) / step)) + 3
    grid = np.asarray(recon_positions(n, step), np.float32)
    dist, _ = KDTree(xy).query(grid[:, :2])
    return grid[dist <= 0.75 * step]


def fit_occupancy(
    H: ArrayLike,
    pred: tuple,
    ring_j: ArrayLike,
    pos: ArrayLike,
    scan: dict,
    dims: tuple,
    k: int = 128,
    n_iter: int | None = MAX_ITER,
    block_bytes: float = 1e9,
    qc: int = 16,
    log: Callable = print,
    return_model: bool = False,
    censor: float = 0.0,
    callback: Callable | None = None,
    absorb: tuple | None = None,
    saturated: ArrayLike | None = None,
    given: tuple | None = None,
    rtol: float = RTOL,
    price_rounds: int | None = None,
    price_eps: float = 1e-4,
    bg: ArrayLike | None = None,
) -> tuple:
    """Fit sparse occupancies: candidates per voxel, then MLEM until it converges.

    Parameters
    ----------
    H
        [n_cells] histogram, rows last
    pred
        (eta, om, use, w), each [Nq, Nj] with Nq a multiple of qc
    ring_j
        [Nj] ring of each prediction
    pos
        [Nv, 3] voxel positions
    scan, dims
        Rows and (b_e, b_o, n_e, n_o) of the histogram, plus n_beam for a beam profile (:func:`system`,
        :func:`beam_rows`)
    k
        Candidates per voxel (at most the number of orientations; fewer orientations, fewer candidates)
    n_iter
        At most this many SQUAREM iterations per fit (:func:`mlem`); None: until converged
    block_bytes
        Memory for one block of voxels' system entries
    qc
        Orientations per chunk in passes over every orientation
    return_model
        Also return the fitted histogram ``A f``, e.g. to compare with the data row by row
    censor
        Empty bins censored above this many counts per bin in the MLEM (:func:`censored_ratio`); 0: plain MLEM
    callback
        Passed to the fit's :func:`mlem` (not to the refits after pricing, whose iterations would restart at 1):
        ``callback(iteration, f, deviance)`` after each iteration, f over the fitted voxels padded to whole blocks (the
        first ``len(pos)`` are the voxels)
    absorb
        ``(sample_map, step)``: model absorption along the incoming and diffracted paths through the sample, a [n, n]
        map of the fraction of each voxel it fills (reconstruction order, voxels of ``step``), with ``scan["mu"]``
        (1 / the units of step) and ``scan["ring_tth"]`` (degrees). The occupancies are then free of absorption
    saturated
        Indices of the bins holding a saturated pixel, censored from above in the MLEM (:func:`censored_ratio`)
    given
        ``(f0, cand)``, each [Nv, k]: each voxel's own candidates (-1 for an empty slot) and starting occupancies,
        instead of picking them (k is then not used), e.g. from :func:`inherit_candidates`
    rtol
        Convergence: the estimated deviance still to fall, relative to the deviance (:func:`squarem`); how the fit
        ended is logged
    price_rounds
        None: no pricing. Otherwise, after the fit, price every orientation (:func:`price`), add each voxel's
        violators and resume the fit, up to this many times, then price once more: the log says whether the
        certificate holds (theory page, coarse to fine: ls-kkt). 0: the certificate only. Each round adds
        PRICE_NEW empty slots per voxel, so a candidate the fit still uses is never pushed out; at the end the slots
        are cut back to what the fullest voxel holds, so the returned k may be larger than given
    bg
        [n_cells] a known background, as H (raw frames): in the model, the candidates' start and pricing
        (:eq:`lik-background`); the returned model includes it
    price_eps
        The certificate's precision (:func:`price`): no orientation outside the candidates could lower the deviance by
        more than 2 price_eps per photon it explains
    log
        Progress messages

    Returns
    -------
    f, cand: np.ndarray
        [Nv, k] occupancies and orientation indices
    model: np.ndarray
        [n_cells] the fitted histogram, if return_model
    """
    H, ring_j, pos = jnp.asarray(H), jnp.asarray(ring_j), np.asarray(pos, np.float32)
    nv = len(pos)
    if pred[0].shape[0] == 0:
        msg = "no orientations to fit"
        raise ValueError(msg)
    k = given[1].shape[1] if given is not None else min(k, pred[0].shape[0])  # top_k needs k <= the orientations
    sat = None if saturated is None or np.size(saturated) == 0 else jnp.asarray(saturated, jnp.int32)
    bg = None if bg is None else jnp.asarray(bg, H.dtype)

    def with_edges(p: np.ndarray) -> np.ndarray:  # positions followed by their edge distances (see system)
        if absorb is None:
            return p
        D = edge_distances(jnp.asarray(absorb[0], jnp.float32), absorb[1], jnp.asarray(p[:, :2]))
        return np.concatenate([p, np.asarray(D)], 1)

    t0 = time.perf_counter()
    pos = with_edges(pos)
    if absorb is not None:
        log(
            f"absorption: mu {float(scan['mu']):.3g}; paths to the sample's edge for {nv} voxels x {pos.shape[1] - 3} "
            f"directions: {time.perf_counter() - t0:.1f} s"
        )
    n_j = pred[0].shape[1]
    n_corners = 4 * dims[4] if len(dims) > 4 and dims[4] > 0 else 8
    vb_all, vb = block_voxels(qc, n_j, block_bytes, n_corners), block_voxels(k, n_j, block_bytes, n_corners)
    vbp = max(vb_all, vb)
    pos_p = pad_voxels(pos, vbp)
    t0 = time.perf_counter()
    if given is not None:
        cand_g = np.full((len(pos_p), k), -1, np.int32)
        f_g = np.zeros((len(pos_p), k), np.float32)
        cand_g[:nv], f_g[:nv] = given[1], given[0]
        log(f"candidates: given, {(cand_g[:nv] >= 0).sum(1).mean():.0f} of {k} per voxel on average")
        # an empty slot: orientation 0 at zero occupancy, which MLEM's multiplicative update keeps at zero
        f0, cand = jnp.asarray(np.where(cand_g >= 0, f_g, 0.0)), jnp.asarray(np.maximum(cand_g, 0))
    else:
        log(f"candidates: {nv} voxels x {pred[0].shape[0]} orientations, the top {k} per voxel")
        f0, cand = candidates(H, pred, ring_j, pos_p, scan, dims, k, vb_all, qc=qc, log=log, bg=bg)
    log(f"candidates: {time.perf_counter() - t0:.1f} s")
    t0 = time.perf_counter()
    f, info = mlem(H, cand, pred, ring_j, pos_p, scan, dims, f0, n_iter, vb, log=log, censor=censor,
                   callback=callback, saturated=sat, rtol=rtol, bg=bg)  # fmt: skip
    log(convergence_message("MLEM", info, rtol))
    log(f"MLEM {info['iterations']} iterations: {time.perf_counter() - t0:.1f} s")
    k_fit = cand.shape[1]
    for rnd in range(-1 if price_rounds is None else price_rounds + 1):
        t0 = time.perf_counter()
        mu = forward(f, cand, pred, ring_j, pos_p, scan, dims, H.shape[0], vb)
        mu = mu if bg is None else mu + bg
        if rnd < (price_rounds or 0):  # room for the additions: a candidate the fit still uses is never pushed out
            f = jnp.concatenate([f, jnp.zeros((f.shape[0], PRICE_NEW), f.dtype)], 1)
            cand = jnp.concatenate([cand, jnp.zeros((cand.shape[0], PRICE_NEW), cand.dtype)], 1)
        cand_n, f_n, stats = price(H, mu, f, cand, pred, ring_j, pos_p, scan, dims, vb_all, qc=qc, censor=censor,
                                   saturated=sat, eps=price_eps, background=bg is not None)  # fmt: skip
        last_pass = rnd == price_rounds
        msg = price_message(stats, price_eps)
        if last_pass and stats["added"]:
            msg = msg.replace(f"{stats['added']} added", f"{stats['added']} would be added (no rounds left)")
        log(msg + f": {time.perf_counter() - t0:.1f} s")
        if not info["converged"]:
            log("pricing: the fit had not converged, so the certificate does not apply")
        if stats["added"] == 0 or last_pass:
            break
        t0 = time.perf_counter()
        # no callback: it records the first fit's iterations, and these would restart at 1
        f, info = mlem(H, cand_n, pred, ring_j, pos_p, scan, dims, f_n, n_iter, vb, log=log, censor=censor,
                       saturated=sat, rtol=rtol, bg=bg)  # fmt: skip
        cand = cand_n
        log(convergence_message(f"MLEM after pricing {rnd + 1}", info, rtol) + f": {time.perf_counter() - t0:.1f} s")
    if cand.shape[1] > k_fit:  # each voxel's occupied slots first; keep as many columns as the fullest voxel needs
        order = jnp.argsort(-f, 1)
        f, cand = jnp.take_along_axis(f, order, 1), jnp.take_along_axis(cand, order, 1)
        held = f[:nv] >= PRICE_DROP * jnp.sum(f[:nv], 1, keepdims=True)  # MLEM never sets an occupancy exactly to 0
        k_keep = max(k_fit, int(jnp.max(jnp.sum(held, 1))))  # the voxels, not the blocks' padding
        f, cand = f[:, :k_keep], cand[:, :k_keep]
        log(f"pricing: {k_keep} candidate slots per voxel (from {k_fit})")
    if return_model:
        mu = forward(f, cand, pred, ring_j, pos_p, scan, dims, H.shape[0], vb)
        mu = mu if bg is None else mu + bg
        return np.asarray(f)[:nv], np.asarray(cand)[:nv], np.asarray(mu)
    return np.asarray(f)[:nv], np.asarray(cand)[:nv]
