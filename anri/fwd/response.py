"""A detector's response beyond its pixels: the sensor's K fluorescence, shared by every detector.

A photon absorbed by a K shell of the sensor may emit a K photon that is absorbed elsewhere in it (theory page,
detector: :eq:`det-halo`, :eq:`det-threshold`). The halo's shape is the same physics for a phosphor (the Frelon's
Gd2O2S) and a direct-conversion sensor (the Eiger's CdTe); only what each line contributes differs: an integrating
detector records its energy, a photon counter counts it when it reaches the threshold (:func:`line_weights`).
The renderer draws the point spread as a mixture of Gaussians (:func:`psf_mixture`, geom "psf_mix").

Numpy: kernels computed once per detector and energy, before any compiled program; the mixture in JAX.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

HALO_WIDTHS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8)
HALO_NODES = 48


def line_weights(fluorescence: dict, energy: float, threshold: float | None = None) -> tuple:
    """Return the K lines that leave a photon of ``energy`` (keV), as ((weight, absorption length um), ...).

    ``fluorescence`` as :func:`anri.io.params.response` reads it ("energy", "yield", "absorption", "edge"). Only
    lines whose element's K edge is below the energy are made. An integrating detector (``threshold`` None) records
    each by the energy it carries, weight yield times energy; a photon counter counts it where it is absorbed if it
    reaches the threshold (keV), weight yield times [E_K >= threshold] (:eq:`det-threshold`). Lines of no weight are
    left out; none left is an empty tuple.
    """
    out = []
    for e, y, a, edge in zip(fluorescence["energy"], fluorescence["yield"], fluorescence["absorption"],
                             fluorescence["edge"]):  # fmt: skip
        w = y * e if threshold is None else y * float(e >= threshold)
        if edge < energy and w > 0:
            out.append((float(w), float(a)))
    return tuple(out)


def halo_kernel(r: np.ndarray, thickness: float, absorption: float, lines: tuple, n: int = HALO_NODES) -> np.ndarray:
    """Return the in-plane density of a phosphor's reabsorbed K fluorescence about its primary photon (:eq:`det-halo`).

    Normalised to one over the plane (per um^2 at the distances ``r``, um, > 0). The primary photon is absorbed at a
    depth of the truncated exponential of mean ``absorption`` over ``thickness`` (um, normal incidence); each K line
    (``lines``: (weight, absorption length um) pairs, :func:`line_weights`) leaves isotropically and is absorbed after an
    exponential path, counted where it stops if inside the slab. n Gauss-Legendre nodes in depth and in the angle
    phi of :eq:`det-halo` (the integrand smooth in both). Numpy: a fixed kernel, computed once per detector.
    """
    r = np.atleast_1d(np.asarray(r, np.float64))
    x, w = np.polynomial.legendre.leggauss(n)
    mu = 1.0 / absorption
    z = 0.5 * thickness * (x + 1)  # depth of the primary
    pz = 0.5 * thickness * w * mu * np.exp(-mu * z) / (1 - np.exp(-mu * thickness))
    out = np.zeros_like(r)
    total = 0.0
    for share, ell in lines:
        mk = 1.0 / ell
        a = -np.arctan(z[None, :] / r[:, None])  # [r, z]
        b = np.arctan((thickness - z[None, :]) / r[:, None])
        phi = 0.5 * (b - a)[..., None] * (x + 1) + a[..., None]  # [r, z, n]
        inner = 0.5 * (b - a) * np.sum(w * np.exp(-mk * r[:, None, None] / np.cos(phi)), -1)
        out += share * np.sum(pz * mk / (4 * np.pi * r[:, None]) * inner, 1)
        kept = 1 - 0.5 * (_e2(mk * z) + _e2(mk * (thickness - z)))  # the line's reabsorbed fraction at each depth
        total += share * np.sum(pz * kept)
    return out / total


def _e2(x: np.ndarray) -> np.ndarray:
    """E2(x), the integral over c in (0, 1] of exp(-x / c): the exponential integral of order 2 (x >= 0)."""
    from scipy.special import expn

    return expn(2, np.asarray(x, np.float64))


def halo_mixture(thickness: float, absorption: float, lines: tuple, pixel: float) -> tuple:
    """Return the halo kernel (:func:`halo_kernel`) as a mixture of Gaussians: shares [m], sds [m] (pixels), error.

    Fitted, with non-negative shares (NNLS), to the kernel's encircled energy at 400 radii from 0.005 to 100 pixels,
    on the sds :data:`HALO_WIDTHS`; components with no share are dropped and the shares rescaled to sum to one. The
    error is the largest difference of the two encircled energies (:eq:`det-halo`).
    """
    from scipy.optimize import nnls

    r = np.geomspace(5e-3, 100.0, 400)  # pixels
    fine = np.geomspace(1e-4, 300.0, 20000)
    h = halo_kernel(fine * pixel, thickness, absorption, lines) * pixel**2  # per pixel^2
    ring = 0.5 * (h[1:] * fine[1:] + h[:-1] * fine[:-1]) * 2 * np.pi * np.diff(fine)
    ee = np.interp(r, fine, np.concatenate([[0.0], np.cumsum(ring)]))  # the kernel's encircled energy (1 far out)
    s = np.asarray(HALO_WIDTHS, np.float64)
    a, _ = nnls(1 - np.exp(-(r[:, None] ** 2) / (2 * s[None, :] ** 2)), ee)
    keep = a > 0
    a, s = a[keep] / a[keep].sum(), s[keep]
    err = float(np.max(np.abs((1 - np.exp(-(r[:, None] ** 2) / (2 * s[None, :] ** 2))) @ a - ee)))
    return a, s, err


def psf_mixture(core: ArrayLike, fraction: ArrayLike, wing: ArrayLike | None = None, halo: tuple | None = None) -> tuple:
    """Return the point spread as a mixture of Gaussians: (shares [k], sds [k], pixels) (:eq:`det-psf-mix`).

    A core of sd ``core`` holding 1 - fraction, and either a wing of sd ``wing`` holding ``fraction``, or the halo
    (shares [m], sds [m] from :func:`halo_mixture`) convolved with the core, holding ``fraction`` (:eq:`det-halo-psf`):
    each of its Gaussians widened to sqrt(core^2 + s_m^2). Neither: the core alone. Works on floats or traced arrays
    (the detector fit's).
    """
    core, fraction = jnp.asarray(core), jnp.asarray(fraction)
    if halo is not None:
        a, s = (jnp.asarray(x, core.dtype) for x in halo)
        return (jnp.concatenate([(1 - fraction)[None], fraction * a]),
                jnp.concatenate([core[None], jnp.sqrt(core**2 + s**2)]))  # fmt: skip
    if wing is not None:
        return jnp.stack([1 - fraction, fraction]), jnp.stack([core, jnp.asarray(wing, core.dtype)])
    return jnp.ones(1, core.dtype), core[None]


def sensor_halo(response: dict, energy: float, pixel: tuple, threshold: float | None = None) -> dict | None:
    """Return a detector's K-fluorescence halo from its parameter file's response, or None without its lines.

    ``response`` as :func:`anri.io.params.response` (its "sensor" (absorption length, thickness, um) and
    "fluorescence"); ``energy`` the beam's (keV); ``pixel`` the pixels' (y, z) sizes (um: square, the
    kernel being round); ``threshold`` a photon
    counter's lower threshold (keV), None for an integrating detector (:func:`line_weights`). The dict holds
    "lines" (:func:`line_weights`), "shares" and "sds" (:func:`halo_mixture`) and "error" (its encircled energy's).
    Refused: lines without a sensor, pixels not square, or no line made at this energy and threshold.
    """
    if response.get("fluorescence") is None:
        return None
    if response.get("sensor") is None:
        msg = "a sensor's K lines need its absorption length and thickness (the detector's sensor)"
        raise ValueError(msg)
    lines = line_weights(response["fluorescence"], energy, threshold)
    if not lines:
        msg = (f"none of the sensor's K lines (edges {sorted(set(response['fluorescence']['edge']))} keV) leaves a "
               f"{energy:.3f} keV photon" + ("" if threshold is None else f" counted above {threshold:g} keV"))
        raise ValueError(msg)
    if abs(pixel[0] - pixel[1]) > 1e-9 * pixel[0]:
        msg = f"a halo needs square pixels, not {pixel[0]} x {pixel[1]} um"
        raise ValueError(msg)
    ell, thick = response["sensor"]
    a, s, err = halo_mixture(thick, ell, lines, pixel[0])
    return {"lines": lines, "shares": a, "sds": s, "error": err}
