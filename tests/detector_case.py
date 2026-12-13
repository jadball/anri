"""The detector stage's test case: a Si crystal at 72 keV on a 2048-pixel detector at 150 mm, the beam's spreads and
the point spread it is rendered with, and bright spots rendered in their windows of raw frames for
:func:`anri.calib.detector.fit_spots`. No JAX setting is changed on import."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

import anri.crystal.structure
import anri.maths.rotation
from anri.io.imaged11 import geom_from_pars
from tests.gonio import nscope_pars

PARS = {
    "y_center": 1024.0, "y_size": 75.0, "tilt_y": 0.0, "z_center": 1024.0, "z_size": 75.0, "tilt_z": 0.0,
    "tilt_x": 0.0, "distance": 150e3, "o11": -1, "o12": 0, "o21": 0, "o22": -1,
    "wavelength": 12.398419843320026 / 72.0, "wedge": 0.0, "chi": 0.0,
}  # fmt: skip
TRUE = {"bandwidth": 5e-4, "ky": 6e-5, "kz": 7e-5, "core": 0.15, "wing": 1.2, "fraction": 0.1}
SENSOR = (1 / 431.0, 750.0)


def simulate(seed: int = 0) -> tuple:
    """A random Si orientation's UBI, its fcc reflections to |h| <= 5, and a geometry with the beam's spreads."""
    rng = np.random.default_rng(seed)
    U = np.asarray(anri.maths.rotation.random_rotations(1, rng)[0])
    ubi = np.linalg.inv(U @ anri.crystal.structure.B_matrix(np.array([5.431] * 3 + [90.0] * 3)))
    hkls = np.array([h for h in np.ndindex(9, 9, 9)], float) - 4
    hkls = hkls[(np.abs(hkls).sum(1) > 0) & (np.all(hkls % 2 == 0, 1) | np.all(hkls % 2 == 1, 1))]  # fcc
    hkls = hkls[np.linalg.norm(hkls, axis=1) <= 5]
    pars, gonio = nscope_pars(PARS)
    geom = geom_from_pars(pars, gonio, 0.0, PARS["wavelength"] * TRUE["bandwidth"], TRUE["ky"], TRUE["kz"], 1e4, 1.0,
                          psf_mix=((1 - TRUE["fraction"], TRUE["core"]), (TRUE["fraction"], TRUE["wing"])),
                          sensor=SENSOR)  # fmt: skip
    return ubi, hkls, geom


def rendered_spots(n: int, length: float = 100.0, seed: int = 0) -> tuple:
    """n bright spots of :func:`simulate`'s crystal (each 10^3.5 to 10^6 counts over a background of 1 per cell, the
    brightest pixels ~10^4 to 10^5), each wholly inside its (9, 15, 15) window of 0.05 degree frames, rendered in
    float64 by the fit's own model from :data:`TRUE` and a chord of ``length`` um, with Poisson counts.

    Returns (groups, crystal, geom, row, det_shape) for :func:`anri.calib.detector.fit_spots`, and the truth.
    """
    from anri.calib import detector
    from anri.fwd.render import make_row, render_peaks, window_origins
    from anri.maths.utils import float64

    ubi, hkls, _ = simulate(1)
    pars, gonio = nscope_pars(PARS)
    geom = geom_from_pars(pars, gonio, 0.0, 0.0, 0.0, 0.0, 1e4, 1.0, sensor=SENSOR)
    det, F, S = (2048, 2048), 9, 15
    om = np.arange(-180.0, 180.0, 0.05) + 0.025
    row = make_row(om, np.zeros_like(om))
    theta = np.array([np.log(TRUE["bandwidth"]), np.log(TRUE["ky"]), np.log(TRUE["kz"]), np.log(TRUE["core"]),
                      np.log(TRUE["wing"]), np.log(TRUE["fraction"] / (1 - TRUE["fraction"])), np.log(length)])  # fmt: skip
    rng = np.random.default_rng(seed)
    with float64():
        g = {**geom, "sig_wavelength": geom["wavelength"] * TRUE["bandwidth"], "sig_ky": TRUE["ky"],
             "sig_kz": TRUE["kz"], "sig_psf": TRUE["core"]}  # fmt: skip
        ent = {"ubi": jnp.asarray(ubi)[None], "pos": jnp.zeros((1, 3)), "density": jnp.ones(1)}
        h_idx = jnp.tile(jnp.arange(len(hkls)), 2)
        br = jnp.repeat(jnp.arange(2), len(hkls))
        args = (jnp.zeros(2 * len(hkls), int), h_idx, br, ent, jnp.asarray(hkls), jnp.ones(len(hkls)), g, row)
        org = window_origins(*args, (F, S, S), det)
        captured = np.asarray(render_peaks(*args, (F, S, S), det, org)[3])
        first, slow, fast = (np.asarray(x) for x in org)
        inside = np.all((slow > 5) & (slow < det[0] - S - 5) & (fast > 5) & (fast < det[1] - S - 5), 1)
        idx = np.flatnonzero((captured > 0.95) & (first > 0) & (first < len(om) - F) & inside)[:n]
        hk, b = np.asarray(hkls)[np.asarray(h_idx)[idx]], np.asarray(br)[idx]
        origin = (first[idx], slow[idx], fast[idx])
        omega = np.asarray(row["omega_sorted"])[first[idx] + F // 2]
        d = {"ubi": jnp.asarray(ubi), "centre": jnp.zeros(3), "dty": 0.0, "geom": geom,
             "row": {k: jnp.asarray(v) for k, v in row.items()}, "knots": jnp.asarray([om.min()]), "box": False,
             "log_size": 0.0, "halo": None, "blur": False, "slow": False, "taper": None}  # the default model  # fmt: skip
        c = {"hkl": jnp.asarray(hk, float), "branch": jnp.asarray(b), "omega": jnp.asarray(omega),
             "origin": tuple(jnp.asarray(x) for x in origin)}  # fmt: skip
        n_own = len(detector.PER_SPOT)  # intensity, background, d_sc, d_fc (no omega offset: det-omega-zero)
        unit = np.zeros((len(idx), n_own))
        unit[:, 1] = -60.0  # unit intensity and no background: each spot's light in its window
        light = np.asarray(detector._model_chunk(jnp.asarray(theta), jnp.asarray(unit), d, c, (F, S, S), det)).sum(1)
        spots = np.zeros((len(idx), n_own))
        spots[:, 0] = np.log(10 ** rng.uniform(3.5, 6.0, len(idx)) / light)
        lam = np.asarray(detector._model_chunk(jnp.asarray(theta), jnp.asarray(spots), d, c, (F, S, S), det))
    counts = rng.poisson(lam.reshape(len(idx), F, S, S)).astype(float)
    groups = [{"counts": counts, "good": np.ones_like(counts, bool), "hkl": hk, "branch": b, "omega": omega,
               "origin": origin}]  # fmt: skip
    return groups, {"ubi": ubi, "centre": np.zeros(3), "dty": 0.0}, geom, row, det, {**TRUE, "length": length}
