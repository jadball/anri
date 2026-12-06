"""The goniometer the tests use: ESRF ID11's nanoscope station (:mod:`anri.geom.instrument`), its tilts and y0 set.

Its first stages are dty (along y), the tilts tilt_y and tilt_x, and rot (about z): with tilt_y = wedge and
tilt_x = chi (degrees, anri's sign: ImageD11's wedge negated), its frame is ``W C`` below the rotation, as
:eq:`frm-stack` writes it.
"""

from __future__ import annotations

from functools import cache

import jax.numpy as jnp
from jax.typing import ArrayLike

from anri.geom import instrument


@cache
def nscope() -> dict:
    """Return the NSCOPE instrument (loaded once: do not change it)."""
    return instrument.load("ESRF_ID11_NSCOPE")


def nscope_gonio(wedge: float = 0.0, chi: float = 0.0) -> dict:
    """Return a scanning 3DXRD scan on NSCOPE (rot turned, dty moved) with these tilts, for ``gonio_frame``."""
    return {"instrument": nscope(), "omega": "rot", "dty": "dty", "offsets": {"tilt_y": wedge, "tilt_x": chi}}


def nscope_frame(wedge: ArrayLike = 0.0, chi: ArrayLike = 0.0, y0: ArrayLike = 0.0) -> dict:
    """Return the frame of NSCOPE with tilt_y = wedge and tilt_x = chi (degrees), at y0 (the dty offset -y0)."""
    return instrument.frame(nscope(), {"tilt_y": wedge, "tilt_x": chi, "dty": -jnp.asarray(y0)}, "rot", "dty")


def nscope_pars(pars: dict) -> tuple[dict, dict]:
    """Return ImageD11 parameters with wedge and chi moved to NSCOPE's stages, and that goniometer, for
    ``anri.io.imaged11.geom_from_pars(*nscope_pars(pars), y0, ...)`` (:func:`anri.io.imaged11.gonio_from_pars`)."""
    from anri.io.imaged11 import gonio_from_pars

    gonio, out = gonio_from_pars(pars, nscope(), "rot", "dty")
    return out, gonio


ROLES = {"instrument": "ESRF_ID11_NSCOPE", "omega": "rot", "dty": "dty"}  # a stage's options for a scan on NSCOPE
