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


def nscope_params(folder: str, pars: dict, phases: dict, dataset: str | None = None, polarisation: float | None = 1.0,
                  centre_offset: float | None = None) -> str:  # fmt: skip
    """Write ImageD11 parameters as the anri parameter file a stage reads, for a scan on NSCOPE (rot turned, dty
    moved), through ``python -m anri.io import``'s conversion (the stages read no ImageD11 file).

    Parameters
    ----------
    folder
        Where to write: ImageD11's files in ``folder/imaged11``, the parameter file as ``folder/geometry.toml``
    pars
        ImageD11 parameters (lengths in micrometres)
    phases
        Name to ImageD11 cell keys (:func:`anri.io.imaged11.cell_from_lattice`): the ``[phases]``, as ``.par`` files
    dataset
        An ImageD11 DataSet whose detector shape, distortion files, mask and y0 to import, or None
    polarisation
        The beam's ``[beam] polarisation``; None: none (for the stages that need none)
    centre_offset
        For a DataSet naming a corner file (the import's option)

    Returns
    -------
    str
        The parameter file's path
    """
    import os

    from anri.io import imaged11, params

    pj = imaged11.write_pars(os.path.join(folder, "imaged11"), pars, phases)
    tables = imaged11.import_files(pj, "um", "eiger", "ESRF_ID11_NSCOPE", "rot", "dty", dataset, centre_offset)
    if polarisation is not None:
        tables["beam"]["polarisation"] = params.quantity(polarisation, "1")
    path = os.path.join(folder, "geometry.toml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(params.dumps_tables(params.relative(tables, folder), "# a test's geometry"))
    return path
