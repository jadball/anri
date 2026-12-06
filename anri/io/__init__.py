"""Reading and writing files: ImageD11's formats, and the provenance of anri's own stage files.

- :mod:`anri.io.bliss`: motor positions and their units from a Bliss master file
- :mod:`anri.io.dct`: DCT's diffractometer definitions, as instruments, and its parameters (beam, axis, detectors)
- :mod:`anri.io.imaged11`: ImageD11 parameters, TensorMaps, sparse and DataSet files, read and written without
  ImageD11 where possible
- :mod:`anri.io.phases`: the phases, each a CIF (or an ImageD11 ``.par``), as one table every stage shares
- :mod:`anri.io.params`: a stage's options, from its signature to the command line, a TOML parameter file and the
  record
- :mod:`anri.io.pyfai`: pyFAI's geometry (PONI files) and detector files, as anri's tables
- :mod:`anri.io.spatial`: a detector's distortion file (pyFAI corners, EDF maps, Fit2D splines) as anri's maps
- :mod:`anri.io.provenance`: what made each stage file and from what (:func:`anri.io.provenance.show` prints it)
"""

from . import bliss, dct, imaged11, params, phases, provenance, pyfai, spatial

__all__ = ["bliss", "dct", "imaged11", "params", "phases", "provenance", "pyfai", "spatial"]
