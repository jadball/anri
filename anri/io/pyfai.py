"""Read pyFAI's geometry (PONI files) and detector files as anri's tables (:eq:`par-pyfai`).

pyFAI itself is needed only for a PONI file naming one of pyFAI's own detector classes without its pixel sizes and
shape; a generic ``Detector``, a ``NexusDetector`` file and a spline are read here. A distortion file is not read: the
detector's table points to it (:func:`anri.io.spatial.read`).
"""

from __future__ import annotations

import importlib
import json
import math
import os

import h5py
import numpy as np

from anri.geom import detector as _detector
from anri.io import params as _params

# the orientations' flips of (slow, fast): par-pyfai
_FLIPS = {1: (True, True), 2: (True, False), 3: (False, False), 4: (False, True)}


def read_text(path: str) -> dict:
    """Read a PONI file's keys (lower case) and values (strings; ``detector_config`` as a dict)."""
    out: dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            out[key.strip().lower()] = value.strip()
    if "detector_config" in out:
        out["detector_config"] = json.loads(out["detector_config"])
    return out


def _nexus(path: str) -> dict:
    """Return a NexusDetector file's pixel sizes (metres), shape and orientation, and whether it has pixel corners."""
    with h5py.File(path, "r") as h:
        groups: list = []
        h.visititems(lambda name, obj: groups.append(name) if isinstance(obj, h5py.Group) and "pixel_size" in obj else None)
        if len(groups) != 1:
            msg = f"{path}: expected one detector group (with pixel_size), found {groups}"
            raise ValueError(msg)
        g = h[groups[0]]
        if "IS_FLAT" in g and not bool(g["IS_FLAT"][()]):
            msg = f"{path}: the detector is not flat; anri's detector is a plane (frm-det)"
            raise ValueError(msg)
        if "binning" in g and tuple(int(x) for x in g["binning"][()]) != (1, 1):
            msg = f"{path}: binned detectors are not supported"
            raise ValueError(msg)
        shape = next((tuple(int(x) for x in g[k][()]) for k in ("max_shape", "shape") if k in g), None)
        corners = "pixel_corners" in g
        if shape is None and corners:
            shape = tuple(g["pixel_corners"].shape[:2])
        if shape is None:
            msg = f"{path}: no shape and no pixel corners"
            raise ValueError(msg)
        return {"pixel": [float(x) for x in g["pixel_size"][()]], "shape": shape,
                "orientation": int(g["orientation"][()]) if "orientation" in g else 3,
                "spatial": {"kind": "nexus", "file": path, "group": groups[0]} if corners else None}  # fmt: skip


def _detector_info(poni: dict, folder: str) -> dict:
    """Return a PONI file's detector: pixel sizes (p1, p2) in metres, shape, orientation and distortion pointer.

    The shape is (slow, fast); the pointer is for :func:`anri.io.spatial.read`, or None.
    """
    name = poni.get("detector", "Detector")
    config = poni.get("detector_config", {}) or {}
    spline = next((v for v in (poni.get("splinefile"), config.get("splineFile"), config.get("splinefile"))
                   if v and str(v).lower() != "none"), None)  # fmt: skip
    spatial = None
    if spline is not None:
        spatial = {"kind": "spline", "file": os.path.abspath(os.path.join(folder, spline))}
    if "filename" in config or name.lower() == "nexusdetector":
        path = config.get("filename")
        if path is None:
            msg = "a NexusDetector without its filename"
            raise ValueError(msg)
        info = _nexus(os.path.abspath(os.path.join(folder, path)))
        if config.get("orientation"):
            info["orientation"] = int(config["orientation"])
        return info
    pixel = [config.get("pixel1", poni.get("pixelsize1")), config.get("pixel2", poni.get("pixelsize2"))]
    shape = config.get("max_shape")
    if spline is not None and shape is None:
        from anri.io import spatial as _spatial

        xmin, ymin, xmax, ymax = _spatial.read_spline(spatial["file"])["region"]  # ty: ignore[not-subscriptable]
        shape = (int(ymax - ymin), int(xmax - xmin))  # as pyFAI's Spline.getDetectorSize
    if name.lower() == "detector" and None not in pixel and shape is not None:
        return {"pixel": [float(x) for x in pixel], "shape": tuple(int(x) for x in shape),
                "orientation": int(config.get("orientation") or 3), "spatial": spatial}  # fmt: skip
    try:  # one of pyFAI's detector classes: its pixel sizes and shape are pyFAI's to say
        detectors = importlib.import_module("pyFAI.detectors")  # optional: not a dependency of anri
    except ImportError:
        msg = f"the detector {name!r} gives no pixel sizes or shape here; reading it needs pyFAI"
        raise ImportError(msg) from None
    det = detectors.detector_factory(name, config or None)
    if not getattr(det, "IS_FLAT", True):
        msg = f"the detector {name!r} is not flat; anri's detector is a plane (frm-det)"
        raise ValueError(msg)
    return {"pixel": [float(det.pixel1), float(det.pixel2)], "shape": tuple(int(x) for x in det.max_shape),
            "orientation": int(det.orientation or 3), "spatial": spatial}  # fmt: skip


def _matrix(r1: float, r2: float, r3: float) -> np.ndarray:
    """par-pyfai: R_3 R_2 R_1, then (t_1, t_2, t_3) to anri's lab (t_3, -t_2, t_1)."""
    c1, s1, c2, s2, c3, s3 = math.cos(r1), math.sin(r1), math.cos(r2), math.sin(r2), math.cos(r3), math.sin(r3)
    R1 = np.array([[1.0, 0.0, 0.0], [0.0, c1, s1], [0.0, -s1, c1]])
    R2 = np.array([[c2, 0.0, -s2], [0.0, 1.0, 0.0], [s2, 0.0, c2]])
    R3 = np.array([[c3, -s3, 0.0], [s3, c3, 0.0], [0.0, 0.0, 1.0]])
    to_lab = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    return to_lab @ R3 @ R2 @ R1


def read_poni(path: str, detector: str, centre_offset: float | None = None) -> dict:
    """Read a PONI file (versions 1 to 3) as anri's tables (:eq:`par-pyfai`), with a pointer to its distortion file.

    Parameters
    ----------
    path
        The PONI file. A detector or spline file it names is relative to the PONI file's folder
    detector
        The name of the detector table to make (``[detector.<name>]``)
    centre_offset
        For a PONI file naming a NexusDetector file with pixel corners: that file's convention (:eq:`par-spatial`;
        0.5 for pyFAI's, 0 for ID11's ``newSpatial.h5``), which places the beam centre. Required then, never guessed

    Returns
    -------
    dict
        ``beam`` (wavelength in angstrom, if the file gives one) and ``detector`` ({detector: its table,
        :func:`anri.io.params.detector_table`, with ``spatial``, the pointer :func:`anri.io.spatial.read` reads, if
        the PONI file names a distortion file})
    """
    poni = read_text(path)
    info = _detector_info(poni, os.path.dirname(os.path.abspath(path)))
    if info["orientation"] not in _FLIPS:
        msg = f"{path}: unknown orientation {info['orientation']}"
        raise ValueError(msg)
    spatial = info["spatial"]
    if spatial is not None and info["orientation"] != 3:
        msg = (f"{path}: a distortion file with orientation {info['orientation']}: pyFAI flips it twice (the "
               "theory page, 'Distortion, then the flip'); only orientation 3 is read")  # fmt: skip
        raise ValueError(msg)
    offset = 0.5  # where pyFAI's pixel d is, less d, in pixels: an undistorted pixel's or a spline's centre
    if spatial is not None and spatial["kind"] == "nexus":
        if centre_offset is None:
            msg = (f"{path}: its detector file {spatial['file']} has pixel corners: give their centre_offset (0.5 in "
                   "pyFAI's convention, 0 in ID11's newSpatial.h5)")  # fmt: skip
            raise ValueError(msg)
        offset = spatial["centre_offset"] = float(centre_offset)
    flip = _FLIPS[info["orientation"]]
    (p1, p2), (n1, n2) = info["pixel"], info["shape"]
    dist = float(poni.get("distance", poni.get("dist")))
    poni1, poni2 = float(poni["poni1"]), float(poni["poni2"])
    R = _matrix(float(poni["rot1"]), float(poni["rot2"]), float(poni["rot3"]))
    # anri's pixel (s, f): pyFAI's index along each axis (d') is affine in s and f, and pyFAI puts it at d' + offset
    sgn = np.array([-1.0 if x else 1.0 for x in flip])
    d0 = np.array([n - 1.0 if x else 0.0 for n, x in zip((n1, n2), flip)])  # d' at s = f = 0
    t0 = np.array([(d0[0] + offset) * p1 - poni1, (d0[1] + offset) * p2 - poni2, dist])
    um = 1e6
    s_step = um * R @ np.array([sgn[0] * p1, 0.0, 0.0])
    f_step = um * R @ np.array([0.0, sgn[1] * p2, 0.0])
    pars = _detector.detector_from_basis(s_step, f_step, um * R @ t0)
    table = _params.detector_table(pars, (n1, n2), "imported")
    if spatial is not None:
        table["spatial"] = spatial
    tables: dict = {"detector": {detector: table}}
    if poni.get("wavelength") not in (None, "", "None"):
        tables["beam"] = {"wavelength": _params.quantity(float(poni["wavelength"]) * 1e10, "angstrom", "imported")}
    return tables
