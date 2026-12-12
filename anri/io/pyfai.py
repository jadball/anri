"""Read pyFAI's geometry (PONI files) and detector files as anri's tables, and write them back.

Reading is :eq:`par-pyfai`, writing :eq:`par-pyfai-write`.

pyFAI itself is needed only for a PONI file naming one of pyFAI's own detector classes without its pixel sizes and
shape; a generic ``Detector``, a ``NexusDetector`` file and a spline are read here, and written without pyFAI. A
distortion file is not read on import: the detector's table points to it (:func:`anri.io.spatial.read`).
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
from anri.io.spatial import FLIPS as _FLIPS  # the orientations' flips of (slow, fast): par-pyfai
from anri.maths.utils import float64

# pyFAI's (t_1, t_2, t_3) to anri's lab (t_3, -t_2, t_1): par-pyfai's M, its own inverse
_TO_LAB = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
_KEYS = ("y_center", "y_size", "tilt_y", "z_center", "z_size", "tilt_z", "tilt_x", "distance", "o11", "o12", "o21", "o22")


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
    return _TO_LAB @ R3 @ R2 @ R1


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
    if spatial is not None and spatial["kind"] == "spline" and info["orientation"] != 3:
        msg = (f"{path}: a spline with orientation {info['orientation']}: only orientation 3 is read (a corner file "
               "is read in any, in pyFAI's frame: the theory page, 'Distortion, then the flip')")  # fmt: skip
        raise ValueError(msg)
    offset = 0.5  # where pyFAI's pixel d is, less d, in pixels: an undistorted pixel's or a spline's centre
    if spatial is not None and spatial["kind"] == "nexus":
        if centre_offset is None:
            msg = (f"{path}: its detector file {spatial['file']} has pixel corners: give their centre_offset (0.5 in "
                   "pyFAI's convention, 0 in ID11's newSpatial.h5)")  # fmt: skip
            raise ValueError(msg)
        offset = spatial["centre_offset"] = float(centre_offset)
        spatial["orientation"] = info["orientation"]  # the orientation pyFAI applies to the file (par-pyfai-oriented)
    flip = _FLIPS[info["orientation"]]
    if spatial is not None and spatial["kind"] == "nexus":  # in orientation 3, a flipped detector runs backwards
        from anri.io import spatial as _spatial

        flip = _spatial.corner_flips(spatial["file"], spatial["group"], info["orientation"])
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


def write_poni(tables: dict, detector: str, path: str) -> str:
    """Write one detector of anri's tables as a PONI file (version 2.1), its distortion as pyFAI's corners.

    The inverse of :func:`read_poni` (:eq:`par-pyfai-write`): of the orientations that put the detector in front of
    the sample, the one that turns least. A detector with a distortion map (``spatial``) becomes a ``NexusDetector``
    file beside the PONI file, ``<stem>_corners.h5``, of orientation 3, in raw order with that orientation's flips in
    its coordinates (:eq:`par-pyfai-raw`; pyFAI's pixel centres and its split pixels agree only so), with pixel
    centres at d + 1/2 (read it back with ``centre_offset=0.5``), named by its absolute path (pyFAI opens it from the
    working directory); without one, a generic ``Detector``. Neither file is overwritten.

    Parameters
    ----------
    tables
        ``detector`` (and ``beam.wavelength``, if the file is to give one), its paths absolute, as
        :func:`anri.io.params.load` or :func:`read_poni` gives them
    detector
        The detector table to write
    path
        The PONI file to write

    Returns
    -------
    str
        ``path``
    """
    from anri.io import spatial

    table = tables["detector"][detector]
    corner_path = os.path.splitext(os.path.abspath(path))[0] + "_corners.h5"
    for p in (path, *([corner_path] if table.get("spatial") else [])):
        if os.path.exists(p):
            msg = f"{p} exists: not overwritten"
            raise FileExistsError(msg)
    pars = _params.detector_pars(table)
    n1, n2 = (int(x) for x in table["shape"])
    with float64():
        tr = _detector.detector_transforms(*[float(pars[k]) for k in _KEYS])
        s_step, f_step, origin = (np.asarray(v, np.float64) for v in _detector.detector_basis_vectors_lab(*tr))
    p1, p2 = float(pars["z_size"]) * 1e-6, float(pars["y_size"]) * 1e-6
    best = None
    for orientation, flip in _FLIPS.items():
        sgn = [-1.0 if x else 1.0 for x in flip]
        e1 = sgn[0] * (_TO_LAB.T @ s_step) / (1e6 * p1)
        e2 = sgn[1] * (_TO_LAB.T @ f_step) / (1e6 * p2)
        R = np.stack([e1, e2, np.cross(e1, e2)], 1)
        u = R.T @ (_TO_LAB.T @ origin) / 1e6
        if u[2] > 0 and (best is None or np.trace(R) > np.trace(best[1])):
            best = (orientation, R, u, flip)
    orientation, R, u, flip = best  # ty: ignore[not-iterable]
    k = [n - 1.0 if x else 0.0 for n, x in zip((n1, n2), flip)]
    poni1, poni2, dist = float((k[0] + 0.5) * p1 - u[0]), float((k[1] + 0.5) * p2 - u[1]), float(u[2])
    r2 = math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
    r1 = math.atan2(-float(R[2, 1]), float(R[2, 2]))
    r3 = math.atan2(float(R[1, 0]), float(R[0, 0]))
    if table.get("spatial"):
        dx, dy = spatial.read(table["spatial"], shape=(n1, n2))
        _write_corners(corner_path, detector, dx, dy, (p1, p2), flip)
        name, config = "NexusDetector", {"filename": corner_path, "orientation": 3}  # the flips are in the corners
    else:
        name, config = "Detector", {"pixel1": p1, "pixel2": p2, "max_shape": [n1, n2], "orientation": orientation}
    lines = [f"# written by anri from the detector table {detector!r} (par-pyfai-write)",
             "# Nota: C-Order, 1 refers to the Y axis, 2 to the X axis", "poni_version: 2.1", f"Detector: {name}",
             f"Detector_config: {json.dumps(config)}", f"Distance: {dist!r}", f"Poni1: {poni1!r}",
             f"Poni2: {poni2!r}", f"Rot1: {r1!r}", f"Rot2: {r2!r}", f"Rot3: {r3!r}"]  # fmt: skip
    if "wavelength" in tables.get("beam", {}):
        lines.append(f"Wavelength: {float(_params.wavelength(tables['beam']['wavelength'], 'angstrom')) * 1e-10!r}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def _write_corners(path: str, name: str, dx: np.ndarray, dy: np.ndarray, pixel: tuple, flip: tuple) -> None:
    """Write raw maps as a NexusDetector file of orientation 3 in raw order, the flips in its coordinates (:eq:`par-pyfai-raw`)."""
    import datetime

    n1, n2 = dx.shape
    s, f = np.mgrid[0:n1, 0:n2].astype(np.float64)
    u1, u2 = s + dy.astype(np.float64), f + dx.astype(np.float64)  # raw pixels, displaced
    corners = np.zeros((n1, n2, 4, 3))
    w1 = n1 - 1.0 - u1 if flip[0] else u1  # pyFAI's coordinate phi(d + Delta) of each raw pixel
    w2 = n2 - 1.0 - u2 if flip[1] else u2
    for c, (a, b) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):  # pyFAI's corner order: the pixel spans [w, w + 1]
        corners[:, :, c, 1], corners[:, :, c, 2] = (w1 + a) * pixel[0], (w2 + b) * pixel[1]
    with h5py.File(path, "w") as h:
        h.attrs["NX_class"], h.attrs["default"] = "NXroot", "entry_0000"
        e = h.create_group("entry_0000")
        e.attrs["NX_class"] = "NXentry"
        e["start_time"] = datetime.datetime.now(datetime.timezone.utc).isoformat()  # pyFAI looks for entries by it
        e["program_name"] = "anri"
        sub = e.create_group("pyFAI")
        sub.attrs["NX_class"] = "NXsubentry"
        g = sub.create_group(name)
        g.attrs["NX_class"] = "NXdetector"
        g["API_VERSION"], g["CORNERS"], g["IS_FLAT"], g["IS_CONTIGUOUS"] = np.bytes_("1.2"), 4, True, False
        g["binning"], g["force_pixel"] = np.array([1, 1], np.int32), False
        g["max_shape"] = g["shape"] = np.array([n1, n2], np.int32)
        g["orientation"] = np.int32(3)
        g["pixel_size"] = np.array(pixel, np.float64)
        g["pixel_size"].attrs["unit"] = "m"
        # float32, the only type pyFAI takes; compressed as pyFAI writes it (gzip 9, shuffle, chunks of 1/16 of each
        # axis per corner and coordinate): ~30 times smaller than raw for a smooth distortion
        d = g.create_dataset("pixel_corners", data=corners.astype(np.float32), compression="gzip", compression_opts=9,
                             shuffle=True, chunks=(-(-n1 // 16), -(-n2 // 16), 1, 1))  # fmt: skip
        d.attrs["interpretation"] = "vertex"
