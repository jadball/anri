"""Read a detector's distortion file as anri's maps (:eq:`par-spatial`).

The kinds are pyFAI's NexusDetector corners, EDF maps (ImageD11's ``e2dx``, ``e2dy``, at the pixels or at their corners)
and Fit2D's splines.

A detector table points to its file (``[detector.<name>.spatial]``: ``kind``, ``file``, and ``centre_offset`` for a
corner file, with pyFAI's ``orientation`` for one in a flipped frame); :func:`read` reads it. The maps are (dx, dy) [n_slow, n_fast] in pixels: raw pixel (s, f) is at
(s + dy, f + dx) on the ideal detector, zero where undistorted.
"""

from __future__ import annotations

import os

import h5py
import numpy as np

KINDS = ("nexus", "edf", "spline")
# pyFAI's orientations: whether each flips (slow, fast) (par-pyfai)
FLIPS = {1: (True, True), 2: (True, False), 3: (False, False), 4: (False, True)}
_CHECK = 0.25  # pixels: the largest distance of a corner file's mean offset from its stated centre_offset


def read(table: dict, folder: str = "", shape: tuple | None = None, check: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Read a detector's distortion file, as its table names it, into maps zero where undistorted (:eq:`par-spatial`).

    Parameters
    ----------
    table
        ``kind`` ("nexus", "edf" or "spline"), ``file`` (a path, or for "edf" the paths of dx then dy) and, for
        "nexus", ``centre_offset`` (pixels: 0.5 in pyFAI's convention, 0 in ID11's files) and optionally ``group``
        (the detector's group in the file; default the only one with pixel corners) and ``orientation`` (pyFAI's, 1
        to 4: the file is in that orientation's frame, :eq:`par-pyfai-oriented`; without it a file of a flipped
        orientation is refused)
    folder
        The folder relative paths are taken from (the TOML file's)
    shape
        (n_slow, n_fast): the maps' shape, checked against the file's; for a spline, default its valid region's size.
        For "edf", maps one larger each way, (n_slow + 1, n_fast + 1), are the displacements of the pixels' corners
        (a taper detector's, written from its spline), and a pixel's is the mean of its four corners'
    check
        For "nexus", refuse a file whose corners' mean offset is more than a quarter of a pixel from ``centre_offset``
        and within a quarter of a pixel of the other convention's (0 for 0.5, 0.5 for 0). A mean near neither is a
        distortion of several pixels on average (a taper detector's), which says nothing of the offset: it is read
        with the offset stated

    Returns
    -------
    dx, dy: np.ndarray
        [n_slow, n_fast] float32, along fast and slow
    """
    kind = table.get("kind")
    if kind not in KINDS:
        msg = f"a distortion file's kind must be one of {KINDS}, not {kind!r}"
        raise ValueError(msg)
    files = table["file"]
    paths = [files] if isinstance(files, str) else list(files)
    paths = [p if os.path.isabs(p) else os.path.join(folder, p) for p in paths]
    if kind == "edf":
        if len(paths) != 2:
            msg = f"an edf distortion is two files, dx then dy: {files}"
            raise ValueError(msg)
        import fabio

        dx, dy = (np.asarray(fabio.open(p).data, np.float64) for p in paths)
        if shape is not None and dx.shape == (shape[0] + 1, shape[1] + 1):
            dx, dy = _corner_mean(dx), _corner_mean(dy)
        dx, dy = dx.astype(np.float32), dy.astype(np.float32)
    elif kind == "nexus":
        if "centre_offset" not in table:
            msg = "a nexus distortion file needs its centre_offset (0.5 in pyFAI's convention, 0 in ID11's): never guessed"
            raise KeyError(msg)
        dx, dy = _corners(paths[0], float(table["centre_offset"]), table.get("group"), check, table.get("orientation"))
    else:
        dx, dy = _spline(paths[0], shape)
    if shape is not None and dx.shape != tuple(shape):
        msg = f"{files}: maps of shape {dx.shape} for a detector of {tuple(shape)}"
        raise ValueError(msg)
    return dx, dy


def _corner_mean(c: np.ndarray) -> np.ndarray:
    """Return each pixel's displacement from a map of its corners' [n_slow + 1, n_fast + 1] (:eq:`par-spatial`, edf)."""
    return (c[:-1, :-1] + c[1:, :-1] + c[:-1, 1:] + c[1:, 1:]) / 4


def _corner_group(h: h5py.File, path: str, group: str | None) -> h5py.Group:
    """Return a NexusDetector file's detector group: the one given, else the only one with pixel corners."""
    if group is None:
        found: list = []
        h.visititems(lambda n, o: found.append(n) if isinstance(o, h5py.Group) and "pixel_corners" in o else None)
        if len(found) != 1:
            msg = f"{path}: expected one detector group with pixel_corners, found {found}"
            raise ValueError(msg)
        group = found[0]
    return h[group]


def _backwards(u1: np.ndarray, u2: np.ndarray) -> tuple[bool, bool]:
    """Return whether pixel centres' coordinates (slow, fast) fall as their index rises (:eq:`par-pyfai-raw`)."""
    b1 = u1.shape[0] > 1 and bool(np.nanmean(np.diff(u1, axis=0)) < 0)
    b2 = u2.shape[1] > 1 and bool(np.nanmean(np.diff(u2, axis=1)) < 0)
    return b1, b2


def _flips(declared: int, back: tuple[bool, bool]) -> tuple[bool, bool]:
    """Return the detector's flips (slow, fast) for a corner file of pyFAI's declared orientation (:eq:`par-pyfai-raw`)."""
    if declared not in (0, 3):
        return FLIPS[declared]
    return back


def corner_flips(path: str, group: str | None = None, orientation: int | None = None) -> tuple[bool, bool]:
    """Return the flips (slow, fast) of the detector a NexusDetector file holds (:eq:`par-pyfai-raw`).

    The flips of the orientation pyFAI applies (``orientation``, a PONI file's; default the file's own), or, in
    orientation 3, the axes along which the file's coordinates run backwards: a flipped detector in raw order, as
    :func:`anri.io.pyfai.write_poni` writes it.
    """
    with h5py.File(path, "r") as h:
        g = _corner_group(h, path, group)
        own = int(g["orientation"][()]) if "orientation" in g else 3
        p1, p2 = (float(x) for x in g["pixel_size"][()])
        corners = g["pixel_corners"][()]
    back = _backwards(corners[:, :, :, 1].astype(np.float64).mean(2) / p1,
                      corners[:, :, :, 2].astype(np.float64).mean(2) / p2)  # fmt: skip
    return _flips(int(orientation) if orientation is not None else own, back)


def _corners(path: str, offset: float, group: str | None, check: bool,
             orientation: int | None = None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Return the maps of a NexusDetector file's pixel corners (:eq:`par-spatial`, :eq:`par-pyfai-oriented`, :eq:`par-pyfai-raw`)."""
    with h5py.File(path, "r") as h:
        g = _corner_group(h, path, group)
        own = int(g["orientation"][()]) if "orientation" in g else 3
        p1, p2 = (float(x) for x in g["pixel_size"][()])
        corners = g["pixel_corners"][()]  # [n_slow, n_fast, 4 corners, (z, t1, t2)], metres
    u1 = corners[:, :, :, 1].astype(np.float64).mean(2) / p1  # each stored pixel's centre, in pixels
    u2 = corners[:, :, :, 2].astype(np.float64).mean(2) / p2
    back = _backwards(u1, u2)
    if orientation is None and (own not in (0, 3) or any(back)):
        what = f"corners for orientation {own}" if own not in (0, 3) else "corners running backwards (a flipped detector)"
        msg = (f"{path}: {what}, in pyFAI's frame (the theory page, 'Distortion, then the flip'): give the pointer's "
               "orientation (a PONI file's), or ImageD11's reading is wrong")  # fmt: skip
        raise ValueError(msg)
    declared = int(orientation) if orientation is not None else (own or 3)
    flip = _flips(declared, back)
    # pyFAI's pixel centres: in orientations 1, 2 and 4 the array's index is d' = phi(d) along a flipped axis; in 3
    # it is d. Either way u is then phi(d + Delta) + o at raw pixel d, phi flipping the detector's flipped axes
    if declared not in (0, 3):
        if flip[0]:
            u1, u2 = u1[::-1], u2[::-1]
        if flip[1]:
            u1, u2 = u1[:, ::-1], u2[:, ::-1]
    n1, n2 = u1.shape
    s, f = np.mgrid[0:n1, 0:n2]
    cy = u1 - (n1 - 1 - s if flip[0] else s)  # o + sigma Delta
    cx = u2 - (n2 - 1 - f if flip[1] else f)
    if check:  # refuse a file of the other convention: its mean near the other offset, not the stated one
        other = 0.5 - offset if offset in (0.0, 0.5) else None
        for name, c in (("slow", cy), ("fast", cx)):
            mean = float(np.nanmean(c))
            if abs(mean - offset) > _CHECK and (other is None or abs(mean - other) <= _CHECK):
                why = f", near the other convention's {other}" if other is not None else ""
                msg = f"{path}: the corners' mean offset along {name} is {mean:.3f} pixels{why}, not near the stated {offset}"
                raise ValueError(msg)
    dy = (-1.0 if flip[0] else 1.0) * (cy - offset)
    dx = (-1.0 if flip[1] else 1.0) * (cx - offset)
    return dx.astype(np.float32), dy.astype(np.float32)


def _floats(lines: list, start: int, n: int) -> tuple[list, int]:
    """Read n of Fit2D's fixed-width floats (14 characters each) from lines[start:]; return them and the next line."""
    out: list = []
    i = start
    while len(out) < n:
        line = lines[i].rstrip("\n")
        out += [float(line[k : k + 14]) for k in range(0, len(line) - len(line) % 14, 14)]
        i += 1
    if len(out) != n:
        msg = f"expected {n} numbers, read {len(out)}"
        raise ValueError(msg)
    return out, i


def read_spline(path: str) -> dict:
    """Read a Fit2D spline file: its valid region (xmin, ymin, xmax, ymax), pixel sizes and the two B-splines.

    Returns
    -------
    dict
        "region", "grid", "pixel_size" (x, y: Fit2D's, in micrometres), "x" and "y": each (knots along x, knots along
        y, coefficients, 3, 3), the tck of scipy's ``bisplev`` for the displacement along x (fast) and along y (slow)
    """
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    if not lines or not lines[0].strip().upper().startswith("SPATIAL"):
        msg = f"{path}: not a Fit2D spline file"
        raise ValueError(msg)
    head = [line.strip().upper() for line in lines]
    out: dict = {}
    i = head.index("VALID REGION")
    out["region"] = _floats(lines, i + 1, 4)[0]
    i = head.index("GRID SPACING, X-PIXEL SIZE, Y-PIXEL SIZE")
    grid, *size = _floats(lines, i + 1, 3)[0]
    out["grid"], out["pixel_size"] = grid, size
    for key, title in (("x", "X-DISTORTION"), ("y", "Y-DISTORTION")):
        i = head.index(title)
        nx, ny = (int(v) for v in lines[i + 1].split())
        values, _ = _floats(lines, i + 2, nx + ny + (nx - 4) * (ny - 4))
        out[key] = (np.array(values[:nx]), np.array(values[nx : nx + ny]), np.array(values[nx + ny :]), 3, 3)
    return out


def _spline(path: str, shape: tuple | None) -> tuple[np.ndarray, np.ndarray]:
    """Return the maps of a Fit2D spline at a detector's pixels (:eq:`par-spatial`, spline)."""
    from scipy.interpolate import bisplev

    sp = read_spline(path)
    xmin, ymin, xmax, ymax = sp["region"]
    n1, n2 = (int(ymax - ymin), int(xmax - xmin)) if shape is None else (int(v) for v in shape)
    if n2 > xmax - xmin + 1e-9 or n1 > ymax - ymin + 1e-9 or xmin > 0 or ymin > 0:
        msg = f"{path}: its valid region {sp['region']} does not hold a detector of {(n1, n2)} pixels"
        raise ValueError(msg)
    x, y = np.arange(n2) + 0.5, np.arange(n1) + 0.5  # each pixel's centre in Fit2D's coordinates
    dx = np.asarray(bisplev(x, y, sp["x"]), np.float64).T  # bisplev gives [len(x), len(y)]
    dy = np.asarray(bisplev(x, y, sp["y"]), np.float64).T
    return dx.astype(np.float32), dy.astype(np.float32)
