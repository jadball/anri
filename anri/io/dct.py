"""Read DCT's diffractometer definitions as anri instruments (:mod:`anri.geom.instrument`).

DCT (``gtGeoDiffractometerDefinition`` and ``gtGeoDiffractometerTensor``) composes, from the floor up, the rotations
of its ``rotation_sequence`` (``basetilt``, ``rotation``, ``samtilt_bot``, ``samtilt_top``), each about its
``motor_axis`` through a pivot (``origin_offsets``, mm), then the sample stage's shifts ``samtx``, ``samty``,
``samtz`` along the lab axes (mm). That is :eq:`frm-gonio` with these stages. DCT has no dty.

DCT's topotomography code sets every pivot ``origin_basetilt = (0, 0, difftz)`` higher by hand; by :eq:`frm-carry`
that is the same stack with a translation by difftz along z below it and one by -difftz above it (a relabelling of the
heights in the sample frame, :eq:`frm-gauge`). The definitions here leave difftz out.

DCT's parameters (``parameters.mat`` or its HDF5 copy) give the beam, the rotation axis and the detectors placed by
vectors: :func:`read_parameters` makes anri's tables of them (:eq:`par-dct`).
"""

from __future__ import annotations

import json

import h5py
import numpy as np
from numpy.typing import ArrayLike

from anri.geom import detector as _detector
from anri.geom import gonio as _gonio
from anri.geom import instrument as _instrument
from anri.io import params as _params


def instrument(path: str, beamline: str, endstation: str | None = None) -> dict:
    """Read one diffractometer of DCT's definitions file as an instrument.

    Parameters
    ----------
    path
        DCT's ``diffractometer_definitions.json``
    beamline
        Its key, e.g. ``"esrf_id11"``
    endstation
        For a beamline with endstations, which one (default DCT's ``default_endstation``)

    Returns
    -------
    instrument: dict
        As :func:`anri.geom.instrument.load`: the rotations of ``rotation_sequence`` (degrees), then ``samtx``,
        ``samty``, ``samtz`` (mm), each with its motor in ``motor_aliases`` (named by DCT's name for it where it has none). A scan
        turns DCT's ``rotation`` (``motor_aliases["rotation"]``); DCT has no dty.
    """
    with open(path) as f:
        d = json.load(f)[beamline]
    name = beamline
    if "endstations" in d:
        endstation = d["default_endstation"] if endstation is None else endstation
        d = d["endstations"][endstation]
        name = f"{beamline} {endstation}"
    aliases = d.get("motor_aliases", {})
    pivots = d.get("origin_offsets", {})
    stages = [{**({"motor": aliases[s]} if s in aliases else {"name": s}), "kind": "rotation", "axis": d["motor_axis"][s],
               "pivot": [1e3 * float(x) for x in pivots.get(s, (0.0, 0.0, 0.0))], "unit": "deg"}
              for s in d["rotation_sequence"]]  # fmt: skip
    for s, axis in (("samtx", [1, 0, 0]), ("samty", [0, 1, 0]), ("samtz", [0, 0, 1])):
        stages.append({**({"motor": aliases[s]} if s in aliases else {"name": s}), "kind": "translation", "axis": axis,
                       "unit": "mm"})
    return _instrument.check({"name": f"DCT {name}", "stages": stages})


_LENGTH = {"mm": 1e3, "um": 1.0, "m": 1e6}  # DCT's labunit in micrometres


def _from_h5(node: h5py.Group | h5py.Dataset) -> object:
    """Return DCT's HDF5 copy of a struct (``save_nested_struct_to_hdf5``) as dicts, lists and arrays or strings.

    Groups are structs, subgroups 0001, 0002, ... struct arrays and cells, and vectors are 1-D.
    """
    if isinstance(node, h5py.Dataset):
        v = node[()]
        if isinstance(v, bytes):
            return v.decode()
        if isinstance(v, np.ndarray) and v.dtype.kind in "OS":
            items = [x.decode() if isinstance(x, bytes) else str(x) for x in v.ravel()]
            return items[0] if len(items) == 1 else items
        return v
    keys = list(node.keys())
    if keys and all(k.isdigit() and len(k) == 4 for k in keys):
        return [_from_h5(node[k]) for k in sorted(keys)]
    return {k: _from_h5(node[k]) for k in keys}


def _from_mat(v: object) -> object:
    """Return what scipy's loadmat (squeeze_me, struct_as_record=False) read as dicts, lists of dicts and arrays."""
    if hasattr(v, "_fieldnames"):
        return {k: _from_mat(x) for k, x in vars(v).items() if k != "_fieldnames"}
    if isinstance(v, np.ndarray) and v.dtype == object:
        return [_from_mat(x) for x in v.ravel()]
    return v


def _entries(v: object) -> list:
    return v if isinstance(v, list) else [v]


def _read(path: str) -> dict:
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as h:
            if "labgeo" not in h:
                msg = f"{path}: no labgeo: not DCT's parameters (or a MATLAB v7.3 file: read its HDF5 copy instead)"
                raise ValueError(msg)
            return {k: _from_h5(h[k]) for k in ("acq", "labgeo", "detgeo")}
    from scipy.io import loadmat

    d = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=("acq", "labgeo", "detgeo"))
    return {k: _from_mat(d[k]) for k in ("acq", "labgeo", "detgeo")}


def _vec(v: object) -> np.ndarray:
    return np.asarray(v, np.float64).reshape(3)


def read_parameters(path: str, axis: ArrayLike, names: list | None = None) -> dict:
    r"""Read DCT's parameters as anri's tables: the beam, the rotation axis and each detector (:eq:`par-dct`).

    DCT's lab is turned into anri's by :eq:`par-lab-import`, with DCT's beam through its origin, and each detector of
    ``detgeo`` (several are subgroups 0001, 0002, ... or a struct array) is read by :eq:`par-det-basis`.

    Parameters
    ----------
    path
        DCT's ``parameters.mat`` (MATLAB v7 or older), or its HDF5 copy (MATLAB v7.3 files are HDF5 of another
        layout: refused, read the copy)
    axis
        [3] The anri instrument's rotation axis with every stage at zero, across the beam (:math:`\hat{n}_0` of
        :eq:`par-lab`): e.g. (0, 0, -1) for a left-handed rotation about up. DCT's ``rotdir`` must point the same way
        across the beam
    names
        One name per detector of ``detgeo``; default ``"dct"`` for one, else ``"dct_0001"``, ``"dct_0002"``, ...

    Returns
    -------
    dict
        Tables: ``beam`` (wavelength in angstrom), ``gonio`` (``axis``: the rotation axis's ``direction`` in anri's lab
        and its ``offset`` from the beam along :math:`\hat{n}_0 \times \hat{x}_l`, in micrometres) and
        ``detector`` (name to :func:`anri.io.params.detector_table`)
    """
    d = _read(path)
    lab = d["labgeo"]
    unit = str(lab.get("labunit", "mm"))
    if unit not in _LENGTH:
        msg = f"{path}: unknown labunit {unit!r}"
        raise ValueError(msg)
    s_l = _LENGTH[unit]
    b, a = _vec(lab["beamdir"]), _vec(lab["rotdir"])
    b, a = b / np.linalg.norm(b), a / np.linalg.norm(a)
    n0 = np.asarray(axis, np.float64).reshape(3)
    M = _gonio.lab_rotation(b, a, n0)
    # the point of the beam (through DCT's origin) nearest the axis (through rotpos)
    r = s_l * _vec(lab.get("rotpos", (0.0, 0.0, 0.0)))
    ab = a @ b
    t = (r @ b - ab * (r @ a)) / (1.0 - ab**2)
    c = t * b
    offset = float(np.cross(n0, (1.0, 0.0, 0.0)) @ (M @ (r - c)))
    dets = _entries(d["detgeo"])
    names = names or (["dct"] if len(dets) == 1 else [f"dct_{i + 1:04d}" for i in range(len(dets))])
    if len(names) != len(dets):
        msg = f"{path}: {len(dets)} detectors, {len(names)} names"
        raise ValueError(msg)
    tables = {}
    for name, g in zip(names, dets):
        pu, pv = s_l * float(g["pixelsizeu"]), s_l * float(g["pixelsizev"])
        du, dv = _vec(g["detdiru"]), _vec(g["detdirv"])
        ref = s_l * _vec(g["detrefpos"])
        u0, v0 = float(g["detrefu"]), float(g["detrefv"])
        d0 = ref + (1.0 - u0) * pu * du + (1.0 - v0) * pv * dv
        shape = (int(g["detsizev"]), int(g["detsizeu"]))
        pars = _detector.detector_from_basis(M @ (pv * dv), M @ (pu * du), M @ (d0 - c), shape=shape)
        tables[name] = _params.detector_table(pars, shape, "imported")
    energy = float(_entries(d["acq"])[0]["energy"])
    return {
        "beam": {"wavelength": _params.quantity(_params.HC / energy, "angstrom", "imported")},
        "gonio": {"axis": {"direction": _params.quantity(M @ a, "1", "imported"),
                           "offset": _params.quantity(offset, "um", "imported")}},
        "detector": tables,
    }
