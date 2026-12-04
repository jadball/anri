"""Instruments: a goniometer stack with its motors, read from a JSON file (:ref:`theory_frames`, :eq:`frm-gonio`).

An instrument file lists the stages from the floor up, each a dict with

- ``name``, and ``kind``: ``"rotation"`` or ``"translation"``;
- ``axis``: its unit axis (or direction) in the lab frame with every stage at zero. A left-handed motor has a negated
  axis;
- ``pivot``: a rotation's pivot in micrometres (default the origin);
- ``motor``: the motor's name in the data files (default ``name``), or null for a stage with no motor, whose reading
  is zero (a tilt fixed by calibration, such as NSCOPE's wedge and chi);
- ``unit``: the motor's unit (``deg``, ``um``, ``mm``, ...); readings are converted to degrees and micrometres;
- ``optional``: true if a data file may lack the motor (its reading is then zero).

and names the stages that play anri's roles: ``omega`` (the rotation scanned), ``dty`` (the translation stepped
between rows), and ``wedge`` and ``chi`` (the stages whose zero offsets hold the rotation axis's tilt).

A stage's coordinate is its reading, converted, plus a calibration offset (degrees or micrometres): the dty stage's
offset is :math:`-y_0`, and the wedge and chi stages' offsets are anri's wedge and chi.
"""

from __future__ import annotations

import json
import os

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from .gonio import scan_frame

_DIR = os.path.join(os.path.dirname(__file__), "instruments")
INSTRUMENTS = {"NSCOPE": "id11_nscope.json", "TDXRD": "id11_tdxrd.json"}

# A unit's size in anri's internal units: degrees for angles, micrometres for lengths
_ANGLE = {"deg": 1.0, "degree": 1.0, "degrees": 1.0, "rad": float(np.degrees(1.0)), "mrad": float(np.degrees(1e-3))}
_LENGTH = {"um": 1.0, "µm": 1.0, "micron": 1.0, "microns": 1.0, "nm": 1e-3, "mm": 1e3, "m": 1e6}

# The motor that steps dty on each ID11 station: an old stage file holds only the motor's name (ImageD11's dtymotor)
DTY_MOTORS = {"dty": "NSCOPE", "diffty": "TDXRD"}


def load(name: str) -> dict:
    """Read an instrument file, checked.

    Parameters
    ----------
    name
        A key of ``INSTRUMENTS`` (``"NSCOPE"``, ``"TDXRD"``) or the path of an instrument file

    Returns
    -------
    instrument: dict
        The file's contents, each stage completed with its defaults (``pivot``, ``motor``, ``unit``, ``optional``)
    """
    path = os.path.join(_DIR, INSTRUMENTS[name]) if name in INSTRUMENTS else name
    with open(path) as f:
        inst = json.load(f)
    return check(inst)


def check(inst: dict) -> dict:
    """Complete an instrument's stages with their defaults and check them; see the module's docstring.

    Parameters
    ----------
    inst
        An instrument: "name", "stages", and the roles "omega", "dty", "wedge", "chi" (a role may be None)

    Returns
    -------
    instrument: dict
        A copy, each stage with "name", "kind", "axis", "pivot", "motor", "unit" and "optional"
    """
    stages = []
    for s in inst["stages"]:
        rotation = {"rotation": True, "translation": False}[s["kind"]]
        a = np.asarray(s["axis"], float)
        if a.shape != (3,) or abs(np.linalg.norm(a) - 1.0) > 1e-12:
            msg = f"stage {s['name']}: the axis {s['axis']} is not a unit 3-vector"
            raise ValueError(msg)
        motor = s.get("motor", s["name"])
        unit = s.get("unit", "deg" if rotation else "um")
        if unit not in (_ANGLE if rotation else _LENGTH):
            msg = f"stage {s['name']}: unknown {'angle' if rotation else 'length'} unit {unit!r}"
            raise ValueError(msg)
        stages.append({"name": s["name"], "kind": s["kind"], "axis": a.tolist(),
                       "pivot": list(map(float, s.get("pivot", (0.0, 0.0, 0.0)))), "motor": motor, "unit": unit,
                       "optional": bool(s.get("optional", False))})  # fmt: skip
    names = [s["name"] for s in stages]
    if len(set(names)) != len(names):
        msg = f"stage names repeat: {names}"
        raise ValueError(msg)
    out = {**inst, "stages": stages}
    kinds = dict(zip(names, (s["kind"] for s in stages)))
    for role, kind in (("omega", "rotation"), ("dty", "translation"), ("wedge", "rotation"), ("chi", "rotation")):
        out.setdefault(role, None)
        if (out[role] is not None or role == "omega") and kinds.get(out[role]) != kind:
            msg = f"the {role} stage {out[role]!r} is not a {kind} of the stack"
            raise ValueError(msg)
    if out["dty"] is not None and names.index(out["dty"]) > names.index(out["omega"]):
        msg = f"the dty stage {out['dty']} is above the omega stage {out['omega']}"
        raise ValueError(msg)
    return out


def for_dty_motor(dtymotor: str) -> str:
    """Name the ID11 instrument whose dty motor is ``dtymotor`` (``dty``: NSCOPE, ``diffty``: TDXRD)."""
    if dtymotor not in DTY_MOTORS:
        msg = f"no instrument steps dty with the motor {dtymotor!r}: known are {sorted(DTY_MOTORS)}"
        raise ValueError(msg)
    return DTY_MOTORS[dtymotor]


def stack(inst: dict) -> tuple:
    """Return the instrument's stack as :func:`anri.geom.gonio.stack_motion` takes it: static tuples, pivots in µm."""
    return tuple((s["kind"] == "rotation", tuple(s["axis"]), tuple(s["pivot"])) for s in inst["stages"])


def to_internal(value: float, unit: str, rotation: bool) -> float:
    """Convert a reading in ``unit`` to degrees (a rotation) or micrometres (a translation)."""
    table = _ANGLE if rotation else _LENGTH
    if unit not in table:
        msg = f"unknown {'angle' if rotation else 'length'} unit {unit!r}"
        raise ValueError(msg)
    return float(value) * table[unit]


def readings(inst: dict, positions: dict, skip: tuple = ()) -> np.ndarray:
    """Each stage's motor reading, in degrees or micrometres.

    Parameters
    ----------
    inst
        An instrument, from :func:`load`
    positions
        Motor name to reading, in the motor's unit (as the instrument gives it). A stage with no motor reads zero, and
        so does an optional one missing here.
    skip
        Names of stages whose readings are not needed (read as zero): those a scan moves

    Returns
    -------
    q: np.ndarray
        [n] float64 readings in degrees and micrometres
    """
    q = np.zeros(len(inst["stages"]))
    for k, s in enumerate(inst["stages"]):
        if s["motor"] is None or s["name"] in skip:
            continue
        if s["motor"] not in positions:
            if s["optional"]:
                continue
            msg = f"no reading of the motor {s['motor']} (stage {s['name']} of {inst.get('name', 'the instrument')})"
            raise KeyError(msg)
        q[k] = to_internal(positions[s["motor"]], s["unit"], s["kind"] == "rotation")
    return q


def offsets(inst: dict, wedge: ArrayLike = 0.0, chi: ArrayLike = 0.0, y0: ArrayLike = 0.0) -> dict:
    """Calibration offsets from anri's wedge, chi (degrees) and y0 (µm): on the instrument's wedge, chi and dty stages.

    Parameters
    ----------
    inst
        An instrument, from :func:`load`, with stages for the roles that are not zero here
    wedge, chi, y0
        Anri's wedge and chi (:eq:`frm-stack`), and the dty reading at which the rotation axis crosses the beam

    Returns
    -------
    offsets: dict
        Stage name to offset, for :func:`frame`
    """
    out = {}
    for role, value in (("wedge", wedge), ("chi", chi), ("dty", y0)):
        if inst[role] is None:
            if not (isinstance(value, (int, float)) and value == 0.0):
                msg = f"{inst.get('name', 'the instrument')} has no {role} stage to hold {value}"
                raise ValueError(msg)
            continue
        out[inst[role]] = -1.0 * value if role == "dty" else value  # (a product: ty refuses a unary minus here)
    return out


def frame(inst: dict, positions: dict | None = None, offs: dict | None = None) -> dict:
    """Return the frame of a scan of the instrument's omega stage, stepped by its dty stage (:eq:`frm-reduce`).

    Parameters
    ----------
    inst
        An instrument, from :func:`load`
    positions
        Motor readings (:func:`readings`) of every stage the scan does not move; the omega and dty stages' are not
        used. None for every stage at zero (a scan in the zero configuration but for the calibration offsets).
    offs
        Stage name to calibration offset, in degrees or micrometres (:func:`offsets`); may be traced, to fit them

    Returns
    -------
    frame: dict
        As :func:`anri.geom.gonio.scan_frame`, for the kernels of :mod:`anri.geom.gonio`
    """
    names = [s["name"] for s in inst["stages"]]
    offs = {} if offs is None else offs
    unknown = set(offs) - set(names)
    if unknown:
        msg = f"offsets of stages not in {inst.get('name', 'the instrument')}: {sorted(unknown)}"
        raise KeyError(msg)
    scanned = (inst["omega"], inst["dty"])
    q = readings(inst, {} if positions is None else positions, skip=scanned if positions is not None else tuple(names))
    dt = jnp.result_type(*offs.values(), 1.0) if offs else jnp.result_type(1.0)
    q = jnp.asarray(q, dt) + jnp.stack([jnp.asarray(offs.get(n, 0.0), dt) for n in names])
    dty = None if inst["dty"] is None else names.index(inst["dty"])
    return scan_frame(stack(inst), q, names.index(inst["omega"]), dty)
