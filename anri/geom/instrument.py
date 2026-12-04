"""Instruments: a goniometer stack with its motors, read from a TOML file (:ref:`theory_frames`, :eq:`frm-gonio`).

An instrument file (e.g. ``anri/geom/instruments/id11_tdxrd.toml``) has the keys ``name`` and ``description`` (free
text) and ``[[stage]]``, once per stage from the floor up, with ``kind`` (``"rotation"`` or ``"translation"``), ``axis`` (a unit
vector; a left-handed motor has a negated axis) and optionally ``motor`` (its name in the data files; a stage without
one reads zero: a tilt fixed by calibration, such as NSCOPE's tilts of the rotation axis), ``pivot`` (a rotation's, in
micrometres; default the origin), ``unit`` (the motor's: ``"deg"``, ``"um"``, ``"mm"`` ...; default degrees or
micrometres) and ``optional = true`` (a data file may lack the motor; it then reads zero). Axes and pivots are in the
lab frame with every stage at zero.

Stages have no names: a stage is its place in the stack. In Python an instrument is a dict of those keys, "stages" a
list of dicts. A stage's coordinate is its reading, converted to degrees or micrometres, plus a calibration offset
(:func:`readings`, then :func:`anri.geom.gonio.stack_motion` with :func:`stack`). An instrument does not say which
motors a scan moves: the scan does.
"""

from __future__ import annotations

import os
import sys

import numpy as np

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.9, 3.10: the tomli package, which tomllib came from
    import tomli as tomllib  # ty: ignore[import-not-found]

_DIR = os.path.join(os.path.dirname(__file__), "instruments")
INSTRUMENTS = {"NSCOPE": "id11_nscope.toml", "TDXRD": "id11_tdxrd.toml", "ID03": "id03.toml"}

# A unit's size in anri's internal units: degrees for angles, micrometres for lengths
_ANGLE = {"deg": 1.0, "degree": 1.0, "degrees": 1.0, "rad": float(np.degrees(1.0)), "mrad": float(np.degrees(1e-3))}
_LENGTH = {"um": 1.0, "µm": 1.0, "micron": 1.0, "microns": 1.0, "nm": 1e-3, "mm": 1e3, "m": 1e6}


def parse(text: str) -> dict:
    """Read an instrument from the text of its TOML file, checked (:func:`check`); see the module's docstring."""
    d = tomllib.loads(text)
    unknown = set(d) - {"name", "description", "stage"}
    if unknown:
        msg = f"unknown keys in an instrument: {sorted(unknown)}"
        raise ValueError(msg)
    return check({**{k: v for k, v in d.items() if k != "stage"}, "stages": d.get("stage", [])})


def load(name: str) -> dict:
    """Read an instrument file, checked.

    Parameters
    ----------
    name
        A key of ``INSTRUMENTS`` (``"NSCOPE"``, ``"TDXRD"``, ``"ID03"``) or the path of an instrument file

    Returns
    -------
    instrument: dict
        Its keys, "stages" each completed with its defaults (:func:`check`), and "text": the file as written (for a
        stage file's provenance)
    """
    path = os.path.join(_DIR, INSTRUMENTS[name]) if name in INSTRUMENTS else name
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return {**parse(text), "text": text}


def check(inst: dict) -> dict:
    """Complete an instrument's stages with their defaults and check them; see the module's docstring.

    Parameters
    ----------
    inst
        An instrument: "name" and "stages"

    Returns
    -------
    instrument: dict
        A copy, each stage with "motor" (None for no motor), "kind", "axis", "pivot", "unit" and "optional" (bool)
    """
    stages = []
    for k, s in enumerate(inst["stages"]):
        what = f"stage {k + 1} ({s.get('motor') or 'no motor'})"
        extra = set(s) - {"motor", "kind", "axis", "pivot", "unit", "optional"}
        if extra:
            msg = f"{what}: unknown keys {sorted(extra)}"
            raise ValueError(msg)
        if s.get("kind") not in ("rotation", "translation"):
            msg = f"{what}: kind is rotation or translation, not {s.get('kind')!r}"
            raise ValueError(msg)
        rotation = s["kind"] == "rotation"
        a = np.asarray(s["axis"], float)
        if a.shape != (3,) or abs(np.linalg.norm(a) - 1.0) > 1e-12:
            msg = f"{what}: the axis {s['axis']} is not a unit 3-vector"
            raise ValueError(msg)
        unit = s.get("unit", "deg" if rotation else "um")
        if unit not in (_ANGLE if rotation else _LENGTH):
            msg = f"{what}: unknown {'angle' if rotation else 'length'} unit {unit!r}"
            raise ValueError(msg)
        pivot = [float(x) for x in s.get("pivot", (0.0, 0.0, 0.0))]
        if len(pivot) != 3 or (not rotation and any(pivot)):
            msg = f"{what}: the pivot {pivot} is not 3 numbers, or is not 0 0 0 for a translation"
            raise ValueError(msg)
        motor = s.get("motor")
        stages.append({"motor": None if motor is None else str(motor), "kind": s["kind"], "axis": a.tolist(),
                       "pivot": pivot, "unit": unit, "optional": bool(s.get("optional", False))})  # fmt: skip
    motors = [s["motor"] for s in stages if s["motor"] is not None]
    if len(set(motors)) != len(motors):
        msg = f"motors repeat: {motors}"
        raise ValueError(msg)
    return {**inst, "stages": stages}


def motor_unit(motor: str) -> str:
    """Return the unit of a motor: the same in every instrument of ``INSTRUMENTS`` that has it.

    An old file names its motors only (e.g. an ImageD11 DataSet's ``dtymotor``: ``dty`` µm on NSCOPE, ``diffty`` mm on
    TDXRD and ID03).
    """
    units = {s["unit"] for n in INSTRUMENTS for s in load(n)["stages"] if s["motor"] == motor}
    if len(units) != 1:
        msg = f"the motor {motor!r} has the units {sorted(units)} in the known instruments"
        raise ValueError(msg)
    return units.pop()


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
        Motors whose readings are not needed (read as zero): those a scan moves

    Returns
    -------
    q: np.ndarray
        [n] float64 readings in degrees and micrometres
    """
    q = np.zeros(len(inst["stages"]))
    for k, s in enumerate(inst["stages"]):
        m = s["motor"]
        if m is None or m in skip:
            continue
        if m not in positions:
            if s["optional"]:
                continue
            msg = f"no reading of the motor {m} of {inst.get('name', 'the instrument')}"
            raise KeyError(msg)
        q[k] = to_internal(positions[m], s["unit"], s["kind"] == "rotation")
    return q
