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
(:func:`frame`). An instrument does not say which motors a scan moves: the scan does (:func:`scan_stages`).
"""

from __future__ import annotations

import os
import sys

import jax.numpy as jnp
import numpy as np

from .gonio import scan_frame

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


def _stage(inst: dict, motor: str, kind: str) -> int:
    """Return the index of the stage of ``motor``, which must be a ``kind``."""
    for k, s in enumerate(inst["stages"]):
        if s["motor"] == motor:
            if s["kind"] != kind:
                msg = f"the motor {motor} of {inst.get('name', 'the instrument')} is not a {kind}"
                raise ValueError(msg)
            return k
    msg = f"{inst.get('name', 'the instrument')} has no motor {motor!r}"
    raise KeyError(msg)


def scan_stages(inst: dict, omega: str, dty: str | None = None) -> tuple:
    """Return the indices of the rotation a scan turns (``omega``) and the translation below it that it steps (``dty``).

    dty is None for a scan without one (box beam, DCT).

    Parameters
    ----------
    inst
        An instrument
    omega, dty
        The scan's motors (an ImageD11 DataSet's ``omegamotor`` and ``dtymotor``)
    """
    s = _stage(inst, omega, "rotation")
    d = None if dty is None else _stage(inst, dty, "translation")
    if d is not None and d > s:
        msg = f"the dty motor {dty} is above the omega motor {omega} in {inst.get('name', 'the instrument')}"
        raise ValueError(msg)
    return s, d


def find(omegamotor: str, dtymotor: str | None = None) -> str:
    """Name the instrument of ``INSTRUMENTS`` that has these motors, as a scan's (:func:`scan_stages`).

    E.g. an ImageD11 DataSet's ``omegamotor`` and ``dtymotor``: ``rot``, ``dty`` NSCOPE; ``diffrz``, ``diffty``
    TDXRD; ``omega``, ``diffty`` ID03.
    """
    found = []
    for name in INSTRUMENTS:
        try:
            scan_stages(load(name), omegamotor, dtymotor)
        except (KeyError, ValueError):
            continue
        found.append(name)
    if len(found) != 1:
        msg = f"{len(found)} instruments turn {omegamotor!r} and step {dtymotor!r}: {found}"
        raise ValueError(msg)
    return found[0]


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


def frame(inst: dict, omega: str, dty: str | None = None, positions: dict | None = None,
          offs: list | None = None) -> dict:  # fmt: skip
    """Return the frame of a scan that turns ``omega`` and steps ``dty`` between rows (:eq:`frm-reduce`).

    Parameters
    ----------
    inst
        An instrument, from :func:`load`
    omega, dty
        The scan's motors (:func:`scan_stages`); dty None for a scan without one
    positions
        Motor readings (:func:`readings`) of every stage the scan does not move; the omega and dty motors' are not
        used. None for every stage at zero (a scan in the zero configuration but for the calibration offsets).
    offs
        One calibration offset per stage, in degrees or micrometres, added to its reading (e.g. the tilts below omega
        and minus y0 on dty); may be traced, to fit them. None for none.

    Returns
    -------
    frame: dict
        As :func:`anri.geom.gonio.scan_frame`, for the kernels of :mod:`anri.geom.gonio`
    """
    s, d = scan_stages(inst, omega, dty)
    n = len(inst["stages"])
    offs = [0.0] * n if offs is None else offs
    if len(offs) != n:
        msg = f"{len(offs)} offsets for the {n} stages of {inst.get('name', 'the instrument')}"
        raise ValueError(msg)
    q = np.zeros(n) if positions is None else readings(inst, positions, skip=(omega, dty))
    dt = jnp.result_type(*offs, 1.0)
    q = jnp.asarray(q, dt) + jnp.stack([jnp.asarray(o, dt) for o in offs])
    return scan_frame(stack(inst), q, s, d)
