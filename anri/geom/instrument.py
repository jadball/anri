"""Instruments: a goniometer stack with its motors, read from a TOML file (:ref:`theory_frames`, :eq:`frm-gonio`).

An instrument file (e.g. ``anri/geom/instruments/esrf_id11_tdxrd.toml``) has the keys ``name`` and ``description`` (free
text) and ``[[stage]]``, once per stage from the floor up, with ``kind`` (``"rotation"`` or ``"translation"``), ``axis`` (a unit
vector; a left-handed motor has a negated axis) and either ``motor`` (its name in the data files) or, for a stage
without one, ``name`` (e.g. ``"tilt_x"``: a stage without a motor reads zero, a tilt fixed by calibration such as
NSCOPE's tilts of the rotation axis), and optionally ``pivot`` (a rotation's, in micrometres; default the origin),
``unit`` (the motor's: ``"deg"``, ``"um"``, ``"mm"`` ...; default degrees or micrometres) and ``optional = true`` (a
data file may lack the motor; it then reads zero). Axes and pivots are in the lab frame with every stage at zero.

A stage is named by its motor, or by its ``name`` without one, and names are unique. In Python an instrument is a dict
of those keys, "stages" a list of dicts, each with its "name". A stage's coordinate is its reading, converted to
degrees or micrometres, plus a calibration offset, both by stage name (:func:`readings`; then
:func:`anri.geom.gonio.stack_motion` with :func:`stack`, or :func:`frame` for a scan). An instrument does not say which
stages a scan moves: the scan names them, the rotation it turns through each frame and the translation it steps
between rows (scanning 3DXRD's ``omega`` and ``dty``; a tilt in a rocking or topotomography scan).
"""

from __future__ import annotations

import os
import sys

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.geom import gonio

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.9, 3.10: the tomli package, which tomllib came from
    import tomli as tomllib

_DIR = os.path.join(os.path.dirname(__file__), "instruments")
INSTRUMENTS = {"ESRF_ID11_NSCOPE": "esrf_id11_nscope.toml", "ESRF_ID11_TDXRD": "esrf_id11_tdxrd.toml", "ESRF_ID03": "esrf_id03.toml"}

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
        A key of ``INSTRUMENTS`` (``"ESRF_ID11_NSCOPE"``, ``"ESRF_ID11_TDXRD"``, ``"ESRF_ID03"``) or the path of an instrument file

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
        A copy, each stage with "name" (its motor's, or its own without a motor), "motor" (None for no motor),
        "kind", "axis", "pivot", "unit" and "optional" (bool)
    """
    stages = []
    for k, s in enumerate(inst["stages"]):
        motor, name = s.get("motor"), s.get("name")
        what = f"stage {k + 1} ({motor or name or 'no motor'})"
        extra = set(s) - {"name", "motor", "kind", "axis", "pivot", "unit", "optional"}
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
        if (motor is None) == (name is None):
            msg = f"{what}: a stage has a motor, which names it, or else a name, not both"
            raise ValueError(msg)
        stages.append({"name": str(motor if motor is not None else name), "motor": None if motor is None else str(motor),
                       "kind": s["kind"], "axis": a.tolist(), "pivot": pivot, "unit": unit,
                       "optional": bool(s.get("optional", False))})  # fmt: skip
    names = [s["name"] for s in stages]
    if len(set(names)) != len(names):
        msg = f"stage names repeat: {names}"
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


def readings(inst: dict, positions: dict, skip: tuple = ()) -> dict:
    """Each stage's motor reading, in degrees or micrometres, by stage name.

    Parameters
    ----------
    inst
        An instrument, from :func:`load`
    positions
        Motor name to reading, in the motor's unit (as the instrument gives it). A stage with no motor is left out (it
        reads zero), and so is an optional one missing here.
    skip
        Motors whose readings are not needed (left out): those a scan moves

    Returns
    -------
    dict
        Stage name to reading (float, degrees or micrometres): add the offsets for :func:`frame`'s coordinates
    """
    out = {}
    for s in inst["stages"]:
        m = s["motor"]
        if m is None or m in skip:
            continue
        if m not in positions:
            if s["optional"]:
                continue
            msg = f"no reading of the motor {m} of {inst.get('name', 'the instrument')}"
            raise KeyError(msg)
        out[s["name"]] = to_internal(positions[m], s["unit"], s["kind"] == "rotation")
    return out


def index(inst: dict, name: str) -> int:
    """Return the place in the stack of the stage named ``name`` (its motor, or its own name without one)."""
    names = [s["name"] for s in inst["stages"]]
    if name not in names:
        msg = f"{inst.get('name', 'the instrument')} has no stage {name!r}: its stages are {names}"
        raise KeyError(msg)
    return names.index(name)


def frame(inst: dict, coords: dict, scanned: str, stepped: str | None = None) -> dict:
    """Return a scan's frame (:eq:`frm-reduce`).

    The rotation ``scanned`` turns through each frame; the translation ``stepped`` below it moves between rows, or
    during them.

    Both may move at once: an f2scan spins omega while dty moves slowly, so every frame integrates over its own range
    of both readings. One frame serves the whole scan, as both readings enter :func:`anri.geom.gonio.scan_to_lab` per
    point: the translation linearly, along a direction the scanned rotation does not turn.

    Any technique: scanning 3DXRD turns omega and steps dty; a topotomography or rocking-curve step turns a tilt
    (``stepped`` None), with omega's reading for that step in ``coords``: one frame per step.

    Parameters
    ----------
    inst
        An instrument, from :func:`load`
    coords
        Stage name to coordinate (degrees or micrometres; floats, or traced scalars a fit varies): each stage's
        reading plus its offset, with the ``scanned`` and ``stepped`` stages at a reading of zero, so that they hold
        their offsets (a dty stage's is ``-y0``). A stage not named is at zero; a name the instrument lacks is refused
    scanned, stepped
        The names of the rotation the scan turns and of the translation below it that moves the sample across the beam,
        stepped between rows or moved slowly through them (None for a scan without one, as a box-beam, DCT or rocking
        scan)

    Returns
    -------
    frame: dict
        As :func:`anri.geom.gonio.scan_frame`: a point is in the lab at ``scan_to_lab(v, frame, q, y)`` for the
        readings q of ``scanned`` and y of ``stepped``
    """
    for name in coords:
        index(inst, name)
    q = jnp.stack([jnp.asarray(coords.get(s["name"], 0.0)) for s in inst["stages"]])
    return gonio.scan_frame(stack(inst), q, index(inst, scanned), None if stepped is None else index(inst, stepped))


def beam_shift(inst: dict, offsets: dict, offsets_ref: dict, scanned: str) -> np.ndarray:
    """Return how far a moved beam moved the hall's parts in the lab, from the offsets it changed (:eq:`par-beam-move`).

    The sum of each changed offset times its translation's axis, over translations below ``scanned`` with no rotation
    below them (their direction would turn with that rotation's reading, which offsets do not hold).

    Parameters
    ----------
    inst
        An instrument, from :func:`load`
    offsets, offsets_ref
        Stage name to offset (degrees, micrometres; a stage not named at 0): the chain's, and those the pose was fitted at
    scanned
        The rotation the scan turns

    Returns
    -------
    np.ndarray
        [3] The move, micrometres (zero if no offset changed)

    Raises
    ------
    ValueError
        If an offset that changed is not of a translation below ``scanned`` with no rotation below it: not the beam's
    """
    top = index(inst, scanned)
    delta = np.zeros(3)
    for name in sorted({*offsets, *offsets_ref}):
        k = index(inst, name)
        change = float(offsets.get(name, 0.0)) - float(offsets_ref.get(name, 0.0))
        if change == 0.0:
            continue
        stage = inst["stages"][k]
        below = [s["name"] for s in inst["stages"][:k] if s["kind"] == "rotation"]
        if stage["kind"] == "rotation" or k > top or below:
            why = ("a rotation" if stage["kind"] == "rotation" else f"above {scanned}" if k > top else
                   f"turned by {below} below it")  # fmt: skip
            msg = (f"{name}'s offset changed by {change:g} from the one the detector's pose was fitted at, and {name} is "
                   f"{why}: not a move of the beam (par-beam-move)")  # fmt: skip
            raise ValueError(msg)
        delta += change * np.asarray(stage["axis"], np.float64)
    return delta


def gonio_frame(desc: dict, y0: float | None = None) -> dict:
    """Return the frame of a scanning 3DXRD scan described by ``desc``.

    That is :func:`frame` of its instrument, its roles (``omega`` scanned, ``dty`` stepped) and offsets.

    Parameters
    ----------
    desc
        "instrument" (from :func:`load`), "omega" and "dty" (stage names; "dty" None for none), "offsets" (stage
        name to offset, degrees or micrometres) and optionally "readings" (:func:`readings`, without the omega and dty
        motors): how stage options and parameter files describe a scan's goniometer
    y0
        If given, the ``dty`` stage's offset is ``-y0`` (:ref:`theory_parameters`, "The stages of an instrument")

    Returns
    -------
    frame: dict
        As :func:`frame`
    """
    offs = dict(desc["offsets"])
    if y0 is not None:
        offs[desc["dty"]] = -y0
    read = desc.get("readings", {})
    coords = {k: read.get(k, 0.0) + offs.get(k, 0.0) for k in {*read, *offs}}
    return frame(desc["instrument"], coords, desc["omega"], desc["dty"])


def axis_offsets(inst: dict, direction: ArrayLike, omega: str, tilt: str | None = None, dty: str | None = None,
                 offset: float = 0.0, max_error: float = 1e-9) -> dict:  # fmt: skip
    r"""Offsets that put the ``omega`` stage's axis along a given direction, through a tilt below it (:eq:`frm-axis-tilt`).

    Another program's rotation axis (:func:`anri.io.imaged11.import_pars`, :func:`anri.io.dct.read_parameters`) as
    offsets of anri's stages, with every other stage reading zero.

    Parameters
    ----------
    inst
        An instrument, from :func:`load`; the ``tilt`` and ``omega`` stages have their pivots at the origin
    direction
        [3] The axis's direction in anri's lab with every stage at zero (:eq:`par-lab-import`)
    omega, tilt
        The names of the scanned stage and of the rotation below it that tilts it; ``tilt`` None for the one rotation
        below ``omega`` about :math:`\pm\hat{n}_0 \times \hat{x}_l` (the wedge: about y on ID11 and ID03), refused if
        there is not exactly one
    dty
        The name of a translation below every rotation, if the axis's offset ``offset`` is to be placed on it
    offset
        Micrometres: where the axis passes from the lab's origin, along :math:`\hat{n}_0 \times \hat{x}_l` with
        :math:`\hat{n}_0` the ``omega`` stage's axis at zero, at a dty reading of zero (:eq:`par-lab-import`'s
        :math:`\delta`)
    max_error
        The largest difference allowed between the components of the direction and of the axis along the tilt's
        axis, which the tilt cannot change

    Returns
    -------
    dict
        Stage name to offset: the tilt's (degrees) and, with ``dty``, dty's (micrometres; it is ``-y0``)
    """
    stages = inst["stages"]
    k_o = index(inst, omega)
    if tilt is None:
        across = np.cross(stages[k_o]["axis"], (1.0, 0.0, 0.0))
        found = [s["name"] for s in stages[:k_o] if s["kind"] == "rotation"
                 and abs(abs(np.asarray(s["axis"]) @ across) - np.linalg.norm(across)) < 1e-12]  # fmt: skip
        if len(found) != 1:
            msg = f"{inst.get('name')}: {len(found)} rotations below {omega} about +-{across.tolist()}: name the tilt"
            raise ValueError(msg)
        tilt = found[0]
    k_t = index(inst, tilt)
    if k_t >= k_o or stages[k_t]["kind"] != "rotation" or any(stages[k_t]["pivot"]) or any(stages[k_o]["pivot"]):
        msg = f"{tilt} is not a rotation through the origin below {omega}"
        raise ValueError(msg)
    a_t, a_o = np.asarray(stages[k_t]["axis"]), np.asarray(stages[k_o]["axis"])
    n = np.asarray(direction, np.float64).reshape(3)
    n = n / np.linalg.norm(n)
    if abs(a_t @ n - a_t @ a_o) > max_error:
        msg = (f"the axis {n.tolist()} is not reached from {a_o.tolist()} by turning about {tilt}'s axis "
               f"{a_t.tolist()}: their components along it are {a_t @ n:.3g} and {a_t @ a_o:.3g}")  # fmt: skip
        raise ValueError(msg)
    u, w = a_o - (a_t @ a_o) * a_t, n - (a_t @ n) * a_t
    out = {tilt: float(np.degrees(np.arctan2(a_t @ np.cross(u, w), u @ w)))}
    if dty is not None:
        k_d = index(inst, dty)
        if stages[k_d]["kind"] != "translation" or any(s["kind"] == "rotation" for s in stages[:k_d]):
            msg = f"{dty} is not a translation below every rotation"
            raise ValueError(msg)
        e = np.cross(a_o, (1.0, 0.0, 0.0))
        out[dty] = float(offset) * float(np.asarray(stages[k_d]["axis"]) @ e)
    return out
