"""Read DCT's diffractometer definitions as anri instruments (:mod:`anri.geom.instrument`).

DCT (``gtGeoDiffractometerDefinition`` and ``gtGeoDiffractometerTensor``) composes, from the floor up, the rotations
of its ``rotation_sequence`` (``basetilt``, ``rotation``, ``samtilt_bot``, ``samtilt_top``), each about its
``motor_axis`` through a pivot (``origin_offsets``, mm), then the sample stage's shifts ``samtx``, ``samty``,
``samtz`` along the lab axes (mm). That is :eq:`frm-gonio` with these stages. DCT has no dty.

DCT's topotomography code sets every pivot ``origin_basetilt = (0, 0, difftz)`` higher by hand; by :eq:`frm-carry`
that is the same stack with a translation by difftz along z below it and one by -difftz above it (a relabelling of the
heights in the sample frame, :eq:`frm-gauge`). The definitions here leave difftz out.
"""

from __future__ import annotations

import json

from anri.geom import instrument as _instrument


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
        ``samty``, ``samtz`` (mm), each named after its motor in ``motor_aliases`` (DCT's name, and no motor, where it
        has none). Roles: omega is DCT's ``rotation``, the wedge stage its ``basetilt`` where there is one; no dty and
        no chi stage.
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
    stages = [{"name": aliases.get(s, s), "kind": "rotation", "axis": d["motor_axis"][s],
               "pivot": [1e3 * float(x) for x in pivots.get(s, (0.0, 0.0, 0.0))], "unit": "deg",
               "motor": s in aliases} for s in d["rotation_sequence"]]  # fmt: skip
    for s, axis in (("samtx", [1, 0, 0]), ("samty", [0, 1, 0]), ("samtz", [0, 0, 1])):
        stages.append({"name": aliases.get(s, s), "kind": "translation", "axis": axis, "unit": "mm",
                       "motor": s in aliases})  # fmt: skip
    seq = d["rotation_sequence"]
    return _instrument.check({"name": f"DCT {name}", "stages": stages, "omega": aliases.get("rotation", "rotation"),
                              "dty": None, "wedge": aliases.get("basetilt", "basetilt") if "basetilt" in seq else None,
                              "chi": None})  # fmt: skip
