"""Read motor positions from a Bliss master file, in the units an instrument gives (:mod:`anri.geom.instrument`).

A Bliss scan ``"1.1"`` holds every motor's position at its start in ``instrument/positioners_start``, some with a
``units`` attribute. The instrument file declares each motor's unit; where the master file gives one too, the two must
agree, or reading refuses.
"""

from __future__ import annotations

import h5py
import numpy as np

from anri.geom import instrument as _instrument


def _unit_size(unit: str, rotation: bool) -> float | None:
    """Return the size of ``unit`` in degrees or micrometres, or None if anri does not know it."""
    try:
        return _instrument.to_internal(1.0, unit, rotation)
    except ValueError:
        return None


def positions(masterfile: str, scan: str, inst: dict, skip: tuple = ()) -> dict:
    """Read the positions, at a scan's start, of every motor of an instrument but those the scan moves.

    Parameters
    ----------
    masterfile
        A Bliss master file
    scan
        The scan's group, e.g. ``"1.1"``
    inst
        The instrument, from :func:`anri.geom.instrument.load`
    skip
        The motors the scan moves (e.g. its omega and dty), not read

    Returns
    -------
    positions: dict
        Motor name to reading, in the unit the instrument gives (for :func:`anri.geom.instrument.readings`). An optional
        motor missing from the file is left out.
    """
    out = {}
    with h5py.File(masterfile, "r") as h:
        group = h[scan]["instrument/positioners_start"]
        for s in inst["stages"]:
            m = s["motor"]
            if m is None or m in skip:
                continue
            if m not in group:
                if s["optional"]:
                    continue
                msg = f"{masterfile} scan {scan} has no position of the motor {m}"
                raise KeyError(msg)
            d = group[m]
            if "units" in d.attrs:
                unit = d.attrs["units"]
                unit = unit.decode() if isinstance(unit, bytes) else str(unit)
                rotation = s["kind"] == "rotation"
                if _unit_size(unit, rotation) != _instrument.to_internal(1.0, s["unit"], rotation):
                    msg = (f"{masterfile} scan {scan} gives {m} in {unit!r}, but {inst.get('name', 'the instrument')} "
                           f"in {s['unit']!r}")  # fmt: skip
                    raise ValueError(msg)
            out[m] = float(np.asarray(d[()]).reshape(-1)[0])
    return out


def thresholds(masterfile: str, scan: str, detector: str) -> dict:
    """Read a photon-counting detector's energy thresholds at a scan, as Lima records an Eiger's, in keV.

    ``instrument/<detector>/camera_settings``: ``threshold_energy`` (eV) is the counting threshold; the second,
    ``threshold_energy2``, counts only in difference mode (``threshold_diff_mode`` ON), and is None otherwise.

    Parameters
    ----------
    masterfile
        The Bliss master file
    scan
        The scan (e.g. "1.1"; a DataSet's "1.1::[0:100]" is read as "1.1")
    detector
        The detector's name in the file (e.g. "eiger")

    Returns
    -------
    dict
        "threshold" and "upper_threshold" (keV), None where the file has none
    """
    out: dict = {"threshold": None, "upper_threshold": None}
    with h5py.File(masterfile, "r") as h:
        path = f"{scan.split('::')[0]}/instrument/{detector}/camera_settings"
        if path not in h:
            return out
        g = h[path]
        if "threshold_energy" in g:
            out["threshold"] = float(g["threshold_energy"][()]) * 1e-3
        mode = g["threshold_diff_mode"][()] if "threshold_diff_mode" in g else b"OFF"
        mode = mode.decode() if isinstance(mode, bytes) else str(mode)
        if mode.upper() == "ON" and "threshold_energy2" in g:
            out["upper_threshold"] = float(g["threshold_energy2"][()]) * 1e-3
    return out


def filling_mode(masterfile: str, scan: str) -> str | None:
    """Read the storage ring's filling mode at a scan (``instrument/machine/filling_mode``), or None if not recorded.

    Parameters
    ----------
    masterfile
        The Bliss master file
    scan
        The scan (e.g. "1.1"; a DataSet's "1.1::[0:100]" is read as "1.1")
    """
    with h5py.File(masterfile, "r") as h:
        path = f"{scan.split('::')[0]}/instrument/machine/filling_mode"
        if path not in h:
            return None
        v = h[path][()]
    v = v.decode() if isinstance(v, bytes) else str(v)
    return v.strip()
