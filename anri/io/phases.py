"""Phases: each a name and a CIF, or an ImageD11 ``.par`` file where no CIF exists (theory page crystal, phases).

The CIF is the single source of a phase's lattice, space group and structure. Every stage takes the phases as one
table, name to file, the first the main phase:

- in a parameter file, the table ``[phases]`` (``Ni = "cif/Ni.cif"``), which every stage shares;
- on a command line, ``--phases Ni=cif/Ni.cif,TiN=cif/TiN.cif``, or a parameter file's name to take its table;
- from Python, a dict.

A ``.par`` file (lattice and space-group number alone) stands in for a missing CIF: every ``|F|^2`` is 1 and there is
no attenuation. A stage needs a table: ImageD11's ``pars.json`` is read only by ``python -m anri.io import``
(:func:`from_pars`). A stage stores
what it read, each file's text and hash included, in its provenance (:func:`write`).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
from collections.abc import Callable

import h5py
import numpy as np
from jax.typing import ArrayLike

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.9, 3.10
    import tomli as tomllib


def parse(value: str | list | dict | None) -> dict | None:
    """Return a phase table, name to file, from any of the forms a stage takes.

    Parameters
    ----------
    value
        A dict; "NAME=PATH,NAME=PATH" (the command line); a list of "NAME=PATH" (as provenance stores the table); or
        a parameter file (``.toml``), whose ``[phases]`` table is taken. None: no table

    Returns
    -------
    dict or None
        Name to path, in the order given (the first is the main phase)
    """
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items()}
    if isinstance(value, str) and value.endswith(".toml"):
        with open(value, "rb") as f:
            table = tomllib.load(f).get("phases")
        if not table:
            msg = f"{value} has no [phases] table"
            raise ValueError(msg)
        return parse(table)
    items = value.split(",") if isinstance(value, str) else list(value)
    out = {}
    for item in (i.strip() for i in items if i.strip()):  # a one-item list may end in a comma ("A=a.cif,")
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            msg = f"phases: {item!r} is not NAME=PATH"
            raise ValueError(msg)
        out[name.strip()] = path.strip()
    return out


def from_pars(parfile: str) -> dict:
    """Return the phases ImageD11's ``pars.json`` names, as a table of their ``.par`` files (for the import only).

    A file is looked up relative to ``pars.json``, or, if missing there (e.g. an absolute path from another machine),
    by its name beside ``pars.json``, as :func:`anri.io.imaged11.read_pars_json` does.
    """
    with open(parfile) as f:
        pj = json.load(f)
    pdir = os.path.dirname(os.path.abspath(parfile))

    def path(name: str) -> str:
        p = os.path.join(pdir, name)
        return p if os.path.exists(p) else os.path.join(pdir, os.path.basename(name))

    return {str(name): path(p["file"]) for name, p in pj.get("phases", {}).items()}


def load(table: dict, log: Callable | None = None) -> dict:
    """Read each phase of a table: its lattice, space group and, from a CIF, its structure.

    A CIF's space group must be in its number's standard setting (:func:`anri.crystal.structure.check_setting`).

    Parameters
    ----------
    table
        Name to file (:func:`parse`): a ``.cif``, or an ImageD11 ``.par``
    log
        Progress messages: each phase, and a warning for each ``.par``

    Returns
    -------
    dict
        Name to a dict: "name", "file" (absolute), "kind" ("cif" or "par"), "text" (the file's), "sha256",
        "lattice" [6] (angstrom, degrees), "space_group" (int) and "structure" (a ``Dans_Diffraction.Crystal``, or
        None for a ``.par``), in the table's order
    """
    from anri.crystal.structure import check_setting, lattice_parameters

    from .imaged11 import lattice_from_cell, read_par

    out = {}
    for name, path in table.items():
        path = os.path.abspath(path)
        with open(path, "rb") as f:
            raw = f.read()
        ph = {"name": name, "file": path, "text": raw.decode("utf-8", errors="replace"),
              "sha256": hashlib.sha256(raw).hexdigest()}  # fmt: skip
        if path.lower().endswith(".cif"):
            import Dans_Diffraction

            with contextlib.redirect_stdout(io.StringIO()):
                structure = Dans_Diffraction.Crystal(path)
            ph.update(kind="cif", structure=structure, space_group=check_setting(structure),
                      lattice=np.asarray(lattice_parameters(structure), float))  # fmt: skip
        elif path.lower().endswith(".par"):
            lattice, sg = lattice_from_cell(read_par(path))
            ph.update(kind="par", structure=None, space_group=sg, lattice=lattice)
        else:
            msg = f"phase {name}: {path} is neither a .cif nor a .par"
            raise ValueError(msg)
        if log is not None:
            lattice = np.asarray(ph["lattice"], float)
            log(f"phase {name}: lattice {', '.join(f'{v:.6g}' for v in lattice)}, space group "
                f"{ph['space_group']}, from {path}" + ("" if ph["kind"] == "cif" else
                " (no CIF: |F|^2 = 1, no attenuation, the space group's standard setting assumed)"))  # fmt: skip
        out[name] = ph
    return out


def structure_factors(phase: dict, hkl: ArrayLike, wavelength: float) -> np.ndarray:
    """Return ``|F|^2`` of reflections of a phase (:func:`load`): from its CIF, else 1 each."""
    from anri.crystal.structure import structure_factors as from_structure

    if phase["structure"] is None:
        return np.ones(np.shape(hkl)[0])
    return from_structure(phase["structure"], hkl, wavelength)


def attenuation(phase: dict, wavelength: float) -> float | None:
    """Return a phase's linear attenuation coefficient (1 / micrometre) at a wavelength (angstrom); None without a CIF."""
    from anri.crystal.structure import attenuation as from_structure

    if phase["structure"] is None:
        return None
    return from_structure(phase["structure"], 12.398419843320026 / wavelength)


def write(h: h5py.File, phases: dict) -> None:
    """Store what a stage read of its phases (:func:`load`) in its provenance: ``provenance/phases/<name>``.

    Each group's attributes hold "file", "kind", "sha256", "lattice" and "space_group", and its dataset "text"
    the file as read, so that a stage file says which crystal it was made for even after the file has changed.
    """
    group = h.require_group("provenance").create_group("phases")
    for name, ph in phases.items():
        g = group.create_group(name)
        for k in ("file", "kind", "sha256", "space_group"):
            g.attrs[k] = ph[k]
        g.attrs["lattice"] = np.asarray(ph["lattice"], float)
        g.create_dataset("text", data=ph["text"], dtype=h5py.string_dtype())


def read(h: h5py.File) -> dict:
    """Read back what :func:`write` stored: name to "file", "kind", "sha256", "lattice", "space_group" and "text".

    Empty for a stage file without phases (or written before stages stored them).
    """
    out = {}
    if "provenance/phases" not in h:
        return out
    for name, g in h["provenance/phases"].items():
        ph = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in g.attrs.items()}
        ph["lattice"] = np.asarray(ph["lattice"], float)
        ph["space_group"] = int(ph["space_group"])
        text = g["text"][()]
        ph["text"] = text.decode() if isinstance(text, bytes) else str(text)
        out[name] = ph
    return out


def write_cif(cif: str, out: str, lattice: ArrayLike, comment: str | None = None) -> str:
    """Write a CIF with another lattice: the structure of ``cif`` (space group, atoms) in a new cell.

    The one way Anri changes a phase's lattice, e.g. to a calibration's refined cell: a new CIF, never an override.
    Written by Dans Diffraction, with the cell in full precision and the space-group number as an integer (Dans
    Diffraction writes angles to 4 digits, and the number as "194.0", which it reads back as a magnetic group).
    Only isotropic displacements are written.

    Parameters
    ----------
    cif
        The CIF to start from
    out
        The CIF to write
    lattice
        [6] a, b, c (angstrom), alpha, beta, gamma (degrees)
    comment
        The CIF's header line (default: "written by anri from <cif>, lattice changed")

    Returns
    -------
    str
        ``out``
    """
    import Dans_Diffraction
    from Dans_Diffraction.functions_crystallography import write_cif as dans_write_cif

    from anri.crystal.structure import space_group

    with contextlib.redirect_stdout(io.StringIO()):
        structure = Dans_Diffraction.Crystal(cif)
    sg = space_group(structure)
    lp = [float(v) for v in np.ravel(lattice)]
    structure.new_cell(*lp)
    values = structure.update_cif()
    for key, v in zip(("_cell_length_a", "_cell_length_b", "_cell_length_c", "_cell_angle_alpha", "_cell_angle_beta",
                       "_cell_angle_gamma"), lp):  # fmt: skip
        values[key] = repr(v)
    values["_symmetry_Int_Tables_number"] = values["_space_group_IT_number"] = str(sg)
    with contextlib.redirect_stdout(io.StringIO()):  # it prints each CIF item it has no value for
        text = dans_write_cif(values, None, comment or f"written by anri from {os.path.abspath(cif)}, lattice changed")
    with open(out, "w") as f:
        f.write(text)
    return out
