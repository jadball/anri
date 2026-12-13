"""A stage's parameters: declared once, by the stage function; given by a call, a TOML file or the command line.

A stage is a plain function (input paths, keyword options, one file written). Its signature declares its options:
their names, types and defaults; its numpy docstring describes them. Everything else is made from those:

- the command line (:func:`add_options`): ``--name`` per option, its help the docstring's;
- the parameter file: TOML, one table per stage (``[histogram]``, ``[fit]`` ...), the same names and values
  (:func:`read`); ``"none"`` gives None to an option that takes it. A shared table (:data:`SHARED`: ``[phases]``) is
  the option of that name of every stage that takes it (:func:`stage_table`). The experiment's tables
  (:data:`EXPERIMENT`: ``[gonio]``, ``[beam]``, ``[detector.<name>]``, ``[optics.<name>]``) hold quantities with
  their units (:func:`quantity`). A file may build on others (``base = [...]``), merged by :func:`load`;
- the record (:func:`resolve`): every option's value, defaults included, and where each came from: ``"default"``,
  ``"file"``, ``"command line"`` or ``"call"`` (a Python call). The stage stores both in its file's provenance
  (:func:`anri.io.provenance.write_provenance`), and :func:`dumps` writes them back as a parameter file.

The precedence is the same everywhere: a default, then the file, then the command line.
"""

from __future__ import annotations

import argparse
import inspect
import math
import os
import re
import sys
from collections.abc import Callable
from functools import partial
from typing import Any, TypeVar

import numpy as np

T = TypeVar("T")

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.9, 3.10: the tomli package, which tomllib came from
    import tomli as tomllib

# parameters of a stage function that are not options: where it writes, and how it reports
NOT_OPTIONS = ("out", "command", "log", "callback", "origin", "check")
SOURCES = ("default", "file", "command line", "call")
# tables of a parameter file that are not a stage's: each is the option of its name of every stage that takes it
SHARED = ("phases",)
# tables of a parameter file that describe the experiment, not a stage's options (docs/source/theory/parameters.rst)
EXPERIMENT = ("gonio", "beam", "detector", "optics")
# keys of [gonio] that are the options of those names of every stage that takes them: the instrument and the roles
GONIO_OPTIONS = ("instrument", "omega", "dty")
# a stage's option naming its geometry file: a parameter file with [beam] or [detector] is it (stage_table)
GEOMETRY_OPTIONS = ("parfile", "pars_file")


def _descriptions(func: Callable) -> dict:
    """Each parameter's description in a numpy docstring's Parameters section, as one line of plain text."""
    lines = (inspect.getdoc(func) or "").splitlines()
    out: dict = {}
    names: list = []
    section = None
    for i, line in enumerate(lines):
        if i + 1 < len(lines) and set(lines[i + 1].strip()) == {"-"} and line.strip():
            section = line.strip()
            continue
        if section != "Parameters" or set(line.strip()) == {"-"}:
            continue
        if line and not line[0].isspace():
            names = [n.strip() for n in line.split(",")]
            for n in names:
                out[n] = ""
        elif line.strip():
            for n in names:
                out[n] = (out[n] + " " + line.strip()).strip()
    plain = re.compile(r":\w+:`~?([^`]+)`|``([^`]+)``")
    return {k: plain.sub(lambda m: m.group(1) or m.group(2), v) for k, v in out.items()}


def options(func: Callable, skip: tuple = ()) -> dict:
    """Return a stage's options from its signature: name to ``{"default", "annotation", "help"}``.

    Every parameter but :data:`NOT_OPTIONS` and ``skip`` (e.g. the source file, which provenance records on its own);
    ``"default"`` is ``inspect.Parameter.empty`` for a required one.
    """
    docs = _descriptions(func)
    out = {}
    for p in inspect.signature(func).parameters.values():
        if p.name in NOT_OPTIONS or p.name in skip:
            continue
        out[p.name] = {"default": p.default, "annotation": str(p.annotation), "help": docs.get(p.name, "")}
    return out


def _convert(text: str, annotation: str) -> object:
    """Convert a command-line value by an option's annotation (e.g. ``int | list[int]``, ``float | str | None``).

    A ``dict`` option takes ``NAME=VALUE,NAME=VALUE`` (string values).
    """
    if "None" in annotation and text.lower() == "none":
        return None
    if "dict" in annotation and "=" in text:
        pairs = [x.partition("=") for x in text.split(",") if x.strip()]
        if any(not sep for _, sep, _ in pairs):
            msg = f"{text!r} is not NAME=VALUE,NAME=VALUE"
            raise argparse.ArgumentTypeError(msg)
        return {k.strip(): v.strip() for k, _, v in pairs}
    if "list" in annotation and "," in text:
        kind = float if "list[float]" in annotation else int if "list[int]" in annotation else str
        return [kind(x) for x in text.split(",") if x.strip()]
    for kind in (int, float):
        if kind.__name__ in annotation:
            try:
                return kind(text)
            except ValueError:
                pass
    if "str" in annotation:
        return text
    msg = f"{text!r} is not a {annotation}"
    raise argparse.ArgumentTypeError(msg)


def _from_file(value: object, opt: dict) -> object:
    """Return a value from a file or the command line as the option takes it: "none" for None, a list for a tuple."""
    if "None" in opt["annotation"] and (
        (isinstance(value, str) and value.lower() == "none") or (isinstance(value, list) and value == ["none"])
    ):
        return None
    if isinstance(value, list) and (isinstance(opt["default"], tuple) or "tuple" in opt["annotation"]):
        return tuple(value)
    return value


def add_options(parser: argparse.ArgumentParser, *funcs: Callable, skip: tuple = ()) -> None:
    """Add every option of the stage functions to a command line, once each (the first function's help).

    A required parameter is a positional argument, which a parameter file may give instead; an option ``--name`` (``_`` as ``-``) that is absent from the
    parsed arguments unless given (so that :func:`resolve` can tell it from a default); a bool both ``--name`` and
    ``--no-name``; a tuple one or more values (``none`` alone for None, where it may be None).
    """
    seen = set(skip)
    for func in funcs:
        for name, o in options(func).items():
            if name in seen:
                continue
            seen.add(name)
            default = o["default"]
            if default is inspect.Parameter.empty:
                parser.add_argument(name, nargs="?", default=argparse.SUPPRESS, help=o["help"])
                continue
            flag = "--" + name.replace("_", "-")
            shown = "" if default is None else " ".join(map(str, default)) if isinstance(default, tuple) else default
            text = f"{o['help']} (default {shown})" if shown != "" else o["help"]
            if isinstance(default, bool):
                parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS, help=text)
            elif isinstance(default, tuple):
                parser.add_argument(flag, nargs="+", type=type(default[0]), default=argparse.SUPPRESS, help=text)
            elif "tuple" in o["annotation"]:  # numbers, or words; "none" for None
                convert = partial(_convert, annotation="float | str")
                parser.add_argument(flag, nargs="+", type=convert, default=argparse.SUPPRESS, help=text)
            else:
                convert = partial(_convert, annotation=o["annotation"])
                parser.add_argument(flag, type=convert, default=argparse.SUPPRESS, help=text)


def read(path: str, log: Callable | None = None, refit: list | tuple = ()) -> tuple[dict, str]:
    """Read a parameter file, its bases merged (:func:`load`): its tables and, for the record, the merged file.

    The text is the merged tables as TOML, then, as comments, the files read and where each value came from: one
    file that remakes the result. Each override of a value by a later file is logged, and so is ``refit`` (the
    quantities a stage fits, not checked against the chain: :func:`check_groups`).
    """
    loaded = load(path, refit)
    if refit and log is not None:
        log(f"parameters: {', '.join(refit)} fitted here: not checked against the chain's groups (par-partners)")
    for name, old, new in loaded["overrides"]:
        if log is not None:
            log(f"parameters: {name} from {new} overrides {old}")
    for msg in loaded["accepted"]:
        if log is not None:
            log(f"parameters: accepted (accept = [...]): {msg}")
    return loaded["tables"], merged_text(loaded)


def load(path: str, refit: list | tuple = ()) -> dict:
    """Read a parameter file and the files it builds on (``base``), merged (:eq:`par-merge`).

    The bases are read first, in order, each with its own bases, then the file itself; a file reached twice is read
    once, where it is first reached; a later value of a quantity replaces an earlier one. A fitted group (a ``group`` record and the quantities its file wrote beside it) goes
    together: a later file may replace it whole (every quantity of it), or leave it untouched and add other quantities
    and groups to its table (:func:`groups`), but not set some of its quantities. Relative paths are taken from the
    file that names them (bases, ``[phases]`` and a ``spatial`` table's ``file``). Every quantity (a table with a
    ``value``) needs a known unit. The merged chain must be consistent (:func:`check_groups`): every group's partners
    and held values from the fits it records, but where a file of the chain accepts the mismatch (``accept = [...]``,
    beside ``base``). A ``convergence`` in ``[beam]``, a ``sensor`` written as one quantity and two optics tables are
    refused (:ref:`theory_parameters`, "The beam and the detector's response").

    Parameters
    ----------
    path
        The parameter file
    refit
        Quantities a stage is about to fit from this file (:func:`check_groups`)

    Returns
    -------
    dict
        "tables" (merged, without ``base`` and ``accept``), "origins" (each value's full name, e.g.
        ``detector.eiger.pose.distance``, to the file it came from), "overrides" ((name, earlier file, later file) for
        each value replaced), "files" ((path, text) of each file read, in order), "accept" (the names accepted, every
        file's) and "accepted" (the mismatches they accepted, as messages)
    """
    acc: dict = {"tables": {}, "origins": {}, "overrides": [], "files": [], "accept": [], "seen": set()}
    _load(os.path.abspath(path), (), acc)
    del acc["seen"]
    _check_layout(acc["tables"])
    acc["accepted"] = check_groups(acc["tables"], acc["accept"], refit)
    check_files(acc["tables"])
    return acc


def _sha256(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_files(tables: dict, missing: str = "keep") -> dict:
    """Check, or fill in, the SHA-256 of each detector's distortion files and mask, in place.

    (:ref:`theory_parameters`, "Files by content".) A mask given as a path becomes ``{"file": path, "sha256": ...}``. A hash the tables give is checked against the
    file, a missing one computed. Paths must be absolute (as :func:`load` makes them) or relative to the working
    directory.

    Parameters
    ----------
    tables
        A parameter file's tables
    missing
        For a file that does not exist: "keep" its given hash, if any (to read a parameter file away from its data),
        or "error" (a stage about to read the file)

    Returns
    -------
    dict
        ``tables``

    Raises
    ------
    ValueError
        If a file's content differs from the hash given for it
    """

    def checked(path: str, given: object) -> object:
        if not os.path.exists(path):
            if missing == "error":
                msg = f"{path}, named by the parameter file, does not exist"
                raise FileNotFoundError(msg)
            return given
        got = _sha256(path)
        if given is not None and given != got:
            msg = f"{path} has sha256 {got}, not the {given} its parameter file gives: a different file"
            raise ValueError(msg)
        return got

    for det in (tables.get("detector") or {}).values():
        if not isinstance(det, dict):
            continue
        sp = det.get("spatial")
        if isinstance(sp, dict) and "file" in sp:
            files = sp["file"] if isinstance(sp["file"], list) else [sp["file"]]
            given = sp.get("sha256")
            given = [None] * len(files) if given is None else (given if isinstance(given, list) else [given])
            if len(given) != len(files):
                msg = f"spatial: {len(files)} files and {len(given)} sha256"
                raise ValueError(msg)
            got = [checked(f, g) for f, g in zip(files, given)]
            if all(g is not None for g in got):
                sp["sha256"] = got if isinstance(sp["file"], list) else got[0]
        m = det.get("mask")
        if m:
            table = m if isinstance(m, dict) else {"file": m}
            h = checked(table["file"], table.get("sha256"))
            if h is not None:  # nothing to add (an absent file without a hash): left as written
                det["mask"] = {**table, "sha256": h}
    return tables


def mask_path(det: dict) -> str | None:
    """Return the path of a detector table's mask (a path, or ``{"file": ..., "sha256": ...}``), or None."""
    m = det.get("mask")
    return (m.get("file") if isinstance(m, dict) else m) or None


def _load(path: str, chain: tuple, acc: dict) -> None:
    if path in chain:
        msg = f"parameter files build on themselves: {' -> '.join((*chain, path))}"
        raise ValueError(msg)
    if path in acc["seen"]:  # par-merge: a file reached twice is read once, where it was first reached
        return
    acc["seen"].add(path)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    tables = tomllib.loads(text)
    bases = tables.pop("base", [])
    if isinstance(bases, str) or not all(isinstance(b, str) for b in bases):
        msg = f'{path}: base must be a list of files, e.g. base = ["id11.toml"]'
        raise ValueError(msg)
    accept = tables.pop("accept", [])
    if isinstance(accept, str) or not all(isinstance(a, str) for a in accept):
        msg = f'{path}: accept must be a list of quantities, e.g. accept = ["optics.al_crl.convergence"]'
        raise ValueError(msg)
    acc["accept"] += [a for a in accept if a not in acc["accept"]]
    folder = os.path.dirname(path)
    for b in bases:
        _load(os.path.normpath(os.path.join(folder, b)), (*chain, path), acc)
    _absolute(tables, folder)
    _merge(acc, acc["tables"], tables, path, "")
    acc["files"].append((path, text))


def _paths(tables: dict, fix: Callable) -> None:
    """Apply ``fix`` to every path a parameter file names, in place.

    They are ``[phases]``, every ``spatial`` table's ``file``, each detector's ``mask``, and ``gonio.instrument``
    unless it names a built-in instrument (:data:`anri.geom.instrument.INSTRUMENTS`).
    """
    from anri.geom.instrument import INSTRUMENTS

    def one(p: object) -> object:
        return fix(p) if isinstance(p, str) else p

    phases = tables.get("phases")
    if isinstance(phases, dict):
        for k, v in phases.items():
            phases[k] = one(v)
    gonio = tables.get("gonio")
    if isinstance(gonio, dict) and gonio.get("instrument") not in (None, *INSTRUMENTS):
        gonio["instrument"] = one(gonio["instrument"])
    for det in (tables.get("detector") or {}).values():
        if isinstance(det, dict) and "mask" in det:
            m = det["mask"]
            if isinstance(m, dict) and "file" in m:
                m["file"] = one(m["file"])
            else:
                det["mask"] = one(m)

    def walk(t: dict) -> None:
        for k, v in t.items():
            if isinstance(v, dict):
                if k == "spatial" and "file" in v:
                    v["file"] = [one(x) for x in v["file"]] if isinstance(v["file"], list) else one(v["file"])
                walk(v)

    walk(tables)


def _absolute(tables: dict, folder: str) -> None:
    """Make the paths a file names absolute, from its folder (:func:`_paths`)."""
    _paths(tables, lambda p: p if os.path.isabs(p) else os.path.normpath(os.path.join(folder, p)))


def relative(tables: dict, folder: str) -> dict:
    """Return the tables with the paths they name (:func:`_paths`) relative to a folder: a file to be written there.

    A path on another drive (Windows) stays absolute.
    """
    import copy

    def rel(p: str) -> str:
        try:
            return os.path.relpath(p, folder) if os.path.isabs(p) else p
        except ValueError:
            return p

    out = copy.deepcopy(tables)
    _paths(out, rel)
    return out


def _toml_value(v: object) -> str:
    """One value as TOML, a table inline."""
    import tomli_w

    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(x)}" for k, x in v.items()) + " }"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return tomli_w.dumps({"x": v})[4:].strip()


def _toml_key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else '"' + k.replace("\\", "\\\\").replace('"', '\\"') + '"'


def dumps_tables(tables: dict, header: str = "") -> str:
    """Write a parameter file's tables as TOML, each quantity, group record and distortion pointer on one line."""
    lines = [header] if header else []

    def table(t: dict, path: str) -> None:
        leaves = {k: v for k, v in t.items() if _is_leaf(k, v)}
        if leaves or not path:
            if path:
                lines.extend(["", f"[{path}]"])
            lines.extend(f"{_toml_key(k)} = {_toml_value(v)}" for k, v in leaves.items())
        for k, v in t.items():
            if not _is_leaf(k, v):
                table(v, f"{path}.{_toml_key(k)}" if path else _toml_key(k))

    table(tables, "")
    return "\n".join(lines).lstrip("\n") + "\n"


def _is_quantity(v: object) -> bool:
    return isinstance(v, dict) and "value" in v


def _check_quantity(name: str, q: dict, path: str) -> None:
    unit = q.get("unit")
    if unit is None or _kind(unit) is None:
        msg = f"{path}: {name} has {'no unit' if unit is None else f'an unknown unit {unit!r}'}"
        raise ValueError(msg)
    if "su" in q and q["su"] is not None and isinstance(q["value"], list) != isinstance(q["su"], list):
        msg = f"{path}: {name}'s su must have its value's shape"
        raise ValueError(msg)


# tables that are one value: a group's record, and a distortion file's pointer (replaced whole, never merged)
_ATOMIC = ("group", "spatial", "mask")
_GROUP_KEYS = ("group", "correlation")


def _is_leaf(k: str, v: object) -> bool:
    return not isinstance(v, dict) or _is_quantity(v) or k in _ATOMIC


def _leaves(t: dict, prefix: str) -> list:
    out = []
    for k, v in t.items():
        out += [f"{prefix}{k}"] if _is_leaf(k, v) else _leaves(v, f"{prefix}{k}.")
    return out


def _merge(acc: dict, into: dict, new: dict, path: str, prefix: str) -> None:
    """Merge a file's tables into the accumulated ones (par-merge), recording origins and overrides."""
    for k, v in new.items():
        name = f"{prefix}{k}"
        old = into.get(k)
        if _is_leaf(k, v):
            if _is_quantity(v):
                _check_quantity(name, v, path)
            if k in into and not _is_leaf(k, old):
                msg = f"{path}: {name} is a value here and a table in an earlier file"
                raise ValueError(msg)
            if k in into:
                acc["overrides"].append((name, acc["origins"][name], path))
            into[k], acc["origins"][name] = v, path
            continue
        if k in into and _is_leaf(k, old):
            msg = f"{path}: {name} is a table here and a value in {acc['origins'][name]}"
            raise ValueError(msg)
        if isinstance(v, dict) and ("group" in v or (isinstance(old, dict) and "group" in old)):
            _merge_groups(acc, into, k, v, path, name)
            continue
        _merge(acc, into.setdefault(k, {}), v, path, name + ".")


def groups(table: dict) -> list:
    """Return a table's fitted groups: each record with its ``quantities`` (names in the table) and ``correlation``.

    A file writes one group per table (``group`` and ``correlation`` keys; its members the record's ``quantities``,
    or, without them, every quantity of the table); a merged table may hold several, as a list of records naming
    their quantities (:eq:`par-merge`).
    """
    g = table.get("group")
    if g is None:
        return []
    if isinstance(g, list):
        return [dict(r) for r in g]
    every = [k for k, v in table.items() if k not in _GROUP_KEYS and _is_quantity(v)]
    out = {**g, "quantities": list(g.get("quantities") or every)}  # a record naming its members: those only
    if "correlation" in table:
        out["correlation"] = table["correlation"]
    return [out]


def _merge_groups(acc: dict, into: dict, k: str, v: dict, path: str, name: str) -> None:
    """Merge a table that holds a fitted group, or onto one that does (par-merge).

    An earlier group none of whose quantities the new table sets stays; one all of whose quantities it sets is
    replaced (its record and correlation go, logged); one only some of whose quantities it sets is refused: a value is
    only as good as the values it was fitted with.
    """
    got = into.get(k)
    old = got if isinstance(got, dict) else {}
    given = {q for q, x in v.items() if q not in _GROUP_KEYS and _is_quantity(x)}
    kept = []
    for g in groups(old):
        members = set(g["quantities"])
        if not members & given:
            kept.append(g)
        elif members <= given:
            note = f"{name}.group of {sorted(members)} (dropped with its group: every quantity set again)"
            acc["overrides"].append((note, acc["origins"].get(f"{name}.group"), path))
        else:
            msg = (f"{path}: sets {sorted(given & members)} of the group {name} (from "
                   f"{acc['origins'].get(name + '.group')}) but not {sorted(members - given)}: a fitted group is "
                   "replaced whole or not at all")  # fmt: skip
            raise ValueError(msg)
    new = groups(v)
    table = into.setdefault(k, {})
    table.pop("group", None)
    table.pop("correlation", None)
    _merge(acc, table, {q: x for q, x in v.items() if q not in _GROUP_KEYS}, path, name + ".")
    every = kept + new
    present = {q for q, x in table.items() if _is_quantity(x)}
    if len(every) == 1 and set(every[0]["quantities"]) == present:  # one group, every quantity its: as a file writes it
        record = {q: x for q, x in every[0].items() if q != "correlation"}
        table["group"] = record
        if "correlation" in every[0]:
            table["correlation"] = every[0]["correlation"]
    elif every:
        table["group"] = every
    acc["origins"].pop(f"{name}.correlation", None)
    acc["origins"][f"{name}.group"] = path
    if "correlation" in table:
        acc["origins"][f"{name}.correlation"] = path


def merged_text(loaded: dict) -> str:
    """Write a loaded parameter file (:func:`load`) back as one TOML file, with where each value came from."""
    lines = ["# merged by anri from, in order:", *[f"#   {p}" for p, _ in loaded["files"]]]
    if loaded.get("accept"):
        lines.append(f"accept = {_toml_value(loaded['accept'])}")
    body = dumps_tables(loaded["tables"], "\n".join(lines))
    origins = ["", "# where each value came from:", *[f"#   {k} <- {v}" for k, v in sorted(loaded["origins"].items())]]
    return body + "\n".join(origins) + "\n"


# a quantity's tier, by what it is shared across (docs/source/theory/parameters.rst, "Files and tiers")
TIERS = ("station", "detector", "detector_energy", "beam", "optics", "setup", "block")


def tier(name: str) -> str | None:
    """Return the tier of a quantity, from its full name (``detector.eiger.pose.distance``), or None for none.

    (:ref:`theory_parameters`, "Files and tiers".) One of :data:`TIERS`: ``[gonio]``'s instrument and roles the
    station's; a detector's shape, pixels, o-matrix, mask, distortion, ``max_rate`` and sensor thickness the
    detector's; its thresholds, the sensor's absorption length and its ``psf`` the detector's at the energy
    (``detector_energy``); the wavelength, bandwidth and polarisation the beam's; an ``[optics.<name>]`` table's the
    optics'; a detector's pose the setup's; ``[gonio.offsets]`` and the beam's profile, size and fwhm the block's.
    """
    parts = re.sub(r"\[\d+\]$", "", name).split(".")
    top, rest = parts[0], parts[1:]
    if top == "gonio":
        return "block" if rest[:1] in (["offsets"], ["axis"]) else "station"
    if top == "beam":
        return "block" if rest[:1] in (["profile"], ["size"], ["fwhm"]) else "beam"
    if top == "optics":
        return "optics"
    if top == "detector":
        rest = rest[1:]  # the detector's name
        if rest[:1] == ["pose"]:
            return "setup"
        if rest[:1] in (["psf"], ["threshold"], ["upper_threshold"]) or rest[:2] == ["sensor", "absorption"]:
            return "detector_energy"
        return "detector"
    return None


def _check_layout(tables: dict) -> None:
    """Refuse a chain with a convergence in ``[beam]``, a sensor written as one quantity, or two optics tables."""
    if "convergence" in (tables.get("beam") or {}):
        msg = ("[beam] convergence: the convergence is the optics', written in the lens's table, e.g. "
               "[optics.al_crl] convergence = { value = [8e-5, 8e-5], unit = \"rad\" }; the block's base list names the "
               "lens's file")  # fmt: skip
        raise ValueError(msg)
    for name, det in (tables.get("detector") or {}).items():
        if isinstance(det, dict) and _is_quantity(det.get("sensor")):
            msg = (f"detector.{name}.sensor is one quantity of two tiers: write [detector.{name}.sensor] with "
                   "thickness (the detector's) and absorption (its absorption length at the energy), in um")  # fmt: skip
            raise ValueError(msg)
    optics = tables.get("optics") or {}
    if len(optics) > 1:
        msg = f"the chain has {len(optics)} optics tables, {sorted(optics)}: a block's base list names the one lens that was in"
        raise ValueError(msg)


def _get(tables: dict, name: str) -> Any:  # noqa: ANN401 - a TOML value: a table or a number
    """Return a value of the tables by its full name (``detector.eiger.pose.distance``), or None."""
    t: Any = tables
    for k in name.split("."):
        if not isinstance(t, dict) or k not in t:
            return None
        t = t[k]
    return t


def _strip(name: str) -> str:
    """Return a full name without its index (``detector.eiger.pose.tilts[0]`` -> ``detector.eiger.pose.tilts``)."""
    return re.sub(r"\[\d+\]$", "", name)


def _all_groups(tables: dict, prefix: str = "") -> list:
    """Every fitted group of the tables: (its table's full name, its record from :func:`groups`)."""
    out = []
    for k, v in tables.items():
        if isinstance(v, dict) and not _is_quantity(v) and k not in _ATOMIC:
            name = f"{prefix}{k}"
            out += [(name, g) for g in groups(v)]
            out += _all_groups(v, name + ".")
    return out


def _held(g: dict, where: str) -> dict:
    """Return a group's held values, name to fit id or quantity; refuse the list of names written before partners."""
    held = g.get("held") or {}
    if isinstance(held, list):
        msg = (f"{where}: the group's held is a list of names, written before held values recorded their fits: write "
               "the calibration again (python -m anri.calib params)")  # fmt: skip
        raise ValueError(msg)  # noqa: TRY004 - a file's content, refused as every other (load raises ValueError)
    return held


def check_groups(tables: dict, accept: list | tuple = (), refit: list | tuple = ()) -> list:
    """Check that a merged chain's fitted groups are consistent (:eq:`par-partners`); return the accepted mismatches.

    Every partner of a group that the chain holds must be in a group of the same fit, or of a fit that held one of
    the other's values (or whose values the other held). Every value a group held must be in the chain from where it
    was: in a group of the fit id recorded, or, held as a value, not fitted and equal (its value and unit). A
    partner or held value in ``refit`` is not checked: a stage fits it from this chain, and what it writes records
    what it held (:ref:`theory_parameters`, "A stage checks what it holds").

    Parameters
    ----------
    tables
        A merged chain (:func:`load`)
    accept
        Quantities whose groups' mismatches are accepted (logged by :func:`read`), not refused
    refit
        Full names of the quantities a stage fits from this chain; ``*`` matches any one name, as the detector's in
        ``detector.*.pose.distance``

    Returns
    -------
    list
        Each accepted mismatch, as a message

    Raises
    ------
    ValueError
        At the first group with a mismatch not accepted, naming both quantities and both fits
    """
    import fnmatch

    def refitted(name: str) -> bool:
        return any(fnmatch.fnmatchcase(_strip(name), r) and _strip(name).count(".") == r.count(".") for r in refit)

    every = _all_groups(tables)
    index = {f"{t}.{q}": (t, g) for t, g in every for q in g["quantities"]}

    def from_where(name: str) -> str:
        if name not in index:
            return "no fit" if _get(tables, name) is not None else "nothing (it is not in the chain)"
        g = index[name][1]
        return f"fit {g.get('id')} ({g.get('fitted')})"

    def consistent(g: dict, tg: str, k: dict, tk: str) -> bool:  # par-partners
        if g.get("id") == k.get("id"):
            return True
        hg = {_strip(q): r for q, r in _held(g, tg).items()}
        hk = {_strip(q): r for q, r in _held(k, tk).items()}
        return any(hg.get(f"{tk}.{q}") == k.get("id") for q in k["quantities"]) or any(
            hk.get(f"{tg}.{q}") == g.get("id") for q in g["quantities"])

    accepted = []
    for t, g in every:
        members = [f"{t}.{q}" for q in g["quantities"]]
        first = members[0] if members else t
        problems, pairs = [], set()
        for q in g.get("partners") or []:
            if _get(tables, q) is None or refitted(q):
                continue  # absent (another lens's optics, another setup's), or about to be fitted here
            k = index.get(q)
            pair = None if k is None else (k[0], k[1].get("id"))
            if (k is None or not consistent(g, t, k[1], k[0])) and pair not in pairs:  # once per group of the chain
                pairs.add(pair)
                problems.append(f"{first} was fitted with {q} from fit {g.get('id')}; this chain has it from "
                                f"{from_where(q)}")  # fmt: skip
        for q, r in _held(g, t).items():
            name = _strip(q)
            if offset_reference(name, r):
                continue  # the pose follows the beam to the chain's offsets (load_geometry, par-beam-move)
            if refitted(name):
                continue  # about to be fitted here
            if isinstance(r, str):
                k = index.get(name)
                if k is None or k[1].get("id") != r:
                    problems.append(f"{first} was fitted holding {q} from fit {r}; this chain has it from "
                                    f"{from_where(name)}")  # fmt: skip
                continue
            got = _get(tables, name)
            same = _is_quantity(got) and got["value"] == r.get("value") and got.get("unit") == r.get("unit")
            if name in index or not same:
                was = f"{r.get('value')} {r.get('unit')} ({r.get('source', 'set')})"
                now = (from_where(name) if name in index else
                       "nothing" if not _is_quantity(got) else f"{got['value']} {got.get('unit')}")  # fmt: skip
                problems.append(f"{first} was fitted holding {q} = {was}; this chain has {now}")
        if not problems:
            continue
        if any(m in accept for m in members):
            accepted += problems
            continue
        msg = ("; ".join(problems) + f". A value is only as good as the values it was fitted with: choose files fitted "
               f'together, or accept the mismatch in the block (accept = ["{first}"]), which is logged')  # fmt: skip
        raise ValueError(msg)
    return accepted


def value_of(tables: dict, name: str) -> dict | None:
    """Return a quantity of the tables by its full name (``gonio.offsets.dty``), or None if they have none."""
    got = _get(tables, _strip(name))
    return got if _is_quantity(got) else None


def offset_reference(name: str, held: object) -> bool:
    """Whether a held value is a translation's offset the pose was fitted at, its reference (:eq:`par-beam-move`).

    Such a value is not checked against the chain (:func:`check_groups`): :func:`load_geometry` moves the pose with
    the beam to the chain's offsets instead.
    """
    return name.startswith("gonio.offsets.") and isinstance(held, dict) and "value" in held and _kind(str(held.get("unit"))) == "length"


def held_record(tables: dict, name: str, own: dict | None = None) -> object:
    """Return where a held value came from, as a group records it (:ref:`theory_parameters`, "Quantities fitted together").

    The id of the fit whose group holds it in the tables, or the quantity itself (value, unit, source) for a value no
    fit made; None if the tables do not have it.

    Parameters
    ----------
    tables
        The chain the fit started from (:func:`load`)
    name
        The held value's full name (with an index for one number of a list)
    own
        {full name: id} of the quantities the fit itself wrote: a number of its own group that it held
    """
    base = _strip(name)
    if own is not None and base in own:
        return own[base]
    for t, g in _all_groups(tables):
        if base in (f"{t}.{q}" for q in g["quantities"]):
            return g.get("id")
    q = _get(tables, base)
    if not _is_quantity(q):
        return None
    return {"value": q["value"], "unit": q["unit"], "source": q.get("source", "set")}


def fits(path: str) -> str:
    """Return the graph of fits behind a parameter file's chain, as text: each fit, what it wrote and held.

    For each fit id: its calibration file, each quantity it wrote (and the file of the chain it came from), its
    partners and what it held, each with the fit it came from (an arrow to another fit is an edge of the graph); then
    the mismatches the chain accepts.
    """
    loaded = load(path)
    tables, origins = loaded["tables"], loaded["origins"]
    by_id: dict = {}
    for t, g in _all_groups(tables):
        f = by_id.setdefault(g.get("id"), {"fitted": g.get("fitted"), "wrote": [], "held": {}})
        for q in g["quantities"]:
            f["wrote"].append(f"{t}.{q}")
        f["held"].update(_held(g, t))
    lines = [f"fits behind {os.path.abspath(path)}:"]
    for fid, f in by_id.items():
        lines.append(f"fit {fid}: {f['fitted']}")
        for q in f["wrote"]:
            lines.append(f"  wrote {q}  <- {origins.get(q, '?')}")
        for q, r in sorted(f["held"].items()):
            if isinstance(r, str):
                lines.append(f"  held {q}  <- fit {r}" + ("" if r in by_id or r == fid else " (not in this chain)"))
            else:
                lines.append(f"  held {q} = {r.get('value')} {r.get('unit')} ({r.get('source', 'set')})")
    lines += [f"accepted: {m}" for m in loaded["accepted"]]
    return "\n".join(lines)


def detector(tables: dict, name: str | None = None) -> tuple[str, dict]:
    """Return a parameter file's detector table by name, or its only one: (name, table).

    Parameters
    ----------
    tables
        From :func:`load`
    name
        The detector (``[detector.<name>]``); None: the only one, refused if there are several
    """
    dets = tables.get("detector", {})
    if name is None:
        if len(dets) != 1:
            msg = f"name the detector: the parameters have {sorted(dets) or 'none'}"
            raise KeyError(msg)
        name = str(next(iter(dets)))
    if name not in dets:
        msg = f"no detector {name!r} (the parameters have {sorted(dets)})"
        raise KeyError(msg)
    return str(name), dets[name]


def stage_table(tables: dict, stage: str, func: Callable, path: str | None = None) -> dict:
    """Return a stage's table of a parameter file (:func:`read`), with the shared values it takes.

    Each shared table (:data:`SHARED`) is the option of its name of every stage that takes one, and so is each key of
    ``[gonio]`` in :data:`GONIO_OPTIONS` (the instrument and the stages playing the roles). A file with a ``[beam]``
    or ``[detector]`` table (its ``path``) is the geometry file of every stage that takes one
    (:data:`GEOMETRY_OPTIONS`).
    """
    table = dict(tables.get(stage) or {})
    takes = options(func)
    shared = {name: (tables[name], f"the table [{name}]") for name in SHARED if name in tables}
    gonio = tables.get("gonio") or {}
    shared.update({name: (gonio[name], f"gonio.{name}") for name in GONIO_OPTIONS if name in gonio})
    if path is not None and ("beam" in tables or "detector" in tables):
        where = "the parameter file's [beam] and [detector]"
        shared.update({name: (os.path.abspath(path), where) for name in GEOMETRY_OPTIONS})
    for name, (value, where) in shared.items():
        if name in takes:
            if name in table:
                msg = f"{name} is given twice: as {where} and in [{stage}]"
                raise KeyError(msg)
            table[name] = value
    return table


def resolve(func: Callable, given: dict, table: dict | None = None, skip: tuple = ()) -> tuple[dict, dict]:
    """Return a stage's keyword arguments and where each came from: a default, then the file, then the command line.

    Parameters
    ----------
    func
        The stage function
    given
        Values given on the command line (parsed by :func:`add_options`); those the stage does not take are ignored
        (a ``run`` command line holds every stage's)
    table
        The stage's table of a parameter file (:func:`stage_table`); a name the stage does not take is an error
    skip
        Parameters given otherwise (:func:`options`)

    Returns
    -------
    kwargs: dict
        Every option's value, for ``func(**kwargs)``
    sources: dict
        Every option's source: "default", "file" or "command line"
    """
    opts = options(func, skip)
    table = table or {}
    unknown = set(table) - set(opts)
    if unknown:
        msg = f"{getattr(func, '__name__', func)} has no options {sorted(unknown)}"
        raise KeyError(msg)
    kwargs, sources = {}, {}
    for name, o in opts.items():
        if name in given:
            kwargs[name], sources[name] = _from_file(given[name], o), "command line"
        elif name in table:
            kwargs[name], sources[name] = _from_file(table[name], o), "file"
        elif o["default"] is not inspect.Parameter.empty:
            kwargs[name], sources[name] = o["default"], "default"
        else:
            msg = f"{getattr(func, '__name__', func)} needs {name}"
            raise KeyError(msg)
    return kwargs, sources


def record(func: Callable, values: dict, origin: dict | None = None, skip: tuple = ()) -> tuple[dict, dict, str | None]:
    """Return what a stage records of its options: their values, their sources and the parameter file's text.

    Parameters
    ----------
    func
        The stage function
    values
        Its arguments (e.g. ``locals()`` at its start); only its options are kept
    origin
        From the command line: "sources" (:func:`resolve`) and "text" (the parameter file's, or None). None for a
        Python call: an option equal to its default is "default", any other "call"
    skip
        Parameters recorded otherwise (:func:`options`), e.g. the source file

    Returns
    -------
    options, sources: dict
        Every option's value (None included) and source
    text: str or None
        The parameter file
    """
    opts = options(func, skip)
    vals = {k: values[k] for k in opts}
    if origin is not None:
        return vals, {k: origin["sources"][k] for k in opts}, origin.get("text")
    same = {k: o["default"] is not inspect.Parameter.empty and _same(vals[k], o["default"]) for k, o in opts.items()}
    return vals, {k: "default" if same[k] else "call" for k in opts}, None


def _same(a: object, b: object) -> bool:
    """Whether a value is its default (a list is its tuple)."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return list(a) == list(b)
    return type(a) is type(b) and a == b


def dumps(tables: dict) -> str:
    """Write a parameter file: stage name to its options (None as "none", tuples as lists)."""
    import tomli_w

    def value(v: object) -> object:
        return "none" if v is None else list(v) if isinstance(v, tuple) else v

    return tomli_w.dumps({s: {k: value(v) for k, v in t.items()} for s, t in tables.items()})


# the size of each unit in anri's units (docs/source/theory/parameters.rst, par-quantity), by kind: lengths in
# micrometres, angles in degrees, pixels and plain numbers as they are
_UNITS = {
    "length": {"um": 1.0, "mm": 1e3, "m": 1e6, "nm": 1e-3, "angstrom": 1e-4},
    "angle": {"deg": 1.0, "rad": 180.0 / math.pi, "mrad": 0.18 / math.pi},
    "pixel": {"px": 1.0},
    "number": {"1": 1.0},
    "energy": {"keV": 1.0, "eV": 1e-3},
    "rate": {"1/s": 1.0},
    "signal": {"ADU": 1.0},
    "time": {"s": 1.0, "ms": 1e-3},
}


def quantity(value: object, unit: str, source: str = "set", su: object = None) -> dict:
    """Return a quantity as a parameter file writes it (:eq:`par-quantity`): its value, unit, source and su.

    Arrays are written as lists; ``su`` is left out when None (unknown).
    """
    if _kind(unit) is None:
        msg = f"unknown unit {unit!r} (known: {[u for k in _UNITS.values() for u in k]})"
        raise ValueError(msg)
    out = {"value": _plain(value), "unit": unit, "source": source}
    if su is not None:
        out["su"] = _plain(su)
    return out


def correlation(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a covariance as the standard uncertainties and correlation a parameter file writes (:eq:`par-corr`).

    The correlation is exactly symmetric, with an exact unit diagonal: a computed covariance is symmetric only to
    its rounding.

    Parameters
    ----------
    cov
        [n, n] covariance (float64)

    Returns
    -------
    tuple
        (su [n], correlation [n, n])
    """
    cov = np.asarray(cov, np.float64)
    su = np.sqrt(np.diag(cov))
    c = (cov + cov.T) / (2.0 * np.outer(su, su))
    np.fill_diagonal(c, 1.0)
    return su, c


def value_in(q: dict, unit: str) -> np.ndarray:
    """Return a quantity's value in another unit of the same kind (:eq:`par-quantity`), as a float64 array."""
    kind = _kind(q["unit"])
    if kind is None or kind != _kind(unit):
        msg = f"cannot give a quantity in {q['unit']!r} in {unit!r}"
        raise ValueError(msg)
    scale = _UNITS[kind][q["unit"]] / _UNITS[kind][unit]
    return np.asarray(q["value"], np.float64) * scale


def wavelength(q: dict, unit: str = "angstrom") -> float:
    """Return the beam's wavelength in a length unit, from a wavelength or an energy (:eq:`par-energy`)."""
    if _kind(q["unit"]) == "energy":
        return float(value_in({"value": HC / float(value_in(q, "keV")), "unit": "angstrom"}, unit))
    return float(value_in(q, unit))


HC = 12.398419843320026  # keV angstrom, exact from the SI (2019): par-energy


def _kind(unit: str) -> str | None:
    return next((k for k, units in _UNITS.items() if unit in units), None)


def _plain(v: object) -> object:
    """Return a value as TOML takes it: floats and lists of floats (numpy arrays and scalars converted)."""
    if isinstance(v, (np.ndarray, np.generic)):
        v = v.tolist()
    return [_plain(x) for x in v] if isinstance(v, (list, tuple)) else v


def detector_table(det: dict, shape: tuple | None, source: str) -> dict:
    """Return a ``[detector.<name>]`` table from :eq:`frm-det`'s parameters (ImageD11's keys, lengths in micrometres).

    The table holds the detector's shape (slow, fast), o-matrix (o11, o12, o21, o22) and pixel size (p_z, p_y: slow,
    fast), and its pose: the group a calibration fits (distance, the beam centre (z_c, y_c) in raw pixels, the tilts).
    A shape of None (an ImageD11 file has none) is left out.
    """
    out = {} if shape is None else {"shape": [int(shape[0]), int(shape[1])]}
    return out | {
        "orientation": [int(det[k]) for k in ("o11", "o12", "o21", "o22")],
        "pixel_size": quantity([det["z_size"], det["y_size"]], "um", source),
        "pose": {
            "distance": quantity(det["distance"], "um", source),
            "centre": quantity([det["z_center"], det["y_center"]], "px", source),
            "tilts": quantity([det["tilt_x"], det["tilt_y"], det["tilt_z"]], "rad", source),
        },
    }


def detector_pars(table: dict) -> dict:
    """Return :eq:`frm-det`'s parameters (ImageD11's keys, micrometres and radians) from a ``[detector.<name>]`` table."""
    pose = table["pose"]
    (z_size, y_size), (z_c, y_c) = value_in(table["pixel_size"], "um").tolist(), value_in(pose["centre"], "px").tolist()
    tilt_x, tilt_y, tilt_z = value_in(pose["tilts"], "rad").tolist()
    o11, o12, o21, o22 = table["orientation"]
    return {"distance": float(value_in(pose["distance"], "um")), "y_center": y_c, "z_center": z_c, "y_size": y_size,
            "z_size": z_size, "tilt_x": tilt_x, "tilt_y": tilt_y, "tilt_z": tilt_z, "o11": o11, "o12": o12,
            "o21": o21, "o22": o22}  # fmt: skip


def gonio_offsets(gonio: dict, inst: dict, omega: str, tilt: str | None = None, dty: str | None = None) -> dict:
    """Return an imported ``[gonio.axis]`` table as offsets of an instrument's stages by name (:eq:`frm-axis-tilt`).

    Parameters
    ----------
    gonio
        An importer's ``gonio`` table (:func:`anri.io.imaged11.import_pars`, :func:`anri.io.dct.read_parameters`):
        ``axis.direction``, and optionally ``axis.offset`` (where the axis passes the beam) and ``axis.sample_turn``
        (:eq:`par-roll-stack`'s turn of the sample about the axis, which becomes the ``omega`` stage's offset)
    inst
        The instrument (:func:`anri.geom.instrument.load`); its other stages are taken to read zero
    omega, tilt, dty
        The names of the stages playing ω, the tilt below it that holds the axis's direction (None: the wedge,
        :func:`anri.geom.instrument.axis_offsets`), and dty (for ``axis.offset``; None to leave dty's offset out)

    Returns
    -------
    dict
        The ``[gonio.offsets]`` table: stage name to a quantity (degrees or micrometres, source "imported")
    """
    from anri.geom import instrument

    axis = gonio["axis"]
    offset = float(value_in(axis["offset"], "um")) if "offset" in axis else 0.0
    got = instrument.axis_offsets(inst, value_in(axis["direction"], "1"), omega, tilt,
                                  dty if "offset" in axis else None, offset)  # fmt: skip
    out = {k: quantity(v, "um" if k == dty else "deg", "imported") for k, v in got.items()}
    if "sample_turn" in axis:
        out[omega] = quantity(float(value_in(axis["sample_turn"], "deg")), "deg", "imported")
    return out


def scan_gonio(tables: dict, inst: dict, omega: str, dty: str | None) -> dict:
    """Return a scan's goniometer from a parameter file's ``[gonio.offsets]`` (:ref:`theory_parameters`).

    Parameters
    ----------
    tables
        From :func:`load`
    inst
        The instrument (:func:`anri.geom.instrument.load`); an offset of a stage it does not have is refused
    omega, dty
        The names of the stages the scan turns and steps

    Returns
    -------
    dict
        The description for :func:`anri.geom.instrument.gonio_frame`: "instrument", "omega", "dty", "offsets" (stage
        name to offset, degrees for a rotation, micrometres for a translation)
    """
    from anri.geom import instrument

    offs = {}
    for name, q in ((tables.get("gonio") or {}).get("offsets") or {}).items():
        if name in _GROUP_KEYS:  # the table's record as a fitted group, not a stage
            continue
        stage = inst["stages"][instrument.index(inst, name)]
        offs[name] = float(value_in(q, "deg" if stage["kind"] == "rotation" else "um"))
    return {"instrument": inst, "omega": omega, "dty": dty, "offsets": offs}


def lab_pars(tables: dict, name: str | None = None) -> tuple[str, dict]:
    """Return a detector's parameters in the lab, from a parameter file: (its name, ImageD11's keys).

    The detector's :eq:`frm-det` parameters (:func:`detector_pars`) and the wavelength in Å, with wedge and chi zero
    (the goniometer is the instrument's: :func:`scan_gonio`), for the functions that take ImageD11's keys
    (:func:`anri.io.imaged11.geom_from_pars`).

    Parameters
    ----------
    tables
        From :func:`load`, with ``[beam]`` and ``[detector.<name>]``
    name
        The detector; None: the only one
    """
    name, det = detector(tables, name)
    if "wavelength" not in (tables.get("beam") or {}):
        msg = "the parameters have no [beam] wavelength"
        raise KeyError(msg)
    pars = detector_pars(det) | {"wavelength": wavelength(tables["beam"]["wavelength"], "angstrom"), "wedge": 0.0,
                                 "chi": 0.0, "omegasign": 1.0, "t_x": 0.0, "t_y": 0.0, "t_z": 0.0}  # fmt: skip
    return name, pars


def response(tables: dict, name: str | None = None) -> dict:
    """Return the beam's spreads and a detector's response from a parameter file, in anri's units, None where absent.

    (:ref:`theory_parameters`, "The beam and the detector's response".)

    Parameters
    ----------
    tables
        From :func:`load`
    name
        The detector; None: the only one (none at all: its values are None)

    Returns
    -------
    dict
        "bandwidth" (FWHM of d(lambda) / lambda), "convergence" ((h, v) sd, rad), "profile" ("gaussian" or "box"),
        "size" (a box's (h, v) width, um), "fwhm" (the FWHM of the profile's Gaussian blur, um),
        "polarisation" (the degree of horizontal polarisation), "optics" (the optics table's name, the convergence's),
        "shape" ((slow, fast) pixels), "sensor" ((absorption length, thickness), um, from the detector's ``sensor``
        table), "threshold" and "upper_threshold" (the detector's counting thresholds, keV),
        "psf" (the core's sd, px; along the fast axis when "psf_core_slow" is given), "psf_core_slow" (the core's sd
        along the slow axis, px, :eq:`det-psf-slow`; None: a round core), "psf_wing" ((fraction, sd px), or None for a core alone), "psf_halo" (the share of
        the light in a phosphor's K-fluorescence halo, or None), "fluorescence" (the sensor's K lines: "energy" (keV),
        "yield" (that line's photons per K vacancy), "absorption" (its absorption length in the sensor, um) and "edge"
        (its element's K edge, keV), each a tuple over the lines; or None), "taper" (a fibre-optic taper's spread
        across the field, :eq:`det-taper`: "centre" (slow, fast raw pixels), "radius" (px), "widths" (px), "alpha",
        "beta" and "gamma", the last four a tuple over its Gaussians; or None), "max_rate" (the
        counter's linear range, counts / s per pixel), "max_value" (an integrating detector's, ADU per pixel and
        frame) and "shutter_delay" (s: a shutter's delay after the detector's gate, :eq:`ps-shutter`)
    """
    beam = tables.get("beam") or {}
    det = detector(tables, name)[1] if tables.get("detector") else {}
    _check_layout(tables)
    optics_name = next(iter(tables.get("optics") or {}), None)
    optics = (tables.get("optics") or {}).get(optics_name) or {}

    def get(table: dict, key: str, unit: str) -> object:
        if key not in table:
            return None
        v = value_in(table[key], unit)
        return float(v) if v.ndim == 0 else tuple(float(x) for x in v)

    psf = det.get("psf") or {}
    if ("wing" in psf) != ("fraction" in psf):
        msg = "a detector's psf has a wing and its fraction, or neither"
        raise KeyError(msg)
    wing = None if "wing" not in psf else (get(psf, "fraction", "1"), get(psf, "wing", "px"))
    if "halo" in psf and "wing" in psf:
        msg = "a detector's psf has a wing or a halo (a phosphor's K fluorescence), not both"
        raise KeyError(msg)
    sensor = det.get("sensor") or {}
    if ("absorption" in sensor) != ("thickness" in sensor):
        msg = "a detector's sensor has its absorption length and thickness, or neither"
        raise KeyError(msg)
    sensor_um = None if "absorption" not in sensor else (get(sensor, "absorption", "um"), get(sensor, "thickness", "um"))
    keys = ("fluorescence_energy", "fluorescence_yield", "fluorescence_absorption", "fluorescence_edge")
    given = [k in sensor for k in keys]
    if any(given) and not all(given):
        msg = f"a detector's sensor has its K lines' {', '.join(keys)}, all or none"
        raise KeyError(msg)
    lines = None
    if all(given):
        units = ("keV", "1", "um", "keV")
        lines = {k.removeprefix("fluorescence_") if hasattr(k, "removeprefix") else k[len("fluorescence_"):]:
                 tuple(float(x) for x in np.atleast_1d(value_in(sensor[k], u))) for k, u in zip(keys, units)}  # fmt: skip
        if len({len(v) for v in lines.values()}) != 1:
            msg = f"the sensor's {', '.join(keys)} differ in length"
            raise KeyError(msg)
    taper_t = det.get("taper") or {}
    taper_keys = (("centre", "px"), ("radius", "px"), ("widths", "px"), ("alpha", "1"), ("beta", "1"), ("gamma", "1"))
    taper: dict | None = None
    if taper_t:
        missing = [k for k, _ in taper_keys if k not in taper_t]
        if missing:
            msg = f"a detector's taper has {', '.join(k for k, _ in taper_keys)}: {', '.join(missing)} missing"
            raise KeyError(msg)
        taper = {k: tuple(float(x) for x in np.atleast_1d(value_in(taper_t[k], u))) for k, u in taper_keys}
        taper = {**taper, "radius": taper["radius"][0]}  # one length
        if len(taper["centre"]) != 2 or len({len(taper[k]) for k in ("widths", "alpha", "beta", "gamma")}) != 1:
            msg = "a detector's taper: centre is (slow, fast); widths, alpha, beta and gamma one value per width"
            raise KeyError(msg)
    return {"bandwidth": get(beam, "bandwidth", "1"), "convergence": get(optics, "convergence", "rad"),
            "optics": optics_name,
            "profile": beam.get("profile"), "size": get(beam, "size", "um"), "fwhm": get(beam, "fwhm", "um"),
            "polarisation": get(beam, "polarisation", "1"),
            "shape": None if "shape" not in det else tuple(int(x) for x in det["shape"]),
            "sensor": sensor_um, "threshold": get(det, "threshold", "keV"),
            "upper_threshold": get(det, "upper_threshold", "keV"), "psf": get(psf, "core", "px"),
            "psf_wing": wing, "psf_halo": get(psf, "halo", "1"), "psf_blur": get(psf, "blur", "px"), "psf_core_slow": get(psf, "core_slow", "px"), "fluorescence": lines, "taper": taper, "max_rate": get(det, "max_rate", "1/s"), "max_value": get(det, "max_value", "ADU"), "shutter_delay": get(det, "shutter_delay", "s")}  # fmt: skip


def given(name: str, option: T | None, file: dict, log: Callable | None = None) -> T:
    """Return an instrument value: the option if given (the command line wins), else the parameter file's; refuse none.

    ``file`` is :func:`response`'s dict (or empty, for ImageD11's files, which hold none). None is never assumed
    (:ref:`theory_parameters`, "The beam and the detector's response").
    """
    if option is not None:
        if file.get(name) is not None and log is not None:
            log(f"{name}: {option} given, over the parameter file's {file[name]}")
        return option
    if file.get(name) is None:
        msg = (f"give {name}: in the parameter file's [beam], [optics.<name>] or detector table, or as an option (never "
               "assumed)")  # fmt: skip
        raise ValueError(msg)
    return file[name]


def load_geometry(path: str, instrument: str | None = None, omega: str | None = None, dty: str | None = None,
                  detector_name: str | None = None, log: Callable | None = None,
                  refit: list | tuple = ()) -> dict:  # fmt: skip
    """Return a scan's geometry from an anri parameter file (``.toml``): its experiment tables only.

    (:ref:`theory_parameters`, "A scan's geometry".) ImageD11's files are refused: ``python -m anri.io import``
    converts them, with their length unit given (:func:`anri.io.imaged11.import_files`).

    Parameters
    ----------
    path
        The geometry file
    instrument, omega, dty
        The instrument (a key of :data:`anri.geom.instrument.INSTRUMENTS` or a path) and the stages the scan turns
        and steps; instrument None: the geometry in the lab only ("gonio" None). The file's ``gonio.instrument``,
        if any, must be the same instrument
    detector_name
        The detector (None: the file's only one)
    log
        Where overrides between the files of a chain are reported
    refit
        Quantities the calling stage fits from this file, not checked against the chain's groups
        (:func:`check_groups`)

    Returns
    -------
    dict
        "pars" (ImageD11's keys; with an instrument, wedge and chi zero and the detector turned by chi), "geo" (the
        same), "gonio" (:func:`scan_gonio`'s description, or None), "y0" (minus the ``dty`` stage's offset, or None),
        "spatial" (the detector's distortion table, or None), "mask" (its mask's path, or None), "shape" (its shape,
        or None), "detector" (its name), "phases" (the file's ``[phases]``, or None), "text" (the merged parameter
        file) and "response" (:func:`response`)
    """
    from anri.geom import instrument as instrument_mod

    if not path.endswith(".toml"):
        msg = (f"{path}: the stages read anri parameter files (.toml) only; convert ImageD11's with python -m anri.io "
               "import (its length unit given, never inferred)")  # fmt: skip
        raise ValueError(msg)
    inst = None if instrument is None else instrument_mod.load(instrument)
    tables, text = read(path, log, refit)
    check_files(tables, missing="error")  # a stage reads them: they must exist, and be the files the hashes name
    name, pars = lab_pars(tables, detector_name)
    det = tables["detector"][name]
    gonio, y0 = None, None
    if inst is not None:
        named = (tables.get("gonio") or {}).get("instrument")
        if named is not None and instrument_mod.load(named)["text"] != inst["text"]:
            msg = f"{path} is for the instrument {named}, not {instrument}"
            raise ValueError(msg)
        gonio = scan_gonio(tables, inst, str(omega), dty)
        if dty in gonio["offsets"]:
            y0 = -gonio["offsets"][dty]
        pars = _follow_beam(tables, name, pars, inst, gonio, str(omega), log)
    return {"pars": pars, "geo": pars, "gonio": gonio, "y0": y0, "spatial": det.get("spatial"), "mask": mask_path(det),
            "shape": det.get("shape"), "detector": name, "phases": tables.get("phases"), "text": text,
            "response": response(tables, name)}  # fmt: skip


def _follow_beam(tables: dict, name: str, pars: dict, inst: dict, gonio: dict, omega: str, log: Callable | None) -> dict:
    """Return the detector's parameters moved with the beam from the offsets its pose was fitted at (:eq:`par-beam-move`).

    The pose's held translation offsets (:func:`offset_reference`) against the chain's; a stage the chain gives no
    offset for is left where the pose was fitted (no y0 yet: the pose as written).
    """
    from anri.geom import detector as detector_mod
    from anri.geom import instrument as instrument_mod

    ref = {}
    for g in groups(tables["detector"][name].get("pose") or {}):
        for q, r in _held(g, f"detector.{name}.pose").items():
            stage = _strip(q)[len("gonio.offsets.") :]
            if offset_reference(_strip(q), r) and stage in gonio["offsets"]:
                ref[stage] = float(value_in(r, "um"))
    if not ref:
        return pars
    now = {k: gonio["offsets"][k] for k in ref}
    delta = instrument_mod.beam_shift(inst, now, ref, omega)
    if not delta.any():
        return pars
    moved = detector_mod.translate(pars, delta)
    if log is not None:
        log(f"parameters: the beam moved by {np.round(delta, 4).tolist()} um from the pose's offsets "
            f"({', '.join(f'{k} {ref[k]:g} -> {now[k]:g}' for k in ref)}): distance, y_center, z_center moved by "
            f"{moved['distance'] - pars['distance']:+.4g} um, {moved['y_center'] - pars['y_center']:+.4g}, "
            f"{moved['z_center'] - pars['z_center']:+.4g} px (par-beam-move)")  # fmt: skip
    return moved


def detector_files(geometry: dict) -> dict:
    """Return a detector's distortion maps and mask, from its parameter file (:func:`load_geometry`).

    Parameters
    ----------
    geometry
        From :func:`load_geometry`

    Returns
    -------
    dict
        "spatial" (the maps, :func:`anri.io.spatial.read`, or None), "spatial_source" (where they came from; "" for
        none) and "mask" (the mask's path; "" for none)
    """
    from anri.io import spatial

    table = geometry["spatial"]
    shape = geometry.get("shape")  # an edf map one larger each way is of the corners (anri.io.spatial.read)
    return {"spatial": None if table is None else spatial.read(table, shape=None if shape is None else tuple(shape)),
            "spatial_source": "" if table is None else f"{table['kind']} {table['file']}",
            "mask": geometry["mask"] or ""}  # fmt: skip


