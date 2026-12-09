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
from typing import TypeVar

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


def read(path: str, log: Callable | None = None) -> tuple[dict, str]:
    """Read a parameter file, its bases merged (:func:`load`): its tables and, for the record, the merged file.

    The text is the merged tables as TOML, then, as comments, the files read and where each value came from: one
    file that remakes the result. Each override of a value by a later file is logged.
    """
    loaded = load(path)
    for name, old, new in loaded["overrides"]:
        if log is not None:
            log(f"parameters: {name} from {new} overrides {old}")
    return loaded["tables"], merged_text(loaded)


def load(path: str) -> dict:
    """Read a parameter file and the files it builds on (``base``), merged (:eq:`par-merge`).

    The bases are read first, in order, each with its own bases, then the file itself; a later value of a quantity
    replaces an earlier one. A fitted group (a ``group`` record and the quantities its file wrote beside it) goes
    together: a later file may replace it whole (every quantity of it), or leave it untouched and add other quantities
    and groups to its table (:func:`groups`), but not set some of its quantities. Relative paths are taken from the
    file that names them (bases, ``[phases]`` and a ``spatial`` table's ``file``). Every quantity (a table with a
    ``value``) needs a known unit.

    Parameters
    ----------
    path
        The parameter file

    Returns
    -------
    dict
        "tables" (merged, without ``base``), "origins" (each value's full name, e.g. ``detector.eiger.pose.distance``,
        to the file it came from), "overrides" ((name, earlier file, later file) for each value replaced) and
        "files" ((path, text) of each file read, in order)
    """
    acc: dict = {"tables": {}, "origins": {}, "overrides": [], "files": []}
    _load(os.path.abspath(path), (), acc)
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
    with open(path, encoding="utf-8") as f:
        text = f.read()
    tables = tomllib.loads(text)
    bases = tables.pop("base", [])
    if isinstance(bases, str) or not all(isinstance(b, str) for b in bases):
        msg = f'{path}: base must be a list of files, e.g. base = ["id11.toml"]'
        raise ValueError(msg)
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

    A file writes one group per table (``group`` and ``correlation`` keys, every quantity of the table its member);
    a merged table may hold several, as a list of records naming their quantities (:eq:`par-merge`).
    """
    g = table.get("group")
    if g is None:
        return []
    if isinstance(g, list):
        return [dict(r) for r in g]
    quantities = [k for k, v in table.items() if k not in _GROUP_KEYS and _is_quantity(v)]
    out = {**g, "quantities": quantities}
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
        record = {q: x for q, x in every[0].items() if q not in ("quantities", "correlation")}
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
    body = dumps_tables(loaded["tables"], "\n".join(lines))
    origins = ["", "# where each value came from:", *[f"#   {k} <- {v}" for k, v in sorted(loaded["origins"].items())]]
    return body + "\n".join(origins) + "\n"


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
        "polarisation" (the degree of horizontal polarisation), "shape" ((slow, fast) pixels), "sensor" ((absorption
        length, thickness), um), "threshold" and "upper_threshold" (the detector's counting thresholds, keV),
        "psf" (the core's sd, px), "psf_wing" ((fraction, sd px), or None for a core alone), "max_rate" (the
        counter's linear range, counts / s per pixel) and "max_value" (an integrating detector's, ADU per pixel and
        frame)
    """
    beam = tables.get("beam") or {}
    det = detector(tables, name)[1] if tables.get("detector") else {}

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
    return {"bandwidth": get(beam, "bandwidth", "1"), "convergence": get(beam, "convergence", "rad"),
            "profile": beam.get("profile"), "size": get(beam, "size", "um"), "fwhm": get(beam, "fwhm", "um"),
            "polarisation": get(beam, "polarisation", "1"),
            "shape": None if "shape" not in det else tuple(int(x) for x in det["shape"]),
            "sensor": get(det, "sensor", "um"), "threshold": get(det, "threshold", "keV"),
            "upper_threshold": get(det, "upper_threshold", "keV"), "psf": get(psf, "core", "px"),
            "psf_wing": wing, "max_rate": get(det, "max_rate", "1/s"), "max_value": get(det, "max_value", "ADU")}  # fmt: skip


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
        msg = f"give {name}: in the parameter file's [beam] or detector table, or as an option (never assumed)"
        raise ValueError(msg)
    return file[name]


def load_geometry(path: str, instrument: str | None = None, omega: str | None = None, dty: str | None = None,
                  detector_name: str | None = None, log: Callable | None = None) -> dict:  # fmt: skip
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
    tables, text = read(path, log)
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
    return {"pars": pars, "geo": pars, "gonio": gonio, "y0": y0, "spatial": det.get("spatial"), "mask": mask_path(det),
            "shape": det.get("shape"), "detector": name, "phases": tables.get("phases"), "text": text,
            "response": response(tables, name)}  # fmt: skip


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
    return {"spatial": None if table is None else spatial.read(table),
            "spatial_source": "" if table is None else f"{table['kind']} {table['file']}",
            "mask": geometry["mask"] or ""}  # fmt: skip


