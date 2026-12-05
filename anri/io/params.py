"""A stage's parameters: declared once, by the stage function; given by a call, a TOML file or the command line.

A stage is a plain function (input paths, keyword options, one file written). Its signature declares its options:
their names, types and defaults; its numpy docstring describes them. Everything else is made from those:

- the command line (:func:`add_options`): ``--name`` per option, its help the docstring's;
- the parameter file: TOML, one table per stage (``[histogram]``, ``[fit]`` ...), the same names and values
  (:func:`read`); ``"none"`` gives None to an option that takes it. A shared table (:data:`SHARED`: ``[phases]``) is
  the option of that name of every stage that takes it (:func:`stage_table`);
- the record (:func:`resolve`): every option's value, defaults included, and where each came from: ``"default"``,
  ``"file"``, ``"command line"`` or ``"call"`` (a Python call). The stage stores both in its file's provenance
  (:func:`anri.io.provenance.write_provenance`), and :func:`dumps` writes them back as a parameter file.

The precedence is the same everywhere: a default, then the file, then the command line.
"""

from __future__ import annotations

import argparse
import inspect
import re
import sys
from collections.abc import Callable
from functools import partial

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.9, 3.10: the tomli package, which tomllib came from
    import tomli as tomllib

# parameters of a stage function that are not options: where it writes, and how it reports
NOT_OPTIONS = ("out", "command", "log", "callback", "origin", "check")
SOURCES = ("default", "file", "command line", "call")
# tables of a parameter file that are not a stage's: each is the option of its name of every stage that takes it
SHARED = ("phases",)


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
    if isinstance(value, str) and value.lower() == "none" and "None" in opt["annotation"]:
        return None
    if isinstance(value, list) and isinstance(opt["default"], tuple):
        return tuple(value)
    return value


def add_options(parser: argparse.ArgumentParser, *funcs: Callable, skip: tuple = ()) -> None:
    """Add every option of the stage functions to a command line, once each (the first function's help).

    A required parameter is a positional argument, which a parameter file may give instead; an option ``--name`` (``_`` as ``-``) that is absent from the
    parsed arguments unless given (so that :func:`resolve` can tell it from a default); a bool both ``--name`` and
    ``--no-name``; a tuple its number of values.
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
                parser.add_argument(
                    flag, nargs=len(default), type=type(default[0]), default=argparse.SUPPRESS, help=text
                )
            else:
                convert = partial(_convert, annotation=o["annotation"])
                parser.add_argument(flag, type=convert, default=argparse.SUPPRESS, help=text)


def read(path: str) -> tuple[dict, str]:
    """Read a parameter file: its tables (stage name to options) and its text, for the record."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return tomllib.loads(text), text


def stage_table(tables: dict, stage: str, func: Callable) -> dict:
    """Return a stage's table of a parameter file (:func:`read`), with the shared tables it takes.

    Each shared table (:data:`SHARED`) is the option of its name of every stage that takes one.
    """
    table = dict(tables.get(stage) or {})
    takes = options(func)
    for name in SHARED:
        if name in tables and name in takes:
            if name in table:
                msg = f"{name} is given twice: as the table [{name}] and in [{stage}]"
                raise KeyError(msg)
            table[name] = tables[name]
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
