"""Simulate a scanning-3DXRD or box-beam (DCT, 3DXRD) dataset from a map, as ImageD11 files.

A dataset is simulated in three stages, each a subcommand that writes one HDF5 file the next one reads:

    python -m anri.simulate prepare <map> <pars> [options]                 -> <map name>_prepare.h5
    python -m anri.simulate render <..._prepare.h5> [--rows a:b] [options] -> <...>_render.h5 (or _render_<a>-<b>.h5)
    python -m anri.simulate assemble <..._prepare.h5> <analysisroot> <sample> <dataset>
                                                                         -> the ImageD11 dataset, and <...>_assemble.h5
    python -m anri.simulate run <map> <pars> <analysisroot> <sample> <dataset> [options]   all three
    python -m anri.simulate show <any stage file> [--log]                  how it was made

Every option is the stage function's (anri.simulate.stages): its name, default and help come from there. Options can
also be given in a TOML parameter file (``--params``), one table per stage (``[prepare]``, ``[render]``,
``[assemble]``), with the shared tables every stage reads (anri.io.params.stage_table): ``[gonio]``'s instrument and
roles, ``[phases]``, and the file itself as the geometry (``<pars>``) if it has ``[beam]`` or ``[detector]``, whose
beam spreads and detector response the prepare stage reads. The command line wins over the file, and the file over
the defaults.

The map is an ImageD11 TensorMap (every phase in it), the entries ``python -m anri.index populations`` writes, or a
grain map (``anri.fwd.render.grain_entries``, e.g. from DCT). A box beam (``[beam] profile = "box"``, or ``--profile
box``) lights the sample in one rotation: one row.
Rows are independent: split them between jobs with ``render --rows``, then ``assemble`` gathers every part made from
the prepare file.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import time
from collections.abc import Callable

from anri.io import params
from anri.simulate import stages as _stages

T0 = time.perf_counter()

# each subcommand's stage function, and the parameter naming its source stage file (given as "source")
STAGES = {
    "prepare": (_stages.stage_prepare, ()),
    "render": (_stages.stage_render, ("prepare_file",)),
    "assemble": (_stages.stage_assemble, ("prepare_file",)),
}
# command-line arguments that are not stage options
NOT_OPTIONS = ("command", "n_cpu", "params", "out", "outdir", "source", "file", "log")


def log(msg: str) -> None:
    """Print a timestamped progress message."""
    print(f"[{time.perf_counter() - T0:7.1f} s] {msg}", flush=True)


def parser() -> argparse.ArgumentParser:
    """Build the command line, one subcommand per stage, its options those of the stage function."""
    p = argparse.ArgumentParser(prog="python -m anri.simulate", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--n-cpu", type=int, default=4, help="CPU devices for JAX (default 4)")
    common.add_argument("--params", help="TOML parameter file, one table per stage; the command line wins over it")
    helps = {"prepare": "map entries, reflections, beam and scan", "render": "rows of the scan into sparse pixels",
             "assemble": "the rendered rows as an ImageD11 dataset"}  # fmt: skip
    for name, (func, skip) in STAGES.items():
        q = sub.add_parser(name, parents=[common], help=helps[name])
        if skip:
            q.add_argument("source", help="a prepare stage file")
        params.add_options(q, func, skip=skip)
        if name == "prepare":
            q.add_argument("--outdir", default=".", help="where the stage file goes (default .)")
            q.add_argument("--out", help="output file (default <map name>_prepare.h5 in --outdir)")
        else:
            q.add_argument("--out", help=f"output file (default: the source's name with _{name})")
    u = sub.add_parser("run", parents=[common], help="all three stages, into --outdir")
    params.add_options(u, *(f for f, _ in STAGES.values()), skip=("prepare_file", "rows", "parts"))
    u.add_argument("--outdir", default=".", help="where the stage files go (default .)")
    w = sub.add_parser("show", help="how a stage file was made")
    w.add_argument("file")
    w.add_argument("--log", action="store_true", help="also print what each stage logged")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line (default: ``sys.argv``)."""
    return parser().parse_args(argv)


def stage_kwargs(args: argparse.Namespace, name: str, log: Callable | None = None) -> dict:
    """Return a stage's keyword arguments: defaults, then ``--params``, then the command line.

    The parameter file gives the stage's table and the shared ones (:func:`anri.io.params.stage_table`,
    :func:`anri.io.params.resolve`).
    """
    tables, _ = params.read(args.params, log=log) if args.params else ({}, None)
    unknown = set(tables) - set(STAGES) - set(params.SHARED) - set(params.EXPERIMENT)
    if unknown:
        msg = (f"{args.params}: no stages {sorted(unknown)} (the tables are {sorted(STAGES)}, "
               f"{list(params.SHARED)} and {list(params.EXPERIMENT)})")  # fmt: skip
        raise SystemExit(msg)
    given = {k: v for k, v in vars(args).items() if k not in NOT_OPTIONS}
    func, skip = STAGES[name]
    return params.resolve(func, given, params.stage_table(tables, name, func, args.params), skip)[0]


def main(argv: list[str] | None = None) -> None:
    """Run the subcommand named on the command line."""
    args = parse_args(argv)
    if args.command == "show":
        from anri.io.provenance import show

        print(show(args.file, log=args.log))
        return
    import anri.utils

    anri.utils.setup(n_cpu=args.n_cpu)
    cmd = args.command
    command = "python -m anri.simulate " + shlex.join(sys.argv[1:] if argv is None else argv)
    if cmd in ("prepare", "run"):
        kw = stage_kwargs(args, "prepare", log)
        stem = os.path.splitext(os.path.basename(kw["map_file"]))[0]
        out = getattr(args, "out", None) or os.path.join(args.outdir, f"{stem}_prepare.h5")
        source = _stages.stage_prepare(out=out, **kw, command=command, log=log)
    else:
        source = args.source
    if cmd in ("render", "run"):
        _stages.stage_render(source, None if cmd == "run" else args.out, **stage_kwargs(args, "render"), command=command, log=log)
    if cmd in ("assemble", "run"):
        _stages.stage_assemble(source, out=None if cmd == "run" else args.out, **stage_kwargs(args, "assemble"), command=command,
                               log=log)  # fmt: skip
    log(f"done in {time.perf_counter() - T0:.0f} s")


if __name__ == "__main__":
    main()
