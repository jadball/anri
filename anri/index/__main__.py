"""Index an ImageD11 scanning-3DXRD dataset from scratch: orientation populations per voxel.

The indexer runs in five stages, each a subcommand that writes one HDF5 file the next one reads:

    python -m anri.index histogram <analysisroot> <sample> <dataset> [options]   -> <sample>_<dataset>_histogram.h5
    python -m anri.index search  <..._histogram.h5> [options]                    -> <...>_search.h5
    python -m anri.index filter  <..._search.h5> [options]                       -> <...>_filter.h5
    python -m anri.index fit     <..._filter.h5> [options]                       -> <...>_fit.h5
    python -m anri.index populations <..._fit.h5> [options]                      -> <...>_populations.h5, _entries.npz,
                                                                                    _tmap.h5
    python -m anri.index run <analysisroot> <sample> <dataset> [options]         all five
    python -m anri.index show <any stage file> [--log]                           how it was made, back to the dataset
    python -m anri.index powder <analysisroot> <sample> <dataset> [options]      -> <sample>_<dataset>_powder.h5, .xye
    python -m anri.index phases <analysisroot> <sample> <dataset> --phases A=a.cif,B=b.cif  -> <sample>_<dataset>_phases.h5
    python -m anri.index lattice <..._powder.h5> [options]                       -> <...>_lattice.h5, <...>_lattice_<phase>.cif

The fit refines the filter's orientations off the search grid and fits the voxels coarse to fine (``--refine-to``,
``--levels``); ``--refine-to 0 --levels 0`` fits the grid orientations as they are (for ``python -m anri.calib``).
``populations`` also takes the local search files of earlier versions.
``powder`` is not a stage of the indexer: it exports the whole scan as a powder pattern (e.g. for phase
identification, or a Rietveld or Le Bail fit in another program). ``phases`` is not one either: it maps each phase's
volume per voxel without orientations, to check the indexer's maps phase by phase. ``lattice`` fits each phase's
lattice to the powder pattern and writes it as a new CIF: run it before indexing, and index with the CIFs it writes.

Every option is the stage function's (anri.index.stages): its name, default and help come from there. Options can
also be given in a TOML parameter file, one table per stage (``--params run.toml``, with ``[histogram]``,
``[fit]`` ...); the command line wins over the file, and the file over the defaults. Each file records every option's
value and where it came from, the parameter file's text, the values resolved from the data, the file it was made
from (checked by id when read) and the anri version and git commit; ``show --params`` prints the parameter file that
makes a stage file again. Re-run a stage with other options and a different ``--out`` to keep
variants side by side. Paths follow ImageD11's layout: ``{analysisroot}/{sample}/{sample}_{dataset}/
{sample}_{dataset}_dataset.h5`` and ``_sparse.h5``, which give the scan only; the geometry comes from an anri
parameter file (``--parfile``, or ``[beam]`` and a detector table in ``--params``; ``python -m anri.io import``
converts ImageD11's files). The phases are one table,
name to CIF, that every stage shares: ``[phases]`` in the parameter file (``Ni = "Ni.cif"``), or ``--phases
Ni=Ni.cif,TiN=TiN.cif``; the first is the main phase, and the one indexed unless ``--phase`` names another. A phase
with no CIF may be an ImageD11 ``.par`` (``|F|^2 = 1``, no attenuation).
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import time

from anri.index import stages as _stages
from anri.io import params

T0 = time.perf_counter()

# each subcommand's stage function, and the parameter naming its source stage file (given as "source")
STAGES = {
    "histogram": (_stages.stage_histogram, ()),
    "search": (_stages.stage_search, ("histogram_file",)),
    "filter": (_stages.stage_filter, ("search_file",)),
    "fit": (_stages.stage_fit, ("filter_file",)),
    "populations": (_stages.stage_populations, ("fit_file",)),
    "powder": (_stages.stage_powder, ()),
    "phases": (_stages.stage_phases, ()),
    "lattice": (_stages.stage_lattice, ("powder_file",)),
}
RUN = ("histogram", "search", "filter", "fit", "populations")
DATASET_STAGES = ("histogram", "powder", "phases")  # read the dataset itself, not a stage file
# command-line arguments that are not stage options
NOT_OPTIONS = ("command", "n_cpu", "params", "out", "outdir", "check", "source", "file", "log")


def log(msg: str) -> None:
    """Print a timestamped progress message."""
    print(f"[{time.perf_counter() - T0:7.1f} s] {msg}", flush=True)


def parser() -> argparse.ArgumentParser:
    """Build the command line, one subcommand per stage, its options those of the stage function."""
    p = argparse.ArgumentParser(prog="python -m anri.index", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--n-cpu", type=int, default=4, help="CPU devices for JAX (default 4)")
    common.add_argument("--params", help="TOML parameter file, one table per stage; the command line wins over it")
    helps = {"histogram": "bin the dataset's pixels into the histograms",
             "search": "completeness of every orientation of a grid", "filter": "choose the orientations for the map",
             "fit": "occupancies of orientations per voxel, coarse to fine",
             "populations": "orientation populations, TensorMap and entries",
             "powder": "export the scan as a powder pattern (.h5 and .xye)",
             "phases": "each phase's volume per voxel, without orientations",
             "lattice": "fit each phase's lattice to a powder pattern, and write it as a new CIF"}  # fmt: skip
    for name, (func, skip) in STAGES.items():
        q = sub.add_parser(name, parents=[common], help=helps[name])
        if skip:
            q.add_argument("source", help=f"a {skip[0][: -len('_file')]} stage file")
        params.add_options(q, func, skip=skip)
        if name in DATASET_STAGES:
            q.add_argument("--check", action="store_true", help="print the resolved paths and parameters, then stop")
            q.add_argument("--outdir", default=".")
        default = "<sample>_<dataset>_" + name + ".h5 in --outdir" if not skip else f"the source's name with _{name}"
        q.add_argument("--out", help=f"output file (default {default})")
    r = sub.add_parser("run", parents=[common], help="all five stages, into --outdir")
    params.add_options(
        r, *(STAGES[n][0] for n in RUN), skip=("histogram_file", "search_file", "filter_file", "fit_file")
    )
    r.add_argument("--check", action="store_true", help="print the resolved paths and parameters, then stop")
    r.add_argument("--outdir", default=".")
    w = sub.add_parser("show", help="how a stage file was made, all the way back to the dataset")
    w.add_argument("file")
    w.add_argument("--log", action="store_true", help="also print what each stage logged")
    w.add_argument("--params", action="store_true", help="print instead the parameter file that makes it again")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line (default: ``sys.argv``)."""
    return parser().parse_args(argv)


def main() -> None:
    """Run the subcommand named on the command line."""
    args = parse_args()
    if args.command == "show":
        from anri.io.provenance import show

        print(_stages.run_parameters(args.file) if args.params else show(args.file, log=args.log))
        return
    import anri.utils

    anri.utils.setup(n_cpu=args.n_cpu)
    cmd = args.command
    command = "python -m anri.index " + shlex.join(sys.argv[1:])
    tables, text = params.read(args.params, log=log) if args.params else ({}, None)
    unknown = set(tables) - set(STAGES) - set(params.SHARED) - set(params.EXPERIMENT)
    if unknown:
        msg = (f"{args.params}: no stages {sorted(unknown)} (the tables are {sorted(STAGES)}, "
               f"{list(params.SHARED)} and {list(params.EXPERIMENT)})")  # fmt: skip
        raise SystemExit(msg)
    given = {k: v for k, v in vars(args).items() if k not in NOT_OPTIONS}

    def call(name: str, source: str | None, out: str | None, **extra: object) -> str:
        func, skip = STAGES[name]
        kwargs, sources = params.resolve(func, given, params.stage_table(tables, name, func, args.params), skip)
        first = () if source is None else (source,)
        return func(*first, out, **kwargs, **extra, command=command, origin={"sources": sources, "text": text},
                    log=log)  # fmt: skip

    if cmd in (*DATASET_STAGES, "run"):
        name = "histogram" if cmd == "run" else cmd
        kw, _ = params.resolve(STAGES[name][0], given, params.stage_table(tables, name, STAGES[name][0], args.params))
        stem = f"{kw['sample']}_{kw['dataset']}"
        out = getattr(args, "out", None) or os.path.join(args.outdir, f"{stem}_{name}.h5")
        source = call(name, None, out, check=args.check)
        if args.check or cmd in DATASET_STAGES:
            log(f"done in {time.perf_counter() - T0:.0f} s")
            return
    else:
        source = args.source
    out = None if cmd == "run" else args.out
    for name in RUN[1:]:
        if cmd in (name, "run"):
            source = call(name, source, out)
    log(f"done in {time.perf_counter() - T0:.0f} s")


if __name__ == "__main__":
    main()
