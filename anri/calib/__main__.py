"""Calibrate the detector and beam geometry on a scanning-3DXRD scan.

    python -m anri.calib rings <..._dataset.h5 | image> [options] -> <...>_rings.h5
    python -m anri.calib fit <..._fit.h5> [options]      -> <...>_calib.h5
    python -m anri.calib rotation <..._dataset.h5> [options] -> <...>_rotation.h5 (one rotation: a crystal or grains)
    python -m anri.calib detector <..._rotation.h5> --parfile <.toml> --size <um> -> <...>_detector.h5 (the beam's
                                                         spreads and the detector's point spread, on one crystal)
    python -m anri.calib pars <..._calib.h5> <folder>    ImageD11 parameter files (geometry.par, <phase>.par,
                                                         pars.json) and <phase>.cif at the calibrated lattice
    python -m anri.calib params <..._calib.h5> <out.toml> the fitted groups, each in a new variant of its tier's file,
                                                         and out.toml using them (and the CIF)
    python -m anri.calib show <any stage file> [--log]   how it was made, back to the dataset
    python -m anri.calib show <params.toml>              the fits behind a parameter file's chain, and what each held

rings fits the distance, beam centre, tilt_y and tilt_z to a known phase's powder rings (ImageD11's powder
calibration), so that the sample indexes; ``params`` writes the result as an anri parameter file (and the phase's
CIF, its lattice scaled where the lattice scale was free) to index with, which names the file it came from: the
indexer's histogram stage records it as its source, so ``show`` goes back through the indexing and the rings to the
dataset. ``pars`` writes ImageD11's files, for ImageD11's tools. ``rotation`` calibrates on a single rotation (a
calibrant crystal in a focused beam, or a box beam's grains), as ImageD11's TDXRD calibration notebook does.

The map comes from ``python -m anri.index`` (its fit stage), indexed with a geometry good enough to index; the peaks
from ImageD11's peaks table (the DataSet's). A calibrant frees the wavelength (``--free`` default); any other sample
frees the lattice scale instead (``--free distance,y_center,z_center,tilt_x,tilt_y,tilt_z,lattice``). The reference
lattice is always the indexed phase's CIF: a calibrant's certified lattice is a CIF of its own.

Every option of ``rings``, ``fit`` and ``detector`` is the stage function's (anri.calib.stages): its name, default and
help come from there. Options can also be given in a TOML parameter file (``--params``), one table per stage
(``[rings]``, ``[fit]``, ``[detector]``), with the shared tables every stage reads (anri.io.params.stage_table):
``[phases]``, and the file itself as the geometry (``--parfile``) if it has ``[beam]`` or ``[detector]``. The command
line wins over the file, and the file over the defaults.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import time

from anri.calib import stages as _stages
from anri.io import params

T0 = time.perf_counter()

# each subcommand's stage function, and the parameter naming its source file (given as "source")
STAGES = {
    "rings": (_stages.stage_rings, ("source",)),
    "fit": (_stages.stage_fit, ("fit_file",)),
    "rotation": (_stages.stage_rotation, ("source",)),
    "detector": (_stages.stage_detector, ("source",)),
}
# command-line arguments that are not stage options
NOT_OPTIONS = ("command", "n_cpu", "params", "out", "source", "file", "log", "folder", "detector_name", "optics_name")


def log(msg: str) -> None:
    """Print a timestamped progress message."""
    print(f"[{time.perf_counter() - T0:7.1f} s] {msg}", flush=True)


def parser() -> argparse.ArgumentParser:
    """Build the command line, one subcommand per stage, its options those of the stage function."""
    p = argparse.ArgumentParser(prog="python -m anri.calib", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--n-cpu", type=int, default=4, help="CPU devices for JAX (default 4)")
    common.add_argument("--params", help="TOML parameter file, one table per stage; the command line wins over it")
    helps = {"rings": "fit the geometry to powder rings, close enough to index",
             "fit": "fit the geometry to an indexed map and the scan's peaks",
             "rotation": "fit the geometry to a single rotation's grains (a crystal, or a box beam's grains)",
             "detector": "fit the beam's spreads and the detector's point spread to a calibrated crystal's spots"}  # fmt: skip
    sources = {"rings": "ImageD11 DataSet (..._dataset.h5; its sparse pixels are summed) or a detector image",
               "fit": "anri.index fit stage file", "rotation": "ImageD11 DataSet (..._dataset.h5) of one rotation",
               "detector": "a single rotation's calibration (..._rotation.h5) of one crystal"}  # fmt: skip
    for name, (func, skip) in STAGES.items():
        q = sub.add_parser(name, parents=[common], help=helps[name])
        q.add_argument("source", help=sources[name])
        params.add_options(q, func, skip=skip)
        q.add_argument("--out", help="output file (default: see the stage)")

    w = sub.add_parser("pars", help="write a calibration as ImageD11 parameter files")
    w.add_argument("source", help="calibration file")
    w.add_argument("folder", help="where to write geometry.par, <phase>.par, pars.json and <phase>.cif")

    q = sub.add_parser("params", help="write a calibration's fitted groups into its tiers' files, and a file using them")
    q.add_argument("source", help="calibration file (rings, fit, rotation or detector)")
    q.add_argument("out", help="the parameter file to write (.toml), based on the calibration's and the new variants")
    q.add_argument("--detector", dest="detector_name",
                   help="the detector's name (default: the start's; needed if it was ImageD11's)")  # fmt: skip
    q.add_argument("--optics", dest="optics_name",
                   help="the optics table's name, for a detector fit's convergence (default: the start's)")  # fmt: skip

    s = sub.add_parser("show", help="how a stage file was made, back to the dataset; or a parameter file's fits")
    s.add_argument("file", help="a stage file (.h5), or a parameter file (.toml): the graph of fits behind its chain")
    s.add_argument("--log", action="store_true", help="also print what each stage logged")
    return p


def parse_args(argv: list | None = None) -> argparse.Namespace:
    """Parse the command line."""
    return parser().parse_args(argv)


def main(argv: list | None = None) -> None:
    """Run the subcommand named on the command line."""
    args = parse_args(argv)
    if args.command == "show":
        if args.file.endswith(".toml"):
            print(params.fits(args.file))
            return
        from anri.io.provenance import show

        print(show(args.file, log=args.log))
        return
    if args.command == "params":
        print(_stages.write_params(args.source, args.out, args.detector_name, args.optics_name))
        return
    if args.command == "pars":
        print(_stages.write_pars(args.source, args.folder))
        return
    import anri.utils

    anri.utils.setup(n_cpu=args.n_cpu)
    command = "python -m anri.calib " + shlex.join(sys.argv[1:] if argv is None else argv)
    tables, _ = params.read(args.params, log=log) if args.params else ({}, None)
    unknown = set(tables) - set(STAGES) - set(params.SHARED) - set(params.EXPERIMENT)
    if unknown:
        msg = (f"{args.params}: no stages {sorted(unknown)} (the tables are {sorted(STAGES)}, "
               f"{list(params.SHARED)} and {list(params.EXPERIMENT)})")  # fmt: skip
        raise SystemExit(msg)
    given = {k: v for k, v in vars(args).items() if k not in NOT_OPTIONS}
    func, skip = STAGES[args.command]
    kwargs, _ = params.resolve(func, given, params.stage_table(tables, args.command, func, args.params), skip)
    func(args.source, args.out, **kwargs, command=command, log=log)
    log(f"done in {time.perf_counter() - T0:.0f} s")


if __name__ == "__main__":
    main()
