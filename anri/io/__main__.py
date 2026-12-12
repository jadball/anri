"""Convert other programs' parameter files to anri's, and back.

``import`` writes an anri parameter file (TOML) from ImageD11's ``pars.json`` or ``.par`` (and its DataSet's
distortion files, mask and y0); ``export`` writes ImageD11's ``pars.json`` and ``.par`` files from an anri parameter
file (``docs/source/theory/parameters.rst``, "ImageD11's parameters"); ``poni`` writes pyFAI's PONI file, and its
distortion as a corner file beside it ("Writing a PONI file").

Examples
--------
    python -m anri.io import pars.json --length-unit um --detector eiger --instrument ESRF_ID11_TDXRD
        --omega diffrz --dty diffty --dataset S1_slice0_dataset.h5 --out block3.toml
    python -m anri.io export block3.toml --length-unit um --out pars/
    python -m anri.io poni block3.toml --out eiger.poni
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys


def parser() -> argparse.ArgumentParser:
    """Build the command line, one subcommand per conversion."""
    p = argparse.ArgumentParser(prog="python -m anri.io", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    i = sub.add_parser("import", help="ImageD11's pars.json or .par to an anri parameter file")
    i.add_argument("parfile", help="pars.json or a .par")
    i.add_argument("--length-unit", required=True, help="the unit of the file's lengths (um, mm ...): never inferred")
    i.add_argument("--detector", required=True, help="the name of the detector table to make")
    i.add_argument("--instrument", required=True, help="a built-in instrument or the path of an instrument file")
    i.add_argument("--omega", required=True, help="the stage the scan turns")
    i.add_argument("--dty", required=True, help="the stage the scan steps across the beam")
    i.add_argument("--dataset", help="an ImageD11 DataSet: its detector shape, distortion files, mask and y0")
    i.add_argument("--centre-offset", type=float, help="a DataSet's corner file: 0 for ID11's files, 0.5 for pyFAI's")
    i.add_argument("--wavelength-unit", default="angstrom", help="the unit of the file's wavelength")
    i.add_argument("--out", required=True, help="the parameter file to write (.toml)")
    e = sub.add_parser("export", help="an anri parameter file to ImageD11's pars.json and .par files")
    e.add_argument("params", help="the anri parameter file")
    e.add_argument("--length-unit", required=True, help="the unit to write lengths in (um, mm ...)")
    e.add_argument("--detector", help="the detector to write (default: the only one)")
    e.add_argument("--wavelength-unit", default="angstrom", help="the unit to write the wavelength in")
    e.add_argument("--out", required=True, help="the folder to write pars.json and the .par files in")
    w = sub.add_parser("poni", help="an anri parameter file to pyFAI's PONI file (and its corner file)")
    w.add_argument("params", help="the anri parameter file")
    w.add_argument("--detector", help="the detector to write (default: the only one)")
    w.add_argument("--out", required=True, help="the PONI file to write; a distortion map goes to <stem>_corners.h5")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line (default: ``sys.argv``)."""
    return parser().parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the command line."""
    args = parse_args(argv)

    from anri.io import imaged11, params

    if args.command == "import":
        if os.path.exists(args.out):
            raise SystemExit(f"{args.out} exists: not overwritten")
        tables = imaged11.import_files(args.parfile, args.length_unit, args.detector, args.instrument, args.omega,
                                       args.dty, args.dataset, args.centre_offset, args.wavelength_unit)  # fmt: skip
        sources = [os.path.abspath(args.parfile), *([os.path.abspath(args.dataset)] if args.dataset else [])]
        lines = [f"# imported by anri from {', '.join(sources)}",
                 "# python -m anri.io " + shlex.join(sys.argv[1:] if argv is None else argv)]
        if tables.get("phases"):  # a pars.json names .par files only: a cell and a space group, no atoms
            lines.append("# [phases]: ImageD11's .par cells (no structure, |F|^2 = 1): name each phase's CIF instead")
            print(f"phases {list(tables['phases'])} imported as ImageD11 .par cells: name their CIFs in [phases]",
                  file=sys.stderr)
        head = "\n".join(lines)
        folder = os.path.dirname(os.path.abspath(args.out))
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(params.dumps_tables(params.relative(tables, folder), head))
        print(args.out)
    elif args.command == "poni":
        from anri.io import pyfai

        tables = params.load(args.params)["tables"]
        name, _ = params.detector(tables, args.detector)
        try:
            print(pyfai.write_poni(tables, name, args.out))
        except FileExistsError as e:
            raise SystemExit(f"{e}") from None
    else:
        print(imaged11.export_file(args.params, args.out, args.length_unit, args.detector, args.wavelength_unit))


if __name__ == "__main__":
    main()
