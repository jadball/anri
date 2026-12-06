"""Calibrate the detector and beam geometry on a scanning-3DXRD scan.

    python -m anri.calib rings <..._dataset.h5 | image> [options] -> <...>_rings.h5
    python -m anri.calib fit <..._fit.h5> [options]      -> <...>_calib.h5
    python -m anri.calib pars <..._calib.h5> <folder>    ImageD11 parameter files (geometry.par, <phase>.par,
                                                         pars.json) and <phase>.cif at the calibrated lattice
    python -m anri.calib params <..._calib.h5> <out.toml> an anri parameter file: the fitted groups (and the CIF)
    python -m anri.calib show <any stage file> [--log]   how it was made, back to the dataset

rings fits the distance, beam centre, tilt_y and tilt_z to a known phase's powder rings (ImageD11's powder
calibration), so that the sample indexes; ``pars`` turns the result into the pars.json (and the phase's CIF, its
lattice scaled where the lattice scale was free) to index with. That pars.json
names the file it came from, and the indexer's histogram stage records it as its source, so ``show`` goes back
through the indexing and the rings to the dataset.

The map comes from ``python -m anri.index`` (its fit stage), indexed with a geometry good enough to index; the peaks
from ImageD11's peaks table (the DataSet's). A calibrant frees the wavelength (``--free`` default); any other sample
frees the lattice scale instead (``--free distance,y_center,z_center,tilt_x,tilt_y,tilt_z,lattice``). The reference
lattice is always the indexed phase's CIF: a calibrant's certified lattice is a CIF of its own.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import time

T0 = time.perf_counter()


def log(msg: str) -> None:
    """Print a timestamped progress message."""
    print(f"[{time.perf_counter() - T0:7.1f} s] {msg}", flush=True)


def parser() -> argparse.ArgumentParser:
    """Build the command line, one subcommand per stage."""
    p = argparse.ArgumentParser(prog="python -m anri.calib", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fit", help="fit the geometry to an indexed map and the scan's peaks")
    f.add_argument("source", help="anri.index fit stage file")
    f.add_argument("--out", help="output file (default: the source's name with _calib)")
    f.add_argument("--peaks", help="ImageD11 peaks table (default: the DataSet's pksfile)")
    f.add_argument("--free", default="distance,y_center,z_center,tilt_x,tilt_y,tilt_z,wavelength",
                   help="comma-separated free parameters (default: detector and wavelength); 'lattice' (the lattice "
                   "scale) instead of 'wavelength' for a sample that is not a calibrant")  # fmt: skip
    f.add_argument("--tols", default="0.1,0.05,0.025,0.025", help="(h, k, l) matching tolerance of each round")
    f.add_argument("--iter", dest="n_iter", type=int, default=10, help="Gauss-Newton iterations per round (default 10)")
    f.add_argument("--clip", type=float, default=4.0, help="leave out peaks beyond this many sigma (default 4)")
    f.add_argument("--extra-rounds", type=int, default=6, help="repeat the last tolerance while a round still "
                   "moves the geometry by more than its errors, at most this many times (default 6)")  # fmt: skip
    f.add_argument("--row-step", type=int, default=1, help="use the peaks of every Nth dty row only, e.g. 10 on "
                   "a CPU (default 1: all)")  # fmt: skip
    f.add_argument("--min-occ", type=float, default=0.01, help="leave out occupancies below this x the largest")
    f.add_argument("--min-peaks", type=int, default=20, help="free the lattice of orientations with this many "
                   "peaks (the strain left; default 20)")  # fmt: skip
    f.add_argument("--n-cpu", type=int, default=4, help="CPU devices for JAX (default 4)")

    r = sub.add_parser("rings", help="fit the geometry to powder rings, close enough to index")
    r.add_argument("source", help="ImageD11 DataSet (..._dataset.h5; its sparse pixels are summed) or a detector image")
    r.add_argument("--out", help="output file (default <sample>_<dataset>_rings.h5 or <image>_rings.h5)")
    r.add_argument("--parfile", help="pars.json (or .par): starting geometry (default: the DataSet's)")
    r.add_argument("--phases", help="the phases, NAME=CIF,NAME=CIF or a parameter file's [phases] (a .par for a "
                   "phase without a CIF; default: pars.json's)")  # fmt: skip
    r.add_argument("--phase", help="phase whose rings are fitted (default: the first)")
    r.add_argument("--mask", dest="detector_mask", help="detector mask, non-zero where masked (default: the DataSet's)")
    r.add_argument("--spatial", nargs=2, metavar=("E2DX", "E2DY"), help="distortion files for an image")
    r.add_argument("--scans", type=int, help="sum only this many scans, spread evenly (default: all)")
    r.add_argument("--threshold", type=float, default=0.0, help="keep pixels above this (default 0)")
    r.add_argument("--free", default="distance,y_center,z_center,tilt_y,tilt_z", help="comma-separated free "
                   "parameters (default: distance, centre, tilt_y, tilt_z)")  # fmt: skip
    r.add_argument("--tols", default="0.2,0.1", help="ring tolerance (deg 2theta) of each round: a few pixels "
                   "wide at least (each sector's mean is over the pixels within it)")  # fmt: skip
    r.add_argument(
        "--iter", dest="n_iter", type=int, default=30, help="Gauss-Newton iterations per round at most (default 30)"
    )
    r.add_argument("--n-eta", type=int, default=360, help="eta sectors, one residual per ring and sector")
    r.add_argument("--clip", type=float, default=4.0, help="leave out sectors beyond this many sigma (default 4)")
    r.add_argument("--merge", type=float, default=1e-4, help="reflections within this d* (1/angstrom) are one ring "
                   "(default 1e-4)")  # fmt: skip
    r.add_argument("--no-search", action="store_true", help="skip the centre and distance search (start close)")
    r.add_argument("--max-shift", type=float, default=200.0, help="centre search range, pixels (default 200)")
    r.add_argument("--span", type=float, nargs=2, default=(0.7, 1.4), metavar=("LO", "HI"),
                   help="distance search range, x the start (default 0.7 1.4)")  # fmt: skip
    r.add_argument("--n-cpu", type=int, default=4, help="CPU devices for JAX (default 4)")

    d = sub.add_parser("detector", help="fit the detector's point spread (a core and a wing) to isolated spots in "
                       "raw frames")  # fmt: skip
    d.add_argument("source", help="ImageD11 DataSet (..._dataset.h5) with its raw frames")
    d.add_argument("--out", help="output file (default <sample>_<dataset>_detector.h5)")
    d.add_argument("--parfile", help="geometry, .par or pars.json (default: the DataSet's)")
    d.add_argument("--scans", type=int, default=2, help="scans to take spots from, spread over the interior "
                   "(default 2)")  # fmt: skip
    d.add_argument("--min-counts", type=float, default=300.0, help="a spot's least total counts (default 300)")
    d.add_argument("--max-spots", type=int, default=400, help="spots fitted at most, chosen at random (default 400)")
    d.add_argument("--window", type=int, default=11, help="window side, pixels, odd (default 11)")
    d.add_argument("--sensor", type=float, nargs=2, metavar=("LENGTH", "THICKNESS"), help="the sensor's absorption "
                   "length and thickness (um), e.g. 111 750 for CdTe at 43.6 keV (default: no depth kernel)")  # fmt: skip
    d.add_argument("--bandwidth", type=float, default=1e-3, help="FWHM of dlambda/lambda (default 1e-3)")
    d.add_argument("--voxel", type=float, help="width across the beam a spot comes from, um (default: the dty step; "
                   "give it for a single rotation)")  # fmt: skip
    d.add_argument("--convergence", type=float, nargs=2, default=(8e-5, 8e-5), metavar=("H", "V"),
                   help="the beam direction's standard deviation, horizontal and vertical, rad (default 8e-5 8e-5: Al "
                   "CRLs; Si nanolenses 1.5e-4)")  # fmt: skip
    d.add_argument("--thickness", type=float, default=0.0, help="its length along the beam, um: a radial box of about "
                   "thickness x tan(2theta), e.g. 112 for a 100 um cube rotating (default 0)")  # fmt: skip
    d.add_argument("--undeformed", action="store_true", help="an undeformed crystal: no radial spread of its own "
                   "per spot")  # fmt: skip
    d.add_argument("--split-tth", type=float, help="also fit the spots below and above this 2theta (default: their "
                   "median)")  # fmt: skip
    d.add_argument("--n-cpu", type=int, default=4, help="CPU devices for JAX (default 4)")

    w = sub.add_parser("pars", help="write a calibration as ImageD11 parameter files")
    w.add_argument("source", help="calibration file")
    w.add_argument("folder", help="where to write geometry.par, <phase>.par, pars.json and <phase>.cif")

    q = sub.add_parser("params", help="write a calibration as an anri parameter file (TOML): its fitted groups")
    q.add_argument("source", help="calibration file")
    q.add_argument("out", help="the parameter file to write (.toml)")
    q.add_argument("--detector", help="the detector's name (default: the start's; needed if it was ImageD11's)")

    s = sub.add_parser("show", help="how a stage file was made, all the way back to the dataset")
    s.add_argument("file")
    s.add_argument("--log", action="store_true", help="also print what each stage logged")
    return p


def parse_args(argv: list | None = None) -> argparse.Namespace:
    """Parse the command line."""
    return parser().parse_args(argv)


def main() -> None:
    """Run the subcommand named on the command line."""
    args = parse_args()
    if args.command == "show":
        from anri.io.provenance import show

        print(show(args.file, log=args.log))
        return
    if args.command == "params":
        from anri.calib.stages import write_params

        print(write_params(args.source, args.out, args.detector))
        return
    if args.command == "pars":
        from anri.calib.stages import write_pars

        print(write_pars(args.source, args.folder))
        return
    import anri.utils

    anri.utils.setup(n_cpu=args.n_cpu)
    cmd = "python -m anri.calib " + shlex.join(sys.argv[1:])
    if args.command == "rings":
        from anri.calib.stages import stage_rings

        stage_rings(args.source, args.out, parfile=args.parfile, phases=args.phases, phase=args.phase, detector_mask=args.detector_mask,
                    spatial=args.spatial, scans=args.scans, threshold=args.threshold,
                    free=tuple(k for k in args.free.split(",") if k),
                    tols=tuple(float(t) for t in args.tols.split(",") if t), n_iter=args.n_iter, n_eta=args.n_eta,
                    clip=args.clip, merge=args.merge, search=not args.no_search, max_shift=args.max_shift,
                    span=tuple(args.span), command=cmd, log=log)  # fmt: skip
        log(f"done in {time.perf_counter() - T0:.0f} s")
        return
    if args.command == "detector":
        from anri.calib.stages import stage_detector

        stage_detector(args.source, args.out, parfile=args.parfile, scans=args.scans, min_counts=args.min_counts,
                       max_spots=args.max_spots, window=args.window,
                       sensor=None if args.sensor is None else tuple(args.sensor), bandwidth=args.bandwidth,
                       voxel=args.voxel, thickness=args.thickness, convergence=tuple(args.convergence), free_radial=not args.undeformed, split_tth=args.split_tth, command=cmd,
                       log=log)  # fmt: skip
        log(f"done in {time.perf_counter() - T0:.0f} s")
        return
    from anri.calib.stages import stage_fit

    stage_fit(args.source, args.out, peaks=args.peaks,
              free=tuple(k for k in args.free.split(",") if k),
              tols=tuple(float(t) for t in args.tols.split(",") if t), n_iter=args.n_iter, clip=args.clip,
              extra_rounds=args.extra_rounds, row_step=args.row_step, min_occ=args.min_occ, min_peaks=args.min_peaks,
              command=cmd, log=log)  # fmt: skip
    log(f"done in {time.perf_counter() - T0:.0f} s")


if __name__ == "__main__":
    main()
