"""Simulate a scanning-3DXRD or box-beam (DCT, 3DXRD) dataset from a map, as ImageD11 files.

A dataset is simulated in three stages, each a subcommand that writes one HDF5 file the next one reads:

    python -m anri.simulate prepare <map> <pars> [options]                 -> <map name>_prepare.h5
    python -m anri.simulate render <..._prepare.h5> [--rows a:b] [options] -> <...>_render.h5 (or _render_<a>-<b>.h5)
    python -m anri.simulate assemble <..._prepare.h5> <analysisroot> <sample> <dataset>
                                                                         -> the ImageD11 dataset, and <...>_assemble.h5
    python -m anri.simulate run <map> <pars> <analysisroot> <sample> <dataset> [options]   all three
    python -m anri.simulate show <any stage file> [--log]                  how it was made

``--params`` names an anri parameter file: its ``[gonio]`` instrument and roles, its ``[phases]``, and the file itself
as the geometry (in place of ``<pars>``) if it has ``[beam]`` or ``[detector]``.

The map is an ImageD11 TensorMap (every phase in it), the entries ``python -m anri.index populations`` writes, or a
grain map (``anri.fwd.render.grain_entries``, e.g. from DCT). ``--beam box`` lights the whole sample at once: one row.
Rows are independent: split them between jobs with ``render --rows``, then ``assemble`` gathers every part made from
the prepare file.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import time

T0 = time.perf_counter()


def log(msg: str) -> None:
    """Print a timestamped progress message."""
    print(f"[{time.perf_counter() - T0:7.1f} s] {msg}", flush=True)


def _mu(values: list | None) -> float | dict | None:
    """--mu VALUE (one phase) or --mu NAME=VALUE ... (one per phase)."""
    if not values:
        return None
    if len(values) == 1 and "=" not in values[0]:
        return float(values[0])
    return {k: float(v) for k, v in (x.split("=", 1) for x in values)}


def _prepare_options(p: argparse.ArgumentParser) -> None:
    from anri.simulate.stages import BANDWIDTH, OPTICS

    p.add_argument("--dataset", dest="input_dataset", help="an ImageD11 DataSet to simulate: its frames' omega and dty, detector shape, y0 and "
                   "geometry replace the scan options")  # fmt: skip
    p.add_argument("--remap", nargs="+", metavar="OLD=NEW",
                   help="rewrite the path prefixes the DataSet records, e.g. where the data are mounted elsewhere")  # fmt: skip
    p.add_argument("--phases", help="the phases, NAME=CIF,NAME=CIF (the map's names) or a parameter file's [phases]: "
                   "each phase's lattice, |F|^2 and attenuation (a .par for a phase without a CIF; default: the "
                   "map's lattices, |F|^2 = 1)")  # fmt: skip
    p.add_argument("--optics", choices=sorted(OPTICS), default="al-crl", help="ID11's focusing optics, which set the "
                   "beam's convergence: al-crl (Al CRL boxes, sigma 8e-5 rad; default) or si-nanolens (Si planar "
                   "nanolenses, 1.5e-4 rad)")  # fmt: skip
    p.add_argument("--divergence", type=float, help="the convergence's standard deviation (rad, H and V) instead")
    p.add_argument("--bandwidth", type=float, default=BANDWIDTH,
                   help=f"FWHM of dlambda/lambda (default {BANDWIDTH:g}: ID11's Laue Si(111) monochromator)")  # fmt: skip
    p.add_argument("--beam", choices=("pencil", "box"), default="pencil", help="pencil: scanning 3DXRD, rows of dty "
                   "(default); box: a flat-topped beam lighting the whole sample (DCT, 3DXRD), one row at y0, cubes "
                   "for a 3D map")  # fmt: skip
    p.add_argument("--beam-size", type=float, nargs=2, metavar=("H", "V"),
                   help="box beam's flat top, horizontal and vertical (default: the sample, plus two voxels)")  # fmt: skip
    p.add_argument("--beam-fwhm", type=float, help="FWHM of the beam across dty (default: the dty step); for a box "
                   "beam, of its edges' blur (default: the voxel size)")  # fmt: skip
    p.add_argument("--beam-z", type=float, help="box beam lower than a 3D map: the height (z) of its centre in the "
                   "map; only the voxels it reaches are read (give --beam-size)")  # fmt: skip
    p.add_argument("--layer", type=int, help="one layer of a 3D map (lowest 0), rendered alone as a 2D map, e.g. a "
                   "slice of a 3D phantom in a pencil beam")  # fmt: skip
    p.add_argument("--psf", type=float, default=0.5, help="detector point spread, sigma in pixels (default 0.5); "
                   "with --psf-wing, its core")  # fmt: skip
    p.add_argument("--psf-wing", type=float, nargs=2, metavar=("F", "SD"), help="a wing of the point spread: a "
                   "fraction F of the counts in a Gaussian of sd SD pixels (e.g. 0.32 1.28 around --psf 0.29: an "
                   "Eiger2 CdTe at 43.6 keV)")  # fmt: skip
    p.add_argument("--sensor", type=float, nargs=2, metavar=("LENGTH", "THICKNESS"), help="the detector sensor's "
                   "absorption length and thickness (um): spots smeared outward by where photons stop (e.g. 111 750: "
                   "CdTe at 43.6 keV)")  # fmt: skip
    p.add_argument("--pol-factor", type=float, default=1.0, help="degree of horizontal polarisation (default 1)")
    p.add_argument("--params", help="an anri parameter file: its [gonio] instrument, omega and dty, its [phases], and "
                   "itself as the geometry if it has [beam] or [detector]; the command line wins over it")  # fmt: skip
    p.add_argument("--instrument", help="the station's instrument: ESRF_ID11_NSCOPE, ESRF_ID11_TDXRD, ESRF_ID03, or "
                   "the path of an instrument file (never inferred; or --params's [gonio])")  # fmt: skip
    p.add_argument("--omega", help="the name of its stage the scan turns (e.g. rot, diffrz)")
    p.add_argument("--dty", help="the name of its stage that moves the sample across the beam (e.g. dty, diffty)")
    p.add_argument("--y0", type=float, help="dty where the rotation axis is in the beam (default: --dataset's, else 0)")
    p.add_argument("--omega-range", type=float, nargs=2, default=(0.0, 180.0), help="rotation, deg (default 0 180)")
    p.add_argument("--omega-step", type=float, default=0.05, help="frame width, deg (default 0.05)")
    p.add_argument("--dty-step", type=float, help="between rows (default: the map's voxel size)")
    p.add_argument("--margin", type=float, default=3.0,
                   help="rows cover the sample and this many beam FWHM either side (default 3)")  # fmt: skip
    p.add_argument("--density", type=float, default=1.0, help="counts scale: every density x this (default 1)")
    p.add_argument("--det-shape", type=int, nargs=2, default=(2162, 2068),
                   help="detector pixels, slow fast (default 2162 2068: an Eiger 4M)")  # fmt: skip
    p.add_argument("--tth-max", type=float, help="largest 2theta of the reflections (default: the largest ring "
                   "wholly on the detector)")  # fmt: skip
    p.add_argument("--no-absorption", action="store_true",
                   help="do not model absorption along the incoming and diffracted paths, even with CIFs")  # fmt: skip
    p.add_argument("--mu", nargs="+", metavar="[NAME=]VALUE", help="attenuation coefficient (1 / the map's length "
                   "unit, e.g. 1/um) instead of the CIFs': VALUE for a single phase, or NAME=VALUE per phase")  # fmt: skip
    p.add_argument("--mu-map", help="a .npy [n, n] map of attenuation coefficients instead (e.g. an absorption "
                   "tomography): voxels of the map's size, reconstruction order, centred on the rotation axis")  # fmt: skip


def _render_options(p: argparse.ArgumentParser) -> None:
    from anri.simulate.stages import NOISE, PIXELS_IN_SPOT

    p.add_argument(
        "--cut", type=float, default=1.0, help="keep counts above this, as ImageD11's segmentation (default 1)"
    )
    p.add_argument("--pixels-in-spot", type=int, default=PIXELS_IN_SPOT, help="record kept pixels only in 8-connected "
                   f"groups of at least this many per frame, as ImageD11's segmentation (default {PIXELS_IN_SPOT})")  # fmt: skip
    p.add_argument("--noise", choices=NOISE, default="poisson", help="poisson: draw each pixel's count (default); "
                   "round: round the expected light, for tests only (neither a realisation nor the expected value)")  # fmt: skip
    p.add_argument("--seed", type=int, default=0, help="seed of the Poisson draws (default 0; row i uses [seed, i])")
    p.add_argument("--window", type=int, nargs=3, default=(3, 7, 7),
                   help="peak window: frames, slow and fast pixels (default 3 7 7)")  # fmt: skip
    p.add_argument("--max-frames", type=int, default=31,
                   help="widest window in frames, for peaks broad in omega (default 31)")  # fmt: skip
    p.add_argument("--batch", type=int, default=2**16, help="peaks per batch (default 65536)")
    p.add_argument("--splat", action="store_true", help="grain maps: render whole spots (grain, hkl, branch), each "
                   "voxel added at its own position, then one peak shape per spot: 10-20x faster for DCT-like maps")  # fmt: skip
    p.add_argument("--frames-per-call", type=int, help="render each row this many frames at a time (default: all), "
                   "e.g. a box beam's long rotation that does not fit in memory at once")  # fmt: skip


def parser() -> argparse.ArgumentParser:
    """Build the command line, one subcommand per stage."""
    p = argparse.ArgumentParser(prog="python -m anri.simulate", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--n-cpu", type=int, default=4, help="CPU devices for JAX (default 4)")
    inputs = argparse.ArgumentParser(add_help=False)
    inputs.add_argument("map", help="an ImageD11 TensorMap (.h5), python -m anri.index's _entries.npz, or a grain "
                        "map .npz (anri.fwd.render.grain_entries)")  # fmt: skip
    inputs.add_argument("pars", nargs="?", help="the geometry: an anri parameter file (.toml) or ImageD11's .par or "
                        "pars.json (default: --params's, else --dataset's)")  # fmt: skip
    dataset = argparse.ArgumentParser(add_help=False)
    for a in ("analysisroot", "sample", "dataset"):
        dataset.add_argument(a)

    q = sub.add_parser("prepare", parents=[inputs, common], help="map entries, reflections, beam and scan")
    _prepare_options(q)
    q.add_argument("--out", help="output file (default <map name>_prepare.h5 in --outdir)")
    q.add_argument("--outdir", default=".")

    r = sub.add_parser("render", parents=[common], help="rows of the scan into sparse pixels")
    r.add_argument("source", help="a prepare stage file")
    r.add_argument("--rows", help="a:b, the rows to render (a Python slice; default all)")
    _render_options(r)
    r.add_argument("--out", help="output file (default: the source's name with _render, and the rows)")

    a = sub.add_parser("assemble", parents=[common], help="the rendered rows as an ImageD11 dataset")
    a.add_argument("source", help="a prepare stage file")
    for name in ("analysisroot", "sample", "dataset"):
        a.add_argument(name)
    a.add_argument("--parts", nargs="+", help="render stage files (default: all made from the source, beside it)")
    a.add_argument("--peaks-table", action="store_true", help="also write ImageD11's peaks table")
    a.add_argument("--out", help="this stage's file (default: the source's name with _assemble)")

    u = sub.add_parser("run", parents=[inputs, dataset, common], help="all three stages")
    _prepare_options(u)
    _render_options(u)
    u.add_argument("--peaks-table", action="store_true", help="also write ImageD11's peaks table")
    u.add_argument("--outdir", default=".", help="where the stage files go (default .)")

    w = sub.add_parser("show", help="how a stage file was made")
    w.add_argument("file")
    w.add_argument("--log", action="store_true", help="also print what each stage logged")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line (default: ``sys.argv``), with the shared parts of ``--params`` where it gives none.

    Those are ``[gonio]``'s instrument, omega and dty, ``[phases]``, and the file itself as the geometry if it has a
    ``[beam]`` or ``[detector]`` table (:func:`anri.io.params.stage_table`'s rules). The stages' own tables are not
    read here: give their options on the command line.
    """
    p = parser()
    args = p.parse_args(argv)
    if args.command not in ("prepare", "run"):
        return args
    if args.params:
        from anri.io import params

        tables, _ = params.read(args.params, log=log)
        other = set(tables) - set(params.SHARED) - set(params.EXPERIMENT)
        if other:
            p.error(f"{args.params}: tables {sorted(other)} are not read by python -m anri.simulate (only "
                    f"{list(params.SHARED)} and {list(params.EXPERIMENT)}): give the stages' options here")  # fmt: skip
        gonio = tables.get("gonio") or {}
        for name in params.GONIO_OPTIONS:
            if getattr(args, name) is None:
                setattr(args, name, gonio.get(name))
        if args.pars is None and ("beam" in tables or "detector" in tables):
            args.pars = os.path.abspath(args.params)
        if args.phases is None and tables.get("phases"):
            args.phases = tables["phases"]
    missing = [f"--{name}" for name in ("instrument", "omega", "dty") if getattr(args, name) is None]
    if missing:
        p.error(f"give {', '.join(missing)} (or --params with [gonio]): never inferred")
    return args


def main() -> None:
    """Run the subcommand named on the command line."""
    args = parse_args()
    if args.command == "show":
        from anri.io.provenance import show

        print(show(args.file, log=args.log))
        return
    import anri.utils

    anri.utils.setup(n_cpu=args.n_cpu)
    import anri.simulate as sim

    cmd = args.command
    command = "python -m anri.simulate " + shlex.join(sys.argv[1:])
    if cmd in ("prepare", "run"):
        out = getattr(args, "out", None) or os.path.join(
            args.outdir, os.path.splitext(os.path.basename(args.map))[0] + "_prepare.h5"
        )
        source = sim.stages.stage_prepare(
            args.map, args.pars, out, instrument=args.instrument, omega=args.omega, dty=args.dty,
            dataset=args.input_dataset,
            remap=dict(v.split("=", 1) for v in args.remap) if args.remap else None, phases=args.phases, optics=args.optics, divergence=args.divergence,
            bandwidth=args.bandwidth, beam=args.beam, beam_size=None if args.beam_size is None else tuple(args.beam_size), beam_fwhm=args.beam_fwhm,
            beam_z=args.beam_z, layer=args.layer, psf=args.psf,
            psf_wing=None if args.psf_wing is None else tuple(args.psf_wing),
            sensor=None if args.sensor is None else tuple(args.sensor), pol_factor=args.pol_factor, y0=args.y0,
            omega_range=tuple(args.omega_range), omega_step=args.omega_step, dty_step=args.dty_step,
            margin=args.margin, density=args.density, det_shape=tuple(args.det_shape), tth_max=args.tth_max,
            absorption=not args.no_absorption, mu=_mu(args.mu), mu_map=args.mu_map, command=command, log=log,
        )  # fmt: skip
    else:
        source = args.source
    if cmd in ("render", "run"):
        sim.stages.stage_render(source, None if cmd == "run" else args.out, rows=getattr(args, "rows", None), cut=args.cut,
                        pixels_in_spot=args.pixels_in_spot, noise=args.noise, seed=args.seed,
                        window=tuple(args.window), max_frames=args.max_frames, batch=args.batch, splat=args.splat,
                        frames_per_call=args.frames_per_call, command=command,
                        log=log)  # fmt: skip
    if cmd in ("assemble", "run"):
        sim.stages.stage_assemble(source, args.analysisroot, args.sample, args.dataset, None if cmd == "run" else args.out,
                          parts=getattr(args, "parts", None), peaks_table=args.peaks_table, command=command,
                          log=log)  # fmt: skip
    log(f"done in {time.perf_counter() - T0:.0f} s")


if __name__ == "__main__":
    main()
