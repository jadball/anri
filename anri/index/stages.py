"""The indexer as five stages, each writing one HDF5 file that the next one reads, with its provenance.

1. :func:`stage_histogram`: an ImageD11 dataset binned into the fit histogram ``H[ring, eta, omega, row]`` and a
   row-summed lit histogram, with the measured ring widths and the scan resolved from the data.
2. :func:`stage_search`: the completeness of every orientation of a grid over the fundamental zone.
3. :func:`stage_filter`: the orientations kept for the fit, by a global likelihood fit or by completeness.
4. :func:`stage_fit`: occupancies of orientations per voxel, coarse to fine in orientation and space: the kept
   orientations refined off the search grid on the row-summed data, then levels of finer orientations and voxels.
5. :func:`stage_populations`: the occupancies grouped into orientation populations, a TensorMap and map entries for
   the renderer.

:func:`stage_powder` is not one of them: it exports the whole scan as a powder pattern, for use elsewhere.

Each stage is split where a choice is made by looking at the previous one's output: y0 and the sample mask are read
off the histogram, so they are options of the fit; the occupied and population cuts are read off the fit, so they are
cheap to redo without fitting again. The selections that sliders redo are functions of their own
(:func:`anri.index.orientations.select_by_likelihood`, :func:`anri.index.populations.select_populations`), used by
the stages too.

Each file records how it was made in a ``provenance`` group: the stage, a unique id, the file it was made from and
that file's id (checked when it is read), the anri version and git commit, the date and command, and as attributes of
``provenance/options``, ``provenance/resolved`` and ``provenance/results`` every option given, every value worked out
from the data, and a summary of the results; and as ``provenance/log`` every message the stage logged, with its
time (:func:`~anri.io.provenance.recorder`). :func:`~anri.io.provenance.show` prints the whole chain. Variants (e.g. fits with different
options from one filter) are separate files, each pointing back to its input.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator

import h5py
import numpy as np

from anri.io.params import record
from anri.io.provenance import (
    chain,
    check_out,
    command_line,
    read_attrs,
    read_gonio,
    read_provenance,
    recorder,
    refuse_old,
    stage_path,
    upstream,
    write_attrs,
    write_gonio,
    write_log,
    write_provenance,
    write_results,
)

from .data import B_E, B_O, R_E, R_O, frame_bins, reachable_eta, sample_groups, scan_bins, set_y0
from .mask import voxel_grid
from .occupancy import MAX_ITER, RTOL
from .orientations import select_by_likelihood
from .populations import N_POP, occupancy_weighted, select_populations
from .search import LIT_ALPHA, lit_map

STAGES = ("histogram", "search", "filter", "fit", "populations")
SINO_MIN_STEP = 0.1  # deg: the histogram stage's sinogram (H_sino) bins omega at the frames' step, at least this


# ------------------------------------------------------------------------------------------------------- provenance
def run_command(path: str) -> str:
    """Return the ``python -m anri.index run`` command that remakes a stage file and those before it.

    Every option recorded along the chain is given, defaults included (None as "none", where the file recorded its
    sources), so that the command runs the same on another dataset (change the dataset's three arguments). Where two
    stages recorded different values of one option (censor, rtol, max_iter: filter and fit), the later
    stage's is given. A chain with a stage from an older anri (:func:`anri.io.provenance.refuse_old`) cannot be remade. The chain stops
    at its (latest) histogram stage: a calibration before it, whose parameters it read, is remade by
    :func:`anri.calib.stages.commands`.

    Parameters
    ----------
    path
        Any stage file
    """
    import shlex

    from .__main__ import parser

    files = chain(path)
    stages_of = [read_provenance(p)["stage"] for p in files]
    if "histogram" in stages_of:  # the indexer's own stages: a calibration before them has its own command
        files = files[: stages_of.index("histogram") + 1]
    opts: dict = {}
    for p in reversed(files):  # the first stage first, so that a later stage's value wins
        prov = read_provenance(p)
        if prov["stage"] == "localsearch" or "coarse" in prov["options"]:
            refuse_old(p, prov["stage"], "a local search or a coarse fit, since folded into the fit")
        if prov["stage"] == "filter":
            _filter_fit(prov, p)
        if prov["stage"] == "fit" and "levels" not in prov["options"]:
            refuse_old(p, "fit", "no levels")
        opts.update({k: None for k in prov["sources"]})  # options recorded as None are absent from "options"
        opts.update(prov["options"])
        files_of = _phase_files(p)
        if files_of:  # the phases as read: absolute paths, whatever form they were given in
            opts["phases"] = [f"{n}={f}" for n, f in files_of.items()]
    opts.pop("prune", None)  # filters recorded prune="likelihood", now the only filter (_filter_fit refuses others)
    dataset = [opts.pop(k) for k in ("analysisroot", "sample", "dataset")]
    return shlex.join(command_line(parser(), "run", dataset, opts))


def _phase_files(path: str) -> dict:
    """Return the phases a stage file read, name to file (absolute), from its provenance ({} if it read none)."""
    import anri.io

    with h5py.File(path, "r") as h:
        return {n: ph["file"] for n, ph in anri.io.phases.read(h).items()}


def run_parameters(path: str) -> str:
    """Return the parameter file that makes a stage file and those before it again (``show --params``).

    One table per stage of the chain back to its (latest) histogram stage, each with every option it recorded,
    defaults included (None as "none"), the phases it read as the table ``[phases]``, and its instrument and roles
    as ``[gonio]`` (where the stages that recorded them agree), for
    ``python -m anri.index run --params``. For files that recorded where their
    options came from; older files give the options they recorded (None left out).

    Parameters
    ----------
    path
        Any stage file of the indexer
    """
    from anri.io.params import GONIO_OPTIONS, dumps

    files = chain(path)
    stages_of = [read_provenance(p)["stage"] for p in files]
    if "histogram" in stages_of:
        files = files[: stages_of.index("histogram") + 1]
    tables: dict = {}
    for p in reversed(files):
        prov = read_provenance(p)
        tables[prov["stage"]] = {**{k: None for k in prov["sources"]}, **prov["options"]}
        files_of = _phase_files(p)
        if files_of:  # the shared [phases] table, as read: absolute paths
            tables[prov["stage"]].pop("phases", None)
            tables = {"phases": files_of, **tables}
    gonio = {}  # the instrument and roles, as [gonio], where every stage that recorded one agrees
    for name in GONIO_OPTIONS:
        values = {repr(t[name]) for t in tables.values() if t.get(name) is not None}
        if len(values) == 1:
            gonio[name] = next(t.pop(name) for t in tables.values() if t.get(name) is not None)
            for t in tables.values():
                t.pop(name, None)
    if gonio:
        tables = {"gonio": gonio, **tables}
    head = f"# Parameters that made {os.path.abspath(path)}, for python -m anri.index run --params\n"
    return head + dumps(tables)


def _filter_fit(prov: dict, path: str) -> tuple:
    """Return a filter stage's iteration cap (None: until converged) and rtol, from its provenance.

    The fit stage's refinement rounds are the same fit, and take both.
    """
    o = prov["options"]
    if ("iterations" not in prov["resolved"] or o.get("prune", "likelihood") != "likelihood" or "rtol" not in o
            or "filter_iter" in o):  # fmt: skip
        refuse_old(path, "filter", "a fixed iteration count, an absolute tol, filter_iter or prune='completeness'")
    return o.get("max_iter"), o["rtol"]  # None (until converged) is not recorded


# ----------------------------------------------------------------------------------------- shared setup (one source)
INTENSITY = ("lorentz_polarisation", "polarisation", "none")  # the predicted intensity's factors besides |F|^2


def _scan_geometry(parfile: str, ds: dict, instrument: str | None, omega: str | None, dty: str | None,
                   log: Callable) -> tuple[dict, dict]:  # fmt: skip
    """Return the scan's geometry (:func:`anri.io.params.load_geometry`) and the DataSet with what it replaces.

    The instrument is chosen (a key or path, :func:`anri.geom.instrument.load`), never read from the files. From an
    anri parameter file the detector's distortion and mask are its own, the DataSet's are not read, and y0 is minus
    its offset on ``dty``: without one there is no y0 yet (the fit's ``y0`` gives it), never the DataSet's. A stage file stores the parameters (wedge and chi
    zero) as its ``geometry`` and the goniometer as its ``gonio`` (:func:`anri.io.provenance.write_gonio`).
    """
    if instrument is None or omega is None or dty is None:
        msg = "give instrument, omega and dty (the stages the scan turns and moves across the beam): never inferred"
        raise ValueError(msg)
    import anri.io

    g = anri.io.params.load_geometry(parfile, instrument, omega, dty, log=log)
    named = [f"{k} {ds[k]}" for k in ("e2dxfile", "e2dyfile", "detectorh5", "splinefile", "maskfile") if ds.get(k)]
    if named:
        log(f"{parfile} gives the detector's distortion and mask: the DataSet's {', '.join(named)} are not read")
    if g["y0"] is None:
        log(f"y0: {parfile} gives no offset on {dty}, so none yet (the DataSet's, {ds['y0']}, is not read)")
    else:
        log(f"y0: {g['y0']:.6g} um, minus {parfile}'s offset on {dty} (the DataSet's: {ds['y0']})")
    ds = {**ds, "maskfile": g["mask"] or "", "y0": g["y0"]}
    return g, ds


def _geometry(pars: dict, gonio: dict, y0: float, ystep: float, pol_factor: float | None,
              intensity: str = INTENSITY[0]) -> dict:  # fmt: skip
    """Build the indexer's geometry dict (float32 JAX scalars and arrays) from parameters and a goniometer.

    ``pars`` and ``gonio`` are as :func:`_gonio` returns them.

    y0 does not enter the binning or the predictions (no parallax), only where a voxel is in the beam, which takes
    its y0 from the scan dict. The beam's spreads (wavelength, divergence) are zero: only the renderer uses them.
    ``intensity`` sets the factors of the predicted intensities besides ``|F|^2`` (as "lorentz" and "polarisation", 1 or
    0: :func:`anri.index.search.predict`). ``pol_factor`` may be None only with ``intensity="none"``, which does not
    use it.
    """
    if intensity not in INTENSITY:
        msg = f"intensity {intensity!r}: one of {', '.join(INTENSITY)}"
        raise ValueError(msg)
    if pol_factor is None and intensity != "none":
        msg = f"intensity {intensity!r} needs the beam's polarisation"
        raise ValueError(msg)
    import jax.numpy as jnp

    import anri.io
    from anri.maths.utils import fwhm_to_sigma

    geom = anri.io.imaged11.geom_from_pars(
        pars, gonio, y0, 0.0, 0.0, 0.0, sig_beam=fwhm_to_sigma(ystep), voxel_size=ystep,
        pol_factor=0.0 if pol_factor is None else pol_factor,  # None: unused (intensity "none")
    )
    geom["lorentz"] = float(intensity == "lorentz_polarisation")
    geom["polarisation"] = float(intensity != "none")

    def f32(v: object) -> object:
        return jnp.asarray(v, jnp.float32) if np.issubdtype(np.asarray(v).dtype, np.floating) else v

    return {k: {a: f32(b) for a, b in v.items()} if k == "frame" else f32(v) for k, v in geom.items()}


def _lattice(lattice: np.ndarray, sg: int) -> tuple:
    """Return (B float32, B float64, Laue-group rotations) of a phase."""
    import anri.crystal

    B64 = anri.crystal.structure.B_matrix(lattice)
    return (
        B64.astype(np.float32),
        B64,
        anri.crystal.orientation.laue_rotations(anri.crystal.structure.symmetry_matrices(sg), B64),
    )


def load_histogram(path: str, etacut: float | None = None) -> dict:
    """Read a histogram stage file back: setup, rings, scan and the histograms, ready for the later stages.

    A histogram of raw frames also has "bg" (as ``H``) and "bg_lit" (as ``H_lit``): the background counts the model
    adds (:eq:`raw-background`); None for sparse data.

    With ``etacut`` None, ``H`` is the data as recorded, for the diagnostics. With an ``etacut`` (the search's, as the
    filter and fit stages give it), ``H`` is the fit's data: the eta bins no prediction with ``|sin eta|`` above it can
    reach (:eq:`idx-reachable`) are zeroed, on the host before ``H`` goes to the device, and the saturated bins among
    them dropped. The model is exactly 0 there, so they would only add a constant to the deviance and bias the pricing
    gap.

    "H_sino" [omega, row] is the whole sample's sinogram at the frames' omega step ("sino_omega_step"), rings and
    eta summed, for back-projections. A file from an older histogram stage is refused.
    """
    import jax.numpy as jnp

    prov = read_provenance(path)
    r = prov["resolved"]
    with h5py.File(path, "r") as h:
        geo = read_attrs(h["geometry"])
        for k in ("grid", "H_sino"):
            if k not in h:
                refuse_old(path, "histogram", f"no {k}")
        if "coverage" in h["rings"] and "coverage_point" not in h["rings"]:
            refuse_old(path, "histogram", "no coverage_point")
        rings = {k: h["rings"][k][()] for k in h["rings"]}
        scan = read_attrs(h["scan"])
        for k in ("ddty", "exposure"):
            if k in h["scan"]:
                scan[k] = jnp.asarray(h["scan"][k][()], jnp.float32)
        H = h["H"][()]
        H_lit = jnp.asarray(h["H_lit"][()])
        grid = read_attrs(h["grid"])
        saturated = h["H_saturated"][()] if "H_saturated" in h else None
        bg = h["H_bg"][()] if "H_bg" in h else None  # raw counts: the background (raw-background)
        bg_lit = h["H_lit_bg"][()] if "H_lit_bg" in h else None
        sino = h["H_sino"][()], float(h["H_sino"].attrs["omega_step"])  # the frames' omega step
    o = prov["options"]
    pol = r.get("polarisation", o.get("pol_factor"))  # resolved from [beam]; files before it: the option
    if (pol is None and o.get("intensity") != "none") or "intensity" not in o or "b_e" not in scan:
        refuse_old(path, "histogram", "no polarisation, intensity model or recorded bins")
    gonio = read_gonio(path)
    geom = _geometry(geo, gonio, r.get("y0_dataset", 0.0), r["voxel_size"], pol, o["intensity"])
    scan.update({"k_in_lab": geom["k_in_lab"], "y0": geom["y0"], "frame": geom["frame"]})
    if etacut is not None:  # the fit's data: only the bins in reach (idx-reachable)
        b_e, _, n_e, n_o = scan_bins(scan)
        reach = reachable_eta(b_e, n_e, etacut)
        H.reshape(len(rings["tth"]), len(reach), -1)[:, ~reach] = 0  # a view: in place, no full-size mask
        if bg is not None:
            bg.reshape(len(rings["tth"]), len(reach), -1)[:, ~reach] = 0
        if saturated is not None and len(saturated):
            ie = (saturated // (n_o * scan["n_rows"])) % len(reach)  # H[ring, eta, omega, row]
            saturated = saturated[reach[ie]]
    H = jnp.asarray(H)
    B, B64, ops = _lattice(np.asarray(r["lattice"]), r["space_group"])
    return {"prov": prov, "geom": geom, "rings": rings, "scan": scan, "H": H, "H_lit": H_lit, "B": B, "B64": B64,
            "ops": ops, "gonio": gonio, "n_rings": len(rings["tth"]), "grid": grid, "saturated": saturated, "H_sino": sino[0],
            "sino_omega_step": sino[1], "bg": None if bg is None else jnp.asarray(bg), "bg_lit": bg_lit}  # fmt: skip


def _dataset_groups(keys: list, scans: list | None, sparsefile: str) -> list:
    """Return the sparse file's groups the DataSet holds, in its order (all of them if it names no scans).

    A sparse file may hold more, e.g. for a DataSet of a subset of the rows. A DataSet scan is a group ("1.1") or a
    slice of one ("1.1::[0:1440]").
    """
    if scans is None:
        return list(keys)
    groups = list(dict.fromkeys(str(s).partition("::")[0] for s in scans))
    missing = [g for g in groups if g not in set(keys)]
    if missing:
        msg = f"{sparsefile} has no group for the DataSet's scans {missing[:3]}{' ...' if len(missing) > 3 else ''}"
        raise ValueError(msg)
    return groups


def open_dataset(
    analysisroot: str, sample: str, dataset: str, *, phases: str | dict | None = None, phase: str | None = None,
    parfile: str | None = None, instrument: str | None = None, omega: str | None = None, dty: str | None = None,
    monitor: str | None = None, dty_source: str = "dataset", gridstep: int = 1, saturation: float | None = None,
    pol_factor: float | None = None, intensity: str = INTENSITY[0], bins: tuple = (B_E, B_O),
    fit_factor: tuple = (R_E, R_O), source: str = "sparse", monitor_average: str = "frame", log: Callable = print,
) -> dict:  # fmt: skip
    """Open an ImageD11 dataset as the indexer reads it: its files, phase, geometry, rows, and a pixel stream.

    With ``source="raw"`` the sparse file is not needed: the frames' shape and dty readings come from the raw master
    file, and there is no pixel stream ("stream" None; :func:`anri.index.raw.raw_histograms` reads the frames).
    With a ``monitor`` and ``monitor_average="scan"``, the sparse stream divides each frame by its scan's mean reading
    (:func:`anri.index.data.frame_flux`, :eq:`raw-monitor-scan`) in place of its own.

    Paths follow ImageD11's layout: ``{analysisroot}/{sample}/{sample}_{dataset}/{sample}_{dataset}_dataset.h5`` and
    ``_sparse.h5``. The DataSet gives the scan only (its frames, motors and sparse files): the geometry, the
    detector's distortion and mask, and y0 come from ``parfile``, an anri parameter file (required:
    :func:`_scan_geometry`; ``python -m anri.io import`` converts ImageD11's), and the phases from ``phases`` or its
    ``[phases]``, a table of CIFs (:mod:`anri.io.phases`); ``phase`` is the one indexed, the table's first by
    default. The goniometer is ``instrument``'s, with ``omega`` and ``dty`` the stages the scan turns and moves
    across the beam (all three required: never read from the files), with the parameter file's offsets. The beam's
    polarisation is ``pol_factor``, else the parameter file's ``[beam] polarisation``: never assumed, and not needed
    with ``intensity="none"`` (e.g. the powder stage's pattern, which corrects for no polarisation). Pixels are
    corrected for detector distortion as ImageD11 corrects its peaks, with the parameter file's maps. Options as
    :func:`stage_histogram`.

    Returns
    -------
    dict
        "ds" (the DataSet, :func:`anri.io.imaged11.read_dataset`), "dsfile", "sparsefile", "parfile", "geo" (ImageD11
        parameters, as read), "gonio" (the goniometer), "pars" (the parameters with wedge and chi in the
        goniometer), "phases" (every phase, :func:`anri.io.phases.load`), "phase" (the one indexed: its name),
        "lattice", "space_group", "ops" (its Laue-group rotations), "geom" (:func:`_geometry`),
        "scan" (the histogram's rows and omega bins), "groups" (the sparse file's scans), "chunk" (pixels per chunk),
        "frame_dty" (each frame's dty, or None), "spatial_correction" (where the distortion maps came from),
        "spatial" (the maps, or None), "parameter_text" (an anri parfile, merged; or None), "detector_shape"
        ((n_slow, n_fast) from the sparse file, or None), and "stream": ``stream(groups)`` yields the pixels of those scans a chunk at a time, read ahead in a thread
    """
    import anri.io

    from .data import coarsen_scan

    dsname = f"{sample}_{dataset}"
    dsdir = os.path.join(analysisroot, sample, dsname)
    dsfile = os.path.join(dsdir, f"{dsname}_dataset.h5")
    sparsefile = os.path.join(dsdir, f"{dsname}_sparse.h5")
    ds = anri.io.imaged11.read_dataset(dsfile)
    if ds["sparsefile"] and os.path.exists(ds["sparsefile"]):  # where the DataSet says, else the standard place
        sparsefile = ds["sparsefile"]
    if parfile is None:
        msg = ("give parfile: an anri parameter file with the scan's geometry (python -m anri.io import converts "
               "ImageD11's); a DataSet's geometry is not read")  # fmt: skip
        raise ValueError(msg)
    g, ds = _scan_geometry(parfile, ds, instrument, omega, dty, log)
    geo, gonio, pars = g["geo"], g["gonio"], g["pars"]
    table = anri.io.phases.parse(phases if phases is not None else g["phases"])
    if table is None:
        msg = f"no phases: name each phase's CIF in {parfile}'s [phases], or give phases"
        raise ValueError(msg)
    if intensity != "none":  # the model's intensities need the beam's polarisation; "none" uses none
        pol_factor = anri.io.params.given("polarisation", pol_factor, g["response"], log)
    loaded = anri.io.phases.load(table, log)
    if phase is None and len(loaded) > 1:
        log(f"phase: none chosen, the first of {list(loaded)}")
    phase = phase or next(iter(loaded))
    if phase not in loaded:
        msg = f"phase {phase!r} is not one of the phases {list(loaded)}"
        raise ValueError(msg)
    lpars, sg = loaded[phase]["lattice"], loaded[phase]["space_group"]

    ybin, yedge, oedge = ds["ybincens"], ds["ybinedges"], ds["obinedges"]
    ystep0 = float(np.median(np.diff(ybin)))
    # the DataSet's rows summed in groups of gridstep, voxels of one (coarse) row
    rows = coarsen_scan({"dty0": float(ybin[0]), "ystep": ystep0, "n_rows": len(ybin), "voxel": ystep0,
                         "width_beam": 0.0}, gridstep)  # fmt: skip
    om0, ostep = float(oedge[0]), float(np.median(np.diff(oedge)))
    # omega bins of whole frames (idx-frames), and how far the frames' recorded ranges reach beyond them
    delay = g["response"].get("shutter_delay")  # a shutter's delay after the gate (ps-shutter)
    ranges = anri.io.imaged11.read_omega_ranges(ds, delay=delay)
    if delay:
        log(f"frames' ranges moved on by the shutter's delay, {delay * 1e3:.3g} ms (ps-shutter)")
    if ranges is None and ds["omega"] is not None:  # the cells of each scan's frame centres (ps-edges)
        cells = []
        for om_s in np.asarray(ds["omega"], float):
            om_s = np.sort(om_s[np.isfinite(om_s)])
            if om_s.size > 1:
                mids = 0.5 * (om_s[1:] + om_s[:-1])
                e = np.concatenate([[2 * om_s[0] - mids[0]], mids, [2 * om_s[-1] - mids[-1]]])
                cells.append(np.stack([e[:-1], e[1:]], 1))
        ranges = np.concatenate(cells) if cells else None
    b_e = float(bins[0])
    om_end = float(oedge[-1])
    if ranges is not None:  # the bins start where the first frame does, and end where the last frame does
        om0, om_end = float(np.nanmin(ranges)), float(np.nanmax(ranges))
    b_o, reach = (float(bins[1]), 0.0) if ranges is None else frame_bins(float(bins[1]), ostep, om0, ranges)
    if abs(b_o - float(bins[1])) > 1e-9 * float(bins[1]):
        log(f"omega bins of {b_o:.6g} deg, {round(b_o / ostep)} frames of {ostep:.6g}, for {float(bins[1]):g} asked: "
            "a frame's light goes whole to one bin (idx-frames); the fit's bins keep their width in whole bins")  # fmt: skip
    if reach > 1e-9 * b_o:
        log(f"frames reach up to {reach:.4g} deg ({reach / b_o * 100:.1f}% of an omega bin) beyond their bin: the "
            "light they recorded there is in the wrong bin (idx-frames)")  # fmt: skip
    r_e, r_o = int(fit_factor[0]), int(fit_factor[1])
    if r_o >= 1 and b_o != float(bins[1]):  # the fit's omega bins as wide as asked, in whole lit bins
        r_o = max(1, round(float(bins[1]) * r_o / b_o))
    n_e, n_o = round(360 / b_e), round((om_end - om0) / b_o)
    if abs(n_e * b_e - 360) > 1e-6 or n_e % r_e or r_e < 1 or r_o < 1:
        msg = f"bins {bins}, fit_factor {fit_factor}: 360 deg must be a whole number of fit eta bins"
        raise ValueError(msg)
    n_o -= n_o % r_o
    scan = {"dty0": rows["dty0"], "ystep": rows["ystep"], "n_rows": rows["n_rows"], "om0": om0, "voxel": rows["voxel"],
            "width_beam": rows["width_beam"], "n_e": n_e, "n_o": n_o, "omega_step": ostep, "b_e": b_e, "b_o": b_o,
            "r_e": r_e, "r_o": r_o, "omega_reach": reach}  # fmt: skip
    y0_ds = ds["y0"]
    geom = _geometry(pars, gonio, 0.0 if y0_ds is None else y0_ds, rows["ystep"], pol_factor, intensity)
    _, _, ops = _lattice(lpars, sg)

    if source == "raw":
        with h5py.File(ds["masterfile"], "r") as h:
            groups = _dataset_groups(list(h.keys()), ds["scans"], ds["masterfile"])
            det_shape = tuple(int(x) for x in h[f"{groups[0]}/measurement/{ds['detector'] or 'eiger'}"].shape[1:])
        chunk = 0
    else:
        with h5py.File(sparsefile, "r") as h:
            groups = _dataset_groups(list(h.keys()), ds["scans"], sparsefile)
            n_max = max(int(h[g]["nnz"][()].sum()) for g in groups)
            a = h[groups[0]].attrs
            det_shape = (int(a["shape0"]), int(a["shape1"])) if "shape0" in a and "shape1" in a else None
        chunk = int(min(1 << 24, 1 << max(10, int(np.ceil(np.log2(max(n_max, 1)))))))
    files = anri.io.params.detector_files(g)  # the detector's distortion maps: the parameter file's
    spatial, spatial_src = files["spatial"], files["spatial_source"]
    if g["shape"] is not None and det_shape is not None and tuple(g["shape"]) != tuple(det_shape):
        msg = f"{parfile}: the detector's shape is {g['shape']}, the frames' {list(det_shape)}"
        raise ValueError(msg)
    if dty_source not in ("dataset", "frames"):
        msg = f"dty_source must be 'dataset' or 'frames', not {dty_source!r}"
        raise ValueError(msg)
    have_frames = ds["dty"] is not None and ds["scans"] is not None and ds["omega"] is not None
    if dty_source == "frames" and not have_frames:
        msg = "dty_source='frames' needs the DataSet's dty, omega and scans"
        raise ValueError(msg)
    # each frame's dty (fly, helical scans: the DataSet's row dty plus the motion within the row)
    fdty = (
        anri.io.imaged11.read_frame_dty(ds, ds["masterfile"] if source == "raw" else sparsefile)
        if have_frames
        else None
    )
    bin_dty = fdty if dty_source == "frames" else ds["dty"]  # what bins the frames into rows
    monitor_ref, monitor_values = None, None
    if monitor and source != "raw":  # one reference for every scan, as ImageD11 (the mean); raw: in the model
        mons = anri.io.imaged11.read_monitor(sparsefile, groups, monitor, ds["masterfile"])
        if monitor_average == "scan":  # raw-monitor-scan: each frame divided by its scan's mean, over the reference
            if not have_frames or bin_dty is None:
                msg = "monitor_average='scan' needs the DataSet's dty, omega and scans"
                raise ValueError(msg)
            from .data import frame_flux
            from .raw import dataset_frames

            fr = dataset_frames(ds, bin_dty, ds["ybinedges"], gridstep)
            m = np.array([mons[name][f] for name, f in zip(fr["group"], fr["frame"])])
            x = frame_flux(m, fr["scan"], ds["scans"], monitor, log)
            monitor_values, monitor_ref = {k: np.ones(len(v)) for k, v in mons.items()}, 1.0  # frames outside: unused
            names, inv = np.unique(fr["group"], return_inverse=True)
            for i, name in enumerate(names):
                monitor_values[name][fr["frame"][inv == i]] = x[inv == i]
        else:
            mon = np.concatenate(list(mons.values()))
            monitor_ref = float(np.mean(mon))
            log(f"monitor {monitor}: mean {monitor_ref:.4g}, min / max {mon.min() / monitor_ref:.3f} / "
                f"{mon.max() / monitor_ref:.3f} of the mean; intensities normalised to the mean")  # fmt: skip

    def stream(groups_: list) -> Iterator[tuple]:  # read the next chunk while this one is binned
        return anri.io.imaged11.prefetch(anri.io.imaged11.stream_sparse(
            sparsefile, yedge, ds["omegamotor"], ds["dtymotor"], chunk, groups_, gridstep, bin_dty, ds["scans"],
            monitor, monitor_ref, ds["masterfile"], ds["omega"], spatial, saturation, ds["dty_scale"], monitor_values,
        ))  # fmt: skip

    log(
        f"dataset {dsfile}; " + (f"raw frames {ds['masterfile']}" if source == "raw" else f"sparse pixels {sparsefile}")
    )
    log(f"pars    {parfile}; indexing phase {phase}: {len(ops)} Laue-group rotations")
    log(f"geometry: wavelength {geo['wavelength']:.5f}, distance {geo['distance']:g}; y0 (DataSet) {y0_ds}; dty "
        f"{scan['dty0']:.6g} + {scan['n_rows']} x {scan['ystep']:.6g}"
        f"{'' if gridstep == 1 else f' (rows summed in groups of {gridstep})'}; omega {om0:.4g} .. {oedge[-1]:.4g} in "
        f"{len(oedge) - 1} frames of {ostep:.4g}")  # fmt: skip
    log(f"spatial correction: {spatial_src or 'none (no e2dx/e2dy, detector or spline file named)'}")
    return {"ds": ds, "dsfile": dsfile, "sparsefile": sparsefile, "parfile": parfile, "geo": geo, "gonio": gonio,
            "parameter_text": g["text"], "polarisation": pol_factor,
            "pars": pars, "phases": loaded, "phase": phase,
            "lattice": lpars, "space_group": sg, "ops": ops, "geom": geom, "scan": scan, "groups": groups,
            "chunk": chunk, "frame_dty": fdty, "dty_source": dty_source, "gridstep": gridstep,
            "spatial_correction": spatial_src, "spatial": spatial, "detector_shape": det_shape,
            "stream": None if source == "raw" else stream}  # fmt: skip


def _pars_source(parfile: str, log: Callable) -> str | None:
    """Return the stage file (e.g. a calibration) a pars.json was written from, if it is there and unchanged.

    For an anri parameter file, the stage that fitted its detector's pose (its group's ``fitted``).

    The histogram stage records it as its source, so that the chain (:func:`anri.io.provenance.show`) goes back
    through the calibration to its dataset. A file moved or remade since is logged and not linked.
    """
    import anri.io

    if parfile.endswith(".toml"):  # an anri parameter file: the calibration that fitted its detector's pose
        group = anri.io.params.detector(anri.io.params.load(parfile)["tables"])[1].get("pose", {}).get("group")
        src = None if group is None else {"file": group["fitted"], "id": group["id"]}
    else:
        src = anri.io.imaged11.read_pars_source(parfile)
    if src is None:
        return None
    if not os.path.exists(src["file"]):
        log(f"pars {parfile} was written from {src['file']}, which is not there: not linked in the provenance")
        return None
    if read_provenance(src["file"])["id"] != src["id"]:
        log(f"pars {parfile} was written from an earlier {src['file']} (remade since): not linked in the provenance")
        return None
    log(f"pars {parfile} written from {src['file']}: its source in the provenance")
    return src["file"]


# --------------------------------------------------------------------------------------------------------- 1. histogram
def stage_histogram(
    analysisroot: str, sample: str, dataset: str, out: str | None = None, *, phases: str | dict | None = None,
    phase: str | None = None, parfile: str | None = None,
    instrument: str | None = None, omega: str | None = None, dty: str | None = None, rings: int | list[int] = 6, ring_merge: float = 1e-4,
    tth_tol: float | None = None,
    monitor: str | None = None, monitor_average: str = "frame", dty_source: str = "dataset", frame_dty: bool = True,
    gridstep: int = 1, grid_pad: float = 0.0, saturation: float | None = None, detector_mask: str | None = None, pol_factor: float | None = None,
    intensity: str = INTENSITY[0], bins: tuple = (B_E, B_O), fit_factor: tuple = (R_E, R_O), data: str = "sparse",
    bg_knot: float = 2.0, workers: int = 8, skip_frames: str | None = None, check: bool = False,
    command: str | None = None, origin: dict | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Bin an ImageD11 dataset's sparse pixels, or its raw frames, into the indexer's histograms (see :func:`open_dataset`).

    Parameters
    ----------
    analysisroot, sample, dataset
        The dataset
    out
        Output file (default ``<sample>_<dataset>_histogram.h5`` in the working directory)
    phases
        The phases, name to CIF (:mod:`anri.io.phases`): the parameter file's ``[phases]`` table, or
        ``NAME=PATH,NAME=PATH``. A phase without a CIF may be an ImageD11 ``.par`` (``|F|^2 = 1``, no attenuation).
        Required
    phase
        The phase indexed (default: the first)
    parfile
        The geometry: an anri parameter file (``.toml``: its ``[beam]``, detector and ``[gonio.offsets]``, with the
        detector's distortion and mask; :func:`anri.io.params.load_geometry`). Required: a DataSet's geometry is not
        read (``python -m anri.io import`` converts ImageD11's files)
    instrument
        The station's instrument: a key of ``anri.geom.instrument.INSTRUMENTS`` (e.g. ESRF_ID11_NSCOPE) or the path of an
        instrument file. Required: never read from the files; ImageD11's wedge and chi become its stages' offsets
    omega, dty
        The names of its stages the scan turns and moves across the beam (stepped between rows, or moved slowly
        through them as in an f2scan). Required
    rings
        Number of rings used (the first ones), or a list of ring indices (0 for the lowest 2theta)
    ring_merge
        Reflections within this in d* (1 / angstrom) are one ring
    tth_tol
        2theta tolerance of the rings (deg; default: measured per ring)
    monitor
        Normalise intensities by this counter in each scan's measurement, frame by frame (e.g. fpico6)
    monitor_average
        "frame" (each frame's own reading: sparse data divided by it, :eq:`rec-monitor`; raw, in the exposure,
        :eq:`raw-exposure`) or "scan": each frame given its scan's mean reading, and a scan whose counter reads 0 or
        scatters far more than the median scan's interpolated from its neighbours (:eq:`raw-monitor-scan`, a filter:
        for a counter whose frame-to-frame changes are noise, not flux)
    dty_source
        Which dty bins the frames into rows: "dataset" (each row's) or "frames" (each frame's own)
    frame_dty
        Follow dty's motion within the rows (fly and helical scans) in the model
    gridstep
        Voxel = gridstep x dty step; rows are summed in groups of gridstep
    grid_pad
        Widen the voxel grid by this on every side (sample units), for a sample reaching past the scanned range
        (:func:`anri.index.mask.voxel_grid`). The grid is fixed here, for every later stage
    saturation
        Detector counts at which a pixel saturated (e.g. 65535 for a 16-bit Eiger): the bins holding such a pixel
        are recorded, and the fit takes their data as a lower bound (:func:`anri.index.occupancy.censored_ratio`)
    detector_mask
        Detector mask as ImageD11's segmenter reads it (non-zero: masked; :func:`anri.io.imaged11.read_mask`).
        Default: the parameter file's (an anri ``parfile``), else the DataSet's maskfile. Whether each point of each ring's centre line is measured, off the detector's
        edges and masked pixels, is recorded ("coverage_point", :func:`anri.index.data.point_coverage`); the later
        stages scale each prediction by it where it lands, so that a reflection on a module gap is not taken as
        missing, and one beside a gap is not taken as weak. The measured share of each (ring, eta bin) is recorded
        too ("coverage", for the logs and plots)
    pol_factor
        Degree of horizontal polarisation of the beam, for the predicted intensities of the later stages
        (:func:`anri.diffract.factors.polarisation`); default the parameter file's ``[beam] polarisation`` (never
        assumed; not needed with ``intensity="none"``)
    intensity
        The predicted intensities' factors besides ``|F|^2``, for the later stages: "lorentz_polarisation" (the
        physics), "polarisation" or "none" (e.g. simulated data without a Lorentz factor)
    bins
        The lit histogram's bins (deg): eta, omega. 360 deg must be a whole number of them. The omega bin is made a
        whole number of frames, the nearest to the width asked (theory: indexing, idx-frames; logged where changed)
    fit_factor
        The fit's bins as multiples of the lit bins: eta, omega (default 2 x 4: 1 x 1 deg). Where the omega bin was
        made whole frames, the fit's omega bin keeps the width asked, in whole lit bins
    data
        "sparse" (the segmented pixels) or "raw": the raw frames of the DataSet's master file, exact Poisson counts
        with nothing cut, and their background measured from the frames, a known offset for the later stages
        ("H_bg"; :doc:`/theory/raw`, :func:`anri.index.raw.raw_histograms`). With a monitor, raw counts stay counts
        and the flux goes into the exposure. The frames are read in spawned processes, which import the main
        module: a script must run the stage under ``if __name__ == "__main__":``
    bg_knot
        Raw: the background profile's spline knots, this far apart in 2theta (deg)
    workers
        Raw: processes reading (decompressing) the frames
    skip_frames
        Raw: a text file of frames not to read (corrupt compressed chunks, which crash the decompressor), one per
        line, the master file's scan group and the frame's index in it (``56.1 1803``; ``#`` starts a comment).
        They are left out of both passes and of the exposure, like frames without flux
    check
        Only resolve and log the setup, write nothing, return ""
    command
        The command line, for the provenance
    origin
        Where the options came from, on the command line (:func:`anri.io.params.resolve`): "sources" and "text" (the
        parameter file's); None for a Python call (:func:`anri.io.params.record`)
    log
        Progress messages

    Returns
    -------
    str
        The file written
    """
    import jax.numpy as jnp

    import anri.io

    from .data import (
        N_POINT,
        detector_coverage,
        dty_offsets,
        histogram_pixels,
        point_coverage,
        ring_profile,
        ring_table,
    )

    log, lines = recorder(log)
    options, sources, parameter_file = record(stage_histogram, locals(), origin, skip=())
    if data not in ("sparse", "raw"):
        msg = f"data {data!r}: 'sparse' or 'raw'"
        raise ValueError(msg)
    if skip_frames and data != "raw":
        msg = "skip_frames: only for raw frames (data='raw')"
        raise ValueError(msg)
    if skip_frames and not os.path.exists(skip_frames):
        msg = f"skip_frames: {skip_frames} not found"
        raise FileNotFoundError(msg)
    if monitor_average not in ("frame", "scan") or (monitor_average == "scan" and not monitor):
        msg = f"monitor_average {monitor_average!r}: 'frame', or 'scan' with a monitor"
        raise ValueError(msg)
    d = open_dataset(analysisroot, sample, dataset, phases=phases, phase=phase, parfile=parfile,
                     instrument=instrument, omega=omega, dty=dty, monitor=monitor,
                     dty_source=dty_source, gridstep=gridstep, saturation=saturation, pol_factor=pol_factor,
                     intensity=intensity, bins=bins, fit_factor=fit_factor, source=data,
                     monitor_average=monitor_average, log=log)  # fmt: skip
    sc, geom, stream, ds = d["scan"], d["geom"], d["stream"], d["ds"]
    ph = d["phases"][d["phase"]]
    ring_t = ring_table(d["lattice"], d["space_group"], d["geo"]["wavelength"], rings, ph["structure"], ring_merge)
    mu_phase = anri.io.phases.attenuation(ph, d["geo"]["wavelength"])
    n_rings = len(ring_t["tth"])
    n_e, n_o, NK = sc["n_e"], sc["n_o"], sc["n_rows"]
    b_e, b_o, r_e, r_o = sc["b_e"], sc["b_o"], sc["r_e"], sc["r_o"]
    idx, tth = ", ".join(str(i) for i in ring_t["index"]), ", ".join(f"{v:.3f}" for v in ring_t["tth"])
    log(f"{len(ring_t['hkls'])} hkls in {n_rings} rings (indices {idx}) at 2theta {tth}")
    log(f"memory: data {n_rings * (n_e // r_e) * (n_o // r_o) * NK * 4 / 1e9:.2f} GB (x ~4 in MLEM)")
    mask_file = detector_mask or ds["maskfile"]
    if mask_file and not os.path.exists(mask_file):
        msg = f"detector mask {mask_file} not found" + ("" if detector_mask else " (the DataSet's): give detector_mask")
        raise FileNotFoundError(msg)
    if not mask_file:
        log("detector mask: none given and the DataSet names none; only the detector's edges are modelled")
    if check:
        return ""

    t1 = time.perf_counter()
    good = anri.io.imaged11.read_mask(mask_file) if mask_file else None
    shape = good.shape if good is not None else d["detector_shape"]
    if good is not None and d["detector_shape"] is not None and good.shape != d["detector_shape"]:
        msg = f"detector mask {mask_file}: shape {good.shape}, frames {d['detector_shape']}"
        raise ValueError(msg)
    if shape is not None:
        good = np.ones(shape, bool) if good is None else good
    # the whole sample's sinogram at the frames' omega step (at least SINO_MIN_STEP), for back-projections: the fit's
    # 1 deg bins are too few views for a filtered back-projection away from the axis
    o_s = max(float(sc["omega_step"]), SINO_MIN_STEP)
    n_os = max(1, round(n_o * b_o / o_s))
    raw = None
    if data == "raw":  # both passes over the raw frames (theory page raw)
        from .raw import raw_histograms

        if good is None:
            msg = "raw frames: the detector's shape is unknown"
            raise ValueError(msg)

        raw = raw_histograms(d, ring_t, good, tth_tol, saturation, monitor, bg_knot, workers, o_s, log,
                             detector=ds["detector"] or "eiger", monitor_average=monitor_average,
                             skip_frames=skip_frames)  # fmt: skip
        ring_off, ring_hw, tol, good = raw["offset"], raw["half_width"], raw["tol"], raw["good"]
    else:
        groups, chunk = d["groups"], d["chunk"]
        sample_ = sample_groups(groups)
        # widths between every ring's neighbours, not only the rings used: a window must not reach an unused ring
        ring_off, ring_hw = ring_profile(stream(sample_), geom, ring_t["tth_all"], chunk)
        ring_off, ring_hw = ring_off[ring_t["index"]], ring_hw[ring_t["index"]]
        tol = np.abs(ring_off) + ring_hw if tth_tol is None else np.full(n_rings, tth_tol)
        log(f"ring widths from {len(sample_)} groups ({time.perf_counter() - t1:.0f} s): offset / half-width (95%) / "
            "tolerance, deg: " + "; ".join(f"{o:+.3f} / {w:.3f} / {t:.3f}" for o, w, t in zip(ring_off, ring_hw, tol)))  # fmt: skip
    ring_t["hw"], ring_t["tth_tol"] = ring_hw, tol

    t1 = time.perf_counter()
    if good is not None:
        cov = detector_coverage(good, geom, ring_t["tth"], tol, b_e, n_e, d["spatial"])
        ring_t["coverage"] = cov.astype(np.float32)
        # where a point-like prediction lands, measured or not (idx-coverage): what the later stages scale by
        ring_t["coverage_point"] = point_coverage(good, geom, ring_t["tth"], n_e * N_POINT, d["spatial"])
        away = np.abs(np.sin(np.radians((np.arange(n_e) + 0.5) * b_e - 180.0))) > 0.2  # away from the rotation axis
        log(f"detector coverage ({mask_file or 'no mask'}; {time.perf_counter() - t1:.0f} s): measured share of each "
            "ring (|sin eta| > 0.2): " + ", ".join(f"{c:.2f}" for c in cov[:, away].mean(1))
            + f"; eta bins below half measured: {np.mean(cov[:, away] < 0.5) * 100:.1f}%")  # fmt: skip
    else:
        log("detector coverage: not recorded (no mask and no detector shape in the sparse file)")

    t1 = time.perf_counter()
    if raw is not None:
        H_lit, H, H_sino, sat_bins = raw["H_lit"], raw["H"], raw["H_sino"], raw["saturated"]
    else:
        hists = histogram_pixels(  # one pass: the lit histogram (rows summed, fine bins), the fit data, the sinogram
            stream(groups), geom, ring_t["tth"], tol, sc["om0"],
            [((b_e, b_o, n_e, n_o), 1), (scan_bins(sc), NK), ((360.0, o_s, 1, n_os), NK)],
            chunk, saturated_into=None if saturation is None else 1,
        )  # fmt: skip
        H_lit, H = hists[0], hists[1]
        H_sino = np.asarray(hists[2]).reshape(-1, n_os, NK).sum(0)  # [omega, row], rings and eta summed
        sat_bins = np.flatnonzero(np.asarray(hists[3])) if saturation is not None else None
        if sat_bins is not None:
            log(f"saturated (>= {saturation:g} counts): {int(np.asarray(hists[3]).sum())} pixels in {len(sat_bins)} of "
                f"the fit's bins; the fit takes them as lower bounds")  # fmt: skip
    log(f"histograms: {time.perf_counter() - t1:.0f} s; {H.size / 1e6:.0f}M bins, {float(jnp.mean(H > 0)) * 100:.1f}% "
        "non-empty")  # fmt: skip

    ddty = expo = None
    fdty = d["frame_dty"]
    if raw is not None:  # computed with the frames' flux (raw-exposure)
        ddty, expo = raw["ddty"], raw["exposure"]
        if not frame_dty:
            ddty = None
    elif frame_dty and fdty is not None:  # fly and helical scans: where the beam really was, per row and omega bin
        ddty, expo = dty_offsets(fdty, ds["omega"], ds["ybinedges"], gridstep, sc["om0"], b_o * r_o, n_o // r_o,
                                 sc["dty0"], sc["ystep"], fdty if dty_source == "frames" else ds["dty"],
                                 return_exposure=True)  # fmt: skip
    if ddty is not None:
        if np.abs(ddty).max() > 1e-3 * sc["ystep"]:
            log(f"dty moves within the rows: up to {np.abs(ddty).max() / sc['ystep']:.2f} dty steps from each row's "
                "dty; the model follows it (frame_dty=False to ignore it)")  # fmt: skip
        else:
            ddty = None
    if expo is not None:
        uneven = np.mean(np.abs(expo[expo > 0] - 1) > 0.01)
        if uneven > 0 or np.any(expo == 0):
            log(f"exposure per (row, omega bin) uneven: {np.mean(expo == 0) * 100:.1f}% of bins without frames, "
                f"{uneven * 100:.1f}% differ from a full bin by over 1%; the model scales by it")  # fmt: skip
        else:
            expo = None

    # the voxel grid, for every later stage: n x n voxels of the row step, centred on the rotation axis. y0 only
    # sizes it (to cover the scan); a y0 chosen later moves no voxel
    y0_grid = ds["y0"] if ds["y0"] is not None else sc["dty0"] + 0.5 * (sc["n_rows"] - 1) * sc["ystep"]
    grid = {"n": voxel_grid(sc, y0_grid, grid_pad), "step": float(sc["ystep"]), "grid_pad": float(grid_pad)}
    log(
        f"voxel grid: {grid['n']} x {grid['n']} of {grid['step']:.6g}, centred on the rotation axis"
        + (f" (widened by {grid_pad:g} on every side)" if grid_pad else "")
    )
    out = out or f"{sample}_{dataset}_histogram.h5"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    resolved = {"dataset_file": d["dsfile"], "sparsefile": d["sparsefile"], "parfile": d["parfile"],
                "phase": d["phase"], "phase_file": ph["file"], "lattice": list(d["lattice"]),
                "space_group": d["space_group"], "mu": mu_phase,
                "wavelength": d["geo"]["wavelength"], "y0_dataset": ds["y0"], "voxel_size": sc["ystep"],
                "omega_step": sc["omega_step"], "rings_tth_deg": list(ring_t["tth"]), "tth_tol_deg": list(tol),
                "n_hkls": len(ring_t["hkls"]), "spatial_correction": d["spatial_correction"],
                "detector_mask": mask_file, "masterfile": ds["masterfile"], "polarisation": d["polarisation"]}  # fmt: skip
    check_out(out, [d["dsfile"], d["sparsefile"], d["parfile"], mask_file, *(p["file"] for p in d["phases"].values())])
    pars_from = _pars_source(d["parfile"], log)
    with h5py.File(out, "w") as h:
        write_provenance(h, "histogram", pars_from, options, resolved, command, sources, parameter_file)
        if d["parameter_text"] is not None:  # the geometry's parameter file, merged
            h["provenance"].attrs["geometry_file"] = d["parameter_text"]
        anri.io.phases.write(h, d["phases"])
        write_attrs(h.create_group("geometry"), d["pars"])  # wedge and chi in the goniometer
        write_gonio(h, d["gonio"])
        g = h.create_group("rings")
        for k, v in ring_t.items():
            g[k] = np.asarray(v)
        g = h.create_group("scan")
        write_attrs(g, sc)
        write_attrs(h.create_group("grid"), grid)
        if ddty is not None:
            g["ddty"] = np.asarray(ddty, np.float32)
        if expo is not None:
            g["exposure"] = np.asarray(expo, np.float32)
        h.create_dataset("H", data=np.asarray(H), compression="lzf", chunks=True)
        h.create_dataset("H_lit", data=np.asarray(H_lit), compression="lzf", chunks=True)
        h.create_dataset("H_sino", data=np.asarray(H_sino, np.float32), compression="lzf", chunks=True)
        if raw is not None:  # raw counts: the background the model adds (raw-background), and its checks
            h.create_dataset("H_bg", data=raw["bg"], compression="lzf", chunks=True)
            h.create_dataset("H_lit_bg", data=raw["bg_lit"], compression="lzf", chunks=True)
            h.create_dataset("H_flank", data=raw["flank"], compression="lzf", chunks=True)
            gb = h.create_group("background")
            for k, v in raw["background"].items():
                if np.ndim(v) == 0:
                    gb.attrs[k] = v
                else:
                    gb.create_dataset(k, data=np.asarray(v), compression="lzf" if np.size(v) > 1000 else None)
        h["H_sino"].attrs["omega_step"] = o_s
        if sat_bins is not None:
            h.create_dataset("H_saturated", data=sat_bins.astype(np.int64))  # indices into H
    write_results(out, {"bins": int(H.size), "nonempty_fraction": float(jnp.mean(H > 0))})
    log(f"-> {out}")
    write_log(out, lines)
    return out


# --------------------------------------------------------------------------------------------- powder pattern (export)
def _detector(d: dict, detector_mask: str | None) -> tuple[np.ndarray, str | None, float]:
    """Return the measured pixels (True: measured), the mask file read, and the largest 2theta on the detector (deg)."""
    import jax.numpy as jnp

    import anri.io

    from .data import pixel_angles

    mask_file = detector_mask or d["ds"]["maskfile"]
    if mask_file and not os.path.exists(mask_file):
        msg = f"detector mask {mask_file} not found" + ("" if detector_mask else " (the DataSet's): give detector_mask")
        raise FileNotFoundError(msg)
    good = anri.io.imaged11.read_mask(mask_file) if mask_file else None
    shape = good.shape if good is not None else d["detector_shape"]
    if shape is None:
        msg = "the detector's shape is unknown (no mask, and none in the sparse file): give detector_mask"
        raise ValueError(msg)
    if good is not None and d["detector_shape"] is not None and good.shape != d["detector_shape"]:
        msg = f"detector mask {mask_file}: shape {good.shape}, frames {d['detector_shape']}"
        raise ValueError(msg)
    good = np.ones(shape, bool) if good is None else good
    corners = np.array([[0, 0], [0, shape[1] - 1], [shape[0] - 1, 0], [shape[0] - 1, shape[1] - 1]], np.float32)
    tth = pixel_angles(jnp.asarray(corners[:, 0]), jnp.asarray(corners[:, 1]), jnp.zeros(4), d["geom"])
    return good, mask_file, float(np.max(tth[:, 0]))


def stage_powder(
    analysisroot: str, sample: str, dataset: str, out: str | None = None, *, phases: str | dict | None = None,
    phase: str | None = None, parfile: str | None = None,
    instrument: str | None = None, omega: str | None = None, dty: str | None = None, monitor: str | None = None,
    detector_mask: str | None = None, tth_step: float = 0.005, n_eta: int = 360, min_coverage: float = 0.3, check: bool = False,
    command: str | None = None, origin: dict | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Export a dataset's sparse pixels, summed over every frame, as a powder pattern (with its (2theta, eta) cake).

    Not a stage of the indexer: a whole-sample pattern, e.g. for phase identification or a Rietveld or Le Bail fit
    elsewhere. Pixels are read as the indexer reads them (:func:`open_dataset`: distortion corrected, monitor
    normalised) and binned by their centre; each bin is divided by the solid angle of the measured pixels in it
    (:func:`anri.index.data.detector_cake`), giving the intensity per steradian per frame, with esds from the
    spread over eta (:func:`anri.index.data.powder_pattern`). No Lorentz or polarisation correction is made.

    The sparse data hold only pixels above the segmentation cut, so valleys between peaks where nearly every pixel
    was below it are censored, not zero: ``lit_fraction`` shows them; exclude them from a fit.

    Parameters
    ----------
    analysisroot, sample, dataset
        The dataset
    out
        Output file (default ``<sample>_<dataset>_powder.h5`` in the working directory); the pattern is also written
        beside it as ``.xye`` (:func:`write_xye`)
    phases, phase, parfile, instrument, omega, dty, monitor
        As :func:`stage_histogram`
    detector_mask
        Detector mask, non-zero for masked pixels (default: the parameter file's, else the DataSet's
        maskfile; none: every pixel measured)
    tth_step
        2theta bin width (deg), from 0 to the detector's largest 2theta
    n_eta
        eta bins over 360 deg (the esd is the spread over them)
    min_coverage
        The .xye file holds the bins whose ring is measured over at least this share of its solid angle
    check
        Only resolve and log the setup, write nothing, return ""
    command
        The command line, for the provenance
    origin
        Where the options came from, on the command line (:func:`anri.io.params.resolve`): "sources" and "text" (the
        parameter file's); None for a Python call (:func:`anri.io.params.record`)
    log
        Progress messages

    Returns
    -------
    str
        The file written
    """
    import anri.io

    from .data import detector_cake, pixel_cake, powder_pattern

    log, lines = recorder(log)
    options, sources, parameter_file = record(stage_powder, locals(), origin, skip=())
    d = open_dataset(analysisroot, sample, dataset, phases=phases, phase=phase, parfile=parfile,
                     instrument=instrument, omega=omega, dty=dty, monitor=monitor, intensity="none",
                     log=log)  # fmt: skip
    geom = d["geom"]
    good, mask_file, tth_max = _detector(d, detector_mask)
    n_t = int(np.ceil((tth_max + 0.1) / tth_step))
    with h5py.File(d["sparsefile"], "r") as h:
        n_frames = sum(len(h[g]["nnz"]) for g in d["groups"])
    log(f"powder pattern: 2theta 0 - {n_t * tth_step:.3f} deg in {n_t} bins of {tth_step:g}, {n_eta} eta bins; "
        f"{n_frames} frames; detector mask: {mask_file or 'none'}")  # fmt: skip
    if check:
        return ""

    t1 = time.perf_counter()
    Om, npx = detector_cake(good, geom, 0.0, tth_step, n_t, n_eta, d["spatial"])
    log(f"detector: {good.size} pixels, {(~good).mean() * 100:.1f}% masked, {Om.sum():.4g} sr measured "
        f"({time.perf_counter() - t1:.0f} s)")  # fmt: skip
    t1 = time.perf_counter()
    I, hits = pixel_cake(d["stream"](d["groups"]), geom, 0.0, tth_step, n_t, d["chunk"], n_eta, counts=True)
    log(f"pixels: {hits.sum():.4g}, intensity {I.sum():.4g} ({time.perf_counter() - t1:.0f} s)")
    pat = powder_pattern(I, Om, npx, hits, n_frames, 0.0, tth_step)

    out = out or f"{sample}_{dataset}_powder.h5"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    resolved = {"dataset_file": d["dsfile"], "sparsefile": d["sparsefile"], "parfile": d["parfile"],
                "phase": d["phase"], "wavelength": d["geo"]["wavelength"], "n_frames": n_frames, "tth_max": tth_max,
                "solid_angle_sr": float(Om.sum()), "spatial_correction": d["spatial_correction"],
                "detector_mask": mask_file}  # fmt: skip
    check_out(out, [d["dsfile"], d["sparsefile"], d["parfile"], mask_file])
    with h5py.File(out, "w") as h:
        write_provenance(h, "powder", None, options, resolved, command, sources, parameter_file)
        if d["parameter_text"] is not None:  # the geometry's parameter file, merged
            h["provenance"].attrs["geometry_file"] = d["parameter_text"]
        anri.io.phases.write(h, d["phases"])
        write_attrs(h.create_group("geometry"), d["pars"])  # wedge and chi in the goniometer
        write_gonio(h, d["gonio"])
        for k, v in pat.items():
            h[k] = v
        h["intensity"].attrs["units"] = "per sr per frame" + (f", normalised to the mean {monitor}" if monitor else "")
        g = h.create_group("cake")
        g.attrs["eta_edges_deg"] = np.linspace(-180.0, 180.0, n_eta + 1)
        for k, v in (("intensity", I), ("solid_angle", Om), ("n_pixels", npx), ("hits", hits)):
            g.create_dataset(k, data=np.asarray(v, np.float32), compression="lzf", chunks=True)
    xye = write_xye(out, min_coverage=min_coverage)
    write_results(out, {"total_intensity": float(I.sum()), "xye": xye})
    log(f"-> {out}, {xye}")
    write_log(out, lines)
    return out


def write_xye(powder_file: str, path: str | None = None, min_coverage: float = 0.3) -> str:
    """Write a powder stage file's pattern as three columns, 2theta (deg), intensity, esd, with a commented header.

    Parameters
    ----------
    powder_file
        A :func:`stage_powder` file
    path
        Output (default: the powder file's name with .xye)
    min_coverage
        Write the bins whose ring is measured over at least this share of its solid angle

    Returns
    -------
    str
        The file written
    """
    path = path or os.path.splitext(powder_file)[0] + ".xye"
    prov = read_provenance(powder_file)
    with h5py.File(powder_file, "r") as h:
        tth, y, s, cov = (h[k][()] for k in ("tth", "intensity", "sigma", "coverage"))
        units = h["intensity"].attrs["units"]
    keep = cov >= min_coverage
    header = (f"{os.path.basename(powder_file)} (id {prov['id']}): wavelength {prov['resolved']['wavelength']:.6f} A; "
              f"intensity {units}, esd from the spread over eta; bins with ring coverage >= {min_coverage:g}")  # fmt: skip
    np.savetxt(path, np.column_stack([tth[keep], y[keep], s[keep]]), fmt=["%.5f", "%.6g", "%.4g"], header=header)
    return path


# ------------------------------------------------------------------------------------- each phase's lattice (powder)
def stage_lattice(
    powder_file: str, out: str | None = None, *, select: str | None = None, tth_min: float | None = None,
    tth_max: float | None = None, min_coverage: float = 0.3, width: float = 0.01, scale_range: float = 0.02,
    background: int = 2, isolation: float = 4.0, command: str | None = None, origin: dict | None = None,
    log: Callable = print,
) -> str:  # fmt: skip
    """Fit each phase's lattice to a powder stage's pattern, and write it as a new CIF (theory page, lattice).

    Literature CIFs are approximate: run this before indexing, look at the fit, then point ``[phases]`` at the CIFs
    it wrote. The phases are those the powder stage recorded (their CIFs' text, from its provenance). Each phase's
    metric within its space group, its line widths, a free area per line and a Chebyshev background are fitted by
    least squares (:func:`anri.index.lattice.fit`): a scale grid per phase, widths coarse to fine, then all free.
    The lattice is the phase's mean in this sample (its mean elastic strain included), on the calibration's scale.
    Lines far from every other line then get their own position: their strains from the lattice show what one
    lattice cannot absorb.

    Parameters
    ----------
    powder_file
        A :func:`stage_powder` file
    out
        Output file (default: the powder file's name with ``_lattice``); the CIFs are written beside it as
        ``<out stem>_<phase>.cif`` (``.par`` for a phase with no CIF)
    select
        Comma-separated phases to fit (default: all the powder stage recorded)
    tth_min, tth_max
        2theta range fitted (degrees; default: from just below the first line, to the last bin measured)
    min_coverage
        Fit the bins whose ring is measured over at least this share of its solid angle
    width
        The lines' starting standard deviation (degrees 2theta); the start uses 8, 4 and 2 times it
    scale_range
        Each phase's scale is searched within 1 +- this of its CIF's
    background
        Degree of the Chebyshev background
    isolation
        Lines farther than this many widths from every other line get a line strain
    command
        The command line, for the provenance
    origin
        Where the options came from, on the command line (:func:`anri.io.params.resolve`); None for a Python call
    log
        Progress messages

    Returns
    -------
    str
        The file written
    """
    import tempfile

    import anri.io

    from .lattice import LEVELS, fit, lines, two_theta

    log, lines_logged = recorder(log)
    options, sources, parameter_file = record(stage_lattice, locals(), origin, skip=("powder_file",))
    prov = read_provenance(powder_file)
    if prov["stage"] != "powder":
        raise ValueError(f"{powder_file} is a {prov['stage']} stage file, not a powder one")
    wl = float(prov["resolved"]["wavelength"])
    with h5py.File(powder_file, "r") as h:
        recorded = anri.io.phases.read(h)
        tth, y, sig, cov = (h[k][()] for k in ("tth", "intensity", "sigma", "coverage"))
    names = list(recorded) if select is None else [n.strip() for n in select.split(",") if n.strip()]
    missing = [n for n in names if n not in recorded]
    if missing or not names:
        raise ValueError(f"phases {missing or names} are not among those {powder_file} recorded: {list(recorded)}")
    keep = (cov >= min_coverage) & (sig > 0)
    t_hi = float(tth_max) if tth_max is not None else float(tth[keep].max())
    start = {}
    for n in names:
        start[n] = lines(recorded[n]["lattice"], recorded[n]["space_group"], wl, t_hi * (1 + scale_range) + 1.0)
        start[n]["lattice"] = recorded[n]["lattice"]
    first = min(float(two_theta(start[n]["p"], start[n]["q"][0], wl)) for n in names)
    t_lo = float(tth_min) if tth_min is not None else first * (1 - scale_range) - 3 * LEVELS[0] * width
    keep &= (tth >= t_lo) & (tth <= t_hi)
    log(f"phases {names} at wavelength {wl:.6f} A; {keep.sum()} bins from {t_lo:.3f} to {t_hi:.3f} deg "
        f"(coverage >= {min_coverage:g})")  # fmt: skip
    for n in names:
        log(f"  {n} ({recorded[n]['kind']} {recorded[n]['file']}): space group {recorded[n]['space_group']}, "
            f"lattice {np.round(recorded[n]['lattice'], 6).tolist()}")  # fmt: skip
    res = fit(tth[keep], y[keep], sig[keep], start, wl, width, scale_range, background, isolation, log=log)

    out = out or os.path.splitext(powder_file)[0] + "_lattice.h5"
    stem = os.path.splitext(out)[0]
    check_out(out, chain(powder_file))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    written = {}
    for n, r in res["phases"].items():
        ph = recorded[n]
        ppm = (r["lattice"] / ph["lattice"] - 1) * 1e6
        log(f"{n}: lattice {np.round(r['lattice'], 6).tolist()}, esd {np.round(r['lattice_esd'], 6).tolist()} "
            f"(0: fixed by the space group); change from the CIF's (ppm) {np.round(ppm).tolist()}")  # fmt: skip
        st = r["strain"][r["isolated"]]
        if len(st):
            log(f"  line strains of {len(st)} isolated lines (1e-5): rms {np.sqrt(np.mean(st**2)) * 1e5:.1f}, "
                f"largest {np.abs(st).max() * 1e5:.1f}")  # fmt: skip
        if ph["kind"] == "cif":
            with tempfile.TemporaryDirectory() as tmp:
                src = os.path.join(tmp, f"{n}.cif")
                with open(src, "w") as f:
                    f.write(ph["text"])
                written[n] = anri.io.phases.write_cif(
                    src, f"{stem}_{n}.cif", r["lattice"],
                    f"written by anri from {ph['file']} (sha256 {ph['sha256']}), lattice fitted by {os.path.abspath(out)}",
                )  # fmt: skip
        else:
            written[n] = f"{stem}_{n}.par"
            anri.io.imaged11.write_par(written[n], anri.io.imaged11.cell_from_lattice(r["lattice"], ph["space_group"]))
    resolved = {"wavelength": wl, "tth_min": t_lo, "tth_max": t_hi, "n_bins": int(keep.sum()), "phases": names,
                "chi2": res["chi2"], "n_free": res["n_free"],
                "steps": [f"{s[0]}: {s[1]} iterations{'' if s[2] else ', not converged'}" for s in res["steps"]]}  # fmt: skip
    with h5py.File(out, "w") as h:
        write_provenance(h, "lattice", powder_file, options, resolved, command, sources, parameter_file)
        anri.io.phases.write(h, {n: recorded[n] for n in names})
        for k, v in (("tth", tth[keep]), ("intensity", y[keep]), ("sigma", sig[keep]), ("model", res["mu"]),
                     ("background", res["background"])):  # fmt: skip
            h[k] = v
        for n, r in res["phases"].items():
            g = h.create_group(f"phases/{n}")
            for k in ("lattice", "lattice_esd", "lattice_start", "scale", "widths", "widths_esd"):
                g.attrs[k] = r[k]
            g.attrs["file"] = os.path.abspath(written[n])
            for k in ("hkl", "multiplicity", "tth", "sigma", "area", "area_esd", "isolated", "tth_free", "strain",
                      "strain_esd"):  # fmt: skip
                g[k] = r[k]
    table = "\n".join(f'{n} = "{os.path.abspath(written[n])}"' for n in names)
    write_results(out, {**{f"{n}_lattice": r["lattice"] for n, r in res["phases"].items()},
                        "files": [os.path.abspath(written[n]) for n in names]})  # fmt: skip
    log(f"-> {out}; to index with the fitted lattices, the parameter file's table:\n[phases]\n{table}")
    write_log(out, lines_logged)
    return out


# ------------------------------------------------------------------------------------------ phase map (no orientations)
PHASE_MIN_COVERAGE = 0.05  # rings recorded over less than this share (mean_coverage) are left out of the phase map


def stage_phases(
    analysisroot: str, sample: str, dataset: str, out: str | None = None, *, phases: str | dict | None = None,
    parfile: str | None = None,
    instrument: str | None = None, omega: str | None = None, dty: str | None = None, monitor: str | None = None, dty_source: str = "dataset",
    detector_mask: str | None = None, tth_tol: float | None = None, tth_max: float | None = None,
    ring_merge: float = 1e-4, pol_factor: float | None = None, intensity: str = INTENSITY[0], omega_bin: float | None = None,
    y0: float | None = None, grid_pad: float = 0.0, mask: str | None = None, max_iter: int | None = MAX_ITER,
    rtol: float = RTOL, check: bool = False, command: str | None = None, origin: dict | None = None,
    log: Callable = print,
) -> str:  # fmt: skip
    """Map each phase's volume in every voxel without orientations, from its rings (theory page, phases).

    Not a stage of the indexer's chain: it reads the dataset, as :func:`stage_histogram` does, a scan over 180 or 360
    deg of omega (each Friedel pair crosses once per half turn). The pixels are binned
    into windows around every phase's rings, by omega bin and dty row, summed over eta and divided by their Lorentz x
    polarisation factor (:func:`anri.index.phases.sinogram`); over a turn a voxel then puts the same light into each
    window whatever its orientation (ph-turn). The volumes are fitted by MLEM (:func:`anri.index.phases.fit`), each
    phase's light per unit volume from its structure (:func:`anri.index.phases.templates`). Compare its maps with the
    indexer's (:func:`anri.index.diagnostics.phase_maps`) to find grains, or phases, the indexer missed.

    Parameters
    ----------
    analysisroot, sample, dataset
        The dataset
    out
        Output file (default ``<sample>_<dataset>_phases.h5`` in the working directory)
    phases
        Every phase to map, name to CIF, the main phase first (its rings set the windows' widths): as
        :func:`stage_histogram`'s. A phase without a CIF (a ``.par``) takes
        ``|F|^2 = 1`` per reflection, which makes its volume meaningless beside the others' (logged)
    parfile, instrument, omega, dty, monitor, dty_source, detector_mask, ring_merge, pol_factor, intensity
        As :func:`stage_histogram`
    tth_tol
        Half-width of each ring's window (deg). Default: measured on the first phase's rings (as the histogram
        stage), and their median for the other phases' rings
    tth_max
        Rings up to this 2theta (deg; default: the detector's largest). Rings recorded over less than
        ``PHASE_MIN_COVERAGE`` of their expected share are left out
    omega_bin
        Omega bin width (deg; default: the frames' step)
    y0
        dty where the rotation axis is in the beam (default: minus the parameter file's offset on dty, as the fit's
        rule, :func:`anri.index.axis.resolve`; not measured here: give the fit's)
    grid_pad
        Widen the voxel grid by this on every side (sample units, :func:`anri.index.mask.voxel_grid`): the histogram
        stage's grid for the same value, so that the indexer's maps compare voxel by voxel (rows are not summed: a
        histogram of ``gridstep`` > 1 is on another grid)
    mask
        The sample: a mask file (:func:`anri.index.mask.load_mask`, as the fit stage's ``mask``); only its voxels are
        fitted, the others hold no volume, so no light goes to air. None: every voxel of the grid
    max_iter, rtol
        The MLEM's cap and stopping rule (:func:`anri.index.occupancy.squarem`)
    check
        Only resolve and log the setup (phases, rings, windows), write nothing, return ""
    command, log
        As :func:`stage_histogram`

    Returns
    -------
    str
        The file written: each phase's volume ("rho" [n_p, n, n], reconstruction order) and volume fraction
        ("fraction"), the windows and templates, the sinogram ("S") and the model ("model") [n_w, n_o, n_k], and per
        window the share of the light through each voxel the model leaves out ("unexplained" [n_w, n, n])
    """
    import anri.io
    from anri.crystal.structure import reflections, rings
    from anri.diffract.scatter import ds_to_tth
    from anri.geom.scan import recon_positions
    from anri.maths.utils import float64

    from . import phases as ph
    from .axis import resolve
    from .data import detector_coverage, dty_offsets, ring_profile
    from .mask import load_mask
    from .occupancy import convergence_message

    log, lines = recorder(log)
    options, sources, parameter_file = record(stage_phases, locals(), origin, skip=())
    d = open_dataset(analysisroot, sample, dataset, phases=phases, parfile=parfile,
                     instrument=instrument, omega=omega, dty=dty, monitor=monitor,
                     dty_source=dty_source, pol_factor=pol_factor, intensity=intensity, log=log)  # fmt: skip
    names = list(d["phases"])
    sc, geom, stream, ds = d["scan"], d["geom"], d["stream"], d["ds"]
    wl = float(d["geo"]["wavelength"])
    good, mask_file, tth_det = _detector(d, detector_mask)
    tth_top = min(tth_det, tth_max) if tth_max is not None else tth_det

    # each phase's rings up to tth_top: reflections, |F|^2 (electrons^2 per cell), cell volume
    table: list[dict] = []  # per phase: name, rings (tth, n, F2), cell volume, CIF; later tol, cbar, window
    for name, phase in d["phases"].items():
        lp = phase["lattice"]
        with float64():
            ds_top = 2.0 * np.sin(np.radians(tth_top / 2.0)) / wl
        refl = reflections(lp, phase["space_group"], wl, ds_top)
        ring, ring_ds = rings(refl["ds"], ring_merge)
        f2 = anri.io.phases.structure_factors(phase, refl["hkl"], wl)
        n_r = np.bincount(ring, minlength=len(ring_ds))
        f2_r = np.bincount(ring, weights=f2, minlength=len(ring_ds)) / np.maximum(n_r, 1)
        with float64():
            tth = np.asarray(ds_to_tth(ring_ds, wl))
        ca, cb, cg = np.cos(np.radians(lp[3:]))
        vol = float(np.prod(lp[:3]) * np.sqrt(1 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg))
        table.append({"name": name, "tth": tth, "n": n_r, "F2": f2_r, "volume": vol, "file": phase["file"]})
        log(f"phase {name}: cell {vol:.4g} A^3; {len(tth)} rings below 2theta {tth_top:.3f} deg; |F|^2 "
            + ("from its CIF" if phase["kind"] == "cif" else "= 1 (no CIF: its volume is not comparable to the others')"))  # fmt: skip

    # the windows' half-widths: measured on the first phase's rings, their median for the others
    if tth_tol is None:
        t1 = time.perf_counter()
        off, hw = ring_profile(stream(sample_groups(d["groups"])), geom, table[0]["tth"], d["chunk"])
        tol0 = np.abs(off) + hw
        tols = [tol0] + [np.full(len(t["tth"]), float(np.median(tol0))) for t in table[1:]]
        log(f"ring widths of {names[0]} ({time.perf_counter() - t1:.0f} s): tolerance " +
            ", ".join(f"{v:.3f}" for v in tol0) + f" deg; the other phases' rings take the median, {np.median(tol0):.3f}")  # fmt: skip
    else:
        tols = [np.full(len(t["tth"]), float(tth_tol)) for t in table]
    for t, tol in zip(table, tols):
        cov = detector_coverage(good, geom, t["tth"], tol, 1.0, 360, d["spatial"])
        t["cbar"] = ph.mean_coverage(cov)
        keep = t["cbar"] >= PHASE_MIN_COVERAGE
        for k in ("tth", "n", "F2", "cbar"):
            t[k] = t[k][keep]
        t["tol"] = tol[keep]
    lo, hi, which = ph.windows([t["tth"] for t in table], [t["tol"] for t in table])
    for t, w in zip(table, which):
        t["window"] = w
    M = ph.templates([t["n"] for t in table], [t["F2"] for t in table], [t["cbar"] for t in table],
                     [t["volume"] for t in table], which, len(lo))  # fmt: skip
    for i in range(len(lo)):
        held = [f"{t['name']} {t['tth'][j]:.3f}" for t in table for j in np.flatnonzero(t["window"] == i)]
        log(f"window {i}: 2theta {lo[i]:.3f} - {hi[i]:.3f}: " + ", ".join(held))
    b_o = float(omega_bin) if omega_bin is not None else float(sc["omega_step"])
    n_o = round(sc["n_o"] * sc["b_o"] / b_o)
    n_k = sc["n_rows"]
    turns = n_o * b_o / 180.0  # ph-turn holds over 180 or 360 deg (each Friedel pair crosses once per half turn)
    if round(turns) < 1 or abs(turns - round(turns)) > 1e-3 or round(turns) > 2:
        msg = f"omega covers {n_o * b_o:.4g} deg in {n_o} bins of {b_o:g}: the phase map needs 180 or 360 deg"
        raise ValueError(msg)
    log(f"sinogram: {len(lo)} windows x {n_o} omega bins of {b_o:g} deg x {n_k} rows "
        f"({len(lo) * n_o * n_k * 4 / 1e9:.2f} GB)")  # fmt: skip
    if check:
        return ""

    t1 = time.perf_counter()
    S = ph.sinogram(stream(d["groups"]), geom, lo, hi, sc["om0"], b_o, n_o, n_k, d["chunk"])
    log(f"sinogram: {time.perf_counter() - t1:.0f} s; per window " + ", ".join(f"{v:.3g}" for v in S.sum((1, 2))))
    ddty, expo = np.zeros((n_k, n_o)), np.ones((n_k, n_o))
    fdty = d["frame_dty"]
    if fdty is not None:  # fly and helical scans: where the beam really was, per row and omega bin
        ddty, expo = dty_offsets(fdty, ds["omega"], ds["ybinedges"], 1, sc["om0"], b_o, n_o, sc["dty0"], sc["ystep"],
                                 fdty if dty_source == "frames" else ds["dty"], return_exposure=True)  # fmt: skip
    # the rule of the fit (anri.index.axis.resolve), without a measurement: the 2theta windows have no Friedel pairs
    Y0, y0_source, _ = resolve(y0, ds["y0"], None)
    # the histogram stage's grid (y0 only sizes it), so the indexer's maps compare voxel by voxel
    y0_grid = ds["y0"] if ds["y0"] is not None else sc["dty0"] + 0.5 * (sc["n_rows"] - 1) * sc["ystep"]
    NR = voxel_grid(sc, y0_grid, grid_pad)
    pos = np.asarray(recon_positions(NR, sc["ystep"]), np.float32)
    sel = np.ones(NR * NR, bool) if mask is None else load_mask(mask, NR, sc["ystep"], log).ravel()
    om = sc["om0"] + (np.arange(n_o) + 0.5) * b_o
    geo = (np.asarray(geom["k_in_lab"]), set_y0({}, d["gonio"], Y0)["frame"], sc["dty0"], sc["ystep"])
    scale = (b_o / 360.0) * np.asarray(expo).T  # [n_o, n_k]
    log(f"voxels: {NR} x {NR} of {sc['ystep']:.6g}, {sel.sum()} fitted ({mask or 'no mask'}); y0 {Y0:.6g}")
    rho_s, mu, info = ph.fit(S, M, scale, pos[sel], om, np.asarray(ddty).T, geo, max_iter, rtol, log)
    log(convergence_message("phase MLEM", info, rtol) + f": {info['seconds']:.0f} s")
    rho = np.zeros((len(table), NR * NR), rho_s.dtype)  # no volume outside the mask
    rho[:, sel] = rho_s
    unexp = np.zeros((len(lo), NR * NR), np.float32)
    unexp[:, sel] = ph.unexplained(S, mu, pos[sel], om, np.asarray(ddty).T, geo)
    tot = rho.sum(0)
    frac = np.where(tot > 0, rho / np.maximum(tot, 1e-30), 0.0)
    share = {t["name"]: float(r.sum() / max(rho.sum(), 1e-30)) for t, r in zip(table, rho)}
    left = 1.0 - mu.sum((1, 2)) / np.maximum(S.sum((1, 2)), 1e-30)
    log("volume shares: " + ", ".join(f"{k} {v:.4f}" for k, v in share.items()))
    log("light the model leaves out, per window: " + ", ".join(f"{i}: {v:+.3f}" for i, v in enumerate(left)))

    out = out or f"{sample}_{dataset}_phases.h5"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    resolved = {"dataset_file": d["dsfile"], "sparsefile": d["sparsefile"], "parfile": d["parfile"],
                "phases": names, "wavelength": wl, "tth_max": tth_top, "omega_bin": b_o, "n_omega": n_o,
                "y0": Y0, "y0_source": y0_source, "voxels": NR, "voxel_size": sc["ystep"], "iterations": info["iterations"],
                "converged": bool(info["converged"]), "detector_mask": mask_file}  # fmt: skip
    check_out(out, [d["dsfile"], d["sparsefile"], d["parfile"], mask_file, mask, *(t["file"] for t in table)])
    with h5py.File(out, "w") as h:
        write_provenance(h, "phases", None, options, resolved, command, sources, parameter_file)
        if d["parameter_text"] is not None:  # the geometry's parameter file, merged
            h["provenance"].attrs["geometry_file"] = d["parameter_text"]
        anri.io.phases.write(h, d["phases"])
        write_attrs(h.create_group("geometry"), d["pars"])  # wedge and chi in the goniometer
        write_gonio(h, d["gonio"])
        h["window_lo"], h["window_hi"], h["M"] = lo, hi, M
        for t in table:
            g = h.create_group(f"phase/{t['name']}")
            for k in ("tth", "tol", "n", "F2", "cbar", "window"):
                g[k] = np.asarray(t[k])
            g.attrs["volume"] = t["volume"]
            g.attrs["file"] = t["file"]
        h["rho"] = rho.reshape(len(table), NR, NR)
        h["fraction"] = frac.reshape(len(table), NR, NR)
        h["unexplained"] = unexp.reshape(len(lo), NR, NR)
        h["mask"] = sel.reshape(NR, NR)
        h.create_dataset("S", data=S.astype(np.float32), compression="lzf", chunks=True)
        h.create_dataset("model", data=mu.astype(np.float32), compression="lzf", chunks=True)
    write_results(out, {**{f"share_{k}": v for k, v in share.items()}, "unexplained_max": float(left.max())})
    log(f"-> {out}")
    write_log(out, lines)
    return out


# ------------------------------------------------------------------------------------------------------------ 2. search
def stage_search(
    histogram_file: str, out: str | None = None, *, grid: float | None = None, max_chance: float = 0.5,
    lit: float = 1.0, etacut: float = 0.2, lit_alpha: float = LIT_ALPHA, command: str | None = None,
    origin: dict | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Score every orientation of a grid over the fundamental zone by its completeness in the lit map.

    The cut on completeness is the filter's (:func:`stage_filter`), chosen from what this stage writes.

    Parameters
    ----------
    histogram_file
        From :func:`stage_histogram`
    out
        Output file (default: the input's name with ``_search``)
    grid
        Orientation grid step, deg (default: the coarsest of 3, 2.5, 2, 1.5, 1 whose chance completeness is at most
        max_chance)
    max_chance
        Chance completeness allowed by the automatic grid
    lit
        Lit threshold, x the median non-empty bin (sparse histograms)
    lit_alpha
        Raw histograms: a bin is lit when a count as high has less than this probability under its background alone
        (:func:`anri.index.search.lit_map`)
    etacut
        Use reflections with ``|sin eta|`` above this (here and in the later stages)
    command, log
        See :func:`stage_histogram`
    origin
        Where the options came from, on the command line (:func:`anri.io.params.resolve`): "sources" and "text" (the
        parameter file's); None for a Python call (:func:`anri.io.params.record`)

    Returns
    -------
    str
        The file written
    """
    import anri.crystal

    from .search import choose_grid, completeness_levels, completeness_of

    log, lines = recorder(log)
    options, sources, parameter_file = record(stage_search, locals(), origin, skip=("histogram_file",))
    d = load_histogram(histogram_file)
    lm = lit_map(d["H_lit"], d["scan"], d["n_rings"], lit, etacut, d["bg_lit"], lit_alpha)
    step = grid if grid is not None else choose_grid(d["ops"], d["B"], d["rings"], d["geom"], lm, max_chance, log=log)
    U_grid, delta = anri.crystal.orientation.orientation_grid(step, d["ops"])
    t1 = time.perf_counter()
    comp = completeness_of(U_grid, delta, d["B"], d["rings"], d["geom"], lm)
    chance, halfway = completeness_levels(comp)
    log(f"grid {step} deg{'' if grid is not None else ' (auto)'}: {len(U_grid)} orientations, up to {delta:.2f} deg "
        f"from the truth; completeness {time.perf_counter() - t1:.1f} s: median (chance) {chance:.2f}, 99th "
        f"{np.percentile(comp, 99):.2f}, max {comp.max():.2f}, halfway {halfway:.2f}")  # fmt: skip
    out = stage_path(histogram_file, "search", out)
    check_out(out, chain(histogram_file))
    with h5py.File(out, "w") as h:
        write_provenance(h, "search", histogram_file, options, {"grid_step": step, "grid_auto": grid is None,
                                                                 "grid_worst_case_deg": delta}, command, sources, parameter_file)  # fmt: skip
        h["U_grid"] = np.asarray(U_grid)
        h["completeness"] = np.asarray(comp)
    write_results(out, {"orientations": len(U_grid), "chance_completeness": chance, "completeness_halfway": halfway})
    log(f"-> {out}")
    write_log(out, lines)
    return out


# ------------------------------------------------------------------------------------------------------------ 3. filter
def stage_filter(
    search_file: str, out: str | None = None, *, min_comp: float | None = None, min_lr: float = 25.0, keep: int = 100000, censor: float | None = None, max_iter: int | None = MAX_ITER,
    rtol: float = RTOL, command: str | None = None, origin: dict | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Choose the orientations for the fit, by a global orientation fit to the row-summed data.

    Every orientation above min_comp is fitted, and those whose likelihood ratio is above min_lr are kept. Writes the orientations kept, and every orientation fitted with its likelihood ratio, so that
    :func:`anri.index.orientations.select_by_likelihood` can redo the choice for other min_lr and keep without fitting
    again.

    Parameters
    ----------
    search_file
        From :func:`stage_search`
    out
        Output file (default: the input's name with ``_filter``)
    min_comp
        Completeness needed to be fitted. Default: the chance level (the grid's median completeness; raising it drops
        decoys, and small grains, whose completeness is lower). When no orientation is above chance (light nearly
        everywhere), every orientation is fitted
    min_lr
        Likelihood ratio needed to keep an orientation (about 5 sigma at 25)
    keep
        At most this many orientations, the most likely first
    censor
        Counts per histogram bin below which an empty bin agrees with the model (every pixel in it was below the
        segmentation cut). Default: measured, the least a spot can hold and go unrecorded
        (:func:`anri.index.occupancy.censor_level`: ImageD11's 3 pixels per spot x the smallest recorded pixel); give
        pixels_in_spot x that pixel for another segmentation. 0: empty bins are zeros (plain Poisson)
    max_iter
        At most this many SQUAREM iterations in the global orientation fit, and in the fit stage's refinement rounds
        (the same fit): a guard on cost; None: until converged, which a boundary tail can make thousands (theory
        page, likelihood: a cap reached first is a filter)
    rtol
        The global fit stops once the estimated deviance still to fall is at most this times the deviance, and the
        deviance's fall over an iteration too, twice running (:func:`anri.index.occupancy.squarem`; theory page,
        likelihood: lik-scale); also the fit stage's refinement rounds
    command, log
        See :func:`stage_histogram`
    origin
        Where the options came from, on the command line (:func:`anri.io.params.resolve`): "sources" and "text" (the
        parameter file's); None for a Python call (:func:`anri.io.params.record`)

    Returns
    -------
    str
        The file written
    """
    from . import orientations

    log, lines = recorder(log)
    options, sources, parameter_file = record(stage_filter, locals(), origin, skip=("search_file",))
    s_prov = read_provenance(search_file)
    so, sr = s_prov["options"], s_prov["results"]
    hist_file = upstream(search_file, "histogram")
    d = load_histogram(hist_file, etacut=so["etacut"])
    censor = _censor(d, censor, log)
    with h5py.File(search_file, "r") as h:
        U_grid, comp = h["U_grid"][()], h["completeness"][()]
    t1 = time.perf_counter()
    min_comp_used = sr["chance_completeness"] if min_comp is None else min_comp
    fitted = np.flatnonzero(comp > min_comp_used)
    if min_comp is None and len(fitted) == 0:  # nothing above chance: the lit map cannot rank (many small grains)
        fitted = np.arange(len(comp))
        log(f"no orientation's completeness is above chance ({min_comp_used:.2f}): the lit map cannot tell "
            f"orientations apart (light nearly everywhere: many small grains); all {len(comp)} are fitted and the "
            "likelihood ratio chooses")  # fmt: skip
    sc = d["scan"]
    data = d["H"].reshape(-1, sc["n_rows"]).sum(1)
    bg = None if d["bg"] is None else d["bg"].reshape(-1, sc["n_rows"]).sum(1)  # raw frames: as the data
    bins_o = (*scan_bins(sc), sc["om0"])
    _, lr = orientations.fit(data, U_grid[fitted], d["B"], d["rings"], d["geom"], bins_o, so["etacut"],
                             n_iter=max_iter, log=log, censor=censor, rtol=rtol, bg=bg)  # fmt: skip
    kept = select_by_likelihood(fitted, lr, min_lr, keep)
    n_above = int(np.sum(lr > min_lr))
    log(f"orientation fit of the {len(fitted)} above chance ({time.perf_counter() - t1:.0f} s): {n_above} with "
        f"likelihood ratio > {min_lr:g}" + (f", the top {keep} kept" if n_above > keep else ", all kept"))  # fmt: skip
    out = stage_path(search_file, "filter", out)
    check_out(out, chain(search_file))
    with h5py.File(out, "w") as h:
        iterations = "until converged" if max_iter is None else max_iter  # marks a filter that records its cap
        write_provenance(h, "filter", search_file, options, {"min_comp_used": min_comp_used, "censor_used": censor,
                                                             "iterations": iterations}, command, sources, parameter_file)  # fmt: skip
        h["kept"] = np.asarray(kept)
        h["U"] = np.asarray(U_grid[kept])
        h["completeness"] = np.asarray(comp[kept])
        h["fitted"] = np.asarray(fitted)  # grid indices of every orientation fitted, and their likelihood ratios
        h["likelihood_ratio"] = np.asarray(lr)
    write_results(out, {"orientations_kept": len(kept)})
    log(f"-> {out}")
    write_log(out, lines)
    return out


# --------------------------------------------------------------------------------------------------------------- 4. fit
def stage_fit(
    filter_file: str, out: str | None = None, *, y0: float | str | None = None, drift: str | None = None,
    cand: int = 128, max_iter: int | None = MAX_ITER, rtol: float = RTOL, price_rounds: int | None = 1, price_eps: float = 1e-4,
    refine_to: float = 0.3, levels: int = 1, min_share: float = 0.01, per_voxel: int = 16, beam: float = 0.0,
    mask: str | None = "disc", pad: float = 0.0, absorption: bool = True, mu: float | None = None,
    block_gb: float = 1.0, censor: float | None = None, save_model: bool = False, command: str | None = None, origin: dict | None = None,
    log: Callable = print, callback: Callable | None = None,
) -> str:  # fmt: skip
    """Fit each voxel's occupancy of orientations, coarse to fine in orientation and space (:mod:`anri.index.local`).

    1. The filter's orientations are refined on the row-summed data, without tomography, until their worst-case
       error is at most refine_to (:func:`anri.index.local.refine`): a coarser orientation puts its spots in the
       wrong bins of the 1 degree histogram.
    2. Level 0 picks each voxel's cand best orientations among all of them and fits by MLEM, on voxels about
       R x the worst case wide (R the mask's radius, :func:`anri.index.local.level_rows`).
    3. Each of the next levels subdivides the orientations by 3 and the voxels down to the dty step: each voxel's
       orientations holding at least min_share of it (at most per_voxel) are replaced by their 27 children, each
       finer voxel fits the children of its 3 x 3 coarser neighbourhood, from their parents' occupancy / 27.

    ``refine_to=0, levels=0`` is a plain fit of the filter's (grid) orientations on the dty step, as a calibration
    needs (:func:`anri.calib.stages.load_inputs`).

    Parameters
    ----------
    filter_file
        From :func:`stage_filter`
    out
        Output file (default: the input's name with ``_fit``)
    y0
        dty where the rotation axis is in the beam: this number; None: minus the parameter file's offset on dty, else
        measured; "measure": measured whatever the parameter file says (:func:`anri.index.axis.resolve`; measured by
        :func:`anri.index.axis.measure`: the Friedel pairs of a full turn, else the sample's edges). The file records
        which (``y0_source``) and the measured value (``y0_measured``, ``python -m anri.calib params`` writes it into
        the block)
    drift
        "pairs": follow the sample's drift against the rotation axis, measured per dty row from the Friedel pairs
        (:mod:`anri.index.axis`: the part odd about the time row y0 was measured) and smoothed over 31 rows
        (:func:`anri.index.axis.measure`); None: no drift. The log reports how smooth the rows' own values are and
        where they jump (:func:`anri.index.axis.roughness`)
    cand
        Candidate orientations per voxel
    max_iter
        At most this many SQUAREM iterations (3 MLEM updates each) at each level and after each pricing round: a
        guard on cost; None: until converged. A level that reaches a cap before converging is
        logged as not converged: stopping early is a filter (theory page, likelihood). The refinement rounds take
        the filter's cap and rtol (:func:`stage_filter`'s max_iter, rtol)
    rtol
        Each level's MLEM stops once the estimated deviance still to fall is at most this times the deviance, and the
        deviance's fall over an iteration too, twice running (:func:`anri.index.occupancy.squarem`)
    price_rounds
        At the last level, price every orientation in every voxel after the fit, add the violators and refit, up to
        this many times, then price once more (:func:`anri.index.occupancy.price`): the log says whether the fit is the
        maximum likelihood over every orientation of the last level (theory page, coarse to fine). 0: the
        certificate only; None: no pricing. Each pass costs about a candidate pass over the fine voxels
    price_eps
        The certificate's precision: no orientation outside the candidates could lower the deviance by more than
        2 price_eps per photon it explains (:func:`anri.index.occupancy.price`)
    refine_to
        Worst-case orientation error (deg) to refine the filter's orientations to before any voxel is fitted; 0: not
        refined
    levels
        Levels after the first, each subdividing the orientations by 3 (a 1 deg grid, refined to 0.29 deg, then 1
        level: 0.096 deg)
    min_share, per_voxel
        At each level after the first, a voxel's orientations holding at least min_share of its occupancy, at most
        per_voxel, are subdivided (:func:`anri.index.local.kept`)
    beam
        FWHM of the beam across dty, as dty: each voxel is spread over the rows by this Gaussian profile integrated
        over the voxel. 0: linearly over the 2 nearest rows (close to a beam of FWHM = the dty step)
    mask
        Fit only the voxels in a sample mask: "disc" (the voxels the scan sees from every direction, grown by pad;
        over a full turn out to the scan's farther end, so a half-sample scan's whole sample,
        :func:`~anri.index.mask.disc_mask`), "auto" (the sample's support in the projections, wherever the beam
        reaches it, :func:`~anri.index.mask.support_mask`), a .npy file of [NR, NR] booleans in reconstruction order,
        or None for every voxel
    pad
        With mask "disc": grow the disc by this (sample units), for a sample a little larger than it
    absorption
        Model absorption along the incoming and diffracted paths (:func:`anri.geom.paths.transmission`) whenever mu
        is known: from the phase's CIF in the histogram stage (:func:`anri.io.phases.attenuation`) or given. The sample's
        shape is the mask (a disc is the wrong shape for a sample that does not fill it: give its mask). The
        occupancies are then free of absorption
    mu
        Linear attenuation coefficient (1 / sample units, e.g. 1/um), instead of the CIF's
    block_gb
        Memory for one block of voxels' system entries (GB)
    censor
        See :func:`stage_filter`
    save_model
        Also save the fitted histogram ("model", as large as the data), e.g. to compare it with the data bin by bin
    command, log
        See :func:`stage_histogram`
    origin
        Where the options came from, on the command line (:func:`anri.io.params.resolve`): "sources" and "text" (the
        parameter file's); None for a Python call (:func:`anri.io.params.record`)
    callback
        Called after each MLEM iteration of the last level, see :func:`anri.index.occupancy.fit_occupancy` (not
        recorded in the provenance)

    Returns
    -------
    str
        The file written: occupancies ("f", "cand") of every voxel, the orientations ("U"), the mask, the voxels'
        positions, and per dty row the data and fitted intensity
    """
    from . import local
    from .data import coarsen_rows, coarsen_scan
    from .occupancy import beam_rows, beam_table, coarse_positions, fit_occupancy, inherit_candidates
    from .search import predictions

    if levels < 0:
        msg = f"levels must be at least 0, not {levels}"
        raise ValueError(msg)
    log, lines = recorder(log)
    options, sources, parameter_file = record(stage_fit, locals(), origin, skip=("filter_file",))
    s = _fit_setup(filter_file, y0, beam, mask, pad, absorption, mu, log, drift=drift)
    sres = read_provenance(upstream(filter_file, "search"))["resolved"]
    f_prov = read_provenance(filter_file)
    fo = f_prov["options"]
    filter_cap, filter_rtol = _filter_fit(f_prov, filter_file)
    step, worst = float(sres["grid_step"]), float(sres["grid_worst_case_deg"])
    U, comp = s["U"], s["comp"]
    d, sc = s["d"], s["d"]["scan"]
    censor = _censor(d, censor, log)
    if refine_to > 0:
        data = d["H"].reshape(-1, sc["n_rows"]).sum(1)
        bg = None if d["bg"] is None else d["bg"].reshape(-1, sc["n_rows"]).sum(1)
        bins_o = (*scan_bins(sc), sc["om0"])
        U, comp, step, worst = local.refine(data, U, comp, step, worst, refine_to, s["B"], s["rings"], s["geom"],
                                            bins_o, s["etacut"], fo["min_lr"], fo["keep"], censor, filter_cap, log,
                                            rtol=filter_rtol, bg=bg)  # fmt: skip
    pos = np.asarray(s["pos"][s["sel"]], np.float32)
    radius = float(np.hypot(pos[:, 0], pos[:, 1]).max())
    rows = local.level_rows(radius, worst, s["YSTEP"], levels)
    log("levels: " + ", ".join(f"{worst / 3**k:.3g} deg on {g * s['YSTEP']:.3g} (sample units)"
                                for k, g in enumerate(rows)) + f"; radius {radius:.4g}")  # fmt: skip
    if radius * np.radians(worst / 3**levels) > 1.5 * s["YSTEP"]:
        log(f"warning: the last level's orientations ({worst / 3**levels:.3g} deg) move a voxel at the radius by "
            f"more than the dty step: add a level (a smaller refine_to crowds the candidates)")  # fmt: skip
    ring_j, block = s["rings"]["ring_j"], block_gb * 1e9
    prev = None
    f_m = cand_m = model = None
    for k, g in enumerate(rows):
        t0 = time.perf_counter()
        last = k == len(rows) - 1
        bg_k = d["bg"]  # raw frames: the background, rows summed as the data
        if g == 1:
            H_k, scan_k, pos_k, sat = s["H"], s["scan"], pos, s["saturated"]
        else:  # rows summed in groups of g: the saturated bins' indices do not apply
            H_k, scan_k, sat = coarsen_rows(s["H"], s["scan"]["n_rows"], g)[0], coarsen_scan(s["scan"], g), None
            bg_k = None if bg_k is None else coarsen_rows(bg_k, s["scan"]["n_rows"], g)[0]
            pos_k = coarse_positions(pos, g * s["YSTEP"])
        given = None
        if prev is not None:
            use, w, c = local.inherit(prev[1], prev[2], len(U), min_share, per_voxel)
            U, comp = local.children(U[use], step), np.repeat(comp[use], local.N_CHILD)
            step /= 3
            tot_c = prev[1].sum(1)  # not subdivided: below min_share, or beyond per_voxel (a broad, deformed grain)
            drop = np.where(tot_c > 0, 1 - w.sum(1) / np.maximum(tot_c, 1e-30), 0.0)[tot_c > 0]
            c_in, f0, lost = inherit_candidates(pos_k, prev[0], w, c, cand)
            given = (f0, c_in)
            log(f"level {k}: {use.sum()} orientations kept (share >= {min_share:g}, <= {per_voxel} per voxel), "
                f"{len(U)} children {step:.3g} deg apart; not subdivided {1 - w.sum() / max(tot_c.sum(), 1e-30):.2%} "
                f"of the occupancy ({(drop > 0.05).mean():.1%} of voxels over 5%: raise --per-voxel); {cand} "
                f"candidates per voxel left out {lost.mean():.2%} of the occupancy of the coarse voxel holding it "
                f"({(lost > 0.05).mean():.1%} of voxels over 5%: raise --cand)")  # fmt: skip
        log(f"level {k}: {len(pos_k)} voxels of {g * s['YSTEP']:.3g} x {len(U)} orientations")
        pred = predictions(U, s["B"], s["rings"], s["geom"], s["etacut"])
        dims_k = s["dims"]
        if len(dims_k) > 4:  # rows of this level's step, and its table of the beam's weights (idx-chord-table)
            dims_k = (*dims_k[:4], beam_rows(scan_k))
            if g > 1:  # the fine level's table is the setup's
                scan_k = beam_table(scan_k, dims_k[4])
        f_m, cand_m, model = fit_occupancy(H_k, pred, ring_j, pos_k, scan_k, dims_k, cand, max_iter, block, log=log,
                                           return_model=True, censor=censor, callback=callback if last else None,
                                           absorb=s["absorb"], saturated=sat, given=given, rtol=rtol,
                                           price_rounds=price_rounds if last else None,
                                           price_eps=price_eps, bg=bg_k)  # fmt: skip
        log(f"level {k}: {time.perf_counter() - t0:.0f} s")
        prev = (pos_k, f_m, cand_m)
    assert f_m is not None and cand_m is not None and model is not None  # at least one level
    out = stage_path(filter_file, "fit", out)
    check_out(out, [*chain(filter_file), mask])
    resolved = {"orientation_step": step, "worst_case_deg": worst / 3**levels, "rows_per_level": rows,
                "censor_used": censor}  # fmt: skip
    _write_fit(out, "fit", filter_file, (options, sources, parameter_file), resolved, command, s, f_m, cand_m, model, U, comp, save_model,
               log)  # fmt: skip
    write_log(out, lines)
    return out


def _fit_setup(filter_file: str, y0: float | str | None, beam: float, mask: str | None, pad: float, absorption: bool,
               mu: float | None, log: Callable, drift: str | None = None) -> dict:  # fmt: skip
    """Everything a fit needs from the stages before it (see :func:`stage_fit` for the options)."""
    import jax.numpy as jnp

    import anri.geom
    from anri.maths.utils import fwhm_to_sigma

    from .axis import offsets, resolve
    from .data import scan_beam
    from .mask import disc_mask, load_mask, support_mask
    from .mask import seen as seen_fraction
    from .occupancy import beam_rows, beam_table

    search_file = upstream(filter_file, "search")
    hist_file = upstream(search_file, "histogram")
    so = read_provenance(search_file)["options"]
    d = load_histogram(hist_file, etacut=so["etacut"])
    with h5py.File(filter_file, "r") as h:
        U_kept, comp_kept = h["U"][()], h["completeness"][()]
    r = d["prov"]["resolved"]
    if drift not in (None, "pairs"):
        msg = f'drift is "pairs" or None, not {drift!r}'
        raise ValueError(msg)
    sc, rings = d["scan"], d["rings"]

    def measure() -> dict:
        return _measure_axis(d, so["etacut"], log)

    # "y0_dataset": the histogram's y0, minus its parameter file's offset on dty (the DataSet's is never read)
    Y0, y0_source, pairs = resolve(y0, r.get("y0_dataset"), measure)
    log(f"y0 {Y0:.6g} ({y0_source})")
    if drift == "pairs" and pairs is None:
        pairs = measure()
    if drift == "pairs" and pairs["source"] != "pairs":
        msg = "drift='pairs' needs the Friedel pairs of a full turn"
        raise ValueError(msg)
    YSTEP = sc["ystep"]
    NR = d["grid"]["n"]  # the histogram stage's grid
    NV = NR * NR
    log(f"y0 {Y0:.6g}: voxels {NR} x {NR} of {YSTEP:g}")
    pos = np.asarray(anri.geom.scan.recon_positions(NR, YSTEP), np.float32)
    scan = set_y0({k: sc[k] for k in ("dty0", "ystep", "n_rows", "om0", "k_in_lab")}, d["gonio"], Y0)
    for k in ("ddty", "exposure"):
        if k in sc:
            scan[k] = sc[k]
    if drift == "pairs":
        assert pairs is not None
        off = offsets(pairs["s"], pairs["c"], sc)
        scan["ddty"] = jnp.asarray(off + (np.asarray(scan["ddty"]) if "ddty" in scan else 0.0), jnp.float32)
    dims = scan_bins(sc)
    if rings.get("coverage_point") is not None:  # measured or not where each prediction lands (idx-coverage)
        scan["coverage"] = jnp.asarray(rings["coverage_point"], jnp.float32)
    if beam > 0:  # the beam's profile across dty, over voxels of YSTEP; summed rows widen its flat top
        scan.update({"sig_beam": fwhm_to_sigma(beam), "width_beam": sc["width_beam"], "voxel": sc["voxel"]})
        dims = (*dims, beam_rows(scan))
        scan = beam_table(scan, dims[4])
        table = f"a {'x'.join(map(str, scan['beam_table'].shape))} table" if "beam_table" in scan else "exactly"
        log(f"beam: FWHM {beam:g} across dty, each voxel spread over {dims[4]} rows, weights read {table}")
    sel, rec = np.ones(NV, bool), None
    if mask:
        if mask == "disc":
            sel = disc_mask(sc, Y0, NR, pad).ravel()
            if not sel.any():
                msg = f"y0 {Y0:.6g} is outside the scanned dty range: no voxel is seen from every direction"
                raise ValueError(msg)
        elif mask == "auto":
            with h5py.File(hist_file, "r") as h:  # the data as recorded: the sample's support, not the fit's data
                H_rec = h["H"][()]
            m_auto, rec = support_mask(H_rec, d["n_rings"], dims[2], dims[3], scan, dims[1], NR)
            del H_rec
            sel = m_auto.ravel()
        else:
            sel = load_mask(mask, NR, YSTEP, log).ravel()
        log(f"mask ({mask}): {sel.sum()} of {NV} voxels fitted")
        if not sel.any():
            why = (" the projections never light a row at every omega, as with a few grains and rings: give a mask "
                   "file instead (anri.index.mask.threshold_mask of anri.index.diagnostics.back_projection, saved "
                   "with save_mask) or 'disc'" if mask == "auto" else "")  # fmt: skip
            raise ValueError(f"mask ({mask}) selects no voxel:{why or ' nothing to fit'}")
    n_ob, b_ob = dims[3], dims[1]
    om = jnp.asarray(sc["om0"] + (np.arange(n_ob) + 0.5) * b_ob, jnp.float32)
    k_in, frame = scan_beam(scan)
    seen = np.asarray(seen_fraction(om, jnp.asarray(pos), frame, sc["dty0"], YSTEP, sc["n_rows"],
                                    n_ob * b_ob >= 360.0 - 1e-6, scan.get("ddty"), k_in))  # fmt: skip
    part = sel & (seen < 1)
    log(f"directions seen: {part.sum()} fitted voxels are in a scanned row from only some directions "
        f"(fraction seen min {seen[sel].min():.2f})")  # fmt: skip
    MU, absorb = None, None
    if absorption:
        MU = mu if mu is not None else r.get("mu")  # the histogram stage's, from the phase's CIF
        if MU is not None:
            scan.update({"mu": MU, "ring_tth": np.asarray(rings["tth"], np.float32)})
            absorb = (sel.reshape(NR, NR).astype(np.float32), YSTEP)
            log(f"absorption: mu {MU:.4g} per unit length ({'given' if mu is not None else r['phase_file']}), through "
                f"the mask "
                f"({mask})" + ("; a disc is the wrong shape unless the sample fills it: give the sample's mask"
                               if mask == "disc" else ""))  # fmt: skip
        else:
            log("absorption: not modelled (no CIF for the phase in the histogram stage, and no mu given)")
    return {"d": d, "H": d["H"], "saturated": d["saturated"], "U": U_kept, "comp": comp_kept, "Y0": Y0, "NR": NR,
            "NV": NV, "YSTEP": YSTEP, "pos": pos, "sel": sel, "seen": seen, "rec": rec, "scan": scan, "dims": dims, "MU": MU,
            "absorb": absorb, "rings": rings, "geom": d["geom"], "B": d["B"], "etacut": so["etacut"],
            "pairs": pairs, "y0_source": y0_source}  # fmt: skip


def _censor(d: dict, censor: float | None, log: Callable) -> float:
    """Return censor, or measure it from the data (:func:`anri.index.occupancy.censor_level`) when None.

    A histogram of raw frames (with a background) is never censored: every bin is a count.
    """
    from anri.io.imaged11 import PIXELS_IN_SPOT

    from .occupancy import censor_level

    if d.get("bg") is not None:
        log(
            ("censor ignored: " if censor else "")
            + "raw frames with a known background, every bin a count: no censoring"
        )
        return 0.0
    if censor is not None:
        return censor
    censor, smallest = censor_level(d["H"])
    log(f"censor {censor:.4g} counts per bin: {PIXELS_IN_SPOT} pixels per spot (ImageD11's default) x the smallest "
        f"recorded pixel, {smallest:.4g}")  # fmt: skip
    return censor


def _measure_axis(d: dict, etacut: float, log: Callable) -> dict:
    """y0 and, over a full turn, the drift from the histogram (:func:`anri.index.axis.measure`), logged with checks."""
    from .axis import measure

    t0 = time.perf_counter()
    p = measure(d["H"], d["n_rings"], d["scan"], etacut)
    took = f"{time.perf_counter() - t0:.0f} s"
    if p["source"] == "edges":
        log(f"y0 from the sample's edges ({took}; less than a full turn, no Friedel pairs): {p['y0']:.5g}")
    for w in p["warnings"]:
        log("warning: " + w)
    if p["source"] == "edges":
        return p
    mis = p["mismatch"]
    rough, dty = p["roughness"], p["dty"]
    log(f"Friedel pairs ({took}): mismatch least, {np.nanmin(mis['D']):.3g} (median {np.nanmedian(mis['D']):.3g}), at "
        f"y0 {p['y0_start']:.5g}; from there y0 {p['y0']:.5g} +- {p['y0_err']:.2g} (the sample's edges: "
        f"{p['edges']['y0']:.5g}); drift in {p['measured'].sum()} rows (median error {np.nanmedian(p['err']):.2g}): "
        f"range {rough['total']:.3g}, row-to-row change {rough['ratio']:.2f} x its noise, {len(rough['jumps'])} rows "
        f"jump; smoothed over {p['window']} rows for the fit")  # fmt: skip
    if rough["ratio"] > 2:
        log(f"warning: the drift changes from row to row {rough['ratio']:.2f} x more than its noise: check it "
            "(anri.index.axis.from_pairs) before trusting the fit")  # fmt: skip
    if len(rough["jumps"]):
        log("warning: the drift jumps at dty " + ", ".join(f"{dty[j]:.4g}" for j in rough["jumps"][:20])
            + ("..." if len(rough["jumps"]) > 20 else "") + " (a slip shows at its time and at the mirrored row's): "
            "check it (anri.index.axis.from_pairs)")  # fmt: skip
    return p


def _write_fit(out: str, stage: str, source: str, rec: tuple, resolved: dict, command: str | None, s: dict,
               f_m: np.ndarray, cand_m: np.ndarray, model: np.ndarray, U: np.ndarray, comp: np.ndarray,
               save_model: bool, log: Callable) -> None:  # fmt: skip
    """Write a fit: occupancies of the voxels in the mask, and the rows' fit.

    ``rec`` is the options' record (:func:`anri.io.params.record`): their values, sources and parameter file.
    """
    d, sel, NV = s["d"], s["sel"], s["NV"]
    f = np.zeros((NV, f_m.shape[1]), f_m.dtype)
    cands = np.zeros((NV, cand_m.shape[1]), cand_m.dtype)
    f[sel], cands[sel] = f_m, cand_m
    d_row, m_row = row_intensities(d["H"], model, d["n_rings"], d["scan"], s["etacut"])
    lit_rows = m_row > 0.05 * m_row.max()
    row_ratio = np.where(lit_rows, d_row / np.maximum(m_row, 1e-30), np.nan)
    dev = row_ratio[lit_rows] - 1
    log(f"measured / fitted intensity per dty row ({lit_rows.sum()} rows with intensity): rms {np.sqrt(np.mean(dev**2)):.3f}, "
        f"min {np.nanmin(row_ratio):.3f}, max {np.nanmax(row_ratio):.3f}; row-to-row rms {np.sqrt(np.nanmean(np.diff(row_ratio) ** 2)):.3f}")  # fmt: skip
    results = {"f": f, "cand": cands, "U": U, "comp": comp, "pos": s["pos"], "mask": sel, "seen": s["seen"],
               "row_ratio": row_ratio, "row_data": d_row, "row_model": m_row}  # fmt: skip
    if s["rec"] is not None:
        results["support"] = s["rec"]  # the projections' support the automatic mask was thresholded from
    extra = {"y0_source": s["y0_source"]}
    p = s.get("pairs")
    if p is not None:  # y0 as measured, whether or not used, and over a full turn the drift, whether or not used
        extra.update({"y0_measured": p["y0"], "y0_measured_from": p["source"], "y0_edges": p["edges"]["y0"],
                      "y0_warnings": len(p["warnings"])})  # fmt: skip
    if p is not None and p["source"] == "pairs":
        results.update({"drift_s": p["s"], "drift_c": p["c"], "drift_s_row": p["s_row"], "drift_c_row": p["c_row"],
                        "drift_err": p["err"], "drift_measured": p["measured"], "y0_grid": p["mismatch"]["y0"],
                        "y0_mismatch": p["mismatch"]["D"]})  # fmt: skip
        extra.update({"y0_measured_err": p["y0_err"], "drift_range": p["roughness"]["total"],
                      "drift_ratio": p["roughness"]["ratio"], "drift_jumps": len(p["roughness"]["jumps"])})  # fmt: skip
    if save_model:
        results["model"] = np.asarray(model)
    with h5py.File(out, "w") as h:
        resolved = {"y0": s["Y0"], "voxels": s["NR"], "voxel_size": s["YSTEP"],
                    "mu": s["MU"] if s["absorb"] is not None else 0.0, **extra, **resolved}  # fmt: skip
        write_provenance(h, stage, source, rec[0], resolved, command, rec[1], rec[2])
        for k, v in results.items():
            h.create_dataset(k, data=np.asarray(v), compression="lzf" if np.asarray(v).size > 1000 else None)
    write_results(out, {"voxels_in_mask": int(sel.sum()), "orientations": len(U),
                        "row_ratio_rms": float(np.sqrt(np.mean(dev**2)))})  # fmt: skip
    log(f"-> {out}")


def row_intensities(H: np.ndarray, model: np.ndarray, n_rings: int, scan: dict, etacut: float) -> tuple:
    """Return the data's and the model's intensity per dty row, over the eta bins the fit models.

    Reflections at ``|sin eta|`` <= etacut are not predicted, so their data would bias every row's ratio up. A row
    that is consistently off (e.g. flux varying between the rows' scans) makes ring artefacts centred on the rotation
    axis.
    """
    b_e, _, n_e, _ = scan_bins(scan)
    eta_c = -180.0 + (np.arange(n_e) + 0.5) * b_e
    use_e = np.abs(np.sin(np.radians(eta_c))) > etacut
    d_row = np.asarray(H).reshape(n_rings, n_e, -1, scan["n_rows"]).sum(2)[:, use_e].sum((0, 1))
    m_row = np.asarray(model).reshape(n_rings, n_e, -1, scan["n_rows"]).sum(2)[:, use_e].sum((0, 1))
    return d_row, m_row


# ------------------------------------------------------------------------------------------------------- 5. populations
def stage_populations(
    fit_file: str, out: str | None = None, *, occupied: float = 0.2, min_frac: float = 0.1,
    command: str | None = None, origin: dict | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Group each voxel's occupancy into orientation populations, and write the maps.

    Writes ``<out>`` (populations: fraction, mean orientation, spread, completeness; occupied voxels), and beside it
    ``<stem>_entries.npz`` (every population as anri map entries, for the renderer, with the voxel size, lattice,
    space group and phase name) and, with ImageD11,
    ``<stem>_tmap.h5`` (a TensorMap of the main population, with maps of the number of populations, their fraction,
    spread and completeness).

    Parameters
    ----------
    fit_file
        From :func:`stage_fit`
    out
        Output file (default: the input's name with ``_populations``)
    occupied
        Voxels count as occupied (in the TensorMap and entries) above this x the 99th percentile of the total
        occupancy in the mask (the raw occupancy is always saved)
    min_frac
        Report populations holding at least this fraction of a voxel's occupancy
    command, log
        See :func:`stage_histogram`
    origin
        Where the options came from, on the command line (:func:`anri.io.params.resolve`): "sources" and "text" (the
        parameter file's); None for a Python call (:func:`anri.io.params.record`)

    Returns
    -------
    str
        The file written
    """
    import anri.crystal
    import anri.geom
    import anri.io
    from anri.maths.utils import float64

    from . import populations
    from .search import completeness_of

    log, lines = recorder(log)
    options, sources, parameter_file = record(stage_populations, locals(), origin, skip=("fit_file",))
    search_file = upstream(fit_file, "search")
    d = load_histogram(upstream(search_file, "histogram"))
    s_prov = read_provenance(search_file)
    so, sres = s_prov["options"], s_prov["resolved"]
    fr = read_provenance(fit_file)["resolved"]
    with h5py.File(fit_file, "r") as h:
        f, cands, U_kept, sel = h["f"][()], h["cand"][()], h["U"][()], h["mask"][()]
        if "seen" not in h:
            refuse_old(fit_file, "fit", "no seen")
        seen = h["seen"][()]
    NR, YSTEP = fr["voxels"], fr["voxel_size"]
    NV = NR * NR
    step, delta = sres["grid_step"], sres["grid_worst_case_deg"]
    if "orientation_step" not in fr:
        refuse_old(fit_file, "fit", "no levels")
    rad = populations.radius(fr["orientation_step"], max(scan_bins(d["scan"])[:2]))
    tot = f.sum(1)
    t1 = time.perf_counter()
    frac, U_pop, spread, n_pop = populations.group(f, cands, U_kept, d["ops"], rad, p=N_POP)
    occ, present = select_populations(tot, sel, frac, occupied, min_frac)
    comp_pop = np.zeros(frac.shape, np.float32)
    lm = lit_map(
        d["H_lit"], d["scan"], d["n_rings"], so["lit"], so["etacut"], d["bg_lit"], so.get("lit_alpha", LIT_ALPHA)
    )
    comp_pop[present] = completeness_of(U_pop[present], delta, d["B"], d["rings"], d["geom"], lm)
    n_occ = present.sum(1)
    log(f"{occ.sum()} of {NV} voxels occupied; populations ({time.perf_counter() - t1:.1f} s): per occupied voxel "
        + ", ".join(f"{k}: {np.mean(n_occ[occ] == k) * 100:.1f}%" for k in range(1, N_POP + 1))
        + f"; radius {rad:.3g} deg; main fraction median {np.median(frac[occ, 0]):.2f}; spread median {np.median(spread[present]):.2f} deg "
        f"(includes the grid); completeness median {np.median(comp_pop[present]):.2f}")  # fmt: skip

    out = stage_path(fit_file, "populations", out)
    check_out(out, chain(fit_file))
    results = {"frac": frac, "U_pop": U_pop, "spread": spread, "n": n_pop, "comp_pop": comp_pop, "occupied": occ,
               "present": present}  # fmt: skip
    with h5py.File(out, "w") as h:
        write_provenance(h, "populations", fit_file, options, {"grid_step": step, "grid_worst_case_deg": delta,
                         "radius_deg": rad}, command, sources, parameter_file)  # fmt: skip
        for k, v in results.items():
            h.create_dataset(k, data=np.asarray(v), compression="lzf" if np.asarray(v).size > 1000 else None)
    write_results(out, {"voxels_occupied": int(occ.sum())})
    r = d["prov"]["resolved"]
    pos = np.asarray(anri.geom.scan.recon_positions(NR, YSTEP))
    stem = os.path.splitext(out)[0]
    v, q = np.nonzero(present)
    with float64():
        ubi_pop = np.asarray(anri.crystal.lattice.U_B_to_UBI(U_pop[v, q], d["B"]))
        ubi_main = np.asarray(anri.crystal.lattice.U_B_to_UBI(U_pop[:, 0], d["B"]))
    # sig_rot: per component of the rotation vector (anri.fwd.render.render_row); an isotropic rms angle is sqrt(3) x it
    np.savez(f"{stem}_entries.npz", ubi=ubi_pop, pos=pos[v].astype(np.float32), density=tot[v] * frac[v, q],
             sig_rot=np.radians(spread[v, q]) / np.sqrt(3), voxel=v, population=q, completeness=comp_pop[v, q],
             seen=seen[v],
             voxel_size=YSTEP, lattice=np.asarray(r["lattice"], float), space_group=r["space_group"],
             phase=r["phase"])  # fmt: skip
    log(f"-> {out}, {stem}_entries.npz")
    try:
        maps = {
            "UBI": np.where(occ[:, None, None], ubi_main, np.nan),
            "phase_ids": np.where(occ, 0, -1),
            "occupancy": tot,
            "n_populations": present.sum(1),
            "fraction": frac[:, 0],
            "spread": spread[:, 0],
            "completeness": comp_pop[:, 0],
            "seen": seen,  # fraction of directions the voxel is in a scanned row from (below 1: outside the disc)
            "sx": pos[:, 0],  # sample-frame position of each voxel (a single slice: sz = 0)
            "sy": pos[:, 1],
            "sz": np.zeros(len(pos)),
        }
        maps = {k: m.reshape(NR, NR, *m.shape[1:]) for k, m in maps.items()}  # reconstruction order
        tmap = anri.io.imaged11.tensormap_from_recon(
            maps, np.asarray(r["lattice"]), r["space_group"], r["phase"], YSTEP
        )
        try:
            tmap.get_ipf_maps()  # ipf_x, ipf_y, ipf_z
            for a in "xyz":  # the same, dimmed by occupancy: thin lamellae and weak regions show
                tmap.add_map(f"ipf_{a}_occupancy", occupancy_weighted(tmap[f"ipf_{a}"], tmap["occupancy"]))
        except ImportError:
            log("orix is not installed: no IPF maps")
        _ = tmap.euler  # computed and kept in the maps. No strain: these UBIs are rotations of the nominal lattice.
        tpath = f"{stem}_tmap.h5"
        if os.path.exists(tpath):
            os.remove(tpath)
        tmap.to_h5(tpath)
        tmap.to_paraview(tpath)
        log(f"-> {tpath} (and .xdmf for ParaView)")
    except ImportError:
        log("ImageD11 is not installed: no TensorMap written")
    write_log(out, lines)
    return out
