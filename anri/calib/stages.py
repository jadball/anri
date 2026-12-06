"""The calibration as stages: powder rings first, then an indexed map (``anri.index fit``) and the scan's peaks.

:func:`stage_rings` fits the distance, beam centre and two tilts to a known phase's powder rings (a dense image, or
a scan's sparse pixels summed), to get a geometry good enough to index.
:func:`stage_detector` fits the detector's point spread (a core and a wing) to isolated spots in raw frames.
:func:`stage_fit` then matches ImageD11's peaks to the map, fits the geometry (:func:`anri.calib.fit.calibrate`) and frees
each orientation's lattice with that geometry (:func:`anri.calib.fit.strain_left`). :func:`write_pars` writes the
result as ImageD11 parameter files, for anri or ImageD11 to use. :func:`load_inputs` reads what the stage starts
from, to look at before running it (the calibration guide does), and :func:`run_command` gives the command line
that remakes a calibration file.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import h5py
import numpy as np

from anri.io.provenance import (
    chain,
    check_out,
    command_line,
    read_attrs,
    read_gonio,
    read_provenance,
    recorder,
    stage_path,
    upstream,
    write_gonio,
    write_log,
    write_provenance,
    write_results,
)

FREE = ("distance", "y_center", "z_center", "tilt_x", "tilt_y", "tilt_z", "wavelength")
COMPONENTS = ("xx", "yy", "zz", "yz", "xz", "xy")  # the strain's six components, as (i, j) in IJ
IJ = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def select_occupancy(f: np.ndarray, min_occ: float) -> np.ndarray:
    """Return which of a fit's occupancies [V, K] the calibration uses: those above ``min_occ`` x the largest."""
    return f > min_occ * f.max()


def load_inputs(fit_file: str, peaks: str | None = None, min_occ: float = 0.01) -> dict:
    """Read what :func:`stage_fit` starts from: the peaks, the indexed map and the starting geometry.

    The map must be an ``anri.index`` fit of the search grid's orientations (``python -m anri.index fit
    --refine-to 0 --levels 0``). Refined orientations (the fit's defaults, or an earlier version's local search) are
    refused: a fraction of a degree apart, they let each round's matching pick the one that absorbs part of the
    geometry's error, so the rounds converge very slowly (on the Ni phantom, distance and wavelength still 1e-4 off
    after four rounds, against 1e-6 from the grid's). :func:`stage_fit` refits each orientation's rotation itself.

    Parameters
    ----------
    fit_file, peaks, min_occ
        See :func:`stage_fit`

    Returns
    -------
    dict
        "peaks" (:func:`anri.io.imaged11.read_peaks`) and "peaks_file"; the map as :func:`anri.calib.fit.match` takes
        it: "ubi" [G, 3, 3], "grid_o", "grid_w" (occupancies below min_occ x the largest left out) and "step" (the
        voxel size); "lattice" (the reference: the indexed phase's, from its CIF) and its "B"; "pars" (the starting
        parameters, :func:`anri.calib.fit.base_pars`, with the histogram stage's goniometer, "gonio"); "histogram" and "fit" (the resolved provenance of those stages)
    """
    import anri.io.imaged11 as io
    from anri.crystal.lattice import lpars_to_B

    from . import fit

    prov = read_provenance(fit_file)
    grid_step = float(read_provenance(upstream(fit_file, "search"))["resolved"]["grid_step"])
    if prov["stage"] != "fit" or prov["resolved"].get("orientation_step", grid_step) < grid_step:
        msg = (f"{fit_file} holds orientations refined off the search grid: make a fit of the grid's own "
               "(python -m anri.index fit --refine-to 0 --levels 0). Refined orientations, a fraction of a degree "
               "apart, let each round's matching keep part of the geometry's error: the calibration then converges "
               "very slowly")  # fmt: skip
        raise ValueError(msg)
    hist_file = upstream(fit_file, "histogram")
    hr = read_provenance(hist_file)["resolved"]
    fr = prov["resolved"]
    ds = io.read_dataset(hr["dataset_file"])  # the scan; its distortion is the histogram's parameter file's
    from anri.io import params as io_params

    spatial = io_params.detector_files(io_params.load_geometry(hr["parfile"]))["spatial"]
    pks_file = peaks or ds["pksfile"]
    if not pks_file:
        msg = f"{hr['dataset_file']} names no peaks table: give it with peaks"
        raise ValueError(msg)
    lpars = np.asarray(hr["lattice"], float)
    B = np.asarray(lpars_to_B(lpars))
    with h5py.File(fit_file, "r") as h:
        U, f, cand = h["U"][()], h["f"][()], h["cand"][()]
    with h5py.File(hist_file, "r") as h:  # the parameters the map was indexed with, wedge and chi in the goniometer
        geometry = read_attrs(h["geometry"])
    gonio = read_gonio(hist_file)
    grid_o = np.where(select_occupancy(f, min_occ), cand, -1).astype(np.int32)
    n_used = max(int(np.max((grid_o >= 0).sum(1))), 1)  # each voxel's kept entries first, the empty columns dropped
    order = np.argsort(grid_o < 0, axis=1, kind="stable")[:, :n_used]
    grid_o, f = np.take_along_axis(grid_o, order, 1), np.take_along_axis(f, order, 1)
    return {
        "peaks": io.read_peaks(pks_file, ds["omega"], ds["dty"], spatial),
        "peaks_file": pks_file,
        "ubi": np.linalg.inv(U @ B),
        "grid_o": grid_o,
        "grid_w": np.where(grid_o >= 0, f, 0.0),
        "step": float(fr["voxel_size"]),
        "lattice": lpars,
        "B": B,
        "pars": fit.base_pars(geometry, gonio, float(fr["y0"])),
        "gonio": gonio,
        "histogram": hr,
        "fit": fr,
    }


def stage_fit(
    fit_file: str, out: str | None = None, *, peaks: str | None = None, free: tuple = FREE, tols: tuple = (0.1, 0.05, 0.025, 0.025), n_iter: int = 10, clip: float = 4.0,
    extra_rounds: int = 6, row_step: int = 1,
    min_occ: float = 0.01, min_peaks: int = 20, command: str | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Calibrate the geometry on a scan of an indexed sample.

    The starting geometry and the phase are those the map was indexed with (the histogram stage's parameter file and
    phase). The reference lattice is the phase's, from its CIF: a calibrant's certified lattice is a CIF of its own
    (:func:`anri.io.phases.write_cif`), indexed with.
    Its orientations and occupancies place each peak's scattering origin; each orientation is refitted with the
    geometry. Wedge, chi and y0 stay fixed.

    For a calibrant or a little-deformed sample. Where a voxel holds orientations closer to one another than the
    geometry's error (cells, subgrains), matching each peak to the one that predicts it best absorbs part of that
    error, and the rounds converge slowly (on the 316L phantom's cells, a few tenths of a degree, the distance was
    still 6e-4 out after ten rounds): the stage warns. A deformed sample's geometry is refined with its strains.

    Parameters
    ----------
    fit_file
        From :func:`anri.index.stages.stage_fit` with ``refine_to=0, levels=0`` (see :func:`load_inputs`)
    out
        Output file (default: the input's name with ``_calib``)
    peaks
        ImageD11 peaks table (default: the DataSet's ``pksfile``)
    free
        Free parameters, from :data:`anri.calib.fit.GEOMETRY`. A calibrant (known lattice) frees "wavelength"; any
        other sample (known wavelength) frees "lattice", its scale, instead: they cannot both be free
    tols
        Matching tolerance on (h, k, l) of each round
    n_iter
        Gauss-Newton iterations per round
    clip
        Leave out peaks further than this many (robust) standard deviations from their prediction
    extra_rounds
        Repeat the last tolerance while a round still moves the geometry by more than its errors, at most this many
        times (:func:`anri.calib.fit.calibrate`)
    row_step
        Use the peaks of every row_step-th dty row only, e.g. 10 on a CPU: matching costs in proportion to the
        peaks (on the Ni phantom every 10th row gave the geometry of all rows, within 1e-6)
    min_occ
        Leave out occupancies below this x the largest
    min_peaks
        Free the lattice of orientations with at least this many matched peaks (the strain left)
    command, log
        The command line, if run from one (recorded), and progress messages

    Returns
    -------
    str
        The file written: the fitted geometry ("geometry", attributes as in an ImageD11 ``.par``), the covariance of
        the free parameters, each orientation's UBI and the strain left with its lattice free, and the matched peaks
    """
    import anri.io.imaged11 as io

    from . import fit

    log, lines = recorder(log)
    if set(free) & set(fit.TRANSLATION):
        msg = "a scan's voxels are placed by dty: its map's translation (t_x, t_y) is not left free (cal-translation)"
        raise ValueError(msg)
    options = {"peaks": peaks, "free": list(free), "tols": list(tols), "n_iter": n_iter,
               "clip": clip, "extra_rounds": extra_rounds, "row_step": row_step, "min_occ": min_occ, "min_peaks": min_peaks}  # fmt: skip
    d = load_inputs(fit_file, peaks, min_occ)
    hr, pk, B, lpars, pars0 = d["histogram"], d["peaks"], d["B"], d["lattice"], d["pars"]
    if row_step > 1:
        pk = {k: v[pk["row"] % row_step == 0] for k, v in pk.items()}
    pks_file, y0, step = d["peaks_file"], pars0["y0"], d["step"]
    out = stage_path(fit_file, "calib", out)
    check_out(out, [*chain(fit_file), hr["dataset_file"], pks_file, hr["parfile"]])

    log(f"{len(pk['sc'])} peaks from {pks_file}; map: {len(d['ubi'])} orientations on "
        f"{np.any(d['grid_o'] >= 0, 1).sum()} voxels of {step:g}, y0 {y0:g}; lattice {np.round(lpars, 6).tolist()}")  # fmt: skip
    log("start (" + hr["parfile"] + "): " + ", ".join(f"{k} {pars0[k]:.7g}" for k in free))
    res = fit.calibrate(pk, d["ubi"], d["grid_o"], d["grid_w"], step, pars0, tuple(free), tuple(tols), n_iter,
                        clip, extra_rounds, log=log)  # fmt: skip
    st = fit.strain_left(pk, res["matched"], res["ubi"], B, res["pars"], res["sig"], min_peaks, n_iter, log=log)
    E = st["strain"]
    parts = fit.split_strain(E, st["n_peaks"])
    ok = parts["fitted"]
    err = np.sqrt(np.diag(res["cov"]))
    log("fitted: " + ", ".join(f"{k} {res['pars'][k]:.8g} +- {e:.2g}" for k, e in zip(free, err)))
    if res["moved"].max() > 1:
        log(f"WARNING: the last round still moved {free[int(np.argmax(res['moved']))]} by {res['moved'].max():.1f} "
            f"sigma: the rounds have not converged after {len(tols) + extra_rounds}, and the errors above are too "
            "small. A deformed sample (orientations within a voxel closer than the geometry's error) converges "
            "slowly: calibrate on a calibrant or a little-deformed sample, or raise --extra-rounds")  # fmt: skip
    if ok.any():
        mean_dev = parts["mean_deviatoric"]
        log(f"strain left with free lattices ({ok.sum()} orientations, peak-weighted mean, 1e-5): hydrostatic "
            f"{parts['mean_hydrostatic'] * 1e5:+.1f}; deviatoric "
            + ", ".join(f"{c} {mean_dev[i, j] * 1e5:+.1f}" for c, (i, j) in zip(COMPONENTS, IJ))
            + f"; chi2 x {st['chi2_ratio']:.3f}")  # fmt: skip

    resolved = {"dataset_file": hr["dataset_file"], "peaks_file": pks_file, "parfile": hr["parfile"],
                "phase": hr["phase"], "phase_file": hr["phase_file"], "space_group": hr["space_group"],
                "lattice": lpars.tolist(), "y0": y0,
                "voxel_size": step, **{f"start_{k}": pars0[k] for k in fit.GEOMETRY}}  # fmt: skip
    m = res["matched"]
    with h5py.File(out, "w") as h:
        write_provenance(h, "calib", fit_file, options, resolved, command)
        g = h.create_group("geometry")
        wedge = io.axis_wedge(res["pars"]["frame"]["R_L"][:, 2])  # the axis's tilt, chi 0: in the detector's tilt_x
        for k, v in fit.imaged11_pars(res["pars"], wedge, 0.0).items():
            g.attrs[k] = v
        g.attrs["lattice_scale"] = res["pars"]["lattice"]
        write_gonio(h, d["gonio"])
        h["free"] = np.array(free, dtype="S")
        h["cov"], h["sig"], h["ubi"] = res["cov"], res["sig"], res["ubi"]
        h["strain"], h["n_peaks"] = E, st["n_peaks"]
        for k, v in m.items():
            h.create_dataset(
                f"matched/{k}", data=np.asarray(v), compression="lzf" if np.asarray(v).size > 1000 else None
            )
        for k in ("sc", "fc", "omega", "dty", "row", "intensity"):
            h[f"matched/{k}"] = pk[k][m["index"]]
    results = {**{k: res["pars"][k] for k in free}, **{f"{k}_err": float(e) for k, e in zip(free, err)},
               "peaks_matched": len(m["index"]), "sigma_sc_px": float(res["sig"][0]),
               "sigma_fc_px": float(res["sig"][1]), "sigma_omega_deg": float(res["sig"][2]),
               "last_round_moved_sigma": float(res["moved"].max())}  # fmt: skip
    if ok.any():
        results["strain_left_hydrostatic"] = parts["mean_hydrostatic"]
        results["strain_left_deviatoric_max"] = float(np.abs(parts["mean_deviatoric"]).max())
    write_results(out, results)
    log(f"-> {out}")
    write_log(out, lines)
    return out


def stage_rotation(
    source: str, out: str | None = None, *, parfile: str | None = None, instrument: str | None = None,
    omega: str | None = None, dty: str | None = None, phases: str | dict | None = None, phase: str | None = None,
    peaks: str | None = None, exclude: str | None = None, free: tuple = FREE, heights: bool = True,
    frac: float = 0.985, ds_max: float | None = None, ds_tol: float = 0.01, gen_rings: tuple = (0, 1),
    score_rings: tuple | None = None, index_tols: tuple = (0.01, 0.02, 0.03, 0.04), index_fracs: tuple = (0.9, 0.75),
    cosine_tol: float = 0.25, max_grains: int = 1000, tols: tuple = (0.05, 0.025, 0.01), n_iter: int = 10,
    clip: float = 4.0, extra_rounds: int = 6, min_peaks: int = 20, command: str | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Calibrate the geometry on a single rotation: one crystal in a focused beam, or many grains in a box beam.

    (:ref:`theory_calibration`, "A single rotation"; the scope of ImageD11's TDXRD calibration notebook.) The peaks
    (ImageD11's, merged per label, corrected with the parameter file's distortion) are indexed as the notebook does:
    the strongest of each ring (``ImageD11.peakselect.select_ring_peaks_by_intensity``) by ``ImageD11.indexing.do_index``
    (needs ImageD11). Each grain, at the reference lattice, then has its rotation and centre fitted with the geometry
    (:func:`anri.calib.fit.calibrate_grains`), and its lattice freed with the geometry fixed for the strain left.
    Wedge and chi stay the parameter file's.

    Parameters
    ----------
    source
        The single rotation's ImageD11 DataSet (``..._dataset.h5``): the scan only
    out
        Output file (default ``<sample>_<dataset>_rotation.h5`` in the working directory)
    parfile
        The starting geometry: an anri parameter file (``.toml``), with ``[phases]``. Required
    instrument, omega, dty
        The station's instrument and the stages the scan turns and steps (default: the parameter file's ``[gonio]``)
    phases, phase
        The phases (default the parameter file's ``[phases]``) and the one indexed (default the first): its CIF is
        the reference lattice (a calibrant's certified one)
    peaks
        ImageD11 peaks table (default: the DataSet's)
    exclude
        A ``.npy`` of ImageD11 2D peak indices (rows of the table's ``pks2d``) whose merged peaks are left out, e.g.
        those with a saturated pixel
    free
        Free parameters (:data:`anri.calib.fit.GEOMETRY`): a calibrant frees "wavelength", any other sample "lattice"
    heights
        Free the grains' heights, their mean at the beam's (a box beam); False holds each at 0 (one crystal in a beam
        narrower than it, e.g. a silicon cube in a focused beam)
    frac, ds_max, ds_tol
        The strong peaks for indexing: the fraction of each ring's normalised intensity kept, the largest d* (1 /
        angstrom; default the peaks'), and the d* tolerance assigning peaks to rings (as the notebook's
        ``select_ring_peaks_by_intensity``)
    gen_rings, score_rings, index_tols, index_fracs, cosine_tol, max_grains
        ``ImageD11.indexing.do_index``'s rings generating orientations and scoring them (default: the generating
        ones and the next two), hkl tolerances, fractions of the expected peaks a grain needs, angle tolerance
        (degrees) and grains per pair of rings at most
    tols, n_iter, clip, extra_rounds
        As :func:`stage_fit`: each round's (h, k, l) tolerance (for the grains' matching, :func:`anri.calib.fit.match_grains`)
    min_peaks
        Peaks a grain needs for its strain left
    command, log
        The command line, if run from one (recorded), and progress messages

    Returns
    -------
    str
        The file written: as :func:`stage_fit`'s (``geometry``, ``free``, ``cov``, ``ubi``, ``strain``, ``matched``),
        with each grain's centre ``t``
    """
    import ImageD11.columnfile
    import ImageD11.indexing
    import ImageD11.peakselect

    import anri.io.imaged11 as io
    import anri.io.params as io_params
    import anri.io.phases as io_phases
    from anri.crystal.lattice import lpars_to_B

    from . import fit

    log, lines = recorder(log)
    options = {"source": source, "parfile": parfile, "instrument": instrument, "omega": omega, "dty": dty,
               "phases": phases, "phase": phase, "peaks": peaks, "exclude": exclude, "free": list(free),
               "heights": heights, "frac": frac, "ds_max": ds_max, "ds_tol": ds_tol, "gen_rings": list(gen_rings),
               "score_rings": None if score_rings is None else list(score_rings), "index_tols": list(index_tols),
               "index_fracs": list(index_fracs), "cosine_tol": cosine_tol, "max_grains": max_grains,
               "tols": list(tols), "n_iter": n_iter, "clip": clip, "extra_rounds": extra_rounds,
               "min_peaks": min_peaks}  # fmt: skip
    if not parfile:
        msg = "give parfile: an anri parameter file with the starting geometry (python -m anri.io import converts ImageD11's)"
        raise ValueError(msg)
    parfile = os.path.abspath(parfile)
    tables, _ = io_params.read(parfile)
    gonio_t = tables.get("gonio") or {}
    instrument, omega, dty = (instrument or gonio_t.get("instrument"), omega or gonio_t.get("omega"),
                              dty or gonio_t.get("dty"))  # fmt: skip
    if instrument is None or omega is None or dty is None:
        msg = "give instrument, omega and dty (or [gonio] in the parameter file): never inferred"
        raise ValueError(msg)
    g = io_params.load_geometry(parfile, instrument, omega, dty, log=log)
    ds = io.read_dataset(source)
    if ds["omega"].shape[0] != 1:
        msg = f"{source} has {ds['omega'].shape[0]} dty rows: a single rotation has one (a scan: python -m anri.calib fit)"
        raise ValueError(msg)
    pks_file = peaks or ds["pksfile"]
    if not pks_file:
        msg = f"{source} names no peaks table: give peaks"
        raise ValueError(msg)
    table = io_phases.parse(phases if phases is not None else g["phases"])
    if table is None:
        msg = f"no phases: name each phase's CIF in {parfile}'s [phases], or give phases"
        raise ValueError(msg)
    loaded = io_phases.load(table, log)
    phase = phase or next(iter(loaded))
    lpars, sg = np.asarray(loaded[phase]["lattice"], float), int(loaded[phase]["space_group"])
    B = np.asarray(lpars_to_B(lpars))
    out = out or os.path.basename(source)[: -len("_dataset.h5")] + "_rotation.h5"
    check_out(out, [source, pks_file, parfile, *([exclude] if exclude else [])])

    spatial = io_params.detector_files(g)["spatial"]
    pk = io.read_peaks(pks_file, ds["omega"], ds["dty"], spatial)
    if exclude:
        with h5py.File(pks_file, "r") as h:
            glabel = h["pks2d/glabel"][()]
        drop = np.isin(np.unique(glabel), glabel[np.load(exclude)])  # the merged peaks are the sorted labels (one row)
        pk = {k: v[~drop] for k, v in pk.items()}
        log(f"{drop.sum()} merged peaks left out ({exclude})")
    log(f"{len(pk['sc'])} peaks from {pks_file}; phase {phase} {np.round(lpars, 6).tolist()}, space group {sg}")

    # the notebook's indexing: the strongest peaks of each ring, ImageD11's indexer
    ipars = {**g["pars"], **io.cell_from_lattice(list(lpars), sg)}
    cf = ImageD11.columnfile.colfile_from_dict({"sc": pk["sc"], "fc": pk["fc"], "omega": pk["omega"],
                                                "sum_intensity": pk["intensity"], "Number_of_pixels": pk["npix"]})  # fmt: skip
    for k, v in ipars.items():
        cf.parameters.parameters[k] = v
    cf.updateGeometry()
    strong = ImageD11.peakselect.select_ring_peaks_by_intensity(cf, dstol=ds_tol, dsmax=ds_max, frac=frac)
    foridx = tuple(score_rings) if score_rings is not None else tuple(range(max(gen_rings) + 3))
    found, _ = ImageD11.indexing.do_index(strong, dstol=ds_tol, hkl_tols=tuple(index_tols), fracs=tuple(index_fracs),
                                          cosine_tol=np.cos(np.radians(90 - cosine_tol)), max_grains=max_grains,
                                          forgen=tuple(gen_rings), foridx=foridx)  # fmt: skip
    if not found:
        msg = f"no grains indexed from {strong.nrows} strong peaks: check the geometry (python -m anri.calib rings), frac and the rings"
        raise ValueError(msg)
    _, U = fit.lattice_strain(np.asarray([gr.ubi for gr in found]), B)  # each orientation, at the reference lattice
    ubi = np.linalg.inv(U @ B)
    log(f"indexed {len(found)} grains from {strong.nrows} strong peaks")

    pars0 = fit.base_pars(g["pars"], g["gonio"], 0.0)
    t0 = np.zeros((len(ubi), 3))
    log("start (" + parfile + "): " + ", ".join(f"{k} {pars0[k]:.7g}" for k in free))
    res = fit.calibrate_grains(pk, ubi, t0, pars0, tuple(free), tuple(tols), n_iter, clip, extra_rounds, heights,
                               log=log)  # fmt: skip
    st = fit.strain_left(pk, res["matched"], res["ubi"], B, res["pars"], res["sig"], min_peaks, n_iter, log=log)
    E = st["strain"]
    parts = fit.split_strain(E, st["n_peaks"])
    ok = parts["fitted"]
    err = np.sqrt(np.diag(res["cov"]))
    log("fitted: " + ", ".join(f"{k} {res['pars'][k]:.8g} +- {e:.2g}" for k, e in zip(free, err)))
    if res["moved"].max() > 1:
        log(f"WARNING: the last round still moved {free[int(np.argmax(res['moved']))]} by {res['moved'].max():.1f} "
            "sigma: the errors above are too small; raise extra_rounds")  # fmt: skip
    if ok.any():
        mean_dev = parts["mean_deviatoric"]
        log(f"strain left with free lattices ({ok.sum()} grains, peak-weighted mean, 1e-5): hydrostatic "
            f"{parts['mean_hydrostatic'] * 1e5:+.1f}; deviatoric "
            + ", ".join(f"{c} {mean_dev[i, j] * 1e5:+.1f}" for c, (i, j) in zip(COMPONENTS, IJ))
            + f"; chi2 x {st['chi2_ratio']:.3f}")  # fmt: skip

    resolved = {"dataset_file": os.path.abspath(source), "peaks_file": pks_file, "parfile": parfile,
                "phase": phase, "phase_file": loaded[phase]["file"], "space_group": sg, "lattice": lpars.tolist(),
                "instrument": instrument, "omega": omega, "dty": dty, "n_grains": len(ubi),
                "n_strong": int(strong.nrows), **{f"start_{k}": pars0[k] for k in fit.GEOMETRY}}  # fmt: skip
    m = res["matched"]
    with h5py.File(out, "w") as h:
        write_provenance(h, "rotation", None, options, resolved, command)
        gg = h.create_group("geometry")
        wedge = io.axis_wedge(res["pars"]["frame"]["R_L"][:, 2])  # the axis's tilt, chi 0: in the detector's tilt_x
        for k, v in fit.imaged11_pars(res["pars"], wedge, 0.0).items():
            gg.attrs[k] = v
        gg.attrs["lattice_scale"] = res["pars"]["lattice"]
        write_gonio(h, g["gonio"])
        h["free"] = np.array(free, dtype="S")
        h["cov"], h["sig"], h["ubi"], h["t"] = res["cov"], res["sig"], res["ubi"], res["t"]
        h["strain"], h["n_peaks"] = E, st["n_peaks"]
        for k, v in m.items():
            h.create_dataset(f"matched/{k}", data=np.asarray(v), compression="lzf" if np.asarray(v).size > 1000 else None)
        for k in ("sc", "fc", "omega", "dty", "row", "intensity"):
            h[f"matched/{k}"] = pk[k][m["index"]]
    results = {**{k: res["pars"][k] for k in free}, **{f"{k}_err": float(e) for k, e in zip(free, err)},
               "grains": len(ubi), "peaks_matched": len(m["index"]), "sigma_sc_px": float(res["sig"][0]),
               "sigma_fc_px": float(res["sig"][1]), "sigma_omega_deg": float(res["sig"][2]),
               "last_round_moved_sigma": float(res["moved"].max())}  # fmt: skip
    if ok.any():
        results["strain_left_hydrostatic"] = parts["mean_hydrostatic"]
        results["strain_left_deviatoric_max"] = float(np.abs(parts["mean_deviatoric"]).max())
    write_results(out, results)
    log(f"-> {out}")
    write_log(out, lines)
    return out


def stage_rings(
    source: str, out: str | None = None, *, parfile: str | None = None, phases: str | dict | None = None,
    phase: str | None = None, detector_mask: str | None = None, scans: int | None = None, threshold: float = 0.0,
    free: tuple = ("distance", "y_center", "z_center", "tilt_y", "tilt_z"), tols: tuple = (0.2, 0.1),
    n_iter: int = 30, n_eta: int = 360, clip: float = 4.0, merge: float = 1e-4, search: bool = True,
    max_shift: float = 200.0, span: tuple = (0.7, 1.4), command: str | None = None,
    log: Callable = print,
) -> str:  # fmt: skip
    """Fit the detector geometry to the powder rings of a known phase, as ImageD11's powder calibration does.

    The first calibration step: from the motors' distance and detector position to a geometry good enough to index
    (``python -m anri.index``), which :func:`stage_fit` then refines with the wavelength and tilt_x
    (:mod:`anri.calib.rings`).

    Parameters
    ----------
    source
        An ImageD11 DataSet (``..._dataset.h5``), whose sparse pixels are summed over every frame; or a detector
        image fabio reads (a powder image, e.g. a calibrant's, background subtracted)
    out
        Output file (default: ``<sample>_<dataset>_rings.h5``, or the image's name with ``_rings.h5``, in the working
        directory)
    parfile
        The starting geometry: an anri parameter file (``.toml``, with its detector's distortion and mask, and its
        ``[phases]``). Required, for an image as for a DataSet, whose geometry is not read (``python -m anri.io
        import`` converts ImageD11's files)
    phases
        The phases, name to CIF (:mod:`anri.io.phases`: a dict, ``NAME=PATH,NAME=PATH`` or a parameter file's
        ``[phases]``); a ``.par`` for a phase without one. Default: the parameter file's ``[phases]``
    phase
        The phase whose rings are fitted (default: the first)
    detector_mask
        Detector mask, non-zero for masked pixels (default: the parameter file's; none: every pixel measured). The
        distortion is the parameter file's detector's
    scans
        Sum only this many of the DataSet's scans, spread evenly (default: all)
    threshold
        Keep pixels above this, with it subtracted
    free
        Free parameters (:data:`anri.calib.fit.GEOMETRY`, not "lattice"); tilt_x moves no ring
    tols, n_iter, n_eta, clip
        As :func:`anri.calib.rings.fit_rings`
    merge
        Reflections within this d* (1 / angstrom) are one ring
    search
        First search for the centre (:func:`anri.calib.rings.find_centre`, up to ``max_shift`` pixels from the
        start) and the distance (:func:`anri.calib.rings.find_distance`, over ``span`` x the start), so that a start
        from the motors far from the answer still converges; the start's tilts are kept until the fit
    max_shift, span
        The search's range
    command, log
        The command line, if run from one (recorded), and progress messages

    Returns
    -------
    str
        The file written: the fitted geometry ("geometry", as :func:`stage_fit`'s, for :func:`write_pars`), the
        covariance of the free parameters, the rings ("tth", "used"), each (ring, eta sector)'s offset from its ring
        at the start and at the end ("offset_start", "offset", with the summed "intensity"), the image, and the
        searches' curves ("search"; :func:`anri.calib.diagnostics.read_rings` reads them all)
    """
    import anri.io.imaged11 as io
    import anri.io.params as io_params
    import anri.io.phases as io_phases

    from . import fit, rings

    log, lines = recorder(log)
    table = io_phases.parse(phases)
    options = {"source": source, "parfile": parfile, "phases": table if table is not None else phases, "phase": phase,
               "detector_mask": detector_mask,
               "scans": scans, "threshold": threshold,
               "free": list(free), "tols": list(tols), "n_iter": n_iter, "n_eta": n_eta, "clip": clip,
               "merge": merge, "search": search, "max_shift": max_shift, "span": list(span)}  # fmt: skip
    is_ds = source.endswith("_dataset.h5")
    inputs = [source]
    if not parfile:
        msg = "give parfile: an anri parameter file with the starting geometry (python -m anri.io import converts ImageD11's)"
        raise ValueError(msg)
    files = io_params.detector_files(io_params.load_geometry(parfile))  # the parameter file's distortion and mask
    mask_file = detector_mask or files["mask"]
    dmaps, spatial_src = files["spatial"], files["spatial_source"]
    if is_ds:
        ds = io.read_dataset(source)
        with h5py.File(ds["sparsefile"], "r") as h:
            groups = list(h.keys())
            a = h[groups[0]].attrs
            shape = (int(a["shape0"]), int(a["shape1"])) if "shape0" in a and "shape1" in a else None
        if scans:
            groups = [groups[i] for i in np.unique(np.linspace(0, len(groups) - 1, scans).round().astype(int))]
        inputs.append(ds["sparsefile"])
        default_out = os.path.basename(source)[: -len("_dataset.h5")] + "_rings.h5"
    else:
        import fabio

        image = np.asarray(fabio.open(source).data, np.float64)
        shape = image.shape
        default_out = os.path.splitext(os.path.basename(source))[0] + "_rings.h5"
    good = io.read_mask(mask_file) if mask_file else None
    shape = shape or (good.shape if good is not None else None)
    if shape is None:
        msg = "the detector's shape is unknown (no mask, and none in the sparse file): give detector_mask"
        raise ValueError(msg)
    out = out or default_out
    parfile = os.path.abspath(parfile)
    g = io_params.load_geometry(parfile, log=log)
    geo = g["pars"]
    table = table if table is not None else io_phases.parse(g["phases"])
    if table is None:
        msg = f"no phases: name each phase's CIF in {parfile}'s [phases], or give phases"
        raise ValueError(msg)
    loaded = io_phases.load(table, log)
    phase = phase or next(iter(loaded))
    if phase not in loaded:
        msg = f"phase {phase!r} is not one of the phases {list(loaded)}"
        raise ValueError(msg)
    lpars, sg = loaded[phase]["lattice"], loaded[phase]["space_group"]
    check_out(out, [*inputs, parfile, mask_file, *(p["file"] for p in loaded.values())])
    pars0 = fit.base_pars(geo)  # the rings are seen from the lab: no goniometer
    log(f"pars {parfile}; rings of phase {phase}")
    log("start: " + ", ".join(f"{k} {pars0[k]:.7g}" for k in (*free, "wavelength")))

    if is_ds:
        chunks = io.prefetch(io.stream_sparse(ds["sparsefile"], ds["ybinedges"], ds["omegamotor"], ds["dtymotor"],
                                              1 << 22, groups, dataset_dty=ds["dty"], scans=ds["scans"],
                                              dataset_omega=ds["omega"], dty_factor=ds["dty_scale"]))  # fmt: skip
        image = rings.sum_frames(chunks, shape)
        log(f"summed {len(groups)} scans of {ds['sparsefile']}")
    px = rings.lit_pixels(image, good, dmaps, threshold)
    log(f"{len(px['sc'])} lit pixels; detector mask {mask_file or 'none'}; spatial correction {spatial_src or 'none'}")
    corner_s = np.array([0.0, 0.0, shape[0] - 1, shape[0] - 1])
    corner_f = np.array([0.0, shape[1] - 1, 0.0, shape[1] - 1])

    def rings_on(p: dict, f: float = 1.0) -> np.ndarray:  # the rings up to the detector's largest 2theta / f
        t = float(np.max(np.asarray(rings.pixel_tth_eta(corner_s, corner_f, p)[0])))
        return rings.ring_ds(lpars, sg, p["wavelength"], float(np.degrees(np.arctan(np.tan(np.radians(t)) / f))),
                             merge)  # fmt: skip

    sep = 2 * max(tols)
    start = rings.ring_offsets(px, rings_on(pars0), pars0, tols[0], n_eta, sep)["offset"]
    p1, centre, dist = pars0, None, None
    if search:
        p1, centre = rings.find_centre(px, pars0, max_shift, log=log)
        p1, dist = rings.find_distance(px, rings_on(p1, span[0]), p1, tols[0], tuple(span), log=log)
    ds_r = rings_on(p1)
    tth_max = float(np.degrees(np.arcsin(ds_r[-1] * p1["wavelength"] / 2) * 2)) if len(ds_r) else 0.0
    log(f"{len(ds_r)} rings up to 2theta {tth_max:.3f} deg")
    res = rings.fit_rings(px, ds_r, p1, tuple(free), tuple(tols), n_iter, n_eta, clip, log=log)
    end = rings.ring_offsets(px, ds_r, res["pars"], tols[-1], n_eta, sep)
    start = np.pad(start, ((0, max(len(ds_r) - len(start), 0)), (0, 0)), constant_values=np.nan)[: len(ds_r)]
    err = np.sqrt(np.diag(res["cov"]))
    log("fitted: " + ", ".join(f"{k} {res['pars'][k]:.8g} +- {e:.2g}" for k, e in zip(free, err)))

    resolved = {"dataset_file": os.path.abspath(source) if is_ds else "",
                "sparsefile": ds["sparsefile"] if is_ds else "", "image": "" if is_ds else os.path.abspath(source),
                "parfile": parfile, "phase": phase, "phase_file": loaded[phase]["file"], "space_group": sg, "lattice": lpars.tolist(), "detector_mask": mask_file or "", "spatial_correction": spatial_src,
                "n_scans": len(groups) if is_ds else 0, "tth_max": tth_max, "n_rings": len(ds_r),
                **{f"start_{k}": pars0[k] for k in fit.GEOMETRY if k != "lattice"}}  # fmt: skip
    with h5py.File(out, "w") as h:
        write_provenance(h, "rings", None, options, resolved, command)
        io_phases.write(h, loaded)
        g = h.create_group("geometry")
        for k, v in fit.imaged11_pars(res["pars"], geo.get("wedge", 0.0), geo.get("chi", 0.0)).items():
            g.attrs[k] = v
        g.attrs["lattice_scale"] = 1.0
        h["free"] = np.array(free, dtype="S")
        h["cov"] = res["cov"]
        h["tth"], h["used"] = end["tth"], end["used"]
        h["offset_start"], h["offset"], h["intensity"] = start, end["offset"], end["intensity"]
        h["offset"].attrs["eta_edges_deg"] = np.linspace(-180.0, 180.0, n_eta + 1)
        h.create_dataset("image", data=image.astype(np.float32), compression="lzf", chunks=True)
        if centre is not None and dist is not None:  # the searches' curves (anri.calib.plots)
            g = h.create_group("search")
            g["centre_start"] = centre["start"]
            for i, lv in enumerate(centre["levels"]):
                c = g.create_group(f"centre/{i}")
                c.attrs["step"] = lv["step"]
                c["centres"], c["sharpness"] = lv["centres"], lv["sharpness"]
            g["distance"], g["score"] = dist["distance"], dist["score"]
    write_results(out, {**{k: res["pars"][k] for k in free}, **{f"{k}_err": float(e) for k, e in zip(free, err)},
                        "rms_deg": res["rms"], "n_sectors": res["n_sectors"]})  # fmt: skip
    log(f"-> {out}")
    write_log(out, lines)
    return out


def stage_detector(
    source: str, out: str | None = None, *, parfile: str | None = None, scans: int = 2, min_counts: float = 300.0,
    max_spots: int = 400, window: int = 11, sensor: tuple | None = None, bandwidth: float | None = None,
    voxel: float | None = None, thickness: float = 0.0, convergence: tuple | None = None, free_radial: bool = True,
    split_tth: float | None = None,
    seed: int = 0, command: str | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Fit the detector's point spread, a core and a wing, to isolated spots in a scan's raw frames.

    The spots are found in the sparse pixels and fitted in the raw frames (every pixel, no segmentation cut), each in
    a window of its frame, around the blurs known from the instrument (:mod:`anri.calib.detector`). An undeformed
    crystal (e.g. a Si wafer piece) is best; on a deformed sample, ``free_radial`` gives each spot its own radial
    spread, so only a tail heavier than a Gaussian is taken as the detector's. A response measured once per detector
    and energy goes into the detector's table (``psf``: :func:`write_params`), which the renderer reads.

    Parameters
    ----------
    source
        An ImageD11 DataSet (``..._dataset.h5``) with its raw frames (masterfile)
    out
        Output file (default: ``<sample>_<dataset>_detector.h5`` in the working directory)
    parfile
        Geometry: an anri parameter file (``.toml``, with its detector's distortion and mask). Required: a DataSet's
        geometry is not read (``python -m anri.io import`` converts ImageD11's files)
    scans
        Number of the DataSet's scans to take spots from, spread over its interior
    min_counts, max_spots, window
        A spot's least total counts (sparse pixels), how many to fit at most (chosen at random, ``seed``) and its
        window's side (pixels, odd): wide enough for the wing, about 4 wing sd either side
    sensor
        (absorption length, thickness) of the detector's sensor, um, e.g. (111, 750) for CdTe at 43.6 keV. Default:
        the parameter file's detector ``sensor``, else no depth kernel (logged)
    bandwidth
        FWHM of d(lambda) / lambda (default: the parameter file's ``[beam] bandwidth``; one is needed)
    voxel
        Width across the beam of the volume a spot comes from, um (default: the DataSet's dty step; give it for a
        single rotation, e.g. the focused beam's width)
    convergence
        (horizontal, vertical) standard deviation of the beam's direction, rad, set by the focusing optics (default:
        the parameter file's ``[beam] convergence``; one is needed): about 0.2 px across the ring at 180 mm for Al CRLs
    thickness
        Its length along the beam, um: a radial box of about thickness x tan(2theta) (e.g. a 100 um cube rotating in a
        beam through its centre: 100 to 141 um, 112 on average). 0: none (a voxel of a scanning map)
    free_radial
        Each spot its own extra radial spread (a deformed sample); False for an undeformed crystal
    split_tth
        The response is also fitted to the spots below and above this 2theta (deg; default: their median): a
        detector's response is the same on both
    command, log
        The command line, if run from one (recorded), and progress messages

    Returns
    -------
    str
        The file written: the response ("response" attrs: core, wing, fraction, one and the log-likelihoods; "low"
        and "high" the same from each half of the spots), each spot ("spots"), and the windows with both fits'
        models ("windows": :func:`anri.calib.diagnostics.detector_profile` reads them)
    """
    import anri.io.imaged11 as io
    import anri.io.params as io_params

    from . import detector

    log, lines = recorder(log)
    options = {"source": source, "parfile": parfile, "scans": scans, "min_counts": min_counts,
               "max_spots": max_spots, "window": window, "sensor": list(sensor) if sensor else None,
               "bandwidth": bandwidth, "voxel": voxel, "thickness": thickness,
               "convergence": None if convergence is None else list(convergence),
               "free_radial": free_radial,
               "split_tth": split_tth,
               "seed": seed}  # fmt: skip
    ds = io.read_dataset(source)
    if not parfile:
        msg = "give parfile: an anri parameter file with the geometry (python -m anri.io import converts ImageD11's)"
        raise ValueError(msg)
    parfile = os.path.abspath(parfile)
    out = out or os.path.basename(source)[: -len("_dataset.h5")] + "_detector.h5"
    check_out(out, [source, ds["sparsefile"], ds["masterfile"], parfile])
    g = io_params.load_geometry(parfile, log=log)
    pars = g["pars"]
    resp = g["response"]  # the beam's spreads and the sensor: given, else the parameter file's, never assumed
    bandwidth = io_params.given("bandwidth", bandwidth, resp, log)
    convergence = io_params.given("convergence", None if convergence is None else tuple(convergence), resp, log)
    sensor = sensor if sensor is not None else resp.get("sensor")
    if sensor is None:
        log("detector: a thin sensor, no depth kernel (give sensor, or the detector's sensor)")
    if voxel is None:
        if len(ds["ybincens"]) < 2:
            msg = "one rotation (a single dty row): give voxel, the beam's width across"
            raise ValueError(msg)
        voxel = float(np.median(np.diff(ds["ybincens"])))
    files = io_params.detector_files(g)  # the parameter file's distortion and mask
    spatial = files["spatial"]
    good_mask = io.read_mask(files["mask"]) if files["mask"] else None
    names = ds["scans"]
    picks = [names[i] for i in np.unique(np.linspace(0, len(names) - 1, scans + 2)[1:-1].round().astype(int))]
    found = []
    for scan in picks:
        sp = io.read_sparse_frames(ds["sparsefile"], scan)
        sp_spots = detector.find_spots(sp["frame"], sp["row"], sp["col"], sp["intensity"], sp["shape"], min_counts,
                                       window)  # fmt: skip
        found += [(scan, *x) for x in zip(*(sp_spots[k] for k in ("frame", "row", "col", "counts")))]
        log(f"scan {scan}: {len(sp_spots['frame'])} isolated spots of {min_counts:g} counts or more")
    rng = np.random.default_rng(seed)
    found = [found[i] for i in sorted(rng.permutation(len(found))[:max_spots])]
    h = window // 2
    counts = np.zeros((len(found), window, window))
    good = np.ones((len(found), window, window), bool)
    for scan in picks:  # each raw frame read once, with all its spots
        for fr in sorted({f for s, f, *_ in found if s == scan}):
            img = io.read_raw_frames(ds["masterfile"], scan, range(fr, fr + 1), ds["detector"] or "eiger")
            ok = (img.sum(1) > 0)[:, None] & (img.sum(0) > 0)[None, :]  # module gaps: whole rows and columns of 0
            if good_mask is not None:
                ok &= good_mask
            for k, (s, f, r, c, _) in enumerate(found):
                if s == scan and f == fr:
                    counts[k] = img[r - h : r + h + 1, c - h : c + h + 1]
                    good[k] = ok[r - h : r + h + 1, c - h : c + h + 1]
    rows, cols = np.array([x[2] for x in found]), np.array([x[3] for x in found])
    terms = detector.spot_terms(rows, cols, pars, spatial, sensor, bandwidth, voxel, thickness, tuple(convergence))
    split = float(np.median(terms["tth"])) if split_tth is None else split_tth
    log(f"{len(found)} spots, 2theta {terms['tth'].min():.2f}-{terms['tth'].max():.2f} deg (split at {split:.2f}); "
        f"known radial blurs, median (px): sensor {np.median(np.sqrt(np.mean(terms['v'] + terms['r'] ** 2, 1))):.2f}"
        f", bandwidth, voxel and convergence {np.median(np.sqrt(terms['var_known'])):.2f}, thickness (box) "
        f"{np.median(terms['box']):.2f}")  # fmt: skip
    fits = detector.fit_response(counts, good, terms, free_radial,
                                 {"low": terms["tth"] < split, "high": terms["tth"] >= split}, log=log)  # fmt: skip
    a = fits["all"]
    log(f"point spread: core {a['core']:.3f} px, wing {a['wing']:.3f} px holding {a['fraction']:.3f} of the counts "
        "(python -m anri.calib params writes it as the detector's psf)")  # fmt: skip
    resolved = {"dataset_file": os.path.abspath(source), "sparsefile": ds["sparsefile"],
                "masterfile": ds["masterfile"], "parfile": parfile, "scans": picks, "voxel": voxel,
                "split_tth": split, "detector_mask": files["mask"], "bandwidth": bandwidth,
                "convergence": list(convergence), "sensor": None if sensor is None else list(sensor),
                "detector": g["detector"],
                "spatial_correction": files["spatial_source"]}  # fmt: skip
    with h5py.File(out, "w") as hf:
        write_provenance(hf, "detector", None, options, resolved, command)
        for name in ("all", "low", "high"):
            g = hf.create_group("response" if name == "all" else f"response/{name}")
            for k, v in fits[name].items():
                g.attrs[k] = v
        g = hf.create_group("spots")
        g["scan"] = np.array([x[0] for x in found], dtype="S")
        for k, v in (("frame", [x[1] for x in found]), ("row", rows), ("col", cols),
                     ("counts", [x[4] for x in found])):  # fmt: skip
            g[k] = np.asarray(v)
        for k in ("tth", "eta"):
            g[k] = terms[k]
        g["radial_sd"] = fits["radial_sd"]
        g = hf.create_group("windows")
        g["counts"], g["good"] = counts.astype(np.float32), good
        g["one"], g["two"] = fits["lam_one"].astype(np.float32), fits["lam_two"].astype(np.float32)
        g["radial_offset"] = fits["radial_offset"].astype(np.float32)
    write_results(out, {"core": a["core"], "wing": a["wing"], "fraction": a["fraction"], "one_gaussian": a["one"],
                        "gain": a["nll_one"] - a["nll_two"], "n_spots": a["n"],
                        **{f"{n}_{k}": fits[n][k] for n in ("low", "high") for k in ("core", "wing", "fraction")}})  # fmt: skip
    log(f"-> {out}")
    write_log(out, lines)
    return out


def write_pars(calib_file: str, folder: str) -> str:
    """Write a calibration (:func:`stage_fit` or :func:`stage_rings`) as parameter files in folder.

    ImageD11's ``geometry.par``, ``<phase>.par`` and ``pars.json``, and, where the phase came from a CIF, the CIF to
    index with next, ``<phase>.cif``: the phase's structure (from the CIF's text recorded in the provenance) with its
    lattice scaled by the fitted lattice scale, if it was free (:func:`anri.io.phases.write_cif`). ``pars.json``
    names the calibration file, so that the indexer's histogram stage, given it, records the calibration as its
    source (:func:`anri.io.imaged11.write_pars`). Returns the path of ``pars.json``.
    """
    import anri.io.imaged11 as io

    r = read_provenance(calib_file)["resolved"]
    with h5py.File(calib_file, "r") as h:
        geometry = {k: (v.item() if hasattr(v, "item") else v) for k, v in h["geometry"].attrs.items()}
    scale = float(geometry.pop("lattice_scale"))
    a = np.asarray(r["lattice"], float) * np.r_[scale, scale, scale, 1.0, 1.0, 1.0]
    name = r["phase"]
    path = io.write_pars(folder, geometry, {name: io.cell_from_lattice(a, int(r["space_group"]))}, source=calib_file)
    _write_cif(calib_file, name, a, folder)
    return path


def _write_cif(calib_file: str, name: str, lattice: np.ndarray, folder: str) -> str | None:
    """Write the phase's CIF at a calibrated lattice in folder, if the phase came from a CIF; return its path or None.

    The phase as read: the calibration's own provenance (rings), else its histogram stage's (fit).
    """
    import tempfile

    import anri.io.phases as io_phases

    read: dict = {}
    for f in chain(calib_file):
        with h5py.File(f, "r") as h:
            read = io_phases.read(h)
        if name in read:
            break
    ph = read.get(name)
    if ph is None or ph["kind"] != "cif":
        return None
    out = os.path.join(folder, f"{name}.cif")
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, f"{name}.cif")
        with open(src, "w") as f:
            f.write(ph["text"])
        io_phases.write_cif(src, out, lattice,
                            f"written by anri from {ph['file']} (sha256 {ph['sha256']}), lattice scaled by "
                            f"{os.path.abspath(calib_file)}")  # fmt: skip
    return out


# a free parameter of the fit, as (table, quantity, index into its value or None) of a parameter file
_FREE_AT = {"distance": ("pose", "distance", None), "z_center": ("pose", "centre", 0), "y_center": ("pose", "centre", 1),
            "tilt_x": ("pose", "tilts", 0), "tilt_y": ("pose", "tilts", 1), "tilt_z": ("pose", "tilts", 2),
            "wavelength": ("beam", "wavelength", None)}  # fmt: skip


def write_params(calib_file: str, path: str, detector: str | None = None) -> str:
    """Write a calibration (:func:`stage_fit`, :func:`stage_rings` or :func:`stage_detector`) as an anri parameter file.

    (:ref:`theory_parameters`, "What a calibration writes".)

    Each table it freed is a group (the detector's pose, whole; ``[beam]`` if it freed the wavelength), with the
    ``su`` of its free numbers, their correlation, and what the fit held. Started from an anri parameter file, the file
    names it as its base and writes nothing else; started from ImageD11's, it writes the whole geometry (``[gonio]``
    for a :func:`stage_fit`, with the histogram's instrument, roles and offsets and -y0 on ``dty``). A free lattice
    scale is written as a CIF beside it (:func:`write_pars`), named in ``[phases]``.

    Parameters
    ----------
    calib_file
        The calibration
    path
        The parameter file to write (``.toml``); refused if it exists
    detector
        The detector's name: by default the start's (an anri parameter file's), needed for ImageD11's

    Returns
    -------
    str
        path
    """
    import json

    import anri.io.imaged11 as io
    from anri.geom import instrument as instrument_mod
    from anri.io import params

    if os.path.exists(path):
        msg = f"{path} exists: not overwritten"
        raise FileExistsError(msg)
    prov = read_provenance(calib_file)
    r = prov["resolved"]
    if prov["stage"] == "detector":
        return _write_response(calib_file, path, detector)
    with h5py.File(calib_file, "r") as h:
        geometry = {k: (v.item() if hasattr(v, "item") else v) for k, v in h["geometry"].attrs.items()}
        free = [x.decode() for x in h["free"][()]]
        cov = np.asarray(h["cov"][()], np.float64)
    start = str(r["parfile"])
    anri_start = start.endswith(".toml")
    if anri_start:
        detector = detector or params.load_geometry(start)["detector"]
    if detector is None:
        msg = f"the calibration started from ImageD11's {start}: give the detector's name"
        raise ValueError(msg)
    # the detector in anri's lab: a ring fit keeps ImageD11's chi (in its tilt_x here), a scan's fit has none
    imported = io.import_pars(geometry, "um", detector)
    det = imported["detector"][detector]
    tables: dict = {}
    if not anri_start:
        tables = {"beam": imported["beam"], "detector": {detector: det}}
        if prov["stage"] == "calib":  # the scan's goniometer, from its histogram stage
            hist = next(f for f in chain(calib_file) if read_provenance(f)["stage"] == "histogram")
            o = read_provenance(hist)["options"]
            gonio = read_gonio(calib_file)
            inst = gonio["instrument"]
            offsets = {k: params.quantity(v, "deg" if inst["stages"][instrument_mod.index(inst, k)]["kind"] == "rotation"
                                          else "um", "imported") for k, v in gonio["offsets"].items()}  # fmt: skip
            offsets[gonio["dty"]] = params.quantity(-float(r["y0"]), "um", "imported")
            name = o["instrument"] if o["instrument"] in instrument_mod.INSTRUMENTS else os.path.abspath(o["instrument"])
            tables["gonio"] = {"instrument": name, "omega": gonio["omega"], "dty": gonio["dty"], "offsets": offsets}
    # the fitted groups: the pose whole, if any of it was free; the beam, if its wavelength was
    groups = {}
    if any(k in free for k, at in _FREE_AT.items() if at[0] == "pose"):
        groups["pose"] = {k: {**q, "source": "fitted"} for k, q in det["pose"].items()}
    if "wavelength" in free:
        groups["beam"] = {"wavelength": params.quantity(float(geometry["wavelength"]), "angstrom", "fitted")}
    sig = np.sqrt(np.diag(cov))
    held = [k for k in _FREE_AT if k not in free]
    held_names = [f"beam.{q}" if t == "beam" else f"detector.{detector}.pose.{q}" + ("" if i is None else f"[{i}]")
                  for t, q, i in (_FREE_AT[k] for k in held)]  # fmt: skip
    record = {"fitted": os.path.abspath(calib_file), "id": prov["id"], "held": held_names}
    for t, g in groups.items():
        order = [k for k in free if k in _FREE_AT and _FREE_AT[k][0] == t]  # its free numbers, in the order written
        order.sort(key=lambda k: (list(g).index(_FREE_AT[k][1]), _FREE_AT[k][2] or 0))
        for name, q in g.items():
            nums = [k for k in _FREE_AT if _FREE_AT[k][:2] == (t, name)]
            if not any(k in free for k in nums):
                continue  # held whole: no su
            su = [float(sig[free.index(k)]) if k in free else 0.0 for k in nums]
            q["su"] = su if isinstance(q["value"], list) else su[0]
        idx = [free.index(k) for k in order]
        _, corr = params.correlation(cov[np.ix_(idx, idx)])
        groups[t] = {"group": record, **g, "correlation": corr.tolist()}
    if "pose" in groups:
        tables.setdefault("detector", {}).setdefault(detector, {})["pose"] = groups["pose"]
    if "beam" in groups:
        tables["beam"] = groups["beam"]
    if "lattice" in free:
        scale = float(geometry["lattice_scale"])
        a = np.asarray(r["lattice"], float) * np.r_[scale, scale, scale, 1.0, 1.0, 1.0]
        cif = _write_cif(calib_file, r["phase"], a, os.path.dirname(os.path.abspath(path)))
        if cif is not None:
            tables["phases"] = {r["phase"]: cif}
    folder = os.path.dirname(os.path.abspath(path))
    head = f"# written by anri from the calibration {os.path.abspath(calib_file)}"
    if anri_start:  # what it did not fit: the start's
        head += "\nbase = [" + json.dumps(os.path.relpath(start, folder)) + "]"
    with open(path, "w", encoding="utf-8") as f:
        f.write(params.dumps_tables(params.relative(tables, folder), head))
    return path


def _write_response(detector_file: str, path: str, detector: str | None) -> str:
    """Write a fit of the detector's response (:func:`stage_detector`) as the detector's ``psf`` group (:func:`write_params`)."""
    import json

    from anri.io import params

    prov = read_provenance(detector_file)
    r = prov["resolved"]
    start = str(r["parfile"])
    anri_start = start.endswith(".toml")
    detector = detector or r.get("detector")
    if detector is None:
        msg = f"the fit started from ImageD11's {start}: give the detector's name"
        raise ValueError(msg)
    with h5py.File(detector_file, "r") as h:
        a = dict(h["response"].attrs)
    held = ["beam.bandwidth", "beam.convergence"] + ([f"detector.{detector}.sensor"] if r.get("sensor") else [])
    psf = {"group": {"fitted": os.path.abspath(detector_file), "id": prov["id"], "held": held},
           "core": params.quantity(float(a["core"]), "px", "fitted"),
           "wing": params.quantity(float(a["wing"]), "px", "fitted"),
           "fraction": params.quantity(float(a["fraction"]), "1", "fitted")}  # fmt: skip
    tables = {"detector": {detector: {"psf": psf}}}
    if not anri_start:  # what it held, from the options: written beside the fit
        tables["beam"] = {"bandwidth": params.quantity(float(r["bandwidth"]), "1"),
                          "convergence": params.quantity(list(r["convergence"]), "rad")}  # fmt: skip
        if r.get("sensor"):
            tables["detector"][detector]["sensor"] = params.quantity(list(r["sensor"]), "um")
    folder = os.path.dirname(os.path.abspath(path))
    head = f"# written by anri from the fit of the detector's response {os.path.abspath(detector_file)}"
    if anri_start:
        head += "\nbase = [" + json.dumps(os.path.relpath(start, folder)) + "]"
    with open(path, "w", encoding="utf-8") as f:
        f.write(params.dumps_tables(tables, head))
    return path


def run_command(path: str) -> str:
    """Return the ``python -m anri.calib`` command that remakes a rings or calibration file, with every option it recorded.

    Parameters
    ----------
    path
        From :func:`stage_rings` or :func:`stage_fit`
    """
    import shlex

    import anri.io.phases

    from .__main__ import parser

    p = read_provenance(path)
    opts = {k: v for k, v in p["options"].items() if k != "source"}  # positional, as resolved
    if p["stage"] == "rings":
        r = p["resolved"]
        opts["parfile"] = r["parfile"]  # as resolved: an absolute path
        with h5py.File(path, "r") as h:  # the phases as read: absolute paths
            read = anri.io.phases.read(h)
        if read:
            opts["phases"] = [f"{n}={ph['file']}" for n, ph in read.items()]
        args = [r["dataset_file"] or r["image"], "--out", os.path.abspath(path)]
        return shlex.join(command_line(parser(), "rings", args, opts))
    args = [p["source"]]
    if os.path.abspath(path) != stage_path(p["source"], "calib"):
        args += ["--out", path]
    return shlex.join(command_line(parser(), "fit", args, opts))


def commands(path: str) -> list[str]:
    """Return the commands that remake a rings or calibration file and every file before it, from the dataset, in order.

    A calibration's chain runs back through the indexer to the parameters it indexed with: when those were written
    by ``python -m anri.calib params`` (:func:`write_params`, an anri parameter file) or ``pars`` (:func:`write_pars`,
    ImageD11's), the indexer's histogram stage records the rings or calibration file they came from as its source. So a
    calibration made from powder rings gives four commands: ``rings``, ``params`` (or ``pars``), the indexer's ``run`` (:func:`anri.index.stages.run_command`, with ``--outdir`` where its
    files are) and ``fit``.

    Parameters
    ----------
    path
        From :func:`stage_rings` or :func:`stage_fit`
    """
    import shlex

    from anri.index.stages import run_command as index_command

    files = list(reversed(chain(path)))  # the first stage first
    stages = [read_provenance(f)["stage"] for f in files]
    out = []
    for i, (f, stage) in enumerate(zip(files, stages)):
        after = stages[i + 1] if i + 1 < len(files) else None
        if stage in ("rings", "calib"):
            out.append(run_command(f))
            if after == "histogram":  # its parameters, which the indexer read
                parfile = read_provenance(files[i + 1])["resolved"]["parfile"]
                if parfile.endswith(".toml"):  # an anri parameter file (python -m anri.calib params)
                    out.append(shlex.join(["python", "-m", "anri.calib", "params", f, parfile]))
                else:  # ImageD11's files (python -m anri.calib pars)
                    out.append(shlex.join(["python", "-m", "anri.calib", "pars", f, os.path.dirname(parfile)]))
        elif after is None or after in ("rings", "calib"):  # the last file of an indexer's run
            out.append(f"{index_command(f)} --outdir {shlex.quote(os.path.dirname(os.path.abspath(f)))}")
    return out
