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
    read_tables,
    recorder,
    refuse_old,
    stage_path,
    upstream,
    write_gonio,
    write_log,
    write_provenance,
    write_results,
    write_tables,
)

FREE = ("distance", "y_center", "z_center", "tilt_x", "tilt_y", "tilt_z", "wavelength")
COMPONENTS = ("xx", "yy", "zz", "yz", "xz", "xy")  # the strain's six components, as (i, j) in IJ
IJ = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))



def _write_eigen(ds: h5py.Dataset, res: dict) -> None:
    """Attach a fit's least-determined combination (:func:`anri.calib.fit.determined`) to its covariance's dataset."""
    ds.attrs["eigen"], ds.attrs["determined"], ds.attrs["weak"] = res["eigen"], res["determined"], res["weak"]
    ds.attrs["eigen_names"] = list(res["eigen_vector"])
    ds.attrs["eigen_vector"] = np.array(list(res["eigen_vector"].values()), float)


def write_geometry(h: h5py.File, pars: dict, detector: str, shape: tuple | None, lattice_scale: float) -> None:
    """Store a fit's geometry in a stage file: the group ``geometry``, and the dataset ``lattice_scale``.

    The geometry is the tables of an anri parameter file (:func:`anri.io.provenance.write_tables`): ``beam`` (the
    wavelength) and ``detector/<name>`` (:func:`anri.io.params.detector_table`: its pose, pixel size and
    orientation), in anri's lab. The rotation axis's tilt is the goniometer's (``gonio``), not the detector's. The
    translation is not stored: it is where the calibrant sat, not the instrument's.
    """
    from anri.io import params

    tables = {"beam": {"wavelength": params.quantity(float(pars["wavelength"]), "angstrom", "fitted")},
              "detector": {detector: params.detector_table(pars, shape, "fitted")}}  # fmt: skip
    write_tables(h.create_group("geometry", track_order=True), tables)
    h["lattice_scale"] = float(lattice_scale)


def read_geometry(path: str) -> dict:
    """Read the geometry :func:`write_geometry` stored in a rings, scan or rotation calibration.

    Returns
    -------
    dict
        "tables" (``beam`` and ``detector``), "detector" (its name), "pars" (the detector's parameters and the
        wavelength in the lab, :func:`anri.io.params.lab_pars`) and "lattice_scale"
    """
    from anri.io import params

    with h5py.File(path, "r") as h:
        if "geometry" not in h or "beam" not in h["geometry"] or "lattice_scale" not in h:
            refuse_old(path, read_provenance(path)["stage"], "its geometry as ImageD11's parameters")
        tables = read_tables(h["geometry"])
        scale = float(h["lattice_scale"][()])
    name, pars = params.lab_pars(tables)
    return {"tables": tables, "detector": name, "pars": pars, "lattice_scale": scale}


def select_occupancy(f: np.ndarray, min_occ: float) -> np.ndarray:
    """Return which of a fit's occupancies [V, K] the calibration uses: those above ``min_occ`` x the largest."""
    return f > min_occ * f.max()


def load_inputs(fit_file: str, peaks: str | None = None, min_occ: float = 0.01, free: tuple = ()) -> dict:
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
        parameters, :func:`anri.calib.fit.base_pars`, with the histogram stage's goniometer, "gonio"); "detector" and
        "shape" (the parameter file's detector); "histogram" and "fit" (the resolved provenance of those stages)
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

    start = io_params.load_geometry(hr["parfile"], refit=_refit(free))
    spatial = io_params.detector_files(start)["spatial"]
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
        "detector": start["detector"],
        "shape": start["shape"],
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
        The file written: the fitted geometry ("geometry" and "lattice_scale": :func:`write_geometry`), the covariance of
        the free parameters, each orientation's UBI and the strain left with its lattice free, and the matched peaks
    """
    from . import fit

    log, lines = recorder(log)
    if set(free) & set(fit.TRANSLATION):
        msg = "a scan's voxels are placed by dty: its map's translation (t_x, t_y) is not left free (cal-translation)"
        raise ValueError(msg)
    options = {"peaks": peaks, "free": list(free), "tols": list(tols), "n_iter": n_iter,
               "clip": clip, "extra_rounds": extra_rounds, "row_step": row_step, "min_occ": min_occ, "min_peaks": min_peaks}  # fmt: skip
    d = load_inputs(fit_file, peaks, min_occ, free)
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
        write_geometry(h, res["pars"], d["detector"], d["shape"], res["pars"]["lattice"])
        write_gonio(h, d["gonio"])
        h["free"] = np.array(free, dtype="S")
        h["cov"], h["sig"], h["ubi"] = res["cov"], res["sig"], res["ubi"]
        _write_eigen(h["cov"], res)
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
               "last_round_moved_sigma": float(res["moved"].max()), "eigen": res["eigen"],
               "determined": res["determined"]}  # fmt: skip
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
    The goniometer (the rotation axis's tilt) stays the parameter file's unless ``free`` holds "offsets"; y0 too, or,
    where it gives none, the scan's dty reading (:eq:`cal-rot-y0`: the axis on the beam, a gauge that moves only the beam
    centre).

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
        Free parameters (:data:`anri.calib.fit.GEOMETRY`): a calibrant frees "wavelength", any other sample "lattice".
        "offsets" adds the goniometer's stage offsets the data determine (:eq:`cal-offsets-select`: a single rotation
        determines the wedge; the others are held, each logged with what it trades with), fitted as
        ``gonio.offsets.<stage>`` and written in the file's goniometer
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
    tables, _ = io_params.read(parfile, refit=_refit(free))
    gonio_t = tables.get("gonio") or {}
    instrument, omega, dty = (instrument or gonio_t.get("instrument"), omega or gonio_t.get("omega"),
                              dty or gonio_t.get("dty"))  # fmt: skip
    if instrument is None or omega is None or dty is None:
        msg = "give instrument, omega and dty (or [gonio] in the parameter file): never inferred"
        raise ValueError(msg)
    g = io_params.load_geometry(parfile, instrument, omega, dty, log=log, refit=_refit(free))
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
    ipars = {**g["pars"], **io.cell_from_lattice(lpars, sg)}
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

    dty_read = np.unique(np.asarray(ds["dty"], float))
    if g["y0"] is not None:
        y0, why = float(g["y0"]), f"the parameter file's ({dty} offset)"
    elif len(dty_read) == 1:  # a gauge (cal-rot-y0): the axis on the beam at the scan's dty
        y0, why = float(dty_read[0]), f"the scan's {dty} reading: the axis taken on the beam"
    else:
        msg = f"{source} reads {len(dty_read)} values of {dty} and {parfile} gives no y0: give its {dty} offset"
        raise ValueError(msg)
    log(f"y0 {y0:.6g} um, {why}")
    pars0 = fit.base_pars(g["pars"], g["gonio"], y0)
    t0 = np.zeros((len(ubi), 3))
    stages = tuple(st["name"] for st in g["gonio"]["instrument"]["stages"]) if "offsets" in free else ()
    free = tuple(k for k in free if k != "offsets")
    log("start (" + parfile + "): " + ", ".join(f"{k} {pars0[k]:.7g}" for k in free))
    res = fit.calibrate_grains(pk, ubi, t0, pars0, free, tuple(tols), n_iter, clip, extra_rounds, heights, stages,
                               log=log)  # fmt: skip
    free = res["free"]
    fitted_offsets = {k[len(fit.OFFSET) :]: res["pars"][k] for k in free if k.startswith(fit.OFFSET)}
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
                "instrument": instrument, "omega": omega, "dty": dty, "y0": y0, "n_grains": len(ubi),
                "n_strong": int(strong.nrows), **{f"start_{k}": pars0[k] for k in fit.GEOMETRY},
                **{f"start_{fit.OFFSET}{k}": float(g["gonio"]["offsets"].get(k, 0.0)) for k in fitted_offsets}}  # fmt: skip
    m = res["matched"]
    with h5py.File(out, "w") as h:
        write_provenance(h, "rotation", None, options, resolved, command)
        write_geometry(h, res["pars"], g["detector"], g["shape"], res["pars"]["lattice"])
        # the y0 used, as dty's offset, and the offsets fitted
        write_gonio(h, {**g["gonio"], "offsets": {**g["gonio"]["offsets"], dty: -y0, **fitted_offsets}})
        h["free"] = np.array(free, dtype="S")
        h["cov"], h["sig"], h["ubi"], h["t"] = res["cov"], res["sig"], res["ubi"], res["t"]
        _write_eigen(h["cov"], res)
        h["strain"], h["n_peaks"] = E, st["n_peaks"]
        for k, v in m.items():
            h.create_dataset(f"matched/{k}", data=np.asarray(v), compression="lzf" if np.asarray(v).size > 1000 else None)
        for k in ("sc", "fc", "omega", "dty", "row", "intensity"):
            h[f"matched/{k}"] = pk[k][m["index"]]
    results = {**{k: res["pars"][k] for k in free}, **{f"{k}_err": float(e) for k, e in zip(free, err)},
               "grains": len(ubi), "peaks_matched": len(m["index"]), "sigma_sc_px": float(res["sig"][0]),
               "sigma_fc_px": float(res["sig"][1]), "sigma_omega_deg": float(res["sig"][2]),
               "last_round_moved_sigma": float(res["moved"].max()), "eigen": res["eigen"],
               "determined": res["determined"]}  # fmt: skip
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
    files = io_params.detector_files(io_params.load_geometry(parfile, refit=_refit(free)))  # its distortion and mask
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
    g = io_params.load_geometry(parfile, log=log, refit=_refit(free))
    geo, det_name, det_shape = g["pars"], g["detector"], g["shape"]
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
        write_geometry(h, res["pars"], det_name, det_shape, 1.0)
        h["free"] = np.array(free, dtype="S")
        h["cov"] = res["cov"]
        _write_eigen(h["cov"], res)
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
                        "rms_deg": res["rms"], "n_sectors": res["n_sectors"], "eigen": res["eigen"],
                        "determined": res["determined"]})  # fmt: skip
    log(f"-> {out}")
    write_log(out, lines)
    return out


def _axial(sc: np.ndarray, fc: np.ndarray, pars: dict, etacut: float) -> np.ndarray:
    """Which peaks (corrected pixels sc, fc; ImageD11's geometry ``pars``) have ``|sin eta|`` at or below ``etacut``."""
    import jax.numpy as jnp

    from . import fit, rings

    _, eta = rings.pixel_tth_eta(jnp.asarray(sc, float), jnp.asarray(fc, float), fit.base_pars(pars))
    return np.abs(np.sin(np.radians(np.asarray(eta)))) <= etacut


def stage_detector(
    source: str, out: str | None = None, *, parfile: str | None = None, size: float | None = None,
    knots: int = 25, likelihood: str = "poisson", max_rate: float | None = None, max_value: float | None = None,
    variance: tuple | None = None, frames: int = 9, slow_frames: int = 25, pixels: int = 15,
    slow_pixels: int = 21, max_spots: int = 600, max_iter: int = 100, one_convergence: bool = False,
    hold: str | None = None, etacut: float | None = None, edge: float | None = None, seed: int = 0,
    command: str | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Fit the beam's spreads and the detector's point spread to a calibrated crystal's spots in raw frames.

    (Theory page, detector: "The detector stage".) The single rotation of an undeformed crystal (e.g. a silicon cube),
    calibrated by :func:`stage_rotation`, gives every spot's reflection and centre; each isolated one is read in a
    window of raw frames and pixels and rendered there (:func:`anri.fwd.render.render_peaks`), and all are fitted
    together (:func:`anri.calib.detector.fit_spots`): the bandwidth, both convergences, the point spread (a core, a
    wing and its fraction) and the crystal's path length along the beam at each omega (any shape: the sd of the
    sources along the beam, at ``knots`` omegas). In a box beam (the parameter file's ``[beam] profile = "box"``, with
    its ``size``) the whole crystal is lit: it is one source with a covariance instead (theory page, detector:
    :eq:`det-box-cov`), of which the spots determine the four numbers that turn with omega (fitted) and not its
    vertical variance or horizontal mean, which trade exactly with the point spread's slow and fast cores
    (:eq:`det-box-determines`): those are held at a cube's of edge ``size``, and the cores fitted are conditional on
    them. The convergence is held (the source's angular size, which moves no spot measurably), and the stage checks that
    the box of the fitted covariance stays inside the beam's flat top. The sensor's kernel is given (the detector's
    ``sensor``), the crystal's orientation spread taken as zero. The spots are fitted twice: all of them, then those
    whose predicted instantaneous peak rate (:func:`anri.calib.detector.peak_rate`) is inside the counter's linear
    range (``max_rate``), or, for an integrating detector, whose predicted brightest cell is below ``max_value``; the
    second is the result. :func:`write_params` writes it into the parameter file. Both covariances are reported: the
    model-based one and the sandwich over spots (:func:`anri.calib.detector.sandwich`), robust to correlated pixels;
    and the correlation matrix's smallest eigenvalue, below :data:`anri.maths.utils.EIGEN_ZERO` a combination the
    data do not determine, below :data:`anri.maths.utils.EIGEN_MIN` one they determine weakly (:func:`anri.maths.utils.least_determined`).

    Parameters
    ----------
    source
        A single rotation's calibration (``..._rotation.h5``, :func:`stage_rotation`) of one crystal
    out
        Output file (default: the source's name, ``_rotation.h5`` replaced by ``_detector.h5``, in the working
        directory)
    parfile
        An anri parameter file (``.toml``) written from the rotation (``python -m anri.calib params``): the geometry
        (the pose and wavelength the rotation fitted, refused otherwise, on the rotation's goniometer), the detector's
        distortion, mask, sensor and ``max_rate``, and the start of the beam's spreads and point spread. Required
    size
        The crystal's rough size along the beam, um: the start of its path length (fitted), or in a box beam its
        size, the edge of the cube of its volume, held (the cores fitted are conditional on it). Required
    knots
        Omegas, evenly over the scan, at which the path length is fitted (linear in its log between them); not in a
        box beam
    likelihood
        The pixels' noise: "poisson", a photon counter's counts; "quasi", an integrating detector's ADU (e.g. a
        Frelon), by the quasi-likelihood of a variance linear in the mean (theory page, detector: "An integrating
        detector")
    max_rate
        A photon counter's linear range, counts / s per pixel (default: the detector's ``max_rate``; one is needed
        with "poisson"). The detector's is a continuous beam's: where the ring's filling mode is not quasi-continuous,
        or not recorded (:func:`anri.calib.detector.quasi_continuous`), the stage refuses unless this is given
    max_value
        An integrating detector's linear range, ADU per pixel and frame (default: the detector's ``max_value``; one
        is needed with "quasi"): cells at or above it are censored, and the result fits the spots predicted below it
    variance
        With "quasi": the detector's variance, slope (ADU) and intercept (ADU^2), V = a mu + b, measured from data
        (flat fields and darks, or the background between spots) and held (theory page, detector: "An integrating
        detector"): a variance refitted to a model's residuals takes up the model's misfit. Required with "quasi"
    frames, pixels
        The window of a spot crossing in a frame or so: frames, and pixels a side (odd)
    slow_frames, slow_pixels
        The window of a slow spot (its predicted omega sd over half a frame: near the rotation axis)
    max_spots
        Spots fitted at most: every slow one, then fast ones chosen at random (``seed``)
    max_iter
        Fisher-scoring iterations of each joint fit (it stops sooner when a step gains less than
        :data:`anri.calib.detector.TOL` in log-likelihood), after a warm start of each spot's own parameters (at most
        :data:`anri.calib.detector.WARM_ITER` iterations)
    one_convergence
        Fit one convergence for both directions (ky = kz): where the core and the convergences cannot be told apart
        (few slow spots below ``max_rate``) and the lens is filled alike in both directions
    hold
        Shared values held, comma-separated, of "bandwidth", "convergence" and "psf" (e.g. "psf,bandwidth"), at the
        parameter file's: fitted on another rotation and shared, such as a second lens's at the same energy (theory
        page, parameters: the worked example), which :func:`write_params` records as held, with the fits they came
        from; "length", the crystal's path length at every knot held at ``size`` (theory page, detector: "The
        detector stage"), where the free length stops in a worse optimum; and in a box beam "shape", the crystal's
        covariance held at a cube's
    etacut
        Spots with ``|sin eta|`` at or below it are not fitted, as the indexer's ``etacut``: near the rotation axis a
        spot's predicted omega errs by the geometry's error over ``|tan eta|`` (ten times at ``|sin eta|`` = 0.1), and
        a spot predicted a frame from its light cannot be fitted (theory page, detector: "The detector stage"). None:
        every spot
    edge
        Degrees: spots crossing in one frame whose predicted omega lies within it of an edge of a frame's exposed
        range, or in a gap between ranges (an interlaced scan's, widened by a shutter's delay), are not fitted: only
        the far tail of their omega profile is recorded, which the model does not describe (theory page, detector:
        "The detector stage"). None: every spot
    command, log
        The command line, if run from one (recorded), and progress messages

    Returns
    -------
    str
        The file written: the fits ("fit" the result, "fit_all" every spot: attributes of :data:`anri.calib.detector.SHARED`,
        their standard errors, model-based and robust, the likelihood, the correlation matrix's smallest eigenvalue
        ("eigen", "eigen_vector", "eigen_names", "determined", "weak") and, with "quasi", the variance given; "correlation" and "correlation_robust" datasets), each spot ("spots": hkl, branch, omega, group,
        "rate" (counts / s) or "peak" (ADU), the prediction against the linear range, use, the fit's parameters, in
        the frames' units) and the windows ("windows/<group>": counts, good, lam, in the frames' units)
    """
    import anri.io.imaged11 as io
    import anri.io.params as io_params
    from anri.fwd.render import _undistort, make_row
    from anri.io import bliss

    from . import detector

    log, lines = recorder(log)
    options = {"source": source, "parfile": parfile, "size": size, "knots": knots, "likelihood": likelihood,
               "max_rate": max_rate, "max_value": max_value, "variance": None if variance is None else list(variance),
               "frames": frames, "slow_frames": slow_frames, "pixels": pixels, "slow_pixels": slow_pixels,
               "max_spots": max_spots, "max_iter": max_iter, "one_convergence": one_convergence, "hold": hold,
               "etacut": etacut, "edge": edge, "seed": seed}  # fmt: skip
    prov = read_provenance(source)
    if prov["stage"] != "rotation":
        msg = f"{source} is a {prov['stage']} file: give a single rotation's calibration (python -m anri.calib rotation)"
        raise ValueError(msg)
    if not parfile or size is None:
        msg = "give parfile (the detector's distortion, mask, sensor and max_rate) and size (the crystal's along the beam, um)"
        raise ValueError(msg)
    parfile = os.path.abspath(parfile)
    rr = prov["resolved"]
    ds = io.read_dataset(rr["dataset_file"])
    out = out or os.path.basename(source).replace("_rotation.h5", "") + "_detector.h5"
    check_out(out, [source, ds["masterfile"], parfile])
    # the geometry: the parameter file's, written from the rotation (its fitted pose and wavelength), on its goniometer
    g = io_params.load_geometry(parfile, rr["instrument"], rr["omega"], rr["dty"], log=log)
    _check_rotation_geometry(io_params.load(parfile)["tables"], source, parfile, g["detector"])
    gonio, rot_gonio = g["gonio"], read_gonio(source)

    def turns(gn: dict) -> tuple:  # the instrument and its offsets, but dty's: y0 is set below
        return gn["instrument"]["text"], {k: float(v) for k, v in gn["offsets"].items() if k != gn["dty"]}

    if turns(gonio) != turns(rot_gonio):
        msg = f"{parfile}'s goniometer is not the rotation {source}'s: give the parameter file written from that rotation"
        raise ValueError(msg)
    resp = g["response"]
    if resp.get("sensor") is None:
        msg = "the detector's sensor (absorption length, thickness) is needed: the fit cannot tell it from the crystal's length"
        raise ValueError(msg)
    rate_given = max_rate is not None
    quasi = likelihood == "quasi"
    if likelihood not in ("poisson", "quasi"):
        msg = f"likelihood {likelihood!r}: 'poisson' (a photon counter) or 'quasi' (an integrating detector's ADU)"
        raise ValueError(msg)
    if quasi and (variance is None or len(variance) != 2 or variance[0] <= 0):
        msg = "give variance: the detector's ADU variance, slope (> 0, ADU) and intercept (ADU^2), V = a mu + b, measured"
        raise ValueError(msg)
    limit = io_params.given("max_value" if quasi else "max_rate", max_value if quasi else max_rate, resp, log)
    ab = (float(variance[0]), float(variance[1])) if quasi and variance is not None else (1.0, 0.0)  # "poisson": as they are
    held = tuple(x.strip() for x in (hold or "").split(",") if x.strip())
    if set(held) - set(detector.HOLD) or (one_convergence and "convergence" in held):
        msg = (f"hold {hold!r}: comma-separated, of {sorted(detector.HOLD)}" if set(held) - set(detector.HOLD) else
               "one_convergence fits the convergence: it cannot be held too")  # fmt: skip
        raise ValueError(msg)
    halo = resp.get("fluorescence") is not None  # the sensor's K-fluorescence halo in place of the wing (det-halo)
    blur = resp.get("psf_blur") is not None  # a phosphor's light spread by depth (det-blur), fitted from its start
    aniso = resp.get("psf_core_slow") is not None  # a core wider along the slow axis (det-psf-slow), fitted from its start
    for h, key in (("bandwidth", "bandwidth"), ("convergence", "convergence"), ("psf", "psf"),
                   ("psf", "psf_halo" if halo else "psf_wing")):  # fmt: skip
        if h in held and resp.get(key) is None:
            msg = f"hold {h}: the parameter file has no {key} to hold"
            raise ValueError(msg)
    # a box beam lights the whole crystal: a box of fitted edges, not a chord (det-box); its convergence, the source's
    # angular size, moves no spot measurably, so it is held (the optics table's, else detector.BOX_CONVERGENCE)
    box = resp.get("profile") == "box"
    if box and one_convergence:
        msg = "a box beam holds the convergence (det-box): one_convergence does not apply"
        raise ValueError(msg)
    if "shape" in held and not box:
        msg = "hold shape: a box crystal's covariance ([beam] profile = \"box\"); a chord along the beam is fitted"
        raise ValueError(msg)
    if "length" in held and box:
        msg = "hold length: a chord's; a box crystal's size is always held at size (det-box-cov)"
        raise ValueError(msg)
    if box and resp.get("size") is None:
        msg = "a box beam needs its size ([beam] size, (h, v) um): the stage checks the crystal is wholly inside it"
        raise ValueError(msg)
    if box and "convergence" not in held:
        held = (*held, "convergence")
        log("a box beam: the crystal one source with its covariance (det-box-cov), the convergence held at "
            + (f"the optics table's {resp['convergence']}" if resp.get("convergence") else
               f"{detector.BOX_CONVERGENCE:g} rad, the source's angular size"))  # fmt: skip
    files = io_params.detector_files(g)
    with h5py.File(source, "r") as h:
        if len(h["ubi"]) != 1:
            msg = f"{source} holds {len(h['ubi'])} grains: the detector stage takes one crystal"
            raise ValueError(msg)
        ubi, centre = h["ubi"][0], h["t"][0]
        m = {k: h[f"matched/{k}"][()] for k in ("hkl", "branch", "sc", "fc", "omega", "dty")}
    dty = float(np.median(m["dty"]))
    ell, thick = resp["sensor"]
    # y0: the parameter file's (params writes the rotation's there; another moves the pose with the beam,
    # par-beam-move), else the rotation's (cal-rot-y0)
    y0 = float(g["y0"]) if g["y0"] is not None else float(prov["resolved"].get("y0", 0.0))
    geom = io.geom_from_pars(g["pars"], gonio, y0, 0.0, 0.0, 0.0, 1e4, 1.0, sensor=(1 / ell, thick))
    if files["spatial"] is not None:
        geom["spatial"] = files["spatial"]
    scan = ds["scans"][0]
    omega = np.asarray(ds["omega"][0], float)
    # each frame's own range where recorded (a CCD's readout, interlaced scans), moved on by a shutter's delay
    ranges = io.read_omega_ranges(ds, delay=resp.get("shutter_delay"))
    if resp.get("shutter_delay"):
        log(f"frames' ranges moved on by the shutter's delay, {resp['shutter_delay'] * 1e3:.3g} ms (ps-shutter)")
    row = make_row(omega, np.full_like(omega, dty), omega_range=None if ranges is None else ranges[0])
    om_sorted, order = np.asarray(row["omega_sorted"]), np.asarray(row["order"])
    step = float(np.median(np.diff(np.asarray(row["omega_edges"]))))  # the cells' width, for slow spots
    swept = float(np.median(np.asarray(row["omega_hi"]) - np.asarray(row["omega_lo"])))  # omega a frame exposed
    with h5py.File(ds["masterfile"], "r") as h:
        det_name = ds["detector"] or "eiger"
        exposure = None if quasi else float(  # the rate's time: a photon counter's only
            h[f"{scan.partition('::[')[0]}/instrument/{det_name}/acq_parameters/acq_expo_time"][()])
        det_shape = tuple(h[f"{scan.partition('::[')[0]}/measurement/{det_name}"].shape[1:])
    # the detector's max_rate is a continuous beam's: a pixel counts at most once per bunch in a pulsed fill mode (a
    # photon counter's; an integrating detector's max_value is per frame, whatever the fill)
    fill = bliss.filling_mode(ds["masterfile"], scan)
    if not quasi and detector.quasi_continuous(fill) is not True:
        what = (f"the ring's filling mode {fill!r} is not quasi-continuous" if detector.quasi_continuous(fill) is False
                else f"the ring's filling mode ({fill!r}) is not known to be quasi-continuous")  # fmt: skip
        if not rate_given:
            msg = (f"{what}: the detector's max_rate ({max_rate:.3g} counts/s, a continuous beam's) does not apply; give "
                   "the counter's linear range in this fill mode (--max-rate)")  # fmt: skip
            raise ValueError(msg)
        log(f"{what}: max_rate {max_rate:.3g} counts/s as given")
    good_px = io.read_mask(files["mask"]) if files["mask"] else np.ones(det_shape, bool)
    # starts: the parameter file's values where it has them, else a photon counter's (the Eiger's); an integrating
    # detector's light spreads over ~1 pixel or more (its phosphor), from which a start of 0.15 pixel stalls
    if quasi and not resp.get("psf"):
        msg = (f"give the point spread's start in the parameter file ([detector.{g['detector']}.psf] core, wing, "
               "fraction): an integrating detector's light spread is its phosphor's, not a photon counter's 0.15 pixel")
        raise ValueError(msg)
    for key, default in (("bandwidth", "1e-3 FWHM"), ("convergence", "(6e-5, 6e-5) rad"), ("psf", "0.15 px"),
                         ("psf_halo", "0.3") if halo else ("psf_wing", "(0.1, 1.3 px)")):  # fmt: skip
        if not resp.get(key) and not (box and key == "convergence"):  # a box beam's: logged above
            log(f"start: no {key} in the parameter file, {default}")
    conv = resp.get("convergence") or ((detector.BOX_CONVERGENCE,) * 2 if box else (6e-5, 6e-5))
    psf_w = resp.get("psf_wing") or (0.1, 1.3)
    start = {"bandwidth": (resp.get("bandwidth") or 1e-3) / 2.3548, "ky": conv[0], "kz": conv[1],
             "core": resp.get("psf") or 0.15, "wing": psf_w[1], "fraction": psf_w[0],
             "length": float(size), "blur": resp.get("psf_blur") or 1.0,
             **({"core_slow": resp["psf_core_slow"]} if aniso else {})}  # fmt: skip
    halo_mix, halo_resolved = None, {}
    if halo:  # the halo's kernel from the sensor (det-halo), as Gaussians the renderer draws (det-psf-mix)
        if not quasi and resp.get("threshold") is None:
            msg = "a photon counter's halo needs its lower threshold (the detector's threshold): it decides what counts"
            raise ValueError(msg)
        from anri.fwd import response

        hal = response.sensor_halo(resp, io_params.HC / g["pars"]["wavelength"], (g["pars"]["y_size"], g["pars"]["z_size"]),
                                   None if quasi else resp["threshold"])  # fmt: skip
        if hal is None:  # halo is set by the sensor's fluorescence lines, so sensor_halo has them
            msg = "the sensor's fluorescence lines are needed for its halo"
            raise ValueError(msg)
        a_h, s_h, err_h = hal["shares"], hal["sds"], hal["error"]
        halo_mix = (a_h, s_h)
        halo_resolved = {"halo_lines": [list(x) for x in hal["lines"]], "halo_error": err_h}
        start["fraction"] = resp.get("psf_halo") or 0.3
        log(f"the sensor's K-fluorescence halo (det-halo): {len(hal['lines'])} lines in {thick:g} um, primary "
            f"absorption length {ell:g} um, " + ("by their energy" if quasi else f"counted above {resp['threshold']:g} keV")
            + f"; as {len(a_h)} Gaussians of sd {np.round(s_h, 2).tolist()} px holding {np.round(a_h, 3).tolist()} "
            f"(encircled energy within {err_h:.2g}), each convolved with the core")  # fmt: skip
    if box:
        log(f"the crystal's size held at {float(size):g} um (the edge of the cube of its volume), its covariance's "
            "shape " + ("held: a cube's" if "shape" in held else "fitted where it turns with omega") + "; its vertical "
            "variance and horizontal mean are held at a cube's (det-box-determines), so the cores fitted are conditional"
            f": a crystal of horizontal size a_h moves the core's variance by ({float(size):g}^2 - a_h^2) / 12 p^2, one "
            "of vertical size a_v the slow core's by as much in a_v (det-box-cov)")
    # the spots: raw pixel and frame of each matched peak, slow or fast by its predicted omega spread
    import jax
    import jax.numpy as jnp

    # one jitted call over every spot, the maps passed as arguments (copied to the device once): spot by spot, each
    # call ran ~100 small operations outside jit and copied the 72 MB maps again, which took over 20 minutes
    if "spatial" in geom:
        undistort = jax.jit(jax.vmap(lambda mu, dx, dy: _undistort(mu, {"spatial": (dx, dy)})[0], (0, None, None)))
        raw = np.asarray(undistort(jnp.asarray(np.stack([m["sc"], m["fc"]], 1)), *map(jnp.asarray, geom["spatial"])))
    else:
        raw = np.stack([m["sc"], m["fc"]], 1)
    fr = np.clip(np.searchsorted(om_sorted, m["omega"]), 0, len(omega) - 1)  # in omega order
    sig_om = detector.omega_spread(ubi, centre, m["hkl"], m["branch"], geom, dty, start["bandwidth"], start["ky"],
                                   start["kz"])  # fmt: skip
    slow = sig_om > step / 2
    near = np.zeros(len(fr), bool)  # another matched peak in the window: not isolated
    half = np.where(slow, max(slow_frames, slow_pixels), max(frames, pixels)) // 2 + 1
    for k in range(len(fr)):
        dfr = np.abs(fr - fr[k]) <= np.where(slow, slow_frames, frames) // 2 + np.where(slow[k], slow_frames, frames) // 2
        dpx = np.max(np.abs(raw - raw[k]), 1) <= half + half[k]
        near[k] = np.sum(dfr & dpx) > 1
    axial = np.zeros(len(fr), bool)  # near the rotation axis: |sin eta| at or below etacut, not fitted
    if etacut is not None:
        axial = _axial(m["sc"], m["fc"], g["pars"], etacut)
        log(f"etacut {etacut:g}: {int(np.sum(axial))} matched peaks with |sin eta| at or below it not fitted")
    at_edge = np.zeros(len(fr), bool)
    if edge is not None:  # crossing at a frame's edge or in a gap: only its omega profile's tail recorded, not fitted
        om_pred = detector.omega_centre(ubi, centre, m["hkl"], m["branch"], geom, dty)
        d_edge = detector.edge_distance(om_pred, np.asarray(row["omega_lo"]), np.asarray(row["omega_hi"]))
        at_edge = ~slow & (d_edge < edge)
        off = np.median(np.abs((om_pred - m["omega"] + 180.0) % 360.0 - 180.0))  # the prediction is the frames' omega
        log(f"edge {edge:g} deg: {int(np.sum(at_edge))} matched peaks crossing within it of a frame's exposed edge "
            f"({int(np.sum(~slow & (d_edge < 0)))} in a gap between frames) not fitted; predicted omega within "
            f"{off:.2g} deg of the matched peaks' (median)")
    rng = np.random.default_rng(seed)
    pick_slow = np.flatnonzero(slow & ~near & ~axial)
    fast = np.flatnonzero(~slow & ~near & ~axial & ~at_edge)
    pick_fast = np.sort(rng.permutation(fast)[: max(max_spots - len(pick_slow), 0)])
    log(f"{len(m['hkl'])} matched peaks: {np.sum(near)} not isolated; fitting {len(pick_slow)} slow and {len(pick_fast)} fast")
    taper = resp.get("taper")  # a fibre-optic taper's spread across the field (det-taper), held: each spot's shares
    tapered = np.zeros((len(raw), 0))
    if taper:
        from anri.fwd import response

        tapered = response.taper_shares(taper, raw)  # at each matched peak's raw pixel
        picked = tapered[np.r_[pick_fast, pick_slow]].sum(1)
        log(f"a taper's spread (det-taper): Gaussians of sd {list(taper['widths'])} px about (slow, fast) "
            f"{list(taper['centre'])}, the fitted spots' summed shares {picked.min():.3f} to {picked.max():.3f}")
    groups, names = [], []
    for name, ix, F, S in (("fast", pick_fast, frames, pixels), ("slow", pick_slow, slow_frames, slow_pixels)):
        if len(ix) == 0:
            continue
        first = fr[ix] - F // 2
        r0 = np.round(raw[ix, 0]).astype(int) - S // 2
        c0 = np.round(raw[ix, 1]).astype(int) - S // 2
        cnt = io.read_raw_windows(ds["masterfile"], scan, first, r0, c0, (F, S, S), det_name, order=order)
        good = np.isfinite(cnt) & (np.nan_to_num(cnt) < limit) if quasi else np.isfinite(cnt)  # a ceiling: censored
        for k in range(len(ix)):
            rs = np.clip(np.arange(r0[k], r0[k] + S), 0, det_shape[0] - 1)
            cs = np.clip(np.arange(c0[k], c0[k] + S), 0, det_shape[1] - 1)
            good[k] &= good_px[np.ix_(rs, cs)][None]
        # the origins in the row's sorted order (omega increasing), the frames read through "order"
        groups.append({"counts": np.nan_to_num(cnt), "good": good, "hkl": m["hkl"][ix],
                       "branch": m["branch"][ix], "omega": m["omega"][ix],
                       "origin": (first, np.repeat(r0[:, None], F, 1), np.repeat(c0[:, None], F, 1)),
                       "index": ix, **({"taper": tapered[ix]} if taper else {})})  # fmt: skip
        names.append(name)
        log(f"{name}: {len(ix)} windows of {F} frames x {S} x {S} pixels read")
    crystal = {"ubi": ubi, "centre": centre, "dty": dty}

    def fit(use: list | None, label: str, ab: tuple) -> dict:
        """Fit (in photon-equivalent counts with "quasi", the variance held: det-quasi)."""
        gr = [{**x, "use": None if use is None else u, "counts": detector.quasi_counts(x["counts"], *ab)}
              for x, u in zip(groups, use or [None] * len(groups))]  # fmt: skip
        log(label + (f" (variance {ab[0]:.4g} mu + {ab[1]:.4g} ADU^2)" if quasi else ""))
        r = detector.fit_spots(gr, crystal, geom, row, det_shape, start, knots, max_iter, one_convergence, held, log,
                               box=box, halo=halo_mix, blur=blur, slow=aniso,
                               taper=None if not taper else np.asarray(taper["widths"]))  # fmt: skip
        r["variance"] = ab
        if quasi:  # back to ADU: the model, each spot's intensity (per unit of the rendered shape) and background
            for x in r["groups"]:
                x["lam"] = detector.adu(x["lam"], *ab)
                x["spots"][:, 0] *= ab[0]
                x["spots"][:, 1] = detector.adu(x["spots"][:, 1], *ab)
        return r

    all_fit = fit(None, "every spot", ab)
    rates = []
    for gr, res in zip(groups, all_fit["groups"]):
        if quasi:  # each spot's predicted brightest cell (ADU), background included
            rates.append(np.nanmax(res["lam"].reshape(len(res["lam"]), -1), 1))
            continue
        s_om = detector.omega_spread(ubi, centre, gr["hkl"], gr["branch"], geom, dty, all_fit["bandwidth"],
                                     all_fit["ky"], all_fit["kz"])  # fmt: skip
        rates.append(detector.peak_rate(res["lam"], res["spots"][:, 1], s_om, float(exposure or 0.0), swept))
    cut = [detector.below_rate(r, limit) for r in rates]
    use = [u for u, _ in cut]
    no_rate = sum(int(n.sum()) for _, n in cut)
    # each spot the model leaves dark, on its own: its intensity is free to run away (the rendered shape misses its
    # window: a matched peak far from its prediction, or a start's path length), and its data may be among the brightest
    for name, gr, res_g, (_, none) in zip(names, groups, all_fit["groups"], cut):
        for k in np.flatnonzero(none):
            data_px = np.max(np.where(gr["good"][k], gr["counts"][k], 0.0))
            model_px = np.nanmax(res_g["lam"][k] - res_g["spots"][k, 1])
            log(f"{name} spot {int(gr['index'][k])} hkl {tuple(int(x) for x in gr['hkl'][k])} at omega "
                f"{float(gr['omega'][k]):.2f}: no {'brightest-cell' if quasi else 'rate'} prediction, the model's "
                f"brightest cell {model_px:.3g} above its background, intensity {res_g['spots'][k, 0]:.3g}; brightest "
                f"data pixel {data_px:.0f} {'ADU' if quasi else 'counts'} in a frame")  # fmt: skip
    log(f"predicted {'brightest cells' if quasi else 'peak rates'}: {sum(int(u.sum()) for u in use)} of "
        f"{sum(len(u) for u in use)} spots below {limit:.3g} {'ADU' if quasi else 'counts/s'}; {no_rate} left out "
        "with no prediction (their model leaves the window dark)")  # fmt: skip
    res = fit(use, "below max_value" if quasi else "below max_rate", ab)
    box_resolved = {}
    if box:  # the model holds while the beam's flat top holds the whole crystal at every spot's omega (det-box)
        om_all = np.concatenate([np.asarray(x["omega"]) for x in groups])
        reach = detector.box_reach(centre, res["edges"], om_all, geom["frame"], dty).max(0)
        top = (np.asarray(resp["size"]) - (resp.get("fwhm") or 0.0)) / 2
        log(f"the crystal reaches {reach[0]:.1f} um across the beam horizontally and {reach[1]:.1f} um vertically, "
            f"the beam's flat top {top[0]:.1f} and {top[1]:.1f} um"
            + ("" if np.all(reach <= top) else ": WARNING: beyond it, the model (a crystal wholly lit) does not hold"))
        box_resolved = {"box_reach": [float(x) for x in reach], "beam_size": list(resp["size"])}
    resolved = {"dataset_file": prov["resolved"]["dataset_file"], "masterfile": ds["masterfile"], "scan": scan,
                "parfile": parfile, "detector": g["detector"], "detector_mask": files["mask"],
                "spatial_correction": files["spatial_source"], "sensor": list(resp["sensor"]),
                ("max_value" if quasi else "max_rate"): limit,
                "exposure": exposure, "step": step, "swept": swept, "frame_ranges": ranges is not None, "dty": dty,
                "shutter_delay": resp.get("shutter_delay"), "axial_left_out": int(np.sum(axial)),
                "edge_left_out": int(np.sum(at_edge)),
                "start": start, "hold": list(held), "filling_mode": fill, "optics": resp.get("optics"), "box": box,
                **box_resolved,
                **halo_resolved, **{f"taper_{k}": v for k, v in (taper or {}).items()}}  # fmt: skip
    shared = ("bandwidth", "ky", "kz", *detector.psf_names(halo, blur, aniso), *(("shape",) if box else ("length",)))
    with h5py.File(out, "w") as hf:
        write_provenance(hf, "detector", source, options, resolved, command)
        for name, r in (("fit", res), ("fit_all", all_fit)):
            gg = hf.create_group(name)
            for k in shared:
                gg.attrs[k], gg.attrs[k + "_se"], gg.attrs[k + "_se_robust"] = r[k], r[k + "_se"], r[k + "_se_robust"]
            gg.attrs["names"] = detector.shared_names(box, halo, 1 if box else len(r["knots"]), blur, aniso)  # correlation's order
            if box:
                gg.attrs["size"], gg.attrs["cov"], gg.attrs["edges"] = r["size"], r["cov"], r["edges"]
            else:
                gg.attrs["knots"] = r["knots"]
            if halo:
                gg.attrs["halo_share"], gg.attrs["halo_sd"] = r["halo"]
            if quasi:
                gg.attrs["variance"] = r["variance"]  # given, held
            gg.attrs["nll"], gg.attrs["n_spots"], gg.attrs["converged"] = r["nll"], r["n_spots"], r["converged"]
            gg.attrs["stop"], gg.attrs["decrement"], gg.attrs["rounding"] = r["stop"], r["decrement"], r["rounding"]
            gg.attrs["decrement_all"] = r["decrement_all"]
            gg.attrs["step_left"] = np.array(list(r["step_left"].values()))  # standard errors, in the order of names
            gg.attrs["eigen"], gg.attrs["determined"], gg.attrs["weak"] = r["eigen"], r["determined"], r["weak"]
            gg.attrs["eigen_names"] = list(r["eigen_vector"])  # the fitted parameters
            gg.attrs["eigen_vector"] = np.array(list(r["eigen_vector"].values()))
            gg["correlation"], gg["correlation_robust"] = r["correlation"], r["correlation_robust"]
        for name, gr, a, b, rate, u in zip(names, groups, all_fit["groups"], res["groups"], rates, use):
            sg = hf.create_group(f"spots/{name}")
            for k in ("hkl", "branch", "omega", "index"):
                sg[k] = gr[k]
            sg["peak" if quasi else "rate"], sg["use"], sg["params"], sg["params_all"] = rate, u, b["spots"], a["spots"]
            if taper:
                sg["taper"] = gr["taper"]  # each spot's shares on the taper's Gaussians (det-taper)
            wg = hf.create_group(f"windows/{name}")
            wg["counts"] = gr["counts"].astype(np.float32)
            wg["good"] = gr["good"]
            wg["lam"] = np.where(np.isfinite(b["lam"]), b["lam"], a["lam"]).astype(np.float32)
    write_results(out, {**{k: res[k] for k in shared}, **{f"{k}_se": res[f"{k}_se"] for k in shared},
                        **{f"{k}_se_robust": res[f"{k}_se_robust"] for k in shared},
                        "bandwidth_fwhm": 2.3548 * res["bandwidth"], "n_spots": res["n_spots"],
                        "n_spots_all": all_fit["n_spots"], "n_no_rate": no_rate,
                        "eigen": res["eigen"], "determined": res["determined"],
                        **({"variance": list(res["variance"])} if quasi else {})})  # fmt: skip
    log(f"bandwidth {2.3548 * res['bandwidth']:.3g} FWHM; convergence ({res['ky']:.3g}, {res['kz']:.3g}) rad; point "
        f"spread core {res['core']:.3f} px, " + (f"slow {res['core_slow']:.3f} px, " if aniso else "")
        + (f"blur {res['blur']:.3f} px, " if blur else "") + (f"halo holding {res['fraction']:.3f}" if halo else
                                                    f"wing {res['wing']:.3f} px holding {res['fraction']:.3f}")
        + f" -> {out}")  # fmt: skip
    write_log(out, lines)
    return out


def write_pars(calib_file: str, folder: str) -> str:
    """Write a calibration (:func:`stage_fit` or :func:`stage_rings`) as parameter files in folder.

    ImageD11's ``geometry.par``, ``<phase>.par`` and ``pars.json``, and, where the phase came from a CIF, the CIF to
    index with next, ``<phase>.cif``: the phase's structure (from the CIF's text recorded in the provenance) with its
    lattice scaled by the fitted lattice scale, if it was free (:func:`anri.io.phases.write_cif`). The geometry is
    converted by :func:`anri.io.imaged11.export_pars` (lengths in micrometres), with the wedge of the calibration's
    rotation axis (its goniometer's; none for a ring fit). ``pars.json`` names the calibration file, so that the
    indexer's histogram stage, given it, records the calibration as its source (:func:`anri.io.imaged11.write_pars`).
    Returns the path of ``pars.json``.
    """
    import anri.io.imaged11 as io
    from anri.geom.instrument import gonio_frame
    from anri.io import params
    from anri.maths.utils import float64

    r = read_provenance(calib_file)["resolved"]
    geo = read_geometry(calib_file)
    tables = geo["tables"]
    with h5py.File(calib_file, "r") as h:
        turns = "gonio" in h
    if turns:  # the axis in anri's lab: ImageD11's wedge
        with float64():
            direction = np.asarray(gonio_frame(read_gonio(calib_file))["R_L"], np.float64)[:, 2]
        tables = {**tables, "gonio": {"axis": {"direction": params.quantity(direction, "1")}}}
    geometry = io.export_pars(tables, geo["detector"], "um")
    scale = geo["lattice_scale"]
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


def _refit(free: list | tuple) -> tuple:
    """Return the quantities a ring, scan or rotation fit fits from its start, for :func:`~anri.io.params.check_groups`.

    The detector's pose whole (whichever detector) if any of it is free, and the wavelength if free.
    """
    names = {"beam.wavelength" for k in free if k in _FREE_AT and _FREE_AT[k][0] == "beam"}
    if any(k in _FREE_AT and _FREE_AT[k][0] == "pose" for k in free):  # the pose is written whole
        names |= {f"detector.*.pose.{q}" for q in ("distance", "centre", "tilts")}
    return tuple(sorted(names))


def write_params(calib_file: str, path: str, detector: str | None = None, optics: str | None = None) -> str:
    """Write a calibration's fitted groups into its tiers' files, and a parameter file that uses them.

    (:ref:`theory_parameters`, "What a calibration writes".) Each group the fit freed goes into a new variant of its
    tier's file (:func:`anri.io.params.tier`): based on the file of the calibration's parameter file that held the
    group before (or, for a group new to it, the last of its files with a quantity of that tier), named after it and
    the calibration, next to it; or, with no such file, ``<path>_<tier>.toml``. Each group records its partners (the
    fit's other groups) and what the fit held, with the fit (or the value) each came from in the calibration's
    parameter file. ``path`` is based on that file and the variants, to use at once. A free lattice scale is written as
    a CIF beside it (:func:`write_pars`), named in ``[phases]``.

    - A ring, scan or rotation fit (:func:`stage_rings`, :func:`stage_fit`, :func:`stage_rotation`): the detector's
      pose (whole, if any of it was free) to the setup, the wavelength (if free) to the beam.
    - An index fit (:func:`anri.index.stages.stage_fit`) whose y0 was measured: minus it, as the ``dty`` stage's offset,
      to the block (:ref:`theory_indexing`, "The rotation axis and the sample's drift"); a y0 given or read is refused.
    - A detector fit (:func:`stage_detector`): the bandwidth to the beam, the convergence to the optics, the ``psf`` to
      the detector at the energy, each unless held. Its geometry is its rotation's, which must be in its parameter file
      (written from that rotation by this function): refused otherwise.

    Parameters
    ----------
    calib_file
        The calibration
    path
        The parameter file to write (``.toml``); refused if it, or a variant, exists
    detector
        The detector's name: by default the start's
    optics
        The optics table's name, for a detector fit's convergence: by default the start's only one

    Returns
    -------
    str
        path
    """
    from anri.io import params

    prov = read_provenance(calib_file)
    r = prov["resolved"]
    hist = upstream(calib_file, "histogram") if prov["stage"] == "fit" else None  # an index fit: its histogram's file
    start = str(read_provenance(hist)["resolved"]["parfile"] if hist else r["parfile"])
    if not start.endswith(".toml"):  # every stage reads anri parameter files now
        refuse_old(calib_file, prov["stage"], f"started from ImageD11's {start}")
    refit = ()
    if prov["stage"] in ("rings", "rotation", "calib"):  # a geometry fit: its start loaded as the fit loaded it
        with h5py.File(calib_file, "r") as h:
            refit = _refit([x.decode() for x in h["free"][()]]) if "free" in h else ()
    loaded = params.load(start, refit)
    if prov["stage"] == "detector":
        groups, held, own_tables = _response_groups(calib_file, prov, loaded["tables"], detector, optics)
    elif hist is not None:
        groups, held, own_tables = _axis_groups(calib_file, prov, hist)
    else:
        groups, held, own_tables = _geometry_groups(calib_file, prov, loaded["tables"], detector,
                                                     os.path.dirname(os.path.abspath(path)))  # fmt: skip
    if not groups:
        msg = f"{calib_file} freed nothing: no group to write"
        raise ValueError(msg)
    look = loaded["tables"]  # where the held values came from
    fid = prov["id"]
    names = {g["name"]: [f"{g['name']}.{q}" for q in g["quantities"]] for g in groups}
    own = {q: fid for qs in names.values() for q in qs}
    record_held = {}
    for q in held:
        ref = params.held_record(own_tables, q, own)  # the file written first: it overrides the start
        ref = params.held_record(look, q, own) if ref is None else ref
        if ref is None:
            msg = f"{calib_file} held {q}, which {start} does not have"
            raise ValueError(msg)
        if q.startswith("gonio.offsets.") and isinstance(ref, str):  # a fit's or measured offset: its value is the
            got = params.value_of(own_tables, q) or params.value_of(look, q)  # pose's reference (par-beam-move)
            if got is None:
                msg = f"{calib_file} held {q} from {ref}, which has no value for it"
                raise ValueError(msg)
            ref = {k: v for k, v in got.items() if k in ("value", "unit", "source")}
        record_held[q] = ref
    # each group's tier, and the file of that tier it replaces
    order = [f for f, _ in loaded["files"]]
    by_tier: dict = {}
    for g in groups:
        tiers = {params.tier(q) for q in names[g["name"]]}
        if len(tiers) != 1:
            msg = f"a group of quantities of several tiers: {names[g['name']]}"
            raise ValueError(msg)
        by_tier.setdefault(tiers.pop(), []).append(g)
    plans: list[dict] = []
    stem = os.path.splitext(os.path.basename(calib_file))[0]
    for t, gs in by_tier.items():
        members = [q for g in gs for q in names[g["name"]]]
        prev = next((loaded["origins"][q] for q in members if q in loaded["origins"]), None)
        if prev is None:
            same = [o for q, o in loaded["origins"].items() if params.tier(q) == t]
            prev = max(same, key=order.index) if same else None
        out = (os.path.join(os.path.dirname(prev), f"{os.path.splitext(os.path.basename(prev))[0]}_{stem}.toml")
               if prev else os.path.splitext(os.path.abspath(path))[0] + f"_{t}.toml")  # fmt: skip
        plans.append({"tier": t, "groups": gs, "prev": prev, "out": out})
    seen: dict = {}
    for p in plans:  # two tiers from one file (a start of one file): told apart by the tier
        seen.setdefault(p["out"], []).append(p)
    for same in seen.values():
        if len(same) > 1:
            for p in same:
                p["out"] = os.path.splitext(p["out"])[0] + f"_{p['tier']}.toml"
    for f in [path, *(p["out"] for p in plans)]:
        if os.path.exists(f):
            msg = f"{f} exists: not overwritten (a recalibration is a new variant)"
            raise FileExistsError(msg)
    record = {"fitted": os.path.abspath(calib_file), "id": fid}
    for p in plans:
        tables: dict = {}
        for g in p["groups"]:
            partners = [q for n, qs in names.items() if n != g["name"] for q in qs]
            # a number of a partner's list is the partner's to record: its group holds it
            mine = {q: ref for q, ref in record_held.items() if q.split("[")[0] not in partners}
            body = {"group": {**record, "quantities": list(g["quantities"]), "partners": partners, "held": mine},
                    **g["quantities"]}  # fmt: skip
            if g.get("correlation") is not None:
                body["correlation"] = g["correlation"]
            node = tables
            for k in g["name"].split(".")[:-1]:
                node = node.setdefault(k, {})
            node[g["name"].split(".")[-1]] = body
        folder = os.path.dirname(os.path.abspath(p["out"]))
        head = f"# the {p['tier']} tier: written by anri from the calibration {os.path.abspath(calib_file)} (fit {fid})"
        if p["prev"]:
            head += "\nbase = [" + _toml_str(os.path.relpath(p["prev"], folder)) + "]"
        with open(p["out"], "w", encoding="utf-8") as f:
            f.write(params.dumps_tables(params.relative(tables, folder), head))
    folder = os.path.dirname(os.path.abspath(path))
    bases = [start] + [p["out"] for p in plans]
    head = (f"# written by anri from the calibration {os.path.abspath(calib_file)}: its groups in their tiers' files"
            "\nbase = [" + ", ".join(_toml_str(os.path.relpath(b, folder)) for b in bases) + "]")  # fmt: skip
    with open(path, "w", encoding="utf-8") as f:
        f.write(params.dumps_tables(params.relative(own_tables, folder), head))
    params.load(path)  # what was written loads, its groups consistent
    return path


def _toml_str(s: str) -> str:
    import json

    return json.dumps(s)


def _geometry_groups(calib_file: str, prov: dict, start: dict, detector: str | None, folder: str) -> tuple:
    """Return a ring, scan or rotation fit's groups, what it held, and the tables ``path`` holds itself (:func:`write_params`).

    The fitted pose and wavelength are the calibration's tables (:func:`read_geometry`). A free lattice scale's CIF is
    written in folder.
    """
    from anri.io import params

    r = prov["resolved"]
    geo = read_geometry(calib_file)
    with h5py.File(calib_file, "r") as h:
        free = [x.decode() for x in h["free"][()]]
        cov = np.asarray(h["cov"][()], np.float64)
    detector = detector or params.detector(start)[0]
    det = geo["tables"]["detector"][geo["detector"]]
    own: dict = {}
    sig = np.sqrt(np.diag(cov))
    pose_name = f"detector.{detector}.pose"
    full = {k: ("beam.wavelength" if t == "beam" else f"{pose_name}.{q}") + ("" if i is None else f"[{i}]")
            for k, (t, q, i) in _FREE_AT.items()}  # fmt: skip
    held = [full[k] for k in _FREE_AT if k not in free]
    if r.get("y0") is not None and prov["stage"] in ("calib", "rotation"):  # the pose fitted at y0: held with it
        q = f"gonio.offsets.{read_gonio(calib_file)['dty']}"
        held.append(q)
        given = params.held_record(start, q)
        if not (isinstance(given, dict) and float(params.value_in(given, "um")) == -float(r["y0"])):  # not in the chain
            offsets = own.setdefault("gonio", {}).setdefault("offsets", {})
            offsets.setdefault(q.rsplit(".", 1)[1], params.quantity(-float(r["y0"]), "um", "set"))
    groups = []
    for t, name, qs in (("pose", pose_name, det["pose"]),
                        ("beam", "beam", {"wavelength": geo["tables"]["beam"]["wavelength"]})):  # fmt: skip
        if not any(k in free for k, at in _FREE_AT.items() if at[0] == t):
            continue
        qs = {k: {**q, "source": "fitted"} for k, q in qs.items()}
        order = [k for k in free if k in _FREE_AT and _FREE_AT[k][0] == t]  # its free numbers, in the order written
        order.sort(key=lambda k: (list(qs).index(_FREE_AT[k][1]), _FREE_AT[k][2] or 0))
        for q_name, q in qs.items():
            nums = [k for k in _FREE_AT if _FREE_AT[k][:2] == (t, q_name)]
            if any(k in free for k in nums):  # held whole: no su
                su = [float(sig[free.index(k)]) if k in free else 0.0 for k in nums]
                q["su"] = su if isinstance(q["value"], list) else su[0]
        idx = [free.index(k) for k in order]
        groups.append({"name": name, "quantities": qs,
                       "correlation": params.correlation(cov[np.ix_(idx, idx)])[1].tolist()})  # fmt: skip
    offsets = [k for k in free if k.startswith("gonio.offsets.")]  # fitted stage offsets (cal-offsets-select)
    if offsets:
        from anri.geom import instrument as instrument_mod

        gonio = read_gonio(calib_file)
        inst = gonio["instrument"]
        qs = {}
        for k in offsets:
            stage = k.rsplit(".", 1)[1]
            unit = "deg" if inst["stages"][instrument_mod.index(inst, stage)]["kind"] == "rotation" else "um"
            qs[stage] = params.quantity(float(gonio["offsets"][stage]), unit, "fitted", float(sig[free.index(k)]))
        idx = [free.index(k) for k in offsets]
        groups.append({"name": "gonio.offsets", "quantities": qs,
                       "correlation": params.correlation(cov[np.ix_(idx, idx)])[1].tolist()})  # fmt: skip
    if "lattice" in free:
        scale = geo["lattice_scale"]
        a = np.asarray(r["lattice"], float) * np.r_[scale, scale, scale, 1.0, 1.0, 1.0]
        cif = _write_cif(calib_file, r["phase"], a, folder)
        if cif is not None:
            own["phases"] = {r["phase"]: cif}
    return groups, held, own


def _axis_groups(fit_file: str, prov: dict, hist: str) -> tuple:
    """Return an index fit's measured y0 as the group ``gonio.offsets`` (the dty stage's offset), nothing held, no tables.

    (:func:`write_params`.) Refused unless the fit measured it (:func:`anri.index.axis.resolve`).
    """
    from anri.io import params

    r = prov["resolved"]
    if r.get("y0_source") != "measured":
        msg = f"{fit_file}'s y0 was {r.get('y0_source', 'given')}, not measured: nothing to write"
        raise ValueError(msg)
    dty = read_gonio(hist)["dty"]
    su = r.get("y0_measured_err")
    q = params.quantity(-float(r["y0"]), "um", "measured", None if su is None else float(su))
    return [{"name": "gonio.offsets", "quantities": {dty: q}}], [], {}


def _check_rotation_geometry(tables: dict, rotation: str, parfile: str, detector: str) -> None:
    """Refuse a parameter file whose geometry is not the rotation's: each group the rotation fitted, from that fit.

    The detector stage renders the rotation's crystal with the parameter file's geometry: the pose and wavelength must be
    those the rotation fitted (written by :func:`write_params`), not those it started from.
    """
    from anri.io import params

    rp = read_provenance(rotation)
    with h5py.File(rotation, "r") as h:
        free = [x.decode() for x in h["free"][()]]
    det = f"detector.{detector}"
    fitted = (["beam.wavelength"] if "wavelength" in free else []) + (
        [f"{det}.pose.distance", f"{det}.pose.centre", f"{det}.pose.tilts"]
        if any(_FREE_AT[k][0] == "pose" for k in free if k in _FREE_AT) else [])  # fmt: skip
    for q in fitted:
        got = params.held_record(tables, q)
        if got != rp["id"]:
            msg = (f"the rotation {rotation} fitted {q}; {parfile} has it from {got!r}: give the parameter file "
                   "written from that rotation (python -m anri.calib params)")  # fmt: skip
            raise ValueError(msg)


def _response_groups(detector_file: str, prov: dict, start: dict, detector: str | None, optics: str | None) -> tuple:
    """Return a detector fit's groups (:func:`stage_detector`), what it held, and no tables of its own (:func:`write_params`).

    The bandwidth (a FWHM) to the beam, the convergence to the optics, the point spread to the detector's ``psf``,
    each unless held. Each group's correlation is the fit's over its numbers (the fit's own parametrisation, logs and a
    logit, has the same correlations to first order: each number is a function of one of its own). It held the
    sensor, the held values (``hold``), and its rotation's wavelength, which must be in its parameter file with the
    rotation's pose; the pose is not held (:ref:`theory_parameters`, "What a calibration writes": each spot's position
    is fitted, so the values are another setup's to hold too).
    """
    from anri.io import params

    from .detector import SHARED, psf_names

    r = prov["resolved"]
    detector = detector or r.get("detector")
    optics = optics or r.get("optics")
    hold = [h for h in r.get("hold") or [] if h != "length"]  # the crystal's path length: not a parameter file's
    if detector is None:
        msg = f"the fit started from {r['parfile']}, which names no detector: give the detector's name"
        raise ValueError(msg)
    if optics is None and "convergence" not in hold:
        msg = f"{r['parfile']} has no [optics.<name>] table: give the optics' name, for the convergence"
        raise ValueError(msg)
    with h5py.File(detector_file, "r") as h:
        a = dict(h["fit"].attrs)
        order = [str(x) for x in a["names"]] if "names" in a else list(SHARED)  # a file from before names: no halo
        corr = np.asarray(h["fit/correlation"]) if "correlation" in h["fit"] else np.eye(len(order))
    halo, blur, aniso = "wing" not in order, "blur" in order, "core_slow" in order

    def sub(names: list) -> list | None:
        i = [order.index(n) for n in names]
        c = corr[np.ix_(i, i)]
        return ((c + c.T) / 2).tolist() if np.all(np.isfinite(c)) else None

    fw = 2.3548  # FWHM / sd of a Gaussian: the parameter files' bandwidth is a FWHM
    det = f"detector.{detector}"
    families = {
        "bandwidth": ("beam", {"bandwidth": params.quantity(fw * float(a["bandwidth"]), "1", "fitted",
                                                            fw * float(a["bandwidth_se"]))}, ["bandwidth"]),
        "convergence": (f"optics.{optics}", {"convergence": params.quantity(
            [float(a["ky"]), float(a["kz"])], "rad", "fitted", [float(a["ky_se"]), float(a["kz_se"])])}, ["ky", "kz"]),
        "psf": (f"{det}.psf", {key: params.quantity(float(a[k]), u, "fitted", float(a[k + "_se"]))
                               for key, k, u in (("core", "core", "px"),
                                                 *((("core_slow", "core_slow", "px"),) if aniso else ()),
                                                 *((("blur", "blur", "px"),) if blur else ()),
                                                 *((("halo", "fraction", "1"),) if halo else
                                                   (("wing", "wing", "px"), ("fraction", "fraction", "1"))))},
                list(psf_names(halo, blur, aniso))),
    }  # fmt: skip
    hold = [f for f in hold if f in families]  # "shape" or "length" held the crystal, not the instrument
    groups = [{"name": t, "quantities": qs, "correlation": sub(c)} for f, (t, qs, c) in families.items() if f not in hold]
    # a box beam without optics held its convergence at a constant (detector.BOX_CONVERGENCE), not a file's value
    held = [f"{families[f][0]}.{q}" for f in hold for q in families[f][1] if not (f == "convergence" and optics is None)]
    held += [f"{det}.sensor.absorption", f"{det}.sensor.thickness"]
    # the rotation's geometry, which the fit used: in the parameter file, from that rotation
    _check_rotation_geometry(start, prov["source"], r["parfile"], detector)
    return groups, [*held, "beam.wavelength"], {}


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
