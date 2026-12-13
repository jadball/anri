"""Simulating a scanning-3DXRD dataset as three stages, each writing one HDF5 file with its provenance.

1. :func:`stage_prepare`: a map (an ImageD11 TensorMap, any number of phases, or the indexer's entries) and the
   instrument become everything the renderer needs: each phase's map entries, reflections and structure factors, the
   beam's spreads and the motor positions of the scan.
2. :func:`stage_render`: rows of the scan rendered into each cell's expected light, then recorded as the detector and
   ImageD11's segmentation record it (Poisson counts, the cut and the group rule), as ImageD11 scan groups. The rows
   are independent, so they can be split between jobs (e.g. a SLURM array), one file each.
3. :func:`stage_assemble`: the rendered rows gathered into an ImageD11 dataset (sparse file, ``pars/`` and DataSet),
   which ``python -m anri.index`` and ImageD11 read.

Each file's provenance (:mod:`anri.io`) records its options, the values worked out, and the file it was made from;
the ImageD11 files stay as ImageD11 writes them, and the assemble file records how they were made.
"""

from __future__ import annotations

import functools
import glob
import os
import re
import time
from collections.abc import Callable
from typing import Any

import h5py
import numpy as np

from anri.io.imaged11 import PIXELS_IN_SPOT
from anri.io.provenance import (
    check_out,
    command_line,
    read_attrs,
    read_gonio,
    read_provenance,
    recorder,
    refuse_old,
    stage_path,
    write_attrs,
    write_gonio,
    write_log,
    write_provenance,
    write_results,
)

NOISE = ("poisson", "round")  # how simulated counts are made from the expected light (record)
_SCAN = re.compile(r"^\d+\.1$")
_ENTRY_KEYS = ("ubi", "grain", "grain_ubi", "pos", "density", "sig_rot", "labels", "origin", "step")  # map entries


def _n_voxels(entries: dict) -> int:
    """Return the number of voxels of a map's entries: listed, or a grain map's volume."""
    if "labels" in entries:
        return int(np.count_nonzero(np.asarray(entries["labels"]) >= 0))
    return len(entries["pos"])


def _extent(entries: dict) -> tuple[float, np.ndarray]:
    """Return the largest distance of a voxel from the rotation axis, and the heights of the layers holding voxels."""
    if "labels" not in entries:
        pos = np.asarray(entries["pos"])
        return float(np.linalg.norm(pos[:, :2], axis=1).max()), pos[:, 2]
    full = np.asarray(entries["labels"]) >= 0
    origin, step = np.asarray(entries["origin"], float), float(entries["step"])
    xy = origin[:2] + np.argwhere(full.any(2)) * step
    return float(np.linalg.norm(xy, axis=1).max()), origin[2] + np.flatnonzero(full.any((0, 1))) * step


def map_layers(map_file: str) -> tuple[float, np.ndarray]:
    """Return a map's voxel size and the sample height z of each of its layers, lowest first, without reading it.

    A TensorMap's layer k of nz is at z = (k - (nz - 1) / 2) x its z step (:func:`anri.io.imaged11.entries_from_tensormap`);
    a ``.npz`` map's layers are its entries' distinct heights.
    """
    if map_file.endswith(".npz"):
        z = np.load(map_file)
        voxel = float(z["voxel_size"])
        if "labels" in z:  # a grain map's volume: every layer of it
            return voxel, float(z["origin"][2]) + np.arange(z["labels"].shape[2]) * voxel
        heights = np.asarray(z["pos"])[:, 2]
        return voxel, np.unique(np.round(heights / voxel)) * voxel
    with h5py.File(map_file, "r") as h:
        g = h["TensorMap"]
        steps = g["step"][()]
        nz = g["maps/phase_ids"].shape[0]
    return float(steps[1]), (np.arange(nz) - (nz - 1) / 2) * float(steps[0])


def _grains_from_labels(entries: dict, step: float) -> dict:
    """Return the entries as a grain map's volume if every grain label has one UBI and no spread; else as they are.

    A grain map (:func:`anri.fwd.render.grain_entries`) renders grain by grain, and its volume is 4 bytes a voxel. The
    labels are dropped either way.
    """
    labels = entries.pop("grain_labels", None)
    if labels is None or "sig_rot" in entries or np.any(labels < 0):
        return entries
    _, first, grain = np.unique(labels, return_index=True, return_inverse=True)
    ubi = entries["ubi"]
    if not np.array_equal(ubi, ubi[first][grain.ravel()]):
        return entries
    from anri.fwd.render import grain_volume

    return grain_volume(entries["pos"], grain.ravel(), ubi[first], step, entries["density"])


def read_map(map_file: str, z_range: tuple | None = None) -> tuple[list[dict], float]:
    """Read a map as one dict per phase: "name", "entries" (:func:`anri.fwd.render.render_row`), "lattice", "space_group".

    A TensorMap may have several layers (z), each at its own height (:func:`map_layers`); only the layers in
    ``z_range`` are read from the file. If it has grain labels and every grain has one UBI (as a DCT map or a grain
    phantom does), the entries are a grain map, which renders grain by grain.

    Parameters
    ----------
    map_file
        An ImageD11 TensorMap (``.h5``; every phase in it), or the entries the indexer writes (``_entries.npz``, one
        phase, with its voxel size, lattice, space group and name). A ``.npz`` grain map is a label volume ("labels",
        "origin", "grain_ubi", optionally "density": :func:`anri.fwd.render.grain_entries`), or the voxels' "pos",
        "density", "grain" and "grain_ubi" (read as a volume); either way it is kept as a volume, 4 bytes a voxel
    z_range
        (lowest, highest) sample height of the voxel centres to keep (default: all)

    Returns
    -------
    phases, voxel_size
    """
    if map_file.endswith(".npz"):
        from anri.fwd.render import grain_entries, grain_volume

        z = np.load(map_file)
        meta = {"lattice": [float(v) for v in z["lattice"]], "space_group": int(z["space_group"])}
        voxel = float(z["voxel_size"])
        if "labels" in z:  # a grain map's volume: only the layers in z_range
            labels, origin = np.asarray(z["labels"]), np.asarray(z["origin"], float)
            density = np.asarray(z["density"]) if "density" in z else None
            if z_range is not None:
                heights = origin[2] + np.arange(labels.shape[2]) * voxel
                rows = np.flatnonzero((heights >= z_range[0]) & (heights <= z_range[1]))
                k0, k1 = (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, 0)
                labels, origin = labels[:, :, k0:k1], origin + [0.0, 0.0, k0 * voxel]
                density = None if density is None or density.ndim == 0 else density[:, :, k0:k1]
            entries = grain_entries(labels, z["grain_ubi"], voxel, density, origin)
            return [{"name": str(z["phase"]), "entries": entries, **meta}], voxel
        orient = ("grain", "grain_ubi") if "grain" in z else ("ubi",)
        need = (*orient, "pos", "density", "voxel_size", "lattice", "space_group", "phase")
        missing = [k for k in need if k not in z]
        if missing:
            msg = (
                f"{map_file} lacks {missing}: give a TensorMap, entries written by python -m anri.index populations, "
                f"or a grain map (anri.fwd.render.grain_entries)"
            )
            raise ValueError(msg)
        entries = {k: np.asarray(z[k], float) for k in _ENTRY_KEYS if k in z}
        if "grain" in entries:
            entries["grain"] = entries["grain"].astype(np.int32)
        if z_range is not None:
            keep = (entries["pos"][:, 2] >= z_range[0]) & (entries["pos"][:, 2] <= z_range[1])
            entries = {k: v if k == "grain_ubi" else v[keep] for k, v in entries.items()}
        if "grain" in entries and "sig_rot" not in entries:  # a grain map listed voxel by voxel: as its volume
            entries = grain_volume(entries["pos"], entries["grain"], entries["grain_ubi"], voxel, entries["density"])
        return [{"name": str(z["phase"]), "entries": entries, **meta}], voxel
    from ImageD11 import unitcell
    from ImageD11.sinograms.tensor_map import TensorMap

    from anri.io.imaged11 import entries_from_tensormap

    _, heights = map_layers(map_file)
    rows = np.flatnonzero((heights >= z_range[0]) & (heights <= z_range[1])) if z_range else np.arange(len(heights))
    k0, k1 = (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, 0)
    with h5py.File(map_file, "r") as h:  # only the layers wanted, as TensorMap.from_h5 reads them all
        g = h["TensorMap"]
        maps = {k: g[f"maps/{k}"][k0:k1] for k in g["maps"]}
        cells = {}
        for pid in g.get("phases", []):
            cells[int(pid)] = unitcell.cellfromstring(g[f"phases/{pid}"][()].decode("utf-8"))
            cells[int(pid)].name = g[f"phases/{pid}"].attrs["phase_name"]
        steps = g["step"][()]
    tmap = TensorMap(maps=maps, phases=cells, steps=steps)
    phases = []
    for pid, cell in sorted(tmap.phases.items()):
        layers = []
        for k in range(k1 - k0):
            e = entries_from_tensormap(tmap, pid, k)
            e["pos"][:, 2] = heights[k0 + k]  # the layer's height in the whole map
            layers.append(e)
        if not layers or sum(len(e["ubi"]) for e in layers) == 0:
            continue
        entries = _grains_from_labels({k: np.concatenate([e[k] for e in layers]) for k in layers[0]}, float(steps[1]))
        try:
            sg = int(cell.symmetry)
        except (TypeError, ValueError):
            msg = f"phase {cell.name} of {map_file} has symmetry {cell.symmetry!r}: a space-group number is needed"
            raise ValueError(msg) from None
        phases.append({"name": str(cell.name), "entries": entries,
                       "lattice": [float(v) for v in cell.lattice_parameters], "space_group": sg})  # fmt: skip
    return phases, float(steps[1])


def _tth_max(pars: dict, det_shape: tuple[int, int], margin_px: float = 10.0) -> float:
    """Return the largest 2theta whose ring lies wholly on the detector (approximately: no tilts), less a margin."""
    ns, nf = det_shape
    r = min(min(pars["y_center"], nf - pars["y_center"]) * pars["y_size"],
            min(pars["z_center"], ns - pars["z_center"]) * pars["z_size"])  # fmt: skip
    return float(np.degrees(np.arctan((r - margin_px * max(pars["y_size"], pars["z_size"])) / pars["distance"])))


# ------------------------------------------------------------------------------------------------------- 1. prepare
def stage_prepare(
    map_file: str, pars_file: str | None, out: str, *, instrument: str | None = None, omega: str | None = None,
    dty: str | None = None, scan_dataset: str | None = None, remap: dict | None = None,
    phases: str | dict | None = None, convergence: tuple | None = None,
    bandwidth: float | None = None, profile: str | None = None, beam_size: tuple | None = None,
    beam_fwhm: float | None = None, beam_z: float | None = None, layer: int | None = None, psf: float | None = None,
    psf_wing: tuple | None = None, sensor: tuple | None = None, pol_factor: float | None = None,
    y0: float | None = None, omega_range: tuple = (0.0, 180.0), omega_step: float = 0.05,
    dty_step: float | None = None, margin: float = 3.0, density: float = 1.0, det_shape: tuple | None = None,
    tth_max: float | None = None, absorption: bool = True, mu: float | dict | None = None, mu_map: str | None = None,
    command: str | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Turn a map and an instrument into everything the renderer needs, without rendering.

    Two kinds of scan: scanning 3DXRD (a pencil beam, rows of dty across the sample) and a box beam lighting the whole
    sample at once (DCT, or 3DXRD), one rotation at dty = y0.

    Parameters
    ----------
    map_file
        See :func:`read_map`
    pars_file
        The geometry: an anri parameter file (``.toml``: its ``[beam]``, detector and ``[gonio.offsets]``, the
        offset on dty giving y0; its beam's spreads and detector's response, :func:`anri.io.params.response`).
        Required: never a DataSet's (``python -m anri.io import`` converts ImageD11's files)
    out
        Output file
    instrument
        The station's instrument: a key of ``anri.geom.instrument.INSTRUMENTS`` (e.g. ESRF_ID11_NSCOPE) or the path of an
        instrument file. Required, never inferred: the parameter file's ``[gonio.offsets]`` are its stages' offsets
    omega, dty
        The names of its stages the scan turns and moves across the beam. Required
    scan_dataset
        An ImageD11 DataSet whose scan to simulate: every frame's omega and dty (dty's motion within each row read
        from the sparse file) replace omega_range, omega_step, dty_step and margin, and its frames' shape is the
        detector's (checked against the parameter file's). Its geometry and y0 are not read
    remap
        ``{old prefix: new prefix}`` for the paths the DataSet records (:func:`anri.io.imaged11.read_dataset`)
    phases
        The phases, name to CIF (:mod:`anri.io.phases`: a dict, ``NAME=PATH,NAME=PATH`` or a parameter file's
        ``[phases]``), one for each of the map's phases, by the map's names: each phase's lattice (the reference the
        written parameters record), space group, ``|F|^2`` and attenuation come from its CIF, and the map's own
        lattice is only logged beside it (its UBIs, the sample, are unchanged). A ``.par`` may stand in for a
        missing CIF. Default: ``pars_file``'s ``[phases]``, else the map's own lattices and space groups, ``|F|^2 = 1``
        and no attenuation (warned)
    convergence
        (horizontal, vertical) standard deviation of the beam's direction, rad, set by the focusing optics
        (default: the lens's ``[optics.<name>] convergence`` in the parameter file; one of the two is needed)
    bandwidth
        FWHM of d(lambda) / lambda (default: ``[beam] bandwidth``; one is needed)
    profile
        The beam's profile (default: ``[beam] profile``; one is needed). "gaussian": a focused beam of FWHM beam_fwhm,
        scanned across the sample in rows of dty; the voxels are columns (each layer of a 3D map rendered at its own
        height, as if lit). "box": a flat-topped beam (DCT, or 3DXRD), one row at y0; the voxels are cubes if the map
        has several layers (z), else columns
    beam_size
        Box beam only: its flat top's (horizontal, vertical) width, um (default: ``[beam] size``; one is needed)
    beam_fwhm
        FWHM of the profile's Gaussian blur, um: the whole beam across dty, or a box's edges (default: ``[beam]
        fwhm``; one is needed)
    beam_z
        Box beam only: the sample height (z, in the map's frame: :func:`map_layers`) of the beam's centre, for a beam
        lower than a 3D map (give beam_size): only the voxels it reaches, edges included, are kept, at heights from
        the beam's centre. Default: the beam is centred on the map
    layer
        One layer of a 3D map (its index, lowest 0: :func:`map_layers`), rendered alone as a 2D map (columns at z = 0),
        e.g. a slice of a 3D phantom in a scanning pencil beam. Default: every layer
    psf
        Standard deviation of the detector's point spread (pixels); with psf_wing, its core (default: the detector's
        ``psf`` core; one is needed)
    psf_wing
        (fraction, sd): a wing of the point spread holding this fraction of the counts in a Gaussian of this sd
        (pixels), around a core of sd psf (``geom["psf_mix"]``, :func:`anri.fwd.render.render_row`). Measured on
        isolated spots (``python -m anri.calib detector``): an Eiger2 CdTe at 43.6 keV is about (0.32, 1.28) around a
        0.29 px core. Default: the detector's ``psf`` wing, else none (logged)
    sensor
        (absorption length, thickness) of the detector's sensor, um: each spot is smeared outward by where its
        photons stop (``geom["sensor"]``), e.g. (111, 750) for 750 um of CdTe at 43.6 keV. Default: the detector's
        ``sensor`` table (``absorption``, ``thickness``), else none (logged)
    pol_factor
        Degree of horizontal polarisation (default: the parameter file's ``[beam] polarisation``; one is needed)
    y0
        dty where the rotation axis is in the beam (default: minus the parameter file's offset on dty; without one,
        0 for a scan of the map's own, and refused for a scan_dataset's); a map from the indexer is centred on the y0
        it was fitted with
    omega_range, omega_step
        The rotation (degrees) and the frame width
    dty_step
        Between rows (default: the map's voxel size). The rows cover the sample and margin x beam_fwhm either side
    density
        Counts scale: each entry's density is multiplied by this
    det_shape
        (n_slow, n_fast) pixels (default: the detector's ``shape``, else the scan_dataset's frames'; one is needed)
    tth_max
        Largest 2theta of the reflections (default: the largest ring wholly on the detector)
    absorption
        Model absorption along the incoming and diffracted paths (:func:`anri.fwd.render.add_absorption`) whenever
        the attenuation is known: mu_map, or every phase's mu (given, or from its CIF:
        :func:`anri.crystal.structure.attenuation`). The sample is then the map itself: every voxel holding entries is
        full, of its phases in proportion to their densities
    mu
        Attenuation coefficient (1 / the units of the map's positions, e.g. 1/um), instead of the CIFs': one value for
        a single phase, or {phase name: value}
    mu_map
        A ``.npy`` file of the sample's attenuation coefficients instead, e.g. from an absorption tomography: [n, n]
        (1 / the units of the map's positions), voxels of the map's voxel size, reconstruction order, centred on the
        rotation axis (:func:`anri.geom.scan.recon_positions`)
    command, log
        The command line, if run from one, and where progress goes

    Returns
    -------
    str
        The file written
    """
    import anri.io.params as io_params
    import anri.io.phases as io_phases
    from anri.crystal.structure import reflections
    from anri.io.imaged11 import motor_grid, read_dataset, read_frame_dty
    from anri.io.params import load_geometry
    from anri.maths.utils import fwhm_to_sigma

    log, lines = recorder(log)

    ds, frame_shape = None, None
    if scan_dataset is not None:  # its scan only: never its geometry
        ds = read_dataset(scan_dataset, remap)
        with h5py.File(ds["sparsefile"], "r") as h:
            grp = h[ds["scans"][0].partition("::")[0]]
            frame_shape = (int(grp.attrs["shape0"]), int(grp.attrs["shape1"]))
    if pars_file is None:
        msg = "give pars_file, the geometry (an anri parameter file; python -m anri.io import converts ImageD11's)"
        raise ValueError(msg)
    if instrument is None or omega is None or dty is None:
        msg = "give instrument, omega and dty (the stages the scan turns and moves across the beam): never inferred"
        raise ValueError(msg)
    geometry = load_geometry(pars_file, instrument, omega, dty, log=log)  # an anri parameter file
    # y0: as given, else the parameter file's (minus its offset on dty), else 0 for a scan of the map's own
    y0_given = y0
    y0 = next((v for v in (y0, geometry["y0"], None if ds is not None else 0.0) if v is not None), None)
    if y0 is None:
        msg = f"give y0, or an offset on {dty} in the parameter file: the scan_dataset's is not read"
        raise ValueError(msg)
    # the beam's spreads and the detector's response: given, else the parameter file's, never assumed
    asked = {"y0": y0_given, "bandwidth": bandwidth, "convergence": None if convergence is None else list(convergence),
             "profile": profile, "beam_size": None if beam_size is None else list(beam_size),
             "beam_fwhm": beam_fwhm, "psf": psf, "psf_wing": None if psf_wing is None else list(psf_wing),
             "sensor": None if sensor is None else list(sensor), "det_shape": None if det_shape is None else list(det_shape)}
    resp = geometry["response"]
    bandwidth = io_params.given("bandwidth", bandwidth, resp, log)
    convergence = tuple(io_params.given("convergence", None if convergence is None else tuple(convergence), resp, log))
    psf = io_params.given("psf", psf, resp, log)
    pol = io_params.given("polarisation", pol_factor, resp, log)
    psf_wing = psf_wing if psf_wing is not None else resp.get("psf_wing")
    sensor = sensor if sensor is not None else resp.get("sensor")
    beam = io_params.given("profile", profile, resp, log)
    if beam not in ("gaussian", "box"):
        msg = f'the beam\'s profile is "gaussian" or "box", not {beam!r}'
        raise ValueError(msg)
    beam_fwhm = io_params.given("fwhm", beam_fwhm, resp, log)
    if beam == "box":
        beam_size = tuple(io_params.given("size", None if beam_size is None else tuple(beam_size), resp, log))
    if det_shape is None and resp.get("shape") is None:
        det_shape = frame_shape  # else the file's, or refused, naming it
    shape = io_params.given("shape", None if det_shape is None else tuple(det_shape), resp)
    det_shape = (int(shape[0]), int(shape[1]))
    if frame_shape is not None and det_shape != frame_shape:
        msg = f"the detector's shape {det_shape} is not the scan_dataset's frames' {frame_shape}"
        raise ValueError(msg)
    if psf_wing is None and resp.get("fluorescence") is None:
        log("detector: a Gaussian point spread, no wing (give psf_wing, or the detector's psf wing or halo)")
    if sensor is None:
        log("detector: a thin sensor, no depth kernel (give sensor, or the detector's sensor)")
    good, spatial, det_resolved = _detector(geometry, det_shape, log)
    options = {"map_file": os.path.abspath(map_file), "pars_file": os.path.abspath(pars_file), "instrument": instrument,
               "omega": omega, "dty": dty, **asked, "beam_z": beam_z, "layer": layer,
               "pol_factor": pol_factor, "omega_range": list(omega_range), "omega_step": omega_step,
               "dty_step": dty_step, "margin": margin, "density": density, "tth_max": tth_max,
               "scan_dataset": None if scan_dataset is None else os.path.abspath(scan_dataset),
               "absorption": absorption, "mu": [f"{k}={v}" for k, v in mu.items()] if isinstance(mu, dict) else mu,
               "mu_map": None if mu_map is None else os.path.abspath(mu_map),
               "remap": None if not remap else [f"{k}={v}" for k, v in remap.items()]}  # fmt: skip
    table = io_phases.parse(phases)
    if table is not None:
        options["phases"] = {k: os.path.abspath(v) for k, v in table.items()}
    table = table if table is not None else io_phases.parse(geometry["phases"])  # as given, else the file's
    if beam_z is not None and (beam != "box" or layer is not None):
        msg = "beam_z is for a box beam lower than the map, and no layer"
        raise ValueError(msg)
    pars, gonio = geometry["geo"], geometry["gonio"]  # ImageD11's: wedge and chi as the instrument's offsets
    wl = float(pars["wavelength"])
    halo, blur = None, resp.get("psf_blur") if sensor is not None else None  # the sensor's own (det-halo, det-blur)
    if resp.get("taper") is not None:
        msg = ("the parameter file gives a taper's spread across the field (det-taper), which the renderer does not draw "
               "yet (one point spread for every peak): simulate from a parameter file without the detector's taper table")
        raise ValueError(msg)
    if psf_wing is None and resp.get("fluorescence") is not None:
        from anri.fwd import response

        if resp.get("psf_halo") is None:
            msg = "the sensor's K lines need the halo's share (the detector's psf halo)"
            raise ValueError(msg)
        thr = resp.get("threshold")  # a photon counter's lower threshold; none: an integrating detector
        h = response.sensor_halo({**resp, "sensor": sensor}, io_params.HC / wl, (pars["y_size"], pars["z_size"]), thr)
        if h is None:  # sensor_halo needs the sensor's K lines, checked above
            msg = "the sensor's fluorescence lines are needed for its halo"
            raise ValueError(msg)
        halo = {"psf_halo": float(resp["psf_halo"]), "halo_shares": h["shares"].tolist(),
                "halo_sds": h["sds"].tolist(), "halo_lines": [list(x) for x in h["lines"]], "halo_error": h["error"]}
        log(f"detector: the sensor's K-fluorescence halo (det-halo) holding {halo['psf_halo']:g}, {len(h['lines'])} "
            + ("lines by their energy (no threshold: integrating)" if thr is None else f"lines counted above {thr:g} keV")
            + f", as {len(h['sds'])} Gaussians (encircled energy within {h['error']:.2g})")  # fmt: skip
    voxel, heights = map_layers(map_file)
    z_range = None
    if layer is not None:
        if not 0 <= layer < len(heights):
            msg = f"layer {layer}: the map has layers 0 to {len(heights) - 1}"
            raise ValueError(msg)
        z_range = (heights[layer] - voxel / 4, heights[layer] + voxel / 4)
    elif beam_z is not None and beam_size is not None:  # a box beam (checked above): the voxels its edges reach
        reach = beam_size[1] / 2 + 3 * beam_fwhm + voxel / 2
        z_range = (beam_z - reach, beam_z + reach)
    map_phases, voxel = read_map(map_file, z_range)
    loaded = {}
    if table is None:
        log("WARNING: no phases given: the map's own lattices and space groups, |F|^2 = 1 and no attenuation from a "
            "CIF; give each phase's CIF (phases)")  # fmt: skip
    else:
        loaded = io_phases.load(table, log)
        missing = [p["name"] for p in map_phases if p["name"] not in loaded]
        if missing:
            msg = f"the map's phases {missing} have no entry in the phases {list(loaded)}"
            raise ValueError(msg)
        for p in map_phases:  # the CIF's lattice is the reference; the map's UBIs (the sample) are unchanged
            ph = loaded[p["name"]]
            if not np.allclose(p["lattice"], ph["lattice"], rtol=1e-6) or p["space_group"] != ph["space_group"]:
                log(f"phase {p['name']}: the map holds lattice {', '.join(f'{v:.6g}' for v in p['lattice'])}, "
                    f"space group {p['space_group']}; its UBIs are kept, and its reference is {ph['file']}'s")  # fmt: skip
            p["lattice"], p["space_group"] = [float(v) for v in ph["lattice"]], ph["space_group"]
    if not any(_n_voxels(p["entries"]) for p in map_phases):
        msg = f"no voxels of {map_file} in z {z_range}"
        raise ValueError(msg)
    for p in map_phases:  # heights from the beam's centre; a layer alone is a 2D map, at z = 0
        e = p["entries"]
        z = e["origin"][2:3] if "labels" in e else e["pos"][:, 2]  # a view: the volume's origin, or each voxel's
        if layer is not None:
            z[...] = 0.0
        elif beam_z is not None:
            z[...] -= beam_z
    if z_range is not None:
        n_lit = sum(_n_voxels(p["entries"]) for p in map_phases)
        what = f"layer {layer}" if layer is not None else f"the beam at z = {beam_z:g}"
        log(f"{what}: {n_lit} voxels with z in [{z_range[0]:.4g}, {z_range[1]:.4g}] of the map's {len(heights)} layers")
    if dty_step is not None:
        ystep = dty_step
    else:
        ystep = voxel if ds is None else float(np.median(np.diff(ds["ybincens"])))
    fwhm = beam_fwhm
    tth = _tth_max(pars, det_shape) if tth_max is None else tth_max
    dsmax = 2 * np.sin(np.radians(tth / 2)) / wl
    extents = [_extent(p["entries"]) for p in map_phases if _n_voxels(p["entries"])]
    radius = max(r_ for r_, _ in extents)
    z = np.concatenate([z_ for _, z_ in extents])
    voxel_3d = beam == "box" and np.unique(np.round(z / voxel)).size > 1
    size = None
    if beam == "box":
        size = beam_size
    if ds is None and beam == "box":
        om, dy = motor_grid(tuple(omega_range), omega_step, (y0, y0), 1.0)
    elif ds is None:
        n_side = int(np.ceil((radius + margin * fwhm) / ystep))
        om, dy = motor_grid(tuple(omega_range), omega_step, (y0 - n_side * ystep, y0 + n_side * ystep), ystep)
    else:  # the dataset's own frames
        om, dy = np.asarray(ds["omega"], float), read_frame_dty(ds)
        omega_step = float(np.median(np.diff(om[0])))
    if isinstance(mu, (int, float)) and len(map_phases) > 1:
        msg = "several phases: give mu per phase, as {name: value} (--mu NAME=VALUE)"
        raise ValueError(msg)
    shape = (f"box beam {size[0]:g} x {size[1]:g}, edges FWHM {fwhm:g}, {'cubes' if voxel_3d else 'columns'}"
             if size is not None else f"beam FWHM {fwhm:g}")  # fmt: skip
    log(f"map {map_file}: {len(map_phases)} phase(s), voxel {voxel:g}, sample radius {radius:.4g}; scan {om.shape[0]} "
        f"rows of {ystep:g} x {om.shape[1]} frames of {omega_step:g} deg; {shape}, convergence {convergence[0]:g}, "
        f"{convergence[1]:g} rad, bandwidth {bandwidth:g} FWHM; 2theta up to {tth:.2f} deg")  # fmt: skip

    resolved = {"wavelength": wl, "voxel_size": voxel, "dty_step": ystep, "beam_fwhm": fwhm, "convergence": list(convergence), "y0": y0, "profile": beam,
                "bandwidth": bandwidth, "psf": psf, "psf_wing": None if psf_wing is None else list(psf_wing),
                **(halo or {}), **({} if blur is None else {"psf_blur": float(blur)}),
                **({} if resp.get("psf_core_slow") is None else {"psf_core_slow": float(resp["psf_core_slow"])}),
                "sensor": None if sensor is None else list(sensor), "det_shape": list(det_shape), "polarisation": pol,
                "sig_wavelength": wl * fwhm_to_sigma(bandwidth), "sig_beam": fwhm_to_sigma(fwhm), "tth_max": tth,
                "n_rows": om.shape[0], "n_frames": om.shape[1], "sample_radius": radius,
                "phases": [p["name"] for p in map_phases], "voxel_3d": bool(voxel_3d), **det_resolved}  # fmt: skip
    if size is not None:
        resolved.update({"width_beam": float(size[0]), "width_beam_v": float(size[1]),
                         "sig_beam_v": fwhm_to_sigma(fwhm)})  # fmt: skip
    mus, mu_grid = {}, None  # attenuation: each phase's mu, or the given map
    if absorption and mu_map is not None:
        mu_grid = np.load(mu_map).astype(np.float32)
        if mu_grid.ndim != 2 or mu_grid.shape[0] != mu_grid.shape[1]:
            msg = f"{mu_map}: an [n, n] map is needed, not {mu_grid.shape}"
            raise ValueError(msg)
        log(f"absorption: through {mu_map} ({mu_grid.shape[0]} x {mu_grid.shape[0]} voxels of {voxel:g}, mu up to "
            f"{mu_grid.max():.4g})")  # fmt: skip
    elif absorption:
        for p in map_phases:
            mu_cif = io_phases.attenuation(loaded[p["name"]], wl) if p["name"] in loaded else None
            if isinstance(mu, dict) and p["name"] in mu:
                mus[p["name"]] = float(mu[p["name"]])
            elif isinstance(mu, (int, float)):
                mus[p["name"]] = float(mu)
            elif mu_cif is not None:
                mus[p["name"]] = mu_cif
        if len(mus) < len(map_phases):
            log(f"absorption: not modelled (no mu or CIF for {[p['name'] for p in map_phases if p['name'] not in mus]})")
            mus = {}
        else:
            log("absorption: through the map, mu " + ", ".join(f"{k} {v:.4g}" for k, v in mus.items()) + " per unit "
                "length")  # fmt: skip
    if mus:
        resolved["mu"] = [f"{k}={v}" for k, v in mus.items()]
    resolved["absorption"] = mu_grid is not None or bool(mus)
    check_out(out, [map_file, pars_file, scan_dataset, None if ds is None else ds["sparsefile"],
                    *(ph["file"] for ph in loaded.values())])  # fmt: skip
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with h5py.File(out, "w") as h:
        write_provenance(h, "prepare", None, options, resolved, command)
        if geometry["text"] is not None:  # the geometry's parameter file, merged
            h["provenance"].attrs["geometry_file"] = geometry["text"]
        io_phases.write(h, loaded)
        write_attrs(h.create_group("pars"), pars)
        write_gonio(h, gonio)
        h["scan/omega"], h["scan/dty"] = om, dy
        if mu_grid is not None:
            h["absorption/mu_map"] = mu_grid
        if good is not None:  # the detector as rendered: its measured pixels, and its distortion
            h.create_dataset("detector/good", data=good, compression="lzf")
        if spatial is not None:
            h.create_dataset("detector/spatial", data=np.stack(spatial), compression="lzf")
        for p in map_phases:
            ph = loaded.get(p["name"])
            hkls = reflections(p["lattice"], p["space_group"], wl, dsmax)["hkl"].astype(float)
            F2 = np.ones(len(hkls)) if ph is None else io_phases.structure_factors(ph, hkls, wl)
            g = h.create_group(f"phases/{p['name']}")
            write_attrs(g, {"lattice": p["lattice"], "space_group": p["space_group"],
                            "file": None if ph is None else ph["file"]})  # fmt: skip
            ent = dict(p["entries"])  # the counts scale: a grain map's volume may keep its density a scalar
            ent["density"] = density * np.asarray(ent.get("density", 1.0), float)
            for k, v in ent.items():
                v = np.asarray(v)
                g.create_dataset(k, data=v, compression="lzf" if v.ndim and v.size > 1 else None)
            g["hkls"], g["F2"] = hkls, F2
            grain_map = "grain" in ent or "labels" in ent
            n_grains = f" in {len(ent['grain_ubi'])} grains" if grain_map else ""
            form = " (a label volume)" if "labels" in ent else ""
            log(f"phase {p['name']}: {_n_voxels(ent)} entries{n_grains}{form}, {len(hkls)} reflections, "
                + ("|F|^2 = 1" if ph is None or ph["kind"] == "par" else f"|F|^2 from {ph['file']}"))  # fmt: skip
    log(f"-> {out}")
    write_log(out, lines)
    return out


def _detector(geometry: dict, det_shape: tuple[int, int], log: Callable) -> tuple[np.ndarray | None, tuple | None, dict]:
    """Return the parameter file's detector as prepare renders it: its measured pixels and its distortion.

    Both are the parameter file's (:func:`anri.io.params.detector_files`): a detector without a ``mask`` measures
    every pixel, one without a distortion (``spatial``) has ideal pixels. What the file gives that is not modelled
    (thresholds, ``max_rate``) is logged.

    Returns
    -------
    good, spatial, resolved
        [n_slow, n_fast] bool, True where a pixel is measured (None: every pixel); (dx, dy) [n_slow, n_fast] float32
        (None: ideal pixels); and what prepare records of them
    """
    import anri.io.params as io_params
    from anri.io.imaged11 import read_mask

    files = io_params.detector_files(geometry)
    good, spatial = None, None
    if files["mask"]:
        good = read_mask(files["mask"])
        if good.shape != det_shape:
            msg = f"the detector's mask {files['mask']} has shape {good.shape}, the detector {det_shape}"
            raise ValueError(msg)
        log(f"detector: mask {files['mask']}, {np.count_nonzero(~good) / good.size:.1%} of the pixels masked record "
            "nothing")  # fmt: skip
    else:
        log("detector: no mask in the parameter file: every pixel is measured")
    if files["spatial"] is not None:
        spatial = tuple(np.asarray(m, np.float32) for m in files["spatial"])
        if spatial[0].shape != det_shape:
            msg = f"the detector's distortion ({files['spatial_source']}) has shape {spatial[0].shape}, the detector {det_shape}"
            raise ValueError(msg)
        log(f"detector: rendered on the raw pixels through its distortion ({files['spatial_source']})")
    else:
        log("detector: no distortion in the parameter file: ideal pixels")
    resp = geometry["response"]
    unmodelled = [k for k in ("threshold", "upper_threshold", "max_rate") if resp.get(k) is not None]
    if unmodelled:
        log(f"detector: {', '.join(unmodelled)} not modelled (thresholds only through the point spread; no counting "
            "losses, no saturation)")  # fmt: skip
    resolved = {"mask_file": files["mask"], "masked_fraction": 0.0 if good is None else np.count_nonzero(~good) / good.size,
                "spatial_source": files["spatial_source"]}  # fmt: skip
    return good, spatial, resolved


def load_prepare(path: str) -> dict:
    """Read a prepare stage file back, ready to render.

    With absorption, each phase's entries get their optical depths (:func:`anri.fwd.render.add_absorption`).

    Returns
    -------
    dict
        "phases" [(entries, hkls, F2), ...], "names", "cells" (ImageD11 lattice parameters per phase), "geom"
        (:func:`anri.io.imaged11.geom_from_pars`, with the detector's distortion as "spatial" if rendered through
        it), "good" (the detector's measured pixels, or None for every pixel), "gonio" (the goniometer, as prepare read it from the parameter
        file: :func:`anri.io.params.scan_gonio`), "omega", "dty", "det_shape", "pars" (as read), "prov"
    """
    from anri.io.imaged11 import cell_from_lattice, geom_from_pars

    prov = read_provenance(path)
    o, r = prov["options"], prov["resolved"]
    with h5py.File(path, "r") as h:
        pars = read_attrs(h["pars"])
        omega, dty = h["scan/omega"][()], h["scan/dty"][()]
        phases, cells = [], {}
        for name in r["phases"]:
            g = h[f"phases/{name}"]
            a = read_attrs(g)
            entries = {k: g[k][()] for k in _ENTRY_KEYS if k in g}
            phases.append((entries, g["hkls"][()], g["F2"][()]))
            cells[name] = cell_from_lattice(a["lattice"], a["space_group"])
        mu_map = h["absorption/mu_map"][()] if "absorption/mu_map" in h else None
        good = h["detector/good"][()] if "detector/good" in h else None
        spatial = tuple(h["detector/spatial"][()]) if "detector/spatial" in h else None
    if r.get("absorption"):  # per voxel: a grain map's volume is listed (on the host) first
        from anri.fwd.render import add_absorption, grain_voxels

        phases = [(grain_voxels(e) if "labels" in e else e, hk, f2) for e, hk, f2 in phases]
        mus = dict(v.split("=", 1) for v in r.get("mu") or [])
        mu = np.array([float(mus[n]) for n in r["phases"]]) if mus else None
        phases = add_absorption(phases, r["voxel_size"], mu, mu_map)
    gonio = read_gonio(path)  # the parameter file's goniometer, as prepare read it: never rebuilt from ImageD11's keys
    if pars.get("wedge", 0.0) != 0.0 or pars.get("chi", 0.0) != 0.0:
        refuse_old(path, "prepare", "wedge or chi in its detector parameters, not in its goniometer")
    if "convergence" not in r:
        refuse_old(path, "prepare", "no resolved convergence, point spread or detector shape")
    sensor = r.get("sensor")
    geom = geom_from_pars(pars, gonio, r["y0"], r["sig_wavelength"], *r["convergence"], r["sig_beam"],
                          r["voxel_size"], pol_factor=r["polarisation"] if "polarisation" in r else o["pol_factor"], sig_psf=r["psf"], psf_mix=_psf_mix(r),
                          sensor=None if sensor is None else (1.0 / sensor[0], sensor[1]),
                          width_beam=r.get("width_beam", 0.0), sig_beam_v=r.get("sig_beam_v", 0.0),
                          width_beam_v=r.get("width_beam_v", 0.0), voxel_3d=r.get("voxel_3d", False))  # fmt: skip
    if spatial is not None:
        geom["spatial"] = spatial
    if r.get("psf_blur") is not None:  # a phosphor's light spread by depth (det-blur)
        geom["sensor_blur"] = float(r["psf_blur"])
    if r.get("psf_core_slow") is not None:  # a core wider along the slow axis (det-psf-slow)
        geom["sig_psf_slow2"] = float(r["psf_core_slow"]) ** 2 - float(r["psf"]) ** 2
    return {"phases": phases, "names": r["phases"], "cells": cells, "geom": geom, "gonio": gonio, "omega": omega,
            "dty": dty, "det_shape": tuple(r["det_shape"]), "good": good, "pars": pars, "prov": prov}  # fmt: skip


def _psf_mix(r: dict) -> tuple | None:
    """Return a prepare file's point spread as geom "psf_mix" (:func:`anri.fwd.response.psf_mixture`), or None.

    A core and its wing or halo; None for a core alone.
    """
    from anri.fwd import response

    if r.get("psf_wing") is not None:
        share, sd = response.psf_mixture(r["psf"], r["psf_wing"][0], wing=r["psf_wing"][1])
    elif r.get("psf_halo") is not None:
        share, sd = response.psf_mixture(r["psf"], r["psf_halo"], halo=(r["halo_shares"], r["halo_sds"]))
    else:
        return None
    return tuple((float(f), float(s)) for f, s in zip(share, sd))


# -------------------------------------------------------------------------------------------------------- 2. render
def parse_rows(rows: str | None, n_rows: int) -> range:
    """Rows "a:b" (Python slice, either end optional) of a scan of n_rows, as a range; None: every row."""
    if rows is None:
        return range(n_rows)
    a, _, b = rows.partition(":")
    return range(n_rows)[slice(int(a) if a else None, int(b) if b else None)]


def stage_render(
    prepare_file: str, out: str | None = None, *, rows: str | None = None, cut: float = 1.0,
    pixels_in_spot: int = PIXELS_IN_SPOT, noise: str = "poisson", seed: int = 0, window: tuple = (3, 7, 7),
    max_frames: int | None = 31, batch: int = 2**16, splat: bool = False, frames_per_call: int | None = None,
    command: str | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Render rows of the scan, every phase summed, and record them as ImageD11 scan groups (:func:`record`).

    Parameters
    ----------
    prepare_file
        From :func:`stage_prepare`
    out
        Output file (default: the prepare file's name with ``_render``, and ``_<first>-<last>`` for some rows only)
    rows
        "a:b", the rows to render (a Python slice; default every row)
    cut, pixels_in_spot, noise, seed
        The recording, see :func:`record`: ImageD11's segmentation cut and group size, the counts drawn (Poisson) or
        rounded (tests only), and the seed of the draws
    window, max_frames, batch, splat
        See :func:`anri.fwd.render.render_row`; splat (every phase a grain map) renders whole spots, for DCT-like maps
    frames_per_call
        Render each row this many frames at a time (default: a row at once), see
        :func:`write_rendered_rows`: a box beam's one long rotation may not fit in memory at once

    Returns
    -------
    str
        The file written: a scan group "<row + 1>.1" per row rendered, and per-row "stats"
    """
    log, lines = recorder(log)
    options = {"rows": rows, "cut": cut, "pixels_in_spot": pixels_in_spot, "noise": noise, "seed": seed,
               "window": list(window), "max_frames": max_frames, "batch": batch, "splat": splat,
               "frames_per_call": frames_per_call}  # fmt: skip
    p = load_prepare(prepare_file)
    todo = parse_rows(rows, p["omega"].shape[0])
    if len(todo) == 0:
        msg = f"rows {rows!r}: none of the {p['omega'].shape[0]} rows"
        raise ValueError(msg)
    if out is None:
        out = stage_path(prepare_file, "render")
        if rows is not None:
            out = f"{out[:-3]}_{todo[0]:04d}-{todo[-1]:04d}.h5"
    log(f"rendering rows {todo[0]}..{todo[-1]} of {p['omega'].shape[0]}, {len(p['phases'])} phase(s)")
    t0 = time.perf_counter()
    check_out(out, [prepare_file])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with h5py.File(out, "w") as h:
        write_provenance(h, "render", prepare_file, options, {"first_row": todo[0], "last_row": todo[-1]}, command)
        stats = write_rendered_rows(h, p["phases"], p["geom"], p["omega"], p["dty"], p["det_shape"], good=p["good"], rows=todo,
                                    cut=cut, pixels_in_spot=pixels_in_spot, noise=noise, seed=seed, log=log,
                                    window=tuple(window), max_frames=max_frames, batch=batch, splat=splat,
                                    frames_per_call=frames_per_call)  # fmt: skip
        idx = np.asarray(todo)
        h["stats/rows"] = idx
        for k, v in stats.items():
            h[f"stats/{k}"] = v[idx]
    write_results(out, {"peaks": int(stats["n_peaks"][idx].sum()), "pixels": int(stats["n_pixels"][idx].sum()),
                        "window_capture_min": float(stats["captured_min"][idx].min()),
                        "seconds": time.perf_counter() - t0})  # fmt: skip
    log(f"-> {out} ({time.perf_counter() - t0:.0f} s)")
    write_log(out, lines)
    return out


# ------------------------------------------------------------------------------------------------------ 3. assemble
def render_parts(prepare_file: str) -> list[str]:
    """Return the render stage files beside a prepare file that were made from it (by id)."""
    pid = read_provenance(prepare_file)["id"]
    base = stage_path(prepare_file, "render")[:-3]
    found = []
    for f in sorted(glob.glob(f"{base}*.h5")):
        prov = read_provenance(f)
        if prov["stage"] == "render" and prov.get("source_id") == pid:
            found.append(f)
    return found


def stage_assemble(
    prepare_file: str, analysisroot: str, sample: str, dataset: str, out: str | None = None, *,
    parts: list | None = None, peaks_table: bool = False, command: str | None = None, log: Callable = print,
) -> str:  # fmt: skip
    """Gather rendered rows into an ImageD11 dataset: the sparse file, ``pars/`` and the DataSet (needs ImageD11).

    Writes ``{analysisroot}/{sample}/{sample}_{dataset}/{sample}_{dataset}_sparse.h5`` and ``_dataset.h5`` (refusing
    to overwrite a sparse file), and ``{analysisroot}/pars/``: ``geometry.toml``, the anri parameter file it was
    rendered with (what anri's stages read), and, for ImageD11's tools, its geometry, one ``.par`` per phase and ``pars.json``. The DataSet names the detector's mask
    and, as ``e2dx.edf`` and ``e2dy.edf``, the distortion maps the frames were rendered through.

    Parameters
    ----------
    prepare_file
        From :func:`stage_prepare`
    analysisroot, sample, dataset
        Where the ImageD11 dataset goes
    out
        This stage's own file, the provenance of the dataset (default: the prepare file's name with ``_assemble``)
    parts
        Render stage files (default: every one beside the prepare file made from it); together they must hold every
        row once
    peaks_table
        Also write ImageD11's peaks table (2D peaks segmented from the pixels), and zero distortion maps for frames
        on ideal pixels (ImageD11 corrects its peaks only through some)

    Returns
    -------
    str
        This stage's file
    """
    from anri.io.imaged11 import write_dataset, write_distortion, write_pars, write_peaks_table, write_zero_distortion

    analysisroot = os.path.abspath(analysisroot)
    log, lines = recorder(log)
    options = {"analysisroot": analysisroot, "sample": sample, "dataset": dataset,
               "peaks_table": peaks_table}  # fmt: skip
    p = load_prepare(prepare_file)
    pid, n_rows = p["prov"]["id"], p["omega"].shape[0]
    parts = render_parts(prepare_file) if parts is None else list(parts)
    seen = np.zeros(n_rows, int)
    for f in parts:
        prov = read_provenance(f)
        if prov.get("source_id") != pid:
            msg = f"{f} was not rendered from {prepare_file}"
            raise ValueError(msg)
        with h5py.File(f, "r") as h:
            seen[h["stats/rows"][()]] += 1
    if (seen != 1).any():
        msg = (f"the parts {parts} hold rows {np.flatnonzero(seen == 0).tolist()} not at all and "
               f"{np.flatnonzero(seen > 1).tolist()} more than once")  # fmt: skip
        raise ValueError(msg)
    out = stage_path(prepare_file, "assemble", out)
    check_out(out, [prepare_file, *parts])
    folder = os.path.join(analysisroot, sample, f"{sample}_{dataset}")
    os.makedirs(folder, exist_ok=True)
    sparse = os.path.join(folder, f"{sample}_{dataset}_sparse.h5")
    n_pixels = 0
    with h5py.File(sparse, "w-") as hout:
        for f in parts:
            with h5py.File(f, "r") as h:
                for name in h:
                    if _SCAN.match(name):
                        h.copy(name, hout)
                n_pixels += int(h["stats/n_pixels"][()].sum())
    pars_dir = os.path.join(analysisroot, "pars")
    parfile = write_pars(pars_dir, p["pars"], p["cells"])  # for ImageD11
    with h5py.File(prepare_file, "r") as h:  # for anri: the merged parameter file the scan was prepared with
        geometry_text = h["provenance"].attrs["geometry_file"]
    params_file = os.path.join(pars_dir, "geometry.toml")
    with open(params_file, "w", encoding="utf-8") as f:
        f.write(geometry_text)
    e2dx = e2dy = None  # for ImageD11, the distortion the frames were rendered through, as e2dx and e2dy
    if "spatial" in p["geom"]:
        e2dx, e2dy = write_distortion(pars_dir, *p["geom"]["spatial"])
    elif peaks_table:
        e2dx, e2dy = write_zero_distortion(pars_dir, p["det_shape"])
    mask_file = p["prov"]["resolved"].get("mask_file") or None  # the mask the frames were recorded through
    dsfile = write_dataset(sparse, analysisroot, sample, dataset, y0=p["prov"]["resolved"]["y0"], parfile=parfile,
                           e2dxfile=e2dx, e2dyfile=e2dy, maskfile=mask_file)  # fmt: skip
    log(f"{len(parts)} part(s), {n_rows} rows, {n_pixels} pixels -> {sparse}, {dsfile}, {parfile}")
    resolved = {"sparse_file": sparse, "dataset_file": dsfile, "parfile": parfile, "params_file": params_file,
                "parts": [os.path.abspath(f) for f in parts], "part_ids": [read_provenance(f)["id"] for f in parts]}  # fmt: skip
    if peaks_table:
        resolved["peaks_table"] = write_peaks_table(dsfile)
    with h5py.File(out, "w") as h:
        write_provenance(h, "assemble", prepare_file, options, resolved, command)
    write_results(out, {"rows": n_rows, "pixels": n_pixels})
    log(f"-> {out}")
    write_log(out, lines)
    return out


def run_command(assemble_file: str) -> str:
    """Return the ``python -m anri.simulate run`` command that remakes an assemble stage file and the dataset.

    Every option recorded by the prepare stage, the render parts (all rows) and the assemble stage is given, defaults
    included.

    Parameters
    ----------
    assemble_file
        From :func:`stage_assemble`
    """
    import shlex

    from anri.io.provenance import upstream

    from .__main__ import parser

    a = read_provenance(assemble_file)
    prep = read_provenance(upstream(assemble_file, "prepare"))["options"]
    part = read_provenance(a["resolved"]["parts"][0])["options"]
    asm = a["options"]
    if "map_file" not in prep:
        refuse_old(upstream(assemble_file, "prepare"), "prepare", "options named map and pars")
    args = [prep.pop("map_file"), prep.pop("pars_file"), *(asm.pop(k) for k in ("analysisroot", "sample", "dataset"))]
    part.pop("rows", None)
    if "noise" not in part:  # rendered before the recording model: rounded, cut, no group rule
        part.update(noise="round", pixels_in_spot=1)
    return shlex.join(command_line(parser(), "run", args, {**prep, **part, **asm}))


def simulate_sparse(
    path: str,
    entries: dict,
    hkls: np.ndarray,
    F2: np.ndarray,
    geom: dict,
    omega: np.ndarray,
    dty: np.ndarray,
    det_shape: tuple[int, int],
    cut: float = 1,
    pixels_in_spot: int = PIXELS_IN_SPOT,
    noise: str = "poisson",
    seed: int = 0,
    transmission: np.ndarray | None = None,
    omega_motor: str = "rot_center",
    dty_motor: str = "dty",
    window: tuple[int, int, int] = (3, 7, 7),
    batch: int = 2**16,
    max_frames: int | None = None,
) -> dict:
    """Render every dty row of a scan and write the sparse pixels file, one row at a time.

    Parameters
    ----------
    path
        Output HDF5 file; must not exist
    entries, hkls, F2, geom
        See :func:`anri.fwd.render.render_row`, for a single phase
    omega, dty
        [n_rows, n_frames] motor positions, e.g. from :func:`motor_grid` or an ImageD11 DataSet
    det_shape
        (n_slow, n_fast)
    cut, pixels_in_spot, noise, seed
        The recording, see :func:`record`
    transmission
        Optional [n_rows, n_frames] transmission factor per frame
    omega_motor, dty_motor
        Motor names written to the file
    window, batch, max_frames
        Passed on to :func:`anri.fwd.render.render_row`

    Returns
    -------
    stats: dict
        Per row: as :func:`write_rendered_rows`
    """
    with h5py.File(path, "w-") as hout:
        return write_rendered_rows(hout, [(entries, hkls, F2)], geom, omega, dty, det_shape, cut=cut,
                                   pixels_in_spot=pixels_in_spot, noise=noise, seed=seed, transmission=transmission, omega_motor=omega_motor, dty_motor=dty_motor,
                                   window=window, batch=batch, max_frames=max_frames)  # fmt: skip


def record(
    frame: np.ndarray, pixel: np.ndarray, lam: np.ndarray, det_shape: tuple[int, int], cut: float = 1,
    pixels_in_spot: int = PIXELS_IN_SPOT, noise: str = "poisson", seed: int | tuple = 0, frame0: int = 0,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Record a row's expected light as the detector and ImageD11's segmentation record it.

    A photon count per cell, then the cut and the group rule (:func:`anri.io.imaged11.segment`, as ImageD11's
    ``lima_segmenter`` does), as the theory page "What the detector records" models them. On the device, a block of
    frames at a time (:func:`_record_block`): each count is drawn from a key of (seed, frame0 + frame, pixel) alone, so
    the same seed gives the same counts however the frames are split between calls. The group rule for groups of up
    to 3 pixels is decided from each pixel's kept neighbours (:func:`_record_block`); larger ones go through
    :func:`anri.io.imaged11.segment` on the host.

    Parameters
    ----------
    frame, pixel, lam
        [n] the rendered cells (sorted by (frame, pixel), each once) and their expected light (photons); cells not
        given have none
    det_shape
        (n_slow, n_fast)
    cut, pixels_in_spot
        ImageD11's segmentation: counts strictly above cut, in 8-connected groups of at least pixels_in_spot pixels
        per frame (default 3, as ImageD11)
    noise
        "poisson": each count drawn from Poisson(lam), independently (rec-poisson), so the file is a realisation of
        the recording model. "round": lam rounded, for tests that need a fixed result. A rounded count is neither a
        realisation nor the expected recorded value (which is not an integer, and cannot be written as sparse
        counts): never compare a method's model with rounded data
    seed
        Seed of the draws: a non-negative int, or a tuple of them (e.g. (seed, row)), folded into one JAX key
    frame0
        Frame number of frame 0 in the whole row (the frames' numbers in the draws' keys)

    Returns
    -------
    counts: np.ndarray
        [n] the photon counts
    keep: np.ndarray
        [n] bool, the cells recorded
    """
    import jax

    if noise not in NOISE:
        msg = f"noise {noise!r}: one of {NOISE}"
        raise ValueError(msg)
    frame, pixel, lam = np.asarray(frame), np.asarray(pixel), np.asarray(lam)
    n = frame.size
    counts, keep = np.zeros(n, np.int64), np.zeros(n, bool)
    if n == 0:
        return counts, keep
    key = jax.random.key(0)
    for k, s in enumerate(np.atleast_1d(np.asarray(seed, np.int64))):
        key = jax.random.key(int(s)) if k == 0 else jax.random.fold_in(key, int(s))
    ns, nf = det_shape
    # frames whose (frame, pixel) keys fit int32, and whose dense neighbour arrays (one byte a cell) take <= 512 MB
    per_block = max(1, min((2**31 - 1) // (ns * nf) - 1, 2**29 // (ns * nf)))
    group = int(pixels_in_spot) if pixels_in_spot <= 3 else 1  # larger groups: the host's segment below
    edges = np.flatnonzero(np.diff((frame - frame[0]) // per_block)) + 1
    for a, b in zip(np.r_[0, edges], np.r_[edges, n]):
        size = 1 << max(10, int(b - a - 1).bit_length())  # a power of 2: few compiles
        pad = size - (b - a)
        f0 = int(frame[a])
        fr = np.concatenate([frame[a:b] - f0, np.full(pad, per_block + 1)]).astype(np.int32)  # padding sorts last
        px = np.concatenate([pixel[a:b], np.zeros(pad)]).astype(np.int32)
        lm = np.concatenate([lam[a:b], np.zeros(pad)]).astype(np.float32)
        nfr = 1 << int(frame[b - 1] - f0).bit_length()  # frames spanned, up to a power of 2: few compiles
        c, kp = _record_block(fr, px, lm, b - a, key, frame0 + f0, float(cut), ns, nf, nfr, group,
                              noise == "poisson")  # fmt: skip
        counts[a:b], keep[a:b] = np.asarray(c)[: b - a], np.asarray(kp)[: b - a]
    if pixels_in_spot > 3:
        from anri.io.imaged11 import segment

        keep = segment(frame, pixel, counts, det_shape, cut, pixels_in_spot)
    return counts, keep


def _record_block(
    frame: np.ndarray, pixel: np.ndarray, lam: np.ndarray, n: int, key: Any, frame0: int, cut: float, ns: int,  # noqa: ANN401
    nf: int, nfr: int, group: int, poisson: bool,
) -> tuple:  # fmt: skip
    """Return the counts and the recorded mask of one block of frames, on the device (see :func:`record`).

    ``frame`` is relative to the block's first frame (whose number in the row is ``frame0``), so that frame x
    pixels-per-frame + pixel fits int32; the first n cells are real, the rest padding (sorted last). The group rule
    for ``group`` <= 3 is local: a kept pixel's 8-connected group of kept pixels has at least 2 pixels if it has a
    kept neighbour, and at least 3 if it has two, or one neighbour that has two (its group then reaches a third pixel
    through that neighbour, its only way out); so ``segment`` is not needed for ImageD11's default of 3. Neighbours
    are read from a dense array of the block's ``nfr`` frames (static: a power of 2 at least the frames spanned).
    """
    return _record_jit()(frame, pixel, lam, n, key, frame0, cut, ns, nf, nfr, group, poisson)


@functools.cache
def _record_jit() -> Callable:
    """Build the jitted body of :func:`_record_block`, once, on first use (no JAX at import time)."""
    import jax
    import jax.numpy as jnp

    def uniforms(keys: jax.Array, i: int | jax.Array, n: int, dtype: Any) -> jax.Array:  # noqa: ANN401
        """[m, n] uniforms in [0, 1) from each cell's key folded with i (a draw's own stream), in lam's dtype."""
        return jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, i), (n,), dtype))(keys)

    def _poisson(keys: jax.Array, lam: jax.Array) -> jax.Array:
        """One Poisson count per cell [m], each from its own key: inversion below lam = 10, else rejection.

        Below 10: X = min {k : u <= F(k)} from one uniform u, the cdf summed term by term (no further random numbers;
        jax.random.poisson's Knuth branch draws one per step, and under vmap runs both its branches on every cell).
        Each cell stops at lam + 12 sqrt(lam) + 12 (P(X >= that) < 1e-25), so a u above the cdf's float32 rounding
        cannot run on. From 10: the transformed rejection of jax.random.poisson (the same constants), attempt j's two
        uniforms from the cell's key folded with j + 1, until every cell has accepted (acceptance > 0.85 an attempt).
        """
        small = lam < 10.0
        lam_s = jnp.where(small, lam, 0.0)
        k_max = jnp.ceil(lam_s + 12.0 * jnp.sqrt(lam_s) + 12.0)
        u = uniforms(keys, 0, 1, lam.dtype)[:, 0]

        def inv_cond(c: tuple) -> jax.Array:
            return jnp.any(c[4])

        def inv_body(c: tuple) -> tuple:
            k, x, p, cdf, go = c
            x = x + go  # u > F(k): X > k
            k = k + 1.0
            p = p * lam_s / k
            cdf = cdf + p
            return k, x, p, cdf, go & (u > cdf) & (k < k_max)

        p0 = jnp.exp(-lam_s)
        x = jax.lax.while_loop(inv_cond, inv_body, (0.0, jnp.zeros_like(lam), p0, p0, small & (u > p0)))[1]

        big = ~small
        lam_r = jnp.where(big, lam, 1e5)
        log_lam = jnp.log(lam_r)
        b = 0.931 + 2.53 * jnp.sqrt(lam_r)
        a = -0.059 + 0.02483 * b
        inv_alpha = 1.1239 + 1.1328 / (b - 3.4)
        v_r = 0.9277 - 3.6224 / (b - 2)

        def rej_cond(c: tuple) -> jax.Array:
            return jnp.any(~c[2])

        def rej_body(c: tuple) -> tuple:
            j, k_out, done = c
            uv = uniforms(keys, j + 1, 2, lam.dtype)
            uu, v = uv[:, 0] - 0.5, uv[:, 1]
            us = 0.5 - jnp.abs(uu)
            k = jnp.floor((2 * a / us + b) * uu + lam_r + 0.43)
            s_ = jnp.log(v * inv_alpha / (a / (us * us) + b))
            t = -lam_r + k * log_lam - jax.scipy.special.gammaln(k + 1)
            accept = ((us >= 0.07) & (v <= v_r)) | (~((k < 0) | ((us < 0.013) & (v > us))) & (s_ <= t))
            take = accept & ~done
            return j + 1, jnp.where(take, k, k_out), done | accept

        k_rej = jax.lax.while_loop(rej_cond, rej_body, (0, jnp.zeros_like(lam), small))[1]
        return jnp.where(lam > 0, jnp.where(small, x, k_rej), 0.0).astype(jnp.int32)

    @functools.partial(jax.jit, static_argnames=("ns", "nf", "nfr", "group", "poisson"))
    def body(frame: jax.Array, pixel: jax.Array, lam: jax.Array, n: jax.Array, key: jax.Array, frame0: jax.Array,
             cut: jax.Array, ns: int, nf: int, nfr: int, group: int, poisson: bool) -> tuple:  # fmt: skip
        real = jnp.arange(frame.shape[0]) < n
        if poisson:  # one key per (frame number in the row, pixel): the same draw however the frames are split
            keys = jax.vmap(lambda f, p: jax.random.fold_in(jax.random.fold_in(key, frame0 + f), p))(frame, pixel)
            counts = _poisson(keys, jnp.where(real, lam, 0.0))
        else:
            counts = jnp.round(lam).astype(jnp.int32)
        counts = jnp.where(real, counts, 0)
        kept = real & (counts > cut)
        if group <= 1:
            return counts, kept
        # neighbours looked up in a dense per-cell array of the block's frames (one read each, not a search): first
        # whether each is kept, giving deg; then deg + 1 of the kept ones, to see a deg == 1 pixel's neighbour's deg
        cell = frame * (ns * nf) + pixel
        size = nfr * ns * nf
        r, c = pixel // nf, pixel % nf
        steps = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]

        def look(dense: jax.Array) -> list:
            return [jnp.where((r + dr >= 0) & (r + dr < ns) & (c + dc >= 0) & (c + dc < nf),
                              dense.at[cell + dr * nf + dc].get(mode="fill", fill_value=0), 0)
                    for dr, dc in steps]  # fmt: skip

        # each cell written once (cells are unique and sorted; padding sent past the end, each to its own index, and
        # dropped): a plain write, no atomics
        at = jnp.where(real, cell, size + jnp.arange(frame.shape[0], dtype=cell.dtype))

        def dense_of(x: jax.Array) -> jax.Array:
            return jnp.zeros(size, jnp.uint8).at[at].set(x.astype(jnp.uint8), mode="drop", unique_indices=True,
                                                         indices_are_sorted=True)  # fmt: skip

        dense = dense_of(kept)
        deg = jnp.where(kept, sum(x.astype(jnp.int32) for x in look(dense)), 0)
        if group == 2:
            return counts, kept & (deg >= 1)
        dense = dense_of(jnp.where(kept, deg + 1, 0))
        two = jnp.any(jnp.stack([x >= 3 for x in look(dense)]), 0)  # a kept neighbour with two kept neighbours
        return counts, kept & ((deg >= 2) | ((deg == 1) & two))

    return body


def _pad_frames(
    omega_row: np.ndarray, om: np.ndarray, dty: np.ndarray, tr: np.ndarray | None, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Pad a call's frames to n: omega goes on by the row's step, dty and transmission keep their last values.

    Only the last call of a row is short. Padded, it has the same shapes as the others, so nothing compiles again;
    the frames added are rendered and then dropped. Not padded if the call would then span more than 180 degrees,
    where peaks could be wrapped (nearest_omega) into the padding.
    """
    if omega_row.size < 2:
        return om, dty, tr
    d = float(np.median(np.diff(omega_row)))
    if abs(d) * n > 180.0:
        return om, dty, tr
    k = n - om.size
    om = np.concatenate([om, om[-1] + d * np.arange(1, k + 1)])
    dty = np.concatenate([dty, np.full(k, dty[-1])])
    tr = None if tr is None else np.concatenate([tr, np.full(k, tr[-1])])
    return om, dty, tr


def write_rendered_rows(
    hout: h5py.File, phases: list, geom: dict, omega: np.ndarray, dty: np.ndarray, det_shape: tuple[int, int], *,
    good: np.ndarray | None = None, rows: range | None = None, cut: float = 1, pixels_in_spot: int = PIXELS_IN_SPOT,
    noise: str = "poisson", seed: int = 0, transmission: np.ndarray | None = None, omega_motor: str = "rot_center", dty_motor: str = "dty",
    log: Callable | None = None, frames_per_call: int | None = None,
    **render_kwargs: Any,  # noqa: ANN401
) -> dict:  # fmt: skip
    """Render dty rows of a scan, every phase summed, and write each as an ImageD11 scan group ("<row + 1>.1").

    Each row is recorded by :func:`record`, row i's counts drawn with the seed (seed, i): the same whichever rows a
    job renders, or how many frames per call.

    Parameters
    ----------
    hout
        Open, writable HDF5 file
    phases
        [(entries, hkls, F2), ...] one per phase, see :func:`anri.fwd.render.render_phases`
    geom, omega, dty, det_shape, cut, pixels_in_spot, noise, seed, transmission, omega_motor, dty_motor
        See :func:`simulate_sparse`
    good
        [n_slow, n_fast] bool, True where a pixel is measured (the detector's mask); a masked pixel records nothing:
        its light, after the point spread, is dropped before the draws, the cut and the group rule. None: every pixel
    rows
        The rows to render (default all)
    log
        Called with a line per row rendered, if given
    frames_per_call
        Render each row this many frames (file order) at a time, e.g. a DCT scan's one long rotation, whose peaks
        would not all fit in memory at once. Each call renders only its own frames; a peak on the edge of two calls
        is rendered by both, each into its own frames, so the parts join without overlap. A short last call is padded
        with frames past the end of the row (then dropped), so that it compiles nothing new. Default: a row at once
    **render_kwargs
        Passed on to :func:`anri.fwd.render.render_row` (window, batch, max_frames, ...)

    Returns
    -------
    stats: dict
        Per row of the scan: "n_peaks" rendered, "n_pixels" written, "captured_min", the smallest share of a peak
        within the scan's omega range that its window holds, and "n_outside", the peaks selected beyond the ends of
        the scan, centred outside its omega range (left out of captured_min). Rows not rendered: 0, 0, 1 and 0. With
        frames_per_call, peaks and peaks outside are counted per call, so a peak on the edge of two calls counts twice,
        and a padded last call also counts the peaks that reach its padding. With splat, "n_outside" and
        "captured_min" are per spot (:func:`anri.fwd.render.render_row`)
    """
    from anri.fwd.render import make_row, render_phases, to_device
    from anri.io.imaged11 import write_scan

    if noise not in NOISE:
        msg = f"noise {noise!r}: one of {NOISE}"
        raise ValueError(msg)
    phases = [to_device(*p) for p in phases]  # once, not on every call of render_phases
    if "spatial" in geom:  # the distortion maps too: on the device once
        import jax.numpy as jnp

        geom = {**geom, "spatial": tuple(jnp.asarray(m) for m in geom["spatial"])}
    good_px = None if good is None else np.asarray(good, bool).ravel()
    n_rows = omega.shape[0]
    stats = {"n_peaks": np.zeros(n_rows, int), "n_pixels": np.zeros(n_rows, int), "captured_min": np.ones(n_rows),
             "n_outside": np.zeros(n_rows, int)}  # fmt: skip
    for i in range(n_rows) if rows is None else rows:
        t0 = time.perf_counter()
        n_frames = omega.shape[1]
        step = n_frames if frames_per_call is None else frames_per_call
        parts = []
        for a in range(0, n_frames, step):
            b = min(a + step, n_frames)
            om, dt = omega[i, a:b], dty[i, a:b]
            tr = None if transmission is None else transmission[i, a:b]
            if b - a < step:  # a short last call: pad it to step frames, so that it does not compile again
                om, dt, tr = _pad_frames(omega[i], om, dt, tr, step)
            row = make_row(om, dt, tr)
            frame, pixel, value, rstats = render_phases(phases, geom, row, det_shape, **render_kwargs)
            real = frame < b - a  # padding frames are dropped (frames are sorted)
            if good_px is not None:  # masked pixels record nothing (theory page, recording: simulated data)
                real &= good_px[pixel]
            frame, pixel, value = frame[real], pixel[real], value[real]
            counts, keep = record(frame, pixel, value, det_shape, cut, pixels_in_spot, noise, (seed, i), a)
            parts.append((frame[keep] + a, pixel[keep], counts[keep]))  # each call's frames recorded as they come
            stats["n_peaks"][i] += rstats["n_peaks"]
            inside = np.asarray(rstats["in_range"]) >= 0.5
            stats["n_outside"][i] += int(np.sum(~inside))
            if inside.any():
                share = (np.asarray(rstats["captured"])[inside] / rstats["in_range"][inside]).min()
                stats["captured_min"][i] = min(stats["captured_min"][i], share)
        frame, pixel, counts = (np.concatenate(x) for x in zip(*parts))  # frames in order: still sorted
        stats["n_pixels"][i] = write_scan(
            hout, f"{i + 1}.1", frame, pixel, counts, omega[i], dty[i], det_shape, omega_motor, dty_motor
        )
        if log is not None:
            log(f"row {i} (dty {float(np.mean(dty[i])):.4g}): {stats['n_peaks'][i]} peaks ({stats['n_outside'][i]} "
                f"outside the omega range), {stats['n_pixels'][i]} pixels recorded, window capture >= "
                f"{stats['captured_min'][i]:.4f} ({time.perf_counter() - t0:.1f} s)")  # fmt: skip
    return stats
