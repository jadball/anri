"""Read and write ImageD11 formats: parameters, TensorMaps, sparse pixel files and DataSet files.

A simulated scanning-3DXRD dataset is a sparse pixels file, a DataSet file and a peaks table. The sparse file has one
group per dty row ("1.1", "2.1", ...), laid out like ImageD11's own segmented files, so ImageD11's
S3DXRD pipeline can read it directly.

ImageD11 itself is only imported by the functions that need it.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

import h5py
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

import anri.geom
from anri.maths import rotation
from anri.maths.utils import float64

if TYPE_CHECKING:
    from ImageD11.sinograms.tensor_map import TensorMap

_GEOMETRY_KEYS = ("y_center", "y_size", "tilt_y", "z_center", "z_size", "tilt_z", "tilt_x", "distance")
_ORIENTATION_KEYS = ("o11", "o12", "o21", "o22")
_CELL_KEYS = ("cell__a", "cell__b", "cell__c", "cell_alpha", "cell_beta", "cell_gamma")
_SPACE_GROUP_KEY = "cell_lattice_[P,A,B,C,I,F,R]"
PIXELS_IN_SPOT = 3  # ImageD11's segmentation default (lima_segmenter): the fewest kept pixels of a recorded group


def dty_scale(dtymotor: str, dty_unit: str | None = None) -> float:
    """Return the micrometres in one unit of a dty motor's readings: ImageD11 keeps a motor's readings as recorded.

    Parameters
    ----------
    dtymotor
        The motor's name (a DataSet's ``dtymotor``): its unit is that of the dty stage of its instrument
        (:func:`anri.geom.instrument.motor_unit`: ``dty`` in µm on NSCOPE, ``diffty`` in mm on TDXRD and ID03)
    dty_unit
        The readings' unit (``"um"``, ``"mm"``, ...), for a motor no instrument names; overrides the instrument's

    Returns
    -------
    float
        Micrometres per reading unit: a reading times this is in anri's units
    """
    unit = dty_unit
    if unit is None:
        unit = anri.geom.instrument.motor_unit(dtymotor)
    return anri.geom.instrument.to_internal(1.0, unit, False)


def detector_from_pars(pars: dict) -> dict:
    """Detector geometry from ImageD11 parameters, for mapping between detector pixels and the lab frame.

    Parameters
    ----------
    pars
        ImageD11 parameters: ``y_center``, ``y_size``, ``tilt_y``, ``z_center``, ``z_size``, ``tilt_z``, ``tilt_x``,
        ``distance`` and ``o11`` ... ``o22``. Other keys are ignored.

    Returns
    -------
    detector: dict
        "det_trans", "beam_cen_shift", "x_distance_shift" from :func:`anri.geom.detector.detector_transforms` (pixels to lab,
        see :func:`anri.geom.detector.det_to_lab`), and "s_step_lab", "f_step_lab", "det_origin_lab" from
        :func:`anri.geom.detector.detector_basis_vectors_lab` (lab to pixels, see :func:`anri.geom.detector.raytrace_to_det`)
    """
    det_trans, beam_cen_shift, x_distance_shift = anri.geom.detector.detector_transforms(
        *(float(pars[k]) for k in _GEOMETRY_KEYS), *(float(pars[k]) for k in _ORIENTATION_KEYS)
    )
    s_step_lab, f_step_lab, det_origin_lab = anri.geom.detector.detector_basis_vectors_lab(
        det_trans, beam_cen_shift, x_distance_shift
    )
    return {
        "det_trans": det_trans,
        "beam_cen_shift": beam_cen_shift,
        "x_distance_shift": x_distance_shift,
        "s_step_lab": s_step_lab,
        "f_step_lab": f_step_lab,
        "det_origin_lab": det_origin_lab,
    }


def gonio_from_pars(pars: dict, inst: dict, omega: str, dty: str) -> tuple[dict, dict]:
    """Return a scan's goniometer from ImageD11 parameters, as offsets of an instrument's stages (:eq:`par-imaged11-chi`).

    ImageD11's wedge and chi tilt its rotation axis; anri's lab puts that axis in the plane of the beam and the
    instrument's axis (:eq:`par-lab`), so chi becomes a turn of the detector about the beam (its tilt_x), and the axis
    a tilt of the instrument's wedge stage (:func:`anri.geom.instrument.axis_offsets`) and a turn of the sample, the
    ``omega`` stage's offset (:func:`anri.io.params.gonio_offsets`). Lengths are read as micrometres.

    Parameters
    ----------
    pars
        ImageD11 parameters (``wedge``, ``chi``, ``omegasign`` and the detector's)
    inst
        The instrument (:func:`anri.geom.instrument.load`): chosen, never read from the files
    omega, dty
        The names of its stages the scan turns and steps

    Returns
    -------
    gonio, pars: dict, dict
        The scan's description for :func:`anri.geom.instrument.gonio_frame` ("instrument", "omega", "dty",
        "offsets"; no dty offset: y0 is the DataSet's), and the parameters with the detector turned (tilt_x) and wedge
        and chi zero, for :func:`geom_from_pars`
    """
    from anri.io import params

    axis = inst["stages"][anri.geom.instrument.index(inst, omega)]["axis"]
    tables = import_pars(pars, "um", "d", axis=axis)
    offs = params.gonio_offsets(tables["gonio"], inst, omega)
    gonio = {"instrument": inst, "omega": omega, "dty": dty, "offsets": {k: v["value"] for k, v in offs.items()}}
    tilt_x = params.detector_pars(tables["detector"]["d"])["tilt_x"]
    return gonio, {**pars, "tilt_x": tilt_x, "wedge": 0.0, "chi": 0.0}


def beam_from_pars(pars: dict, k_in_lab: ArrayLike | None = None) -> dict:
    """Beam from ImageD11 parameters: ``wavelength`` (angstrom), and a direction.

    Parameters
    ----------
    pars
        ImageD11 parameters with ``wavelength``. ImageD11 has no beam direction: its beam is along lab x.
    k_in_lab
        [3] Direction of the incoming beam in the lab frame (default lab x), normalised here. It must not be
        vertical: beam divergence and polarisation are defined across it, see :func:`anri.geom.beam.beam_basis`.

    Returns
    -------
    beam: dict
        "wavelength" and "k_in_lab" [3], the unit vector of the incoming beam
    """
    k = jnp.array([1.0, 0.0, 0.0]) if k_in_lab is None else jnp.asarray(k_in_lab, dtype=float)
    return {"wavelength": float(pars["wavelength"]), "k_in_lab": k / jnp.linalg.norm(k)}


def geom_from_pars(
    pars: dict,
    gonio: dict,
    y0: float,
    sig_wavelength: float,
    sig_ky: float,
    sig_kz: float,
    sig_beam: float,
    voxel_size: float,
    pol_factor: float = 1.0,
    sig_psf: float = 0.0,
    k_in_lab: ArrayLike | None = None,
    width_beam: float = 0.0,
    sig_beam_v: float = 0.0,
    width_beam_v: float = 0.0,
    voxel_3d: bool = False,
    sig_omega: float = 0.0,
    psf_mix: tuple | None = None,
    sensor: tuple | None = None,
) -> dict:
    """Build the geometry dict for :func:`anri.fwd.render.render_row` from ImageD11 parameters.

    Combines :func:`beam_from_pars`, the scan's frame (:func:`anri.geom.instrument.gonio_frame`) and
    :func:`detector_from_pars` with the spreads the renderer needs.

    Parameters
    ----------
    pars
        ImageD11 parameters as :func:`gonio_from_pars` returns them: detector geometry (``y_center`` ... ``o22``) and
        ``wavelength``; ``wedge`` and ``chi`` zero (they are in ``gonio``), or refused
    gonio
        The scan's goniometer, from :func:`gonio_from_pars`
    y0
        dty at which the rotation axis is in the beam: the dty stage's offset is ``-y0``
    sig_wavelength, sig_ky, sig_kz
        Standard deviations of the wavelength (angstrom) and of the beam divergence (radians)
    sig_beam, width_beam
        The beam's profile across it, horizontally: a flat top of ``width_beam`` (default 0: a Gaussian) blurred by a
        Gaussian of standard deviation ``sig_beam`` (same units as dty; must be > 0), see
        :func:`anri.geom.beam.beam_weight`. A pencil beam is narrow, a box or horizontal line beam wider than the sample.
    voxel_size
        Side length of the voxels (same units as dty)
    pol_factor
        Degree of horizontal polarisation, see :func:`anri.diffract.factors.polarisation`
    sig_psf
        Standard deviation of the detector point spread, in pixels. Spots much narrower than a pixel have
        intensity-weighted centroids snapped towards pixel centres (by up to ~0.3 px at 0.1 px wide); a real
        detector's point spread prevents that.
    k_in_lab
        [3] Direction of the incoming beam (default lab x), see :func:`beam_from_pars`
    sig_beam_v, width_beam_v
        The beam's profile across it, vertically, as for ``sig_beam`` and ``width_beam``. Only used for cubes: for
        columns (2D maps) the whole vertical profile crosses the voxel.
    voxel_3d
        Whether the voxels are cubes (a 3D map) rather than columns (a 2D map, e.g. a TensorMap layer)
    sig_omega
        Extra standard deviation of every peak in omega, in degrees (default 0): a simple stand-in for mosaicity,
        and a way to smooth the loss at the start of a refinement.
    psf_mix
        ((fraction, sd), ...): a detector point spread that is a mixture of Gaussians (pixels; fractions sum to 1),
        in place of ``sig_psf``. E.g. ((0.68, 0.29), (0.32, 1.28)): a photon-counting CdTe detector at 43.6 keV
    sensor
        (attenuation coefficient, thickness) of a thick sensor, in the lab's length units (1 / um, um), e.g.
        (1 / 111, 750) for 750 um of CdTe at 43.6 keV: each spot is smeared outward by where its photons stop
    """
    if float(pars.get("wedge", 0.0)) != 0.0 or float(pars.get("chi", 0.0)) != 0.0:
        msg = "wedge and chi go in the goniometer: read the parameters through gonio_from_pars"
        raise ValueError(msg)
    if sig_beam <= 0 or (voxel_3d and sig_beam_v <= 0):
        msg = "the beam's Gaussian widths must be > 0 (a small one gives a sharp-edged flat top)"
        raise ValueError(msg)
    return {
        **beam_from_pars(pars, k_in_lab),
        "y0": y0,
        "frame": anri.geom.instrument.gonio_frame(gonio, y0),
        **detector_from_pars(pars),
        "sig_wavelength": sig_wavelength,
        "sig_ky": sig_ky,
        "sig_kz": sig_kz,
        "sig_beam": sig_beam,
        "width_beam": width_beam,
        "sig_beam_v": sig_beam_v,
        "width_beam_v": width_beam_v,
        "voxel_3d": voxel_3d,
        "voxel_size": voxel_size,
        "pol_factor": pol_factor,
        "sig_psf": sig_psf,
        "sig_omega": sig_omega,
        **({} if psf_mix is None else {"psf_mix": tuple(tuple(map(float, c)) for c in psf_mix)}),
        **({} if sensor is None else {"sensor": tuple(map(float, sensor))}),
    }


def write_par(path: str, pars: dict) -> None:
    """Write ImageD11 parameters as a ``.par`` file of ``key value`` lines."""
    with open(path, "w") as f:
        f.writelines(f"{key} {value}\n" for key, value in pars.items())


def read_par(path: str) -> dict:
    """Read an ImageD11 ``.par`` file of ``key value`` lines (numbers as floats, other values as strings).

    ImageD11 names no unit for its lengths (``distance``, ``y_size``, ``z_size``, ``t_x`` ...); anri takes them as
    micrometres, its unit (:ref:`theory_conventions`), as ID11's files give them.

    Parameters
    ----------
    path
        The file

    Returns
    -------
    dict
        Parameters
    """
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    out[parts[0]] = parts[1]
    return out


def import_pars(pars: dict, length_unit: str, detector: str, axis: tuple = (0.0, 0.0, 1.0),
                wavelength_unit: str = "angstrom") -> dict:  # fmt: skip
    r"""Convert ImageD11's parameters to anri's tables (:eq:`par-imaged11`, :eq:`par-imaged11-chi`).

    ImageD11's chi is turned away about the beam, into the detector's tilt_x and the axis's tilt towards the beam,
    then the whole geometry is turned about the beam to bring ImageD11's z onto the instrument's axis (:eq:`par-roll`).
    The grain position (``t_x``, ``t_y``, ``t_z``), the fit's settings and the cell are left out.

    Parameters
    ----------
    pars
        From :func:`read_par`
    length_unit
        The unit of the file's lengths (``"um"``, ``"mm"`` ...): never worked out from their sizes
    detector
        The name of the detector table to make
    axis
        [3] The instrument's rotation axis with every stage at zero, across the beam (:math:`\hat{n}_0` of
        :eq:`par-lab`); one more than 90 degrees from ImageD11's z is refused
    wavelength_unit
        The unit of the file's wavelength: that of the cells it is used with

    Returns
    -------
    dict
        Tables ``beam`` (wavelength), ``gonio`` (``axis``: its ``direction`` in anri's lab and the ``sample_turn``
        about it, the :math:`\phi` of :eq:`par-roll-stack`) and ``detector`` ({detector: its table})
    """
    from anri.io import params

    if float(pars.get("omegasign", 1.0)) != 1.0:
        msg = "omegasign other than 1 is refused: say the motor's sense in the instrument file instead"
        raise ValueError(msg)
    n0 = np.asarray(axis, np.float64).reshape(3)
    if abs(n0[0]) > 1e-12 or abs(np.linalg.norm(n0) - 1.0) > 1e-12:
        msg = f"the instrument's axis {n0.tolist()} must be a unit vector across the beam"
        raise ValueError(msg)
    gamma = math.atan2(-n0[1], n0[2])
    if abs(gamma) > math.pi / 2 + 1e-12:
        msg = f"the instrument's axis {n0.tolist()} points the opposite way from ImageD11's z"
        raise ValueError(msg)
    w, c = math.radians(-float(pars.get("wedge", 0.0))), math.radians(float(pars.get("chi", 0.0)))
    n = (math.sin(w) * math.cos(c), -math.sin(c), math.cos(w) * math.cos(c))
    r = math.hypot(n[1], n[2])
    alpha, w2 = math.atan2(n[1], n[2]), math.atan2(n[0], r)
    with float64():  # par-roll-stack's M = R_y(w')^T Q R_y(w) R_x(c), a turn about z
        deg = [math.degrees(x) for x in (-w2, alpha, w, c)]
        turn = np.asarray(rotation.rot_y(deg[0]) @ rotation.rot_x(deg[1]) @ rotation.rot_y(deg[2]) @ rotation.rot_x(deg[3]))
    scale = float(params.value_in({"value": 1.0, "unit": length_unit}, "um"))
    det = {k: float(pars[k]) for k in (*_GEOMETRY_KEYS, *_ORIENTATION_KEYS)}
    for k in ("distance", "y_size", "z_size"):
        det[k] *= scale
    det["tilt_x"] += alpha + gamma
    return {
        "beam": {"wavelength": params.quantity(float(pars["wavelength"]), wavelength_unit, "imported")},
        "gonio": {"axis": {"direction": params.quantity([n[0], -r * math.sin(gamma), r * math.cos(gamma)], "1",
                                                        "imported"),
                           "sample_turn": params.quantity(math.degrees(math.atan2(turn[1, 0], turn[0, 0])), "deg",
                                                          "imported")}},
        "detector": {detector: params.detector_table(det, None, "imported")},
    }  # fmt: skip


def axis_wedge(direction: ArrayLike, tol: float = 1e-12) -> float:
    """Return ImageD11's wedge (degrees, chi 0) of a rotation axis in anri's lab (:eq:`par-imaged11-chi`).

    The axis must lie in the plane of the beam and z, pointing up (its y within ``tol`` of its length); another is
    refused: ImageD11's wedge cannot hold it.
    """
    d = [float(v) for v in np.asarray(direction, np.float64).reshape(3)]
    if abs(d[1]) > tol * math.hypot(*d) or d[2] <= 0:
        msg = f"the axis {d} is not in the plane of the beam and z, pointing up: ImageD11's wedge cannot hold it"
        raise ValueError(msg)
    return -math.degrees(math.atan2(d[0], d[2]))


def export_pars(tables: dict, detector: str, length_unit: str, wavelength_unit: str = "angstrom") -> dict:
    """Convert anri's tables to ImageD11's parameters for one detector (the inverse of :func:`import_pars`, chi 0).

    ImageD11 knows one detector: write one file per detector. The axis must lie in the plane of the beam and z
    (ImageD11's wedge); another is refused.

    Parameters
    ----------
    tables
        With ``beam``, ``gonio.axis.direction`` (default z) and ``detector``
    detector
        The detector table to write
    length_unit, wavelength_unit
        The units to write the lengths and the wavelength in

    Returns
    -------
    dict
        ImageD11's parameters, for :func:`write_par`
    """
    from anri.io import params

    pars = params.detector_pars(tables["detector"][detector])
    scale = float(params.value_in({"value": 1.0, "unit": length_unit}, "um"))
    for k in ("distance", "y_size", "z_size"):
        pars[k] /= scale
    d = tables.get("gonio", {}).get("axis", {}).get("direction", {"value": [0.0, 0.0, 1.0]})["value"]
    pars |= {"wedge": axis_wedge(d), "chi": 0.0, "t_x": 0.0, "t_y": 0.0, "t_z": 0.0,
             "omegasign": 1.0, "wavelength": params.wavelength(tables["beam"]["wavelength"], wavelength_unit)}  # fmt: skip
    return pars


def import_files(parfile: str, length_unit: str, detector: str, instrument: str, omega: str, dty: str,
                 dataset: str | None = None, centre_offset: float | None = None,
                 wavelength_unit: str = "angstrom") -> dict:  # fmt: skip
    """Convert ImageD11's files to an anri parameter file's tables (``python -m anri.io import``).

    The geometry by :func:`import_pars` (its wedge and chi as the instrument's offsets, :func:`anri.io.params.gonio_offsets`),
    the phases a ``pars.json`` names as ``[phases]`` (their ``.par`` files), and, given a DataSet, its detector's
    shape, distortion files and mask, and its y0 as the ``dty`` stage's offset.

    Parameters
    ----------
    parfile
        ``pars.json`` or a ``.par``
    length_unit
        The unit of the file's lengths: never worked out from their sizes
    detector
        The name of the detector table to make
    instrument, omega, dty
        The instrument (a key of :data:`anri.geom.instrument.INSTRUMENTS` or a path) and the stages the scan turns
        and steps
    dataset
        An ImageD11 DataSet (``_dataset.h5``), or None
    centre_offset
        For a DataSet whose distortion is a corner file (``detectorh5``): where an undistorted pixel's corners centre,
        less the pixel, in pixels (0 for ID11's files, 0.5 for pyFAI's; :eq:`par-spatial`); never worked out
    wavelength_unit
        The unit of the file's wavelength

    Returns
    -------
    dict
        Tables ``gonio`` (instrument, roles, offsets), ``beam``, ``detector`` and, from a ``pars.json``, ``phases``;
        paths absolute
    """
    from anri.geom import instrument as instrument_mod
    from anri.io import params
    from anri.io import phases as io_phases

    inst = instrument_mod.load(instrument)
    axis = inst["stages"][instrument_mod.index(inst, omega)]["axis"]
    t = import_pars(read_geometry(parfile), length_unit, detector, axis=axis, wavelength_unit=wavelength_unit)
    offsets = params.gonio_offsets(t["gonio"], inst, omega)
    name = instrument if instrument in instrument_mod.INSTRUMENTS else os.path.abspath(instrument)
    tables: dict = {"gonio": {"instrument": name, "omega": omega, "dty": dty, "offsets": offsets}, "beam": t["beam"],
                    "detector": t["detector"]}  # fmt: skip
    if parfile.endswith(".json"):
        table = io_phases.from_pars(parfile)
        if table:
            tables["phases"] = table
    if dataset is None:
        return tables
    ds = read_dataset(dataset)
    det = tables["detector"][detector]
    if ds["sparsefile"] and os.path.exists(ds["sparsefile"]):
        with h5py.File(ds["sparsefile"], "r") as h:
            a = h[next(iter(h.keys()))].attrs
            if "shape0" in a and "shape1" in a:
                det = {"shape": [int(a["shape0"]), int(a["shape1"])], **det}
    if ds["detectorh5"]:
        if centre_offset is None:
            msg = (f"{dataset} names a corner file {ds['detectorh5']}: give centre_offset, where its undistorted "
                   "pixels' corners centre (0 for ID11's files, 0.5 for pyFAI's): never worked out from the file")  # fmt: skip
            raise ValueError(msg)
        det["spatial"] = {"kind": "nexus", "file": ds["detectorh5"], "centre_offset": float(centre_offset)}
    elif ds["e2dxfile"] and ds["e2dyfile"]:
        det["spatial"] = {"kind": "edf", "file": [ds["e2dxfile"], ds["e2dyfile"]]}
    elif ds["splinefile"]:
        det["spatial"] = {"kind": "spline", "file": ds["splinefile"]}
    if ds["maskfile"]:
        det["mask"] = ds["maskfile"]
    if ds["masterfile"] and ds["scans"] and ds["detector"] and os.path.exists(ds["masterfile"]):
        from anri.io import bliss

        for k, v in bliss.thresholds(ds["masterfile"], ds["scans"][0], ds["detector"]).items():
            if v is not None:  # the detector's counting thresholds, as Lima recorded them
                det[k] = params.quantity(v, "keV", "imported")
    tables["detector"][detector] = det
    if ds["y0"] is not None:  # in micrometres (read_dataset): the dty stage's offset is -y0
        offsets[dty] = params.quantity(-float(ds["y0"]), "um", "imported")
    return params.check_files(tables)  # the distortion files and mask by content


def export_file(path: str, folder: str, length_unit: str, detector: str | None = None,
                wavelength_unit: str = "angstrom") -> str:  # fmt: skip
    """Write ImageD11's files from an anri parameter file (``python -m anri.io export``): ``pars.json`` and its ``.par``.

    The detector and beam by :func:`export_pars`, with the wedge of the ``omega`` stage's axis at the file's offsets
    (:func:`axis_wedge`; chi 0), and one ``.par`` per phase of ``[phases]`` at its lattice. ImageD11 has no place for
    y0 (the DataSet's), nor for a turn of the sample about the axis (an offset on ``omega``): they are left out.

    Parameters
    ----------
    path
        The parameter file
    folder
        Where to write (:func:`write_pars`)
    length_unit, wavelength_unit
        The units to write the lengths and the wavelength in
    detector
        The detector to write (None: the only one)

    Returns
    -------
    str
        The ``pars.json`` written
    """
    from anri.geom import instrument as instrument_mod
    from anri.io import params
    from anri.io import phases as io_phases

    tables = params.load(path)["tables"]
    name, _ = params.detector(tables, detector)
    g = tables.get("gonio") or {}
    if g.get("offsets") and "instrument" not in g:
        msg = f"{path} gives offsets but no instrument: [gonio] instrument, omega and dty"
        raise KeyError(msg)
    if "instrument" in g:
        gonio = params.scan_gonio(tables, instrument_mod.load(g["instrument"]), g["omega"], g.get("dty"))
        with float64():
            direction = np.asarray(instrument_mod.gonio_frame(gonio)["R_L"], np.float64)[:, 2]
        tables = {**tables, "gonio": {"axis": {"direction": params.quantity(direction, "1")}}}
    pars = export_pars(tables, name, length_unit, wavelength_unit)
    loaded = io_phases.load(tables["phases"]) if tables.get("phases") else {}
    cells = {k: cell_from_lattice(v["lattice"], v["space_group"]) for k, v in loaded.items()}
    return write_pars(folder, pars, cells)


def lattice_from_cell(cell: dict) -> tuple[np.ndarray, int]:
    """Return the lattice parameters [a, b, c, alpha, beta, gamma] and the space-group number of an ImageD11 phase.

    Parameters
    ----------
    cell
        The phase's parameters, e.g. from :func:`read_pars_json`. Its ``cell_lattice_[P,A,B,C,I,F,R]`` must be a
        space-group number, not a centring letter.
    """
    sg = cell[_SPACE_GROUP_KEY]
    if isinstance(sg, str):
        msg = f"{_SPACE_GROUP_KEY} = {sg} is a centring letter; a space-group number is needed"
        raise ValueError(msg)  # noqa: TRY004 (a wrong value in a file, not a wrong argument type)
    return np.array([float(cell[k]) for k in _CELL_KEYS]), int(sg)


def cell_from_lattice(lattice: ArrayLike, space_group: int) -> dict:
    """Return an ImageD11 phase's parameters from lattice parameters [a, b, c, alpha, beta, gamma] and a space group."""
    return {**{k: float(v) for k, v in zip(_CELL_KEYS, np.ravel(lattice))}, _SPACE_GROUP_KEY: int(space_group)}


def read_dataset(dsfile: str, remap: dict | None = None, dty_unit: str | None = None) -> dict:
    """Read the scan layout of an ImageD11 DataSet file, without ImageD11, its dty in micrometres.

    ImageD11 keeps dty in the motor's unit (mm for TDXRD's diffty). Here it is converted to micrometres, anri's unit,
    by :func:`dty_scale`: from the instrument of the DataSet's ``dtymotor``, or ``dty_unit``.

    Parameters
    ----------
    dsfile
        ``<sample>_<dset>_dataset.h5``
    remap
        ``{old prefix: new prefix}`` for the paths the DataSet records, e.g. when the data were moved or are mounted
        elsewhere on this machine
    dty_unit
        The unit of the DataSet's dty, for a dty motor no instrument names (:func:`dty_scale`)

    Returns
    -------
    dict
        "y0" (None if absent), "ybincens", "ybinedges", "obinedges", "dtymotor", "omegamotor", "parfile",
        "sparsefile", "pksfile" (the peaks table, "" if absent), "masterfile", the detector distortion files "e2dxfile", "e2dyfile", "detectorh5" and
        "splinefile", and the segmenter's detector mask "maskfile" (made absolute: a relative path is relative to the DataSet's folder; "" if absent), "detector"; "dty" and "omega" [scans, frames] (None if absent): each frame's motor positions as ImageD11 has binned
        them, the sinogram's rows; and "scans" (None if absent): each row's sparse group, or slice of one
        ("1.1::[0:1440]"). y0, "ybincens", "ybinedges" and "dty" are in micrometres; "dty_scale" is the micrometres per
        unit of the motor's readings, for readings taken from the files later (:func:`read_frame_dty`,
        :func:`stream_sparse`).
    """
    with h5py.File(dsfile, "r") as h:
        attrs = dict(h.attrs)
        out = {k: h[k][()] for k in ("ybincens", "ybinedges", "obinedges")}
        out["dty"] = h["dty"][()] if "dty" in h else None
        out["omega"] = h["omega"][()] if "omega" in h else None
        out["scans"] = (
            [x.decode() if isinstance(x, bytes) else str(x) for x in h["scans"][()]] if "scans" in h else None
        )
        seg = dict(h["lima_segmenter"].attrs) if "lima_segmenter" in h else {}
    if "maskfile" not in attrs and "maskfile" in seg:  # the segmenter's detector mask
        attrs["maskfile"] = seg["maskfile"]

    def absolute(key: str) -> str:
        path = str(attrs.get(key, ""))
        if path == "None":  # ImageD11 may save an unset path as "None"
            return ""
        if path and not os.path.isabs(path):
            path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(dsfile)), path))
        for old, new in (remap or {}).items():
            if path.startswith(old):
                path = os.path.expanduser(new) + path[len(old) :]
        return path

    out.update(
        parfile=absolute("parfile"),
        sparsefile=absolute("sparsefile"),
        pksfile=absolute("pksfile"),
        masterfile=absolute("masterfile"),
        e2dxfile=absolute("e2dxfile"),
        e2dyfile=absolute("e2dyfile"),
        detectorh5=absolute("detectorh5"),
        splinefile=absolute("splinefile"),
        maskfile=absolute("maskfile"),
        detector=str(attrs.get("detector", "")),
        y0=float(attrs["y0"]) if "y0" in attrs else None,
        dtymotor=str(attrs["dtymotor"]),
        omegamotor=str(attrs["omegamotor"]),
    )
    scale = dty_scale(out["dtymotor"], dty_unit)
    for k in ("ybincens", "ybinedges", "dty"):
        if out[k] is not None:
            out[k] = np.asarray(out[k], float) * scale
    out["y0"] = None if out["y0"] is None else out["y0"] * scale
    out["dty_scale"] = scale
    return out


def read_mask(path: str) -> np.ndarray:
    """Read a detector mask as ImageD11's segmenter uses it: any image fabio reads, non-zero for a masked pixel.

    Parameters
    ----------
    path
        The mask file (e.g. a DataSet's "maskfile", :func:`read_dataset`)

    Returns
    -------
    np.ndarray
        [n_slow, n_fast] bool, True where the pixel is measured
    """
    import fabio

    return np.asarray(fabio.open(path).data) == 0


def read_pars_json(parfile: str, phase: str | None = None) -> tuple[dict, str, dict]:
    """Read the geometry and one phase from an ImageD11 ``pars.json``.

    A file it names is looked up relative to ``pars.json``, or, if missing there (e.g. an absolute path from another
    machine), by its name beside ``pars.json``.

    Parameters
    ----------
    parfile
        ``pars.json``
    phase
        Phase name; may be omitted if there is only one

    Returns
    -------
    geometry: dict
        Detector and beam parameters
    phase: str
        The phase's name
    cell: dict
        The phase's parameters (``cell__a`` ... ``cell_lattice_[P,A,B,C,I,F,R]``)
    """
    import json

    with open(parfile) as f:
        pj = json.load(f)
    pdir = os.path.dirname(os.path.abspath(parfile))

    def path(name: str) -> str:
        p = os.path.join(pdir, name)
        return p if os.path.exists(p) else os.path.join(pdir, os.path.basename(name))

    phases = pj["phases"]
    if phase is None:
        if len(phases) != 1:
            msg = f"several phases in {parfile}: {list(phases)}; choose one"
            raise ValueError(msg)
        phase = str(next(iter(phases)))
    return read_par(path(pj["geometry"]["file"])), phase, read_par(path(phases[phase]["file"]))


def read_geometry(parfile: str) -> dict:
    """Read the detector and beam geometry from an ImageD11 ``.par`` file or ``pars.json`` (any number of phases)."""
    if not parfile.endswith(".json"):
        return read_par(parfile)
    import json

    with open(parfile) as f:
        name = json.load(f)["geometry"]["file"]
    pdir = os.path.dirname(os.path.abspath(parfile))
    path = os.path.join(pdir, name)
    return read_par(path if os.path.exists(path) else os.path.join(pdir, os.path.basename(name)))


def read_monitor(sparsefile: str, groups: list, name: str, masterfile: str | None = None) -> dict:
    """Read a counter (e.g. "fpico6") for each scan group, frame by frame, as ImageD11's ``DataSet.get_monitor``.

    It is read from the sparse file's ``<group>/measurement``, or, if absent there, from the raw master file's
    scan of the same name: a sparse group holds the frames of that scan, in order. Values are cut to the group's
    number of frames.

    Parameters
    ----------
    sparsefile
        ImageD11 sparse pixels file
    groups
        Scan groups, e.g. "1.1"
    name
        Counter name
    masterfile
        The raw data's master file (``read_dataset(...)["masterfile"]``), for counters the sparse file lacks

    Returns
    -------
    dict
        ``{group: [n_frames] array}``
    """
    out = {}
    with h5py.File(sparsefile, "r") as h:
        n_frames = {g: len(h[f"{g}/nnz"]) for g in groups}
        missing = [g for g in groups if name not in h[f"{g}/measurement"]]
        out.update({g: np.asarray(h[f"{g}/measurement/{name}"][()], float) for g in groups if g not in missing})
    if missing:
        if not masterfile or not os.path.exists(masterfile):
            msg = (
                f"{name} is not in {sparsefile} for scans {missing[:3]}, and no master file was found ({masterfile!r})"
            )
            raise KeyError(msg)
        with h5py.File(masterfile, "r") as h:
            for g in missing:
                out[g] = np.asarray(h[f"{g}/measurement/{name}"][()], float)
    for g in groups:
        if len(out[g]) < n_frames[g]:
            msg = f"{name} has {len(out[g])} values for scan {g}, which has {n_frames[g]} frames"
            raise ValueError(msg)
        out[g] = out[g][: n_frames[g]]
    return out


def read_omega_ranges(ds: dict, tol: float = 1e-3, delay: float | None = None) -> np.ndarray | None:
    """Read each frame's omega range, where the scans record it: [scans, frames, 2] (start, stop) in degrees.

    A fly scan records, per frame, the omega at its start (``<omega motor>_trig``) and how far omega moved while it
    was exposed (``<omega motor>_delta``, negative where omega turned back, as on an interlaced scan's second pass) in
    the master file's ``<scan>/measurement``. A frame recorded omega over that range only (theory page, peak shape:
    ps-frame-range), not the whole step between frame centres. A shutter that opens and closes ``delay`` seconds after
    the detector's gate moves each range on in the direction of motion by ``delay`` times the frame's speed, its sweep
    over the detector's exposure time (``<scan>/instrument/<detector>/acq_parameters/acq_expo_time``) (ps-shutter).

    Parameters
    ----------
    ds
        :func:`read_dataset`'s dict: its "masterfile", "scans", "omegamotor" and "omega"
    tol
        Largest difference allowed between a range's middle and the DataSet's omega for the frame, as a share of the
        frame's range
    delay
        The shutter's delay after the gate, s (the parameter file's ``[detector.<name>] shutter_delay``); None or 0:
        the light reaches the sample while the gate is open

    Returns
    -------
    np.ndarray or None
        [scans, frames, 2], NaN past a scan's last frame; None where the master file is missing or any scan lacks
        either channel (then the frames are taken to tile the scan, ps-edges)
    """
    if ds["scans"] is None or ds["omega"] is None or not ds["masterfile"] or not os.path.exists(ds["masterfile"]):
        return None
    motor = ds["omegamotor"]
    omega = np.asarray(ds["omega"], float)
    out = np.full(omega.shape + (2,), np.nan)
    moved = np.zeros(omega.shape)  # each range's shift by the shutter: the record's middles are checked
    with h5py.File(ds["masterfile"], "r") as h:
        for i, sc in enumerate(ds["scans"]):
            name, _, rest = str(sc).partition("::[")
            meas = h.get(f"{name}/measurement")
            if meas is None or f"{motor}_trig" not in meas or f"{motor}_delta" not in meas:
                return None
            a, b = (int(x) if x else None for x in rest.rstrip("]").split(":")) if rest else (0, None)
            start = np.asarray(meas[f"{motor}_trig"][a:b], float)
            delta = np.asarray(meas[f"{motor}_delta"][a:b], float)
            n = min(len(start), omega.shape[1])
            shift = 0.0
            if delay:
                det = ds.get("detector") or ""
                expo = h.get(f"{name}/instrument/{det}/acq_parameters/acq_expo_time")
                if expo is None:
                    msg = (f"{ds['masterfile']}: scan {sc} has no {det!r} acq_expo_time: a shutter's delay "
                           f"({delay} s) needs the frame's speed")  # fmt: skip
                    raise ValueError(msg)
                shift = delay * delta[:n] / float(expo[()])  # ps-shutter
            moved[i, :n] = shift
            out[i, :n, 0], out[i, :n, 1] = start[:n] + shift, start[:n] + delta[:n] + shift
    mid, width = out.mean(2), np.abs(out[..., 1] - out[..., 0])
    have = np.isfinite(mid) & np.isfinite(omega)
    bad = have & (np.abs(mid - moved - omega) > tol * width)
    if np.any(bad):
        i, j = (int(x[0]) for x in np.nonzero(bad))
        msg = (f"{ds['masterfile']}: {motor}_trig and {motor}_delta put frame {j} of scan {ds['scans'][i]} at "
               f"{mid[i, j] - moved[i, j]:.6g} deg, the DataSet at {omega[i, j]:.6g}: not the same frames")
        raise ValueError(msg)
    return out


_PYFAI_ENTRY = "entry_0000/pyFAI"  # where ImageD11 reads a detector file
# the detectors ImageD11 knows in a pyFAI detector file, by a part of the DataSet's "detector": these choose a group
# where the entry holds several
_PYFAI_DETECTORS = {"pilatus": "Pilatus_CdTe_2M", "p3": "Pilatus_CdTe_2M", "eiger": "Eiger2_CdTe_4M"}


def _detectorh5_group(path: str, detector: str) -> str:
    """Return the detector's group in a pyFAI file, in ImageD11's entry: the one with pixel corners, else the one named."""
    with h5py.File(path, "r") as h:
        top = h.get(_PYFAI_ENTRY)
        groups = top.values() if isinstance(top, h5py.Group) else []
        found = [g.name.rsplit("/", 1)[1] for g in groups if isinstance(g, h5py.Group) and "pixel_corners" in g]
    if len(found) > 1:
        det = detector.lower()
        found = [v for k, v in _PYFAI_DETECTORS.items() if k in det and v in found][:1] or found
    if len(found) != 1:
        msg = f"{path}: expected one group with pixel_corners in {_PYFAI_ENTRY} for detector {detector!r}, found {found}"
        raise ValueError(msg)
    return f"{_PYFAI_ENTRY}/{found[0]}"


def read_spatial(ds: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """Read a DataSet's detector distortion maps, as ImageD11 corrects its peaks with them (:eq:`par-spatial`).

    ImageD11's order: a pyFAI detector file ("detectorh5"), else EDF maps ("e2dxfile", "e2dyfile"), else a Fit2D
    spline ("splinefile"), each read by :func:`anri.io.spatial.read`. A detector file is read in ImageD11's entry,
    ``entry_0000/pyFAI``, from its one group with pixel corners, whatever its name (pyFAI's ``Detector`` for the
    Frelon); ImageD11 knows only its Eiger's and Pilatus's names, which choose among several groups. ImageD11 reads every corner file with its pixel
    centres at the integers (``centre_offset`` 0: ID11's files; half a pixel large for a file in pyFAI's convention,
    with which a centre fitted in ImageD11 is consistent), so this does too, without the cross-check. A spline is
    read as Fit2D and pyFAI read it, at the pixels' centres, not half a pixel off as ImageD11 does. A pixel at (row,
    col) is at (row + dy[row, col], col + dx[row, col]), in pixels: dx along the fast axis, dy along the slow.

    Parameters
    ----------
    ds
        From :func:`read_dataset`

    Returns
    -------
    tuple or None
        (dx, dy) [n_slow, n_fast] float32, or None if the DataSet names no correction
    """
    from anri.io import spatial

    if ds.get("detectorh5"):
        table = {"kind": "nexus", "file": ds["detectorh5"], "centre_offset": 0.0,
                 "group": _detectorh5_group(ds["detectorh5"], str(ds.get("detector", "")))}  # fmt: skip
        return spatial.read(table, check=False)
    if ds.get("e2dxfile") and ds.get("e2dyfile"):
        return spatial.read({"kind": "edf", "file": [ds["e2dxfile"], ds["e2dyfile"]]})
    if ds.get("splinefile"):
        return spatial.read({"kind": "spline", "file": ds["splinefile"]})
    return None


def read_peaks(pks_file: str, omega: np.ndarray, dty: np.ndarray, spatial: tuple | None = None) -> dict:
    """Read ImageD11's 2D peaks and merge them into one peak per 4D label and dty row.

    ImageD11's ``properties`` step labels the sparse pixels of each frame into 2D peaks, stores their moments
    (pixels, intensity, intensity-weighted row and column, frame), and joins 2D peaks that overlap in neighbouring
    frames and dty rows under one 4D label. Merging a label's 2D peaks within each row averages over the energy band
    (each frame of a rocking peak diffracts a different part of it) and keeps each row's scattering origin, where the
    beam crosses the grain at that dty.

    Parameters
    ----------
    pks_file
        ImageD11 peaks table (``<sample>_<dataset>_peaks_table.h5``, group ``pks2d``)
    omega, dty
        [rows, frames] motor positions of each frame, as the DataSet stores them (:func:`anri.io.imaged11.read_dataset`)
    spatial
        (dx, dy) distortion maps from :func:`anri.io.imaged11.read_spatial`, or None. Each 2D peak's centroid is
        moved by the distortion of its nearest pixel before merging, as ImageD11 corrects peaks.

    Returns
    -------
    dict
        Per merged peak: "sc", "fc" (corrected slow and fast centroids, pixels), "omega", "dty" (intensity-weighted
        over the merged 2D peaks), "row" (dty row), "intensity", "npix" (pixels) and "n2d" (2D peaks merged)
    """
    with h5py.File(pks_file, "r") as h:
        glabel = h["pks2d/glabel"][()]
        s1, sI, srI, scI, frm = h["pks2d/pk_props"][()]
    sI = sI.astype(float)
    s, f = srI / sI, scI / sI
    if spatial is not None:
        dx, dy = spatial
        i = np.clip(np.round(s).astype(int), 0, dx.shape[0] - 1)
        j = np.clip(np.round(f).astype(int), 0, dx.shape[1] - 1)
        s, f = s + dy[i, j], f + dx[i, j]
    row = frm // omega.shape[1]
    key, inv = np.unique(glabel.astype(np.int64) * omega.shape[0] + row, return_inverse=True)
    n = len(key)
    w = np.bincount(inv, sI, n)

    def mean(v: np.ndarray) -> np.ndarray:
        return np.bincount(inv, sI * v, n) / w

    return {
        "sc": mean(s),
        "fc": mean(f),
        "omega": mean(omega.ravel()[frm]),
        "dty": mean(dty.ravel()[frm]),
        "row": key % omega.shape[0],
        "intensity": w,
        "npix": np.bincount(inv, s1, n),
        "n2d": np.bincount(inv, None, n),
    }


def _scan_slices(scans: list) -> dict:
    """``{group: [(scan index, first frame, last frame + 1 or None), ...]}`` from DataSet scan names.

    A name is a sparse group ("1.1": all its frames) or a slice of one ("1.1::[0:1440]").
    """
    out: dict = {}
    for i, sc in enumerate(scans):
        name, _, rest = str(sc).partition("::[")
        a, b = (int(x) for x in rest.rstrip("]").split(":")) if rest else (0, None)
        out.setdefault(name, []).append((i, a, b))
    return out


def _frame_positions(
    gr: h5py.Group, name: str, motor: str, values: np.ndarray | list | None, slices: dict, path: str, scale: float = 1.0
) -> np.ndarray:
    """[n_frames] positions of one motor for sparse group gr: the DataSet's, where it covers the frame, else the group's.

    ``values`` holds the DataSet's positions [scans, frames] (e.g. its ``dty`` or ``omega``) and ``slices`` which of
    its scans hold which frames of which group (:func:`_scan_slices`). Frames of a group the DataSet slices but does not
    cover get NaN. The group's own readings are multiplied by ``scale`` (to anri's units: the DataSet's already are).
    """
    n = len(gr["nnz"])
    if name in slices and values is not None:
        out = np.full(n, np.nan)
        for i, a, b in slices[name]:
            b = n if b is None else min(b, n)
            v = np.asarray(values[i], float)[: b - a]
            out[a : a + len(v)] = v
        return out
    if motor in gr["measurement"]:
        return np.broadcast_to(np.asarray(gr[f"measurement/{motor}"][()], float) * scale, (n,)).copy()
    msg = f"{path}:{name} has no {motor}, and the DataSet has no positions for it; pass the DataSet's and its scans"
    raise KeyError(msg)


def read_sparse_frames(sparsefile: str, scan: str, frames: range | None = None) -> dict:
    """Read the sparse pixels of frames of one DataSet scan: a sparse group ("1.1") or a slice of one ("1.1::[0:1440]").

    Parameters
    ----------
    sparsefile
        ImageD11 sparse pixels file
    scan
        The scan's name, as the DataSet's ``scans``
    frames
        Frames of the scan (default all), numbered from the scan's first

    Returns
    -------
    dict
        "frame" (within the scan), "row", "col" and "intensity" of every pixel, and "shape" (n_slow, n_fast)
    """
    name, _, rest = scan.partition("::[")
    first = int(rest.rstrip("]").split(":")[0]) if rest else 0
    with h5py.File(sparsefile, "r") as h:
        g = h[name]
        nnz = g["nnz"][()]
        end = len(nnz) if not rest or not rest.rstrip("]").split(":")[1] else int(rest.rstrip("]").split(":")[1])
        frames = range(end - first) if frames is None else frames
        a, b = first + frames.start, min(first + frames.stop, end)
        starts = np.concatenate([[0], np.cumsum(nnz, dtype=np.int64)])
        s0, s1 = int(starts[a]), int(starts[b])
        return {"frame": np.repeat(np.arange(a, b) - first, nnz[a:b]), "row": g["row"][s0:s1], "col": g["col"][s0:s1],
                "intensity": g["intensity"][s0:s1], "shape": (int(g.attrs["shape0"]), int(g.attrs["shape1"]))}  # fmt: skip


def read_raw_frames(masterfile: str, scan: str, frames: range, detector: str = "eiger") -> np.ndarray:
    """Read raw detector frames of one DataSet scan from the experiment's master file, summed.

    Parameters
    ----------
    masterfile
        The raw data's master file (the DataSet's ``masterfile``)
    scan
        The scan's name, as the DataSet's ``scans`` ("1.1" or "1.1::[0:1440]")
    frames
        Frames of the scan, numbered from the scan's first
    detector
        The detector's name in the scan's ``measurement`` group

    Returns
    -------
    np.ndarray
        [n_slow, n_fast] float64, the frames summed; pixels at the integer type's largest value (dead pixels, module
        gaps) count as 0
    """
    name, _, rest = scan.partition("::[")
    first = int(rest.rstrip("]").split(":")[0]) if rest else 0
    with h5py.File(masterfile, "r") as h:
        d = h[f"{name}/measurement/{detector}"]
        x = d[first + frames.start : first + frames.stop]
    if np.issubdtype(x.dtype, np.integer):  # dead pixels and module gaps hold the type's largest value
        x = np.where(x == np.iinfo(x.dtype).max, 0, x)
    return x.astype(np.float64).sum(0)


def read_raw_windows(masterfile: str, scan: str, first: np.ndarray, rows: np.ndarray, cols: np.ndarray,
                     window: tuple, detector: str = "eiger", order: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Read windows of raw frames around spots: each frame read once, with every window it holds.

    Parameters
    ----------
    masterfile, scan, detector
        As :func:`read_raw_frames`
    first, rows, cols
        [n] each window's first frame (of the scan, numbered from its first), first slow and first fast pixel
    window
        (n_frames, n_slow, n_fast)
    order
        [n_frames] optional: the scan's frame (numbered from its first) at each position of ``first``'s numbering,
        e.g. :func:`anri.fwd.render.make_row`'s "order", where windows are numbered in omega order and the scan did
        not record omega increasing (an interlaced scan). Default: the scan's own order

    Returns
    -------
    np.ndarray
        [n, n_frames, n_slow, n_fast] float64 values as stored (counts, or ADU: an integrating detector's, which may be
        negative once its dark is subtracted); NaN outside the detector or the scan, where a pixel holds an integer
        type's largest value (dead pixels, module gaps), and where a float value is not finite
    """
    F, S, W = window
    name, _, rest = scan.partition("::[")
    offset = int(rest.rstrip("]").split(":")[0]) if rest else 0
    out = np.full((len(first), F, S, W), np.nan)
    need: dict = {}
    for k, f0 in enumerate(np.asarray(first, int)):
        for j in range(F):
            need.setdefault(int(f0) + j, []).append((k, j))
    with h5py.File(masterfile, "r") as h:
        d = h[f"{name}/measurement/{detector}"]
        n_frames, ny, nx = d.shape
        bad = np.iinfo(d.dtype).max if np.issubdtype(d.dtype, np.integer) else None
        for fr in sorted(need):
            if order is not None and not 0 <= fr < len(order):
                continue
            src = fr if order is None else int(order[fr])
            if not 0 <= offset + src < n_frames:
                continue
            img = d[offset + src]
            for k, j in need[fr]:
                r0, c0 = int(rows[k]), int(cols[k])
                rs, cs = slice(max(r0, 0), min(r0 + S, ny)), slice(max(c0, 0), min(c0 + W, nx))
                part = img[rs, cs].astype(np.float64)
                if bad is not None:
                    part = np.where(img[rs, cs] == bad, np.nan, part)
                part[~np.isfinite(part)] = np.nan
                out[k, j, rs.start - r0 : rs.stop - r0, cs.start - c0 : cs.stop - c0] = part
    return out


def reduce_raw_frames(
    masterfile: str, group: str, first: int, stop: int, tables: list, detector: str = "eiger", block: int = 32,
    saturation: float | None = None, count_max: bool = False,
) -> tuple:  # fmt: skip
    """Read raw frames of one scan and sum each into fixed bins of pixels: the raw histogram's one pass over the data.

    Each table is a dict: "pos" (flat pixel indices, int64), "idx" (each one's bin, int32), "n" (number of bins),
    "per_frame" (True: one row per frame; False: summed over the frames read) and "value": "counts" (the counts),
    "counts_unsaturated" (the counts, 0 where a pixel is at the saturation level) or "saturated" (1 where it is).
    Decompressing the frames is the cost (bitshuffle in ID11's files), so this runs in worker processes, a block
    of frames at a time.

    Parameters
    ----------
    masterfile
        The raw data's master file (the DataSet's ``masterfile``)
    group
        The scan's group ("1.1")
    first, stop
        Frames read, numbered in the group
    tables
        As above
    detector
        The detector's name in the scan's ``measurement`` group
    block
        Frames decompressed at a time
    saturation
        Counts at which a pixel is saturated (default: the integer type's largest value)
    count_max
        Also count, per pixel, the frames at the integer type's largest value (to find dead pixels)

    Returns
    -------
    tuple
        One array per table ([n_frames, n] or [n]), float32 (float64 when summed over frames), and with
        ``count_max`` the [n_slow * n_fast] count of frames at the largest value last
    """
    import hdf5plugin  # noqa: F401  (registers the bitshuffle filter of ID11's Eiger files)

    out = [np.zeros((stop - first, t["n"]) if t["per_frame"] else t["n"], np.float32 if t["per_frame"] else float)
           for t in tables]  # fmt: skip
    at_max = None
    with h5py.File(masterfile, "r") as h:
        d = h[f"{group}/measurement/{detector}"]
        top = np.iinfo(d.dtype).max if np.issubdtype(d.dtype, np.integer) else np.inf
        sat = top if saturation is None else saturation
        for f0 in range(first, stop, block):
            x = d[f0 : min(f0 + block, stop)]
            b = len(x)
            flat = x.reshape(b, -1)
            if count_max:
                m = (flat == top).sum(0)
                at_max = m if at_max is None else at_max + m
            for t, o in zip(tables, out):
                v = flat[:, t["pos"]]
                if t["value"] == "saturated":
                    w = (v >= sat).astype(np.float32)
                elif t["value"] == "counts_unsaturated":
                    w = np.where(v >= sat, 0, v).astype(np.float32)
                else:
                    w = v.astype(np.float32)
                if t["per_frame"]:
                    idx = (t["idx"][None, :] + t["n"] * np.arange(b)[:, None]).ravel()
                    o[f0 - first : f0 - first + b] = np.bincount(idx, w.ravel(), b * t["n"]).reshape(b, t["n"])
                else:
                    o += np.bincount(np.broadcast_to(t["idx"], w.shape).ravel(), w.ravel(), t["n"])
    return (*out, at_max) if count_max else tuple(out)


def read_frame_dty(ds: dict, sparsefile: str | None = None) -> np.ndarray:
    """Each frame's dty: the DataSet's (corrected) dty of its row, plus the motion of dty within the row.

    ImageD11 gives every frame of a row one dty (e.g. the mean over a rotation of a fly or helical scan, where dty
    moves while omega turns). The raw readings in the sparse file move within the row; a straight line fitted to
    them over the row's frames (time) gives that motion, smooth below the encoder's resolution. Whatever the DataSet
    corrects per row (an offset, or the mean) is kept. Where the sparse file has no reading per frame, the motion is 0.

    Parameters
    ----------
    ds
        From :func:`read_dataset`: "dty", "scans", "dtymotor", "dty_scale" and "sparsefile"
    sparsefile
        The sparse pixels file (default: the DataSet's)

    Returns
    -------
    np.ndarray
        [scans, frames] dty, as the DataSet's ``dty``
    """
    dty = np.asarray(ds["dty"], float)
    out = dty.copy()
    slices = _scan_slices(ds["scans"])
    with h5py.File(sparsefile or ds["sparsefile"], "r") as h:
        for name, parts in slices.items():
            meas = h[name].get("measurement")
            if meas is None or ds["dtymotor"] not in meas or np.ndim(meas[ds["dtymotor"]]) == 0:
                continue
            raw = np.asarray(meas[ds["dtymotor"]][()], float) * ds["dty_scale"]  # in micrometres
            for i, a, b in parts:
                n = dty.shape[1]
                r = raw[a : (len(raw) if b is None else b)][:n]
                if len(r) < 2:
                    continue
                t = np.arange(len(r), dtype=float)
                slope = np.polyfit(t, r, 1)[0]
                out[i, : len(r)] = dty[i, : len(r)] + slope * (t - t.mean())
    return out


def stream_sparse(
    sparsefile: str,
    ybinedges: ArrayLike,
    omega_motor: str,
    dty_motor: str,
    chunk: int,
    groups: list | None = None,
    gridstep: int = 1,
    dataset_dty: np.ndarray | None = None,
    scans: list | None = None,
    monitor: str | None = None,
    monitor_ref: float | None = None,
    masterfile: str | None = None,
    dataset_omega: np.ndarray | None = None,
    spatial: tuple | None = None,
    saturation: float | None = None,
    dty_factor: float | None = None,
    monitor_values: dict | None = None,
) -> Iterator[tuple]:
    """Read sparse pixels a chunk at a time, with each frame's dty row.

    A frame's omega and dty are the DataSet's, where the DataSet has the frame (``dataset_omega``, ``dataset_dty``:
    ImageD11 has binned the scan into rotations by then, e.g. replacing the dty of a fly scan by its mean over each
    rotation), else the sparse group's own readings of ``omega_motor`` and ``dty_motor``. Its row is the bin of
    ``ybinedges`` holding its dty, divided by ``gridstep`` (rows summed in groups); frames outside the bins, or that
    the DataSet slices out, get row -1. With a monitor, intensities are normalised to the flux as
    ImageD11's ``DataSet.set_monitor`` does: multiplied by ``monitor_ref / monitor`` frame by frame, so beam decay
    within a rotation and between the dty rows' scans does not show in the data.

    Parameters
    ----------
    sparsefile
        ImageD11 sparse pixels file, one group per scan
    ybinedges
        [n_rows + 1] dty bin edges, in micrometres (:func:`read_dataset`'s)
    omega_motor, dty_motor
        Motor names in each group's ``measurement``. The dty readings are converted to micrometres by ``dty_factor``
    chunk
        Pixels per chunk at most
    groups
        Groups to read (default: all)
    gridstep
        Rows summed in groups of this
    dataset_dty, scans
        [scans, frames] dty (micrometres) and scan names from the DataSet (:func:`read_dataset`). A DataSet scan is a sparse group
        ("1.1") or a slice of one ("1.1::[0:1440]": a fly scan split into its rotations)
    monitor
        Name of a counter in each group's ``measurement``, e.g. "fpico6"; None (default) for no normalisation.
        Frames where it is not positive are dropped.
    monitor_ref
        Reference value; default the counter's mean over the groups read
    masterfile
        Where to find the monitor if the sparse file lacks it, see :func:`read_monitor`
    dataset_omega
        [scans, frames] omega from the DataSet, as ``dataset_dty``
    spatial
        (dx, dy) [n_slow, n_fast] detector distortion maps (:func:`read_spatial`): each pixel is yielded at
        (row + dy[row, col], col + dx[row, col]), as ImageD11 corrects its peaks. None: the raw pixel positions
    saturation
        Detector counts at which a pixel saturated (e.g. 65535): each chunk then also holds whether each pixel's
        raw value reached it, before any normalisation. None (default): 5-tuples, no flag
    dty_factor
        Micrometres per unit of the dty readings: the DataSet's "dty_scale" (:func:`read_dataset`); default
        :func:`dty_scale` of ``dty_motor``
    monitor_values
        ``{group: [n_frames]}`` values used in place of the counter's readings (with ``monitor`` and
        ``monitor_ref``), e.g. each frame's scan mean (:func:`anri.index.data.frame_flux`, :eq:`raw-monitor-scan`);
        default the counter's readings (:func:`read_monitor`)

    Yields
    ------
    tuple
        (slow, fast, omega, row, value), and with ``saturation`` also ``saturated`` (bool): NumPy arrays of at most
        ``chunk`` pixels
    """
    ybinedges = np.asarray(ybinedges)
    dscale = dty_scale(dty_motor) if dty_factor is None else dty_factor
    if groups is None:
        with h5py.File(sparsefile, "r") as h:
            groups = list(h.keys())
    mons = {}
    if monitor is not None:
        mons = monitor_values if monitor_values is not None else read_monitor(sparsefile, groups, monitor, masterfile)
    if monitor is not None and monitor_ref is None:
        monitor_ref = float(np.mean(np.concatenate(list(mons.values()))))
    slices = _scan_slices(scans) if scans is not None else {}
    with h5py.File(sparsefile, "r") as h:
        for name in groups:
            gr = h[name]
            nnz = gr["nnz"][()]
            om_f = _frame_positions(gr, name, omega_motor, dataset_omega, slices, sparsefile)
            dty_f = _frame_positions(gr, name, dty_motor, dataset_dty, slices, sparsefile, dscale)
            ok = np.isfinite(om_f) & np.isfinite(dty_f)
            k_f = np.where(ok, anri.geom.scan.dty_to_row(dty_f, ybinedges, gridstep), -1).astype(np.int32)
            om_f = np.where(ok, om_f, 0.0).astype(np.float32)
            scale = np.ones(len(nnz), np.float32)
            if monitor is not None:
                mon = mons[name]
                scale = np.where(mon > 0, monitor_ref / np.where(mon > 0, mon, 1.0), 0.0).astype(np.float32)
                k_f = np.where(mon > 0, k_f, -1).astype(np.int32)
            frame = np.repeat(np.arange(len(nnz), dtype=np.int32), nnz)  # each pixel's frame
            n = len(frame)
            for s0 in range(0, n, chunk):
                m = min(chunk, n - s0)
                fr = frame[s0 : s0 + m]
                slow, fast = gr["row"][s0 : s0 + m], gr["col"][s0 : s0 + m]
                if spatial is not None:  # where the pixel really is: its distortion-corrected position
                    slow, fast = slow + spatial[1][slow, fast], fast + spatial[0][slow, fast]
                raw = gr["intensity"][s0 : s0 + m]
                item = (slow.astype(np.float32), fast.astype(np.float32), om_f[fr], k_f[fr],
                        raw.astype(np.float32) * scale[fr])  # fmt: skip
                yield item if saturation is None else (*item, raw >= saturation)


def prefetch(chunks: Iterable, depth: int = 2) -> Iterator:
    """Read ahead: produce the items of an iterable in a background thread, up to ``depth`` ahead of the consumer.

    With :func:`stream_sparse`, the next chunk is read and decompressed while the current one is processed, so the
    disk and the GPU (or CPU) work at the same time instead of in turn. An error in the reader is raised in the
    consumer.

    Parameters
    ----------
    chunks
        Any iterable
    depth
        Items read ahead at most

    Yields
    ------
    object
        The items of chunks, in order
    """
    import queue
    import threading

    q: queue.Queue = queue.Queue(maxsize=depth)
    done = object()
    stop = threading.Event()

    def reader() -> None:
        try:
            for item in chunks:
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
            q.put(done)
        except BaseException as e:  # noqa: BLE001  (handed to the consumer)
            q.put(e)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()


def tensormap_from_recon(
    maps: dict, lattice_parameters: ArrayLike, spacegroup: int, phase_name: str, step: float, layered: bool = False
) -> TensorMap:
    """Build a single-phase ImageD11 TensorMap from maps in reconstruction order, one layer or several.

    Parameters
    ----------
    maps
        ``{name: [n, n, ...] array}`` in reconstruction order (e.g. on the grid of :func:`anri.geom.scan.recon_to_step`),
        including "UBI" [n, n, 3, 3] (NaN outside the sample) and "phase_ids" [n, n] (0 inside, -1 outside); with
        ``layered``, ``[nz, n, n, ...]``: nz such layers, from the lowest z up
    lattice_parameters
        a, b, c, alpha, beta, gamma
    spacegroup
        Space group number
    phase_name
        Name of the phase
    step
        Voxel size (cubes)
    layered
        Whether the maps have a leading layer axis

    Returns
    -------
    TensorMap
        ``ImageD11.sinograms.tensor_map.TensorMap`` with shape (1, n, n), or (nz, n, n) with ``layered``: layer k at
        z = (k - (nz - 1) / 2) x step (:func:`entries_from_tensormap`)
    """
    from ImageD11.sinograms.tensor_map import TensorMap
    from ImageD11.unitcell import unitcell

    def to_map(v: np.ndarray) -> np.ndarray:
        if not layered:
            return TensorMap.recon_order_to_map_order(np.asarray(v))
        return np.concatenate([TensorMap.recon_order_to_map_order(np.asarray(layer)) for layer in v])

    tmap = TensorMap(maps={k: to_map(v) for k, v in maps.items()}, steps=[step] * 3)
    tmap.phases = {0: unitcell(list(np.asarray(lattice_parameters, float)), int(spacegroup), name=phase_name)}
    return tmap


def entries_from_tensormap(tmap: TensorMap, phase_id: int = 0, z_layer: int = 0) -> dict:
    """Map entries for one phase of one layer of an ImageD11 TensorMap, at sample-frame positions.

    Layer k of nz is at sample height z = (k - (nz - 1) / 2) x the map's z step: the layers are centred on the origin,
    as :func:`tensormap_from_recon` writes them (z = 0 for a 2D map).

    Uses ImageD11's map -> reconstruction -> sample conventions (:func:`anri.geom.scan.recon_to_sample`), so a
    simulation from this map lines up with what ImageD11 reconstructs. Density comes from an optional "density" map (e.g. for pores),
    and is 1 where the map has none. An optional "sig_rot" map (radians) gives each entry an intrinsic orientation
    spread, see :func:`anri.fwd.render.render_row`.

    Parameters
    ----------
    tmap
        ``ImageD11.sinograms.tensor_map.TensorMap`` with square voxels in the slice
    phase_id
        Which phase to take, from ``tmap.phase_ids``
    z_layer
        Which z layer to take

    Returns
    -------
    entries: dict
        "ubi" [N, 3, 3], "pos" [N, 3] and "density" [N]; "sig_rot" [N] and "grain_labels" [N] (the map's grain labels; not a grain map's
        ``labels`` volume, :func:`anri.fwd.render.grain_entries`) if the map has them
    """
    from ImageD11.sinograms.tensor_map import TensorMap

    from anri.maths.utils import float64

    nz, ny, nx = tmap.shape
    ystep = float(tmap.steps[1])
    z = (z_layer - (nz - 1) / 2) * float(tmap.steps[0])
    if not np.isclose(ystep, tmap.steps[2]):
        msg = "voxels must be square in the slice"
        raise ValueError(msg)
    phase = TensorMap.map_order_to_recon_order(tmap.phase_ids, z_layer)  # (nx, ny)
    ubi = TensorMap.map_order_to_recon_order(tmap.UBI, z_layer)
    ri, rj = np.nonzero(phase == phase_id)
    with float64():  # positions set the parallax: keep them exact
        sx, sy = (np.asarray(v) for v in anri.geom.scan.recon_to_sample(ri, rj, (nx, ny), ystep))
    if "density" in tmap.maps:
        density = TensorMap.map_order_to_recon_order(tmap["density"], z_layer)[ri, rj].astype(float)
    else:
        density = np.ones(ri.size)
    out = {
        "ubi": ubi[ri, rj],
        "pos": np.stack([sx, sy, np.full_like(sx, z)], 1).astype(float),
        "density": density,
    }
    if "sig_rot" in tmap.maps:
        out["sig_rot"] = TensorMap.map_order_to_recon_order(tmap["sig_rot"], z_layer)[ri, rj].astype(float)
    if "labels" in tmap.maps:
        out["grain_labels"] = TensorMap.map_order_to_recon_order(tmap["labels"], z_layer)[ri, rj].astype(np.int64)
    return out


def motor_grid(omega_range: tuple[float, float], ostep: float, dty_range: tuple[float, float], ystep: float) -> tuple:
    """Regular (dty row, frame) grid of motor positions for a phantom scan.

    Frames are centred on ``omega_range[0] + (i + 0.5) * ostep``. dty rows run from ``dty_range[0]`` to
    ``dty_range[1]`` inclusive, in steps of ``ystep``.

    Returns
    -------
    omega, dty: np.ndarray
        [n_rows, n_frames] each
    """
    n_frames = round((omega_range[1] - omega_range[0]) / ostep)
    n_rows = round((dty_range[1] - dty_range[0]) / ystep) + 1
    omega = omega_range[0] + (np.arange(n_frames) + 0.5) * ostep
    dty = dty_range[0] + np.arange(n_rows) * ystep
    return np.broadcast_to(omega, (n_rows, n_frames)).copy(), np.repeat(dty[:, None], n_frames, 1)


def pixel_groups(frame: np.ndarray, row: np.ndarray, col: np.ndarray, det_shape: tuple[int, int]) -> np.ndarray:
    """Label sparse pixels by their 8-connected group within their frame, as ImageD11's segmenter groups them.

    Two pixels of one frame are neighbours when their rows and columns each differ by at most 1 (ImageD11's
    ``cImageD11.sparse_connectedpixels`` joins a pixel to the one before it in its row and to the three above it).

    Parameters
    ----------
    frame, row, col
        [n] sparse pixels, each (frame, row, col) once, in any order
    det_shape
        (n_slow, n_fast)

    Returns
    -------
    np.ndarray
        [n] the group of each pixel, numbered from 0
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ns, nf = det_shape
    f, r, c = (np.asarray(x, np.int64) for x in (frame, row, col))
    n = f.size
    if n == 0:
        return np.zeros(0, np.int64)
    key = (f * ns + r) * nf + c
    o = np.argsort(key, kind="stable")  # stable: linear time when the pixels are sorted already
    ks = key[o]
    src, dst = [], []
    for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):  # each neighbour pair once
        q = key + dr * nf + dc
        at = np.minimum(np.searchsorted(ks, q), n - 1)
        hit = (ks[at] == q) & (r + dr < ns) & (c + dc >= 0) & (c + dc < nf)  # not into another row or frame
        src.append(np.flatnonzero(hit))
        dst.append(o[at[hit]])
    src, dst = np.concatenate(src), np.concatenate(dst)
    _, lab = connected_components(coo_matrix((np.ones(src.size), (src, dst)), shape=(n, n)), directed=False)
    return lab


def segment(
    frame: np.ndarray, pixel: np.ndarray, counts: np.ndarray, det_shape: tuple[int, int], cut: float = 1,
    pixels_in_spot: int = PIXELS_IN_SPOT,
) -> np.ndarray:  # fmt: skip
    """Return which sparse pixels ImageD11's segmentation records: counts above the cut, in groups of enough pixels.

    A pixel is kept when its count is strictly above ``cut``; a kept pixel is recorded when its 8-connected group of
    kept pixels in its frame (:func:`pixel_groups`) has at least ``pixels_in_spot`` pixels, as
    ``ImageD11.sinograms.lima_segmenter`` (``select``, then ``clean``) does. Its per-frame cap ``howmany`` and a
    background file are not applied. See the theory page "What the detector records" (rec-recorded).

    Parameters
    ----------
    frame, pixel, counts
        [n] sparse pixels: frame index, pixel = slow * n_fast + fast, and photon count; each (frame, pixel) once.
        Pixels not given have no counts
    det_shape
        (n_slow, n_fast)
    cut
        Keep counts strictly above this (ImageD11's ``cut``; 1 for the Eiger)
    pixels_in_spot
        The fewest kept pixels of a group that is recorded (ImageD11's ``pixels_in_spot``, default 3); 1 or less:
        every kept pixel

    Returns
    -------
    np.ndarray
        [n] bool, the pixels recorded
    """
    keep = np.asarray(counts) > cut
    if pixels_in_spot > 1 and keep.any():
        i = np.flatnonzero(keep)
        r, c = np.divmod(np.asarray(pixel, np.int64)[i], det_shape[1])
        lab = pixel_groups(np.asarray(frame)[i], r, c, det_shape)
        keep[i] = np.bincount(lab)[lab] >= pixels_in_spot
    return keep


def neighbourhoods(frame: np.ndarray, pixel: np.ndarray, values: np.ndarray, det_shape: tuple[int, int],
                   reach: int = 2) -> np.ndarray:  # fmt: skip
    """Return each sparse cell's value and those of the cells around it in its frame, as [n, 2 reach + 1, 2 reach + 1].

    Cells not given, and positions off the detector, are 0. ``[:, reach, reach]`` is the cell itself.

    Parameters
    ----------
    frame, pixel, values
        [n] sparse cells: frame index, pixel = slow * n_fast + fast, and a value; each (frame, pixel) once
    det_shape
        (n_slow, n_fast)
    reach
        Chebyshev distance gathered (2: the 5 x 5 window on which a cell's recorded value depends for
        ``pixels_in_spot`` <= 3, rec-reach)
    """
    ns, nf = det_shape
    key = np.asarray(frame, np.int64) * (ns * nf) + np.asarray(pixel, np.int64)
    order = np.argsort(key, kind="stable")
    ks, vs = key[order], np.asarray(values)[order]
    r, c = np.divmod(np.asarray(pixel, np.int64), nf)
    n, w = key.size, 2 * reach + 1
    out = np.zeros((n, w, w), dtype=vs.dtype if n else np.float64)
    for i, ds in enumerate(range(-reach, reach + 1)):
        for j, df in enumerate(range(-reach, reach + 1)):
            on = (r + ds >= 0) & (r + ds < ns) & (c + df >= 0) & (c + df < nf)
            k = key + ds * nf + df
            at = np.minimum(np.searchsorted(ks, k), max(n - 1, 0))
            hit = on & (ks[at] == k) if n else on
            out[:, i, j] = np.where(hit, vs[at], 0)
    return out


def _p_at_least(j: int, lam: jnp.ndarray) -> jnp.ndarray:
    """P(n >= j) for n ~ Poisson(lam), integer j (1 for j <= 0)."""
    from jax.scipy.special import gammainc

    return jnp.ones_like(lam) if j <= 0 else gammainc(float(j), lam)


_N8 = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
# rec-p12's index sets on the 5 x 5 window about p = (2, 2): for each neighbour q, N(p) u N(q) less p and q
_PAIR_RING = [
    (q, sorted(({(2 + a, 2 + b) for a, b in _N8} | {(2 + q[0] + a, 2 + q[1] + b) for a, b in _N8})
               - {(2, 2), (2 + q[0], 2 + q[1])}))
    for q in _N8
]  # fmt: skip


def recorded_moments(light: ArrayLike, cut: float = 1, pixels_in_spot: int = PIXELS_IN_SPOT) -> tuple:
    """Return the mean and variance of a cell's recorded value, given the expected light around it (rec-expected).

    The segmentation's cut and group rule (:func:`segment`) on independent Poisson counts: the cell is kept with
    P(n > cut), recorded if its group of kept pixels has at least ``pixels_in_spot``, and then gives its whole count.
    Exact for ``pixels_in_spot`` <= 3 (rec-trunc, rec-p12); differentiable in the light. See the theory page "What the
    detector records".

    Parameters
    ----------
    light
        [..., 5, 5] expected photons of the cell (at [..., 2, 2]) and of the cells around it in its frame, 0 off the
        detector (:func:`neighbourhoods` gathers them from sparse cells); raw counts, before any monitor
        normalisation
    cut
        Counts strictly above this are kept (integer counts: n > cut means n >= floor(cut) + 1)
    pixels_in_spot
        The fewest kept pixels of a recorded group; at most 3

    Returns
    -------
    tuple
        (mean, variance) of the recorded value r_p, [...] each
    """
    if pixels_in_spot > 3:
        raise ValueError("recorded_moments is exact for pixels_in_spot <= 3 (rec-p12); larger groups need rec-animal")
    lam = jnp.asarray(light)
    k = int(np.floor(cut)) + 1  # kept: n >= k
    a = _p_at_least(k, lam)  # [..., 5, 5]
    lp = lam[..., 2, 2]
    e = lp * _p_at_least(k - 1, lp)
    e2 = lp**2 * _p_at_least(k - 2, lp) + e
    w = jnp.ones_like(lp)
    if pixels_in_spot >= 2:
        na = 1 - a
        p1 = jnp.prod(jnp.stack([na[..., 2 + i, 2 + j] for i, j in _N8], -1), -1)
        w = w - p1
        if pixels_in_spot == 3:
            p2 = sum(a[..., 2 + q[0], 2 + q[1]] * jnp.prod(jnp.stack([na[..., i, j] for i, j in ring], -1), -1)
                     for q, ring in _PAIR_RING)  # fmt: skip
            w = w - p2
    return e * w, e2 * w - (e * w) ** 2


def write_scan(
    hout: h5py.File,
    scan: str,
    frame: np.ndarray,
    pixel: np.ndarray,
    counts: np.ndarray,
    omega: np.ndarray,
    dty: np.ndarray,
    det_shape: tuple[int, int],
    omega_motor: str = "rot_center",
    dty_motor: str = "dty",
    dty_unit: str | None = None,
) -> int:
    """Write one dty row of recorded pixels as an ImageD11 scan group.

    The pixels are written as given: the recorded counts (integers), e.g. those :func:`segment` keeps. Pixels must be
    sorted by (frame, pixel), as :func:`anri.fwd.render.render_row` returns them.

    Parameters
    ----------
    hout
        Open, writable HDF5 file
    scan
        Group name, e.g. "1.1"
    frame, pixel, counts
        Sparse pixels: frame index within the row, pixel = slow * n_fast + fast, and photon count
    omega, dty
        [n_frames] motor positions of the row: omega in degrees, dty in micrometres
    det_shape
        (n_slow, n_fast)
    omega_motor, dty_motor
        Motor names, which must match the DataSet's ``omegamotor`` and ``dtymotor``. dty is written in its motor's
        unit (:func:`dty_scale`), as ImageD11 keeps it
    dty_unit
        That unit, for a dty motor no instrument names

    Returns
    -------
    n_pixels: int
        Number of pixels written
    """
    counts = np.asarray(counts)
    if np.any(counts != np.round(counts)) or np.any(counts < 0):
        msg = "ImageD11 sparse files hold photon counts: write non-negative integers, not expected values"
        raise ValueError(msg)
    frame, pixel = np.asarray(frame), np.asarray(pixel)
    n_frames = len(omega)
    opts = {"chunks": (10000,), "maxshape": (None,), "compression": "lzf", "shuffle": True}
    g = hout.create_group(scan)
    g.attrs["itype"] = "uint32"
    g.attrs["nframes"] = n_frames
    g.attrs["shape0"] = det_shape[0]
    g.attrs["shape1"] = det_shape[1]
    g.create_dataset("nnz", data=np.bincount(frame, minlength=n_frames).astype(np.uint32))
    g.create_dataset("row", data=(pixel // det_shape[1]).astype(np.uint16), **opts)
    g.create_dataset("col", data=(pixel % det_shape[1]).astype(np.uint16), **opts)
    g.create_dataset("intensity", data=counts.astype(np.uint32), **opts)
    g.create_dataset(f"measurement/{omega_motor}", data=np.asarray(omega, dtype=float))
    dty = np.asarray(dty, dtype=float) / dty_scale(dty_motor, dty_unit)  # in the motor's unit
    g.create_dataset(f"measurement/{dty_motor}", data=dty)
    g.create_dataset(f"instrument/positioners/{dty_motor}", data=dty)
    return int(counts.size)


def write_dataset(
    sparse_path: str,
    analysisroot: str,
    sample: str,
    dset: str,
    y0: float,
    parfile: str | None = None,
    e2dxfile: str | None = None,
    e2dyfile: str | None = None,
    maskfile: str | None = None,
    omega_motor: str = "rot_center",
    dty_motor: str = "dty",
    dty_unit: str | None = None,
) -> str:
    """Write an ImageD11 DataSet file for a sparse pixels file, ready for the S3DXRD pipeline.

    The DataSet uses ImageD11's standard layout: it is saved as
    ``<analysisroot>/<sample>/<sample>_<dset>/<sample>_<dset>_dataset.h5``, and the peaks table,
    columnfiles and grains that the pipeline writes later go in the same folder.

    Parameters
    ----------
    sparse_path
        Sparse pixels file, e.g. from :func:`anri.simulate.stages.simulate_sparse`. It can live anywhere.
    analysisroot, sample, dset
        Where the DataSet goes, and its name
    y0
        dty at which the rotation axis is in the beam, in micrometres (written in the dty motor's unit)
    parfile
        Parameter file for the pipeline, e.g. the ``pars.json`` from :func:`write_pars`
    e2dxfile, e2dyfile
        Spatial distortion files, e.g. from :func:`write_zero_distortion`. ImageD11 needs a spatial
        correction to give the 2D peaks their corrected ``sc`` and ``fc`` columns.
    maskfile
        The detector's mask (non-zero: masked, :func:`read_mask`), as the segmenter's
    omega_motor, dty_motor
        Motor names used in the sparse file
    dty_unit
        The dty motor's unit, for a motor no instrument names (:func:`dty_scale`)

    Returns
    -------
    dsfile: str
        Path of the DataSet file
    """
    from ImageD11.sinograms.dataset import DataSet

    ds = DataSet(
        analysisroot=os.path.abspath(analysisroot), sample=sample, dset=dset, omegamotor=omega_motor, dtymotor=dty_motor
    )
    ds.import_from_sparse(os.path.abspath(sparse_path))
    # these attributes are not declared on DataSet, so set them with setattr
    for name, path in (("parfile", parfile), ("e2dxfile", e2dxfile), ("e2dyfile", e2dyfile)):
        if path is not None:
            setattr(ds, name, os.path.abspath(path))
    dsfile = ds.dsfile_default
    os.makedirs(os.path.dirname(dsfile), exist_ok=True)
    ds.save(dsfile)
    # older ImageD11 releases don't save y0 themselves
    with h5py.File(dsfile, "a") as f:
        f.attrs["y0"] = y0 / dty_scale(dty_motor, dty_unit)
        if maskfile is not None:  # written here: not every ImageD11 release saves it
            f.attrs["maskfile"] = os.path.abspath(maskfile)
    return dsfile


def write_peaks_table(dsfile: str, nproc: int | None = None, algorithm: str = "lmlabel", wtmax: int = 70000) -> str:
    """Label the sparse pixels into ImageD11's peaks table: the last step of a simulation.

    After this, the S3DXRD pipeline can start at indexing (e.g. ``tomo_1_index``); the DataSet
    makes the 2D and 4D peaks from the peaks table on demand.

    This runs ``ImageD11.sinograms.properties.main``, which uses a multiprocessing pool. Scripts
    that call it must do so under ``if __name__ == "__main__":``.

    Parameters
    ----------
    dsfile
        DataSet file, e.g. from :func:`write_dataset`
    nproc
        Number of worker processes. ``None`` lets ImageD11 use every available core.
    algorithm, wtmax
        Labelling options for ImageD11, as in its ``0_segment_and_label`` notebook

    Returns
    -------
    pksfile: str
        Path of the peaks table
    """
    import ImageD11.sinograms.properties
    from ImageD11.sinograms.dataset import load

    options = {"algorithm": algorithm, "wtmax": wtmax, "save_overlaps": False, "nproc": nproc}
    ImageD11.sinograms.properties.main(dsfile, options=options)
    return load(dsfile).pksfile


def write_pars(folder: str, geometry: dict, phases: dict, source: str | None = None) -> str:
    """Write ImageD11 parameter files: ``geometry.par``, one ``<phase>.par`` per phase, and ``pars.json``.

    Parameters
    ----------
    folder
        Where to write them
    geometry
        Detector and beam parameters, as in an ImageD11 ``.par`` file. ImageD11 needs ``t_x``, ``t_y``, ``t_z`` and
        ``omegasign`` to compute peak geometry (e.g. ``DataSet.update_colfile_pars``): those missing are written as
        0, 0, 0 and 1 (the only ``omegasign`` anri supports).
    phases
        ``{phase_name: {"cell__a": ..., ..., "cell_lattice_[P,A,B,C,I,F,R]": ...}}``
    source
        The stage file these parameters come from (e.g. a calibration), recorded in ``pars.json`` with its id as
        ``"anri_source"`` (:func:`read_pars_source`), so that a stage that reads them can name it as its source.
        ImageD11 reads only the ``geometry`` and ``phases`` entries

    Returns
    -------
    path: str
        Path of ``pars.json``, which ``ImageD11.unitcell.Phases`` (and ``DataSet.phases``) read
    """
    import json

    os.makedirs(folder, exist_ok=True)
    geometry = {"t_x": 0.0, "t_y": 0.0, "t_z": 0.0, "omegasign": 1.0, **geometry}
    write_par(os.path.join(folder, "geometry.par"), geometry)
    for name, cell in phases.items():
        write_par(os.path.join(folder, f"{name}.par"), cell)
    schema: dict = {"geometry": {"file": "geometry.par"}, "phases": {name: {"file": f"{name}.par"} for name in phases}}
    if source is not None:
        from anri.io.provenance import read_provenance

        schema["anri_source"] = {"file": os.path.abspath(source), "id": read_provenance(source)["id"]}
    path = os.path.join(folder, "pars.json")
    with open(path, "w") as f:
        json.dump(schema, f, indent=2)
    return path


def read_pars_source(parfile: str) -> dict | None:
    """Return the stage file a ``pars.json`` was written from, as {"file", "id"} (:func:`write_pars`), or None."""
    import json

    if not parfile.endswith(".json"):
        return None
    with open(parfile) as f:
        return json.load(f).get("anri_source")


def write_zero_distortion(folder: str, det_shape: tuple[int, int]) -> tuple[str, str]:
    """Write ``e2dx.edf`` and ``e2dy.edf`` spatial distortion files that are zero everywhere (:func:`write_distortion`).

    For a simulated detector of ideal pixels: ImageD11 only gives 2D peaks corrected ``sc``/``fc`` columns when a
    spatial correction is set.

    Returns
    -------
    e2dxfile, e2dyfile: str
    """
    zero = np.zeros(det_shape, np.float32)
    return write_distortion(folder, zero, zero)


def write_distortion(folder: str, dx: np.ndarray, dy: np.ndarray) -> tuple[str, str]:
    """Write distortion maps as ImageD11's ``e2dx.edf`` and ``e2dy.edf``, which it reads as the maps themselves.

    Parameters
    ----------
    folder
        Where the files go
    dx, dy
        [n_slow, n_fast] along fast and slow, pixels (:func:`anri.io.spatial.read`, :eq:`par-spatial`)

    Returns
    -------
    e2dxfile, e2dyfile: str
    """
    from fabio.edfimage import EdfImage

    os.makedirs(folder, exist_ok=True)
    paths = os.path.join(folder, "e2dx.edf"), os.path.join(folder, "e2dy.edf")
    for path, m in zip(paths, (dx, dy)):
        EdfImage(data=np.asarray(m, np.float32)).write(path)
    return paths
