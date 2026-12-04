"""Crystal structures, their reflections, rings and structure factors, as plain functions.

A structure with atoms is a ``Dans_Diffraction.Crystal``, which also reads CIFs: ``Dans_Diffraction.Crystal(path)``.
Everything else needs only the lattice parameters and the space-group number.

These run once, on the host, so they return NumPy arrays in float64. The lattice definitions they use (B matrix,
metric tensors) are the JAX functions of :mod:`anri.crystal`, evaluated in float64 here (:func:`anri.maths.utils.float64`), so that
there is a single definition of each and it can still be jitted and differentiated elsewhere.
"""

from __future__ import annotations

import warnings

import numpy as np
from Dans_Diffraction.classes_crystal import Crystal as DansCrystal
from Dans_Diffraction.classes_crystal import Symmetry as DansSymmetry
from Dans_Diffraction.functions_crystallography import find_spacegroup
from jax.typing import ArrayLike

from anri.diffract.scatter import ds_to_tth
from anri.maths.utils import float64

from .lattice import allowed_hkls, lpars_to_B


def B_matrix(lattice_parameters: ArrayLike) -> np.ndarray:
    """Compute the B matrix of a lattice in float64 (from :func:`anri.crystal.lattice.lpars_to_B`, no 2 pi).

    Parameters
    ----------
    lattice_parameters
        [6] a, b, c (angstrom), alpha, beta, gamma (degrees)

    Returns
    -------
    np.ndarray
        [3, 3] B, with ``g = U B h``
    """
    with float64():
        return np.asarray(lpars_to_B(np.asarray(lattice_parameters, float)), float)


def lattice_parameters(structure: DansCrystal) -> np.ndarray:
    """Return the lattice parameters of a ``Dans_Diffraction.Crystal``.

    Parameters
    ----------
    structure
        e.g. ``Dans_Diffraction.Crystal("Fe.cif")``

    Returns
    -------
    np.ndarray
        [6] a, b, c (angstrom), alpha, beta, gamma (degrees)
    """
    return np.asarray(structure.Cell.lp(), float)


def space_group(structure_or_name: DansCrystal | str) -> int:
    """Return the space-group number of a ``Dans_Diffraction.Crystal``, or of a Hermann-Mauguin symbol.

    Parameters
    ----------
    structure_or_name
        A ``Dans_Diffraction.Crystal``, or a symbol such as "Fm-3m"

    Returns
    -------
    int
        Space-group number, 1 to 230
    """
    if isinstance(structure_or_name, str):
        return int(find_spacegroup(structure_or_name)["space group number"])
    n = structure_or_name.Symmetry.spacegroup_number
    try:
        return int(n)
    except ValueError:  # Dans Diffraction writes the number as "194.0", and reads that back as a magnetic "194.263"
        return int(str(n).split(".")[0])


def symmetry_matrices(space_group_number: int) -> np.ndarray:
    """Return a space group's operations as 4 x 4 matrices acting on fractional coordinates.

    An operation ``(R, t)`` takes a position ``x`` to ``R x + t``; reflections transform as ``h -> R^T h``.

    Parameters
    ----------
    space_group_number
        1 to 230

    Returns
    -------
    np.ndarray
        [M, 4, 4] matrices ``[[R, t], [0, 1]]``, every operation including the centring translations
    """
    sym = DansSymmetry()
    sym.load_spacegroup(sg_number=int(space_group_number))
    return np.asarray(sym.symmetry_matrices, float)


def check_setting(structure: DansCrystal) -> int:
    """Check that a structure's space group is in the setting of its number, as Anri uses it; return the number.

    Anri takes from a space group its rotation parts (the Laue group) and its systematic absences, from the number
    (:func:`symmetry_matrices`). The structure's own operations (a CIF's) must give the same: the same rotation parts,
    and the same absences on every ``h`` with each index up to 12 in size. Another origin choice passes; another
    setting of the axes (P2_1/n for P2_1/c, a rhombohedral cell of R-3m) does not.

    Parameters
    ----------
    structure
        e.g. ``Dans_Diffraction.Crystal("Fe.cif")``

    Returns
    -------
    int
        The space-group number

    Raises
    ------
    ValueError
        Naming what differs
    """
    sg = space_group(structure)
    own = np.asarray(structure.Symmetry.symmetry_matrices, float)
    std = symmetry_matrices(sg)

    def rotations(m: np.ndarray) -> set:
        return {tuple(r.ravel()) for r in np.rint(m[:, :3, :3]).astype(int)}

    where = f"{structure.name} (space group {sg})"
    if rotations(own) != rotations(std):
        msg = f"{where}: its operations' rotations are not those of space group {sg} in its standard setting"
        raise ValueError(msg)
    r = np.arange(-12, 13)
    hkl = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    differ = allowed_hkls(hkl, own) != allowed_hkls(hkl, std)
    if differ.any():
        msg = (f"{where}: its operations give other systematic absences than space group {sg} in its standard "
               f"setting (e.g. {hkl[differ][0].tolist()}): transform it to the standard setting")  # fmt: skip
        raise ValueError(msg)
    return sg


def reflections(
    lattice_parameters: ArrayLike, space_group_number: int, wavelength: float, dsmax: float
) -> dict[str, np.ndarray]:
    """List every reflection of a crystal up to a d* (and that diffracts at this wavelength), without absences.

    Systematic absences of the space group (lattice centring, screw axes, glide planes) are removed with
    :func:`anri.crystal.lattice.allowed_hkls`. Reflections with no intensity for other reasons (atoms on special positions)
    remain; :func:`structure_factors` finds those.

    Parameters
    ----------
    lattice_parameters
        [6] a, b, c (angstrom), alpha, beta, gamma (degrees)
    space_group_number
        1 to 230
    wavelength
        Angstrom
    dsmax
        Largest d* = 1 / d (1 / angstrom); capped at 2 / wavelength (2theta = 180 degrees)

    Returns
    -------
    dict
        "hkl" [N, 3] int, "ds" [N] (1 / angstrom) and "tth" [N] (degrees), sorted by d* (then h, k, l)
    """
    lp = np.asarray(lattice_parameters, float)
    B = B_matrix(lp)
    dsmax = min(float(dsmax), 2.0 / float(wavelength))
    # |h| = |g . a| <= d* |a|, so each index is bounded by d*max times the length of its direct axis
    n = np.floor(dsmax * lp[:3] + 1e-9).astype(int)
    h, k, l = np.meshgrid(*(np.arange(-m, m + 1) for m in n), indexing="ij")
    hkl = np.stack([h.ravel(), k.ravel(), l.ravel()], 1)
    hkl = hkl[np.any(hkl != 0, 1)]
    ds = np.linalg.norm(hkl @ B.T, axis=1)
    keep = ds <= dsmax * (1 + 1e-12)
    hkl, ds = hkl[keep], ds[keep]
    keep = allowed_hkls(hkl, symmetry_matrices(space_group_number))
    hkl, ds = hkl[keep], ds[keep]
    order = np.lexsort((hkl[:, 2], hkl[:, 1], hkl[:, 0], np.round(ds, 10)))
    hkl, ds = hkl[order], ds[order]
    with float64():
        tth = np.asarray(ds_to_tth(np.minimum(ds, 2.0 / wavelength), wavelength))  # at most 180 degrees
    return {"hkl": hkl, "ds": ds, "tth": tth}


def rings(ds: ArrayLike, tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Group reflections into rings of equal d*.

    A ring starts at the smallest d* not yet in a ring and takes every reflection within ``tol`` of it, so rings
    never chain into one another.

    Parameters
    ----------
    ds
        [N] d* of each reflection, sorted ascending (as :func:`reflections` returns them)
    tol
        Largest d* difference within a ring (1 / angstrom)

    Returns
    -------
    ring: np.ndarray
        [N] ring index of each reflection, 0 for the lowest d*
    ring_ds: np.ndarray
        [Nr] d* of each ring (its first reflection's)
    """
    ds = np.asarray(ds, float)
    if np.any(np.diff(ds) < -1e-9):
        raise ValueError("ds must be sorted ascending")
    ring = np.empty(len(ds), int)
    ring_ds = []
    for i, d in enumerate(ds):
        if not ring_ds or d - ring_ds[-1] > tol:
            ring_ds.append(d)
        ring[i] = len(ring_ds) - 1
    return ring, np.asarray(ring_ds)


def attenuation(structure: DansCrystal, energy_kev: float) -> float:
    """Linear X-ray attenuation coefficient of a crystal structure, from its composition and density.

    The structure's atoms and cell give the composition and density; each element's total mass attenuation
    (photoelectric, Compton and Rayleigh) comes from Dans_Diffraction's tables (``Crystal.Properties.absorption``),
    which reproduce NIST XCOM [1]_ (e.g. iron at 50 keV: 1.958 cm^2/g).

    Parameters
    ----------
    structure
        e.g. ``Dans_Diffraction.Crystal("Ag2S.cif")``
    energy_kev
        Photon energy (keV); 12.398 / wavelength (angstrom)

    Returns
    -------
    float
        mu (1 / micrometre, the unit of the voxel positions): the intensity falls as exp(-mu L) along a path L

    References
    ----------
    .. [1] Berger, M.J., Hubbell, J.H., Seltzer, S.M., Chang, J., Coursey, J.S., Sukumar, R., Zucker, D.S., Olsen,
       K., n.d. XCOM: Photon Cross Sections Database. NIST. https://physics.nist.gov/xcom
    """
    return float(np.asarray(structure.Properties.absorption(energy_kev)).ravel()[0])


def structure_factors(structure: DansCrystal, hkl: ArrayLike, wavelength: float) -> np.ndarray:
    """Compute ``|F|^2`` of reflections of a structure, with Debye-Waller factors and anomalous dispersion.

    Uses Dans_Diffraction's [1]_ X-ray scattering with dispersion (f', f'') at this wavelength. Warns if the structure
    has no isotropic thermal factors, as there is then no Debye-Waller attenuation.

    Parameters
    ----------
    structure
        e.g. ``Dans_Diffraction.Crystal("Fe.cif")``
    hkl
        [N, 3] reflections
    wavelength
        Angstrom

    Returns
    -------
    np.ndarray
        [N] ``|F|^2``, in Dans_Diffraction's units (relative)

    References
    ----------
    .. [1] Porter, D.G., n.d. Dans Diffraction. https://github.com/DanPorter/Dans_Diffraction
    """
    cif = getattr(structure, "cif", None)
    if not cif:  # built in code, not read from a CIF (Dans_Diffraction sets cif = {})
        has_thermal = bool((structure.Atoms.uiso > 0).any())
    else:
        has_thermal = "_atom_site_U_iso_or_equiv" in cif or "_atom_site_B_iso_or_equiv" in cif
    if not has_thermal:
        warnings.warn(
            f"No isotropic thermal factors (U_iso or B_iso) for {structure.name}: "
            "intensities have no Debye-Waller attenuation.",
            stacklevel=2,
        )
    structure.Scatter.setup_scatter(wavelength_a=wavelength, output=False)
    return np.asarray(
        structure.Scatter.intensity(np.asarray(hkl), scattering_type="xray dispersion", int_hkl=True), float
    )
