"""Functions to convert between detector and laboratory frames."""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from anri.maths.rotation import rot_x, rot_y, rot_z


@jax.jit
def detector_orientation_matrix(o11: float, o12: float, o21: float, o22: float) -> jax.Array:
    r"""Return a matrix that transforms detector (slow, fast) pixel values to (z_det, y_det).

    This accounts for the varying possible readout directions and origins of the detector.
    We get a vector coming back in the format $\left(z_{\text{det}}, y_{\text{det}}, 0\right)$.
    See :ref:`theory_frames` for the detector frame.
    In ImageD11, you can find this in :func:`ImageD11.transform.compute_xyz_lab`

    Parameters
    ----------
    o11:
        11 element of orientation matrix
    o12:
        12 element of orientation matrix
    o21:
        21 element of orientation matrix
    o22:
        22 element of orientation matrix

    Returns
    -------
    jax.Array
        3x3 image orientation matrix, with the 4 specified elements in the top-left corner.
    
    Notes
    -----

    .. math::
        \begin{pmatrix}
        o_{11} & o_{12} & 0 \\
        o_{21} & o_{22} & 0 \\
        0      & 0      & 1
        \end{pmatrix}
        \begin{pmatrix}
        s \\
        f \\
        0
        \end{pmatrix}
        =
        \begin{pmatrix}
        z_{\text{det}} \\
        y_{\text{det}} \\
        0
        \end{pmatrix}
    
    """
    # fmt: off
    return jnp.array(object=[[o11, o12, 0],
                             [o21, o22, 0],
                             [  0,   0, 1]])
    # fmt: on


@jax.jit
def detector_rotation_matrix(tilt_x: float, tilt_y: float, tilt_z: float) -> jax.Array:
    r"""Return a 3D orientation matrix that transforms a point in the detector reference frame to the lab frame.

    Adapted from :func:`ImageD11.transform.detector_rotation_matrix`.
    Applies rotations in order (Z,Y,X).

    Parameters
    ----------
    tilt_x
        Tilt of the detector around lab x vector (right-handed rotation) in radians.
    tilt_y
        Tilt of the detector around lab y vector (right-handed rotation) in radians.
    tilt_z
        Tilt of the detector around lab z vector (right-handed rotation) in radians.

    Returns
    -------
    jax.Array
        [3,3] Rotation matrix

    Notes
    -----
    We have $\matr{R} = \matr{R_x} \matr{R_y} \matr{R_z}$ around $x,y,z$ respectively.
    """
    R_x = rot_x(jnp.degrees(tilt_x))
    R_y = rot_y(jnp.degrees(tilt_y))
    R_z = rot_z(jnp.degrees(tilt_z))

    return R_x @ R_y @ R_z


@jax.jit
def detector_transforms(
    y_center: float,
    y_size: float,
    tilt_y: float,
    z_center: float,
    z_size: float,
    tilt_z: float,
    tilt_x: float,
    distance: float,
    o11: float,
    o12: float,
    o21: float,
    o22: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""Return all transformations required to convert from detector pixel to lab space.

    The units of pixel size and distance need to match, but you can choose what they are.
    In ImageD11, they are normally microns, but we don't need to enforce it as they cancel out in the end.
    Adapted from :func:`ImageD11.transform.compute_xyz_lab`
    To use these transformations, see :func:`det_to_lab` and :func:`lab_to_det`

    Parameters
    ----------
    y_center
        Detector Y position where the laboratory x vector hits the detector (pixels)
    y_size
        Detector pixel size in Y.
    tilt_y
        Tilt of the detector around lab y vector (right-handed rotation) in radians. See :func:`detector_rotation_matrix`
    z_center
        Detector Z position where the laboratory x vector hits the detector (pixels)
    z_size
        Detector pixel size in Z.
    tilt_z
        Tilt of the detector around lab z vector (right-handed rotation) in radians. See :func:`detector_rotation_matrix`
    tilt_x
        Tilt of the detector around lab x vector (right-handed rotation) in radians. See :func:`detector_rotation_matrix`
    distance
        The distance from the centre of rotation (i.e. rotation axis) to the (y_center, z_center) position.
    o11:
        11 element of orientation matrix. See :func:`detector_orientation_matrix`
    o12:
        12 element of orientation matrix. See :func:`detector_orientation_matrix`
    o21:
        21 element of orientation matrix. See :func:`detector_orientation_matrix`
    o22:
        22 element of orientation matrix. See :func:`detector_orientation_matrix`

    Returns
    -------
    det_trans: jax.Array
        [3,3] Combined transformation matrix (see Notes)
    beam_cen_shift: jax.Array
        [3] Translation vector to beam center
    x_distance_shift: jax.Array
        [3] Translation vector to move detector along X axis

    Notes
    -----
    We can convert a detector value (s, f) to a vector in the lab frame:

    $\vec{v_{\text{det}}} = \left(s, f, 0\right)$

    $\vec{v_{\text{lab}}} = \left(x_{\text{lab}}, y_{\text{lab}}, z_{\text{lab}}\right)$

    $\vec{v_{\text{lab}}} = \matr{D_{\text{trans}}} \cdot \left(\vec{v_{\text{det}} + \vec{v_{\text{cen shift}}}}\right) + \vec{v_{\text{dist shift}}}$

    where:

    $\vec{v_{\text{cen shift}}} = \left(-z_{\text{center}}, -y_{\text{center}}, 0\right)$

    $\vec{v_{\text{dist shift}}} = \left(\text{distance}, 0, 0\right)$

    $\matr{D_{\text{trans}}} = \matr{R_{\text{det}}} \cdot \matr{R_{\text{c.o.b}}} \cdot \matr{R_{\text{orien}}} \cdot \matr{S_{\text{px size}}}$

    where:

    $\matr{R_{\text{det}}}$ comes from :func:`detector_rotation_matrix`

    $\matr{R_{\text{c.o.b}}} = \begin{bmatrix} 0 & 0 & 1 \\ 0 & 1 & 0 \\ 1 & 0 & 0 \end{bmatrix}$ which is a change-of-basis matrix that maps $\left(z_{\text{det}}, y_{\text{det}}, 0\right)$ to $\left(0_{\text{det}}, y_{\text{det}}, z_{\text{det}}\right)$

    $\matr{R_{\text{orien}}}$ comes from :func:`detector_orientation_matrix`

    $\matr{S_{\text{px size}}} = \begin{bmatrix} z_{\text{size}} & 0 & 0 \\ 0 & y_{\text{size}} & 0 \\ 0 & 0 & 1 \end{bmatrix}$ scales the pixel units to the (y_size, z_size) units.
    """
    beam_cen_shift = jnp.array([-z_center, -y_center, 0])  # shift to beam center in detector coords
    # fmt: off
    pixel_size_scale = jnp.array([[ z_size,      0,      0],
                                  [      0, y_size,      0],
                                  [      0,      0,      1]])  # change pixel units to units of y_size
    det_flips = detector_orientation_matrix(o11, o12,
                                            o21, o22)  # detector orientation flips
    cob_matrix = jnp.array([[0, 0, 1],
                            [0, 1, 0],
                            [1, 0, 0]]) # map (sc, fc) from (x, y) in detector frame to (z, y) in lab frame
    # fmt: on
    det_tilts = detector_rotation_matrix(tilt_x, tilt_y, tilt_z)
    x_distance_shift = jnp.array([distance, 0, 0])  # shift along lab x by sample-to-detector distance

    det_trans = det_tilts @ cob_matrix @ det_flips @ pixel_size_scale  # combine all transforms except shifts

    return det_trans, beam_cen_shift, x_distance_shift


@jax.jit
def det_to_lab(
    sc: float, fc: float, det_trans: jax.Array, beam_cen_shift: jax.Array, x_distance_shift: jax.Array
) -> jax.Array:
    """Convert detector (sc, fc) coordinates to lab (lx, ly, lz) coordinates.

    Applies detector transformations from :func:`detector_transforms`.
    Adapted from :func:`ImageD11.transform.compute_xyz_lab`

    Parameters
    ----------
    sc
        Slow diretion pixel value
    fc
        Fast diretion pixel value
    det_trans
        [3,3] detector transformation matrix from :func:`detector_transforms`
    beam_cen_shift
        [3] beam center shift from :func:`detector_transforms`
    x_distance_shift
        [3] X distance shift from :func:`detector_transforms`

    Returns
    -------
    v_lab: jax.Array
        [3] (x_lab, y_lab, z_lab) vector
    """
    v_det = jnp.array([sc, fc, 0], dtype=det_trans.dtype)
    v_lab = det_trans @ (v_det + beam_cen_shift) + x_distance_shift
    return v_lab


@jax.jit
def lab_to_det(
    xl: float, yl: float, zl: float, det_trans: jax.Array, beam_cen_shift: jax.Array, x_distance_shift: jax.Array
) -> jax.Array:
    """Convert lab (lx, ly, lz) coordinates to detector (sc, fc) coordinates.

    Inverse of :func:`det_to_lab`

    Parameters
    ----------
    xl
        X component of lab vector
    yl
        Y component of lab vector
    zl
        Z component of lab vector
    det_trans
        [3,3] detector transformation matrix from :func:`detector_transforms`
    beam_cen_shift
        [3] beam center shift from :func:`detector_transforms`
    x_distance_shift
        [3] X distance shift from :func:`detector_transforms`

    Returns
    -------
    v_det: jax.Array
        [2] (sc, fc) vector
    """
    v_lab = jnp.array([xl, yl, zl])
    v_det = jnp.linalg.inv(det_trans) @ (v_lab - x_distance_shift) - beam_cen_shift
    return v_det[:2]


@jax.jit
def detector_basis_vectors_lab(
    det_trans: jax.Array, beam_cen_shift: jax.Array, x_distance_shift: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Get the detector's pixel steps and pixel (0, 0) position in the laboratory frame.

    Needed for :func:`raytrace_to_det`. The steps are computed directly from the detector transform, not as
    differences of pixel positions: positions are ~distance away from the origin, so subtracting them loses
    precision in float32 (about 2e-4 relative for a 75 um pixel at 150 mm).

    Parameters
    ----------
    det_trans
        [3,3] detector transformation matrix from :func:`detector_transforms`
    beam_cen_shift
        [3] beam center shift from :func:`detector_transforms`
    x_distance_shift
        [3] X distance shift from :func:`detector_transforms`

    Returns
    -------
    s_step_lab: jax.Array
        [3] Lab-frame step of one pixel along the slow direction.
    f_step_lab: jax.Array
        [3] Lab-frame step of one pixel along the fast direction.
    det_origin_lab: jax.Array
        [3] Lab-frame position of pixel (0, 0).
    """
    s_step_lab = det_trans @ jnp.array([1.0, 0.0, 0.0], dtype=det_trans.dtype)
    f_step_lab = det_trans @ jnp.array([0.0, 1.0, 0.0], dtype=det_trans.dtype)
    det_origin_lab = det_to_lab(0.0, 0.0, det_trans, beam_cen_shift, x_distance_shift)
    return s_step_lab, f_step_lab, det_origin_lab


@jax.jit
def raytrace_to_det(
    vec_lab: jax.Array,
    origin_lab: jax.Array,
    s_step_lab: jax.Array,
    f_step_lab: jax.Array,
    det_origin_lab: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    r"""Ray-trace from vector in lab frame (unknown length) to detector coordinates (sc, fc).

    Adapted from :func:`ImageD11.transform.compute_xyz_from_tth_eta`.

    Parameters
    ----------
    vec_lab
        [3] Outgoing scaled normalised wave-vector in lab frame
    origin_lab
        [3] Origin of diffraction in lab frame
    s_step_lab
        [3] Lab-frame step of one pixel along the slow direction, from :func:`detector_basis_vectors_lab`.
    f_step_lab
        [3] Lab-frame step of one pixel along the fast direction, from :func:`detector_basis_vectors_lab`.
    det_origin_lab
        [3] Lab-frame position of pixel (0, 0), from :func:`detector_basis_vectors_lab`.

    Returns
    -------
    sc: jax.Array
        Slow coordinate on detector in pixels
    fc: jax.Array
        Fast coordinate on detector in pixels

    See Also
    --------
    anri.geom.detector.detector_basis_vectors_lab : Computes `s_step_lab`, `f_step_lab` and `det_origin_lab`.

    Notes
    -----
    Originally from section 5 of (Thomas, 1992) [3]_ .

    References
    ----------
    .. [3] Thomas, D.J., 1992. Modern equations of diffractometry. Diffraction geometry. Acta Crystallographica Section A 48, 134–158. https://doi.org/10.1107/S0108767391008577
    """
    # we assume diffraction happens from the origin
    # then we account for the shifts later in the detector plane

    # ensure vec_lab is unit vector
    unit_vec_lab = vec_lab / jnp.linalg.norm(vec_lab)

    ds = s_step_lab  # one pixel along slow
    df = f_step_lab  # one pixel along fast
    dO = det_origin_lab  # pixel (0, 0)

    # Cross products to get the detector normal
    det_norm = jnp.cross(ds, df)

    # Scattered rays on detector normal
    norm = jnp.dot(det_norm, unit_vec_lab)
    # Check for divide by zero
    msk = norm == 0
    norm += msk

    # Intersect ray on detector plane
    sc = jnp.dot(jnp.cross(df, dO), unit_vec_lab) / norm
    fc = jnp.dot(jnp.cross(dO, ds), unit_vec_lab) / norm

    # project lab origin onto the detector face to give shifts in px
    sct = (unit_vec_lab * jnp.cross(df, origin_lab)).sum(axis=0) / norm
    fct = (unit_vec_lab * jnp.cross(origin_lab, ds)).sum(axis=0) / norm
    sc -= sct
    fc -= fct

    fc = jnp.where(msk, 0, fc)
    sc = jnp.where(msk, 0, sc)

    return sc, fc


def _orientations() -> list:
    """Return the eight o-matrices (o11, o12, o21, o22): a sign on each axis, with or without a transpose."""
    out = []
    for a, b in itertools.product((1, -1), repeat=2):
        out += [(a, 0, 0, b), (0, a, b, 0)]
    return out


def _centre(s_step: np.ndarray, f_step: np.ndarray, det_origin: np.ndarray) -> np.ndarray:
    """(z_center, y_center, distance) of a detector whose pixel (0, 0) is at det_origin: (s, f, -x) solved (par-det-basis).

    Linear, so for a move of pixel (0, 0) by a vector it gives the parameters' changes (:eq:`par-beam-move`).
    """
    return np.linalg.solve(np.column_stack((s_step, f_step, (-1.0, 0.0, 0.0))), -np.asarray(det_origin, np.float64))


def translate(pars: dict, delta: ArrayLike) -> dict:
    """Return detector parameters moved by ``delta`` in the lab, tilts and o-matrix unchanged (:eq:`par-beam-move`).

    Pixel (0, 0) moves to ``d_0 + delta`` and the pixel steps stay, so every pixel moves by ``delta``; the distance and
    beam centre follow from :eq:`par-det-basis`, by their changes (exact: :eq:`frm-det` is linear in them), in float64.

    Parameters
    ----------
    pars
        ImageD11's detector keys (``distance``, ``y_center``, ``z_center``, sizes, tilts, o-matrix), micrometres and pixels
    delta
        [3] The move in the lab, micrometres

    Returns
    -------
    dict
        ``pars`` with the new "distance", "y_center" and "z_center"
    """
    keys = ("y_center", "y_size", "tilt_y", "z_center", "z_size", "tilt_z", "tilt_x", "distance", "o11", "o12", "o21",
            "o22")  # fmt: skip
    T = np.asarray(detector_transforms(*(float(pars[k]) for k in keys))[0], np.float64)
    dz, dy, dL = _centre(T[:, 0], T[:, 1], np.asarray(delta, np.float64))
    return {**pars, "distance": float(pars["distance"]) + float(dL), "y_center": float(pars["y_center"]) + float(dy),
            "z_center": float(pars["z_center"]) + float(dz)}  # fmt: skip


def detector_from_basis(
    s_step: ArrayLike, f_step: ArrayLike, det_origin: ArrayLike, shape: tuple | None = None, max_error: float = 0.01
) -> dict:
    """Return the detector parameters of :eq:`frm-det` of a detector placed by vectors (:eq:`par-det-basis`).

    The inverse of :func:`detector_basis_vectors_lab`. Of the eight o-matrices, the one whose tilts turn least (the
    largest trace of the detector's rotation) is taken. The pixel steps must be orthogonal: a shear has no place in
    :eq:`frm-det`. A small one is removed by turning the two steps apart symmetrically (the nearest orthogonal pair);
    one that would move a pixel of the detector by more than ``max_error`` pixels is refused.

    Parameters
    ----------
    s_step, f_step
        [3] One pixel's step along the slow and the fast direction, in the lab frame (micrometres)
    det_origin
        [3] Pixel (0, 0)'s centre in the lab frame (micrometres)
    shape
        (n_slow, n_fast) of the detector, to bound a removed shear's error over it; None: the steps must be orthogonal
        to rounding (1e-12 in the cosine)
    max_error
        The largest error in pixels that removing a shear may make at the detector's far corner

    Returns
    -------
    dict
        "distance", "y_center", "z_center", "y_size", "z_size" (micrometres and pixels), "tilt_x", "tilt_y", "tilt_z"
        (radians) and "o11", "o12", "o21", "o22", as ImageD11's parameters
    """
    s_step, f_step, det_origin = (np.asarray(v, np.float64).reshape(3) for v in (s_step, f_step, det_origin))
    pz, py = np.linalg.norm(s_step), np.linalg.norm(f_step)
    s_hat, f_hat = s_step / pz, f_step / py
    cos = float(s_hat @ f_hat)
    extent = 1e-12 if shape is None else max_error / max(shape)
    if abs(cos) > extent:
        msg = (f"the detector's pixel steps are not orthogonal (cosine {cos:.3g}): over its "
               f"{'size' if shape is None else max(shape)} pixels the shear is beyond what frm-det can hold")  # fmt: skip
        raise ValueError(msg)
    # the nearest orthogonal pair: turn each step by half the excess angle, in their plane
    half = 0.5 * (np.arcsin(cos))
    n = np.cross(s_hat, f_hat)
    n /= np.linalg.norm(n)
    s_hat, f_hat = (np.cos(half) * s_hat - np.sin(half) * np.cross(n, s_hat),
                    np.cos(half) * f_hat + np.sin(half) * np.cross(n, f_hat))  # fmt: skip
    candidates = []
    for o in _orientations():
        u_s, u_f = np.array([0.0, o[2], o[0]]), np.array([0.0, o[3], o[1]])
        h = float(np.cross(u_s, u_f)[0])  # x . (u_s x u_f) = -det O
        R = np.column_stack((h * np.cross(s_hat, f_hat), s_hat, f_hat)) @ np.vstack(((1.0, 0.0, 0.0), u_s, u_f))
        candidates.append((o, R))
    o, R = max(candidates, key=lambda c: float(np.trace(c[1])))  # the first of equals
    tilt_y = float(np.arcsin(np.clip(R[0, 2], -1.0, 1.0)))
    tilt_z = float(np.arctan2(-R[0, 1], R[0, 0]))
    tilt_x = float(np.arctan2(-R[1, 2], R[2, 2]))
    s_step, f_step = pz * s_hat, py * f_hat
    z_c, y_c, dist = _centre(s_step, f_step, det_origin)
    if dist <= 0:
        msg = f"the beam meets the detector's plane at x = {dist:.6g}: not downstream of the sample"
        raise ValueError(msg)
    return {"distance": float(dist), "y_center": float(y_c), "z_center": float(z_c), "y_size": float(py),
            "z_size": float(pz), "tilt_x": tilt_x, "tilt_y": tilt_y, "tilt_z": tilt_z, "o11": o[0], "o12": o[1],
            "o21": o[2], "o22": o[3]}  # fmt: skip
