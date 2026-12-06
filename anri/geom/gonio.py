"""Functions to convert between goniometer and laboratory frames."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.maths.rotation import rmat_from_axis_angle, rot_z

from .beam import beam_offsets

# A stack is a tuple of stages from the floor up, each (rotation, axis, pivot): True for a rotation about the unit axis
# through the pivot, False for a translation along the unit axis (its pivot unused). Plain tuples, so that a stack is a
# static argument: its structure is fixed per instrument, and only the coordinates q are traced.
#
# Anri's default stack (frames.rst, frm-stack): dty (a translation along y), wedge (about y), chi (about x), omega
# (about z), all pivots at the origin. Its coordinates are (dty - y0, wedge, chi, omega).
DEFAULT_STACK = (
    (False, (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
    (True, (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
    (True, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    (True, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
)


@partial(jax.jit, static_argnames="stack")
def stack_motion(stack: tuple, q: jax.Array) -> tuple[jax.Array, jax.Array]:
    r"""Return the rigid motion of a goniometer stack at given stage coordinates (:eq:`frm-gonio`).

    See :ref:`theory_frames` for the stack: stages from the floor up, each a rotation about an axis through a pivot or
    a translation along a direction, all given in the lab frame with every stage at zero.

    Parameters
    ----------
    stack
        Tuple of stages from the floor up, each ``(rotation, axis, pivot)``: ``rotation`` True for a rotation about
        the unit ``axis`` through ``pivot``, False for a translation along ``axis``. Static (plain tuples of numbers):
        one compile per stack, e.g. ``DEFAULT_STACK``.
    q
        [n] Stage coordinates: degrees for rotations, length for translations (the pivots' unit). Vectorise over
        frames with ``jax.vmap``.

    Returns
    -------
    R: jax.Array
        [3, 3] The stack's rotation, :math:`\matr{R}_1 \cdots \matr{R}_n`, which turns directions
    t: jax.Array
        [3] Its translation: a point moves to ``R @ v + t``

    Notes
    -----
    Each stage is :math:`M_k(q_k)\vec{v} = \vec{p}_k + \matr{R}(\hat{a}_k, q_k)(\vec{v} - \vec{p}_k)` or
    :math:`\vec{v} + q_k\hat{a}_k` (:eq:`frm-stage`), and the stack is :math:`M_1 \cdots M_n`. The product is unrolled
    from the static stack: a translation adds no matrix, a pivot at the origin no term, and the axes are constants.
    """
    q = jnp.asarray(q)
    dt = jnp.result_type(q, 1.0)
    R, t = None, jnp.zeros(3, dt)
    for k, (rotation, axis, pivot) in enumerate(stack):  # M_1 ... M_n: the stage below acts last
        a = jnp.asarray(axis, dt)
        if rotation:
            R_k = rmat_from_axis_angle(a, q[k])
            t_k = None
            if any(pivot):
                p = jnp.asarray(pivot, dt)
                t_k = p - R_k @ p
        else:
            R_k, t_k = None, q[k] * a
        if t_k is not None:
            t = t + (t_k if R is None else R @ t_k)
        if R_k is not None:
            R = R_k if R is None else R @ R_k
    return (jnp.eye(3, dtype=dt) if R is None else R), t


@partial(jax.jit, static_argnames="stack")
def stack_to_lab(v_sample: jax.Array, stack: tuple, q: jax.Array) -> jax.Array:
    """Place a point of the sample frame in the lab: :eq:`frm-gonio`, ``R @ v_sample + t`` of :func:`stack_motion`.

    Parameters
    ----------
    v_sample
        [3] Point in sample coordinates
    stack, q
        The stack and its coordinates, as :func:`stack_motion`

    Returns
    -------
    v_lab: jax.Array
        [3] The point in lab coordinates
    """
    R, t = stack_motion(stack, q)
    return R @ v_sample + t


@partial(jax.jit, static_argnames="stack")
def stack_to_sample(v_lab: jax.Array, stack: tuple, q: jax.Array) -> jax.Array:
    """Invert :func:`stack_to_lab`: ``R.T @ (v_lab - t)`` of :func:`stack_motion`.

    Parameters
    ----------
    v_lab
        [3] Point in lab coordinates
    stack, q
        The stack and its coordinates, as :func:`stack_motion`

    Returns
    -------
    v_sample: jax.Array
        [3] The point in sample coordinates
    """
    R, t = stack_motion(stack, q)
    return R.T @ (v_lab - t)


def _turn_z_to(axis: tuple) -> np.ndarray | None:
    """Return a rotation P with P z = axis (NumPy, from a static axis), or None if the axis is z: a turn about z x axis."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.cross([0.0, 0.0, 1.0], a)
    s, c = np.linalg.norm(k), a[2]
    if s < 1e-12:
        return None if c > 0 else np.diag([1.0, -1.0, -1.0])  # z, or -z: half a turn about x
    x, y, z = k / s
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])  # [k / s]_x
    return np.eye(3) + s * K + (1.0 - c) * K @ K


@partial(jax.jit, static_argnames=("stack", "scanned", "dty"))
def scan_frame(stack: tuple, q: jax.Array, scanned: int, dty: int | None) -> dict:
    r"""Reduce a stack, for a scan of one rotation stage stepped by one translation below it (:eq:`frm-reduce`).

    Parameters
    ----------
    stack
        Tuple of stages, as :func:`stack_motion`
    q
        [n] Stage coordinates, as :func:`stack_motion`. ``q[scanned]`` is ignored; ``q[dty]`` is the dty stage's
        coordinate at a dty reading of zero, minus its zero offset (``-y0``).
    scanned
        Index of the scanned rotation stage (static), e.g. 3 for omega in ``DEFAULT_STACK``
    dty
        Index of the stepped translation (static), below ``scanned``, e.g. 0 in ``DEFAULT_STACK``; None if there is
        none (then ``"d"`` is zero)

    Returns
    -------
    frame: dict
        "R_L" [3, 3] and "t_L" [3]: the motion :math:`L` below the scanned stage; "d" [3]: the direction
        :math:`\hat{d}` of dty; "R_A" [3, 3] and "t_A" [3]: the motion :math:`A` above. A point is in the lab at
        ``dty * d + R_L @ R_z(q_s) @ (R_A @ v + t_A) + t_L`` (:func:`scan_to_lab`).
    """
    rotation, axis, pivot = stack[scanned]
    if not rotation:
        raise ValueError(f"stage {scanned} of the stack is a translation, not a rotation to scan")
    if dty is not None and (stack[dty][0] or dty >= scanned):
        raise ValueError(f"stage {dty} of the stack is not a translation below the scanned stage {scanned}")
    q = jnp.asarray(q)
    dt = jnp.result_type(q, 1.0)
    q = q.astype(dt)
    R_B, t_B = stack_motion(stack[:scanned], q[:scanned])
    R_T, t_T = stack_motion(stack[scanned + 1 :], q[scanned + 1 :])
    P = _turn_z_to(axis)
    p = jnp.asarray(pivot, dt)
    if dty is None:
        d = jnp.zeros(3, dt)
    else:
        d = stack_motion(stack[:dty], q[:dty])[0] @ jnp.asarray(stack[dty][1], dt)
    if P is None:
        R_L, R_A, t_A = R_B, R_T, t_T - p
    else:
        P = jnp.asarray(P, dt)
        R_L, R_A, t_A = R_B @ P, P.T @ R_T, P.T @ (t_T - p)
    return {"R_L": R_L, "t_L": R_B @ p + t_B, "d": d, "R_A": R_A, "t_A": t_A}


@jax.jit
def scan_to_lab(v_sample: jax.Array, frame: dict, q: ArrayLike, dty: ArrayLike) -> jax.Array:
    """Place a point of the sample frame in the lab during a scan (:eq:`frm-reduce`).

    Parameters
    ----------
    v_sample
        [3] Point in sample coordinates
    frame
        The scan's frame, from :func:`scan_frame`
    q
        The scanned stage's coordinate (degrees), e.g. omega
    dty
        The dty reading (the dty stage's coordinate plus its zero offset)

    Returns
    -------
    v_lab: jax.Array
        [3] ``dty * d + R_L @ R_z(q) @ (R_A @ v_sample + t_A) + t_L``, in the dtype of v_sample, q and dty
    """
    f = _cast(frame, jnp.result_type(v_sample, q, dty, 1.0))
    v = f["R_A"] @ v_sample + f["t_A"]
    return dty * f["d"] + f["R_L"] @ (rot_z(q) @ v) + f["t_L"]


@jax.jit
def scan_rotation(frame: dict, q: ArrayLike) -> jax.Array:
    """Return the rotation that turns directions of the sample frame into the lab during a scan (:eq:`frm-reduce`).

    Parameters
    ----------
    frame
        The scan's frame, from :func:`scan_frame`
    q
        The scanned stage's coordinate (degrees), e.g. omega

    Returns
    -------
    R: jax.Array
        [3, 3] ``R_L @ R_z(q) @ R_A``, in the dtype of q: a direction (a reflection, a wave-vector) is not translated
    """
    f = _cast(frame, jnp.result_type(q, 1.0))
    return f["R_L"] @ rot_z(q) @ f["R_A"]


@jax.jit
def scan_to_sample(v_lab: jax.Array, frame: dict, q: ArrayLike, dty: ArrayLike) -> jax.Array:
    """Invert :func:`scan_to_lab`.

    Parameters
    ----------
    v_lab
        [3] Point in lab coordinates
    frame, q, dty
        As :func:`scan_to_lab`

    Returns
    -------
    v_sample: jax.Array
        [3] ``R_A.T @ (R_z(q).T @ R_L.T @ (v_lab - t_L - dty * d) - t_A)``
    """
    f = _cast(frame, jnp.result_type(v_lab, q, dty, 1.0))
    v = rot_z(q).T @ (f["R_L"].T @ (v_lab - f["t_L"] - dty * f["d"]))
    return f["R_A"].T @ (v - f["t_A"])


def _default_q(v: jax.Array, omega: float, wedge: float, chi: float, dty: float, y0: float) -> jax.Array:
    """Return the default stack's coordinates (dty - y0, wedge, chi, omega), in the dtype the inputs promote to."""
    dt = jnp.result_type(v, omega, wedge, chi, dty, y0, 1.0)
    return jnp.stack([jnp.asarray(x, dt) for x in (dty - y0, wedge, chi, omega)])


@jax.jit
def sample_to_lab(v_sample: jax.Array, omega: float, wedge: float, chi: float, dty: float, y0: float) -> jax.Array:
    r"""Convert from sample to lab coordinates (apply the diffractometer stack).

    Adapted from :func:`ImageD11.transform.compute_g_from_k` and :func:`ImageD11.transform.compute_grain_origins`.
    See :ref:`theory_frames` for the goniometer stack.

    Parameters
    ----------
    v_sample
        [3] Vector in sample coordinates
    omega
        Omega motor value (degrees)
    wedge
        Wedge motor value (degrees)
    chi
        Chi motor value (degrees)
    dty
        Base diffractometer Y translation value (same units as v_sample)
    y0
        The true value of dty when the rotation axis (untilted by wedge, chi) intersects the beam

    Returns
    -------
    v_lab: jax.Array
        [3] Vector in lab coordinates

    Notes
    -----
    Given right-handed rotation matrices $\matr{W}$, $\matr{C}$, $\matr{R}$ for wedge, chi and omega motors respectively, which all follow:

    $$\matr{M} \cdot \vec{v_{\text{sample}}} = \vec{v_{\text{lab}}}$$

    Then we get (the default stack of :func:`stack_to_lab`):

    $$\vec{v_{\text{lab}}} = \left(0, \text{dty} - y_0, 0\right) + \matr{W} \cdot \matr{C} \cdot \matr{R} \cdot \vec{v_{\text{sample}}}$$
    """
    q = _default_q(v_sample, omega, wedge, chi, dty, y0)
    return stack_to_lab(v_sample, DEFAULT_STACK, q)


@jax.jit
def lab_to_sample(v_lab: jax.Array, omega: float, wedge: float, chi: float, dty: float, y0: float) -> jax.Array:
    r"""Convert from lab to sample coordinates (apply the diffractometer stack).

    Adapted from :func:`ImageD11.transform.compute_g_from_k` and :func:`ImageD11.transform.compute_grain_origins`.
    See :ref:`theory_frames` for the goniometer stack.

    Parameters
    ----------
    v_lab
        [3] Vector in lab coordinates
    omega
        Omega motor value (degrees)
    wedge
        Wedge motor value (degrees)
    chi
        Chi motor value (degrees)
    dty
        Base diffractometer Y translation value (same units as v_sample)
    y0
        The true value of dty when the rotation axis (untilted by wedge, chi) intersects the beam

    Returns
    -------
    v_sample: jax.Array
        [3] Vector in sample coordinates

    Notes
    -----
    Given right-handed rotation matrices $\matr{W}$, $\matr{C}$, $\matr{R}$ for wedge, chi and omega motors respectively, which all follow:

    $$\matr{M} \cdot \vec{v_{\text{sample}}} = \vec{v_{\text{lab}}}$$

    Then we get (the default stack of :func:`stack_to_sample`):

    $$\vec{v_{\text{sample}}} = \matr{R^T} \cdot \matr{C^T} \cdot \matr{W^T} \cdot \left(\vec{v_{\text{lab}}} - \left(0, \text{dty} - y_0, 0\right)\right)$$
    """
    q = _default_q(v_lab, omega, wedge, chi, dty, y0)
    return stack_to_sample(v_lab, DEFAULT_STACK, q)


def wrap_omega(omega: Any, om0: Any) -> Any:  # noqa: ANN401 (NumPy or JAX)
    """Return omega shifted by whole turns into [om0, om0 + 360) degrees.

    Plain arithmetic, so it works on NumPy and JAX arrays alike.
    """
    return (omega - om0) % 360.0 + om0


def nearest_omega(omega: Any, omega_ref: Any) -> Any:  # noqa: ANN401 (NumPy or JAX)
    """Return omega shifted by whole turns to be within 180 degrees of omega_ref (degrees).

    Plain arithmetic, so it works on NumPy and JAX arrays alike.
    """
    return omega + 360.0 * (((omega_ref - omega) / 360.0 + 0.5) // 1.0)


def default_frame(wedge: ArrayLike, chi: ArrayLike, y0: ArrayLike) -> dict:
    """Return the frame of a rotation scan on Anri's default stack: :func:`scan_frame` of ``DEFAULT_STACK``.

    Parameters
    ----------
    wedge, chi
        Wedge and chi motor values (degrees)
    y0
        The dty reading at which the untilted rotation axis crosses the beam

    Returns
    -------
    frame: dict
        As :func:`scan_frame`, with omega scanned and dty stepped: ``R_L`` is ``W C``, ``t_L`` is ``(0, -y0, 0)``,
        ``d`` is y and ``A`` the identity
    """
    dt = jnp.result_type(wedge, chi, y0, 1.0)
    q = jnp.stack([jnp.asarray(x, dt) for x in (y0, wedge, chi, 0.0)]) * jnp.array([-1.0, 1.0, 1.0, 1.0], dt)  # -y0
    return scan_frame(DEFAULT_STACK, q, 3, 0)


def _cast(frame: dict, dt: Any) -> dict:  # noqa: ANN401 (a dtype)
    """Return the frame's arrays in the dtype of the points it moves, so that float32 work stays float32."""
    return {k: jnp.asarray(v, dt) for k, v in frame.items()}


@jax.jit
def origin_lab(
    v_sample: jax.Array, k_in_lab: jax.Array, omega: ArrayLike, frame: dict, dty: ArrayLike, column: bool = True
) -> jax.Array:
    """Where a voxel scatters, in the lab frame: its real position at this omega and dty.

    Parameters
    ----------
    v_sample
        [3] Voxel centre in sample coordinates
    k_in_lab
        [3] Direction of the incoming beam (need not be normalised; must not be vertical)
    omega
        The scanned stage's coordinate (degrees)
    frame
        The scan's frame (:func:`scan_frame`, :func:`default_frame`)
    dty
        The dty reading (same units as v_sample)
    column
        True if the voxel is a column (a 2D map): it scatters at the height where the beam crosses it. False for a
        cube (a 3D map), which scatters from its centre.

    Returns
    -------
    origin_lab: jax.Array
        [3] ``scan_to_lab(v_sample, frame, omega, dty)``, raised for a column to the height of a beam tilted out of
        the horizontal plane

    Notes
    -----
    A tilted beam is taken to cross the rotation axis at the voxel's own height (in a 2D map, the layer's height),
    so that a voxel's height never depends on other layers. For a beam in the horizontal plane, or a cube, the
    origin is ``scan_to_lab(v_sample, frame, omega, dty)``.
    """
    lab = scan_to_lab(v_sample, _cast(frame, v_sample.dtype), omega, dty)
    _, _, rise, _ = beam_offsets(lab, k_in_lab)
    return lab + jnp.where(column, 1.0, 0.0) * jnp.array([0.0, 0.0, 1.0], lab.dtype) * rise


@jax.jit
def find_dty_for_beam_xy(v_sample: jax.Array, k_in_lab: jax.Array, omega: ArrayLike, frame: dict) -> jax.Array:
    """Find the dty value required to make the beam intersect a specific point v_sample at a given omega.

    This is only valid for the scanning case (beam can be approximated as a ray). The beam's horizontal line passes
    through the lab origin along ``k_in_lab``; dty moves the sample along the frame's ``d`` (:eq:`dif-dty`).
    Broadcasts over points and omegas, elementwise, so it is cheap over [voxels, predictions].

    Parameters
    ----------
    v_sample
        [..., 3] Vectors in sample coordinates
    k_in_lab
        [3] Incoming wave-vector in lab frame
    omega
        [...] The scanned stage's coordinates (degrees), broadcast against v_sample[..., 0]
    frame
        The scan's frame (:func:`scan_frame`, :func:`default_frame`)

    Returns
    -------
    dty_required: jax.Array
        [...] dty readings that bring v_sample into the beam at omega
    """
    f = _cast(frame, jnp.result_type(v_sample, 1.0))
    R_A, t_A, M, t, d = f["R_A"], f["t_A"], f["R_L"], f["t_L"], f["d"]
    x, y, z = (jnp.einsum("j,...j->...", R_A[i], v_sample) + t_A[i] for i in range(3))  # A v
    a = jnp.radians(omega)
    c, s = jnp.cos(a), jnp.sin(a)
    rx, ry = c * x - s * y, s * x + c * y  # R_z(omega) A v
    lab_x = M[0, 0] * rx + M[0, 1] * ry + M[0, 2] * z + t[0]  # the point at a dty reading of zero
    lab_y = M[1, 0] * rx + M[1, 1] * ry + M[1, 2] * z + t[1]
    # the beam's horizontal line is k_x y = k_y x: dty moves the point along d onto it
    k_x, k_y = k_in_lab[0], k_in_lab[1]
    return (k_y * lab_x - k_x * lab_y) / (k_x * d[1] - k_y * d[0])


@jax.jit
def dty_and_origin_lab(
    v_sample: jax.Array, k_in_lab: jax.Array, omega: ArrayLike, frame: dict
) -> tuple[jax.Array, jax.Array]:
    """Find the dty that brings v_sample into the beam, and the lab position it then occupies.

    This is only valid for the scanning case (beam can be approximated as a ray).

    Parameters
    ----------
    v_sample
        [3] Vector in sample coordinates
    k_in_lab
        [3] Incoming wave-vector in lab frame
    omega
        The scanned stage's coordinate (degrees)
    frame
        The scan's frame (:func:`scan_frame`, :func:`default_frame`)

    Returns
    -------
    dty_required: jax.Array
        dty reading that brings v_sample into beam at angle omega
    origin_lab: jax.Array
        [3] Where the beam passes through v_sample's column at that dty: :func:`origin_lab` at ``dty_required``

    Notes
    -----
    dty is chosen to put the point on the beam's horizontal line. The origin is then :func:`origin_lab` at that dty,
    for a column: a beam tilted out of the horizontal plane is taken to cross the rotation axis at the point's own
    height, and the scattering happens where the pencil crosses the column.

    See Also
    --------
    find_dty_for_beam_xy : The dty value alone (and over many points).
    origin_lab : The scattering origin for a given dty.
    """
    dty_required = find_dty_for_beam_xy(v_sample, k_in_lab, omega, frame)
    return dty_required, origin_lab(v_sample, k_in_lab, omega, frame, dty_required)


def lab_rotation(beam: ArrayLike, axis: ArrayLike, nominal: tuple | np.ndarray = (0.0, 0.0, 1.0)) -> np.ndarray:
    """Return the rotation from another program's lab frame to anri's (:eq:`par-lab`).

    Anri's lab has the beam along x and the rotation axis's part across the beam along the instrument's own axis
    (``nominal``, across the beam: z for a vertical axis, y for one horizontal across the beam). Rows of the result
    are anri's x, y and z in the other frame.

    Parameters
    ----------
    beam, axis
        [3] The beam's and the rotation axis's directions in the other frame (normalised here)
    nominal
        [3] The instrument's rotation axis in anri's lab at zero offsets: across the beam (its x component 0)

    Returns
    -------
    np.ndarray
        [3, 3] M: a vector v of the other frame is M v in anri's lab
    """
    b = np.asarray(beam, np.float64).reshape(3)
    a = np.asarray(axis, np.float64).reshape(3)
    m = np.asarray(nominal, np.float64).reshape(3)
    b, a = b / np.linalg.norm(b), a / np.linalg.norm(a)
    if abs(m[0]) > 1e-12 or abs(np.linalg.norm(m) - 1.0) > 1e-12:
        msg = f"the instrument's axis {m.tolist()} must be a unit vector across the beam (x component 0)"
        raise ValueError(msg)
    across = a - (a @ b) * b
    if np.linalg.norm(across) < 1e-6:
        msg = "the rotation axis is along the beam: the lab's rotation about the beam is undefined"
        raise ValueError(msg)
    e3 = across / np.linalg.norm(across)
    source = np.vstack((b, np.cross(e3, b), e3))  # rows: the beam, the third axis, the axis across the beam
    target = np.vstack(((1.0, 0.0, 0.0), np.cross(m, (1.0, 0.0, 0.0)), m))
    return target.T @ source
