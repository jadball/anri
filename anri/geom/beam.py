"""The beam: directions along and across it, where a point sits relative to it, and how much of a voxel it lights.

Its profile across it, horizontally and vertically, is a flat top of some width blurred by a Gaussian (a pure
Gaussian with zero width), and integrates to 1.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import ndtr
from jax.typing import ArrayLike

from anri.maths.utils import ramp_integral, ramp_integral2


@jax.jit
def beam_basis(k_in_lab: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""Return unit vectors along a beam and across it, horizontally and vertically, in the lab frame.

    Horizontal is perpendicular to the beam and to lab z (the untilted omega axis); vertical is perpendicular to
    the beam and to horizontal. For a beam along lab x they are lab y and lab z. Beam divergence (``ky``, ``kz``)
    and polarisation are defined along these directions, so they follow the beam wherever it points.

    Parameters
    ----------
    k_in_lab
        [3] Direction of the incoming beam (need not be normalised; must not be vertical)

    Returns
    -------
    k_hat: jax.Array
        [3] Unit vector along the beam
    e_h: jax.Array
        [3] Horizontal unit vector across the beam, :math:`\hat{z} \times \hat{k}` normalised
    e_v: jax.Array
        [3] Vertical unit vector across the beam, :math:`\hat{k} \times \hat{e}_h`
    """
    k_hat = k_in_lab / jnp.linalg.norm(k_in_lab)
    e_h = jnp.cross(jnp.array([0.0, 0.0, 1.0], dtype=k_hat.dtype), k_hat)
    e_h = e_h / jnp.linalg.norm(e_h)
    return k_hat, e_h, jnp.cross(k_hat, e_h)


@jax.jit
def beam_offsets(pos_lab: jax.Array, k_in_lab: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    r"""Return where a lab point sits relative to the beam's centre line, which passes through the lab origin.

    Parameters
    ----------
    pos_lab
        [3] Point in the lab frame
    k_in_lab
        [3] Direction of the incoming beam (need not be normalised; must not be vertical)

    Returns
    -------
    across: jax.Array
        Distance across the beam, horizontally (along :math:`\hat{e}_h` of :func:`beam_basis`)
    height: jax.Array
        Height of the point above the beam's centre line, measured vertically (along lab z)
    rise: jax.Array
        Height of the beam's centre line at the point's horizontal position: ``pos_lab[2] - height``. A beam
        tilted by :math:`\alpha` out of the horizontal plane rises by :math:`\tan\alpha` per unit of horizontal
        distance along it.
    cos_alpha: jax.Array
        Cosine of the beam's tilt out of the horizontal plane
    """
    k, e_h, _ = beam_basis(k_in_lab)
    cos_alpha = jnp.hypot(k[0], k[1])
    along = (pos_lab[0] * k[0] + pos_lab[1] * k[1]) / cos_alpha  # horizontal distance along the beam
    rise = k[2] / cos_alpha * along
    return pos_lab @ e_h, pos_lab[2] - rise, rise, cos_alpha


_TWO = (1.0, -1.0)  # P(x_0) - P(x_1)
_FOUR = (1.0, -1.0, -1.0, 1.0)  # :eq:`int-chord`'s four terms


def _edge_sum(k: int, y: jax.Array, c: tuple, exact: ArrayLike, sigma: ArrayLike) -> jax.Array:
    """sum_i c_i R_k(y_i) over axis 0, for one blurred edge: R_0 = Phi(y / sigma), R_1 and R_2 its ramp integrals.

    Each R_k is taken at -|y_i|, where it is a tail, plus its polynomial part at y_i > 0 (:eq:`int-ramp-even`:
    R_0(y) = 1 - R_0(-y), R_1(y) = y + R_1(-y), R_2(y) = (y^2 + sigma^2) / 2 - R_2(-y)). The c_i annihilate the
    polynomials of degree below k, so when every point is past the edge their parts sum to ``exact``, the closed
    form of sum_i c_i y_i^k / k!; otherwise the points straddle the edge and the parts are small. Both selects have
    exact branches, so derivatives of every order are right at y = 0.
    """
    pos = y > 0
    yn = jnp.where(pos, -y, y)
    if k == 0:
        r, q, sign = ndtr(yn / sigma), jnp.ones_like(y), -1.0
    elif k == 1:
        r, q, sign = ramp_integral(yn, sigma), y, 1.0
    else:
        r, q, sign = ramp_integral2(yn, sigma), 0.5 * (y**2 + sigma**2), -1.0
    c = jnp.asarray(c, y.dtype).reshape((-1,) + (1,) * (y.ndim - 1))
    tails = jnp.sum(c * jnp.where(pos, sign * r, r), axis=0)
    poly = jnp.sum(c * jnp.where(pos, q, 0.0), axis=0)
    return tails + jnp.where(jnp.all(pos, axis=0), exact, poly)


def _profile_sum(k: int, x: jax.Array, c: tuple, exact: ArrayLike, width: ArrayLike, sigma: ArrayLike) -> jax.Array:
    """sum_i c_i P_k(x_i) over axis 0 for the beam profile: P_1 its cumulative distribution, P_2 its integral.

    Edge by edge (:eq:`int-ramp-even`): a flat top of ``width`` is its two blurred edges,
    P_k(x) = [R_k(x + w/2) - R_k(x - w/2)] / w, and a Gaussian (a width below 0.01 sigma) one, P_k = R_{k-1}. The c_i
    must annihilate the polynomials of degree below k, and ``exact`` is sum_i c_i x_i^k / k! (the flat top's edges'
    polynomial parts; the Gaussian's are 0). No term is larger than the points' spread about an edge: evaluated whole,
    P_2 is ~w/8 inside a wide flat top and the sum would cancel it.
    """
    x, width, sigma = jnp.asarray(x), jnp.asarray(width), jnp.asarray(sigma)
    gauss = width < 0.01 * sigma
    w = jnp.where(gauss, 1.0, width)  # double-where: no NaN gradients from either branch
    flat = (_edge_sum(k, x + w / 2, c, exact, sigma) - _edge_sum(k, x - w / 2, c, exact, sigma)) / w
    return jnp.where(gauss, _edge_sum(k - 1, x, c, 0.0, sigma), flat)


def chord_weight(
    u: ArrayLike, omega: ArrayLike, voxel_size: ArrayLike, sigma: ArrayLike, width: ArrayLike
) -> jax.Array:
    """Beam profile integrated over a square voxel, per unit height, for a beam along lab x.

    The voxel is a square of side ``voxel_size`` rotated by ``omega`` (degrees) and ``u`` across the beam's centre
    (lab y). Its chord along the beam, as a function of lab y, is a trapezoid of area ``voxel_size**2``.

    :eq:`int-chord`, at u <= 0 (the weight is even in u, :eq:`int-even`), each profile sum edge by edge
    (:func:`_profile_sum`, :eq:`int-ramp-even`), so no term is larger than the voxel. Near
    omega = 0, 90, ... the trapezoid's half-widths a and b meet and its four-term difference cancels, losing
    ~eps x (a + sigma)^2 / (a - b): below (a - b) = 2.5 sigma (float32) or 0.5 sigma (float64) the weight is the mean of the box
    over [b, a] by 6-point Gauss-Legendre instead (:eq:`int-chord-mean`), analytic in a and b: there its error and
    that of its first two omega derivatives are below the four-term form's rounding (the beam fold takes two).
    Double-where so neither branch produces NaN gradients.
    """
    u = jnp.asarray(u)
    u = jnp.where(u > 0, -u, u)  # not -|u|: its second derivative at 0 would be 0
    c = jnp.abs(jnp.cos(jnp.radians(omega)))
    s = jnp.abs(jnp.sin(jnp.radians(omega)))
    a = 0.5 * voxel_size * (c + s)  # half-width of the trapezoid at its base
    b = 0.5 * voxel_size * jnp.abs(c - s)  # half-width at its top
    height = voxel_size**2 / (a + b)

    dtype = jnp.result_type(a)
    near = (a - b) < (0.5 if jnp.finfo(dtype).eps < 1e-10 else 2.5) * sigma
    ab = jnp.where(near, 1.0, a - b)
    four = _profile_sum(2, jnp.stack([u + a, u + b, u - b, u - a]), _FOUR, (a - b) * (a + b), width, sigma)
    trapezoid = height / ab * four
    nodes, weights = (
        np.asarray(x, dtype).reshape((6,) + (1,) * jnp.ndim(a)) for x in np.polynomial.legendre.leggauss(6)
    )
    t = 0.5 * (a + b) + 0.5 * (a - b) * nodes  # [6, ...] the nodes in [b, a]
    mass = _profile_sum(1, jnp.stack([u + t, u - t]), _TWO, 2 * t, width, sigma)  # the profile over [u - t, u + t]
    box_mean = height * jnp.sum(0.5 * weights * mass, axis=0)
    return jnp.where(near, box_mean, trapezoid)


@partial(jax.jit, static_argnames="shape")
def chord_table(u_max: float, shape: tuple[int, int], voxel_size: float, sigma: float, width: float) -> jax.Array:
    """:func:`chord_weight` on a grid for :func:`chord_lookup`: u from -u_max to 0, omega from 0 to 45 degrees.

    Parameters
    ----------
    u_max
        Largest offset across the beam to be read
    shape
        (n_u, n_omega) points, each at least 2
    voxel_size, sigma, width
        See :func:`chord_weight`

    Returns
    -------
    jax.Array
        [n_u, n_omega] the weights, float32
    """
    u = jnp.linspace(-u_max, 0.0, shape[0], dtype=jnp.float32)
    om = jnp.linspace(0.0, 45.0, shape[1], dtype=jnp.float32)
    return chord_weight(u[:, None], om[None, :], voxel_size, sigma, width)


def chord_lookup(table: jax.Array, u_max: ArrayLike, u: ArrayLike, omega: ArrayLike) -> jax.Array:
    """:func:`chord_weight` read bilinearly from :func:`chord_table` (:eq:`idx-chord-table`).

    The weight is even in u (:eq:`int-even`) and depends on omega through ``|cos omega|`` and ``|sin omega|``: period 90
    degrees, symmetric about 45. So u is read at ``-|u|`` (clipped to -u_max) and omega folded into [0, 45].

    Parameters
    ----------
    table
        [n_u, n_omega] from :func:`chord_table`
    u_max
        Its u range
    u, omega
        Offset across the beam and the voxel's angle to it (degrees), broadcast together

    Returns
    -------
    jax.Array
        The interpolated weight
    """
    n_u, n_o = table.shape
    x = (jnp.clip(-jnp.abs(u) / u_max, -1.0, 0.0) + 1.0) * (n_u - 1)
    t = jnp.mod(omega, 90.0)
    y = jnp.minimum(t, 90.0 - t) * ((n_o - 1) / 45.0)
    i = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, n_u - 2)
    j = jnp.clip(jnp.floor(y).astype(jnp.int32), 0, n_o - 2)
    fx, fy = x - i, y - j
    top = (1 - fy) * table[i, j] + fy * table[i, j + 1]
    bottom = (1 - fy) * table[i + 1, j] + fy * table[i + 1, j + 1]
    return (1 - fx) * top + fx * bottom


def chord_table_error(
    u_max: float, shape: tuple[int, int], voxel_size: float, sigma: float, width: float
) -> tuple[float, float]:
    """Bound on ``|chord_lookup - chord_weight|`` (:eq:`idx-chord-table`, without its Delta y / v^2), from each direction.

    Parameters
    ----------
    u_max, shape, voxel_size, sigma, width
        See :func:`chord_table`

    Returns
    -------
    (float, float)
        The bound's terms in u and in omega
    """
    phi0, phi1 = 1.0 / np.sqrt(2.0 * np.pi), np.exp(-0.5) / np.sqrt(2.0 * np.pi)
    p1 = 2.0 * phi0 / sigma
    p2 = 4.0 * phi1 / sigma**2
    if width > 0:
        p1 = min(p1, 2.0 / width)
        p2 = min(p2, 4.0 * phi0 / (sigma * width))
    h_u = u_max / (shape[0] - 1)
    h_o = np.radians(45.0) / (shape[1] - 1)
    v = voxel_size
    return h_u**2 / 8 * np.sqrt(2.0) * v * p2, h_o**2 / 8 * (v**3 / np.sqrt(2.0) * p2 + v**2 * p1)


def beam_weight(pos_lab: jax.Array, omega: ArrayLike, geom: dict) -> jax.Array:
    """How much of a voxel the beam illuminates: its profile integrated over the voxel.

    The beam's profile across it, horizontally (``geom["width_beam"]``, ``geom["sig_beam"]``) and vertically
    (``geom["width_beam_v"]``, ``geom["sig_beam_v"]``), is a flat top of that width blurred by a Gaussian of that
    standard deviation, and integrates to 1: a wider beam spreads the same flux. A voxel is a square of side
    ``geom["voxel_size"]`` in the sample xy plane, rotated by ``omega``, centred at ``pos_lab``, and either:

    - a column (2D map, ``geom["voxel_3d"]`` false): the whole vertical profile crosses it, so it integrates out;
      a beam tilted by ``alpha`` out of the horizontal plane travels ``1 / cos(alpha)`` further through it.
    - a cube (3D map): the vertical profile is integrated over the cube's height, measured vertically. For a
      tilted beam this treats the horizontal and vertical directions separately, which is exact only when it is
      horizontal.

    A beam at ``psi`` from lab x in the horizontal plane sees the voxel rotated by ``omega - psi``.

    Parameters
    ----------
    pos_lab
        [3] Lab position of the voxel's centre (in that frame, with its dty)
    omega
        Omega angle (degrees)
    geom
        Geometry dict, see :func:`anri.fwd.render.render_row`
    """
    k = beam_basis(geom["k_in_lab"])[0]
    u, dz, _, cos_alpha = beam_offsets(pos_lab, geom["k_in_lab"])
    size = geom["voxel_size"]
    psi = jnp.degrees(jnp.arctan2(k[1], k[0]))
    w = chord_weight(u, omega - psi, size, geom["sig_beam"], geom["width_beam"]) / cos_alpha
    sig_v = jnp.where(geom["voxel_3d"], geom["sig_beam_v"], 1.0) / cos_alpha  # unused for columns
    width_v = geom["width_beam_v"] / cos_alpha
    dz = jnp.where(dz > 0, -dz, dz)  # the cube's share is even in dz (:eq:`int-even`): at dz <= 0, no 1 - 1
    v = _profile_sum(1, jnp.stack([dz + size / 2, dz - size / 2]), _TWO, size, width_v, sig_v)
    return w * jnp.where(geom["voxel_3d"], v, 1.0)
