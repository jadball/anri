r"""JAX-based crystallographic utilities.

This file may look a bit stupid - these are all very fundamental conversions with simple mathematics.
However, I feel it is important to have a single authoritative source for crystallographic conversion functions.
These can be tested against Dans_Diffraction and ImageD11 etc too.

I have deliberately avoided defining the direct matrix $\matr{A}$, because you have to make a choice about how it aligns to $\matr{B}$.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.maths.utils import inv3


@jax.jit
def lpars_to_mt(lpars: jax.Array) -> jax.Array:
    r"""Convert lattice parameters to metric tensor.

    Parameters
    ----------
    lpars
        [6] Lattice parameters (a,b,c,alpha,beta,gamma) with angles in degrees

    Returns
    -------
    mt: jax.Array
        [3,3] metric tensor

    Notes
    -----
    From IUCr dictionary [1]_
    $$
    \tens{G_{ij}} =
    \begin{bmatrix}
    \vec{a} \cdot \vec{a} & \vec{a} \cdot \vec{b} & \vec{a} \cdot \vec{c} \\
    \vec{b} \cdot \vec{a} & \vec{b} \cdot \vec{b} & \vec{b} \cdot \vec{c} \\
    \vec{c} \cdot \vec{a} & \vec{c} \cdot \vec{b} & \vec{c} \cdot \vec{c}
    \end{bmatrix}
    $$

    From the general dot product definition: $\vec{a} \cdot \vec{b} = \abs{\vec{a}}\abs{\vec{b}}\cos\theta$

    Handily, we always know the angles between the basis vectors, they are $\left(\alpha, \beta, \gamma \right)$.

    Also we know for a vector $\vec{a}$ that $\vec{a} \cdot \vec{a} = \abs{\vec{a}}^2$.

    Therefore, we can rewrite:

    $$
    \tens{G_{ij}} =
    \begin{bmatrix}
    a^2            & a b \cos\gamma & a c \cos\beta  \\
    a b \cos\gamma &            b^2 & b c \cos\alpha \\
    a c \cos\beta  & b c \cos\alpha &            c^2
    \end{bmatrix}
    $$

    References
    ----------
    .. [1] IUCr, n.d. Metric tensor. Online Dictionary of Crystallography. https://dictionary.iucr.org/Metric_tensor
    """
    a, b, c, alpha, beta, gamma = lpars
    ca = jnp.cos(jnp.radians(alpha))
    cb = jnp.cos(jnp.radians(beta))
    cg = jnp.cos(jnp.radians(gamma))
    # fmt: off
    mt = jnp.array([[     a * a, a * b * cg, a * c * cb],
                    [a * b * cg,      b * b, b * c * ca],
                    [a * c * cb, b * c * ca,      c * c]])
    # fmt: on
    return mt


@jax.jit
def mt_to_lpars(metric: jax.Array) -> jax.Array:
    r"""Convert (direct or reciprocal) metric tensor back to (direct or reciprocal) lattice parameters.

    Parameters
    ----------
    metric
        [3,3] direct or reciprocal metric tensor

    Returns
    -------
    jax.Array
        [6] Direct or reciprocal lattice parameters (a,b,c,alpha,beta,gamma) with angles in degrees
    
    Notes
    -----
    For a metric tensor $\tens{G}$ (direct or reciprocal), given:
    $$
    \tens{G} =
    \begin{bmatrix}
    a^2            & a b \cos\gamma & a c \cos\beta  \\
    a b \cos\gamma &            b^2 & b c \cos\alpha \\
    a c \cos\beta  & b c \cos\alpha &            c^2
    \end{bmatrix}
    $$
    then:
    $$
    \begin{aligned}
    a &= \sqrt{\tens{G}_{0,0}} \\
    b &= \sqrt{\tens{G}_{1,1}} \\
    c &= \sqrt{\tens{G}_{2,2}} \\
    \alpha &= \cos^{-1}{\frac{\tens{G}_{1,2}}{b c}}  \\
    \beta &= \cos^{-1}{\frac{\tens{G}_{0,2}}{a c}}   \\
    \gamma &= \cos^{-1}{\frac{\tens{G}_{0,1}}{a b}}  \\
    \end{aligned}
    $$
    """
    a, b, c = jnp.sqrt(jnp.diag(metric))
    al = jnp.degrees(jnp.arccos(metric[1, 2] / (b * c)))
    be = jnp.degrees(jnp.arccos(metric[0, 2] / (a * c)))
    ga = jnp.degrees(jnp.arccos(metric[0, 1] / (a * b)))
    return jnp.array([a, b, c, al, be, ga])


@jax.jit
def lpars_rlpars_to_B(lpars: jax.Array, rlpars: jax.Array) -> jax.Array:
    r"""Get the Busing-Levy B matrix from the direct and reciprocal lattice parameters.

    Parameters
    ----------
    lpars
        [6] Lattice parameters (a,b,c,alpha,beta,gamma) with angles in degrees
    rlpars
        [6] Reciprocal lattice parameters (a*,b*,c*,alpha*,beta*,gamma*) with angles in degrees

    Returns
    -------
    B: jax.Array
        [3,3] Reciprocal space orthogonalization matrix
    
    Notes
    -----
    For a direct space lattice:
    $$\left( a, b, c, \alpha, \beta, \gamma \right)$$
    and a reciprocal space lattice:
    $$\left( a^*, b^*, c^*, \alpha^*, \beta^*, \gamma^* \right)$$
    We can say (Busing and Levy, 1967, equation 3) [2]_:
    $$B = 
    \begin{bmatrix}
    a^* & b^* \cos{\gamma^*} &  c^* \cos{\beta^*} \\
    0   & b^* \sin{\gamma^*} & -c^* \sin{\beta^*}\cos{\alpha} \\
    0   &                  0 & \frac{1}{c}
    \end{bmatrix}
    $$

    References
    ----------
    .. [2] Busing, W.R., Levy, H.A., 1967. Angle calculations for 3- and 4-circle X-ray and neutron diffractometers.
       Acta Crystallographica 22, 457–464. https://doi.org/10.1107/S0365110X67000970
    """
    _a, _b, c, alpha, _beta, _gamma = lpars
    astar, bstar, cstar, _alphastar, betastar, gammastar = rlpars
    betastar_rad = jnp.radians(betastar)
    gammastar_rad = jnp.radians(gammastar)
    ca = jnp.cos(jnp.radians(alpha))

    # fmt: off
    B = jnp.array([[astar, bstar * jnp.cos(gammastar_rad),       cstar * jnp.cos(betastar_rad)],
                   [    0, bstar * jnp.sin(gammastar_rad), -cstar * jnp.sin(betastar_rad) * ca],
                   [    0,                               0,                             1. / c]])
    # fmt: on
    return B


@jax.jit
def mt_to_rmt(mt: jax.Array) -> jax.Array:
    r"""Convert metric tensor to reciprocal metric tensor.

    Parameters
    ----------
    mt
        [3,3] Metric tensor

    Returns
    -------
    rmt: jax.Array
        [3,3] Reciprocal metric tensor

    Notes
    -----
    $\tens{G^{ij}} = \tens{G_{ij}^{-1}}$
    """
    rmt = jnp.linalg.inv(mt)
    return rmt


@jax.jit
def rmt_to_mt(rmt: jax.Array) -> jax.Array:
    r"""Convert reciprocal metric tensor to metric tensor.

    Parameters
    ----------
    rmt
        [3,3] Reciprocal metric tensor

    Returns
    -------
    mt: jax.Array
        [3,3] Metric tensor

    Notes
    -----
    $\tens{G_{ij}} = \tens{G^{ij}^{-1}}$
    """
    mt = jnp.linalg.inv(rmt)
    return mt


@jax.jit
def B_to_rmt(B: jax.Array) -> jax.Array:
    r"""Convert the B matrix to the reciprocal metric tensor.

    Parameters
    ----------
    B
        [3,3] Reciprocal space orthogonalization matrix

    Returns
    -------
    rmt: jax.Array
        [3,3] Reciprocal metric tensor

    Notes
    -----
    $\tens{G^{ij}} = \matr{B^T} \cdot \matr{B}$
    """
    rmt = B.T @ B
    return rmt


@jax.jit
def metric_to_volume(metric: jax.Array) -> jax.Array:
    r"""Get the volume of the (direct or reciprocal space) unit cell from the (direct or reciprocal space) metric tensor.

    Parameters
    ----------
    mt
        [3,3] (direct or reciprocal space) metric tensor

    Returns
    -------
    volume: jax.Array
        [1] Volume of (direct or reciprocal space) unit cell

    Notes
    -----
    $$V = \sqrt{\abs{\tens{G}}}$$
    """
    volume = jnp.sqrt(jnp.linalg.det(metric))
    return volume


@jax.jit
def UBI_to_mt(UBI: jax.Array) -> jax.Array:
    r"""Convert from (U.B)^-1 matrix to metric tensor.

    Parameters
    ----------
    UBI
        [3,3] (U.B)^-1 matrix

    Returns
    -------
    jax.Array
        [3,3] Metric tensor

    Notes
    -----
    $$
    \begin{aligned}
    \tens{G_{ij}} &= \left(\matr{UB}\right)^{-1} \cdot \left(\left(\matr{UB}\right)^{-1}\right)^T           \\
    \tens{G_{ij}} &= \matr{B}^{-1}\matr{U}^{-1} \cdot \left(\matr{B}^{-1}\matr{U}^{-1}\right)^T            \\
    \tens{G_{ij}} &= \matr{B}^{-1}\matr{U}^{-1} \cdot \left(\matr{U}^{-1}\right)^T \left(\matr{B}^{-1}\right)^T   \\
    \tens{G_{ij}} &= \matr{B}^{-1}\matr{U}^{-1} \cdot \matr{U} \left(\matr{B}^{-1}\right)^T   \\
    \tens{G_{ij}} &= \matr{B}^{-1} \cdot \left(\matr{B}^{-1}\right)^T   \\
    \tens{G_{ij}} &= \matr{B}^{-1} \cdot \left(\matr{B}^T\right)^{-1}   \\
    \tens{G_{ij}} &= \left(\matr{B}^T \cdot \matr{B}\right)^{-1}   \\
    \tens{G_{ij}} &= \left(\tens{G^{ij}}\right)^{-1}   \\
    \end{aligned}
    $$
    """
    mt = UBI @ UBI.T
    return mt


@jax.jit
def U_B_to_UBI(U: jax.Array, B: jax.Array) -> jax.Array:
    r"""Convert an orientation and a B matrix to the (U.B)^-1 matrix.

    Parameters
    ----------
    U
        [..., 3, 3] Orientation matrices
    B
        [..., 3, 3] Reciprocal space orthogonalization matrix (broadcasts against U)

    Returns
    -------
    UBI: jax.Array
        [..., 3, 3] :math:`\left(\matr{U}\matr{B}\right)^{-1}`; NaN where U is NaN
    """
    return inv3(U @ B)


### cross-transforms for convenience


@jax.jit
def lpars_to_B(lpars: jax.Array) -> jax.Array:
    """Convert lattice parameters to B matrix (cross-transform).

    Parameters
    ----------
    lpars
        [6] Lattice parameters (a,b,c,alpha,beta,gamma) with angles in degrees

    Returns
    -------
    B: jax.Array
        [3,3] Reciprocal space orthogonalization matrix
    """
    mt = lpars_to_mt(lpars)
    rmt = mt_to_rmt(mt)
    rlpars = mt_to_lpars(rmt)
    B = lpars_rlpars_to_B(lpars, rlpars)
    return B


def allowed_hkls(hkls: ArrayLike, sym_matrices: ArrayLike, tol: float = 1e-6) -> np.ndarray:
    """Mark the reflections that are not systematically absent in a space group.

    ``h`` is absent if some operation ``(R, t)`` has ``h R = h`` and ``h . t`` not an integer: then
    ``F(h) = exp(2 pi i h . t) F(h)``, so ``F(h) = 0``. This covers lattice centring, screw axes and glide planes.

    Parameters
    ----------
    hkls
        [N, 3] reflections
    sym_matrices
        [M, 4, 4] space-group operations ``(R, t)`` on fractional coordinates, e.g.
        :func:`anri.crystal.structure.symmetry_matrices`
    tol
        Tolerance for integers

    Returns
    -------
    np.ndarray
        [N] True where the reflection is allowed
    """
    hkls, sym = np.asarray(hkls, float), np.asarray(sym_matrices, float)
    R, t = sym[:, :3, :3], sym[:, :3, 3]
    fixed = np.all(np.abs(np.einsum("ni,mij->nmj", hkls, R) - hkls[:, None, :]) < tol, -1)  # [N, M]: h R = h
    phase = np.einsum("ni,mi->nm", hkls, t)
    shifted = np.abs(phase - np.round(phase)) > tol
    return ~np.any(fixed & shifted, 1)


# the elementary symmetric matrices S_ij, in the order lat-metric takes them
_ELEMENTARY = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def metric_basis(sym_matrices: ArrayLike) -> np.ndarray:
    """Return a basis of the reciprocal metrics a space group allows (:eq:`lat-project`, :eq:`lat-metric`).

    The allowed metrics are the symmetric ``X`` with ``R X R^T = X`` for every rotation part ``R``. The group average
    ``Pi(X) = mean_R R X R^T`` maps onto them, so the projections ``Pi(S_ij)`` of the elementary symmetric matrices,
    in the order (00), (11), (22), (12), (02), (01), each kept if independent of those before it, are a basis. Their
    entries are integers over the number of distinct rotation parts ``n``.

    Parameters
    ----------
    sym_matrices
        [M, 4, 4] space-group operations (:func:`anri.crystal.structure.symmetry_matrices`)

    Returns
    -------
    np.ndarray
        [k, 3, 3] the basis: k = 1 (cubic), 2 (hexagonal, trigonal, tetragonal), 3 (orthorhombic), 4 (monoclinic),
        6 (triclinic)
    """
    R = np.unique(np.rint(np.asarray(sym_matrices, float)[:, :3, :3]).astype(np.int64), axis=0)
    out: list = []
    for i, j in _ELEMENTARY:
        S = np.zeros((3, 3), np.int64)
        S[i, j] = S[j, i] = 1
        X = np.einsum("nab,bc,ndc->ad", R, S, R)  # n Pi(S_ij), integers
        if np.linalg.matrix_rank(np.array([*out, X], float).reshape(len(out) + 1, 9)) == len(out) + 1:
            out.append(X)
    return np.array(out, float) / len(R)
