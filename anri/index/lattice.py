"""Each phase's lattice from the whole scan's powder pattern (docs/source/theory/lattice.rst).

:func:`lines` lists a phase's lines, :func:`model` is the pattern (lat-model), and :func:`fit` fits every phase's
lattice, line widths and areas and a background to a ``powder`` stage's pattern by least squares. The stage is
:func:`anri.index.stages.stage_lattice`.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf
from jax.typing import ArrayLike

from anri.crystal.lattice import metric_basis
from anri.crystal.structure import B_matrix, reflections, symmetry_matrices
from anri.maths.utils import float64

KMAX = 6  # the most free lattice parameters (triclinic)
LEVELS = (8.0, 4.0, 2.0, 1.0)  # the start's widths, in units of the width option (lattice.rst, starting point)
MAX_ITER = 200  # Levenberg-Marquardt iterations per fit, at most
TOL = 1e-4  # converged when chi^2 is to fall by at most this x chi^2 per degree of freedom: a percent of an esd


def lines(lattice: ArrayLike, space_group: int, wavelength: float, tth_max: float) -> dict:
    """List a phase's lines up to a 2theta (lat-metric): reflections with the same ``q`` are one line.

    Parameters
    ----------
    lattice
        [6] a, b, c (angstrom), alpha, beta, gamma (degrees)
    space_group
        1 to 230, in the setting its number has (:func:`anri.crystal.structure.check_setting`)
    wavelength
        Angstrom
    tth_max
        Largest 2theta (degrees), at this lattice

    Returns
    -------
    dict
        "basis" [k, 3, 3] (:func:`anri.crystal.lattice.metric_basis`), "p" [k] (the lattice's coordinates in it),
        "hkl" [L, 3] (each line's first reflection by d*, h, k, l), "multiplicity" [L] and "q" [L, k], the lines in
        order of 2theta
    """
    sym = symmetry_matrices(space_group)
    X = metric_basis(sym)
    k = len(X)
    n = len(np.unique(np.rint(sym[:, :3, :3]).astype(np.int64), axis=0))
    B = B_matrix(lattice)
    Gs = B.T @ B
    p, *_ = np.linalg.lstsq(X.reshape(k, 9).T, Gs.ravel(), rcond=None)
    off = np.abs(np.einsum("k,kij->ij", p, X) - Gs).max()
    if off > 1e-6 * np.abs(Gs).max():
        raise ValueError(
            f"lattice {np.ravel(lattice).tolist()} is not one space group {space_group} allows (off by {off:.3g})"
        )
    dsmax = 2.0 * np.sin(np.radians(min(float(tth_max), 179.9)) / 2.0) / wavelength
    hkl = reflections(lattice, space_group, wavelength, dsmax)["hkl"]
    qn = np.rint(np.einsum("ni,kij,nj->nk", hkl, X * n, hkl)).astype(np.int64)  # n q: integers
    _, first, count = np.unique(qn, axis=0, return_index=True, return_counts=True)
    order = np.argsort(first)  # reflections come sorted by d*
    first, count = first[order], count[order]
    return {"basis": X, "p": p, "hkl": hkl[first], "multiplicity": count, "q": qn[first] / n}


@jax.jit
def two_theta(p: ArrayLike, q: ArrayLike, wavelength: float) -> jax.Array:
    """Return lines' 2theta (degrees) from a phase's metric coordinates (lat-tth, lat-metric).

    Parameters
    ----------
    p
        [..., k] metric coordinates (:func:`lines`'s "p")
    q
        [..., k] each line's q
    wavelength
        Angstrom

    Returns
    -------
    jax.Array
        [...] 2theta (degrees)
    """
    ds2 = jnp.sum(jnp.asarray(q) * jnp.asarray(p), -1)
    return 2.0 * jnp.degrees(jnp.arcsin(0.5 * wavelength * jnp.sqrt(ds2)))


def chebyshev(x: ArrayLike, n: int) -> jax.Array:
    """Return the Chebyshev polynomials T_0 ... T_n at x in [-1, 1], as [len(x), n + 1]."""
    x = jnp.asarray(x)
    T = [jnp.ones_like(x), x]
    for _ in range(n - 1):
        T.append(2.0 * x * T[-1] - T[-2])
    return jnp.stack(T[: n + 1], -1)


@jax.jit
def model(lo: ArrayLike, step: float, centre: ArrayLike, sigma: ArrayLike, area: ArrayLike, T: ArrayLike,
          coef: ArrayLike) -> jax.Array:  # fmt: skip
    """Return the pattern's mean in each bin (lat-model): Gaussian lines integrated over the bins, plus a background.

    Parameters
    ----------
    lo, step
        [N] the bins' lower edges and their width (degrees 2theta)
    centre, sigma, area
        [L] each line's 2theta, standard deviation (degrees) and area (intensity x degrees)
    T, coef
        [N, J + 1] the background's Chebyshev polynomials at the bins (:func:`chebyshev`), [J + 1] their coefficients

    Returns
    -------
    jax.Array
        [N] the mean intensity in each bin
    """
    s = jnp.sqrt(2.0) * jnp.asarray(sigma)
    lo = jnp.asarray(lo)[:, None]
    prof = 0.5 * (erf((lo + step - centre) / s) - erf((lo - centre) / s)) / step
    return prof @ jnp.asarray(area) + jnp.asarray(T) @ jnp.asarray(coef)


# ------------------------------------------------------------------------------------------------------------ the fit
# The parameters are one vector: P [n_phase, KMAX] (metric coordinates, zero beyond each phase's k), W [n_phase, 2]
# (s0, w: sigma^2 = s0^2 + w tan^2 theta), A [L] (areas), C [J + 1] (background), D [L] (line offsets, zero but in the line-strain fit).


def _split(x: jax.Array, n_ph: int, n_l: int) -> tuple:
    i = n_ph * KMAX
    P = x[:i].reshape(n_ph, KMAX)
    W = x[i : i + 2 * n_ph].reshape(n_ph, 2)
    i += 2 * n_ph
    return P, W, x[i : i + n_l], x[i + n_l : -n_l], x[-n_l:]


def _lines_at(x: jax.Array, d: dict) -> tuple:
    """Each line's centre and width at the parameters x."""
    n_ph, n_l = d["W0"].shape[0], d["q"].shape[0]
    P, W, A, C, D = _split(x, n_ph, n_l)
    centre = two_theta(P[d["phase"]], d["q"], d["wavelength"]) + D
    W = W[d["phase"]]
    sigma = jnp.sqrt(W[:, 0] ** 2 + W[:, 1] * jnp.tan(jnp.radians(centre) / 2.0) ** 2)  # NaN if negative: refused
    return centre, sigma, A, C


def _residual(x: jax.Array, d: dict) -> jax.Array:
    centre, sigma, A, C = _lines_at(x, d)
    return (d["y"] - model(d["lo"], d["step"], centre, sigma, A, d["T"], C)) / d["sigma"]


@partial(jax.jit, static_argnames=("free", "max_iter"))
def _lm(x: jax.Array, d: dict, free: tuple, max_iter: int, tol: float) -> tuple:
    """Levenberg-Marquardt over the parameters ``free`` (indices into x), the others held.

    Converged when the Gauss-Newton decrease still to come, g^T (J^T J)^-1 g, is at most ``tol`` chi^2 / (N - m).
    """
    idx = jnp.asarray(free)

    def res_free(z: jax.Array, x: jax.Array) -> jax.Array:
        return _residual(x.at[idx].set(z), d)

    def body(s: tuple) -> tuple:
        x, mu, c, it, _ = s
        r = _residual(x, d)
        J = jax.jacfwd(res_free)(x[idx], x)
        A, g = J.T @ J, J.T @ r
        dA = jnp.maximum(jnp.diag(A), 1e-12 * jnp.max(jnp.diag(A)))
        left = g @ jnp.linalg.solve(A + 1e-12 * jnp.diag(dA), g)  # chi^2 still to fall, in the quadratic model
        dz = -jnp.linalg.solve(A + mu * jnp.diag(dA), g)
        xn = x.at[idx].add(dz)
        rn = _residual(xn, d)
        cn = rn @ rn
        conv = left <= tol * c / (r.shape[0] - len(free))
        ok = jnp.isfinite(cn) & (cn < c) & ~conv
        done = conv | (mu > 1e16)
        return jnp.where(ok, xn, x), jnp.where(ok, mu * 0.3, mu * 10.0), jnp.where(ok, cn, c), it + 1, done

    r0 = _residual(x, d)
    s = (x, jnp.asarray(1e-3, x.dtype), r0 @ r0, 0, jnp.asarray(False))
    x, _, c, it, done = jax.lax.while_loop(lambda s: (~s[4]) & (s[3] < max_iter), body, s)
    return x, c, it, done


@partial(jax.jit, static_argnames=("free",))
def _covariance(x: jax.Array, d: dict, free: tuple) -> tuple:
    """chi^2 and the covariance (J^T J)^-1 chi^2 / (N - m) of the free parameters."""
    idx = jnp.asarray(free)
    J = jax.jacfwd(lambda z: _residual(x.at[idx].set(z), d))(x[idx])
    r = _residual(x, d)
    c = r @ r
    return c, jnp.linalg.pinv(J.T @ J) * c / (r.shape[0] - len(free))


@jax.jit
def _scale_scan(x: jax.Array, d: dict, ph: int, scales: jax.Array, lin: jax.Array) -> jax.Array:
    """chi^2 at each scale of phase ``ph`` (p -> p / s^2), the areas and background solved linearly at each."""
    n_ph = d["W0"].shape[0]

    def one(s: jax.Array) -> jax.Array:
        P = x[: n_ph * KMAX].reshape(n_ph, KMAX)
        xs = x.at[: n_ph * KMAX].set(P.at[ph].divide(s**2).ravel()).at[lin].set(0.0)
        r0 = _residual(xs, d)
        M = -jax.jacfwd(lambda z: _residual(xs.at[lin].set(z), d))(xs[lin])  # the design matrix (r is linear in z)
        z, *_ = jnp.linalg.lstsq(M, r0)
        r = r0 - M @ z
        return r @ r

    return jax.lax.map(one, scales)


def _lattice_of(p: jax.Array, X: jax.Array) -> jax.Array:
    """Lattice parameters from metric coordinates: G = (sum p_k X_k)^-1, then a, b, c and the angles."""
    G = jnp.linalg.inv(jnp.einsum("k,kij->ij", p, X))
    a, b, c = jnp.sqrt(jnp.diag(G))
    cosines = jnp.array([G[1, 2] / (b * c), G[0, 2] / (a * c), G[0, 1] / (a * b)])
    return jnp.concatenate([jnp.array([a, b, c]), jnp.degrees(jnp.arccos(jnp.clip(cosines, -1.0, 1.0)))])


def fit(tth: ArrayLike, y: ArrayLike, sigma: ArrayLike, phases: dict, wavelength: float, width: float = 0.01,
        scale_range: float = 0.02, background: int = 2, isolation: float = 4.0, max_iter: int = MAX_ITER,
        log: Callable = print) -> dict:  # fmt: skip
    """Fit each phase's lattice to a powder pattern (lattice.rst): a scale grid, widths coarse to fine, then all free.

    Parameters
    ----------
    tth, y, sigma
        [N] the fitted bins' centres (degrees 2theta, evenly spaced but for gaps), intensities and esds
    phases
        name -> :func:`lines` of the phase (at its starting lattice), with its "lattice" [6]
    wavelength
        Angstrom
    width
        The lines' starting standard deviation (degrees 2theta); the start's widths are multiples of it (LEVELS)
    scale_range
        Each phase's scale is searched over 1 +- this
    background
        Degree of the Chebyshev background
    isolation
        Lines farther than this many widths from every other line, with an area above 3 esds, get their own position,
        for their line strain
    max_iter
        Levenberg-Marquardt iterations per fit, at most
    log
        Progress messages

    Returns
    -------
    dict
        "phases": name -> "lattice" [6], "lattice_esd" [6], "lattice_start" [6], "scale" (the grid's), "p" [k],
        "widths" [2] (s0 in degrees, w in degrees squared) and their "widths_esd", and its lines: "hkl" [L, 3], "multiplicity", "tth",
        "sigma", "area", "area_esd", "isolated", "tth_free", "strain", "strain_esd" (NaN where not isolated);
        "mu" [N] (the model), "background" [N], "chi2", "n_free", "steps" (each fit's name, iterations, converged)
    """
    with float64():
        return _fit(tth, y, sigma, phases, wavelength, width, scale_range, background, isolation, max_iter, log)


def _fit(tth: ArrayLike, y: ArrayLike, sigma: ArrayLike, phases: dict, wavelength: float, width: float,
         scale_range: float, background: int, isolation: float, max_iter: int, log: Callable) -> dict:  # fmt: skip
    tth = np.asarray(tth, float)
    step = float(np.min(np.diff(tth)))
    lo_t, hi_t = tth[0] - step / 2, tth[-1] + step / 2
    names = list(phases)
    n_ph = len(names)
    rows, P0 = [], np.zeros((n_ph, KMAX))
    for i, n in enumerate(names):
        ph = phases[n]
        k = len(ph["p"])
        P0[i, :k] = ph["p"]
        t = np.asarray(two_theta(ph["p"], ph["q"], wavelength))
        margin = scale_range * t + 3 * LEVELS[0] * width
        use = (t + margin > lo_t) & (t - margin < hi_t)
        inside = (t > lo_t) & (t < hi_t)
        r = np.linalg.matrix_rank(ph["q"][inside]) if inside.any() else 0
        if r < k:
            raise ValueError(f"phase {n}: its lines between {lo_t:.3f} and {hi_t:.3f} deg determine {r} of its {k} "
                             f"lattice parameters")  # fmt: skip
        for j in np.flatnonzero(use):
            rows.append((i, j, np.pad(ph["q"][j], (0, KMAX - k))))
    phase = np.array([r[0] for r in rows])
    n_l = len(rows)
    T = chebyshev(2.0 * (tth - lo_t) / (hi_t - lo_t) - 1.0, background)
    d = {"y": jnp.asarray(y, float), "sigma": jnp.asarray(sigma, float), "lo": jnp.asarray(tth - step / 2),
         "step": step, "T": T, "q": jnp.asarray(np.array([r[2] for r in rows])), "phase": jnp.asarray(phase),
         "wavelength": float(wavelength), "W0": jnp.zeros((n_ph, 2))}  # fmt: skip
    n_c = background + 1
    iP = tuple(i * KMAX + j for i, n in enumerate(names) for j in range(len(phases[n]["p"])))
    iW = tuple(n_ph * KMAX + i for i in range(2 * n_ph))
    iA = tuple(n_ph * KMAX + 2 * n_ph + j for j in range(n_l))
    iC = tuple(iA[-1] + 1 + j for j in range(n_c))
    iD0 = iC[-1] + 1

    def pack(P: np.ndarray, W: np.ndarray) -> jax.Array:
        return jnp.concatenate([jnp.asarray(P).ravel(), jnp.asarray(W).ravel(), jnp.zeros(2 * n_l + n_c)])

    def widths(level: float) -> np.ndarray:
        return np.tile([level * width, 0.0], (n_ph, 1))

    steps = []

    def run(x: jax.Array, free: tuple, name: str, start: bool = False) -> jax.Array:
        x, c, it, done = _lm(x, d, free, max_iter, TOL)
        steps.append((name, int(it), bool(done)))
        cap = " (at the cap: a start only)" if start else " (NOT converged: raise max_iter)"
        log(f"  {name}: chi2 {float(c):.6g} after {int(it)} iterations" + ("" if bool(done) else cap))
        return x

    # the start: each phase's scale on a grid, at the coarsest width, areas and background solved linearly
    lin = jnp.asarray(iA + iC)
    x = pack(P0, widths(LEVELS[0]))
    x = run(x, iA + iC, f"areas at the starting lattices, width {LEVELS[0] * width:g} deg", start=True)
    best = {}
    t_max = min(hi_t, float(np.max(np.asarray(two_theta(P0[phase], d["q"], wavelength)))))
    ds = LEVELS[0] * width / (2.0 * t_max)  # the outermost line moves by half the coarse width per step
    scales = np.arange(1.0 - scale_range, 1.0 + scale_range + ds / 2, ds)
    for i, n in enumerate(names):
        chi = np.asarray(_scale_scan(x, d, i, jnp.asarray(scales), lin))
        s = float(scales[int(np.argmin(chi))])
        best[n] = s
        P = np.array(x[: n_ph * KMAX]).reshape(n_ph, KMAX)
        P[i] /= s**2
        x = x.at[: n_ph * KMAX].set(jnp.asarray(P.ravel()))
        log(f"  {n}: scale {s:.5f} of the starting lattice ({len(scales)} on the grid; chi2 {chi.min():.6g})")
        if abs(s - 1.0) > scale_range - ds:
            log(f"  {n}: the best scale is at the grid's edge: widen scale_range")
    for level in LEVELS:
        x = x.at[jnp.asarray(iW)].set(jnp.asarray(widths(level).ravel()))
        x = run(x, iP + iA + iC, f"lattices at width {level * width:g} deg", start=level != LEVELS[-1])
    W = np.tile([width, 0.0], (n_ph, 1))
    x = run(x.at[jnp.asarray(iW)].set(jnp.asarray(W.ravel())), iP + iW + iA + iC, "lattices and widths")
    free = iP + iW + iA + iC
    chi2, cov = _covariance(x, d, free)
    cov = np.asarray(cov)
    var = dict(zip(free, np.diag(cov)))
    pos = {f: i for i, f in enumerate(free)}
    centre, sig, A, C = (np.asarray(v) for v in _lines_at(x, d))
    mu = np.asarray(model(d["lo"], step, centre, sig, A, T, C))

    # line strains: isolated lines get their own position, the lattices held
    gap = np.abs(centre[:, None] - centre[None, :]) / np.maximum(sig[:, None], sig[None, :])
    np.fill_diagonal(gap, np.inf)
    a_esd = np.sqrt(np.diag(cov)[[pos[i] for i in iA]])
    iso = (gap.min(1) > isolation) & (centre - 3 * sig > lo_t) & (centre + 3 * sig < hi_t) & (A > 3 * a_esd)
    iD = tuple(iD0 + j for j in np.flatnonzero(iso))
    tth_free = np.full(n_l, np.nan)
    strain, strain_esd = np.full(n_l, np.nan), np.full(n_l, np.nan)
    if iD:
        free_s = iW + iA + iC + iD
        xs = run(x, free_s, f"line positions of {len(iD)} isolated lines")
        _, cov_s = _covariance(xs, d, free_s)
        off = np.asarray(xs)[list(iD)]
        esd = np.sqrt(np.diag(np.asarray(cov_s))[[free_s.index(i) for i in iD]])
        th = np.radians(centre[iso]) / 2
        tf = th + np.radians(off) / 2
        tth_free[iso] = centre[iso] + off
        strain[iso] = np.sin(th) / np.sin(tf) - 1.0
        strain_esd[iso] = np.sin(th) * np.cos(tf) / np.sin(tf) ** 2 * np.radians(esd) / 2

    out: dict = {"phases": {}, "mu": mu, "background": np.asarray(T @ C), "chi2": float(chi2), "n_free": len(free),
                 "steps": steps}  # fmt: skip
    xa = np.asarray(x)
    for i, n in enumerate(names):
        ph = phases[n]
        k = len(ph["p"])
        p = xa[i * KMAX : i * KMAX + k]
        X = jnp.asarray(ph["basis"])
        Jl = np.asarray(jax.jacfwd(_lattice_of)(jnp.asarray(p), X))
        idx = [pos[i * KMAX + j] for j in range(k)]
        cp = cov[np.ix_(idx, idx)]
        lat = np.asarray(_lattice_of(jnp.asarray(p), X))
        esd = np.sqrt(np.diag(Jl @ cp @ Jl.T))  # zero (to rounding) for the parameters the space group fixes
        start = np.asarray(ph["lattice"], float)
        fixed = (esd <= 1e-9 * np.abs(lat)) & (np.abs(lat - start) <= 1e-9 * np.abs(start))
        lat = np.where(fixed, start, lat)  # the angles the group fixes, as the CIF gives them, not 120.00000000000001
        sel = phase == i
        w_idx = [n_ph * KMAX + 2 * i, n_ph * KMAX + 2 * i + 1]
        out["phases"][n] = {
            "lattice": lat, "lattice_esd": np.where(fixed, 0.0, esd),
            "lattice_start": np.asarray(ph["lattice"], float), "scale": best[n], "p": p,
            "widths": np.array([abs(xa[w_idx[0]]), xa[w_idx[1]]]), "widths_esd": np.sqrt([var[j] for j in w_idx]),
            "hkl": ph["hkl"][[r[1] for r in rows if r[0] == i]],
            "multiplicity": ph["multiplicity"][[r[1] for r in rows if r[0] == i]],
            "tth": centre[sel], "sigma": sig[sel], "area": A[sel], "area_esd": a_esd[sel],
            "isolated": iso[sel], "tth_free": tth_free[sel], "strain": strain[sel], "strain_esd": strain_esd[sel],
        }  # fmt: skip
    return out
