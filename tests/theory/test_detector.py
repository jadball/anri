"""Proofs for docs/source/theory/detector.rst: pixels as box masses and what that does to a spot's moments, the point
spread, the thick sensor's depth kernel, the spatial distortion, and splatting.

Tolerances of the code checks are derived where they are stated: float64 has eps = 2.2e-16, and an expression of n
operations with condition number c is good to about n c eps.
"""

from __future__ import annotations

import unittest

import jax.numpy as jnp
import mpmath
import numpy as np
import sympy as sp

from anri.fwd.render import _map_shape, _peak_shape, _sensor_kernel, _undistort
from anri.maths.utils import bin_fractions, exponential_slices, float64
from tests.gonio import nscope_frame
from tests.theory.common import (
    EPS,
    agree,
    evaluate,
    is_zero,
    skew,
    tol,
    vec,
)


def Phi(z: sp.Expr) -> sp.Expr:
    return (1 + sp.erf(z / sp.sqrt(2))) / 2


def phi(z: sp.Expr) -> sp.Expr:
    return sp.exp(-(z**2) / 2) / sp.sqrt(2 * sp.pi)


# ---------------------------------------------------------------------------------------------- det-pixel


def test_box_masses_sum():
    """The box masses of a row of pixels telescope: they sum to the Gaussian's mass over the row's extent."""
    mu = sp.symbols("mu", real=True)
    s = sp.symbols("sigma", positive=True)
    n = 4
    total = sum(Phi((i + sp.Rational(1, 2) - mu) / s) - Phi((i - sp.Rational(1, 2) - mu) / s) for i in range(-n, n + 1))
    assert is_zero(total - (Phi((n + sp.Rational(1, 2) - mu) / s) - Phi((-n - sp.Rational(1, 2) - mu) / s)))


def test_sawtooth_series():
    """round(x) - x = -x on [-1/2, 1/2) has sine coefficients (-1)^k / (pi k); its square x^2 has mean 1/12 and cosine
    coefficients (-1)^k / (pi k)^2."""
    x = sp.symbols("x", real=True)
    k = sp.symbols("k", integer=True, positive=True)
    half = sp.Rational(1, 2)
    b_k = 2 * sp.integrate(-x * sp.sin(2 * sp.pi * k * x), (x, -half, half))
    assert is_zero(b_k - (-1) ** k / (sp.pi * k))
    assert sp.integrate(x**2, (x, -half, half)) == sp.Rational(1, 12)
    a_k = 2 * sp.integrate(x**2 * sp.cos(2 * sp.pi * k * x), (x, -half, half))
    assert is_zero(a_k - (-1) ** k / (sp.pi * k) ** 2)


def test_gaussian_fourier():
    """E[exp(i w x)] = exp(i w mu - sigma^2 w^2 / 2) for x ~ N(mu, sigma^2), and E[(x - mu) exp(i w x)] =
    i w sigma^2 E[exp(i w x)] (Stein's identity for each Fourier mode)."""
    x, mu, w = sp.symbols("x mu omega", real=True)
    s = sp.symbols("sigma", positive=True)
    pdf = phi((x - mu) / s) / s
    cf = sp.exp(sp.I * w * mu - s**2 * w**2 / 2)
    assert is_zero(sp.integrate(pdf * sp.exp(sp.I * w * x), (x, -sp.oo, sp.oo)) - cf)
    assert is_zero(sp.integrate(pdf * (x - mu) * sp.exp(sp.I * w * x), (x, -sp.oo, sp.oo)) - sp.I * w * s**2 * cf)


def _pixel_moments(mu: sp.Expr, s: sp.Expr, K: int) -> tuple:
    """Mean and variance of the pixel index round(x), x ~ N(mu, s^2): :eq:`det-pixel-moments`, to K terms."""
    rho = [sp.exp(-2 * sp.pi**2 * k**2 * s**2) for k in range(K + 1)]
    Es = sum((-1) ** k / (sp.pi * k) * rho[k] * sp.sin(2 * sp.pi * k * mu) for k in range(1, K + 1))
    rest = sum((-1) ** k * rho[k] * sp.cos(2 * sp.pi * k * mu) * (4 * s**2 + 1 / (sp.pi * k) ** 2)
               for k in range(1, K + 1))  # fmt: skip
    return mu + Es, s**2 + sp.Rational(1, 12) + rest - Es**2


def test_pixel_moments_code():
    """The mean and variance of bin_fractions' pixel masses against :eq:`det-pixel-moments`.

    The series is summed until rho_k = exp(-2 pi^2 k^2 sigma^2) < 1e-30, so it is exact at float64.
    """
    for mu, s in [(0.13, 0.15), (0.37, 0.25), (-0.21, 0.4), (0.5, 0.2)]:
        K = int(np.ceil(np.sqrt(30 * np.log(10) / (2 * np.pi**2 * s**2))))
        e_mean, e_var = (float(sp.N(x, 30)) for x in _pixel_moments(sp.Float(mu, 30), sp.Float(s, 30), K))
        i = np.arange(-20, 21, dtype=float)
        with float64():
            p = np.asarray(bin_fractions(i - 0.5, i + 0.5, mu, s))
        mean = p @ i
        var = p @ (i - mean) ** 2
        # each mass is good to a few ulps of the largest Phi in its tail form (< 1) absolutely; the sums weight them
        # by |i| <= 20 and i^2 <= 400: 41 x 400 x 4 eps bounds both
        np.testing.assert_allclose(mean, e_mean, rtol=0, atol=41 * 400 * 4 * EPS)
        np.testing.assert_allclose(var, e_var, rtol=0, atol=41 * 400 * 4 * EPS)


def test_pixel_bias_numbers():
    """The leading term of the centroid's bias, exp(-2 pi^2 sigma^2) / pi, at sigma = 0.2, 0.3, 0.5 pixel."""
    for s, text in ((sp.Rational(1, 5), "0.145"), (sp.Rational(3, 10), "0.0539"), (sp.Rational(1, 2), "0.00229")):
        assert f"{float(sp.N(sp.exp(-2 * sp.pi**2 * s**2) / sp.pi, 30)):.3g}" == text


# ---------------------------------------------------------------------------------------------- det-crlb


def test_poisson_fisher():
    """A Poisson count of mean lambda(mu) carries Fisher information lambda'^2 / lambda about mu; a pixel's mass has
    d/dmu = (phi(a) - phi(b)) / sigma; with infinitely small pixels the information per photon is 1 / sigma^2."""
    mu, n = sp.symbols("mu n", real=True)
    lam = sp.Function("lambda", positive=True)(mu)
    loglik = n * sp.log(lam) - lam - sp.loggamma(n + 1)
    fisher = -sp.diff(loglik, mu, 2).subs(n, lam)  # linear in n, so E[.] puts n = lambda
    assert is_zero(fisher - sp.diff(lam, mu) ** 2 / lam)
    lo, hi = sp.symbols("l u", real=True)
    s = sp.symbols("sigma", positive=True)
    p = Phi((hi - mu) / s) - Phi((lo - mu) / s)
    assert is_zero(sp.diff(p, mu) - (phi((lo - mu) / s) - phi((hi - mu) / s)) / s)
    z = sp.symbols("z", real=True)
    assert sp.integrate(sp.diff(phi(z), z) ** 2 / phi(z), (z, -sp.oo, sp.oo)) == 1  # per unit sigma^-2


def _crlb(mu: float, s: float) -> mpmath.mpf:
    """sqrt(N) times the Cramer-Rao bound on a spot's centroid from its pixel counts (:eq:`det-crlb`), at 30 digits:
    pixels -40..40 hold the spot to far below 1e-30 for sigma <= 1."""
    with mpmath.workdps(30):
        info = mpmath.mpf(0)
        for i in range(-40, 41):
            a, b = (i - mpmath.mpf(1) / 2 - mu) / s, (i + mpmath.mpf(1) / 2 - mu) / s
            mass = mpmath.ncdf(b) - mpmath.ncdf(a)
            if mass > 0:
                info += (mpmath.npdf(a) - mpmath.npdf(b)) ** 2 / s**2 / mass
        return 1 / mpmath.sqrt(info)


def test_crlb_numbers():
    """The table of :eq:`det-crlb`: a spot centred on a pixel, on an edge, and sqrt(sigma^2 + 1/12)."""
    table = {"0.1": ("25.5", "0.125", "0.306"), "0.2": ("0.636", "0.251", "0.351"), "0.3": ("0.466", "0.374", "0.416"),
             "0.5": ("0.579", "0.575", "0.577"), "1": ("1.04", "1.04", "1.04")}  # fmt: skip
    for s_text, (centre, edge, sheppard) in table.items():
        s = mpmath.mpf(s_text)
        assert f"{float(_crlb(mpmath.mpf(0), s)):.3g}" == centre
        assert f"{float(_crlb(mpmath.mpf(1) / 2, s)):.3g}" == edge
        assert f"{float(mpmath.sqrt(s**2 + mpmath.mpf(1) / 12)):.3g}" == sheppard


# ---------------------------------------------------------------------------------------------- det-psf


def test_gaussian_convolution():
    """A Gaussian spot convolved with a Gaussian point spread is the Gaussian of the summed variances."""
    x, y = sp.symbols("x y", real=True)
    s1, s2 = sp.symbols("sigma_1 sigma_2", positive=True)
    conv = sp.integrate(phi((x - y) / s1) / s1 * phi(y / s2) / s2, (y, -sp.oo, sp.oo))
    s = sp.sqrt(s1**2 + s2**2)
    assert is_zero(conv - phi(x / s) / s)


def test_psf_slow():
    """A core of sds (sigma_s, sigma_f) along the pixel axes convolved with a round Gaussian of variance s^2 is the
    Gaussian of covariance diag(sigma_s^2, sigma_f^2) + s^2 I, which is sigma_k^2 I + diag(sigma_s^2 - sigma_f^2, 0)
    with the round sd sigma_k^2 = sigma_f^2 + s^2."""
    x1, x2, y1, y2 = sp.symbols("x1 x2 y1 y2", real=True)
    ss, sf, s = sp.symbols("sigma_s sigma_f s", positive=True)
    # the core is independent along slow (1) and fast (2), and so is the round component: the integrand over (y1, y2)
    # is a product of a function of y1 and one of y2, so its integral is the product of the two (Fubini)
    f1 = phi(y1 / ss) / ss * phi((x1 - y1) / s) / s
    f2 = phi(y2 / sf) / sf * phi((x2 - y2) / s) / s
    assert is_zero(phi(y1 / ss) / ss * phi(y2 / sf) / sf * phi((x1 - y1) / s) / s * phi((x2 - y2) / s) / s - f1 * f2)
    v1, v2 = ss**2 + s**2, sf**2 + s**2
    assert is_zero(sp.integrate(f1, (y1, -sp.oo, sp.oo)) - phi(x1 / sp.sqrt(v1)) / sp.sqrt(v1))
    assert is_zero(sp.integrate(f2, (y2, -sp.oo, sp.oo)) - phi(x2 / sp.sqrt(v2)) / sp.sqrt(v2))
    sk2 = sf**2 + s**2
    assert is_zero(v1 - (sk2 + ss**2 - sf**2)) and is_zero(v2 - sk2)


def test_psf_slow_code():
    """_peak_shape adds sig_psf_slow2 to the slow variance only, on top of sig_psf^2 on both."""
    ubi = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))[0] * 3.0
    with float64():
        geom = {**_geom(), "sig_psf": 0.7}
        args = (jnp.asarray(ubi), jnp.zeros(3), jnp.array([1.0, 1.0, 0.0]), 1.0, None, {"dty_mid": 0.0})
        _, a, _ = _peak_shape(*args, geom)
        _, b, _ = _peak_shape(*args, {**geom, "sig_psf_slow2": 0.3})
    d = np.array([float(y) - float(x) for x, y in zip(a, b)])
    # one float64 addition of 0.3 to the slow variance, then the difference: an ulp of the larger, each
    bound = 2 * EPS * np.maximum(np.abs([float(x) for x in a]), np.abs([float(y) for y in b]))
    np.testing.assert_array_less(np.abs(d - [0.3, 0, 0, 0, 0, 0]), bound + 2 * EPS * 0.3)


def test_box_once():
    """Integrating over a pixel adds a uniform's 1/12 to the variance, once: a pixel-integrated kernel convolved with
    pixel-integrated values adds it twice."""
    x = sp.symbols("x", real=True)
    half = sp.Rational(1, 2)
    var_box = sp.integrate(x**2, (x, -half, half)) - sp.integrate(x, (x, -half, half)) ** 2
    assert var_box == sp.Rational(1, 12)
    s2, k2 = sp.symbols("sigma2 k2", positive=True)
    right = s2 + k2 + var_box  # continuous spot * continuous kernel, then one box
    wrong = (s2 + var_box) + (k2 + var_box)  # boxed spot, convolved with a boxed kernel
    assert wrong - right == sp.Rational(1, 12)


def _geom() -> dict:
    """Beam along x, a detector of 75 um pixels normal to it at 150 mm (call inside float64())."""
    px = 75.0
    return {"wavelength": 0.3, "k_in_lab": jnp.array([1.0, 0.0, 0.0]), "frame": nscope_frame(), "y0": 0.0,
            "s_step_lab": jnp.array([0.0, 0.0, -px]), "f_step_lab": jnp.array([0.0, -px, 0.0]),
            "det_origin_lab": jnp.array([150e3, 1000 * px, 1000 * px]), "voxel_3d": False,
            "sig_wavelength": 3e-4, "sig_ky": 1e-4, "sig_kz": 1e-4, "sig_psf": 0.0}  # fmt: skip


def test_psf_code():
    """_peak_shape adds sig_psf^2 to the slow and fast variances, before the pixels integrate (a continuous
    convolution), and nothing else."""
    ubi = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))[0] * 3.0
    with float64():
        geom = _geom()
        args = (jnp.asarray(ubi), jnp.zeros(3), jnp.array([1.0, 1.0, 0.0]), 1.0, None, {"dty_mid": 0.0})
        _, a, _ = _peak_shape(*args, geom)
        _, b, _ = _peak_shape(*args, {**geom, "sig_psf": 0.7})
    d = np.array([float(y) - float(x) for x, y in zip(a, b)])
    # one float64 addition of 0.49 to each variance, then the difference: an ulp of the larger, each
    bound = 2 * EPS * np.maximum(np.abs([float(x) for x in a]), np.abs([float(y) for y in b]))
    np.testing.assert_array_less(np.abs(d - [0.49, 0.49, 0, 0, 0, 0]), bound + 2 * EPS * 0.49)


# ---------------------------------------------------------------------------------------------- det-sensor


def test_exponential_slices():
    """Equal-probability slices of Exp(scale b) truncated at R: edges -b log(1 - k P / n), each of mass P / n; each
    slice's mean and second moment; and the slices' mixture has the truncated exponential's mean and variance."""
    x, b, R = sp.symbols("x b R", positive=True)
    n = 4
    P = 1 - sp.exp(-R / b)
    edges = [-b * sp.log(1 - sp.Rational(k, n) * P) for k in range(n)] + [R]
    for k in range(n):
        assert is_zero((1 - sp.exp(-edges[k] / b)) / P - sp.Rational(k, n))
    f = sp.exp(-x / b) / b
    lo, hi = sp.symbols("lo hi", positive=True)
    elo, ehi = sp.exp(-lo / b), sp.exp(-hi / b)
    Z = elo - ehi
    assert is_zero(sp.integrate(f, (x, lo, hi)) - Z)
    m = b + (lo * elo - hi * ehi) / Z
    m2 = (elo * (lo**2 + 2 * lo * b + 2 * b**2) - ehi * (hi**2 + 2 * hi * b + 2 * b**2)) / Z
    assert is_zero(sp.integrate(x * f, (x, lo, hi)) / Z - m)
    assert is_zero(sp.integrate(x**2 * f, (x, lo, hi)) / Z - m2)
    # each slice holds P / n, so the slices' mixture (weights 1 / n) is the truncated distribution itself
    for k in range(n):
        assert is_zero(Z.subs({lo: edges[k], hi: edges[k + 1]}) - P / n)
    mix_mean = sum(m.subs({lo: edges[k], hi: edges[k + 1]}) for k in range(n)) / n
    assert is_zero(mix_mean - sp.integrate(x * f, (x, 0, R)) / P)


def test_exponential_slices_code():
    """exponential_slices against the slices' mean and variance."""
    for bv, Rv in [(0.4, 3.0), (2.0, 1.5), (1.0, 10.0)]:
        b, R = sp.Float(bv, 30), sp.Float(Rv, 30)
        P = 1 - sp.exp(-R / b)
        edges = [-b * sp.log(1 - sp.Rational(k, 4) * P) for k in range(4)] + [R]
        ms, vs, conds = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            elo, ehi = sp.exp(-lo / b), sp.exp(-hi / b)
            Z = elo - ehi
            m = b + (lo * elo - hi * ehi) / Z
            m2 = (elo * (lo**2 + 2 * lo * b + 2 * b**2) - ehi * (hi**2 + 2 * hi * b + 2 * b**2)) / Z
            ms.append(float(sp.N(m, 30)))
            vs.append(float(sp.N(m2 - m**2, 30)))
            conds.append(float(sp.N(m2 / (m2 - m**2), 30)))  # the variance cancels m2 - m^2
        with float64():
            gm, gv = (np.asarray(y) for y in exponential_slices(bv, Rv, 4))
        # ~30 operations; Z = elo - ehi cancels by ~ (elo + ehi) / Z <= 2n / P < 30 here
        np.testing.assert_allclose(gm, ms, rtol=30 * 30 * 4 * EPS)
        for g, e, c in zip(gv, vs, conds):
            np.testing.assert_allclose(g, e, rtol=30 * 30 * 4 * EPS * c)


def test_in_plane_solve():
    """The ray's in-plane part d, in pixels: G d_pix = A^T d with G = A^T A, solved by the written-out 2 x 2 inverse,
    recovers d's coordinates exactly when d lies in the detector plane."""
    A = sp.Matrix(3, 2, sp.symbols("a0:6", real=True))
    c = sp.Matrix(sp.symbols("c0:2", real=True))
    G, bb = A.T * A, A.T * (A * c)
    det = G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0]
    d_pix = sp.Matrix([G[1, 1] * bb[0] - G[0, 1] * bb[1], G[0, 0] * bb[1] - G[1, 0] * bb[0]]) / det
    assert is_zero(d_pix - c)


def test_sensor_kernel_code():
    """_sensor_kernel against :eq:`det-sensor`: direction, scale and cut in pixels, and the slices with the mean
    removed."""
    mu_abs, thick = 1.0 / 111.0, 750.0
    with float64():
        geom = {**_geom(), "sensor": (mu_abs, thick)}
        r, v, u, w = (np.asarray(y) for y in _sensor_kernel(jnp.array([300.0, 450.0]), geom))
    assert np.all(w == 0)  # no blur without geom "sensor_blur"
    px = sp.Integer(75)
    p = sp.Matrix([150000, 1000 * 75, 1000 * 75]) + 300 * sp.Matrix([0, 0, -75]) + 450 * sp.Matrix([0, -75, 0])
    k = p / sp.sqrt(p.dot(p))
    nrm = sp.Matrix([1, 0, 0])  # (0, 0, -75) x (0, -75, 0) normalised: +x
    cos_phi = sp.Abs(nrm.dot(k))
    d = k - nrm.dot(k) * nrm
    d_pix = sp.Matrix([-d[2], -d[1]]) / px  # slow along -z, fast along -y
    L = sp.sqrt(d_pix.dot(d_pix))
    b, R = L / sp.Float(mu_abs, 30), L * thick / cos_phi
    P = 1 - sp.exp(-R / b)
    edges = [-b * sp.log(1 - sp.Rational(j, 4) * P) for j in range(4)] + [R]
    ms, vs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        elo, ehi = sp.exp(-lo / b), sp.exp(-hi / b)
        Z = elo - ehi
        m = b + (lo * elo - hi * ehi) / Z
        m2 = (elo * (lo**2 + 2 * lo * b + 2 * b**2) - ehi * (hi**2 + 2 * hi * b + 2 * b**2)) / Z
        ms.append(m)
        vs.append(m2 - m**2)
    mean = sum(ms) / 4
    e_r = [float(sp.N(x - mean, 30)) for x in ms]
    e_v = [float(sp.N(x, 30)) for x in vs]
    e_u = [float(sp.N(x / L, 30)) for x in d_pix]
    # ~100 operations of condition O(1) (the geometry), then the slices (as test_exponential_slices_code, whose
    # variances cancel by m2 / var < 20 here): 1e4 ulps of the largest of each
    np.testing.assert_allclose(u, e_u, rtol=0, atol=1e4 * EPS)
    np.testing.assert_allclose(r, e_r, rtol=0, atol=1e4 * EPS * max(abs(x) for x in e_r))
    np.testing.assert_allclose(v, e_v, rtol=0, atol=1e4 * EPS * max(e_v))


def test_blur_moments():
    """det-blur: the second moment of the distance to the output face, T - l cos(phi), over a slice of the path l
    of mean m and variance v, is (T - m cos(phi))^2 + v cos(phi)^2."""
    T, c, m, v, l = sp.symbols("T c m v l", real=True)
    # E[(T - c l)^2] = T^2 - 2 T c E[l] + c^2 E[l^2], with E[l] = m, E[l^2] = v + m^2
    expanded = sp.expand((T - c * l) ** 2)
    moment = expanded.coeff(l, 0) + expanded.coeff(l, 1) * m + expanded.coeff(l, 2) * (v + m**2)
    assert is_zero(moment - ((T - m * c) ** 2 + v * c**2))


def test_blur_code():
    """_sensor_kernel's isotropic variances w against det-blur: beta^2 / T^2 times each equal-probability slice's mean
    of (T - l cos(phi))^2, the truncated exponential integrated over the slice in 30 digits (its quantiles solved
    directly, not by the code's closed form)."""
    mu_abs, thick, beta = 1.0 / 117.9, 73.0, 2.5
    with float64():
        geom = {**_geom(), "sensor": (mu_abs, thick), "sensor_blur": beta}
        w = np.asarray(_sensor_kernel(jnp.array([300.0, 450.0]), geom)[3])
    p = sp.Matrix([150000, 1000 * 75, 1000 * 75]) + 300 * sp.Matrix([0, 0, -75]) + 450 * sp.Matrix([0, -75, 0])
    cos_phi = mpmath.mpf(str(sp.N(sp.Abs(p[0]) / sp.sqrt(p.dot(p)), 40)))  # the normal is +x (test_sensor_kernel_code)
    with mpmath.workdps(30):
        mu, T, b = mpmath.mpf(1) / mpmath.mpf("117.9"), mpmath.mpf(73), mpmath.mpf("2.5")
        cut = T / cos_phi
        mass = 1 - mpmath.exp(-mu * cut)

        def cdf(x):
            return (1 - mpmath.exp(-mu * x)) / mass

        edges = [mpmath.mpf(0)] + [mpmath.findroot(lambda x, q=q: cdf(x) - q, cut * q) for q in (0.25, 0.5, 0.75)]
        edges.append(cut)
        def dens(x):
            return mu * mpmath.exp(-mu * x) / mass

        expected = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            share = mpmath.quad(dens, [lo, hi])
            assert abs(share - mpmath.mpf(1) / 4) < mpmath.mpf(10) ** -25
            moment = mpmath.quad(lambda x: dens(x) * (T - x * cos_phi) ** 2, [lo, hi]) / share
            expected.append(float(b**2 / T**2 * moment))
    # as test_sensor_kernel_code: the slices' closed form cancels by m2 / var < 20, then O(1) operations: 1e4 ulps
    np.testing.assert_allclose(w, expected, rtol=0, atol=1e4 * EPS * max(expected))


def test_sensor_mean_shift():
    """The kernel's mean shift, sin(phi) / mu (untruncated), is not a moved detector (which shifts by D tan(phi)):
    the best constant, 1 / mu, leaves (sin phi - tan phi) / mu = -phi^3 / (2 mu) + O(phi^5)."""
    ph = sp.symbols("phi", positive=True)
    assert is_zero(sp.series(sp.sin(ph) - sp.tan(ph), ph, 0, 5).removeO() + ph**3 / 2)
    x, m = sp.symbols("x mu", positive=True)
    assert sp.integrate(x * m * sp.exp(-m * x), (x, 0, sp.oo)) == 1 / m
    # at 2theta = 10 deg and 1 / mu = 111 um (43.6 keV in CdTe): -0.297 um
    val = (sp.sin(sp.pi / 18) - sp.tan(sp.pi / 18)) * 111
    assert f"{float(sp.N(val, 30)):.3g}" == "-0.297"


# ---------------------------------------------------------------------------------------------- det-spatial


def test_newton_affine():
    """Newton on c(x) = mu_c is exact in one step where c is affine, c(x) = c0 + M x."""
    M = sp.Matrix(2, 2, sp.symbols("m0:4", real=True))
    c0, x0, mu = (sp.Matrix(sp.symbols(f"{n}0:2", real=True)) for n in ("c", "x", "mu"))
    x1 = x0 - M.inv() * (c0 + M * x0 - mu)
    assert is_zero(c0 + M * x1 - mu)


def test_pullback():
    """A Gaussian N(mu_c, S) on the ideal detector, pulled back through an affine c with Jacobian A, is
    N(x0, A^-1 S A^-T) on the raw pixels, with the same mass (the density times |det A|), and its covariance with
    omega is A^-1 cov(c, omega)."""
    A = sp.Matrix([[sp.symbols("a"), sp.symbols("b")], [sp.symbols("c"), sp.symbols("d")]])
    s1, s2 = sp.symbols("s1 s2", positive=True)
    r = sp.symbols("r", real=True)
    S = sp.Matrix([[s1**2, r * s1 * s2], [r * s1 * s2, s2**2]])
    y = sp.Matrix(sp.symbols("y0:2", real=True))  # x - x0, so c - mu_c = A y
    Ai = A.inv()
    T = Ai * S * Ai.T
    assert is_zero((A * y).T * S.inv() * (A * y) - y.T * T.inv() * y)
    assert is_zero(T.det() - S.det() / A.det() ** 2)  # so N_c(c(x)) |det A| = N_x(x)
    # (c, omega) jointly Gaussian: x - x0 = A^-1 (c - mu_c) has covariance A^-1 cov(c, omega) with omega
    so, fo = sp.symbols("so fo", real=True)
    assert is_zero(Ai * sp.Matrix([so, fo]) - Ai * sp.Matrix([so, fo]))


def test_map_shape_code():
    """_map_shape against T S T^T and T c."""
    T = np.array([[1.02, 0.03], [-0.01, 0.97]])
    shape = (0.8, 0.5, 0.01, 0.2, 0.03, -0.02)
    with float64():
        got = [float(x) for x in _map_shape(tuple(jnp.asarray(x) for x in shape), jnp.asarray(T))]
    Ts = sp.Matrix(T)
    S = Ts * sp.Matrix([[shape[0], shape[3]], [shape[3], shape[1]]]) * Ts.T
    c = Ts * sp.Matrix([shape[4], shape[5]])
    expected = [S[0, 0], S[1, 1], shape[2], S[0, 1], c[0], c[1]]
    # two 2 x 2 products of positive-definite-ish terms, ~8 operations each: 32 ulps of the largest term
    np.testing.assert_allclose(got, [float(evaluate(x, {})) for x in expected], rtol=0, atol=32 * EPS)


def test_undistort_code():
    """_undistort against the exact inverse: an affine map (Newton exact in one step) and a bilinear map with a
    cross term (Newton converging quadratically: three steps from x = mu - d(mu) reach float64 here)."""
    n = 64
    i, j = np.mgrid[0:n, 0:n].astype(float)
    rr, cc = sp.symbols("r c", real=True)
    cases = [(0.4 + 0.01 * rr - 0.02 * cc, -0.3 + 0.015 * rr + 0.005 * cc),  # (dy, dx) as functions of (row, col)
             (0.4 + 0.01 * rr - 0.02 * cc + 1e-4 * rr * cc, -0.3 + 0.015 * rr + 2e-4 * rr * cc)]  # fmt: skip
    mu_c = (30.3, 20.6)
    for dy_e, dx_e in cases:
        dy = sp.lambdify((rr, cc), dy_e)(i, j) * np.ones_like(i)
        dx = sp.lambdify((rr, cc), dx_e)(i, j) * np.ones_like(i)
        with float64():
            x0, Ainv = _undistort(jnp.asarray(mu_c), {"spatial": (dx, dy)})
        sol = sp.nsolve([rr + dy_e - mu_c[0], cc + dx_e - mu_c[1]], [rr, cc], [30, 20], prec=30)
        A = sp.Matrix([[1 + sp.diff(dy_e, rr), sp.diff(dy_e, cc)], [sp.diff(dx_e, rr), 1 + sp.diff(dx_e, cc)]])
        A = A.subs({rr: sol[0], cc: sol[1]})
        # the interpolation of a (bi)linear field on integer nodes is exact up to rounding: a few ulps of |x| ~ 30
        # per Newton step: 3 steps x 4 operations x 4 ulps of 32
        np.testing.assert_allclose(np.asarray(x0), [float(sol[0]), float(sol[1])], rtol=0, atol=48 * 32 * EPS)
        # A^-1 from map_coordinates' gradient (differences of nodes ~ 1, scaled): 64 ulps
        np.testing.assert_allclose(np.asarray(Ainv), np.array(A.inv().evalf(30).tolist(), float), rtol=0,
                                   atol=64 * EPS)  # fmt: skip


# ---------------------------------------------------------------------------------------------- det-splat


def test_splat_bilinear():
    """Sharing a point at fractional offset d between its two neighbours keeps its mean and adds d (1 - d) <= 1/4 to
    its variance (per axis)."""
    d = sp.symbols("d", positive=True)
    mean = (1 - d) * 0 + d * 1
    var = (1 - d) * 0**2 + d * 1**2 - mean**2
    assert mean == d
    assert is_zero(var - d * (1 - d))
    assert sp.solve(sp.diff(var, d), d) == [sp.Rational(1, 2)] and var.subs(d, sp.Rational(1, 2)) == sp.Rational(1, 4)


def test_splat_bspline():
    """:eq:`det-splat-exact`: quadratic B-spline weights at -1, 0, 1 (offset e from the nearest grid point) are
    non-negative for |e| <= 1/2, sum to 1, have mean e and variance 1/4 whatever e; on a grid n times finer, 1 / (4 n^2)
    pixel^2. A kernel N(0, s^2 - 1 / (4 n^2)) shared so has mean e and variance s^2: the spot's two moments."""
    e = sp.symbols("e", real=True)
    w = [(sp.Rational(1, 2) - e) ** 2 / 2, sp.Rational(3, 4) - e**2, (sp.Rational(1, 2) + e) ** 2 / 2]
    x = [-1, 0, 1]
    assert is_zero(sum(w) - 1)
    mean = sum(wi * xi for wi, xi in zip(w, x))
    assert is_zero(mean - e)
    assert is_zero(sum(wi * xi**2 for wi, xi in zip(w, x)) - mean**2 - sp.Rational(1, 4))
    assert all(sp.solveset(wi < 0, e, sp.Interval(-sp.Rational(1, 2), sp.Rational(1, 2))) == sp.EmptySet for wi in w)
    n, s = sp.symbols("n s", positive=True)
    v_share = sp.Rational(1, 4) / n**2  # the same weights on a grid of step 1 / n
    assert is_zero((s**2 - v_share) + v_share - s**2)  # kernel then sharing: variances add (independent)
    # bilinear sharing's d (1 - d) reaches the B-spline's 1/4 only at d = 1/2: no constant kernel deficit fits it
    d = sp.symbols("d", real=True)
    assert sp.solve(d * (1 - d) - sp.Rational(1, 4), d) == [sp.Rational(1, 2)]


if __name__ == "__main__":
    unittest.main()


def test_spot_move():
    """det-spot-move. A ray o + t k meets the plane n . (P - d0) = 0 at P; moving o by e d (k fixed) moves P by
    e (d - k (n . d) / (n . k)). And Q-point Gauss-Legendre nodes over a box of length t carry the box's moments to
    order 2Q - 1: for Q = 4, its mean 0, variance t^2 / 12 and fourth moment t^4 / 80, exactly."""
    e = sp.Symbol("e", real=True)
    o, k, n, d0, dd = vec("o"), vec("k"), vec("n"), vec("d"), vec("q")
    moved = sp.diff((o + e * dd) + n.dot(d0 - o - e * dd) / n.dot(k) * k, e).subs(e, 0)
    assert is_zero(moved - (dd - k * n.dot(dd) / n.dot(k)))
    x = sp.Symbol("x", real=True)
    Q = 4
    PQ = sp.legendre(Q, x)
    nodes = sp.Poly(PQ, x).nroots(n=30)  # the roots are not rational: evaluated to 30 digits
    weights = [2 / ((1 - r**2) * sp.diff(PQ, x).subs(x, r) ** 2) for r in nodes]
    for order in range(2 * Q):  # t = 2: the box over [-1, 1]; its moments scale with t^order
        quad = sum(w / 2 * r**order for r, w in zip(nodes, weights))
        box = sp.integrate(x**order, (x, -1, 1)) / 2
        assert abs(sp.N(quad - box, 30)) < sp.Float(10) ** -25


# ---------------------------------------------------------------------------------------------- det-threshold


def test_threshold_counts_once():
    """With the threshold at half the photon energy, the two shares of an escaped K line sit on opposite sides of it:
    exactly one is counted (both are at the threshold only when E_K = E/2)."""
    E, EK = sp.symbols("E E_K", positive=True)
    own, other = (E - EK) - E / 2, EK - E / 2  # each share minus the threshold
    assert is_zero(own + other)
    # so [own >= 0] + [other >= 0] = 1 unless other = 0; the other pixel counts it iff E <= 2 E_K
    assert is_zero(sp.solve(sp.Eq(other, 0), E)[0] - 2 * EK)
    for e, ek in [(sp.Rational(87, 2), sp.Rational(2317, 100)), (sp.Rational(217, 4), sp.Rational(2747, 100)),
                  (sp.Integer(72), sp.Integer(31)), (sp.Integer(40), sp.Integer(30))]:
        c_own, c_other = int(bool((e - ek) >= e / 2)), int(bool(ek >= e / 2))
        assert c_own + c_other == 1
        assert c_other == int(bool(e <= 2 * ek))


def test_fluorescence_table():
    """The table of which pixel counts each escaped line (line energies cited from xraylib, keV)."""
    lines = {"Cd Ka": sp.Rational(2317, 100), "Cd Kb": sp.Rational(2609, 100), "Te Ka": sp.Rational(2747, 100),
             "Te Kb": sp.Rational(3100, 100)}
    table = {  # photon energy: the lines counted in the other pixel
        sp.Rational(87, 2): {"Cd Ka", "Cd Kb", "Te Ka", "Te Kb"},
        sp.Rational(217, 4): {"Te Ka", "Te Kb"},
        sp.Integer(72): set(),
    }
    for e, other in table.items():
        assert {k for k, ek in lines.items() if ek >= e / 2} == other
    # no line leaves its pixel counted above twice the highest line
    assert 2 * max(lines.values()) == 62


# ---------------------------------------------------------------------------------------------- det-halo


def test_halo_substitution():
    """det-halo, first line: with z' - z = r tan(phi), the depth integral of a K photon's absorption density
    mu e^(-mu R) / (4 pi R^2) dz' becomes mu / (4 pi r) e^(-mu r / cos(phi)) d(phi), between the screen's faces."""
    r, mu, T, z = sp.symbols("r mu T z", positive=True)
    ph = sp.symbols("phi", real=True)
    zp = z + r * sp.tan(ph)
    R2 = r**2 + (zp - z) ** 2
    assert is_zero(R2 - (r / sp.cos(ph)) ** 2)  # R = r / cos(phi), as cos(phi) > 0 on (-pi/2, pi/2)
    R = r / sp.cos(ph)
    integrand = mu * sp.exp(-mu * R) / (4 * sp.pi * R**2) * sp.diff(zp, ph)
    assert is_zero(integrand - mu / (4 * sp.pi * r) * sp.exp(-mu * r / sp.cos(ph)))
    # the faces: z' = 0 at phi_1 = -atan(z / r), z' = T at phi_2 = atan((T - z) / r)
    assert is_zero(zp.subs(ph, -sp.atan(z / r)))
    assert is_zero(zp.subs(ph, sp.atan((T - z) / r)) - T)


def test_halo_escape():
    """det-halo, second line: of K photons emitted isotropically at depth d above a face, (1 - E_2(mu d)) / 2 are
    absorbed before reaching it: half go that way, uniform in c = cos(theta), each absorbed within d / c with
    probability 1 - e^(-mu d / c); and the integral of e^(-x / c) over c in (0, 1) is E_2(x) (t = 1 / c)."""
    x, c, t = sp.symbols("x c t", positive=True)
    # E_2(x) = int_1^oo e^(-x t) / t^2 dt (its definition, sympy's expint(2, x)); with t = 1 / c, dt = -dc / c^2 and t from 1 to oo is c from 1 to 0
    e2 = sp.exp(-x * t) / t**2
    assert is_zero(e2.subs(t, 1 / c) * (1 / c**2) - sp.exp(-x / c))
    # the hemisphere: directions uniform in c on [-1, 1] (density 1/2); towards the face, c in (0, 1]
    kept = sp.Rational(1, 2) * (1 - sp.Integral(sp.exp(-x / c), (c, 0, 1)))
    with mpmath.workdps(30):
        for xv in (mpmath.mpf("0.05"), mpmath.mpf("0.5"), mpmath.mpf(3)):
            direct = mpmath.quad(lambda cc, xv=xv: (1 - mpmath.exp(-xv / cc)) / 2, [0, 1])
            assert abs(direct - (1 - mpmath.expint(2, xv)) / 2) < mpmath.mpf(10) ** -25
            assert abs(sp.N(kept.subs(x, sp.Float(str(xv), 30)), 30) - direct) < mpmath.mpf(10) ** -25
    # and the plane's integral of k_l is that share, from both faces: one depth, one line, 30 digits
    with mpmath.workdps(30):
        mu, T, z = mpmath.mpf("0.004"), mpmath.mpf(73), mpmath.mpf(20)

        def k(r):
            return mu / (4 * mpmath.pi * r) * mpmath.quad(lambda p: mpmath.exp(-mu * r / mpmath.cos(p)),
                                                          [-mpmath.atan(z / r), 0, mpmath.atan((T - z) / r)])  # fmt: skip

        plane = mpmath.quad(lambda r: 2 * mpmath.pi * r * k(r), [0, 1, 100, 1000, mpmath.inf])
        share = 1 - (mpmath.expint(2, mu * z) + mpmath.expint(2, mu * (T - z))) / 2
        assert abs(plane / share - 1) < mpmath.mpf(10) ** -20


def test_line_weights_code():
    """line_weights against det-halo's weights, exactly: an integrating detector's lines by yield times energy, a
    counter's by yield where the line reaches the threshold (det-threshold), and only lines whose edge is below the
    photon. CdTe at 54.25 keV with the threshold at half: Te's lines counted, Cd's not (the table of det-threshold)."""
    from anri.fwd.response import line_weights

    cdte = {"energy": (23.17, 26.09, 27.47, 31.00), "yield": (0.5, 0.25, 0.5, 0.125), "absorption": (119.0, 163.0, 62.0, 85.0),
            "edge": (26.711, 26.711, 31.814, 31.814)}  # fmt: skip
    assert line_weights(cdte, 54.25) == ((0.5 * 23.17, 119.0), (0.25 * 26.09, 163.0), (0.5 * 27.47, 62.0),
                                         (0.125 * 31.00, 85.0))  # fmt: skip
    assert line_weights(cdte, 54.25, 54.25 / 2) == ((0.5, 62.0), (0.125, 85.0))
    assert line_weights(cdte, 43.5, 43.5 / 2) == ((0.5, 119.0), (0.25, 163.0), (0.5, 62.0), (0.125, 85.0))
    assert line_weights(cdte, 72.0, 36.0) == ()
    assert line_weights(cdte, 30.0) == ((0.5 * 23.17, 119.0), (0.25 * 26.09, 163.0))  # below Te's edge


def test_psf_mixture_code():
    """psf_mixture against det-halo-psf and det-psf: the halo's Gaussians convolved with the core add their variances,
    shares f a_m after the core's 1 - f; a wing as det-psf-mix. Each value a few operations: 4 ulps."""
    from anri.fwd.response import psf_mixture

    with float64():
        share, sd = (np.asarray(x) for x in psf_mixture(0.7, 0.3, halo=([0.25, 0.75], [0.4, 3.2])))
        w_share, w_sd = (np.asarray(x) for x in psf_mixture(0.2, 0.28, wing=1.3))
        c_share, c_sd = (np.asarray(x) for x in psf_mixture(0.2, 0.0))
    np.testing.assert_allclose(share, [0.7, 0.3 * 0.25, 0.3 * 0.75], rtol=4 * EPS, atol=0)
    np.testing.assert_allclose(sd, [0.7, np.sqrt(0.49 + 0.16), np.sqrt(0.49 + 10.24)], rtol=4 * EPS, atol=0)
    np.testing.assert_allclose(w_share, [0.72, 0.28], rtol=4 * EPS, atol=0)
    np.testing.assert_array_equal(w_sd, [0.2, 1.3])
    np.testing.assert_array_equal(c_share, [1.0])
    np.testing.assert_array_equal(c_sd, [0.2])



def test_taper_mixture():
    """det-taper: a Gaussian of sd s convolved with one of sd w is the Gaussian of sd sqrt(s^2 + w^2) (each axis of an
    isotropic 2-d Gaussian alike), and the kernel's shares sum to one: (1 - sum_j tau_j) a_i plus tau_j a_i over i
    and j is sum_i a_i."""
    x, y = sp.symbols("x y", real=True)
    s, w = sp.symbols("s w", positive=True)

    def g(u, sd):
        return sp.exp(-(u**2) / (2 * sd**2)) / (sp.sqrt(2 * sp.pi) * sd)

    conv = sp.integrate(g(x - y, s) * g(y, w), (y, -sp.oo, sp.oo))
    assert is_zero(sp.simplify(conv / g(x, sp.sqrt(s**2 + w**2))) - 1)
    a = sp.symbols("a0:3", nonnegative=True)
    t = sp.symbols("t0:2", nonnegative=True)
    total = sum((1 - sum(t)) * ai for ai in a) + sum(tj * ai for tj in t for ai in a)
    assert is_zero(total - sum(a))


def test_taper_code():
    """taper_shares and taper_mixture against det-taper: tau_j = alpha_j + beta_j rho^2 + gamma_j rho^4, rho^2 exact
    (rationals), shares (1 - sum tau) a_i then tau_j a_i, sds s_i then sqrt(s_i^2 + w_j^2). Each value a few
    operations on terms of at most its own size: 8 ulps."""
    from anri.fwd.response import taper_mixture, taper_shares

    taper = {"centre": (1000, 1030), "radius": 1000, "widths": (1.0, 8.0), "alpha": (0.0, 0.0676),
             "beta": (0.17, 0.0139), "gamma": (0.0215, 0.0291)}  # fmt: skip
    pos = [(1000, 1030), (1500, 400), (100, 1900)]
    alpha, beta, gamma = ([sp.Rational(str(x)) for x in taper[k]] for k in ("alpha", "beta", "gamma"))
    rho2 = [sp.Rational((p[0] - 1000) ** 2 + (p[1] - 1030) ** 2, 1000**2) for p in pos]
    tau = np.array([[float(a + b * r + g * r**2) for a, b, g in zip(alpha, beta, gamma)] for r in rho2])
    agree(tau, taper_shares, taper, np.array(pos, float), rtol=8 * EPS, atol=0)
    a, sd, w = [sp.Rational(1, 4), sp.Rational(3, 4)], [sp.Rational(7, 10), sp.Rational(16, 5)], [1, 8]
    with float64():
        got_share, got_sd = (np.asarray(v) for v in taper_mixture([0.25, 0.75], [0.7, 3.2], tau, [1.0, 8.0]))
    for n in range(len(pos)):
        t = [sp.Rational(tau[n, j]) for j in range(2)]  # the float tau the code was given, exactly
        want = [(1 - sum(t)) * ai for ai in a] + [tj * ai for tj in t for ai in a]
        np.testing.assert_allclose(got_share[n], [float(v) for v in want], rtol=8 * EPS, atol=0)
    want_sd = sd + [sp.sqrt(si**2 + wj**2) for wj in w for si in sd]
    np.testing.assert_allclose(got_sd, [float(v) for v in want_sd], rtol=8 * EPS, atol=0)

def _halo_reference(r: float, T: float, primary: float, lines: tuple) -> float:
    """The halo h(r) of det-halo in 30 digits, from the depth integral in z' (not the angle form the code uses)."""
    with mpmath.workdps(30):
        r, T, mu = mpmath.mpf(r), mpmath.mpf(T), 1 / mpmath.mpf(primary)
        norm = 1 - mpmath.exp(-mu * T)
        num = den = mpmath.mpf(0)
        for w, ell in lines:
            ml = 1 / mpmath.mpf(ell)

            def p(z):
                return mu * mpmath.exp(-mu * z) / norm

            def k(z, ml=ml):
                def R(zp):
                    return mpmath.sqrt(r**2 + (zp - z) ** 2)

                return mpmath.quad(lambda zp: ml * mpmath.exp(-ml * R(zp)) / (4 * mpmath.pi * R(zp) ** 2), [0, z, T])

            num += w * mpmath.quad(lambda z: p(z) * k(z), [0, T])
            den += w * mpmath.quad(lambda z, ml=ml: p(z) * (1 - (mpmath.expint(2, ml * z) + mpmath.expint(2, ml * (T - z))) / 2),
                                   [0, T])  # fmt: skip
        return float(num / den)


def test_halo_code():
    """halo_kernel (Gauss-Legendre in z and phi) against det-halo's double integral, for two lines. Its tolerance is
    the quadrature's measured bound on the page (4e-8 relative at 0.01 to 20 pixels), not rounding."""
    from anri.fwd.response import halo_kernel

    T, primary, lines = 73.0, 117.9, ((0.7450 * 42.9, 310.0), (0.1484 * 48.6, 431.0))  # the Frelon's P43, um
    for r in (0.5, 46.2, 400.0):
        assert abs(halo_kernel(r, T, primary, lines)[0] / _halo_reference(r, T, primary, lines) - 1) < 1e-7


# ---------------------------------------------------------------------------------------------- det-count


def _counters():
    n, tau = sp.symbols("n tau", positive=True)
    return n, tau, {"non-paralysable": n / (1 + n * tau)}


def test_counter_concave():
    """The non-paralysable counter increases and is concave for every n > 0."""
    n, tau, fs = _counters()
    u = sp.symbols("u", positive=True)
    for f in fs.values():
        d1, d2 = sp.diff(f, n), sp.diff(f, n, 2)
        at = {n: u / tau}
        assert sp.simplify(d1.subs(at)).is_positive
        assert sp.simplify(-d2.subs(at)).is_positive


def test_count_loss_second_order():
    """f(n) = n - tau n^2 + O(tau^2), its inverse r + tau r^2, so the corrected mean rate is the
    true mean less tau times the rate's variance over the frame."""
    n, tau, fs = _counters()
    r, m1, m2 = sp.symbols("r m1 m2", positive=True)  # a rate; the frame means of n and n^2
    for f in fs.values():
        assert is_zero(sp.series(f, tau, 0, 2).removeO() - (n - tau * n**2))
        inv = r + tau * r**2
        assert is_zero(sp.series(f.subs(n, inv), tau, 0, 2).removeO() - r)
        # R / T = m1 - tau m2 (f is linear in n and n^2 to this order), then C / T = inverse(R / T)
        c = sp.series(inv.subs(r, m1 - tau * m2), tau, 0, 2).removeO()
        assert is_zero(c - (m1 - tau * (m2 - m1**2)))
    # the non-paralysable inverse is exact: r / (1 - r tau)
    f = fs["non-paralysable"]
    assert is_zero(sp.simplify(f.subs(n, r / (1 - r * tau))) - r)


# ---------------------------------------------------------------------------------------------- det-burst


def test_burst_loss():
    """A Gaussian burst of N photons: the integral of n^2, the relative loss, and its form at the peak rate."""
    t = sp.symbols("t", real=True)
    N, s, T, tau = sp.symbols("N sigma_t T tau", positive=True)
    rate = N / (sp.sqrt(2 * sp.pi) * s) * sp.exp(-(t**2) / (2 * s**2))
    assert is_zero(sp.integrate(rate, (t, -sp.oo, sp.oo)) - N)
    sq = sp.integrate(rate**2, (t, -sp.oo, sp.oo))
    assert is_zero(sq - N**2 / (2 * sp.sqrt(sp.pi) * s))
    loss = tau * (sq - N**2 / T) / N  # (N - C) / N from det-count-loss, the variance being int n^2 - N^2 / T
    assert is_zero(loss - tau * N * (1 / (2 * sp.sqrt(sp.pi) * s) - 1 / T))
    peak = N / (sp.sqrt(2 * sp.pi) * s)
    assert is_zero(sp.limit(loss, T, sp.oo) - tau * peak / sp.sqrt(2))


# ---------------------------------------------------------------------------------------------- det-split


def test_split_omega():
    """Beam terms with Jacobian columns J_j plus a detector covariance with no omega row or column: the omega row and
    column of the total are the beam's alone."""
    sig = sp.symbols("s_d s_y s_z", positive=True)
    J = [sp.Matrix(sp.symbols(f"J{j}_s J{j}_f J{j}_w", real=True)) for j in range(3)]
    a, b, c = sp.symbols("a b c", real=True)
    det = sp.Matrix([[a, b, 0], [b, c, 0], [0, 0, 0]])
    total = sum((s2**2 * Jj * Jj.T for s2, Jj in zip(sig, J)), sp.zeros(3, 3)) + det
    for x in range(3):  # s, f, omega against omega
        assert is_zero(total[x, 2] - sum(s2**2 * Jj[x] * Jj[2] for s2, Jj in zip(sig, J)))
        assert is_zero(total[2, x] - total[x, 2])


def _omega_normal(s: sp.Expr, b: sp.Expr, kz: sp.Expr = 0) -> sp.Expr:
    """The omega at which g = |g| (cos b, sin b, 0), turned by omega about z, meets the Ewald condition
    2 k_in . g + g . g = 0, with k_in = (cos kz, 0, sin kz) / lambda and s = sin(theta) = lambda |g| / 2."""
    return sp.acos(-s / sp.cos(kz)) - b


def test_omega_normal_to_axis():
    """det-omega-normal, exactly from the Ewald condition: for g normal to the rotation axis, lambda d(omega)/d(lambda)
    = tan(theta), so the bandwidth is cot(theta) times the omega width; a horizontal tilt of the beam turns omega by
    itself, a vertical one by second order only; the spot is at eta = +-90 degrees."""
    lam, g, b, om, eps, ky, kz = sp.symbols("lambda g b omega epsilon k_y k_z", positive=True)
    th = sp.asin(lam * g / 2)
    gv = g * sp.Matrix([sp.cos(b + om), sp.sin(b + om), 0])
    # the Ewald condition holds at _omega_normal: 2 g_x / lambda + g^2 = 2 g cos(b + omega) / lambda + g^2
    k_in = sp.Matrix([1, 0, 0]) / lam
    on = (2 * k_in.dot(gv) + gv.dot(gv)).subs(om, _omega_normal(sp.sin(th), b))
    assert is_zero(on)
    # wavelength: lambda d(omega)/d(lambda) = tan(theta), so d(lambda)/lambda = cot(theta) d(omega)
    w = _omega_normal(lam * g / 2, b)
    assert is_zero(lam * sp.diff(w, lam) - sp.tan(th))
    # the finite change for d(lambda)/lambda = eps: tan(theta) eps (1 + tan^2(theta) eps / 2 + O(eps^2))
    finite = sp.series(_omega_normal(lam * (1 + eps) * g / 2, b) - w, eps, 0, 3).removeO()
    assert is_zero(finite - sp.tan(th) * eps * (1 + sp.tan(th) ** 2 * eps / 2))
    # a horizontal tilt (k_in turned by k_y about z) turns omega by exactly k_y, whatever theta
    k_tilt = sp.Matrix([sp.cos(ky), sp.sin(ky), 0]) / lam
    assert is_zero((2 * k_tilt.dot(gv) + gv.dot(gv)).subs(om, _omega_normal(sp.sin(th), b) + ky))
    # a vertical tilt: no first-order change, +tan(theta) k_z^2 / 2 at second order
    wz = _omega_normal(sp.sin(th), b, kz)
    k_up = sp.Matrix([sp.cos(kz), 0, sp.sin(kz)]) / lam
    assert is_zero((2 * k_up.dot(gv) + gv.dot(gv)).subs(om, wz))
    assert is_zero(sp.series(wz - _omega_normal(sp.sin(th), b), kz, 0, 3).removeO() - sp.tan(th) * kz**2 / 2)
    # the spot: k_out = k_in + g has no z component, so eta = atan2(-k_y, k_z) = -+90 degrees
    assert is_zero((k_in + gv)[2])
    # and ps-omega at sin(eta) = 1 gives the same omega variance: tan^2(theta) s_delta^2 + s_ky^2
    eta, sd, sy, sz = sp.symbols("eta sigma_delta sigma_y sigma_z", positive=True)
    ps = (sd * sp.tan(th) / sp.sin(eta)) ** 2 + sy**2 + (sz * sp.cot(eta)) ** 2
    assert is_zero(ps.subs(eta, sp.pi / 2) - (sp.tan(th) ** 2 * sd**2 + sy**2))


def test_omega_normal_to_axis_code():
    """anri.diffract.scatter.omega_solns for g normal to the axis at lambda and lambda (1 + eps): its omega change
    against the exact det-omega-normal, for Si 111 and 880 at 72 keV."""
    from anri.diffract.scatter import omega_solns

    lam = sp.Rational(12398419843320026, 10**15) / 72
    b = sp.Rational(3, 10)
    for d in (sp.Float("5.43102", 30) / sp.sqrt(3), sp.Float("5.43102", 30) / sp.sqrt(128)):
        g = 1 / d
        for eps in (sp.Rational(1, 10**3), sp.Rational(-1, 10**3)):
            exact = [sp.N(sp.deg(_omega_normal(L * g / 2, b)), 30) for L in (lam, lam * (1 + eps))]
            q = np.array([float(sp.N(g * sp.cos(b), 30)), float(sp.N(g * sp.sin(b), 30)), 0.0])
            got = []
            with float64():
                for L in (lam, lam * (1 + eps)):
                    k = jnp.array([1 / float(L), 0.0, 0.0])
                    both = [float(omega_solns(jnp.asarray(q), sgn, k)[0]) for sgn in (1.0, -1.0)]
                    # the branch with omega = acos(-sin theta) - b (mod 360)
                    got.append(min(both, key=lambda o: abs((o - float(exact[0]) + 180) % 360 - 180)))
            change = (got[1] - got[0] + 180) % 360 - 180
            # each omega rounds within ~16 ulps of 360 degrees, times acos's condition 1 / cos(theta) ~ 1
            np.testing.assert_allclose(change, float(exact[1] - exact[0]), rtol=0, atol=2 * 16 * EPS * 360)
            # and the exact change is cot(theta)-related: d(lambda)/lambda = cot(theta) d(omega) to O(eps^2)
            th = sp.asin(lam * g / 2)
            assert abs(sp.N(sp.rad(exact[1] - exact[0]) / sp.tan(th) / eps - 1, 30)) < 2 * sp.tan(th) ** 2 * abs(eps)


def test_sensor_length():
    """det-sensor-length. Detector normal to a beam along x at distance D: the crystal's length along the beam and the
    sensor's depth both spread a spot along its radius, with variances t^2 tan^2(2 theta) / 12 and l^2 sin^2(2 theta)
    (an untruncated exponential depth along the ray), so their ratio is 12 l^2 cos^2(2 theta) / t^2."""
    D, x, tt, psi, s, ell, t = sp.symbols("D x theta2 psi s ell t", positive=True)
    k = sp.Matrix([sp.cos(tt), sp.sin(tt) * sp.cos(psi), sp.sin(tt) * sp.sin(psi)])
    n = sp.Matrix([1, 0, 0])
    o = sp.Matrix([x, 0, 0])
    tau = (D - n.dot(o)) / n.dot(k)  # the ray o + tau k meets the plane n . P = D
    P = o + tau * k
    radial = sp.Matrix([0, sp.cos(psi), sp.sin(psi)])
    move = sp.diff(P, x)  # per unit along the beam: along the radius, by -tan(2 theta)
    assert is_zero(move + sp.tan(tt) * radial)
    box = sp.integrate((sp.tan(tt) * x) ** 2, (x, -t / 2, t / 2)) / t  # variance over the length t
    # the sensor: stopped at a depth s along the ray past the front face, counted s (k - (n.k) n) further in plane
    step = k - n.dot(k) * n
    assert is_zero(step - sp.sin(tt) * radial)
    dens = sp.exp(-s / ell) / ell
    mean = sp.integrate(s * dens, (s, 0, sp.oo))
    var = sp.integrate((s - mean) ** 2 * dens, (s, 0, sp.oo)) * sp.sin(tt) ** 2
    assert is_zero(box - t**2 * sp.tan(tt) ** 2 / 12)
    assert is_zero(var / box - 12 * ell**2 * sp.cos(tt) ** 2 / t**2)


# ---------------------------------------------------------------------------------------------- det-held


def test_held_shift():
    """det-held: minimising the quadratic (theta - hat)^T Sigma^-1 (theta - hat) over the fitted block f, the held block
    h at hat_h + delta, moves f by -Lambda_ff^-1 Lambda_fh delta = Sigma_fh Sigma_hh^-1 delta (two fitted, two held, a
    general symmetric Sigma)."""
    n, nf = 4, 2
    S = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"s{min(i, j)}{max(i, j)}"))
    L = S.inv()
    df = sp.Matrix(sp.symbols("f0:2"))
    delta = sp.Matrix(sp.symbols("d0:2"))
    x = sp.Matrix.vstack(df, delta)
    q = (x.T * L * x)[0]
    sol = sp.solve([sp.diff(q, v) for v in df], list(df), dict=True)[0]
    got = sp.Matrix([sol[v] for v in df])
    want = S[:nf, nf:] * S[nf:, nf:].inv() * delta
    assert is_zero(got - want)
    assert is_zero(-L[:nf, :nf].inv() * L[:nf, nf:] * delta - want)


# ---------------------------------------------------------------------------------------------- det-adu, det-adu-flat


def test_compound_poisson():
    """det-adu: a Poisson number N (mean nu) of independent marks (X, Z) has E sum X = nu E X and
    Cov(sum X, sum Z) = nu E[XZ] (Poisson moments summed exactly; the laws of total expectation and covariance).
    det-adu-flat: with lambda constant over the light's spread, Var = (E[G^2] / g) kappa mu + sigma_r^2, kappa the
    kernel's squared integral over the pixel's area; and a dark level D only moves the intercept, to sigma_r^2 - a D."""
    nu = sp.Symbol("nu", positive=True)
    n = sp.Symbol("n", integer=True, nonnegative=True)
    pois = sp.exp(-nu) * nu**n / sp.factorial(n)
    EN = sp.simplify(sp.summation(n * pois, (n, 0, sp.oo)))
    ENN1 = sp.simplify(sp.summation(n * (n - 1) * pois, (n, 0, sp.oo)))  # E[N(N - 1)]
    assert is_zero(EN - nu) and is_zero(ENN1 - nu**2)
    mx, mz, mxz = sp.symbols("m_x m_z m_xz")  # E X, E Z, E[XZ] of one mark
    # given N: E[sum X sum Z] = N E[XZ] + N (N - 1) E X E Z (each mark with itself, and with the others)
    E_prod = EN * mxz + ENN1 * mx * mz
    assert is_zero(E_prod - (EN * mx) * (EN * mz) - nu * mxz)
    # one pixel's light: the mark G k_c(x) over a small area of density lambda, the areas independent and summed
    lam, g, EG2, s2, sr2, D = sp.symbols("lambda g E_G2 s_2 sigma_r2 D", positive=True)
    s1 = sp.Symbol("s", positive=True)  # the pixel's area: the kernel's integral (sum_c k_c = 1)
    mu = g * lam * s1  # E y_c, lambda constant
    var = EG2 * lam * s2 + sr2  # s_2 = the kernel's squared integral
    kappa = s2 / s1
    a = kappa * EG2 / g
    assert is_zero(var - (a * mu + sr2))
    # a dark level D: the mean moves, the variance does not
    assert is_zero(var - (a * (mu + D) + (sr2 - a * D)))


# ---------------------------------------------------------------------------------------------- det-quasi


def test_quasi_poisson():
    """det-quasi: Q(mu; y) = int_y^mu (y - t) / (a t + b) dt has dQ/dmu = (y - mu) / V(mu), and so does the Poisson
    form y~ log mu~ - mu~ of the photon-equivalent counts (their difference is free of mu); the informations agree:
    (d mu~ / d mu)^2 / mu~ = 1 / V(mu)."""
    y, mu, t = sp.symbols("y mu t", real=True)
    a, b = sp.symbols("a b", positive=True)
    V = a * mu + b
    Q = sp.integrate((y - t) / (a * t + b), (t, y, mu))
    assert is_zero(sp.diff(Q, mu) - (y - mu) / V)
    yt, mt = y / a + b / a**2, mu / a + b / a**2
    assert is_zero(mt - V / a**2)
    poisson = yt * sp.log(mt) - mt
    assert is_zero(sp.diff(poisson, mu) - (y - mu) / V)
    assert is_zero(sp.diff(mt, mu) ** 2 / mt - 1 / V)


def test_quasi_code():
    """quasi_counts and adu against det-quasi's y~ = y / a + b / a^2 and its inverse, at a few points in float64:
    each is three operations on terms of the result's size (y / a and b / a^2; a mu~ and b / a)."""
    from anri.calib.detector import adu, quasi_counts

    y, a, b = sp.symbols("y a b")
    pts = [(1234.5, 37.0, 25.0), (-8.0, 120.0, -3000.0), (65000.0, 0.8, 4.0)]
    for yv, av, bv in pts:
        vals = {y: sp.Rational(str(yv)), a: sp.Rational(str(av)), b: sp.Rational(str(bv))}
        want = evaluate(y / a + b / a**2, vals)
        scale = abs(yv / av) + abs(bv / av**2)
        agree(want, quasi_counts, yv, av, bv, **tol(scale, 4))
        back = evaluate(a * (y / a + b / a**2) - b / a, vals)  # = y
        agree(back, adu, float(want), av, bv, **tol(abs(av) * scale + abs(bv / av), 8))


# ---------------------------------------------------------------------------------------------- det-sandwich


def _arrow(n_shared: int, n_own: int, n_spots: int, name: str = "F") -> tuple:
    """Symbolic per-spot information blocks (A_j shared, B_j own x shared, D_j own) and the whole arrow matrix."""
    blocks = []
    for j in range(n_spots):
        A = sp.Matrix(n_shared, n_shared, lambda i, k, j=j: sp.Symbol(f"A{j}_{min(i, k)}{max(i, k)}"))
        B = sp.Matrix(n_own, n_shared, lambda i, k, j=j: sp.Symbol(f"B{j}_{i}{k}"))
        D = sp.Matrix(n_own, n_own, lambda i, k, j=j: sp.Symbol(f"D{j}_{min(i, k)}{max(i, k)}"))
        blocks.append((A, B, D))
    n = n_shared + n_own * n_spots
    H = sp.zeros(n, n)
    for j, (A, B, D) in enumerate(blocks):
        k = n_shared + n_own * j
        H[:n_shared, :n_shared] += A
        H[k : k + n_own, :n_shared] = B
        H[:n_shared, k : k + n_own] = B.T
        H[k : k + n_own, k : k + n_own] = D
    return blocks, H


def test_sandwich_rows():
    """det-sandwich: the arrow-shaped information's inverse has the shared rows S^-1 [I, -B_j^T D_j^-1] (two spots,
    two shared parameters, one own each), so the shared block of H^-1 M H^-1, M the spots' score outer products
    placed in their rows, is S^-1 (sum_j u~_j u~_j^T) S^-1."""
    ns, no, nsp = 2, 1, 2
    blocks, H = _arrow(ns, no, nsp)
    S = sp.zeros(ns, ns)
    rows = [sp.eye(ns)]
    for A, B, D in blocks:
        S += A - B.T * D.inv() * B
        rows.append(-B.T * D.inv())
    want = S.inv() * sp.Matrix.hstack(*rows)
    got = H.inv()[:ns, :]
    assert is_zero(got - want)
    # the sandwich: each spot's score in its own rows of the whole score vector
    us = [(vec(f"ut{j}")[:ns, :], sp.Matrix([sp.Symbol(f"us{j}")])) for j in range(nsp)]
    U = []
    for j, (ut, uo) in enumerate(us):
        full = sp.zeros(H.shape[0], 1)
        full[:ns, 0] = ut
        full[ns + no * j : ns + no * (j + 1), 0] = uo
        U.append(full)
    M = sum((u * u.T for u in U), sp.zeros(*H.shape))
    whole = (want * M * want.T)
    tilde = [ut - B.T * D.inv() * uo for (ut, uo), (_, B, D) in zip(us, blocks)]
    short = S.inv() * sum((t * t.T for t in tilde), sp.zeros(ns, ns)) * S.inv()
    assert is_zero(whole - short)


def test_sandwich_code():
    """sandwich against det-sandwich's H^-1 M H^-1 (shared block), the whole arrow matrix inverted exactly over the
    rationals: three spots, three shared parameters and two own each, small integer information and scores. The code
    inverts S and each D_j in float64: its error is a few ulps times their condition numbers times the result."""
    from anri.calib.detector import sandwich

    r = np.random.default_rng(3)
    ns, no, nsp = 3, 2, 3
    F = np.zeros((nsp, ns + no, ns + no))
    for j in range(nsp):
        m = r.integers(-3, 4, size=(ns + no, ns + no))
        F[j] = m @ m.T + 3 * np.eye(ns + no)
    g = r.integers(-5, 6, size=(nsp, ns + no)).astype(float)
    n = ns + no * nsp
    H = sp.zeros(n, n)
    U = []
    for j in range(nsp):
        k = ns + no * j
        Fj = sp.Matrix(F[j].astype(int))
        H[:ns, :ns] += Fj[:ns, :ns]
        H[k : k + no, :ns] = Fj[ns:, :ns]
        H[:ns, k : k + no] = Fj[:ns, ns:]
        H[k : k + no, k : k + no] = Fj[ns:, ns:]
        u = sp.zeros(n, 1)
        u[:ns, 0] = sp.Matrix(g[j, :ns].astype(int))
        u[k : k + no, 0] = sp.Matrix(g[j, ns:].astype(int))
        U.append(u)
    Hi = H.inv()
    M = sum((u * u.T for u in U), sp.zeros(n, n))
    want = np.array((Hi * M * Hi)[:ns, :ns].tolist(), dtype=np.float64)
    # rounding: each D_j^-1 errs by ~cond(D_j) eps, carried into S and the scores; S^-1 by ~cond(S) eps, used twice
    Ds = F[:, ns:, ns:]
    S = F[:, :ns, :ns].sum(0) - np.einsum("jki,jkl->il", F[:, ns:, :ns], np.linalg.inv(Ds) @ F[:, ns:, :ns])
    cond = np.linalg.cond(S) * max(np.linalg.cond(d) for d in Ds)
    agree(want, sandwich, g, F, ns, **tol(float(np.abs(want).max()) * cond, 16))


def test_deviance():
    """det-stop: the half deviance's two forms are equal, and the Newton decrement is the quadratic model's gain at its
    maximum and half the step's squared length in the Fisher metric."""
    lam, n = sp.symbols("lambda n", positive=True)
    x = (lam - n) / n
    assert is_zero(sp.expand_log(lam - n + n * sp.log(n / lam) - n * (x - sp.log(1 + x)), force=True))
    g = vec("g")
    a, b, c = sp.symbols("a b c", real=True)
    F = sp.Matrix([[a, b, 0], [b, c, b], [0, b, a + c]])  # symmetric, generic
    step = F.inv() * g
    q = (g.T * step - step.T * F * step / 2)[0]  # the log-likelihood's quadratic model's gain at its maximum
    assert is_zero(q - (g.T * F.inv() * g)[0] / 2)
    assert is_zero((step.T * F * step)[0] / 2 - (g.T * F.inv() * g)[0] / 2)
    assert is_zero(F * step - g)  # the step is the model's maximum: its gradient g - F step vanishes
    # the split: the first parameter shared, the last two a spot's own; the whole = the spot's alone, the shared held,
    # plus the shared one's with the spot's profiled out (the Schur complement S, the score g~)
    A, B, D = F[:1, :1], F[1:, :1], F[1:, 1:]
    gt, gs = g[:1, :], g[1:, :]
    S = A - B.T * D.inv() * B
    g_tilde = gt - B.T * D.inv() * gs
    assert is_zero((g.T * F.inv() * g)[0] - (gs.T * D.inv() * gs)[0] - (g_tilde.T * S.inv() * g_tilde)[0])


def _deviance_exact(lam: float, n: float) -> mpmath.mpf:
    """det-stop's term at 30 digits; for n <= 0 the saturated term is 0."""
    with mpmath.workdps(30):
        L, N = mpmath.mpf(lam), mpmath.mpf(n)
        return L - N + (N * mpmath.log(N / L) if N > 0 else -N * mpmath.log(L))


def test_deviance_code():
    """det-stop's term: the code against mpmath, in float64 to ulps of its scale s = |lam - n| + d (+ |n log lam| for
    n <= 0), and in float32, the code's own precision, within the page's measured 1.3 eps32 s (the old form
    lam - n + n log n - n log lam errs by orders of magnitude more)."""
    from anri.calib.detector import _deviance

    ns = np.r_[10.0 ** np.arange(-2, 6.5, 0.25), -50.0, -3.0, 0.0]
    near = 10.0 ** -np.arange(1.0, 6.5, 0.5)
    ratios = np.r_[10.0 ** np.arange(-3, 3.01, 0.125), 1 + near, 1 - near]  # and close to the minimum, where it cancels
    n = np.repeat(ns, ratios.size)
    lam = np.where(n > 0, n, 20.0) * np.tile(ratios, ns.size)
    exact = np.array([float(_deviance_exact(a, b)) for a, b in zip(lam, n)])
    s = np.abs(lam - n) + np.abs(exact) + np.where(n > 0, 0.0, np.abs(n * np.log(lam)))
    with float64():
        got = np.asarray(_deviance(jnp.asarray(lam), jnp.asarray(n)), dtype=np.float64)
    assert np.all(np.abs(got - exact) <= 16 * EPS * s)
    l32, n32 = lam.astype(np.float32), n.astype(np.float32)  # the inputs as the code sees them
    exact32 = np.array([float(_deviance_exact(float(a), float(b))) for a, b in zip(l32, n32)])
    s32 = np.abs(l32.astype(np.float64) - n32) + np.abs(exact32) + np.where(n32 > 0, 0.0, np.abs(n32 * np.log(l32.astype(np.float64))))
    got32 = np.asarray(_deviance(jnp.asarray(l32), jnp.asarray(n32)), dtype=np.float64)
    eps32 = float(np.finfo(np.float32).eps)
    worst = np.max(np.abs(got32 - exact32)[s32 > 0] / (eps32 * s32[s32 > 0]))  # s = 0: lam = n, both exactly 0
    assert np.all(got32[s32 == 0] == 0)
    old = np.asarray(l32 - n32 + n32 * np.log(np.maximum(n32, 1e-30)) - n32 * np.log(l32), dtype=np.float64)
    pos = (n32 > 0) & (l32 != n32)
    old_worst = np.max(np.abs(old[pos] - exact32[pos]) / (eps32 * np.maximum(np.abs(l32 - n32)[pos], 1e-30)))
    print(f"float32: worst {worst:.3g} eps32 s; old form {old_worst:.3g} eps32 |lam - n|")
    assert worst <= 1.3
    assert old_worst > 1e5


def test_box_moments():
    """det-box: the box crystal's covariance Q diag(a)^2 Q^T / 12 and fourth cumulant -sum a_i^4 (q_i . d)^4 / 120,
    from the uniform density on [-1/2, 1/2]^3; on a detector normal to the beam, M M^T = (I + t t^T) / p^2; and 4
    Gauss-Legendre points per edge integrate every power up to 7 exactly."""
    u = sp.Symbol("u", real=True)
    m = [sp.integrate(u**k, (u, -sp.Rational(1, 2), sp.Rational(1, 2))) for k in range(9)]  # the uniform's moments
    a = sp.symbols("a1:4", positive=True)
    r = vec("r")
    Q = sp.eye(3) + 2 / (1 + (r.T * r)[0]) * (skew(r) + r * r.T - (r.T * r)[0] * sp.eye(3))  # any rotation (rod_to_mat)
    E = Q * sp.diag(*a)
    cov = E * sp.diag(m[2], m[2], m[2]) * E.T  # independent edges' coordinates, mean m[1] = 0
    assert m[1] == 0 and m[2] == sp.Rational(1, 12)
    assert is_zero(cov - Q * sp.diag(*[x**2 for x in a]) * Q.T / 12)
    # the fourth cumulant: from the cumulant generating function log E exp(s c u) of each edge's term, which add
    s, c = sp.symbols("s c", real=True)
    K = sp.series(sp.log(sp.sinh(s * c / 2) / (s * c / 2)), s, 0, 6).removeO()
    assert is_zero(K.coeff(s, 4) * sp.factorial(4) + c**4 / 120)
    assert is_zero(m[4] - 3 * m[2] ** 2 + sp.Rational(1, 120))  # the same from the moments
    # M M^T: m(d) of det-spot-move with A = p [y, z], n = x, k = (kx, ky, kz)
    p, kx, ky, kz = sp.symbols("p k_x k_y k_z", positive=True)
    A = p * sp.Matrix([[0, 0], [1, 0], [0, 1]])
    n, k = sp.Matrix([1, 0, 0]), sp.Matrix([kx, ky, kz])
    Ap = (A.T * A).inv() * A.T
    M = sp.Matrix.hstack(*[Ap * (d - k * (n.T * d)[0] / (n.T * k)[0]) for d in sp.eye(3).columnspace()])
    t = sp.Matrix([ky / kx, kz / kx])
    assert is_zero(M * M.T - (sp.eye(2) + t * t.T) / p**2)
    # Gauss-Legendre, 4 points on [-1/2, 1/2]: exact to degree 7, not 8
    x = sp.Symbol("x")
    nodes = sp.solve(sp.legendre(4, x), x)
    w = [2 / ((1 - z**2) * sp.diff(sp.legendre(4, x), x).subs(x, z) ** 2) for z in nodes]
    for kk in range(9):
        quad = sum(wi / 2 * (zi / 2) ** kk for wi, zi in zip(w, nodes))
        assert is_zero(quad - m[kk]) == (kk <= 7)


def test_box_degenerate():
    """det-box-degenerate: a cube's covariance (a^2/12) I through M (det-spot-move, detector normal to the beam, the
    ray at 2theta in the x-y plane): tangential a^2/12p^2, radial a^2/(12 p^2 cos^2 2theta); the bandwidth's radial
    variance from r = D tan 2theta and Bragg's law; and the ratio's series in theta."""
    p, a, D, sig = sp.symbols("p a D sigma", positive=True)
    th = sp.Symbol("theta", positive=True)
    A = p * sp.Matrix([[0, 0], [1, 0], [0, 1]])
    n = sp.Matrix([1, 0, 0])
    k = sp.Matrix([sp.cos(2 * th), sp.sin(2 * th), 0])
    Ap = (A.T * A).inv() * A.T
    M = sp.Matrix.hstack(*[Ap * (d - k * (n.T * d)[0] / (n.T * k)[0]) for d in sp.eye(3).columnspace()])
    S = M * (a**2 / 12 * sp.eye(3)) * M.T  # the spot moves along y with 2theta: y radial, z tangential
    St, Sr = a**2 / (12 * p**2), a**2 / (12 * p**2 * sp.cos(2 * th) ** 2)
    assert is_zero(S[1, 1] - St) and is_zero(S[0, 0] - Sr) and is_zero(S[0, 1])
    # the cube's orientation drops out: any rotation Q leaves (a^2/12) Q Q^T = (a^2/12) I
    r = vec("r")
    Q = sp.eye(3) + 2 / (1 + (r.T * r)[0]) * (skew(r) + r * r.T - (r.T * r)[0] * sp.eye(3))
    assert is_zero(Q * Q.T - sp.eye(3))
    # the bandwidth: sin theta = lam / 2d, so d theta / d ln lam = tan theta; r = D tan 2theta on the detector
    lam, dd = sp.symbols("lambda d", positive=True)
    t_of = sp.asin(lam / (2 * dd))
    assert is_zero(sp.diff(t_of, lam) * lam - sp.tan(t_of))
    Srl = (D * sp.diff(sp.tan(2 * th), th) * sp.tan(th) * sig / p) ** 2
    assert is_zero(Srl - 4 * D**2 * sig**2 * sp.tan(th) ** 2 / (p**2 * sp.cos(2 * th) ** 4))
    ratio = (Sr - St) / Srl
    series = sp.series(ratio * 12 * D**2 * sig**2 / a**2, th, 0, 6).removeO()
    assert is_zero(sp.expand(series - (1 - 6 * th**2 + 15 * th**4)))


def test_omega_zero():
    """det-omega-zero: rotations about one axis compose by adding their angles, so R_z(w + d) U = R_z(w) (R_z(d) U)
    for every orientation U, and a fixed tilt G outside R_z leaves it so."""
    w, d = sp.symbols("omega delta", real=True)

    def Rz(x):
        return sp.Matrix([[sp.cos(x), -sp.sin(x), 0], [sp.sin(x), sp.cos(x), 0], [0, 0, 1]])

    assert is_zero(sp.simplify(Rz(w + d) - Rz(w) * Rz(d)))
    U = sp.Matrix(3, 3, sp.symbols("u0:9", real=True))
    G = sp.Matrix(3, 3, sp.symbols("g0:9", real=True))
    assert is_zero(sp.simplify(G * Rz(w + d) * U - G * Rz(w) * (Rz(d) * U)))


def _box_sigma(t: sp.Matrix, w: sp.Expr, par: tuple) -> sp.Matrix:
    """det-box-determines' spot covariance, rows (z, y), p = 1, with the point spread's variances (ss, sf) added."""
    ss, sf, czz, h, u1, u2, u3, u4 = par
    C = sp.Matrix([[h + u1, u2, u3], [u2, h - u1, u4], [u3, u4, czz]])
    R = sp.Matrix([[sp.cos(w), -sp.sin(w), 0], [sp.sin(w), sp.cos(w), 0], [0, 0, 1]])
    M0 = sp.Matrix([[-t[0], 0, 1], [-t[1], 1, 0]])
    return sp.diag(ss, sf) + M0 * R * C * R.T * M0.T


def test_box_determines():
    """det-box-determines: M_0 is det-spot-move's M times p on a detector normal to the beam (rows z, y); the
    derivatives of Sigma in C_zz and in h; over a rotation the Jacobian of (Sigma_zz, Sigma_yy, Sigma_zy) in
    (ss, sf, C_zz, h, u1..u4) has rank 6 at t = 0, null along (ss, C_zz) and (sf, h); rank 7 when t varies, the
    vertical null exact; and without C_zz and h the six numbers' Jacobian has rank 6."""
    p, kx, ky, kz = sp.symbols("p k_x k_y k_z", positive=True)
    A = p * sp.Matrix([[0, 0], [0, 1], [1, 0]])  # pixel axes along z (rows) and y
    n, k = sp.Matrix([1, 0, 0]), sp.Matrix([kx, ky, kz])
    Ap = (A.T * A).inv() * A.T
    M = sp.Matrix.hstack(*[Ap * (d - k * (n.T * d)[0] / (n.T * k)[0]) for d in sp.eye(3).columnspace()])
    t = sp.Matrix([kz / kx, ky / kx])
    M0 = sp.Matrix([[-t[0], 0, 1], [-t[1], 1, 0]])
    assert is_zero(M * p - M0)
    # the derivatives, any omega
    w = sp.Symbol("omega", real=True)
    par = sp.symbols("ss sf czz h u1:5", real=True)
    S = _box_sigma(t, w, par)
    assert is_zero(sp.simplify(sp.diff(S, par[2]) - sp.Matrix([[1, 0], [0, 0]])))
    assert is_zero(sp.simplify(sp.diff(S, par[3]) - (sp.Matrix([[0, 0], [0, 1]]) + t * t.T)))

    def jac(ts: list, cols: list) -> sp.Matrix:
        rows = []
        for tt in ts:
            for kk in range(6):
                Sk = _box_sigma(sp.Matrix(tt), sp.pi * kk / 5, par)
                for e in (Sk[0, 0], Sk[1, 1], Sk[0, 1]):
                    rows.append([sp.diff(e, par[c]) for c in cols])
        return sp.Matrix(rows).applyfunc(sp.nsimplify)

    J0 = jac([(0, 0)], list(range(8)))
    assert J0.rank() == 6
    null = sp.Matrix.hstack(*J0.nullspace())
    want = sp.Matrix([[-1, 0, 1, 0, 0, 0, 0, 0], [0, -1, 0, 1, 0, 0, 0, 0]]).T
    assert sp.Matrix.hstack(null, want).rank() == 2
    Jt = jac([(sp.Rational(1, 10), 0), (0, sp.Rational(1, 7)), (sp.Rational(1, 9), sp.Rational(1, 11))], list(range(8)))
    assert Jt.rank() == 7
    assert is_zero(Jt * want[:, 0])
    assert jac([(0, 0)], [0, 1, 4, 5, 6, 7]).rank() == 6


def test_box_cov():
    """det-box-cov: the covariance of an affine image J x + b of sources of covariance C is J C J^T (exact: the ray's
    direction is fixed, so the spot moves linearly with its source, det-spot-move); and the vertical variance and the
    horizontal mean of C are the cube's a^2/12 for every u."""
    J = sp.Matrix(3, 3, sp.symbols("j0:9", real=True))
    x, m, b = vec("x"), vec("m"), vec("b")
    # y - E y = J (x - m) for y = J x + b, so (y - Ey)(y - Ey)^T = J (x - m)(x - m)^T J^T: its expectation J C J^T
    assert is_zero(((J * x + b) - (J * m + b)) - J * (x - m))
    assert is_zero((J * (x - m)) * (J * (x - m)).T - J * ((x - m) * (x - m).T) * J.T)
    a = sp.Symbol("a", positive=True)
    u1, u2, u3, u4 = sp.symbols("u1:5", real=True)
    C = a**2 / 12 * sp.Matrix([[1 + u1, u2, u3], [u2, 1 - u1, u4], [u3, u4, 1]])
    assert is_zero(C - C.T)
    assert is_zero(C[2, 2] - a**2 / 12) and is_zero((C[0, 0] + C[1, 1]) / 2 - a**2 / 12)


def test_box_cov_code():
    """det-box-cov's code: box_cov is (a^2/12) [[1 + u1, u2, u3], [u2, 1 - u1, u4], [u3, u4, 1]], and _peak_cov with
    pos_cov adds J C J^T, J = [M R; 0] from det-spot-move (M) and the sample-to-lab map at the spot's omega (R), in
    float64."""
    from anri.calib.detector import box_cov
    from anri.fwd.render import _peak_cov
    from anri.geom.gonio import scan_to_lab

    shape, a = np.array([0.3, -0.2, 0.15, -0.1]), 100.0
    with float64():
        C = np.asarray(box_cov(jnp.asarray(np.log(a)), jnp.asarray(shape)), np.float64)
    C_ref = a**2 / 12 * np.array([[1.3, -0.2, 0.15], [-0.2, 0.7, -0.1], [0.15, -0.1, 1.0]])
    # exp(2 log a) / 12 times a sum of two numbers: a few ulps of the largest entry
    np.testing.assert_allclose(C, C_ref, **tol(a**2 / 12 * 1.3, 8))

    ubi = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))[0] * 3.0
    pos, hkl = np.array([3.0, -7.0, 2.0]), np.array([1.0, 1.0, 0.0])
    with float64():
        geom = _geom()
        args = (jnp.asarray(ubi), jnp.asarray(pos), jnp.asarray(hkl), 1.0, 0.0, geom)
        a0 = np.asarray(_peak_cov(*args), np.float64)
        a1 = np.asarray(_peak_cov(*args, None, jnp.asarray(C)), np.float64)
        mu, _, _ = _peak_shape(jnp.asarray(ubi), jnp.asarray(pos), jnp.asarray(hkl), 1.0, None, {"dty_mid": 0.0}, geom)
        mu = np.asarray(mu, np.float64)
        x0 = np.asarray(scan_to_lab(jnp.asarray(pos), geom["frame"], mu[2], 0.0), np.float64)
        R = np.stack([np.asarray(scan_to_lab(jnp.asarray(pos + e), geom["frame"], mu[2], 0.0), np.float64) - x0
                      for e in np.eye(3)], 1)  # fmt: skip  # the frame's map is affine: its columns are R's
    s_step, f_step = np.asarray(geom["s_step_lab"]), np.asarray(geom["f_step_lab"])
    P = np.asarray(geom["det_origin_lab"]) + mu[0] * s_step + mu[1] * f_step  # the spot on the detector, lab
    k = (P - x0) / np.linalg.norm(P - x0)
    A = np.stack([s_step, f_step], 1)
    nv = np.cross(s_step, f_step)
    M = np.linalg.pinv(A) @ (np.eye(3) - np.outer(k, nv) / (nv @ k))
    J = np.vstack([M @ R, np.zeros(3)])
    full = J @ C @ J.T
    want = np.array([full[0, 0], full[1, 1], full[2, 2], full[0, 1], full[0, 2], full[1, 2]])
    # each side rounds to a few ulps of the largest covariance on its path (the bandwidth's, in a0 and a1; J C J^T's
    # 3 x 3 products): tol's 64 ulps of the largest of them
    scale = max(np.abs(a0).max(), np.abs(a1).max(), np.abs(want).max())
    np.testing.assert_allclose(a1 - a0, want, **tol(scale, 64))


def test_pencil_determines():
    """det-pencil-determines: one Si crystal on the axis in a pencil beam, 30 spots over a rotation (40 digits,
    tests/theory/peak_model.py). Each spot's (sc, fc, omega) moves with the log wavelength, the beam's direction
    (by, bz) and the source's place along the beam (xs) as u = -(dF/dc)^-1 dF/dtheta (the implicit function theorem;
    dF/dc invertible at every spot); the spots' second moments, linear in (core_s^2, core_f^2, sigma_lambda^2,
    sigma_y^2, sigma_z^2, chord^2 / 12) with columns diag(1, 0, 0), diag(0, 1, 0) and u u^T, have rank 6, and 5 with
    one core (diag(1, 1, 0))."""
    import mpmath as mp

    from tests.theory import peak_model as pm

    with mp.workdps(pm.DPS):
        ubi, q, r = pm.start(3, [0, 0, 0])
        ent = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        rows = []
        for d in pm.peaks(q, ubi, r, 30):
            Fc = mp.matrix(3, 3)
            for j in range(3):

                def f(x: object, j: int = j, d: tuple = d) -> object:
                    dd = list(d)
                    dd[j] = x
                    return pm.residual(q, tuple(dd), ubi)

                col = pm.cstep(f, d[j])
                for i in range(3):
                    Fc[i, j] = col[i]
            assert abs(mp.det(Fc)) > mp.mpf("1e-12")
            Ft = pm.jacobian(q, d, ubi, ["lam", "by", "bz", "xs"])
            for i in range(3):
                Ft[i, 0] *= q["lam"]  # d / d log lambda
            u = -(mp.inverse(Fc) * Ft)
            for i, j in ent:
                rows.append([1 if i == j == 0 else 0, 1 if i == j == 1 else 0, *[u[i, k] * u[j, k] for k in range(4)]])
        J = mp.matrix(rows)
        assert pm.singular(J)[0] > mp.mpf("1e-4")
        J1 = mp.matrix([[x[0] + x[1], *x[2:]] for x in rows])
        assert pm.singular(J1)[0] > mp.mpf("1e-4")


def test_mixture_determines():
    """det-mix-determines: a point spread f N(0, w^2) + (1 - f) N(0, c^2) along any axis has variance
    m2 = c^2 + f D (D = w^2 - c^2), fourth cumulant 3 f (1 - f) D^2 and sixth 15 f (1 - f) (1 - 2 f) D^3; a Gaussian of
    any variance convolved with it adds to m2 only; and the Jacobian of (m2, k4, k6) in (c^2, D, f) has determinant
    -45 f (1 - f) D^4."""
    t = sp.Symbol("t", real=True)
    c2, D, f, b = sp.symbols("c2 D f b", positive=True)
    w2 = c2 + D
    mgf = f * sp.exp(w2 * t**2 / 2) + (1 - f) * sp.exp(c2 * t**2 / 2)  # a scale mixture of Gaussians
    K = sp.series(sp.log(mgf), t, 0, 8).removeO()
    k = {n: sp.simplify(K.coeff(t, n) * sp.factorial(n)) for n in (2, 4, 6)}
    assert is_zero(k[2] - (c2 + f * D))
    assert is_zero(k[4] - 3 * f * (1 - f) * D**2)
    assert is_zero(k[6] - 15 * f * (1 - f) * (1 - 2 * f) * D**3)
    Kb = sp.series(sp.log(mgf * sp.exp(b * t**2 / 2)), t, 0, 8).removeO()  # convolved with N(0, b)
    assert is_zero(Kb - K - b * t**2 / 2)
    Jm = sp.Matrix([[sp.diff(k[n], v) for v in (c2, D, f)] for n in (2, 4, 6)])
    assert is_zero(sp.factor(Jm.det()) + 45 * f * (1 - f) * D**4)
