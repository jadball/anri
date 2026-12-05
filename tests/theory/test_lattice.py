"""Proofs of docs/source/theory/lattice.rst: the lattices a space group allows, a line's 2theta, the pattern's model
and a line's strain."""

import numpy as np
import sympy as sp

from anri.crystal import lattice, structure
from anri.index import lattice as fit_lattice
from anri.maths.utils import float64
from tests.theory.common import agree, evaluate, is_zero, rank, tol
from tests.theory.test_crystal import LAUE, proper_parts

# the dimension of V for each Laue class (lattice.rst): the free lattice parameters
DIM = {"m-3m": 1, "m-3": 1, "6/mmm": 2, "6/m": 2, "-3m": 2, "-3": 2, "4/mmm": 2, "4/m": 2, "mmm": 3, "2/m": 4,
       "-1": 6}  # fmt: skip
PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def sym_matrix(x: list) -> sp.Matrix:
    return sp.Matrix([[x[0], x[5], x[4]], [x[5], x[1], x[3]], [x[4], x[3], x[2]]])  # in PAIRS order


def project(X: sp.Matrix, ops: list) -> sp.Matrix:
    """lat-project: the average of R X R^T over the rotation parts (R and -R give the same term)."""
    return sum((R * X * R.T for R in ops), sp.zeros(3, 3)) / len(ops)


def test_project():
    """lat-project: Pi(X) is kept by every operation, Pi(Pi(X)) = Pi(X), and the range of Pi on symmetric matrices
    has the dimension lattice.rst gives, for a space group of each Laue class."""
    x = sp.symbols("x0:6", real=True)
    X = sym_matrix(list(x))
    for name, (sg, _, _) in LAUE.items():
        ops = proper_parts(sg)
        PX = project(X, ops)
        for R in ops:
            assert is_zero(R * PX * R.T - PX), name
        assert is_zero(project(PX, ops) - PX), name
        upper = [PX[i, j] for i, j in PAIRS]
        assert rank(sp.Matrix([[sp.diff(e, v) for v in x] for e in upper])) == DIM[name], name


def test_metric_basis_code():
    """lat-metric: metric_basis is Pi(S_ij) for the first independent (ij) of lattice.rst's order, as many as the
    dimension of V; each kept exactly by the group (n X_k integers)."""
    for name, (sg, _, _) in LAUE.items():
        ops = proper_parts(sg)
        kept, expected = [], []
        for i, j in PAIRS:
            S = sp.zeros(3, 3)
            S[i, j] = S[j, i] = 1
            PS = project(S, ops)
            M = sp.Matrix([[e for e in K] for K in [*kept, PS]])
            if rank(M) == len(kept) + 1:
                kept.append(PS)
                expected.append(evaluate(PS, {}))
        got = lattice.metric_basis(structure.symmetry_matrices(sg))
        assert len(got) == DIM[name] == len(expected), name
        # entries are integers over n <= 48: each rounds once, by half an ulp of at most 1
        np.testing.assert_allclose(got, np.array(expected), **tol(1.0, 1))


def test_two_theta_code():
    """lat-tth with lat-metric: 2 asin(lambda sqrt(q . p) / 2), in degrees, at rational points."""
    p = [sp.Rational(3, 25), sp.Rational(1, 20), sp.Rational(1, 40)]
    q = [[1, 0, 0], [1, 2, 1], [sp.Rational(4, 3), sp.Rational(1, 2), 3], [2, 2, 2]]
    wl = sp.Rational(2844, 10000)
    expected = np.array([evaluate(2 * sp.asin(wl * sp.sqrt(sum(a * b for a, b in zip(qq, p))) / 2) * 180 / sp.pi, {})
                         for qq in q])  # fmt: skip
    # a sum of positive terms, a square root and asin(x) with x < 0.3 (condition below 1.1): a few ulps of 2theta
    agree(expected, fit_lattice.two_theta, np.array(p, float), np.array(q, float), float(wl),
          **tol(float(expected.max())))  # fmt: skip


def test_lines_code():
    """Lines: the 101 form of a hexagonal phase (P6_3/mmc) is one line of 12 reflections; 333 and 511 of a cubic
    phase (Fm-3m) one line of 8 + 24, whatever its lattice."""
    hex_lines = fit_lattice.lines([2.95, 2.95, 4.68, 90, 90, 120], 194, 0.2844, 15.0)
    i = [k for k, h in enumerate(hex_lines["hkl"]) if sorted(np.abs(h)) == [0, 1, 1] and abs(h[2]) == 1]
    assert len(i) == 1 and hex_lines["multiplicity"][i[0]] == 12
    cub = fit_lattice.lines([3.6, 3.6, 3.6, 90, 90, 90], 225, 0.2844, 40.0)
    i = [k for k, h in enumerate(cub["hkl"]) if sorted(np.abs(h)) in ([1, 1, 5], [3, 3, 3])]
    assert len(i) == 1 and cub["multiplicity"][i[0]] == 32


def test_model_code():
    """lat-model: a unit Gaussian's integral over a bin is the difference of error functions (sympy), and model
    against it, with the Chebyshev background, at rational points."""
    t, c, lo, hi = sp.symbols("t c lo hi", real=True)
    s = sp.Symbol("s", positive=True)
    gauss = sp.exp(-((t - c) ** 2) / (2 * s**2)) / (s * sp.sqrt(2 * sp.pi))
    integral = (sp.erf((hi - c) / (sp.sqrt(2) * s)) - sp.erf((lo - c) / (sp.sqrt(2) * s))) / 2
    assert is_zero(sp.integrate(gauss, (t, lo, hi)) - integral)
    step = sp.Rational(1, 200)
    los = [sp.Rational(k, 400) + 7 for k in (-12, -3, 0, 2, 9)]
    cen, sig, area = [sp.Rational(7, 1), sp.Rational(701, 100)], [sp.Rational(1, 100), sp.Rational(3, 200)], [2, 1]
    xs = [sp.Rational(k, 7) for k in (-3, -1, 0, 2, 5)]
    coef = [sp.Rational(1, 10), sp.Rational(-1, 20), sp.Rational(1, 30)]
    expected = []
    for b, x in zip(los, xs):
        lines = sum(a / step * integral.subs({lo: b, hi: b + step, c: cc, s: ss}) for cc, ss, a in zip(cen, sig, area))
        expected.append(evaluate(lines + sum(cj * sp.chebyshevt(j, x) for j, cj in enumerate(coef)), {}))
    with float64():
        T = np.asarray(fit_lattice.chebyshev(np.array(xs, float), 2))
    f = [np.array(v, float) for v in (los, cen, sig, area, coef)]
    # z = (lo - c) / (sqrt(2) s) subtracts numbers near 7 to a few sigma: an ulp of 7 over s = 0.01 in z, and erf' <= 1.13
    # carries it to the profile times area / step (= 400): the condition is 2theta / sigma
    agree(np.array(expected), fit_lattice.model, f[0], float(step), f[1], f[2], f[3], T, f[4], **tol(400.0 * 7 / 0.01))


def test_line_strain():
    """lat-line-strain: with d = lambda / (2 sin theta) (dif-bragg), d' / d - 1 = sin(theta) / sin(theta') - 1."""
    lam, th, dl = sp.symbols("lambda theta delta", positive=True)
    d, d_free = lam / (2 * sp.sin(th)), lam / (2 * sp.sin(th + dl / 2))
    assert is_zero(d_free / d - 1 - (sp.sin(th) / sp.sin(th + dl / 2) - 1))
