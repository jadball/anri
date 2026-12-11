"""The proofs' own helpers (tests/theory/common.py) are exact: a shortcut they take gives sympy's answer.

`is_zero` accepts an identity from its rational half-angle form before trying ``simplify``, and `gauss_integral`
integrates polynomial times Gaussian terms in closed form instead of calling ``sp.integrate``. A wrong shortcut would
let a false proof pass, so each is proved here against sympy's general method.
"""

import sympy as sp

from tests.theory.common import gauss_integral, is_zero

x = sp.Symbol("x", real=True)
a = sp.Symbol("a", positive=True)
b, c = sp.symbols("b c", real=True)


def test_gauss_integral():
    """x^k exp(-a x^2 + b x + c), for general a > 0, b and c, has the integral ``sp.integrate`` finds: exactly, for every
    degree up to 6 (the refiner's moments reach 4). A sum of such terms is integrated term by term, and a term of
    another form is left to ``sp.integrate``."""
    for k in range(7):
        f = x**k * sp.exp(-a * x**2 + b * x + c)
        assert sp.simplify(gauss_integral(f, x) - sp.integrate(f, (x, -sp.oo, sp.oo), conds="none")) == 0
    f = (3 * x**2 - b * x + 1) * sp.exp(-a * x**2 + b * x)
    assert sp.simplify(gauss_integral(f, x) - sp.integrate(f, (x, -sp.oo, sp.oo), conds="none")) == 0
    other = sp.exp(-sp.Abs(x))  # not a polynomial times a Gaussian: sympy's own answer, 2
    assert gauss_integral(other, x) == 2


def test_is_zero():
    """True identities are accepted, by the rational test or by ``simplify``; expressions that are not zero are
    rejected, among them ones whose half-angle forms differ only by sign or argument."""
    q, r = sp.symbols("q r", real=True)
    p = sp.Symbol("p", positive=True)
    assert is_zero(sp.sin(q) ** 2 + sp.cos(q) ** 2 - 1)
    assert is_zero(sp.sin(2 * q) - 2 * sp.sin(q) * sp.cos(q))  # related arguments: simplify
    assert is_zero(sp.cos(q + r) - sp.cos(q) * sp.cos(r) + sp.sin(q) * sp.sin(r))
    assert is_zero(sp.sqrt(p**2) - p)
    assert is_zero(sp.Matrix([[sp.sin(q) ** 2 + sp.cos(q) ** 2 - 1, 0], [0, sp.exp(q) * sp.exp(-q) - 1]]))
    for e in (
        sp.sin(q) ** 2 - sp.cos(q) ** 2,
        sp.sin(q) - sp.cos(q),
        sp.sin(q) + sp.sin(r),
        sp.sqrt(q**2) - q,  # q may be negative
        sp.sin(2 * q) - 2 * sp.sin(q),
        sp.Matrix([0, sp.cos(q) - 1]),
    ):
        assert not is_zero(e)
