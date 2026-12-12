import contextlib
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from anri.maths.utils import bin_fractions, float32, float64, fusion_barrier, least_determined, truncated_moments

jax.config.update("jax_enable_x64", True)


class TestTailMass(unittest.TestCase):
    def test_upper_tail_float32(self):
        # Phi(b) - Phi(a) cancels in float32 far in the upper tail; the mass must stay accurate and never negative
        from scipy.stats import norm as sp_norm

        lo = np.array([3.0, 5.0, 6.0, -5.1, -0.1], np.float32)
        hi = lo + np.float32(0.1)
        x, y = lo.astype(float), hi.astype(float)
        # the reference in float64 takes the same branch as the code (upper tail from the survival function), so it
        # does not cancel either; cdf(hi) - cdf(lo) loses ~1 float32 ulp of the mass at lo = 6
        up = lo > 0
        expect = np.where(up, sp_norm.sf(x) - sp_norm.sf(y), sp_norm.cdf(y) - sp_norm.cdf(x))
        operands = np.where(up, sp_norm.sf(x) + sp_norm.sf(y), sp_norm.cdf(y) + sp_norm.cdf(x))
        f = jnp.float32
        for got in (bin_fractions(f(lo), f(hi), f(0.0), f(1.0)), truncated_moments(f(lo), f(hi), f(0.0), f(1.0))[0]):
            self.assertEqual(got.dtype, jnp.float32)
            # float32 inputs, exact in float64, and (x - 0) / 1 exact: the error is ndtr's on each operand, a few
            # float32 ulps of it (XLA's erf / erfc; up to ~6 seen on JAX 0.4.30), then the subtraction's rounding.
            # Relative to the mass that is the condition |operands| / mass: 3-6 in the tails, 25 at the centre
            tol = 8 * np.finfo(np.float32).eps * operands + np.finfo(np.float32).eps * expect
            np.testing.assert_array_less(np.abs(np.asarray(got, float) - expect), tol)
            self.assertTrue(np.all(np.asarray(got) >= 0))


class TestPrecisionBlocks(unittest.TestCase):
    def test_float32_and_float64_blocks(self):
        """float64() turns x64 on inside its block and float32() off, each restoring the global setting after; they
        nest."""
        before = jax.config.jax_enable_x64
        with float64():
            self.assertEqual(jnp.asarray(1.0).dtype, jnp.float64)
            with float32():
                self.assertEqual(jnp.asarray(1.0).dtype, jnp.float32)
                self.assertEqual(jnp.arange(3).dtype, jnp.int32)
            self.assertEqual(jnp.asarray(1.0).dtype, jnp.float64)
        self.assertEqual(jax.config.jax_enable_x64, before)


class TestFusionBarrier(unittest.TestCase):
    def test_barrier_kept_under_vmap_and_jacfwd(self):
        """Where JAX has the barrier, it stays in the program under vmap and jacfwd (the detector fit's use), and
        reverse mode goes through it: on JAX 0.4.35 by the rules _barrier_rules adds."""
        if getattr(jax.lax, "optimization_barrier", None) is None:
            self.skipTest("no public optimization_barrier (JAX 0.4.30)")

        def f(x):
            a, b = fusion_barrier((jnp.sin(x), x**2))
            return a * b

        x = jnp.linspace(0.1, 1.0, 5)
        hlo = jax.jit(jax.vmap(jax.jacfwd(f))).lower(x).as_text()
        self.assertIn("optimization_barrier", hlo)
        dwant = np.asarray(jnp.cos(x) * x**2 + 2 * x * jnp.sin(x))
        g = jax.grad(lambda x: f(x).sum())(x)
        np.testing.assert_allclose(np.asarray(g), dwant, rtol=4 * float(np.finfo(np.float32).eps))

    def test_values_and_derivatives_unchanged(self):
        """Under jit, vmap and jacfwd the barrier returns its input, with or without jax.lax.optimization_barrier
        (older JAX has none, or one without a batching rule: the fallback is the identity)."""

        def f(x):
            a, b = fusion_barrier((jnp.sin(x), x**2))
            return a * b

        x = jnp.linspace(0.1, 1.0, 5)
        want = np.asarray(jnp.sin(x) * x**2)
        dwant = np.asarray(jnp.cos(x) * x**2 + 2 * x * jnp.sin(x))

        def unbatchable(x):
            raise NotImplementedError("Batching rule for 'optimization_barrier' not implemented")

        # as on recent JAX; on JAX 0.4.30, which has no public barrier (create: the attribute may not exist at all);
        # and on JAX 0.4.35, whose barrier has no batching rule
        for barrier in ("jax", None, unbatchable):
            patch = mock.patch.object(jax.lax, "optimization_barrier", barrier, create=True)
            with contextlib.nullcontext() if barrier == "jax" else patch:
                np.testing.assert_array_equal(np.asarray(jax.jit(jax.vmap(f))(x)), want)
                d = jax.vmap(jax.jacfwd(f))(x)
                # float32: two positive terms on (0.1, 1), no cancellation, a few roundings each
                np.testing.assert_allclose(np.asarray(d), dwant, rtol=4 * float(np.finfo(np.float32).eps))


class TestLeastDetermined(unittest.TestCase):
    def test_eigen(self):
        """least_determined: uncorrelated parameters give 1; two nearly equal columns of the information give a small
        eigenvalue along their difference; a singular information gives 0 and its null vector."""
        lam, _ = least_determined(np.diag([4.0, 1e6, 9.0]))
        self.assertAlmostEqual(lam, 1.0, places=12)
        J = np.array([[1.0, 1.0 + 1e-3, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5 + 2e-3, 1.0]])
        lam, v = least_determined(J.T @ J)
        self.assertLess(lam, 1e-3)
        self.assertGreater(abs(v[0]), 0.6)
        self.assertGreater(abs(v[1]), 0.6)
        self.assertLess(abs(v[2]), 0.1)
        lam, v = least_determined(np.array([[1.0, 1.0], [1.0, 1.0]]))
        self.assertEqual(lam, 0.0)
        np.testing.assert_allclose(np.abs(v), [2**-0.5] * 2, rtol=1e-12)
