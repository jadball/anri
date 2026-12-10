import os
import unittest
from unittest import mock

import jax
import jax.numpy as jnp

import anri.utils


class TestSetup(unittest.TestCase):
    def test_after_jax_started(self):
        jnp.zeros(1).block_until_ready()
        with self.assertRaises(RuntimeError):
            anri.utils.setup()

    def flags(self, xla_flags, jaxlib_version, **kwargs):
        """XLA_FLAGS that setup() would set, as if JAX hadn't started, leaving os.environ untouched."""
        env = {"XLA_FLAGS": xla_flags} if xla_flags is not None else {}
        started = mock.patch("jax._src.xla_bridge.backends_are_initialized", return_value=False)
        version = mock.patch("jaxlib.version.__version__", jaxlib_version)
        with mock.patch.dict(os.environ, env, clear=True), started, version:  # no parenthesised with: Python 3.9
            anri.utils.setup(**kwargs)
            return os.environ["XLA_FLAGS"], os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]

    def test_flags(self):
        ynn = "--xla_cpu_experimental_ynn_fusion_type="
        triton = "--xla_gpu_enable_triton_gemm=false"
        flags, prealloc = self.flags(None, "0.11.2")
        self.assertEqual(flags, f"--xla_force_host_platform_device_count=4 {ynn} {triton}")
        self.assertEqual(prealloc, "false")
        # the device count is replaced, other flags and a user's own YNN setting are kept
        flags, prealloc = self.flags(
            f"--xla_force_host_platform_device_count=2 {ynn}foo", "0.11.2", n_cpu=8, preallocate=True
        )
        self.assertEqual(flags.split(), [f"{ynn}foo", "--xla_force_host_platform_device_count=8", triton])
        self.assertEqual(prealloc, "true")
        # older jaxlib doesn't know the YNN flag
        flags, _ = self.flags("", "0.4.30")
        self.assertEqual(flags, f"--xla_force_host_platform_device_count=4 {triton}")
        # a user's own Triton setting is kept
        flags, _ = self.flags("--xla_gpu_enable_triton_gemm=true", "0.11.2")
        self.assertEqual(
            flags.split(), ["--xla_gpu_enable_triton_gemm=true", "--xla_force_host_platform_device_count=4", ynn]
        )

    def test_matmul_precision(self):
        """Full float32 matrix products (no TF32 on GPUs), unless the user chose a precision."""
        before = jax.config.jax_default_matmul_precision
        try:
            self.flags(None, "0.11.2")
            self.assertEqual(jax.config.jax_default_matmul_precision, "highest")
            jax.config.update("jax_default_matmul_precision", None)
            with mock.patch.dict(os.environ, {"JAX_DEFAULT_MATMUL_PRECISION": "default"}):
                started = mock.patch("jax._src.xla_bridge.backends_are_initialized", return_value=False)
                with started:
                    anri.utils.setup()
            self.assertIsNone(jax.config.jax_default_matmul_precision)
        finally:
            jax.config.update("jax_default_matmul_precision", before)

    def test_cache_size_limit(self):
        """The 2 GB cut of the compile cache, unless JAX_COMPILATION_CACHE_MAX_SIZE is set (each write then lists the
        whole cache, which made the tests' many small writes slow)."""
        if "jax_compilation_cache_max_size" not in jax.config.values:
            self.skipTest("this JAX has no cache size limit")
        names = ("jax_compilation_cache_dir", "jax_compilation_cache_max_size", "jax_default_matmul_precision")
        before = {k: jax.config.values[k] for k in names}
        filelock = mock.patch("importlib.util.find_spec", return_value=object())  # as if filelock were installed
        try:
            for env, want in (({}, 2 << 30), ({"JAX_COMPILATION_CACHE_MAX_SIZE": "-1"}, -1)):
                jax.config.update("jax_compilation_cache_max_size", -1)
                started = mock.patch("jax._src.xla_bridge.backends_are_initialized", return_value=False)
                with mock.patch.dict(os.environ, env, clear=True), started, filelock:
                    anri.utils.setup(cache_dir=before["jax_compilation_cache_dir"] or "unused")
                self.assertEqual(jax.config.jax_compilation_cache_max_size, want)
        finally:
            for k, v in before.items():
                jax.config.update(k, v)


if __name__ == "__main__":
    unittest.main()
