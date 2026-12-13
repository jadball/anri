"""Where JAX runs: the GPU(s) if there are any, otherwise a few XLA CPU devices.

XLA:CPU already spreads large element-wise operations over several threads, but runs others (scatter, sort)
on one thread per device. Asking XLA for a few CPU devices and sharding work across them runs those in
parallel too. The number of devices is fixed when JAX starts its backend, so call :func:`setup` at the
top of a script or notebook, before any JAX computation::

    import anri.utils
    anri.utils.setup()

On a GPU machine the CPU device count is unused, and work is sharded over the GPUs instead.
"""

from __future__ import annotations

import importlib.util
import os
import re

import jax
import numpy as np
from jax.sharding import Mesh


def setup(n_cpu: int = 4, preallocate: bool = False, cache_dir: str | None = None) -> None:
    """Configure JAX for this machine. Must run before JAX has computed anything.

    Parameters
    ----------
    n_cpu
        Number of XLA CPU devices. Each device also uses several threads, so this is not the number of
        cores used. Rendering one row of the quartz phantom on 16 cores took 9.0 s with 1 device,
        6.3 s with 4 and 8.2 s with 16: more devices than that compete for the same cores.
        Limit the cores themselves with ``taskset`` or a SLURM allocation.
    preallocate
        If ``False`` (default), JAX allocates GPU memory as needed instead of reserving 75% of it at start-up.
        Only applied if ``XLA_PYTHON_CLIENT_PREALLOCATE`` is not already set.
    cache_dir
        JAX's persistent compilation cache: compiled functions are kept on disk and reused by later runs, which
        then skip compiling (e.g. 19 of 54 s of ``python -m anri.calib fit`` on the Ni phantom). Default
        ``JAX_COMPILATION_CACHE_DIR`` if set, else ``~/.cache/anri/jax``; "" turns it off. An entry's key is a hash
        of the compiled program, its options and the JAX version, so a changed function compiles again. Only
        compiles over 1 s are kept. The cache is cut to 2 GB (least recently used first) if JAX supports it, the
        ``filelock`` package is installed and ``JAX_COMPILATION_CACHE_MAX_SIZE`` is not set; otherwise it grows: delete
        the folder to empty it. The cut costs every write a listing of the whole cache (~13 us a file, 0.65 s at
        50,000 files), which is nothing beside a compile of seconds but dominates many small ones: the tests, which keep
        every compile, set ``JAX_COMPILATION_CACHE_MAX_SIZE=-1``.

    Notes
    -----
    Matrix products run at full float32 precision (``jax_default_matmul_precision = "highest"``), unless
    ``JAX_DEFAULT_MATMUL_PRECISION`` is set. JAX's default on NVIDIA GPUs from Ampere on uses TF32 for float32
    matrix products, with a 10-bit mantissa: on an L40S it moved rendered spots ~1000 px from the beam centre by
    up to 0.3 px, a strain error of ~1e-5. The products in anri are small (3x3), so this costs nothing measurable.

    With jaxlib >= 0.11, this also turns off XLA:CPU's YNNPACK fusions (``--xla_cpu_experimental_ynn_fusion_type=``),
    unless ``XLA_FLAGS`` already sets that flag. They miscompile :func:`anri.fwd.render.render_peaks` for
    batches of more than a few thousand peaks: in jaxlib 0.11.1 and 0.11.2 most peaks were squeezed into a single
    pixel (float64) or came out as NaN (float32, from 0.11.0). Older jaxlib does not have the flag, and XLA
    aborts on unknown flags.

    It also sends XLA:GPU's matrix products to cuBLAS instead of Triton (``--xla_gpu_enable_triton_gemm=false``),
    unless ``XLA_FLAGS`` already sets that flag. anri's products are small (3x3 rotations, and per-spot blocks of a
    dozen parameters under ``jax.jacfwd``), and many: the detector stage's likelihood holds ~400 of them. XLA:GPU
    compiles each as its own Triton kernel, trying several configurations; cuBLAS needs no compile per product.
    The flag is ignored on CPU.

    With 0.4.32 <= jaxlib < 0.5, it also sends XLA:CPU back to its older runtime (``--xla_cpu_use_thunk_runtime=false``),
    unless ``XLA_FLAGS`` already sets that flag. jaxlib 0.4.32 made the "thunk" runtime the default, and in jaxlib
    0.4.34 (ESRF's ``jupyter-slurm`` module) its sort crashed when several CPU devices ran a program at once: a
    segmentation fault in ``xla::cpu::SortThunk``, calling a null comparator (every run of
    ``tests/unit/index/test_raw.py``; none with the flag). jaxlib 0.8.2 does not crash; versions between were not
    tried. Older jaxlib may not have the flag.
    """
    from jax._src import xla_bridge
    from jaxlib.version import __version__ as jaxlib_version

    if xla_bridge.backends_are_initialized():
        msg = "JAX has already started; call anri.utils.setup() before any JAX computation"
        raise RuntimeError(msg)
    flags = re.sub(r"--xla_force_host_platform_device_count=\d+", "", os.environ.get("XLA_FLAGS", ""))
    flags = f"{flags} --xla_force_host_platform_device_count={n_cpu}"
    version = tuple(int(x) for x in re.findall(r"\d+", jaxlib_version)[:3])
    if (0, 4, 32) <= version < (0, 5) and "--xla_cpu_use_thunk_runtime" not in flags:
        flags += " --xla_cpu_use_thunk_runtime=false"
    if version >= (0, 11) and "--xla_cpu_experimental_ynn_fusion_type" not in flags:
        flags += " --xla_cpu_experimental_ynn_fusion_type="
    if "--xla_gpu_enable_triton_gemm" not in flags:
        flags += " --xla_gpu_enable_triton_gemm=false"
    os.environ["XLA_FLAGS"] = flags.strip()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", str(preallocate).lower())
    if "JAX_DEFAULT_MATMUL_PRECISION" not in os.environ:
        jax.config.update("jax_default_matmul_precision", "highest")
    if cache_dir is None:
        cache_dir = os.environ.get(
            "JAX_COMPILATION_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "anri", "jax")
        )
    if cache_dir:
        jax.config.update("jax_compilation_cache_dir", cache_dir)
        # a size limit needs the filelock package: without it JAX would turn the whole cache off. With a limit, every
        # write lists the whole cache (~13 us a file): JAX_COMPILATION_CACHE_MAX_SIZE=-1 turns it off (the tests do)
        if (
            "jax_compilation_cache_max_size" in jax.config.values
            and "JAX_COMPILATION_CACHE_MAX_SIZE" not in os.environ
            and importlib.util.find_spec("filelock")
        ):
            jax.config.update("jax_compilation_cache_max_size", 2 << 30)


def mesh() -> Mesh:
    """Return a 1D mesh, axis ``"d"``, over the devices of the default backend (all GPUs, or all CPU devices)."""
    return Mesh(np.array(jax.devices()), ("d",))
