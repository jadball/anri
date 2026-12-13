"""Pytest configuration shared by all tests."""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import sys
import tempfile

import pytest

# tests run on CPU, as in CI: on a GPU they mostly wait for XLA:GPU to compile small one-off shapes. Set JAX_PLATFORMS
# (e.g. cuda) to test on a GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

# Most of the tests' time is XLA compiling (single-threaded), so compiled programs are kept on disk between runs. Set
# JAX_COMPILATION_CACHE_DIR to choose the folder, or to "" to turn the cache off. JAX reads these when it is imported.
_user = os.environ.get("USER") or os.environ.get("USERNAME") or "user"  # one folder per user on shared machines
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.join(tempfile.gettempdir(), f"anri-jax-cache-{_user}"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")  # the many small compiles add up too
# no size limit: with one, every write lists the whole cache (~13 us a file), and the tests write thousands of small
# programs; with a CI cache of tens of thousands of files that made some tests 10-100x slower
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "-1")
# pytest-xdist: one numba cache per worker. ImageD11's numba functions cache their machine code beside the package, and
# workers reading it while another writes it abort in LLVM (CI, issue #88); numba reads this when it is imported
_worker = os.environ.get("PYTEST_XDIST_WORKER")
if _worker:
    os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), f"anri-numba-cache-{_user}-{_worker}"))

import jax.monitoring  # after the settings above: JAX reads them when it is imported

import anri.utils

# configure JAX as scripts do, before any test starts it (e.g. turns off XLA:CPU fusions that miscompile)
anri.utils.setup()

# suppress JAX debug spam when there are test failures
logging.getLogger("jax").setLevel(logging.WARNING)

# what each test file spends compiling, printed at the end of the run, so a run shows whether the persistent cache
# served it (issue #88): cache hits and misses, the seconds getting programs (compiling a miss or loading a hit: what
# JAX's "Finished XLA compilation" log times, loads included), of which loading hits, and tracing and lowering (which
# the cache does not save)
_EVENTS = {"/jax/compilation_cache/cache_hits": "hits", "/jax/compilation_cache/cache_misses": "misses"}
_DURATIONS = {
    "/jax/compilation_cache/cache_retrieval_time_sec": "load_s",
    "/jax/core/compile/backend_compile_duration": "get_s",
    "/jax/core/compile/jaxpr_trace_duration": "trace_s",
    "/jax/core/compile/jaxpr_to_mlir_module_duration": "lower_s",
}
_compiles: dict[str, dict[str, float]] = {}  # per test file
_file = ["(collection)"]


def _count(key: str, value: float) -> None:
    c = _compiles.setdefault(_file[0], dict.fromkeys([*_EVENTS.values(), *_DURATIONS.values()], 0.0))
    c[key] += value


def _on_event(event: str, **_: object) -> None:
    if event in _EVENTS:
        _count(_EVENTS[event], 1)


def _on_duration(event: str, duration_secs: float, **_: object) -> None:
    if event in _DURATIONS:
        _count(_DURATIONS[event], duration_secs)


jax.monitoring.register_event_listener(_on_event)
jax.monitoring.register_event_duration_secs_listener(_on_duration)


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Count what the test compiles against its file."""
    _file[0] = item.nodeid.split("::")[0]


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Send a pytest-xdist worker's counts to the controller."""
    out = getattr(session.config, "workeroutput", None)
    if out is not None:
        out["anri_compiles"] = _compiles


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: object, error: object) -> None:
    """Add a finished pytest-xdist worker's counts."""
    for f, c in getattr(node, "workeroutput", {}).get("anri_compiles", {}).items():
        for k, v in c.items():
            _compiles.setdefault(f, dict.fromkeys(c, 0.0))[k] += v


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Print the compile counts: the total, and the 15 files that spent longest getting programs."""
    if not _compiles:
        return
    w = terminalreporter
    w.section("JAX compiles (persistent cache)")
    total = {k: sum(c[k] for c in _compiles.values()) for k in next(iter(_compiles.values()))}
    rows = [("total", total)] + sorted(_compiles.items(), key=lambda fc: -fc[1]["get_s"])[:15]
    w.write_line(f"{'':52} {'hits':>6} {'misses':>6} {'get s':>7} {'load s':>7} {'trace s':>7} {'lower s':>7}")
    for f, c in rows:
        w.write_line(
            f"{f[-52:]:52} {c['hits']:6.0f} {c['misses']:6.0f} {c['get_s']:7.1f} {c['load_s']:7.1f} "
            f"{c['trace_s']:7.1f} {c['lower_s']:7.1f}"
        )


# one process keeps every program it compiles, each with its own memory mappings: over tests/unit from an empty cache,
# 64,000 mappings and 5 GB by tests/unit/fwd, where XLA aborts at Linux's default limit of 65,530, and one class of
# test_render.py alone adds 26,000. So JAX's programs are dropped after any test that leaves more than this many (a
# later test needing one loads it from the disk cache, but traces it again: ~1 s a render, so not after every test).
# Fewer in a pytest-xdist worker: 30,000 mappings hold ~2.5 GB, and CI's 4 workers share a 16 GB runner
_MAX_MAPS = 12_000 if _worker else 30_000
# JAX 0.4.30 (Python 3.9) keeps its programs on the heap, not in mappings of their own: test_render.py alone grew one
# process to 6 GB with under 5,000 mappings, and 4 workers filled CI's runner. So the programs are also dropped once
# the process has grown this much since they were last dropped (MB)
_MAX_GROWTH = 1_500 if _worker else 5_000


def _n_maps() -> int:
    """Count this process's memory mappings: -1 where /proc is not there (macOS, Windows)."""
    try:
        with open("/proc/self/maps", "rb") as f:
            return f.read().count(b"\n")
    except OSError:
        return -1


def _rss() -> int:
    """Read this process's resident memory in MB: 0 where /proc is not there."""
    try:
        with open("/proc/self/status", "rb") as f:
            return next(int(line.split()[1]) // 1024 for line in f if line.startswith(b"VmRSS"))
    except (OSError, StopIteration):
        return 0


def _trim() -> None:
    """Give the heap's free memory back to the system (glibc only).

    Freed programs otherwise stay in this process: after clearing JAX 0.4.30's caches its RSS did not fall at all
    (786 MB), and after this it fell to 440 MB.
    """
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (OSError, AttributeError):  # not glibc
        pass


_floor = [0]  # RSS (MB) after JAX's programs were last dropped


def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    """Drop JAX's compiled programs after a test that leaves too many mappings or too much memory.

    Without /proc, after each module.
    """
    jax = sys.modules.get("jax")
    if jax is None:
        return
    n = _n_maps()
    rss = _rss()
    new_module = nextitem is None or nextitem.path != item.path
    if n > _MAX_MAPS or rss - _floor[0] > _MAX_GROWTH or (n < 0 and new_module):
        jax.clear_caches()
        gc.collect()
        _trim()
        _floor[0] = _rss()
