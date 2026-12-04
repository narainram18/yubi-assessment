"""Reproducible benchmark & profiling harness for yubiprice (Phase 8).

Measures scalar latency, batch scaling (1k to 1M), reference-vs-fast speedup
and parity error, schedule-cache impact, stage time breakdown, cProfile cold/warm
bottlenecks, and 1M chunk-size sweeps using seeded synthetic portfolios.
"""

from __future__ import annotations

import argparse
import cProfile
import ctypes
import datetime as dt
import functools
import gc
import importlib
import json
import math
import os
import platform
import pstats
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from yubiprice.batch import (  # noqa: E402
    BatchPricingResult,
    _coerce_term_sheet_fast,
    _get_or_build_terms,
    _normalize_batch_inputs,
    _resolve_scalar_f64,
    _resolve_settlement_item,
    clear_schedule_cache,
    get_schedule_cache_stats,
    price_batch,
    yield_batch,
)
from yubiprice.calendar import preload_calendars  # noqa: E402
from yubiprice.config import ConventionRegistry, load_registry  # noqa: E402
from yubiprice.fast.engine import (  # noqa: E402
    FastTermData,
    build_fast_terms,
    pack_batch_matrices,
    price_fast_matrices,
    solve_yield_fast_batch,
)
from yubiprice.instruments import BondTermSheet  # noqa: E402
from yubiprice.marketdata import SyntheticBondCase, generate_synthetic_bonds  # noqa: E402
from yubiprice.reference.engine import price_bond  # noqa: E402
from yubiprice.risk import compute_risk  # noqa: E402
from yubiprice.yield_solver import yield_from_price  # noqa: E402


@dataclass(frozen=True)
class BenchProfileConfig:
    """Sizing and repetition parameters for quick, docker-compare, or full runs."""

    mode: str
    repeats: int
    scalar_count: int
    pool_size: int
    unique_cold_count: int
    reuse_count: int
    fast_scales: tuple[int, ...]
    ref_scales: tuple[int, ...]
    breakdown_n: int
    breakdown_chunk: int
    sweep_n: int
    sweep_chunks: tuple[int | None, ...]
    scaling_chunk_threshold: int
    scaling_chunk_size: int


def _make_config(
    *,
    quick: bool,
    repeats_override: int | None,
    max_scale: int | None,
) -> BenchProfileConfig:
    if quick:
        cfg = BenchProfileConfig(
            mode="quick",
            repeats=repeats_override if repeats_override is not None else 2,
            scalar_count=10,
            pool_size=100,
            unique_cold_count=150,
            reuse_count=800,
            fast_scales=(200, 1_000, 5_000),
            ref_scales=(20, 60),
            breakdown_n=800,
            breakdown_chunk=400,
            sweep_n=2_000,
            sweep_chunks=(250, 1_000, None),
            scaling_chunk_threshold=2_500,
            scaling_chunk_size=1_000,
        )
    else:
        cfg = BenchProfileConfig(
            mode="full",
            repeats=repeats_override if repeats_override is not None else 5,
            scalar_count=200,
            pool_size=2_000,
            unique_cold_count=10_000,
            reuse_count=100_000,
            fast_scales=(1_000, 10_000, 100_000, 1_000_000),
            ref_scales=(1_000, 5_000),
            breakdown_n=100_000,
            breakdown_chunk=50_000,
            sweep_n=1_000_000,
            sweep_chunks=(1_000, 5_000, 25_000, 100_000),
            scaling_chunk_threshold=200_000,
            scaling_chunk_size=50_000,
        )

    if max_scale is not None:
        filtered_fast = tuple(n for n in cfg.fast_scales if n <= max_scale) or (max_scale,)
        filtered_ref = tuple(n for n in cfg.ref_scales if n <= max_scale)
        if not filtered_ref:
            filtered_ref = (min(max_scale, 1_000),)
        sweep_n = min(cfg.sweep_n, max_scale)
        sweep_chunks = tuple(
            c for c in cfg.sweep_chunks if c is None or c <= sweep_n
        ) or (min(5_000, sweep_n), None)
        cfg = BenchProfileConfig(
            mode=f"{cfg.mode}_capped_{max_scale}",
            repeats=cfg.repeats,
            scalar_count=cfg.scalar_count,
            pool_size=cfg.pool_size,
            unique_cold_count=min(cfg.unique_cold_count, max_scale),
            reuse_count=min(cfg.reuse_count, max_scale),
            fast_scales=filtered_fast,
            ref_scales=filtered_ref,
            breakdown_n=min(cfg.breakdown_n, max_scale),
            breakdown_chunk=min(cfg.breakdown_chunk, max_scale),
            sweep_n=sweep_n,
            sweep_chunks=sweep_chunks,
            scaling_chunk_threshold=cfg.scaling_chunk_threshold,
            scaling_chunk_size=min(cfg.scaling_chunk_size, max_scale),
        )
    return cfg


def _detect_in_docker() -> bool:
    if Path("/.dockerenv").exists():
        return True
    cgroup = Path("/proc/1/cgroup")
    if cgroup.exists():
        try:
            text = cgroup.read_text(encoding="utf-8", errors="ignore").lower()
            return "docker" in text or "containerd" in text or "kubepods" in text
        except OSError:
            return False
    return False


def _cpu_model() -> str:
    if sys.platform == "win32":
        try:
            winreg = importlib.import_module("winreg")
            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as handle:
                val, _ = winreg.QueryValueEx(handle, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    return val.strip()
        except OSError:
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    proc = platform.processor().strip()
    return proc or platform.machine() or "unknown"


def _ram_total_gb() -> float:
    if sys.platform == "win32":
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(stat)
            if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullTotalPhys) / float(1024**3)
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:") and "kB" in line:
                    kb_str = line.split(":", 1)[1].strip().split()[0]
                    return float(int(kb_str) * 1024) / float(1024**3)
        except (OSError, ValueError):
            pass
    return 0.0


def _process_peak_rss_mib() -> float:
    if sys.platform == "win32":
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = getattr(windll, "kernel32", None)
            psapi = getattr(windll, "psapi", None)
            if kernel32 is not None and psapi is not None:
                kernel32.GetCurrentProcess.restype = ctypes.c_void_p
                psapi.GetProcessMemoryInfo.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_ProcessMemoryCounters),
                    ctypes.c_ulong,
                ]
                psapi.GetProcessMemoryInfo.restype = ctypes.c_int
                handle = kernel32.GetCurrentProcess()
                if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                    return float(counters.PeakWorkingSetSize) / float(1024 * 1024)
        return 0.0
    try:
        res_mod = importlib.import_module("resource")
        rss_raw = float(res_mod.getrusage(res_mod.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return rss_raw / float(1024 * 1024)
        return rss_raw / 1024.0
    except Exception:  # noqa: BLE001
        return 0.0


def _git_commit_short() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    return "unknown"


def _collect_environment(tag: str) -> dict[str, Any]:
    in_docker = _detect_in_docker()
    resolved_tag = ("docker" if in_docker else "native") if tag == "auto" else tag
    return {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_count": int(os.cpu_count() or 1),
        "ram_total_gb": round(_ram_total_gb(), 2),
        "in_docker": in_docker,
        "tag": resolved_tag,
        "git_commit": _git_commit_short(),
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
    }


def _summarize_samples(samples: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Benchmark timing samples must be non-empty and finite")
    q1, med, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "samples": [float(x) for x in arr.tolist()],
    }


def _measure_memory_pass(fn: Callable[[], Any]) -> tuple[float, float]:
    """Run ``fn`` under ``tracemalloc`` once (outside timing loop) for peak MiB."""
    gc.collect()
    tracemalloc.start()
    try:
        _ = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    rss_mib = _process_peak_rss_mib()
    return float(peak_bytes) / float(1024 * 1024), rss_mib


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            _assert_all_finite(val, f"{path}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_finite(item, f"{path}[{idx}]")


def _build_clean_pool(
    n_requested: int, *, seed: int, reg: ConventionRegistry
) -> tuple[list[SyntheticBondCase], int]:
    """Generate synthetic pool filtering out any degenerate zero-exponent edge."""
    raw = generate_synthetic_bonds(
        n_requested, seed=seed, include_maturity_edge=False, registry=reg
    )
    usable: list[SyntheticBondCase] = []
    for case in raw:
        terms = build_fast_terms(case.bond, case.settlement_date, registry=reg)
        if terms.exponents and terms.exponents[-1] > 0.0:
            usable.append(case)
    return usable, len(raw) - len(usable)


def _tile_cases(
    pool: Sequence[SyntheticBondCase], n: int
) -> tuple[list[BondTermSheet], list[dt.date], list[float], list[Decimal]]:
    p_len = len(pool)
    bonds = [pool[i % p_len].bond for i in range(n)]
    settles = [pool[i % p_len].settlement_date for i in range(n)]
    yields_dec = [pool[i % p_len].yield_rate for i in range(n)]
    yields_f64 = [float(y) for y in yields_dec]
    return bonds, settles, yields_f64, yields_dec


def _scalar_stats_from_sweeps(sweeps_ms: list[list[float]]) -> dict[str, Any]:
    p50s: list[float] = []
    p95s: list[float] = []
    p99s: list[float] = []
    pooled: list[float] = []
    for row in sweeps_ms:
        arr = np.asarray(row, dtype=np.float64)
        p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
        p50s.append(float(p50))
        p95s.append(float(p95))
        p99s.append(float(p99))
        pooled.extend(row)

    s50 = _summarize_samples(p50s)
    s95 = _summarize_samples(p95s)
    s99 = _summarize_samples(p99s)
    p_arr = np.asarray(pooled, dtype=np.float64)
    pp50, pp95, pp99 = np.percentile(p_arr, [50.0, 95.0, 99.0])
    return {
        "p50_median_ms": s50["median"],
        "p50_iqr_ms": s50["iqr"],
        "p95_median_ms": s95["median"],
        "p95_iqr_ms": s95["iqr"],
        "p99_median_ms": s99["median"],
        "p99_iqr_ms": s99["iqr"],
        "pooled_p50_ms": float(pp50),
        "pooled_p95_ms": float(pp95),
        "pooled_p99_ms": float(pp99),
        "sweep_p50_samples_ms": s50["samples"],
        "sweep_p95_samples_ms": s95["samples"],
        "sweep_p99_samples_ms": s99["samples"],
    }


def _bench_scalar_latency(
    pool: Sequence[SyntheticBondCase],
    *,
    cfg: BenchProfileConfig,
    reg: ConventionRegistry,
) -> dict[str, Any]:
    step = max(1, len(pool) // cfg.scalar_count)
    subset = [pool[(i * step) % len(pool)] for i in range(cfg.scalar_count)]
    clean_dec = [
        price_bond(c.bond, c.settlement_date, c.yield_rate, registry=reg).clean_price
        for c in subset
    ]
    clean_f64 = [float(p) for p in clean_dec]

    def _run_one_sweep(
        runner: Callable[[int, SyntheticBondCase], Any],
    ) -> list[float]:
        latencies_ms: list[float] = []
        for idx, case in enumerate(subset):
            t0 = time.perf_counter()
            runner(idx, case)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return latencies_ms

    def _ref_price(_idx: int, c: SyntheticBondCase) -> Any:
        return price_bond(c.bond, c.settlement_date, c.yield_rate, registry=reg)

    def _fast_price(_idx: int, c: SyntheticBondCase) -> Any:
        terms = build_fast_terms(c.bond, c.settlement_date, registry=reg)
        mat = pack_batch_matrices([terms])
        return price_fast_matrices(mat, np.array([float(c.yield_rate)], dtype=np.float64))

    def _ref_yield(idx: int, c: SyntheticBondCase) -> Any:
        return yield_from_price(
            c.bond, c.settlement_date, clean_dec[idx], price_type="clean", registry=reg
        )

    def _fast_yield(idx: int, c: SyntheticBondCase) -> Any:
        terms = build_fast_terms(c.bond, c.settlement_date, registry=reg)
        mat = pack_batch_matrices([terms])
        return solve_yield_fast_batch(
            mat, np.array([clean_f64[idx]], dtype=np.float64), price_type="clean"
        )

    def _ref_risk(_idx: int, c: SyntheticBondCase) -> Any:
        return compute_risk(c.bond, c.settlement_date, c.yield_rate, registry=reg)

    def _collect(runner: Callable[[int, SyntheticBondCase], Any]) -> dict[str, Any]:
        _ = _run_one_sweep(runner)  # warm-up
        sweeps = [_run_one_sweep(runner) for _ in range(cfg.repeats)]
        return _scalar_stats_from_sweeps(sweeps)

    ref_price = _collect(_ref_price)
    fast_price = _collect(_fast_price)
    ref_yield = _collect(_ref_yield)
    fast_yield = _collect(_fast_yield)
    ref_risk = _collect(_ref_risk)
    # Fast price_fast_matrices computes full risk + prices together in one vectorized kernel.
    fast_risk = dict(fast_price)
    fast_risk["note"] = "Fast engine computes dirty/clean/AI and full risk metrics jointly."

    return {
        "n_bonds": len(subset),
        "repeats": cfg.repeats,
        "price_from_yield": {
            "reference": ref_price,
            "fast": fast_price,
            "speedup_p50": ref_price["p50_median_ms"] / fast_price["p50_median_ms"],
            "speedup_p95": ref_price["p95_median_ms"] / fast_price["p95_median_ms"],
            "speedup_p99": ref_price["p99_median_ms"] / fast_price["p99_median_ms"],
        },
        "yield_from_price": {
            "reference": ref_yield,
            "fast": fast_yield,
            "speedup_p50": ref_yield["p50_median_ms"] / fast_yield["p50_median_ms"],
            "speedup_p95": ref_yield["p95_median_ms"] / fast_yield["p95_median_ms"],
            "speedup_p99": ref_yield["p99_median_ms"] / fast_yield["p99_median_ms"],
        },
        "full_risk": {
            "reference": ref_risk,
            "fast": fast_risk,
            "speedup_p50": ref_risk["p50_median_ms"] / fast_risk["p50_median_ms"],
            "speedup_p95": ref_risk["p95_median_ms"] / fast_risk["p95_median_ms"],
            "speedup_p99": ref_risk["p99_median_ms"] / fast_risk["p99_median_ms"],
        },
    }


def _ref_price_loop(
    bonds: Sequence[BondTermSheet],
    settles: Sequence[dt.date],
    yields_dec: Sequence[Decimal],
    reg: ConventionRegistry,
) -> list[Any]:
    return [
        price_bond(b, s, y, registry=reg)
        for b, s, y in zip(bonds, settles, yields_dec, strict=True)
    ]


def _ref_yield_loop(
    bonds: Sequence[BondTermSheet],
    settles: Sequence[dt.date],
    clean_dec: Sequence[Decimal],
    reg: ConventionRegistry,
) -> list[Any]:
    return [
        yield_from_price(b, s, c, price_type="clean", registry=reg)
        for b, s, c in zip(bonds, settles, clean_dec, strict=True)
    ]


def _bench_batch_throughput(
    pool: Sequence[SyntheticBondCase],
    *,
    cfg: BenchProfileConfig,
    reg: ConventionRegistry,
) -> dict[str, Any]:
    fast_price_rows: list[dict[str, Any]] = []
    fast_yield_rows: list[dict[str, Any]] = []
    ref_price_rows: list[dict[str, Any]] = []
    ref_yield_rows: list[dict[str, Any]] = []

    # Prime pool cache once for steady-state scaling evaluation.
    pool_b, pool_s, pool_y_f64, _ = _tile_cases(pool, len(pool))
    _ = price_batch(pool_b, pool_s, pool_y_f64, use_cache=True, registry=reg)

    for n in cfg.fast_scales:
        chunk_sz = cfg.scaling_chunk_size if n >= cfg.scaling_chunk_threshold else None
        bonds, settles, yields_f64, _ = _tile_cases(pool, n)
        warm_res = price_batch(
            bonds[: min(n, 20_000)],
            settles[: min(n, 20_000)],
            yields_f64[: min(n, 20_000)],
            use_cache=True,
            chunk_size=chunk_sz,
            registry=reg,
        )
        price_times: list[float] = []
        target_clean: Any = None
        for _ in range(cfg.repeats):
            t0 = time.perf_counter()
            res = price_batch(
                bonds, settles, yields_f64, use_cache=True, chunk_size=chunk_sz, registry=reg
            )
            price_times.append(time.perf_counter() - t0)
            assert res.succeeded == n
            target_clean = res.clean_price

        p_peak_mib, p_rss_mib = _measure_memory_pass(
            functools.partial(
                price_batch,
                bonds,
                settles,
                yields_f64,
                use_cache=True,
                chunk_size=chunk_sz,
                registry=reg,
            )
        )
        p_stats = _summarize_samples(price_times)
        p_bps = [float(n) / t for t in price_times]
        p_bps_stats = _summarize_samples(p_bps)
        fast_price_rows.append(
            {
                "n": n,
                "chunk_size": chunk_sz,
                "elapsed_median_s": p_stats["median"],
                "elapsed_iqr_s": p_stats["iqr"],
                "throughput_median_bps": p_bps_stats["median"],
                "throughput_iqr_bps": p_bps_stats["iqr"],
                "tracemalloc_peak_mib": p_peak_mib,
                "process_peak_rss_mib": p_rss_mib,
                "runs_s": p_stats["samples"],
            }
        )

        # Yield batch warm-up + repeats
        _ = yield_batch(
            bonds[: min(n, 20_000)],
            settles[: min(n, 20_000)],
            warm_res.clean_price,
            use_cache=True,
            chunk_size=chunk_sz,
            registry=reg,
        )
        yield_times: list[float] = []
        for _ in range(cfg.repeats):
            t0 = time.perf_counter()
            yres = yield_batch(
                bonds, settles, target_clean, use_cache=True, chunk_size=chunk_sz, registry=reg
            )
            yield_times.append(time.perf_counter() - t0)
            assert yres.succeeded == n

        y_peak_mib, y_rss_mib = _measure_memory_pass(
            functools.partial(
                yield_batch,
                bonds,
                settles,
                target_clean,
                use_cache=True,
                chunk_size=chunk_sz,
                registry=reg,
            )
        )
        del res, yres, target_clean, bonds, settles, yields_f64, warm_res
        gc.collect()
        y_stats = _summarize_samples(yield_times)
        y_bps = [float(n) / t for t in yield_times]
        y_bps_stats = _summarize_samples(y_bps)
        fast_yield_rows.append(
            {
                "n": n,
                "chunk_size": chunk_sz,
                "elapsed_median_s": y_stats["median"],
                "elapsed_iqr_s": y_stats["iqr"],
                "throughput_median_bps": y_bps_stats["median"],
                "throughput_iqr_bps": y_bps_stats["iqr"],
                "tracemalloc_peak_mib": y_peak_mib,
                "process_peak_rss_mib": y_rss_mib,
                "runs_s": y_stats["samples"],
            }
        )

    for n in cfg.ref_scales:
        bonds, settles, _, yields_dec = _tile_cases(pool, n)
        # Reference price_bond warm-up + repeats
        target_clean_dec = [
            price_bond(b, s, y, registry=reg).clean_price
            for b, s, y in zip(bonds, settles, yields_dec, strict=True)
        ]
        ref_p_times: list[float] = []
        for _ in range(cfg.repeats):
            t0 = time.perf_counter()
            for b, s, y in zip(bonds, settles, yields_dec, strict=True):
                price_bond(b, s, y, registry=reg)
            ref_p_times.append(time.perf_counter() - t0)
        rp_peak, rp_rss = _measure_memory_pass(
            functools.partial(_ref_price_loop, bonds, settles, yields_dec, reg)
        )
        rp_stats = _summarize_samples(ref_p_times)
        rp_bps_stats = _summarize_samples([float(n) / t for t in ref_p_times])
        ref_price_rows.append(
            {
                "n": n,
                "elapsed_median_s": rp_stats["median"],
                "elapsed_iqr_s": rp_stats["iqr"],
                "throughput_median_bps": rp_bps_stats["median"],
                "throughput_iqr_bps": rp_bps_stats["iqr"],
                "tracemalloc_peak_mib": rp_peak,
                "process_peak_rss_mib": rp_rss,
                "runs_s": rp_stats["samples"],
            }
        )

        # Reference yield_from_price warm-up + repeats
        _ = [
            yield_from_price(b, s, c, price_type="clean", registry=reg)
            for b, s, c in zip(
                bonds[: min(n, 200)], settles[: min(n, 200)], target_clean_dec[: min(n, 200)],
                strict=True,
            )
        ]
        ref_y_times: list[float] = []
        for _ in range(cfg.repeats):
            t0 = time.perf_counter()
            for b, s, c in zip(bonds, settles, target_clean_dec, strict=True):
                yield_from_price(b, s, c, price_type="clean", registry=reg)
            ref_y_times.append(time.perf_counter() - t0)
        ry_peak, ry_rss = _measure_memory_pass(
            functools.partial(_ref_yield_loop, bonds, settles, target_clean_dec, reg)
        )
        ry_stats = _summarize_samples(ref_y_times)
        ry_bps_stats = _summarize_samples([float(n) / t for t in ref_y_times])
        ref_yield_rows.append(
            {
                "n": n,
                "elapsed_median_s": ry_stats["median"],
                "elapsed_iqr_s": ry_stats["iqr"],
                "throughput_median_bps": ry_bps_stats["median"],
                "throughput_iqr_bps": ry_bps_stats["iqr"],
                "tracemalloc_peak_mib": ry_peak,
                "process_peak_rss_mib": ry_rss,
                "runs_s": ry_stats["samples"],
            }
        )

    peak_row = max(fast_price_rows, key=lambda r: float(r["throughput_median_bps"]))
    knee_note = (
        f"Peak price_batch median throughput {peak_row['throughput_median_bps']:.1f} bonds/s "
        f"observed at N={peak_row['n']}; above N=10k throughput plateaus as Python-level "
        "validation/hashing scales O(N) while chunking bounds peak allocation."
    )
    return {
        "fast_price": fast_price_rows,
        "fast_yield": fast_yield_rows,
        "reference_price": ref_price_rows,
        "reference_yield": ref_yield_rows,
        "scaling_knee": {
            "peak_price_n": int(peak_row["n"]),
            "peak_price_throughput_bps": float(peak_row["throughput_median_bps"]),
            "summary": knee_note,
        },
    }


def _max_abs_and_rel(
    ref_vals: Sequence[Decimal], fast_vals: np.ndarray[Any, Any]
) -> tuple[float, float]:
    max_abs = 0.0
    max_rel = 0.0
    for r_dec, f_val in zip(ref_vals, fast_vals.tolist(), strict=True):
        r_f = float(r_dec)
        err = abs(float(f_val) - r_f)
        rel = err / max(1.0, abs(r_f))
        if err > max_abs:
            max_abs = err
        if rel > max_rel:
            max_rel = rel
    return max_abs, max_rel


def _bench_speedup_and_parity(
    pool: Sequence[SyntheticBondCase],
    throughput: dict[str, Any],
    *,
    reg: ConventionRegistry,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fast_p_by_n = {int(r["n"]): r for r in throughput["fast_price"]}
    fast_y_by_n = {int(r["n"]): r for r in throughput["fast_yield"]}
    ref_y_by_n = {int(r["n"]): r for r in throughput["reference_yield"]}

    for ref_p_row in throughput["reference_price"]:
        n = int(ref_p_row["n"])
        bonds, settles, yields_f64, yields_dec = _tile_cases(pool, n)
        ref_quotes = [
            price_bond(b, s, y, registry=reg)
            for b, s, y in zip(bonds, settles, yields_dec, strict=True)
        ]
        ref_risks = [
            compute_risk(b, s, y, registry=reg)
            for b, s, y in zip(bonds, settles, yields_dec, strict=True)
        ]
        ref_yields = [
            yield_from_price(b, s, q.clean_price, price_type="clean", registry=reg)
            for b, s, q in zip(bonds, settles, ref_quotes, strict=True)
        ]

        fast_p = price_batch(bonds, settles, yields_f64, use_cache=True, registry=reg)
        fast_y = yield_batch(
            bonds,
            settles,
            [float(q.clean_price) for q in ref_quotes],
            use_cache=True,
            registry=reg,
        )
        assert fast_p.succeeded == n and fast_y.succeeded == n

        d_abs, d_rel = _max_abs_and_rel([q.dirty_price for q in ref_quotes], fast_p.dirty_price)
        c_abs, c_rel = _max_abs_and_rel([q.clean_price for q in ref_quotes], fast_p.clean_price)
        a_abs, a_rel = _max_abs_and_rel(
            [q.accrued_interest for q in ref_quotes], fast_p.accrued_interest
        )
        y_abs, y_rel = _max_abs_and_rel([yr.yield_rate for yr in ref_yields], fast_y.yield_rate)
        dv_abs, dv_rel = _max_abs_and_rel([rk.dv01 for rk in ref_risks], fast_p.dv01)
        md_abs, md_rel = _max_abs_and_rel(
            [rk.macaulay_duration for rk in ref_risks], fast_p.macaulay_duration
        )
        cv_abs, cv_rel = _max_abs_and_rel([rk.convexity for rk in ref_risks], fast_p.convexity)

        fp_row = fast_p_by_n.get(n)
        fy_row = fast_y_by_n.get(n)
        ry_row = ref_y_by_n.get(n)
        if fp_row is None:
            t_fp: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                price_batch(bonds, settles, yields_f64, use_cache=True, registry=reg)
                t_fp.append(time.perf_counter() - t0)
            fp_med = _summarize_samples(t_fp)["median"]
        else:
            fp_med = float(fp_row["elapsed_median_s"])

        if fy_row is None:
            t_fy: list[float] = []
            c_arr = np.array([float(q.clean_price) for q in ref_quotes], dtype=np.float64)
            for _ in range(3):
                t0 = time.perf_counter()
                yield_batch(bonds, settles, c_arr, use_cache=True, registry=reg)
                t_fy.append(time.perf_counter() - t0)
            fy_med = _summarize_samples(t_fy)["median"]
        else:
            fy_med = float(fy_row["elapsed_median_s"])

        rows.append(
            {
                "n": n,
                "price_ref_median_s": float(ref_p_row["elapsed_median_s"]),
                "price_fast_median_s": fp_med,
                "price_speedup": float(ref_p_row["elapsed_median_s"]) / fp_med,
                "yield_ref_median_s": float(ry_row["elapsed_median_s"]) if ry_row else 0.0,
                "yield_fast_median_s": fy_med,
                "yield_speedup": (float(ry_row["elapsed_median_s"]) / fy_med) if ry_row else 0.0,
                "dirty_max_abs_err": d_abs,
                "dirty_max_rel_err": d_rel,
                "clean_max_abs_err": c_abs,
                "clean_max_rel_err": c_rel,
                "ai_max_abs_err": a_abs,
                "ai_max_rel_err": a_rel,
                "yield_max_abs_err": y_abs,
                "yield_max_rel_err": y_rel,
                "dv01_max_abs_err": dv_abs,
                "dv01_max_rel_err": dv_rel,
                "mac_dur_max_abs_err": md_abs,
                "mac_dur_max_rel_err": md_rel,
                "convexity_max_abs_err": cv_abs,
                "convexity_max_rel_err": cv_rel,
            }
        )
    return rows


def _bench_cache_impact(
    pool: Sequence[SyntheticBondCase],
    *,
    seed: int,
    cfg: BenchProfileConfig,
    reg: ConventionRegistry,
) -> dict[str, Any]:
    unique_cases, _ = _build_clean_pool(cfg.unique_cold_count, seed=seed + 101, reg=reg)
    u_bonds = [c.bond for c in unique_cases]
    u_settles = [c.settlement_date for c in unique_cases]
    u_yields = [float(c.yield_rate) for c in unique_cases]

    # Warm-up before measuring cache regimes
    _ = price_batch(u_bonds[:200], u_settles[:200], u_yields[:200], use_cache=False, registry=reg)

    u_uncached_times: list[float] = []
    for _ in range(cfg.repeats):
        clear_schedule_cache()
        t0 = time.perf_counter()
        price_batch(u_bonds, u_settles, u_yields, use_cache=False, registry=reg)
        u_uncached_times.append(time.perf_counter() - t0)

    u_cold_fill_times: list[float] = []
    u_cold_stats: dict[str, int] = {}
    for _ in range(cfg.repeats):
        clear_schedule_cache()
        t0 = time.perf_counter()
        price_batch(u_bonds, u_settles, u_yields, use_cache=True, registry=reg)
        u_cold_fill_times.append(time.perf_counter() - t0)
        u_cold_stats = get_schedule_cache_stats()

    clear_schedule_cache()
    price_batch(u_bonds, u_settles, u_yields, use_cache=True, registry=reg)
    u_warm_times: list[float] = []
    u_warm_stats: dict[str, int] = {}
    for _ in range(cfg.repeats):
        clear_schedule_cache()
        price_batch(u_bonds, u_settles, u_yields, use_cache=True, registry=reg)
        # Measure second hit pass cleanly with counters reset on a separate snapshot
        t0 = time.perf_counter()
        price_batch(u_bonds, u_settles, u_yields, use_cache=True, registry=reg)
        u_warm_times.append(time.perf_counter() - t0)
        u_warm_stats = get_schedule_cache_stats()

    # Portfolio with high schedule reuse (N = reuse_count tiled from reuse_pool)
    reuse_pool_size = min(len(pool), 1_000 if cfg.mode.startswith("full") else 200)
    r_bonds, r_settles, r_yields, _ = _tile_cases(pool[:reuse_pool_size], cfg.reuse_count)
    r_uncached_times: list[float] = []
    for _ in range(cfg.repeats):
        t0 = time.perf_counter()
        price_batch(
            r_bonds,
            r_settles,
            r_yields,
            use_cache=False,
            chunk_size=cfg.breakdown_chunk,
            registry=reg,
        )
        r_uncached_times.append(time.perf_counter() - t0)

    r_cached_times: list[float] = []
    r_stats: dict[str, int] = {}
    clear_schedule_cache()
    price_batch(
        r_bonds[:reuse_pool_size],
        r_settles[:reuse_pool_size],
        r_yields[:reuse_pool_size],
        use_cache=True,
        registry=reg,
    )
    for _ in range(cfg.repeats):
        clear_schedule_cache()
        t0 = time.perf_counter()
        price_batch(
            r_bonds,
            r_settles,
            r_yields,
            use_cache=True,
            chunk_size=cfg.breakdown_chunk,
            registry=reg,
        )
        r_cached_times.append(time.perf_counter() - t0)
        r_stats = get_schedule_cache_stats()

    u_unc_s = _summarize_samples(u_uncached_times)
    u_cold_s = _summarize_samples(u_cold_fill_times)
    u_warm_s = _summarize_samples(u_warm_times)
    r_unc_s = _summarize_samples(r_uncached_times)
    r_cac_s = _summarize_samples(r_cached_times)

    return {
        "unique_bonds": {
            "n": len(u_bonds),
            "use_cache_false_median_s": u_unc_s["median"],
            "use_cache_false_iqr_s": u_unc_s["iqr"],
            "use_cache_true_cold_fill_median_s": u_cold_s["median"],
            "use_cache_true_cold_fill_iqr_s": u_cold_s["iqr"],
            "use_cache_true_warm_hit_median_s": u_warm_s["median"],
            "use_cache_true_warm_hit_iqr_s": u_warm_s["iqr"],
            "warm_vs_uncached_speedup": u_unc_s["median"] / u_warm_s["median"],
            "cold_cache_stats": u_cold_stats,
            "warm_cache_stats": u_warm_stats,
        },
        "overlapping_portfolio": {
            "n": cfg.reuse_count,
            "unique_schedules": reuse_pool_size,
            "use_cache_false_median_s": r_unc_s["median"],
            "use_cache_false_iqr_s": r_unc_s["iqr"],
            "use_cache_true_median_s": r_cac_s["median"],
            "use_cache_true_iqr_s": r_cac_s["iqr"],
            "speedup": r_unc_s["median"] / r_cac_s["median"],
            "cache_stats": r_stats,
        },
    }


def _run_breakdown_pass(
    bonds: Sequence[BondTermSheet],
    settles: Sequence[dt.date],
    yields: Sequence[float],
    *,
    use_cache: bool,
    chunk_size: int,
    reg: ConventionRegistry,
) -> dict[str, float]:
    n, settle_seq = _normalize_batch_inputs(bonds, settles, yields, "yields", chunk_size)
    cal_map = preload_calendars(reg)
    t_val_terms = 0.0
    t_pack = 0.0
    t_math = 0.0
    t_alloc_and_scatter = 0.0

    t_alloc0 = time.perf_counter()
    ok_mask = np.zeros(n, dtype=np.bool_)
    dirty_out = np.zeros(n, dtype=np.float64)
    clean_out = np.zeros(n, dtype=np.float64)
    ai_out = np.zeros(n, dtype=np.float64)
    mac_out = np.zeros(n, dtype=np.float64)
    mod_out = np.zeros(n, dtype=np.float64)
    conv_out = np.zeros(n, dtype=np.float64)
    dv01_out = np.zeros(n, dtype=np.float64)
    t_alloc_and_scatter += time.perf_counter() - t_alloc0

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        valid_indices: list[int] = []
        valid_terms: list[FastTermData] = []
        valid_yields: list[float] = []

        t0 = time.perf_counter()
        for i in range(start, end):
            bond = _coerce_term_sheet_fast(bonds[i])
            settle_d = _resolve_settlement_item(settle_seq[i])
            y_val = _resolve_scalar_f64(yields[i], "yield")
            terms = _get_or_build_terms(
                bond, settle_d, None, reg, use_cache, cal_map=cal_map
            )
            valid_indices.append(i)
            valid_terms.append(terms)
            valid_yields.append(y_val)
        t_val_terms += time.perf_counter() - t0

        t1 = time.perf_counter()
        mat = pack_batch_matrices(valid_terms)
        y_arr = np.asarray(valid_yields, dtype=np.float64)
        t_pack += time.perf_counter() - t1

        t2 = time.perf_counter()
        fast_res = price_fast_matrices(mat, y_arr)
        t_math += time.perf_counter() - t2

        t3 = time.perf_counter()
        idx_arr = np.asarray(valid_indices, dtype=np.intp)
        ok_mask[idx_arr] = True
        dirty_out[idx_arr] = fast_res.dirty_price
        clean_out[idx_arr] = fast_res.clean_price
        ai_out[idx_arr] = fast_res.accrued_interest
        mac_out[idx_arr] = fast_res.macaulay_duration
        mod_out[idx_arr] = fast_res.modified_duration
        conv_out[idx_arr] = fast_res.convexity
        dv01_out[idx_arr] = fast_res.dv01
        t_alloc_and_scatter += time.perf_counter() - t3

    total = t_val_terms + t_pack + t_math + t_alloc_and_scatter
    return {
        "validation_and_terms_s": t_val_terms,
        "matrix_packing_s": t_pack,
        "vectorized_math_s": t_math,
        "result_assembly_s": t_alloc_and_scatter,
        "total_s": total,
    }


def _extract_profile_top(pr: cProfile.Profile) -> dict[str, Any]:
    ps = pstats.Stats(pr)
    total_tt = float(getattr(ps, "total_tt", 0.0))
    if total_tt <= 0.0:
        total_tt = 1e-12

    entries: list[dict[str, Any]] = []
    stats_dict: dict[tuple[str, int, str], tuple[int, int, float, float, Any]] = getattr(
        ps, "stats", {}
    )
    for (filename, lineno, funcname), (cc, nc, tt, ct, _callers) in stats_dict.items():
        if "cProfile" in filename or "pstats" in filename:
            continue
        short_file = filename
        for marker in ("yubiprice", "numpy", "pydantic", "Lib", "lib/"):
            idx = filename.find(marker)
            if idx != -1:
                short_file = filename[idx:]
                break
        entries.append(
            {
                "function": funcname,
                "location": f"{short_file.replace(os.sep, '/')}:{lineno}",
                "ncalls": int(nc),
                "prim_calls": int(cc),
                "tottime_s": float(tt),
                "tottime_pct": float(100.0 * tt / total_tt),
                "cumtime_s": float(ct),
                "cumtime_pct": float(100.0 * ct / total_tt),
                "is_entry_wrapper": funcname == "price_batch",
            }
        )

    by_tottime = sorted(entries, key=lambda r: float(r["tottime_s"]), reverse=True)[:10]
    by_cumtime_non_entry = [
        r for r in sorted(entries, key=lambda r: float(r["cumtime_s"]), reverse=True)
        if not bool(r["is_entry_wrapper"])
    ][:10]

    # Top 3 meaningful hot functions by self-time plus non-wrapper cumulative callers.
    top3_self = by_tottime[:3]
    top3_cum = by_cumtime_non_entry[:3]
    return {
        "total_profiled_s": total_tt,
        "top3_self_time": top3_self,
        "top3_cumulative": top3_cum,
        "top10_self_time": by_tottime,
    }


def _bench_time_breakdown_and_profile(
    pool: Sequence[SyntheticBondCase],
    *,
    cfg: BenchProfileConfig,
    reg: ConventionRegistry,
) -> tuple[dict[str, Any], dict[str, Any]]:
    bonds, settles, yields_f64, _ = _tile_cases(pool, cfg.breakdown_n)

    def _collect_mode(use_cache: bool) -> dict[str, Any]:
        runs: list[dict[str, float]] = []
        if use_cache:
            clear_schedule_cache()
            price_batch(
                bonds,
                settles,
                yields_f64,
                use_cache=True,
                chunk_size=cfg.breakdown_chunk,
                registry=reg,
            )
        for _ in range(cfg.repeats):
            if not use_cache:
                clear_schedule_cache()
            runs.append(
                _run_breakdown_pass(
                    bonds,
                    settles,
                    yields_f64,
                    use_cache=use_cache,
                    chunk_size=cfg.breakdown_chunk,
                    reg=reg,
                )
            )
        if not use_cache:
            clear_schedule_cache()
        t0 = time.perf_counter()
        price_batch(
            bonds,
            settles,
            yields_f64,
            use_cache=use_cache,
            chunk_size=cfg.breakdown_chunk,
            registry=reg,
        )
        baseline_check_s = time.perf_counter() - t0

        stage_keys = (
            "validation_and_terms_s",
            "matrix_packing_s",
            "vectorized_math_s",
            "result_assembly_s",
            "total_s",
        )
        summary: dict[str, Any] = {
            "n": cfg.breakdown_n,
            "chunk_size": cfg.breakdown_chunk,
            "use_cache": use_cache,
        }
        medians: dict[str, float] = {}
        for k in stage_keys:
            st = _summarize_samples([r[k] for r in runs])
            summary[k] = st
            medians[k] = float(st["median"])
        tot = medians["total_s"] if medians["total_s"] > 0.0 else 1e-12
        summary["share_pct"] = {
            "validation_and_terms": 100.0 * medians["validation_and_terms_s"] / tot,
            "matrix_packing": 100.0 * medians["matrix_packing_s"] / tot,
            "vectorized_math": 100.0 * medians["vectorized_math_s"] / tot,
            "result_assembly": 100.0 * medians["result_assembly_s"] / tot,
        }
        summary["price_batch_baseline_check_s"] = baseline_check_s
        return summary

    cold_bd = _collect_mode(False)
    warm_bd = _collect_mode(True)

    # cProfile passes on price_batch at breakdown_n
    clear_schedule_cache()
    pr_cold = cProfile.Profile()
    pr_cold.enable()
    price_batch(
        bonds, settles, yields_f64, use_cache=False, chunk_size=cfg.breakdown_chunk, registry=reg
    )
    pr_cold.disable()

    clear_schedule_cache()
    price_batch(
        bonds, settles, yields_f64, use_cache=True, chunk_size=cfg.breakdown_chunk, registry=reg
    )
    pr_warm = cProfile.Profile()
    pr_warm.enable()
    price_batch(
        bonds, settles, yields_f64, use_cache=True, chunk_size=cfg.breakdown_chunk, registry=reg
    )
    pr_warm.disable()

    breakdown = {
        "n": cfg.breakdown_n,
        "chunk_size": cfg.breakdown_chunk,
        "cold_uncached": cold_bd,
        "warm_cached": warm_bd,
    }
    cprofile = {
        "n": cfg.breakdown_n,
        "chunk_size": cfg.breakdown_chunk,
        "cold_uncached": _extract_profile_top(pr_cold),
        "warm_cached": _extract_profile_top(pr_warm),
    }
    return breakdown, cprofile


def _bench_chunk_sweep(
    pool: Sequence[SyntheticBondCase],
    *,
    cfg: BenchProfileConfig,
    reg: ConventionRegistry,
) -> dict[str, Any]:
    bonds, settles, yields_f64, _ = _tile_cases(pool, cfg.sweep_n)
    # Prime cache once before sweep
    _ = price_batch(
        bonds[: len(pool)],
        settles[: len(pool)],
        yields_f64[: len(pool)],
        use_cache=True,
        registry=reg,
    )

    # Verify chunk_size=None vs chunked bit-identity cleanly at 100k (or sweep_n in quick)
    n_ref_check = min(100_000, cfg.sweep_n)
    h_unchunked = price_batch(
        bonds[:n_ref_check],
        settles[:n_ref_check],
        yields_f64[:n_ref_check],
        use_cache=True,
        chunk_size=None,
        registry=reg,
    ).golden_hash()
    h_chunked = price_batch(
        bonds[:n_ref_check],
        settles[:n_ref_check],
        yields_f64[:n_ref_check],
        use_cache=True,
        chunk_size=min(5_000, n_ref_check),
        registry=reg,
    ).golden_hash()
    unchunked_match = h_unchunked == h_chunked

    # Theoretical unchunked matrix footprint at sweep_n
    sample_terms = [
        build_fast_terms(c.bond, c.settlement_date, registry=reg) for c in pool
    ]
    max_cols = max(len(t.cashflows) for t in sample_terms)
    # cashflows, exponents, times_years in BatchMatrixInputs + cf_m, exp_m, t_m, pv in kernel
    est_unchunked_gib = (float(cfg.sweep_n) * float(max_cols) * 8.0 * 7.0) / float(1024**3)

    rows: list[dict[str, Any]] = []
    ref_hash: str | None = None
    for chunk_sz in cfg.sweep_chunks:
        _ = price_batch(
            bonds[: min(cfg.sweep_n, 20_000)],
            settles[: min(cfg.sweep_n, 20_000)],
            yields_f64[: min(cfg.sweep_n, 20_000)],
            use_cache=True,
            chunk_size=chunk_sz,
            registry=reg,
        )
        run_times: list[float] = []
        ghash = ""
        for _ in range(cfg.repeats):
            t0 = time.perf_counter()
            res: BatchPricingResult = price_batch(
                bonds,
                settles,
                yields_f64,
                use_cache=True,
                chunk_size=chunk_sz,
                registry=reg,
            )
            run_times.append(time.perf_counter() - t0)
            assert res.succeeded == cfg.sweep_n
            if not ghash:
                ghash = res.golden_hash()

        if ref_hash is None:
            ref_hash = ghash
        peak_mib, rss_mib = _measure_memory_pass(
            functools.partial(
                price_batch,
                bonds,
                settles,
                yields_f64,
                use_cache=True,
                chunk_size=chunk_sz,
                registry=reg,
            )
        )
        del res
        gc.collect()
        t_stats = _summarize_samples(run_times)
        bps_stats = _summarize_samples([float(cfg.sweep_n) / t for t in run_times])
        rows.append(
            {
                "chunk_size": chunk_sz,
                "elapsed_median_s": t_stats["median"],
                "elapsed_iqr_s": t_stats["iqr"],
                "throughput_median_bps": bps_stats["median"],
                "throughput_iqr_bps": bps_stats["iqr"],
                "tracemalloc_peak_mib": peak_mib,
                "process_peak_rss_mib": rss_mib,
                "golden_hash": ghash,
                "bit_identical": ghash == ref_hash,
                "runs_s": t_stats["samples"],
            }
        )

    best_row = max(rows, key=lambda r: float(r["throughput_median_bps"]))
    return {
        "n": cfg.sweep_n,
        "all_bit_identical": all(bool(r["bit_identical"]) for r in rows) and unchunked_match,
        "unchunked_match_n": n_ref_check,
        "unchunked_match": unchunked_match,
        "max_matrix_cols": max_cols,
        "theoretical_unchunked_matrix_gib": est_unchunked_gib,
        "sweet_spot_chunk_size": best_row["chunk_size"],
        "sweet_spot_throughput_bps": best_row["throughput_median_bps"],
        "sweet_spot_peak_mib": best_row["tracemalloc_peak_mib"],
        "rows": rows,
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    ds = payload["dataset"]
    scal = payload["scalar_latency"]
    batch = payload["batch_throughput"]
    parity = payload["speedup_and_parity"]
    cache = payload["cache_impact"]
    bd = payload["time_breakdown"]
    prof = payload["cprofile_top_bottlenecks"]
    sweep = payload["chunk_sweep"]

    lines: list[str] = [
        f"# yubiprice Benchmark Report ({env['tag']}, mode={ds['mode']})",
        "",
        "## Environment & Dataset",
        "",
        f"- **Timestamp (UTC):** {env['timestamp_utc']}",
        f"- **Git commit:** `{env['git_commit']}`",
        (
            f"- **Host / Container:** `in_docker={env['in_docker']}`, "
            f"`OS={env['os']}`, `CPU={env['cpu_model']}` ({env['cpu_count']} cores), "
            f"`RAM={env['ram_total_gb']} GiB`"
        ),
        f"- **Runtime:** Python `{env['python_version']}`, NumPy `{env['numpy_version']}`",
        (
            f"- **Dataset:** `seed={ds['seed']}`, "
            f"`pool_usable={ds['pool_usable']}/{ds['pool_requested']}`, "
            f"`unique_cold_n={ds['unique_cold_n']}`, `repeats={ds['repeats']}` (+ warm-up)"
        ),
        f"- **Warm-up policy:** {ds['warmup_policy']}",
        "",
        "## Scalar Latency (per bond, median / IQR across sweeps)",
        "",
        (
            "> **Note:** The fast engine is a vectorized batch engine (`pack_batch_matrices` + "
            "`price_fast_matrices`); for a single bond (`N = 1`), matrix setup matches or "
            "slightly trails the scalar `Decimal` engine rather than speeding it up."
        ),
        "",
        (
            "| Operation | Ref p50 (ms) | Ref p95 (ms) | Ref p99 (ms) | "
            "Fast p50 (ms) | Fast p95 (ms) | Fast p99 (ms) | Speedup (p50) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("price_from_yield", "price_from_yield"),
        ("yield_from_price", "yield_from_price"),
        ("full_risk", "full_risk"),
    ):
        sec = scal[key]
        r = sec["reference"]
        f = sec["fast"]
        lines.append(
            f"| `{label}` | {r['p50_median_ms']:.4f} ({r['p50_iqr_ms']:.4f}) | "
            f"{r['p95_median_ms']:.4f} | {r['p99_median_ms']:.4f} | "
            f"{f['p50_median_ms']:.4f} ({f['p50_iqr_ms']:.4f}) | "
            f"{f['p95_median_ms']:.4f} | {f['p99_median_ms']:.4f} | "
            f"{sec['speedup_p50']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "## Batch Throughput & Scaling Curve",
            "",
            (
                "| Engine | Operation | N | Chunk Size | Elapsed Median (s) | IQR (s) | "
                "Throughput (bonds/s) | Peak Traced (MiB) | Peak RSS (MiB) |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for eng, op, rows in (
        ("fast", "price_batch", batch["fast_price"]),
        ("fast", "yield_batch", batch["fast_yield"]),
        ("reference", "price_bond", batch["reference_price"]),
        ("reference", "yield_from_price", batch["reference_yield"]),
    ):
        for r in rows:
            cs = str(r.get("chunk_size", "-"))
            lines.append(
                f"| {eng} | `{op}` | {r['n']:,} | {cs} | "
                f"{r['elapsed_median_s']:.4f} | {r['elapsed_iqr_s']:.4f} | "
                f"{r['throughput_median_bps']:,.1f} | {r['tracemalloc_peak_mib']:.2f} | "
                f"{r['process_peak_rss_mib']:.2f} |"
            )
    lines.append("")
    lines.append(f"**Scaling knee:** {batch['scaling_knee']['summary']}")

    lines.extend(
        [
            "",
            "## Speedup & Parity vs Decimal Reference",
            "",
            (
                "| N | Price Speedup | Yield Speedup | Max Dirty Rel Err | "
                "Max Clean Rel Err | Max AI Rel Err | Max Yield Rel Err | Max DV01 Rel Err |"
            ),
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in parity:
        lines.append(
            f"| {r['n']:,} | {r['price_speedup']:.2f}x | {r['yield_speedup']:.2f}x | "
            f"{r['dirty_max_rel_err']:.3e} | {r['clean_max_rel_err']:.3e} | "
            f"{r['ai_max_rel_err']:.3e} | {r['yield_max_rel_err']:.3e} | "
            f"{r['dv01_max_rel_err']:.3e} |"
        )

    lines.extend(
        [
            "",
            "## Schedule Cache Impact",
            "",
            (
                "| Scenario | N | Uncached Median (s) | Cached Cold Fill (s) | "
                "Cached Warm (s) | Speedup (Warm vs Uncached) |"
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    u = cache["unique_bonds"]
    lines.append(
        f"| Unique schedules | {u['n']:,} | {u['use_cache_false_median_s']:.4f} | "
        f"{u['use_cache_true_cold_fill_median_s']:.4f} | "
        f"{u['use_cache_true_warm_hit_median_s']:.4f} | {u['warm_vs_uncached_speedup']:.2f}x |"
    )
    ov = cache["overlapping_portfolio"]
    lines.append(
        f"| Overlapping portfolio ({ov['unique_schedules']:,} keys) | {ov['n']:,} | "
        f"{ov['use_cache_false_median_s']:.4f} | - | "
        f"{ov['use_cache_true_median_s']:.4f} | {ov['speedup']:.2f}x |"
    )

    lines.extend(
        [
            "",
            f"## Time Breakdown at N = {bd['n']:,}",
            "",
            (
                "| Mode | Validation + Terms (%) | Matrix Packing (%) | "
                "Vectorized Math (%) | Result Assembly (%) | Total Median (s) |"
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    mode_pairs = (
        ("Cold (`use_cache=False`)", "cold_uncached"),
        ("Warm (`use_cache=True`)", "warm_cached"),
    )
    for label, key in mode_pairs:
        sec = bd[key]
        sh = sec["share_pct"]
        lines.append(
            f"| {label} | {sh['validation_and_terms']:.1f}% | {sh['matrix_packing']:.1f}% | "
            f"{sh['vectorized_math']:.1f}% | {sh['result_assembly']:.1f}% | "
            f"{sec['total_s']['median']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"## Top 3 Bottlenecks (`cProfile` at N = {prof['n']:,})",
            "",
        ]
    )
    for label, key in mode_pairs:
        psec = prof[key]
        lines.append(f"### {label} — Total profiled time: {psec['total_profiled_s']:.4f}s")
        lines.append("")
        lines.append("**Top 3 by self-time (`tottime`):**")
        lines.append("")
        lines.append("| Rank | Function | Location | Calls | Self (s) | Self (%) | Cum (%) |")
        lines.append("|---:|---|---|---:|---:|---:|---:|")
        for idx, item in enumerate(psec["top3_self_time"], start=1):
            lines.append(
                f"| {idx} | `{item['function']}` | `{item['location']}` | {item['ncalls']:,} | "
                f"{item['tottime_s']:.4f} | {item['tottime_pct']:.2f}% | "
                f"{item['cumtime_pct']:.2f}% |"
            )
        lines.append("")
        lines.append("**Top 3 cumulative sub-calls (excluding top-level `price_batch`):**")
        lines.append("")
        lines.append("| Rank | Function | Location | Calls | Cum (s) | Cum (%) |")
        lines.append("|---:|---|---|---:|---:|---:|")
        for idx, item in enumerate(psec["top3_cumulative"], start=1):
            lines.append(
                f"| {idx} | `{item['function']}` | `{item['location']}` | {item['ncalls']:,} | "
                f"{item['cumtime_s']:.4f} | {item['cumtime_pct']:.2f}% |"
            )
        lines.append("")

    lines.extend(
        [
            f"## Chunk-Size Sweep at N = {sweep['n']:,}",
            "",
            (
                f"- **Theoretical unchunked matrix memory** (`M={sweep['max_matrix_cols']}` cols): "
                f"`{sweep['theoretical_unchunked_matrix_gib']:.2f} GiB` "
                "(requires chunking to stay bounded inside 8 GiB hosts/containers)."
            ),
            (
                f"- **Bit-identical across all chunk sizes (and unchunked check):** "
                f"`{sweep['all_bit_identical']}`"
            ),
            (
                f"- **Sweet spot:** `chunk_size={sweep['sweet_spot_chunk_size']}` "
                f"({sweep['sweet_spot_throughput_bps']:,.1f} bonds/s, "
                f"peak traced {sweep['sweet_spot_peak_mib']:.2f} MiB)"
            ),
            "",
            (
                "| Chunk Size | Elapsed Median (s) | IQR (s) | Throughput (bonds/s) | "
                "Peak Traced (MiB) | Peak RSS (MiB) | Bit-Identical |"
            ),
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in sweep["rows"]:
        lines.append(
            f"| {r['chunk_size']} | {r['elapsed_median_s']:.4f} | {r['elapsed_iqr_s']:.4f} | "
            f"{r['throughput_median_bps']:,.1f} | {r['tracemalloc_peak_mib']:.2f} | "
            f"{r['process_peak_rss_mib']:.2f} | `{r['bit_identical']}` |"
        )
    lines.append("")
    bva = payload.get("before_vs_after")
    if isinstance(bva, dict):
        lines.extend(
            [
                (
                    f"## Before vs After Optimization (Phase 8b vs baseline commit "
                    f"`{bva['baseline_commit']}`)"
                ),
                "",
                (
                    "| Metric (N = 100,000) | Before (`"
                    + str(bva["baseline_commit"])
                    + "`) | After (`"
                    + str(env["git_commit"])
                    + "`) | Speedup / Delta |"
                ),
                "|---|---:|---:|---:|",
            ]
        )
        for row in bva["rows"]:
            lines.append(
                f"| {row['metric']} | {row['before']} | {row['after']} | {row['delta']} |"
            )
        lines.append("")
    return "\n".join(lines)


def _compute_before_vs_after(
    baseline_path: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_commit = str(base.get("environment", {}).get("git_commit", "unknown"))

    def _find_100k_price(doc: dict[str, Any]) -> dict[str, Any]:
        for r in doc["batch_throughput"]["fast_price"]:
            if int(r["n"]) == 100_000:
                return dict(r)
        return dict(doc["batch_throughput"]["fast_price"][-1])

    b_p100 = _find_100k_price(base)
    a_p100 = _find_100k_price(payload)
    b_cold_ov = base["cache_impact"]["overlapping_portfolio"]
    a_cold_ov = payload["cache_impact"]["overlapping_portfolio"]
    b_cold_s = float(b_cold_ov["use_cache_false_median_s"])
    a_cold_s = float(a_cold_ov["use_cache_false_median_s"])
    b_cold_bps = float(b_cold_ov["n"]) / b_cold_s
    a_cold_bps = float(a_cold_ov["n"]) / a_cold_s
    b_bd_warm = base["time_breakdown"]["warm_cached"]
    a_bd_warm = payload["time_breakdown"]["warm_cached"]
    b_bd_cold = base["time_breakdown"]["cold_uncached"]
    a_bd_cold = payload["time_breakdown"]["cold_uncached"]

    b_bps = float(b_p100["throughput_median_bps"])
    a_bps = float(a_p100["throughput_median_bps"])
    b_el = float(b_p100["elapsed_median_s"])
    a_el = float(a_p100["elapsed_median_s"])
    b_cold_tot = float(b_bd_cold["total_s"]["median"])
    a_cold_tot = float(a_bd_cold["total_s"]["median"])
    b_warm_tot = float(b_bd_warm["total_s"]["median"])
    a_warm_tot = float(a_bd_warm["total_s"]["median"])

    return {
        "baseline_commit": base_commit,
        "rows": [
            {
                "metric": "Warm `price_batch` 100k throughput (bonds/s)",
                "before": f"{b_bps:,.1f} ({b_el:.4f}s)",
                "after": f"{a_bps:,.1f} ({a_el:.4f}s)",
                "delta": f"{a_bps / b_bps:.2f}x",
            },
            {
                "metric": "Cold `use_cache=False` 100k throughput (bonds/s)",
                "before": f"{b_cold_bps:,.1f} ({b_cold_s:.4f}s)",
                "after": f"{a_cold_bps:,.1f} ({a_cold_s:.4f}s)",
                "delta": f"{a_cold_bps / b_cold_bps:.2f}x",
            },
            {
                "metric": "Cold breakdown: Validation + Terms share / total (s)",
                "before": (
                    f"{b_bd_cold['share_pct']['validation_and_terms']:.1f}% ({b_cold_tot:.4f}s)"
                ),
                "after": (
                    f"{a_bd_cold['share_pct']['validation_and_terms']:.1f}% ({a_cold_tot:.4f}s)"
                ),
                "delta": f"{b_cold_tot / a_cold_tot:.2f}x",
            },
            {
                "metric": "Warm breakdown: Validation + Terms share / total (s)",
                "before": (
                    f"{b_bd_warm['share_pct']['validation_and_terms']:.1f}% ({b_warm_tot:.4f}s)"
                ),
                "after": (
                    f"{a_bd_warm['share_pct']['validation_and_terms']:.1f}% ({a_warm_tot:.4f}s)"
                ),
                "delta": f"{b_warm_tot / a_warm_tot:.2f}x",
            },
        ],
    }


def run_benchmark(
    *,
    quick: bool = False,
    repeats: int | None = None,
    max_scale: int | None = None,
    seed: int = 20261204,
    output_dir: Path = _REPO_ROOT / "benchmarks" / "results",
    raw_dir: Path | None = None,
    write_raw: bool = True,
    tag: str = "auto",
    baseline_json: Path | None = None,
) -> dict[str, Any]:
    """Execute full or quick benchmark suite and write JSON/Markdown reports."""
    reg = load_registry()
    cfg = _make_config(quick=quick, repeats_override=repeats, max_scale=max_scale)
    env = _collect_environment(tag)
    pool, dropped = _build_clean_pool(cfg.pool_size, seed=seed, reg=reg)

    dataset_info: dict[str, Any] = {
        "seed": seed,
        "mode": cfg.mode,
        "repeats": cfg.repeats,
        "warmup_policy": (
            "1 dedicated warm-up sweep before each scalar/cache/chunk benchmark; "
            "cache pre-primed before steady-state throughput & time-breakdown repeats."
        ),
        "pool_requested": cfg.pool_size,
        "pool_usable": len(pool),
        "pool_filtered_zero_exp": dropped,
        "unique_cold_n": cfg.unique_cold_count,
        "reuse_n": cfg.reuse_count,
        "conventions": [
            "30/360 US",
            "30E/360",
            "ACT/360",
            "ACT/365F",
            "ACT/ACT ISDA",
            "ACT/ACT ICMA",
        ],
        "bond_types": ["fixed_bullet", "zero_coupon", "amortizing"],
    }

    def _log(msg: str) -> None:
        if not quick:
            print(msg, flush=True)

    _log("[bench 1/6] scalar latency...")
    scalar = _bench_scalar_latency(pool, cfg=cfg, reg=reg)
    _log("[bench 2/6] batch throughput & scaling (1k..1M)...")
    throughput = _bench_batch_throughput(pool, cfg=cfg, reg=reg)
    _log("[bench 3/6] speedup & parity vs Decimal reference...")
    parity = _bench_speedup_and_parity(pool, throughput, reg=reg)
    _log("[bench 4/6] schedule cache impact...")
    cache = _bench_cache_impact(pool, seed=seed, cfg=cfg, reg=reg)
    _log("[bench 5/6] stage breakdown & cProfile (cold/warm)...")
    breakdown, cprofile = _bench_time_breakdown_and_profile(pool, cfg=cfg, reg=reg)
    _log("[bench 6/6] chunk-size sweep...")
    sweep = _bench_chunk_sweep(pool, cfg=cfg, reg=reg)

    payload: dict[str, Any] = {
        "environment": env,
        "dataset": dataset_info,
        "scalar_latency": scalar,
        "batch_throughput": throughput,
        "speedup_and_parity": parity,
        "cache_impact": cache,
        "time_breakdown": breakdown,
        "cprofile_top_bottlenecks": cprofile,
        "chunk_sweep": sweep,
    }
    if baseline_json is not None and baseline_json.exists():
        payload["before_vs_after"] = _compute_before_vs_after(baseline_json, payload)
    _assert_all_finite(payload)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = output_dir / "summary.json"
    summary_md = output_dir / "summary.md"
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary_md.write_text(_render_markdown(payload), encoding="utf-8")

    if write_raw:
        resolved_raw_dir = raw_dir if raw_dir is not None else output_dir / "raw"
        resolved_raw_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        raw_file = resolved_raw_dir / f"bench_{env['tag']}_{cfg.mode}_{stamp}.json"
        raw_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run yubiprice Phase 8 benchmarks.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast smoke/container benchmark (< 15s).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Override timed repeats per benchmark (default: 5 full, 3 quick).",
    )
    parser.add_argument(
        "--max-scale",
        type=int,
        default=None,
        help="Optional cap on maximum N for batch scaling/sweep (e.g. 100000 for Docker compare).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261204,
        help="Deterministic synthetic portfolio RNG seed.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "benchmarks" / "results",
        help="Directory to write summary.json and summary.md.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Directory to store timestamped raw JSON snapshots (default: <output-dir>/raw).",
    )
    parser.add_argument(
        "--no-raw",
        action="store_true",
        help="Disable writing raw snapshot files.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="auto",
        help="Environment tag written into report metadata (auto, native, docker).",
    )
    parser.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Optional prior summary.json path to generate a before-vs-after comparison table.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for benchmarks/run_bench.py."""
    args = _parse_args(argv)
    payload = run_benchmark(
        quick=bool(args.quick),
        repeats=args.repeats,
        max_scale=args.max_scale,
        seed=int(args.seed),
        output_dir=args.output_dir,
        raw_dir=args.raw_dir,
        write_raw=not bool(args.no_raw),
        tag=str(args.tag),
        baseline_json=args.baseline_json,
    )
    mode = payload["dataset"]["mode"]
    tag_val = payload["environment"]["tag"]
    print(f"Benchmark completed ({mode}, tag={tag_val}).")
    for row in payload["batch_throughput"]["fast_price"]:
        print(
            f"  fast_price N={row['n']:>9,}: median={row['elapsed_median_s']:.4f}s "
            f"({row['throughput_median_bps']:,.1f} bonds/s)"
        )
    print(f"Report written to {args.output_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
