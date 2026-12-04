"""Smoke test for benchmarks/run_bench.py verifying JSON/Markdown schema and finiteness."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path


def _assert_all_finite(obj: object) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found in benchmark JSON: {obj!r}"
    elif isinstance(obj, dict):
        for val in obj.values():
            _assert_all_finite(val)
    elif isinstance(obj, list):
        for item in obj:
            _assert_all_finite(item)


def test_benchmark_quick_mode_emits_valid_json_and_markdown(
    repo_root: Path, tmp_path: Path
) -> None:
    """Running benchmarks/run_bench.py --quick produces valid summary JSON and Markdown."""
    script = repo_root / "benchmarks" / "run_bench.py"
    out_dir = tmp_path / "bench_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--quick",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"

    summary_json = out_dir / "summary.json"
    summary_md = out_dir / "summary.md"
    assert summary_json.exists()
    assert summary_md.exists()

    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    _assert_all_finite(payload)

    for key in (
        "environment",
        "dataset",
        "scalar_latency",
        "batch_throughput",
        "speedup_and_parity",
        "cache_impact",
        "time_breakdown",
        "cprofile_top_bottlenecks",
        "chunk_sweep",
    ):
        assert key in payload, f"Missing key {key!r} in summary.json"

    env = payload["environment"]
    assert env["python_version"]
    assert env["numpy_version"]
    assert env["cpu_count"] >= 1
    assert isinstance(env["in_docker"], bool)

    first_batch = payload["batch_throughput"]["fast_price"][0]
    assert first_batch["tracemalloc_peak_mib"] > 0.0
    assert first_batch["process_peak_rss_mib"] > 0.0

    md_text = summary_md.read_text(encoding="utf-8")
    assert "Scalar Latency" in md_text
    assert "Batch Throughput" in md_text
    assert "Top 3 Bottlenecks" in md_text
