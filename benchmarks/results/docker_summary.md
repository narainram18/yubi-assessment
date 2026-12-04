# yubiprice Benchmark Report (docker, mode=full_capped_100000)

## Environment & Dataset

- **Timestamp (UTC):** 2026-12-04T07:45:36.365212+00:00
- **Git commit:** `unknown`
- **Host / Container:** `in_docker=True`, `OS=Linux-6.6.114.1-microsoft-standard-WSL2-x86_64-with-glibc2.36`, `CPU=11th Gen Intel(R) Core(TM) i5-11320H @ 3.20GHz` (4 cores), `RAM=7.76 GiB`
- **Runtime:** Python `3.12.13`, NumPy `2.5.5`
- **Dataset:** `seed=20261204`, `pool_usable=2000/2000`, `unique_cold_n=10000`, `repeats=3` (+ warm-up)
- **Warm-up policy:** 1 dedicated warm-up sweep before each scalar/cache/chunk benchmark; cache pre-primed before steady-state throughput & time-breakdown repeats.

## Scalar Latency (per bond, median / IQR across sweeps)

> **Note:** The fast engine is a vectorized batch engine (`pack_batch_matrices` + `price_fast_matrices`); for a single bond (`N = 1`), matrix setup matches or slightly trails the scalar `Decimal` engine rather than speeding it up.

| Operation | Ref p50 (ms) | Ref p95 (ms) | Ref p99 (ms) | Fast p50 (ms) | Fast p95 (ms) | Fast p99 (ms) | Speedup (p50) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `price_from_yield` | 0.4952 (0.0115) | 1.2580 | 1.3671 | 0.5088 (0.0254) | 1.1954 | 1.8328 | 0.97x |
| `yield_from_price` | 1.8407 (0.0791) | 5.4488 | 7.2312 | 1.2521 (0.0070) | 3.0744 | 3.5006 | 1.47x |
| `full_risk` | 0.5032 (0.0014) | 1.2782 | 1.5854 | 0.5088 (0.0254) | 1.1954 | 1.8328 | 0.99x |

## Batch Throughput & Scaling Curve

| Engine | Operation | N | Chunk Size | Elapsed Median (s) | IQR (s) | Throughput (bonds/s) | Peak Traced (MiB) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fast | `price_batch` | 1,000 | None | 0.0109 | 0.0012 | 91,401.6 | 8.46 | 77.39 |
| fast | `price_batch` | 10,000 | None | 0.1135 | 0.0017 | 88,134.3 | 84.58 | 147.95 |
| fast | `price_batch` | 100,000 | None | 1.5609 | 0.1789 | 64,065.1 | 845.65 | 949.16 |
| fast | `yield_batch` | 1,000 | None | 0.0233 | 0.0007 | 42,844.2 | 8.56 | 77.39 |
| fast | `yield_batch` | 10,000 | None | 0.7472 | 0.0420 | 13,382.8 | 85.55 | 150.34 |
| fast | `yield_batch` | 100,000 | None | 16.5553 | 0.6900 | 6,040.4 | 855.29 | 953.02 |
| reference | `price_bond` | 1,000 | - | 0.9948 | 0.0319 | 1,005.3 | 10.24 | 953.02 |
| reference | `price_bond` | 5,000 | - | 4.9384 | 0.0772 | 1,012.5 | 52.26 | 953.02 |
| reference | `yield_from_price` | 1,000 | - | 8.3288 | 0.0761 | 120.1 | 0.44 | 953.02 |
| reference | `yield_from_price` | 5,000 | - | 41.9405 | 0.0405 | 119.2 | 1.82 | 953.02 |

**Scaling knee:** Peak price_batch median throughput 91401.6 bonds/s observed at N=1000; above N=10k throughput plateaus as Python-level validation/hashing scales O(N) while chunking bounds peak allocation.

## Speedup & Parity vs Decimal Reference

| N | Price Speedup | Yield Speedup | Max Dirty Rel Err | Max Clean Rel Err | Max AI Rel Err | Max Yield Rel Err | Max DV01 Rel Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 90.92x | 356.84x | 8.044e-16 | 8.044e-16 | 7.425e-16 | 1.477e-13 | 6.015e-16 |
| 5,000 | 108.45x | 234.75x | 8.044e-16 | 8.044e-16 | 3.189e-15 | 1.477e-13 | 6.528e-16 |

## Schedule Cache Impact

| Scenario | N | Uncached Median (s) | Cached Cold Fill (s) | Cached Warm (s) | Speedup (Warm vs Uncached) |
|---|---:|---:|---:|---:|---:|
| Unique schedules | 10,000 | 1.8008 | 1.7667 | 0.1134 | 15.88x |
| Overlapping portfolio (1,000 keys) | 100,000 | 18.1065 | - | 1.5387 | 11.77x |

## Time Breakdown at N = 100,000

| Mode | Validation + Terms (%) | Matrix Packing (%) | Vectorized Math (%) | Result Assembly (%) | Total Median (s) |
|---|---:|---:|---:|---:|---:|
| Cold (`use_cache=False`) | 93.3% | 2.4% | 4.4% | 0.1% | 17.9850 |
| Warm (`use_cache=True`) | 22.2% | 26.7% | 50.6% | 0.3% | 1.4051 |

## Top 3 Bottlenecks (`cProfile` at N = 100,000)

### Cold (`use_cache=False`) — Total profiled time: 41.8074s

**Top 3 by self-time (`tottime`):**

| Rank | Function | Location | Calls | Self (s) | Self (%) | Cum (%) |
|---:|---|---|---:|---:|---:|---:|
| 1 | `build_fast_terms` | `yubiprice/fast/engine.py:147` | 100,000 | 3.9099 | 9.35% | 105.02% |
| 2 | `generate_schedule` | `yubiprice/schedule.py:143` | 80,000 | 3.8921 | 9.31% | 62.25% |
| 3 | `weekday` | `lib/python3.12/calendar.py:156` | 4,324,850 | 3.4066 | 8.15% | 14.84% |

**Top 3 cumulative sub-calls (excluding top-level `price_batch`):**

| Rank | Function | Location | Calls | Cum (s) | Cum (%) |
|---:|---|---|---:|---:|---:|
| 1 | `_get_or_build_terms` | `yubiprice/batch.py:297` | 100,000 | 44.4134 | 106.23% |
| 2 | `build_fast_terms` | `yubiprice/fast/engine.py:147` | 100,000 | 43.9069 | 105.02% |
| 3 | `generate_schedule` | `yubiprice/schedule.py:143` | 80,000 | 26.0243 | 62.25% |

### Warm (`use_cache=True`) — Total profiled time: 2.0647s

**Top 3 by self-time (`tottime`):**

| Rank | Function | Location | Calls | Self (s) | Self (%) | Cum (%) |
|---:|---|---|---:|---:|---:|---:|
| 1 | `price_fast_matrices` | `yubiprice/fast/engine.py:431` | 2 | 0.6088 | 29.49% | 31.11% |
| 2 | `pack_batch_matrices` | `yubiprice/fast/engine.py:329` | 2 | 0.3685 | 17.85% | 19.82% |
| 3 | `price_batch` | `yubiprice/batch.py:351` | 1 | 0.2029 | 9.83% | 100.00% |

**Top 3 cumulative sub-calls (excluding top-level `price_batch`):**

| Rank | Function | Location | Calls | Cum (s) | Cum (%) |
|---:|---|---|---:|---:|---:|
| 1 | `price_fast_matrices` | `yubiprice/fast/engine.py:431` | 2 | 0.6423 | 31.11% |
| 2 | `_get_or_build_terms` | `yubiprice/batch.py:297` | 100,000 | 0.5013 | 24.28% |
| 3 | `pack_batch_matrices` | `yubiprice/fast/engine.py:329` | 2 | 0.4092 | 19.82% |

## Chunk-Size Sweep at N = 100,000

- **Theoretical unchunked matrix memory** (`M=119` cols): `0.62 GiB` (requires chunking to stay bounded inside 8 GiB hosts/containers).
- **Bit-identical across all chunk sizes (and unchunked check):** `True`
- **Sweet spot:** `chunk_size=5000` (101,908.8 bonds/s, peak traced 49.51 MiB)

| Chunk Size | Elapsed Median (s) | IQR (s) | Throughput (bonds/s) | Peak Traced (MiB) | Peak RSS (MiB) | Bit-Identical |
|---:|---:|---:|---:|---:|---:|---|
| 1000 | 1.0149 | 0.0371 | 98,527.4 | 15.71 | 1014.09 | `True` |
| 5000 | 0.9813 | 0.0453 | 101,908.8 | 49.51 | 1014.09 | `True` |
| 25000 | 1.2280 | 0.0401 | 81,435.2 | 218.46 | 1014.09 | `True` |
| 100000 | 1.7557 | 0.0541 | 56,957.2 | 845.65 | 1015.04 | `True` |
