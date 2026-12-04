# yubiprice Benchmark Report (native, mode=full_capped_100000)

## Environment & Dataset

- **Timestamp (UTC):** 2026-12-04T07:33:09.450015+00:00
- **Git commit:** `60dbca2`
- **Host / Container:** `in_docker=False`, `OS=Windows-11-10.0.26300-SP0`, `CPU=11th Gen Intel(R) Core(TM) i5-11320H @ 3.20GHz` (8 cores), `RAM=15.79 GiB`
- **Runtime:** Python `3.12.13`, NumPy `2.5.5`
- **Dataset:** `seed=20261204`, `pool_usable=2000/2000`, `unique_cold_n=10000`, `repeats=3` (+ warm-up)
- **Warm-up policy:** 1 dedicated warm-up sweep before each scalar/cache/chunk benchmark; cache pre-primed before steady-state throughput & time-breakdown repeats.

## Scalar Latency (per bond, median / IQR across sweeps)

> **Note:** The fast engine is a vectorized batch engine (`pack_batch_matrices` + `price_fast_matrices`); for a single bond (`N = 1`), matrix setup matches or slightly trails the scalar `Decimal` engine rather than speeding it up.

| Operation | Ref p50 (ms) | Ref p95 (ms) | Ref p99 (ms) | Fast p50 (ms) | Fast p95 (ms) | Fast p99 (ms) | Speedup (p50) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `price_from_yield` | 0.4807 (0.0061) | 1.1927 | 1.6208 | 0.5698 (0.0152) | 1.2574 | 1.7111 | 0.84x |
| `yield_from_price` | 1.9200 (0.0851) | 5.6741 | 6.3684 | 1.4426 (0.0357) | 3.3225 | 3.9144 | 1.33x |
| `full_risk` | 0.4761 (0.0246) | 1.2016 | 1.4054 | 0.5698 (0.0152) | 1.2574 | 1.7111 | 0.84x |

## Batch Throughput & Scaling Curve

| Engine | Operation | N | Chunk Size | Elapsed Median (s) | IQR (s) | Throughput (bonds/s) | Peak Traced (MiB) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fast | `price_batch` | 1,000 | None | 0.0151 | 0.0011 | 66,324.9 | 8.46 | 78.79 |
| fast | `price_batch` | 10,000 | None | 0.1231 | 0.0053 | 81,243.7 | 84.58 | 150.39 |
| fast | `price_batch` | 100,000 | None | 1.5043 | 0.0652 | 66,476.5 | 845.65 | 933.23 |
| fast | `yield_batch` | 1,000 | None | 0.0365 | 0.0054 | 27,433.3 | 8.56 | 78.79 |
| fast | `yield_batch` | 10,000 | None | 1.1358 | 0.0315 | 8,804.3 | 85.55 | 152.97 |
| fast | `yield_batch` | 100,000 | None | 14.3166 | 0.1113 | 6,984.9 | 855.29 | 954.45 |
| reference | `price_bond` | 1,000 | - | 1.1504 | 0.0137 | 869.2 | 10.24 | 954.45 |
| reference | `price_bond` | 5,000 | - | 5.8160 | 0.0237 | 859.7 | 52.26 | 954.45 |
| reference | `yield_from_price` | 1,000 | - | 10.6552 | 0.0226 | 93.9 | 0.44 | 954.45 |
| reference | `yield_from_price` | 5,000 | - | 53.5671 | 0.1369 | 93.3 | 1.82 | 954.45 |

**Scaling knee:** Peak price_batch median throughput 81243.7 bonds/s observed at N=10000; above N=10k throughput plateaus as Python-level validation/hashing scales O(N) while chunking bounds peak allocation.

## Speedup & Parity vs Decimal Reference

| N | Price Speedup | Yield Speedup | Max Dirty Rel Err | Max Clean Rel Err | Max AI Rel Err | Max Yield Rel Err | Max DV01 Rel Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 76.30x | 292.31x | 8.044e-16 | 8.044e-16 | 7.425e-16 | 1.454e-13 | 7.739e-16 |
| 5,000 | 111.98x | 182.78x | 8.044e-16 | 8.044e-16 | 3.189e-15 | 1.454e-13 | 7.739e-16 |

## Schedule Cache Impact

| Scenario | N | Uncached Median (s) | Cached Cold Fill (s) | Cached Warm (s) | Speedup (Warm vs Uncached) |
|---|---:|---:|---:|---:|---:|
| Unique schedules | 10,000 | 1.5459 | 1.5780 | 0.1126 | 13.73x |
| Overlapping portfolio (1,000 keys) | 100,000 | 15.8774 | - | 1.4909 | 10.65x |

## Time Breakdown at N = 100,000

| Mode | Validation + Terms (%) | Matrix Packing (%) | Vectorized Math (%) | Result Assembly (%) | Total Median (s) |
|---|---:|---:|---:|---:|---:|
| Cold (`use_cache=False`) | 93.5% | 2.3% | 4.2% | 0.1% | 15.7929 |
| Warm (`use_cache=True`) | 20.9% | 27.9% | 50.7% | 0.5% | 1.3394 |

## Top 3 Bottlenecks (`cProfile` at N = 100,000)

### Cold (`use_cache=False`) — Total profiled time: 40.2649s

**Top 3 by self-time (`tottime`):**

| Rank | Function | Location | Calls | Self (s) | Self (%) | Cum (%) |
|---:|---|---|---:|---:|---:|---:|
| 1 | `build_fast_terms` | `yubiprice/fast/engine.py:147` | 100,000 | 3.7854 | 9.40% | 103.65% |
| 2 | `generate_schedule` | `yubiprice/schedule.py:143` | 80,000 | 3.7481 | 9.31% | 60.92% |
| 3 | `weekday` | `Lib/calendar.py:156` | 4,324,850 | 3.3287 | 8.27% | 15.05% |

**Top 3 cumulative sub-calls (excluding top-level `price_batch`):**

| Rank | Function | Location | Calls | Cum (s) | Cum (%) |
|---:|---|---|---:|---:|---:|
| 1 | `_get_or_build_terms` | `yubiprice/batch.py:297` | 100,000 | 42.2128 | 104.84% |
| 2 | `build_fast_terms` | `yubiprice/fast/engine.py:147` | 100,000 | 41.7350 | 103.65% |
| 3 | `generate_schedule` | `yubiprice/schedule.py:143` | 80,000 | 24.5303 | 60.92% |

### Warm (`use_cache=True`) — Total profiled time: 2.0943s

**Top 3 by self-time (`tottime`):**

| Rank | Function | Location | Calls | Self (s) | Self (%) | Cum (%) |
|---:|---|---|---:|---:|---:|---:|
| 1 | `price_fast_matrices` | `yubiprice/fast/engine.py:431` | 2 | 0.6073 | 29.00% | 30.86% |
| 2 | `pack_batch_matrices` | `yubiprice/fast/engine.py:329` | 2 | 0.4104 | 19.59% | 21.57% |
| 3 | `price_batch` | `yubiprice/batch.py:351` | 1 | 0.2202 | 10.52% | 100.00% |

**Top 3 cumulative sub-calls (excluding top-level `price_batch`):**

| Rank | Function | Location | Calls | Cum (s) | Cum (%) |
|---:|---|---|---:|---:|---:|
| 1 | `price_fast_matrices` | `yubiprice/fast/engine.py:431` | 2 | 0.6464 | 30.86% |
| 2 | `_get_or_build_terms` | `yubiprice/batch.py:297` | 100,000 | 0.4758 | 22.72% |
| 3 | `pack_batch_matrices` | `yubiprice/fast/engine.py:329` | 2 | 0.4518 | 21.57% |

## Chunk-Size Sweep at N = 100,000

- **Theoretical unchunked matrix memory** (`M=119` cols): `0.62 GiB` (requires chunking to stay bounded inside 8 GiB hosts/containers).
- **Bit-identical across all chunk sizes (and unchunked check):** `True`
- **Sweet spot:** `chunk_size=1000` (92,310.5 bonds/s, peak traced 15.71 MiB)

| Chunk Size | Elapsed Median (s) | IQR (s) | Throughput (bonds/s) | Peak Traced (MiB) | Peak RSS (MiB) | Bit-Identical |
|---:|---:|---:|---:|---:|---:|---|
| 1000 | 1.0833 | 0.0161 | 92,310.5 | 15.71 | 1008.38 | `True` |
| 5000 | 1.1413 | 0.0214 | 87,623.1 | 49.51 | 1008.38 | `True` |
| 25000 | 1.2103 | 0.0502 | 82,622.3 | 218.46 | 1008.38 | `True` |
| 100000 | 1.5222 | 0.0331 | 65,696.0 | 845.65 | 1008.38 | `True` |

## Before vs After Optimization (Phase 8b vs baseline commit `53cffca`)

| Metric (N = 100,000) | Before (`53cffca`) | After (`60dbca2`) | Speedup / Delta |
|---|---:|---:|---:|
| Warm `price_batch` 100k throughput (bonds/s) | 13,787.5 (7.2530s) | 66,476.5 (1.5043s) | 4.82x |
| Cold `use_cache=False` 100k throughput (bonds/s) | 2,354.6 (42.4704s) | 6,298.3 (15.8774s) | 2.67x |
| Cold breakdown: Validation + Terms share / total (s) | 96.6% (44.7696s) | 93.5% (15.7929s) | 2.83x |
| Warm breakdown: Validation + Terms share / total (s) | 84.6% (9.5272s) | 20.9% (1.3394s) | 7.11x |
