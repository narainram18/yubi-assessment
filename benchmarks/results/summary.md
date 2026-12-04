# yubiprice Benchmark Report (native, mode=full)

## Environment & Dataset

- **Timestamp (UTC):** 2026-12-04T05:08:42.418238+00:00
- **Git commit:** `53cffca`
- **Host / Container:** `in_docker=False`, `OS=Windows-11-10.0.26300-SP0`, `CPU=11th Gen Intel(R) Core(TM) i5-11320H @ 3.20GHz` (8 cores), `RAM=15.79 GiB`
- **Runtime:** Python `3.12.13`, NumPy `2.5.5`
- **Dataset:** `seed=20261204`, `pool_usable=2000/2000`, `unique_cold_n=10000`, `repeats=5` (+ warm-up)
- **Warm-up policy:** 1 dedicated warm-up sweep before each scalar/cache/chunk benchmark; cache pre-primed before steady-state throughput & time-breakdown repeats.

## Scalar Latency (per bond, median / IQR across sweeps)

| Operation | Ref p50 (ms) | Ref p95 (ms) | Ref p99 (ms) | Fast p50 (ms) | Fast p95 (ms) | Fast p99 (ms) | Speedup (p50) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `price_from_yield` | 0.6607 (0.0451) | 1.5670 | 2.0355 | 0.7181 (0.0020) | 1.7640 | 2.2714 | 0.92x |
| `yield_from_price` | 2.3208 (0.0796) | 5.9634 | 6.6462 | 1.7471 (0.1542) | 3.8923 | 4.4629 | 1.33x |
| `full_risk` | 0.6608 (0.0361) | 1.4900 | 1.8870 | 0.7181 (0.0020) | 1.7640 | 2.2714 | 0.92x |

## Batch Throughput & Scaling Curve

| Engine | Operation | N | Chunk Size | Elapsed Median (s) | IQR (s) | Throughput (bonds/s) | Peak Traced (MiB) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fast | `price_batch` | 1,000 | None | 0.0756 | 0.0036 | 13,230.2 | 8.45 | 0.00 |
| fast | `price_batch` | 10,000 | None | 0.6832 | 0.0162 | 14,637.5 | 84.40 | 0.00 |
| fast | `price_batch` | 100,000 | None | 7.2530 | 0.0289 | 13,787.5 | 843.82 | 0.00 |
| fast | `price_batch` | 1,000,000 | 50000 | 73.0578 | 0.1731 | 13,687.8 | 476.74 | 0.00 |
| fast | `yield_batch` | 1,000 | None | 0.1065 | 0.0048 | 9,389.7 | 8.55 | 0.00 |
| fast | `yield_batch` | 10,000 | None | 1.5990 | 0.0175 | 6,253.8 | 85.37 | 0.00 |
| fast | `yield_batch` | 100,000 | None | 21.3221 | 2.4396 | 4,690.0 | 853.45 | 0.00 |
| fast | `yield_batch` | 1,000,000 | 50000 | 179.8990 | 0.8383 | 5,558.7 | 435.78 | 0.00 |
| reference | `price_bond` | 1,000 | - | 1.3985 | 0.0129 | 715.1 | 10.24 | 0.00 |
| reference | `price_bond` | 5,000 | - | 7.2437 | 1.2496 | 690.3 | 52.26 | 0.00 |
| reference | `yield_from_price` | 1,000 | - | 11.1299 | 0.1598 | 89.8 | 0.44 | 0.00 |
| reference | `yield_from_price` | 5,000 | - | 61.0674 | 0.6536 | 81.9 | 1.82 | 0.00 |

**Scaling knee:** Peak price_batch median throughput 14637.5 bonds/s observed at N=10000; above N=10k throughput plateaus as Python-level validation/hashing scales O(N) while chunking bounds peak allocation.

## Speedup & Parity vs Decimal Reference

| N | Price Speedup | Yield Speedup | Max Dirty Rel Err | Max Clean Rel Err | Max AI Rel Err | Max Yield Rel Err | Max DV01 Rel Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 18.50x | 104.51x | 8.044e-16 | 8.044e-16 | 7.425e-16 | 1.454e-13 | 7.739e-16 |
| 5,000 | 17.14x | 84.89x | 8.044e-16 | 8.044e-16 | 3.189e-15 | 1.454e-13 | 7.739e-16 |

## Schedule Cache Impact

| Scenario | N | Uncached Median (s) | Cached Cold Fill (s) | Cached Warm (s) | Speedup (Warm vs Uncached) |
|---|---:|---:|---:|---:|---:|
| Unique schedules | 10,000 | 4.2378 | 4.7913 | 0.8190 | 5.17x |
| Overlapping portfolio (1,000 keys) | 100,000 | 42.4704 | - | 8.7222 | 4.87x |

## Time Breakdown at N = 100,000

| Mode | Validation + Terms (%) | Matrix Packing (%) | Vectorized Math (%) | Result Assembly (%) | Total Median (s) |
|---|---:|---:|---:|---:|---:|
| Cold (`use_cache=False`) | 96.6% | 1.0% | 2.3% | 0.1% | 44.7696 |
| Warm (`use_cache=True`) | 84.6% | 4.7% | 10.5% | 0.1% | 9.5272 |

## Top 3 Bottlenecks (`cProfile` at N = 100,000)

### Cold (`use_cache=False`) — Total profiled time: 78.5522s

**Top 3 by self-time (`tottime`):**

| Rank | Function | Location | Calls | Self (s) | Self (%) | Cum (%) |
|---:|---|---|---:|---:|---:|---:|
| 1 | `<built-in method nt._getfinalpathname>` | `~:0` | 240,000 | 15.8518 | 20.18% | 20.18% |
| 2 | `generate_schedule` | `yubiprice/schedule.py:143` | 120,000 | 5.1683 | 6.58% | 75.11% |
| 3 | `build_fast_terms` | `yubiprice/fast/engine.py:142` | 100,000 | 4.5757 | 5.83% | 91.62% |

**Top 3 cumulative sub-calls (excluding top-level `price_batch`):**

| Rank | Function | Location | Calls | Cum (s) | Cum (%) |
|---:|---|---|---:|---:|---:|
| 1 | `_get_or_build_terms` | `yubiprice/batch.py:214` | 100,000 | 72.3750 | 92.14% |
| 2 | `build_fast_terms` | `yubiprice/fast/engine.py:142` | 100,000 | 71.9659 | 91.62% |
| 3 | `generate_schedule` | `yubiprice/schedule.py:143` | 120,000 | 59.0016 | 75.11% |

### Warm (`use_cache=True`) — Total profiled time: 15.7420s

**Top 3 by self-time (`tottime`):**

| Rank | Function | Location | Calls | Self (s) | Self (%) | Cum (%) |
|---:|---|---|---:|---:|---:|---:|
| 1 | `<built-in method nt._getfinalpathname>` | `~:0` | 40,000 | 3.6318 | 23.07% | 23.07% |
| 2 | `price_fast_matrices` | `yubiprice/fast/engine.py:416` | 2 | 0.9574 | 6.08% | 6.40% |
| 3 | `<built-in method nt.stat>` | `~:0` | 20,000 | 0.8504 | 5.40% | 8.68% |

**Top 3 cumulative sub-calls (excluding top-level `price_batch`):**

| Rank | Function | Location | Calls | Cum (s) | Cum (%) |
|---:|---|---|---:|---:|---:|
| 1 | `validate_term_sheet` | `yubiprice/instruments.py:283` | 100,000 | 9.8161 | 62.36% |
| 2 | `validate_with_registry` | `yubiprice/instruments.py:229` | 100,000 | 9.7009 | 61.62% |
| 3 | `generate_schedule` | `yubiprice/schedule.py:143` | 20,000 | 8.5202 | 54.12% |

## Chunk-Size Sweep at N = 1,000,000

- **Theoretical unchunked matrix memory** (`M=119` cols): `6.21 GiB` (requires chunking to stay bounded inside 8 GiB hosts/containers).
- **Bit-identical across all chunk sizes (and unchunked check):** `True`
- **Sweet spot:** `chunk_size=5000` (13,889.7 bonds/s, peak traced 96.60 MiB)

| Chunk Size | Elapsed Median (s) | IQR (s) | Throughput (bonds/s) | Peak Traced (MiB) | Peak RSS (MiB) | Bit-Identical |
|---:|---:|---:|---:|---:|---:|---|
| 1000 | 83.1222 | 3.5576 | 12,030.5 | 62.82 | 0.00 | `True` |
| 5000 | 71.9955 | 0.3343 | 13,889.7 | 96.60 | 0.00 | `True` |
| 25000 | 75.1543 | 0.6378 | 13,306.0 | 265.55 | 0.00 | `True` |
| 100000 | 74.9533 | 1.3232 | 13,341.6 | 898.86 | 0.00 | `True` |
