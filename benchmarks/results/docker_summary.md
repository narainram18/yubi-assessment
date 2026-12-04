# yubiprice Benchmark Report (docker, mode=full_capped_100000)

## Environment & Dataset

- **Timestamp (UTC):** 2026-12-04T04:44:46.127153+00:00
- **Git commit:** `unknown`
- **Host / Container:** `in_docker=True`, `OS=Linux-6.6.114.1-microsoft-standard-WSL2-x86_64-with-glibc2.36`, `CPU=11th Gen Intel(R) Core(TM) i5-11320H @ 3.20GHz` (4 cores), `RAM=7.76 GiB`
- **Runtime:** Python `3.12.13`, NumPy `2.5.5`
- **Dataset:** `seed=20261204`, `pool_usable=2000/2000`, `unique_cold_n=10000`, `repeats=5` (+ warm-up)
- **Warm-up policy:** 1 dedicated warm-up sweep before each scalar/cache/chunk benchmark; cache pre-primed before steady-state throughput & time-breakdown repeats.

## Scalar Latency (per bond, median / IQR across sweeps)

| Operation | Ref p50 (ms) | Ref p95 (ms) | Ref p99 (ms) | Fast p50 (ms) | Fast p95 (ms) | Fast p99 (ms) | Speedup (p50) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `price_from_yield` | 0.5246 (0.0414) | 1.2914 | 1.4987 | 0.5491 (0.0891) | 1.2106 | 1.5960 | 0.96x |
| `yield_from_price` | 1.9463 (0.0680) | 5.7129 | 6.5235 | 1.4553 (0.0721) | 3.5707 | 4.3297 | 1.34x |
| `full_risk` | 0.5462 (0.0456) | 1.3115 | 1.6308 | 0.5491 (0.0891) | 1.2106 | 1.5960 | 0.99x |

## Batch Throughput & Scaling Curve

| Engine | Operation | N | Chunk Size | Elapsed Median (s) | IQR (s) | Throughput (bonds/s) | Peak Traced (MiB) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fast | `price_batch` | 1,000 | None | 0.0488 | 0.0157 | 20,511.3 | 8.45 | 77.21 |
| fast | `price_batch` | 10,000 | None | 0.4345 | 0.0120 | 23,014.8 | 84.40 | 146.82 |
| fast | `price_batch` | 100,000 | None | 4.8374 | 0.0964 | 20,672.3 | 843.82 | 933.25 |
| fast | `yield_batch` | 1,000 | None | 0.0562 | 0.0175 | 17,791.1 | 8.55 | 77.21 |
| fast | `yield_batch` | 10,000 | None | 1.0357 | 0.0577 | 9,655.0 | 85.37 | 148.84 |
| fast | `yield_batch` | 100,000 | None | 20.0237 | 0.4365 | 4,994.1 | 853.45 | 949.22 |
| reference | `price_bond` | 1,000 | - | 1.0629 | 0.0259 | 940.8 | 10.24 | 949.22 |
| reference | `price_bond` | 5,000 | - | 5.2294 | 0.0323 | 956.1 | 52.26 | 949.22 |
| reference | `yield_from_price` | 1,000 | - | 8.4491 | 0.0859 | 118.4 | 0.44 | 949.22 |
| reference | `yield_from_price` | 5,000 | - | 42.3475 | 0.0476 | 118.1 | 1.82 | 949.22 |

**Scaling knee:** Peak price_batch median throughput 23014.8 bonds/s observed at N=10000; above N=10k throughput plateaus as Python-level validation/hashing scales O(N) while chunking bounds peak allocation.

## Speedup & Parity vs Decimal Reference

| N | Price Speedup | Yield Speedup | Max Dirty Rel Err | Max Clean Rel Err | Max AI Rel Err | Max Yield Rel Err | Max DV01 Rel Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 21.80x | 150.32x | 8.044e-16 | 8.044e-16 | 7.425e-16 | 1.477e-13 | 6.015e-16 |
| 5,000 | 28.22x | 117.47x | 8.044e-16 | 8.044e-16 | 3.189e-15 | 1.477e-13 | 6.528e-16 |

## Schedule Cache Impact

| Scenario | N | Uncached Median (s) | Cached Cold Fill (s) | Cached Warm (s) | Speedup (Warm vs Uncached) |
|---|---:|---:|---:|---:|---:|
| Unique schedules | 10,000 | 2.2193 | 2.4119 | 0.4013 | 5.53x |
| Overlapping portfolio (200 keys) | 100,000 | 22.6413 | - | 4.5479 | 4.98x |

## Time Breakdown at N = 100,000

| Mode | Validation + Terms (%) | Matrix Packing (%) | Vectorized Math (%) | Result Assembly (%) | Total Median (s) |
|---|---:|---:|---:|---:|---:|
| Cold (`use_cache=False`) | 94.8% | 1.9% | 3.3% | 0.1% | 22.4425 |
| Warm (`use_cache=True`) | 68.1% | 10.8% | 20.3% | 0.1% | 4.7286 |

## Top 3 Bottlenecks (`cProfile` at N = 100,000)

### Cold (`use_cache=False`) — Total profiled time: 54.5379s

**Top 3 by self-time (`tottime`):**

| Rank | Function | Location | Calls | Self (s) | Self (%) | Cum (%) |
|---:|---|---|---:|---:|---:|---:|
| 1 | `generate_schedule` | `yubiprice/schedule.py:143` | 120,000 | 4.7532 | 8.72% | 68.31% |
| 2 | `build_fast_terms` | `yubiprice/fast/engine.py:142` | 100,000 | 4.1576 | 7.62% | 97.69% |
| 3 | `weekday` | `/usr/local/lib/python3.12/calendar.py:156` | 4,689,250 | 3.8280 | 7.02% | 12.87% |

**Top 3 cumulative sub-calls (excluding top-level `price_batch`):**

| Rank | Function | Location | Calls | Cum (s) | Cum (%) |
|---:|---|---|---:|---:|---:|
| 1 | `_get_or_build_terms` | `yubiprice/batch.py:214` | 100,000 | 53.6175 | 98.31% |
| 2 | `build_fast_terms` | `yubiprice/fast/engine.py:142` | 100,000 | 53.2779 | 97.69% |
| 3 | `generate_schedule` | `yubiprice/schedule.py:143` | 120,000 | 37.2553 | 68.31% |

### Warm (`use_cache=True`) — Total profiled time: 7.9739s

**Top 3 by self-time (`tottime`):**

| Rank | Function | Location | Calls | Self (s) | Self (%) | Cum (%) |
|---:|---|---|---:|---:|---:|---:|
| 1 | `price_fast_matrices` | `yubiprice/fast/engine.py:416` | 2 | 0.8386 | 10.52% | 11.05% |
| 2 | `iterencode` | `/usr/local/lib/python3.12/json/encoder.py:205` | 100,000 | 0.6776 | 8.50% | 8.50% |
| 3 | `pack_batch_matrices` | `yubiprice/fast/engine.py:314` | 2 | 0.4525 | 5.68% | 6.24% |

**Top 3 cumulative sub-calls (excluding top-level `price_batch`):**

| Rank | Function | Location | Calls | Cum (s) | Cum (%) |
|---:|---|---|---:|---:|---:|
| 1 | `validate_term_sheet` | `yubiprice/instruments.py:283` | 100,000 | 3.8948 | 48.84% |
| 2 | `validate_with_registry` | `yubiprice/instruments.py:229` | 100,000 | 3.7917 | 47.55% |
| 3 | `generate_schedule` | `yubiprice/schedule.py:143` | 20,000 | 2.9421 | 36.90% |

## Chunk-Size Sweep at N = 100,000

- **Theoretical unchunked matrix memory** (`M=119` cols): `0.62 GiB` (requires chunking to stay bounded inside 8 GiB hosts/containers).
- **Bit-identical across all chunk sizes (and unchunked check):** `True`
- **Sweet spot:** `chunk_size=5000` (26,042.3 bonds/s, peak traced 47.68 MiB)

| Chunk Size | Elapsed Median (s) | IQR (s) | Throughput (bonds/s) | Peak Traced (MiB) | Peak RSS (MiB) | Bit-Identical |
|---:|---:|---:|---:|---:|---:|---|
| 5000 | 3.8399 | 0.0174 | 26,042.3 | 47.68 | 1022.68 | `True` |
| 25000 | 4.0437 | 0.1507 | 24,729.9 | 216.63 | 1022.68 | `True` |
| 50000 | 4.7424 | 0.1531 | 21,086.4 | 427.82 | 1022.68 | `True` |
