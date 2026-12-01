# Results summary

The tables below report batched synthetic-DNA measurements for versions v0–v4.
`bench/full_scope.py` records long-sequence and public-DNA results in separate output directories.

Machine: NVIDIA GeForce RTX 5060 Laptop GPU (Blackwell, CC 12.0, 26 SMs, 8 GB), CUDA 13.3, MSVC 19.44, Windows.
Full environment: `env_NVIDIA_GeForce_RTX_5060_Laptop_GPU.txt`. Raw data: `bench_raw_*.csv`; medians: `bench_summary_*.csv`.

**Method.** Random DNA pairs from `scripts/gen_seqs.py` with fixed seeds (seq_b = seq_a with 15% substitutions/indels).
Grid: length {128, 256, 512, 1024, 2048} × batch {256, 1024, 4096} pairs. Every configuration is run 5 times after
one untimed warm-up; we report the **median**. `total_ms` includes host↔device transfers (H2D + kernel + D2H, device
allocation excluded); `kernel_ms` does not. GCUPS = cell updates / time, cells = Σ len(a)·len(b).
CPU baseline: single core, same scoring, MSVC `/O2` (CMake Release).

**Correctness.** GPU versions v0–v4 produced exactly the CPU scores (integer, byte-identical output) on all 15
configurations (`correct = 1` in every row), plus the smoke set and a 4096×1000 set.

## Headline (4096 pairs, total time incl. transfers)

| Length | CPU (ms) | v0 | v1 | v2 | v3 | v4 | best speedup |
|---|---|---|---|---|---|---|---|
| 128  | 81.5    | 1.23 | 1.05 | 1.27 | **0.37** | 0.59 | 221× (v3) |
| 256  | 327.6   | 2.90 | 2.51 | 3.93 | 1.18 | **0.97** | 336× (v4) |
| 512  | 1304.2  | 8.54 | 6.98 | 14.33 | 3.30 | **3.18** | 411× (v4) |
| 1024 | 5241.8  | 32.96 | 25.55 | 54.70 | 12.00 | **11.63** | 451× (v4) |
| 2048 | 20799.1 | 154.48 | 117.62 | 229.79 | 44.69 | **44.26** | **470× (v4)** |

Throughput at 4096 × 2048: CPU 0.83 GCUPS → v0 111 → v1 146 → v2 75 → v3 385 → v4 388 GCUPS.
The proposal expected 10–50×; the result is far higher because the baseline is one scalar CPU core.

## What each optimization did (kernel time, 4096 × 2048 unless noted)

**v0 → v1, shared memory: 1.31× faster** (152.5 → 116.1 ms). The three rotating diagonals move from global to
shared memory. The gain grows with batch size (1.15× at 256×512, 1.32× at 4096×1024). Nsight Compute (1024×1024) shows v0 is
bound by the cache hierarchy, not by DRAM: L1 throughput 79%, L2 throughput 64%, DRAM only 0.5% (the ≈13 MB scratch
stays in L2). v1 moves that traffic into shared memory (L2 throughput 64% → 0.7%) and the average wait between two
instructions of a warp falls from 15.0 to 8.5 cycles, even though shared memory lowers occupancy (100% → 58%
theoretical, 7 blocks/SM). The larger gain at 4096×2048 is consistent with v0's ≈100 MB scratch no longer fitting
in L2, but that size was not profiled.

**v1 → v2, constant-memory score table: 0.51× (2× SLOWER)** (116.1 → 227.9 ms). A negative result we keep on
purpose. The constant cache is fast only when all threads of a warp read the same address (broadcast); here each
thread looks up its own (a_i, b_j) entry, so a warp's reads are split into several serialized accesses, replacing a
single compare instruction. The table only buys flexibility (arbitrary substitution matrices), not speed.
Nsight Compute confirms it: instructions per cycle halve (3.13 → 1.48), eligible warps per scheduler drop from 2.42 to
0.46, and 68% of the 18.4 stall cycles per instruction are "short scoreboard" waits on MIO operations, the path
indexed constant loads take when a warp's addresses differ. The instruction count barely changes (1.41 G → 1.44 G),
so the slowdown is waiting, not extra work.

**v1 → v3, warp shuffle and a new mapping: 2.69× faster** (116.1 → 43.1 ms). One warp per pair; lane t owns 4 rows
of a 128-row strip and runs one step behind lane t−1; the value from the row above arrives by `__shfl_up_sync`
(register to register). This removes v1's `__syncthreads()` after every anti-diagonal (≈ n + m block barriers per
pair) and the shared-memory traffic; 4 rows per lane let one shuffle and one load serve 4 cells. v3 scores by
comparison because v2 showed the table is slower. Speedup over v1 grows with work: 1.78× (256×512), 2.05×
(1024×1024), 2.69× (4096×2048). Nsight Compute (1024×1024): v3 executes **half the instructions** of v1
(0.70 G vs 1.41 G; no per-diagonal barrier and loop bookkeeping, one shuffle/load per 4 cells), at a slightly higher
IPC (3.32 vs 3.13) and full theoretical occupancy (no shared memory). Its branch efficiency is 79% (vs 96%) because of
the wavefront ramp-in/ramp-out at each strip edge, which leaves lanes inactive during those steps.
An earlier v3 (1 row per lane, constant table, row buffer in shared
memory) was 2–4× slower than v1 at large sizes; fixing those three points gave the version above.

**v3 → v4, streams: ≈ 1.01× (no meaningful gain), and slower on tiny inputs.** The batch is split into ≤ 4 chunks of
≥ 1024 pairs on 3 streams, issued breadth-first. Overlap does happen: the sum of per-chunk kernel times is 2.3× the
total time at 4096×2048 (100.7 ms vs 44.3 ms), so chunks run concurrently. But transfers are only ~1–3% of v3's total
time (44.7 − 43.1 = 1.5 ms), so hiding them can save at most that much (Amdahl's law): measured gain 1–4% for
lengths ≥ 512 (20% at length 256, a sub-millisecond run where noise is large). At 4096×128 v4 is slower (0.59 vs 0.37 ms) because stream/event overhead dominates sub-millisecond runs.
Smith-Waterman is compute-bound (O(n·m) work on O(n+m) data). Hardware note: the GPU has one copy engine, so H2D and
D2H cannot overlap each other; a first depth-first version of v4 serialized the chunks for exactly that reason.
Nsight Systems (4096×1024, last timed run): the 4 chunk kernels run on 3 streams with up to 3 at once (20.4 ms of
kernel time inside a 10.8 ms span), and all uploads take 0.40 ms (≈4% of the span). The uploads finished before the
first kernel started, so no copy/compute overlap was visible in this trace; v4's small gain over v3 is therefore more
likely due to pinned host memory (v3 copies from pageable memory) and concurrent chunk kernels filling each other's
tail than to hidden transfers. Either way the ceiling is the ≈4% that transfers cost.

## Profiler summary (Nsight Compute, 1024 pairs × 1024, one kernel launch each)

Nsight locks clocks to base frequency, so durations are longer than in the benchmark; compare ratios, not absolutes.
Reports: `results/nsight/ncu_v*.ncu-rep` (open in Nsight Compute) and `ncu_v*.txt` (text export).

| Metric | v0 | v1 | v2 | v3 |
|---|---|---|---|---|
| Duration (ms, base clocks) | 14.40 | 12.08 | 27.69 | 5.74 |
| Executed instructions (G) | 1.52 | 1.41 | 1.44 | 0.70 |
| Instructions per cycle | 2.89 | 3.13 | 1.48 | 3.32 |
| Warp cycles per issued instruction | 15.0 | 8.5 | 18.4 | 8.0 |
| Eligible warps per scheduler | 3.21 | 2.42 | 0.46 | 3.98 |
| L1/TEX throughput (% of peak; incl. shared memory) | 79 | 92 | 42 | 32 |
| L2 throughput (% of peak) | 64 | 0.7 | 0.3 | 6.9 |
| DRAM throughput (% of peak) | 0.5 | 0.4 | 0.4 | 0.5 |
| Occupancy, theoretical / achieved (%) | 100 / 90 | 58 / 55 | 58 / 57 | 100 / 55 |
| Branch efficiency (%) | 96 | 96 | 96 | 79 |

Nsight Systems: `results/nsight/nsys_v4.nsys-rep` (timeline) and `nsys_v4_stats.txt`.

## Stage two: one long pair (`tiled`)

One synthetic pair per length (batch 1), total time incl. transfers. Every GPU score equals the CPU score.
Command: `python bench/full_scope.py --datasets synthetic --lens 1000,10000,100000,1000000 --pairs 1 --cpu-repeat 1 --repeat 1`
(one CPU run; one timed GPU run after a warm-up). Data: `full_scope_NVIDIA_GeForce_RTX_5060_Laptop_GPU/bench_summary_synthetic.csv`.

| Length | Cells | CPU (1 core) | `tiled` total | GCUPS (total) | Speedup |
|---|---|---|---|---|---|
| 1,000 | 9.85 × 10⁵ | 1.23 ms | 0.95 ms | 1.04 | 1.3× |
| 10,000 | 1.00 × 10⁸ | 119.9 ms | 8.77 ms | 11.4 | 13.7× |
| 100,000 | 1.00 × 10¹⁰ | 12.18 s | 183.3 ms | 54.6 | 66.4× |
| 1,000,000 | 1.00 × 10¹² | 1,246 s (20.8 min) | 20.57 s | 48.6 | 60.6× |

- **The 1,000,000-base target of the proposal is met:** about 10¹² cells in 20.6 s instead of 20.8 min, with
  ≈ 16 MB of tile-boundary workspace (the full matrix would need 4 TB).
- An earlier run with 5 timed GPU repeats at 1,000–100,000 bases gave medians within 2% of these values
  (100,000: 185.9 ms vs 183.3 ms).
- Throughput grows with length because the tile wavefront exposes at most min(rows, cols) tiles at once:
  4 tiles at 1,000 bases (26 SMs on this GPU), hundreds at 100,000.
- 48–55 GCUPS is well below batched v3 (385 GCUPS). Likely causes, **not profiled**: a `__syncthreads()` per cell
  diagonal inside each tile (the v0/v1 pattern, 111–146 GCUPS batched), half-empty diagonals at each tile's
  ramp-in/out, and one kernel launch per tile wave (about 7,800 launches at 1,000,000). Applying v3's warp-shuffle
  mapping inside a tile is the obvious next step.
- Public-DNA windows and batch 4 are supported by `bench/full_scope.py` but were not measured for this report.

## Scaling observations
- Small batches underuse the GPU: at 256 pairs v3 has only 256 warps (≈ 10 per SM), so 256×2048 reaches
  228 GCUPS vs 385 GCUPS at 4096×2048.
- Short sequences are dominated by fixed overheads (launch, transfer latency): at length 128 every version stays below
  ~70 GCUPS except v3/v4 with 4096 pairs.

## Figures (`results/plots/`, PNG for slides, PDF for LaTeX)
| File | Use |
|---|---|
| `fig_speedup_vs_len` | required speedup plot across input sizes (4096 pairs) |
| `fig_versions_gcups` | required before/after comparison: GCUPS incl. transfers of v0–v4 at 4096 × 2048 |
| `fig_runtime_vs_len` | runtime vs length, log-log |
| `fig_speedup_vs_batch` | effect of batch size at length 2048 |

## Implementation characteristics
- GPU timings measure scoring. `--traceback` recovers alignments on the CPU outside score timing.
- `tiled` processes long pairs using rolling tile boundaries (measured up to 1,000,000 bases, see above). v1/v2 are limited by shared memory to ≈ 8,400 letters on this GPU.
- `bench/full_scope.py` evaluates synthetic pairs and unmodified public RefSeq windows at lengths 1,000–1,000,000
  (synthetic batch 1 measured; public windows not measured).
- Linear gap penalty only.
- All numbers from one laptop GPU; the laptop's power/thermal state can shift absolute timings by a few percent.
