# How the course content shaped this project

What we applied from CPE 393, which problems we hit, how lectures explained and fixed them, and what we conclude.
Numbers are from `RESULTS.md` (RTX 5060 Laptop, medians of 5 runs) and the Nsight reports in `results/nsight/`.

## 1. Map: lecture → where it appears in the project

| Week / lecture | Concept from the course | Where we used it | Evidence |
|---|---|---|---|
| W1 Accelerated computing | Amdahl's law: speedup < 1/(1−p) | Explains why streams (v4) gain ≤ ~4%: transfers are only ~2–4% of runtime | v4 vs v3: 1.01–1.04× |
| W2 Heterogeneous computing | Host/device split, `cudaMalloc`/`cudaMemcpy`, kernel launch | Every version: CPU packs pairs, copies once, GPU scores, CPU reads scores; traceback stays on CPU | `gpu_common.cu`, `main_gpu.cu` |
| W4 GPU computing | Warps, SIMT, zero-cost warp switching, latency hiding needs many warps; branch divergence | v3 maps one warp to one pair; small batches (256 pairs ≈ 10 warps/SM) cannot hide latency; v3's wavefront edges diverge | 228 GCUPS at 256 pairs vs 385 at 4096; branch efficiency 79% (v3) vs 96% |
| W5 Memory hierarchy | Registers ≫ shared ≫ L2 ≫ HBM; shared memory as programmer-managed cache; shared memory limits occupancy; dynamic shared memory + `cudaFuncSetAttribute` opt-in; constant memory broadcasts only for uniform addresses | v1 (diagonals in shared memory), v1 opt-in above 48 KB, v2 (constant table), v3 (values in registers) | v1 1.31× over v0; v1 occupancy 100→58% (7 blocks/SM); v2 0.51× |
| W6 Convolution/stencil | Constant memory is ideal for a filter mask because a warp reads the same coefficient together; neighbour-dependency patterns; boundary/halo handling | v2 reused the "table in constant memory" idea; boundary row 0 / column 0 handled by `i > 1`, `j > 1` checks (like zero padding) | v2 failed precisely because our lookups are not uniform (see §2) |
| W7 Reduction & scan | Reduction tree, warp-level reduction, control divergence; scan has a sequential dependency resolved by a parallel pattern | Best score = max-reduction: `atomicMax` (v0–v2) → `__shfl_down_sync` warp reduction (v3); the wavefront is the "dependency → parallel schedule" idea | `gpu_v3.cu` final reduction |
| W8 Streams & concurrency | Streams, pinned memory, events for timing, depth-first vs breadth-first issue (head-of-line blocking), segment-size trade-off, `asyncEngineCount` | v4 pipeline; all timing with `cudaEvent`; first v4 used depth-first + tiny chunks and was up to 8× slower; fixed with breadth-first + ≥1024-pair chunks | Nsight Systems: up to 3 kernels concurrent (20.4 ms of kernels in 10.8 ms) |
| W9 Performance | Identify the bottleneck first; shuffles (1–2 cycles) replace shared memory/`__syncthreads`; thread coarsening; bank conflicts; coalescing | v3: shuffle instead of barrier per diagonal; 4 rows per lane = coarsening; consecutive threads use consecutive words (no bank conflicts, coalesced loads) | v3 2.69× over v1; executes half the instructions (0.70 G vs 1.41 G) |
| W10 Profiling | Correctness before performance; nsys for timeline/concurrency, ncu for why; Warp State stall reasons; `-lineinfo` | `verify.py` before every optimization; ncu on v0–v3, nsys on v4; built with `-lineinfo` | Short-scoreboard stalls explain v2; nsys corrected our v4 hypothesis |
| FlashAttention | Never materialize the quadratic N×N matrix in HBM; stream tiles through on-chip memory with a small running state | Same idea for the n×m DP matrix: keep 3 diagonals (v0–v2) or a register strip + one row (v3) instead of n×m; stage-two `tiled` passes a boundary row/column between 256×256 tiles like FlashAttention passes running max/sum | Memory per pair O(n), not O(n·m): 4096 × 2048² ints would be 68 GB; one 10⁶ × 10⁶ pair in 20.6 s with ≈ 16 MB of boundaries instead of a 4 TB matrix |

## 2. Problems we hit, what the course says, how we solved them

**P1. Every cell depends on three neighbours, so the DP looks sequential.**
Cells on one anti-diagonal (i + j = k) are independent, so a block sweeps diagonals and its threads split each one,
with `__syncthreads()` between diagonals (W5/W7: barrier after producing data, before consuming it). This is the core
parallelization in v0–v2 and the wavefront inside a warp in v3.

**P2. The full matrix does not fit in memory.**
4096 pairs × 2048 × 2048 × 4 B ≈ 68 GB, and one 1M × 1M pair is impossible. Cell (i, j) only needs diagonals k−1 and
k−2, so three rotating buffers suffice (W5 locality; FlashAttention's "do not materialize the N×N matrix").
For one very long pair, `tiled` splits the matrix into 256×256 tiles and keeps only the tile edges (≈ 16 MB at
1,000,000 bases); it aligned a 10⁶ × 10⁶ pair in 20.6 s, 61× faster than the CPU, with the same score.

**P3. v0 waits on the cache hierarchy.**
Nsight: L1 throughput 79%, L2 64%, DRAM only 0.5%, 15 cycles between instructions per warp. W5: move the working set
on-chip. v1 puts the diagonals in shared memory: L2 traffic 64% → 0.7%, 8.5 cycles per instruction, **1.31× faster**.
Trade-off W5 warned about: shared memory cut theoretical occupancy from 100% to 58% (7 blocks/SM), and the gain was
still positive.

**P4. Constant memory made the kernel 2× slower (v2).**
We copied the W6 pattern (filter in constant memory). W5 (slides 20–21) states the condition we missed: constant
memory broadcasts only when all threads of a warp read the same address; different addresses are serialized. In a
convolution every thread reads the same mask entry; in Smith–Waterman each thread looks up its own (a_i, b_j) pair.
Nsight confirms: IPC 3.13 → 1.48, 68% of stall cycles are short-scoreboard (MIO) waits, same instruction count.
**Fix:** keep the comparison `a == b` in v3. **Lesson:** a technique is tied to an access pattern, not to a data type.

**P5. Block-wide barriers dominate (v1).**
v1 needs one `__syncthreads()` per anti-diagonal (≈ n + m per pair) and short diagonals at the start/end leave threads
idle. W9: warp shuffles move data between registers in 1–2 cycles and need no `__syncthreads()` inside a warp; thread
coarsening amortizes per-step overhead. v3: one warp per pair, values passed down with `__shfl_up_sync`, 4 rows per
lane. Result: half the instructions, **2.69× faster than v1**.
**First attempt failed:** v3 with 1 row per lane, the constant table and a shared-memory row buffer was 2–4× *slower*
than v1. Causes, all from lectures: the constant-table penalty (P4), too little work per shuffle (W9 coarsening), and
shared memory capping warps per SM at long lengths (W5 occupancy). Removing all three gave the final v3.

**P6. Small batches leave the GPU idle.**
W4/W9: latency hiding needs enough eligible warps. With 256 pairs v3 has only 256 warps (~10 per SM); throughput rises
from 228 to 385 GCUPS when the batch grows to 4096 pairs.

**P7. Streams did not help at first, then only a little.**
First v4 (depth-first issue, 8 chunks of 32–512 pairs) was 1.2–8× slower than v3. W8 explains both causes:
head-of-line blocking with depth-first issue (our GPU has one copy engine, `asyncEngineCount = 1`) and the segment-size
trade-off (tiny chunks under-fill the GPU). Breadth-first issue and ≥1024-pair chunks fixed it: v4 ≈ v3 + 1–4%.
W1 Amdahl's law sets the ceiling: transfers are only ~2–4% of the runtime, so hiding them cannot gain more.
Nsight Systems then **corrected our own explanation**: uploads (0.40 ms) finished before the first kernel, so the
gain comes from concurrent chunk kernels and pinned memory, not from hidden copies (W10: measure, do not guess).

**P8. Measuring fairly.**
W8/W10: time with `cudaEvent`, not host timers; report both kernel-only and transfer-inclusive time; one untimed
warm-up; 5 repeats, median. v4's per-chunk kernel times overlap, so their sum overstates kernel time; the before/after
chart therefore uses total time for every version.

**P9. Correctness first.**
W10: "a fast wrong answer is useless". Scores are integers, so every GPU version must match the CPU byte-for-byte; we
ran `verify.py` before every merge and the benchmark checks every configuration (75/75 GPU configurations correct;
90 summary rows when the CPU is included).

## 3. What we conclude

1. **Find the real bottleneck before optimizing (W9/W10).** Smith–Waterman here is not DRAM-bound (0.5% of DRAM
   bandwidth); it is bound by latency and synchronization. Memory-hierarchy work gave 1.3×; removing barriers and
   instructions gave 2.7×.
2. **Every optimization is a hypothesis.** Two textbook techniques (constant memory, streams) did not help as
   expected, and the lectures already stated the conditions they need (uniform access; transfer-dominated work).
3. **The profiler is the referee.** Nsight confirmed v1 and v2 explanations and overturned our first v4 explanation.
4. **GPUs need enough independent work.** Speedup grows with batch size and sequence length.
5. **Same idea as FlashAttention:** restructure a quadratic computation so the big matrix never exists in memory.
6. **Result:** up to **470×** over one CPU core (4096 pairs × 2048) with exactly the CPU's scores.
