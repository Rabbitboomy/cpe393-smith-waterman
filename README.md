# GPU Acceleration of Smith-Waterman Sequence Alignment

CPE 393 GPU Programming final project — team **WaWaWeeWa**

| Member | ID | Contribution |
|---|---|---|
| Hein Min Thu | 66070503460 | Tiled CUDA alignment for long sequences, CPU traceback, public DNA preparation and benchmark workflow, stream scheduling and overlap analysis; baseline and CUDA design report sections and slides |
| Titiwut Phokaeo | 66070503428 | Repository setup, shared interface, CPU reference, all CUDA kernels v0–v4, benchmark and plotting scripts, measurements and profiling |
| Puwanut Theeranuluk | 66070503477 | Report: introduction, setup, results, conclusion and assembly (Overleaf); results slides |

Batched results: [`results/RESULTS.md`](results/RESULTS.md) — up to **470× faster** than one CPU core (4096 pairs × 2048 bases), with identical CPU and GPU scores across the measured v0–v4 configurations.

Long single pair: `tiled` aligns two **1,000,000-base** sequences (≈ 10¹² cells) in **20.6 s** vs 20.8 min on one CPU core (**61×**), same score as the CPU.

The implementation supports batched short-pair scoring, tiled long-pair scoring, CPU alignment recovery,
and reproducible evaluation with synthetic and public DNA sequences.

## Goal

Compute the best Smith-Waterman local-alignment score for DNA sequence pairs on the GPU, producing
exactly the same integer scores as a single-core CPU reference, and measure the speedup.
Scoring: match **+2**, mismatch **−1**, linear gap **−2**.

## Versions

| Version | What changes | File |
|---|---|---|
| `cpu` | single-core reference, one row of the matrix at a time | `src/cpu/cpu_sw.cpp` |
| `v0` | one block per pair, anti-diagonal wavefront, 3 diagonal buffers in **global** memory | `src/gpu/gpu_v0.cu` |
| `v1` | v0 with the diagonal buffers in **shared memory** | `src/gpu/gpu_v1.cu` |
| `v2` | v1 with the substitution score from a table in **constant memory** | `src/gpu/gpu_v2.cu` |
| `v3` | new mapping: one **warp** per pair, 4 rows per lane in 128-row strips, neighbour values passed by **warp shuffle**, no block barriers; scores by comparison (v2's table was slower) | `src/gpu/gpu_v3.cu` |
| `v4` | v3 kernel; batches of >= 2048 pairs split into <= 4 chunks on 3 **streams** (pinned memory, asynchronous transfers) | `src/gpu/gpu_v4.cu` |
| `tiled` | stage two: one block per 256×256 tile, tile wavefronts ordered by kernel launches, two rolling boundary frontiers | `src/gpu/gpu_tiled.cu` |
| `streamed` | v4 with each chunk's upload immediately followed by its kernel; all downloads issued last | `src/gpu/gpu_v4.cu` |

v0→v1→v2 each change one thing, so they form clean before/after pairs. v2's change made the kernel slower, so v3 builds on v1's
scoring and changes the thread mapping instead; v4 adds streams on top of v3.
GPU kernels compute scores. Optional `--traceback ALIGNMENTS.tsv` recovers exact alignments on the CPU
after score timing. The `tiled` path processes long pairs using rolling tile boundaries.

## Repository layout

```
include/sw_common.h   shared contract: scoring, I/O formats, CLI, timing CSV
src/cpu/              CPU reference sw_cpu + linear-space alignment recovery
src/gpu/              GPU driver sw_gpu, versions v0..v4, tiled and streamed
tools/devinfo.cu      prints GPU / driver / CUDA versions for the report
scripts/              gen_seqs.py (inputs), verify.py (correctness)
bench/                benchmark + plotting scripts
data/                 smoke input + golden outputs (large inputs are regenerated, not committed)
results/              benchmark CSVs, plots, Nsight reports
report/               IEEE report (Overleaf mirror / PDF)
tests/                independent score/traceback, tile-boundary and evaluation tests
```

## Requirements

- NVIDIA GPU + driver, **CUDA Toolkit ≥ 12.8** (needed for RTX 50xx / sm_120; older toolkits build for T4/L4/RTX 30–40 only)
- CMake ≥ 3.24 and a C++17 compiler (Windows: Visual Studio 2022 "Desktop development with C++"; Linux: g++)
- Python ≥ 3.8 (standard library only for the core scripts)

The default build targets sm_75 (T4), sm_86 (RTX 30xx), sm_89 (L4 / RTX 40xx) and sm_120 (RTX 50xx), so one
binary runs on every GPU the team uses. Override with `-DSW_CUDA_ARCHS=native` (CMake) if needed.

## Build

**Windows** — open **x64 Native Tools Command Prompt for VS 2022** (from the Start menu; it puts the
64-bit MSVC compiler on PATH), then:
```bat
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
build\bin\devinfo.exe
```
Needs Visual Studio 2022 or VS Build Tools 2022 with "Desktop development with C++", CUDA ≥ 12.8, CMake and Ninja
(`winget install Kitware.CMake Ninja-build.Ninja`). Ninja avoids depending on CUDA's Visual Studio integration.

**Linux:**
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
# or simply: make
./build/bin/devinfo
```

**Google Colab** (Runtime → Change runtime type → T4/L4 GPU):
```bash
!nvidia-smi && nvcc --version
!git clone https://github.com/Rabbitboomy/cpe393-smith-waterman sw-cuda
%cd sw-cuda
!make && make smoke
```

## Run

Every binary takes the same arguments:
```bash
./build/bin/sw_cpu --in data/smoke.txt --out cpu_scores.txt --repeat 5 --header
./build/bin/sw_gpu --in data/smoke.txt --out gpu_scores.txt --repeat 5 --version v2 --header
./build/bin/sw_gpu --in data/smoke.txt --out gpu_scores.txt --repeat 1 --version tiled --traceback alignments.tsv
```

- **Input** (`--in`): one pair per line, tab-separated `pair_id<TAB>seq_a<TAB>seq_b`; alphabet ACGTN; `#` lines ignored.
- **Output** (`--out`): one line per pair, input order, `pair_id<TAB>score`.
- **Traceback** (`--traceback`, optional on either binary): TSV with `pair_id,score,a_start,a_end,b_start,b_end,aligned_a,aligned_b`.
  Coordinates are zero-based and half-open. The CPU finds local endpoints, then uses Hirschberg recovery with linear
  working memory. Alignment recovery is excluded from the score timing CSV.
- **Timing** (stderr, CSV, one line per run): `version,n_pairs,seq_len,repeat_idx,kernel_ms,total_ms`.
  `kernel_ms` excludes host↔device transfers; `total_ms` = H2D + kernel + D2H (device allocation excluded).
  For v4 and `streamed`, `kernel_ms` is the sum of per-chunk kernel times, which can overlap; `total_ms` measures the whole pipeline.
  `sw_gpu` does one untimed warm-up run before the timed repeats.

## Verify correctness

Scores are integers, so GPU output must equal the CPU reference exactly (no tolerance).
```bash
python scripts/verify.py --in data/smoke.txt --golden data/smoke.golden.txt     # all versions
python scripts/verify.py --in data/generated/big.txt                             # runs sw_cpu as reference
python -m unittest discover -s tests -v                                        # host checks; GPU checks run if built
```

## Generate inputs

```bash
python scripts/gen_seqs.py --pairs 64 --len 256 --seed 1 --out data/smoke.txt   # the committed smoke set
```
`data/smoke.golden.txt` was produced by `sw_cpu` from that file. The benchmark grid is generated by `bench/bench.py` (seeds below). The recorded benchmarks use synthetic DNA sequences only.

For a CPU-only CMake build on machines without CUDA: `cmake -B build -DSW_BUILD_CUDA=OFF`, then `cmake --build build --config Release`.

## Reproduce the benchmarks

```bash
python bench/bench.py                                   # grid: length {128..2048} x batch {256,1024,4096}, 5 repeats
pip install matplotlib
python bench/plots.py results/bench_summary_<GPU>.csv   # figures -> results/plots/
```
`bench.py` regenerates every input with a fixed seed (`seed = 1000000 + pairs*10000 + length`, see the file names in
`data/generated/`), runs `sw_cpu` and every GPU version on identical inputs, checks every GPU output against the CPU
output (exact match), and writes `results/bench_raw_<GPU>.csv` (every run), `results/bench_summary_<GPU>.csv`
(medians, GCUPS, speedup) and `results/env_<GPU>.txt`. Reported values are medians of 5 runs; `total_ms` includes
host-device transfers, `kernel_ms` does not. A quick check: `python bench/bench.py --quick`.

## Long-sequence and public-DNA benchmarks

`bench/full_scope.py` covers lengths **1,000, 10,000, 100,000 and 1,000,000**, batches **1 and 4**, and both synthetic
pairs and unmodified windows from two versioned public *E. coli* genomes. It checks every selected GPU configuration
against the CPU on the same machine and records actual cell counts, medians, GCUPS and speedup. Source URLs, FASTA
hashes, input hashes and exact public-window coordinates are saved for reproducibility. Results resume only when
inputs, binaries and run settings match. Batched and long-sequence results use separate output directories.

```bash
python bench/full_scope.py --download --prepare-only
python bench/full_scope.py
python bench/plots.py results/full_scope_<GPU>/bench_summary_synthetic.csv
python bench/plots.py results/full_scope_<GPU>/bench_summary_public.csv
```

The default uses five CPU and GPU repeats. `--cpu-repeat N` sets the CPU repeat count separately.
A million-by-million alignment contains about **10^12 cell updates per pair**. `tiled` uses about **16 MB** of
boundary workspace at that size, plus input/output storage.

`--lens` and `--pairs` select the input grid. `--cpu-only` selects CPU evaluation; `--traceback` includes alignment recovery.
Public sources are [NC_000913.3 (MG1655)](https://www.ncbi.nlm.nih.gov/nuccore/NC_000913.3) and
[NC_007779.1 (W3110)](https://www.ncbi.nlm.nih.gov/nuccore/NC_007779.1); downloads stay in ignored `data/generated/`.

Measured on the benchmark laptop (one synthetic pair per length, total time incl. transfers, scores identical to the CPU;
details in [`results/RESULTS.md`](results/RESULTS.md)):

| Length | Cells | CPU (1 core) | `tiled` total | GCUPS (total) | Speedup |
|---|---|---|---|---|---|
| 1,000 | 9.85 × 10⁵ | 1.23 ms | 0.95 ms | 1.04 | 1.3× |
| 10,000 | 1.00 × 10⁸ | 119.9 ms | 8.77 ms | 11.4 | 13.7× |
| 100,000 | 1.00 × 10¹⁰ | 12.18 s | 183.3 ms | 54.6 | 66.4× |
| 1,000,000 | 1.00 × 10¹² | 1,246 s (20.8 min) | 20.57 s | 48.6 | 60.6× |

Command used for these numbers (one CPU run, one timed GPU run after a warm-up; the 1,000,000 CPU run takes ~20 min):
```bash
python bench/full_scope.py --datasets synthetic --lens 1000,10000,100000,1000000 --pairs 1 --cpu-repeat 1 --repeat 1
```
Note: each run rewrites the summary CSVs with only the lengths given in that run, so pass all lengths together.

## Stream scheduling and profiling

The `streamed` version interleaves uploads and kernel launches across streams, with downloads issued last.
The `v4` version uses breadth-first issue order. The profiler comparison uses the same inputs for both schedules.

```bash
python bench/bench.py --versions cpu,v3,v4,streamed --lens 1024 --pairs 4096 --tag stream_comparison
nsys profile --trace=cuda -o results/nsight/streamed build/bin/sw_gpu --in data/generated/b4096_l1024_s41961024.txt --out data/generated/streamed_scores.txt --version streamed --repeat 1
nsys export --type sqlite --output results/nsight/streamed.sqlite results/nsight/streamed.nsys-rep
python scripts/check_overlap.py results/nsight/streamed.sqlite --last-kernels 4 --require-overlap
```

The trace checker reports kernel concurrency and the measured intersection of transfer and kernel intervals.
`--require-overlap` returns a nonzero exit status when the selected trace contains no transfer/compute overlap.

## Use case: database search

The main real-world use of Smith-Waterman is searching a sequence database for the entries most similar to a
query (the job of tools such as CUDASW++), and verifying candidate alignments inside read aligners.
`usecase/db_search.py` runs that workload with our kernels: it scores one query against every database entry in a
single GPU batch and ranks the hits.

```bash
python usecase/db_search.py            # 20,000 synthetic DNA sequences (~1,000 bases), GPU v3
python usecase/db_search.py --cpu      # also time the same search on one CPU core and compare rankings
python usecase/db_search.py --query-fasta q.fa --db-fasta db.fa   # real DNA sequences in FASTA
```
The synthetic database hides known homologs of the query (copies with 5-40% mutations, plus a short piece of the
query inside unrelated DNA that only a local alignment detects); the script reports whether all of them are ranked
above every unrelated sequence. This is also the live demo.

## Benchmark hardware

All reported numbers come from one laptop:

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU (Blackwell, compute capability 12.0, 26 SMs, 8 GB, 1 copy engine) |
| Driver / CUDA | 610.74 / CUDA 13.3 (nvcc V13.3.73) |
| CPU | Intel x86-64, family 6 model 183 (Raptor Lake class), 28 hardware threads; the baseline uses one core |
| OS / host compiler | Windows 11 / MSVC 19.44 (VS Build Tools 2022), CMake 4.4, Ninja 1.13 |
| Flags | nvcc `-O3 -lineinfo`, targets sm_75/86/89/120; host `/O2` (CMake Release) |

Full output of `devinfo` and the benchmark environment: `results/env_NVIDIA_GeForce_RTX_5060_Laptop_GPU.txt`.
Results and their interpretation: [`results/RESULTS.md`](results/RESULTS.md). Profiler reports: `results/nsight/`.

## Credits

No external source code. The optional public evaluation downloads the NCBI RefSeq records linked above. Python scripts
use the standard library; `bench/plots.py` uses matplotlib. Algorithms: T. F. Smith and M. S. Waterman,
"Identification of common molecular subsequences," J. Mol. Biol., 1981; D. S. Hirschberg,
"A linear space algorithm for computing maximal common subsequences," Communications of the ACM, 1975.
