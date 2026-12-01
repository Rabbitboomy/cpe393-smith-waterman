# GPU Acceleration of Smith-Waterman Sequence Alignment

CPE 393 GPU Programming final project — team **WaWaWeeWa**

| Member | ID | Contribution |
|---|---|---|
| Hein Min Thu | 66070503460 | Report: baseline and CUDA design sections; slides for those parts _(confirm before submission)_ |
| Titiwut Phokaeo | 66070503428 | Repository setup, shared interface, CPU reference, all CUDA kernels v0–v4, benchmark and plotting scripts, measurements and profiling |
| Puwanut Theeranuluk | 66070503477 | Report: introduction, setup, results, conclusion and assembly (Overleaf); results slides _(confirm before submission)_ |

Results: [`results/RESULTS.md`](results/RESULTS.md) — up to **470× faster** than one CPU core (4096 pairs × 2048 bases), all GPU scores identical to the CPU reference.

## Goal

Compute the best Smith-Waterman local-alignment score for DNA sequence pairs on the GPU, producing
exactly the same integer scores as a single-core CPU reference, and measure the speedup.
Scoring: match **+2**, mismatch **−1**, linear gap **−2**. Traceback stays on the CPU.

## Versions

| Version | What changes | File |
|---|---|---|
| `cpu` | single-core reference, one row of the matrix at a time | `src/cpu/cpu_sw.cpp` |
| `v0` | one block per pair, anti-diagonal wavefront, 3 diagonal buffers in **global** memory | `src/gpu/gpu_v0.cu` |
| `v1` | v0 with the diagonal buffers in **shared memory** | `src/gpu/gpu_v1.cu` |
| `v2` | v1 with the substitution score from a table in **constant memory** | `src/gpu/gpu_v2.cu` |
| `v3` | new mapping: one **warp** per pair, 4 rows per lane in 128-row strips, neighbour values passed by **warp shuffle**, no block barriers; scores by comparison (v2's table was slower) | `src/gpu/gpu_v3.cu` |
| `v4` | v3 kernel; batches of >= 2048 pairs split into <= 4 chunks on 3 **streams** (pinned memory, copy/compute overlap) | `src/gpu/gpu_v4.cu` |

v0→v1→v2 each change one thing, so they form clean before/after pairs. v2's change made the kernel slower, so v3 builds on v1's
scoring and changes the thread mapping instead; v4 adds streams on top of v3.
Traceback is not implemented on the GPU (it is inherently sequential); stage two (tiled single long pair) was scoped out.

## Repository layout

```
include/sw_common.h   shared contract: scoring, I/O formats, CLI, timing CSV   (team)
src/cpu/              CPU reference sw_cpu                                     (Hein)
src/gpu/              GPU driver sw_gpu + one file per kernel version v0..v4   (Titiwut, Puwanut)
tools/devinfo.cu      prints GPU / driver / CUDA versions for the report
scripts/              gen_seqs.py (inputs), verify.py (correctness)
bench/                benchmark + plotting scripts                             (Puwanut)
data/                 smoke input + golden outputs (large inputs are regenerated, not committed)
results/              benchmark CSVs, plots, Nsight reports
report/               IEEE report (Overleaf mirror / PDF)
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
!git clone <REPO_URL> sw-cuda
%cd sw-cuda
!make && make smoke
```

## Run

Every binary takes the same arguments:
```bash
./build/bin/sw_cpu --in data/smoke.txt --out cpu_scores.txt --repeat 5 --header
./build/bin/sw_gpu --in data/smoke.txt --out gpu_scores.txt --repeat 5 --version v2 --header
```

- **Input** (`--in`): one pair per line, tab-separated `pair_id<TAB>seq_a<TAB>seq_b`; alphabet ACGTN; `#` lines ignored.
- **Output** (`--out`): one line per pair, input order, `pair_id<TAB>score`.
- **Timing** (stderr, CSV, one line per run): `version,n_pairs,seq_len,repeat_idx,kernel_ms,total_ms`.
  `kernel_ms` excludes host↔device transfers; `total_ms` = H2D + kernel + D2H (device allocation excluded).
  `sw_gpu` does one untimed warm-up run before the timed repeats.

## Verify correctness

Scores are integers, so GPU output must equal the CPU reference exactly (no tolerance).
```bash
python scripts/verify.py --in data/smoke.txt --golden data/smoke.golden.txt     # all versions
python scripts/verify.py --in data/generated/big.txt                             # runs sw_cpu as reference
```

## Generate inputs

```bash
python scripts/gen_seqs.py --pairs 64 --len 256 --seed 1 --out data/smoke.txt   # the committed smoke set
```
`data/smoke.golden.txt` was produced by `sw_cpu` from that file. The benchmark grid is generated by `bench/bench.py` (seeds below). Only random sequences are used; real NCBI data was scoped out.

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

**Other GPUs (CPE Slurm cluster).** `cluster/bench.sbatch` builds with the cluster's `cuda/12.2` module and runs the
same sweep inside a job (RTX 4090 by default; `sbatch -p gpu3060 --gres=gpu:rtx3060:1 cluster/bench.sbatch` for the
RTX 3060). Each GPU writes its own `results/bench_summary_<GPU>.csv`; compare them with
`python bench/compare_gpus.py results/bench_summary_*.csv`. These runs are a cross-architecture comparison only;
headline numbers are from the laptop.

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

## Team workflow

- One branch per person (`hein`, `titiwut`, `puwanut`), merged into `main` by pull request.
- Before opening a PR: `make smoke` (or `verify.py`) passes for the versions you touched.
- Do not edit `include/sw_common.h` without telling the team: every binary depends on it.
- The submitted commit is tagged `v1.0`.

## Credits

No external code or datasets. Python scripts use the standard library; `bench/plots.py` uses matplotlib. Algorithm: T. F. Smith and M. S. Waterman, "Identification of common molecular subsequences," J. Mol. Biol., 1981.
