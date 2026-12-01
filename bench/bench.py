#!/usr/bin/env python3
"""Benchmark sweep: every version over the input grid, repeated, one CSV out.

  python bench/bench.py                      # full grid, 5 repeats (~5-10 min, mostly CPU time)
  python bench/bench.py --quick              # small grid for a smoke test
  python bench/bench.py --lens 1024 --pairs 4096 --versions v0,v1

For every (sequence length, batch size) cell of the grid it
  1. generates the input with a fixed seed (scripts/gen_seqs.py) if missing,
  2. runs sw_cpu and every sw_gpu --version with --repeat N,
  3. checks each GPU output against the CPU output (exact match, integer scores),
  4. records every timed run (raw CSV) and the medians (summary CSV).

Outputs (in results/):
  bench_raw_<gpu>.csv      one row per timed run
  bench_summary_<gpu>.csv  median per (version, n_pairs, seq_len) + GCUPS + speedup vs CPU
  env_<gpu>.txt            GPU / CUDA / CPU / OS facts for the report
GCUPS = cells / time, cells = sum over pairs of len(a) * len(b).
"""
import argparse
import csv
import os
import platform
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "bin")


def exe(name):
    for cand in (name + ".exe", name):
        p = os.path.join(BIN, cand)
        if os.path.isfile(p):
            return p
    sys.exit(f"cannot find {name} in {BIN} - build first")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"command failed: {' '.join(cmd)}\n{r.stderr}")
    return r


def parse_timing(stderr):
    rows = []
    for line in stderr.splitlines():
        parts = line.strip().split(",")
        if len(parts) == 6 and parts[0] != "version":
            rows.append({"repeat_idx": int(parts[3]), "kernel_ms": float(parts[4]), "total_ms": float(parts[5])})
    return rows


def count_cells(path):
    cells, max_len = 0, 0
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            _, a, b = line.rstrip("\r\n").split("\t")
            cells += len(a) * len(b)
            max_len = max(max_len, len(a), len(b))
    return cells, max_len


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lens", default="128,256,512,1024,2048", help="sequence lengths")
    ap.add_argument("--pairs", default="256,1024,4096", help="batch sizes (pairs per run)")
    ap.add_argument("--versions", default="cpu,v0,v1,v2,v3,v4")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="lens 128,512 x pairs 256 x repeat 3")
    ap.add_argument("--tag", default="", help="suffix for output files (default: GPU name)")
    args = ap.parse_args()
    if args.quick:
        args.lens, args.pairs, args.repeat = "128,512", "256", 3

    lens = [int(x) for x in args.lens.split(",")]
    pairs_list = [int(x) for x in args.pairs.split(",")]
    versions = args.versions.split(",")
    gpu_versions = [v for v in versions if v != "cpu"]

    gpu = run([exe("devinfo"), "--name"]).stdout.strip()
    tag = args.tag or safe_name(gpu)
    res_dir = os.path.join(ROOT, "results")
    gen_dir = os.path.join(ROOT, "data", "generated")
    tmp_dir = os.path.join(gen_dir, "out")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)

    # Environment facts for the report.
    env = [run([exe("devinfo")]).stdout.strip(), ""]
    try:
        env.append(subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-2])
    except Exception:
        env.append("nvcc: not on PATH")
    env.append(f"CPU: {platform.processor() or platform.machine()}")
    env.append(f"OS: {platform.platform()}")
    env.append(f"Python: {platform.python_version()}")
    env.append(f"repeats per configuration: {args.repeat}; reported value = median")
    with open(os.path.join(res_dir, f"env_{tag}.txt"), "w") as f:
        f.write("\n".join(env) + "\n")

    raw_path = os.path.join(res_dir, f"bench_raw_{tag}.csv")
    sum_path = os.path.join(res_dir, f"bench_summary_{tag}.csv")
    raw_f = open(raw_path, "w", newline="")
    raw = csv.writer(raw_f)
    raw.writerow(["gpu", "version", "n_pairs", "seq_len", "seed", "cells", "repeat_idx", "kernel_ms", "total_ms", "correct"])
    summary = []

    for n_pairs in pairs_list:
        for L in lens:
            seed = 1_000_000 + n_pairs * 10_000 + L  # fixed and documented: regenerate with gen_seqs.py
            inp = os.path.join(gen_dir, f"b{n_pairs}_l{L}_s{seed}.txt")
            if not os.path.exists(inp):
                run([sys.executable, os.path.join(ROOT, "scripts", "gen_seqs.py"), "--pairs", str(n_pairs),
                     "--len", str(L), "--seed", str(seed), "--out", inp])
            cells, _ = count_cells(inp)

            ref = os.path.join(tmp_dir, "cpu.txt")
            results = {}
            # The CPU output is always needed as the correctness reference; it is
            # timed (repeated) only when "cpu" is among the requested versions.
            rep = args.repeat if "cpu" in versions else 1
            r = run([exe("sw_cpu"), "--in", inp, "--out", ref, "--repeat", str(rep)])
            if "cpu" in versions:
                results["cpu"] = (parse_timing(r.stderr), True)
            with open(ref) as f:
                ref_scores = f.read()

            for v in gpu_versions:
                out = os.path.join(tmp_dir, f"{v}.txt")
                r = run([exe("sw_gpu"), "--in", inp, "--out", out, "--repeat", str(args.repeat), "--version", v])
                with open(out) as f:
                    ok = f.read() == ref_scores
                results[v] = (parse_timing(r.stderr), ok)

            cpu_med = statistics.median(x["total_ms"] for x in results["cpu"][0]) if "cpu" in results else None
            for v, (rows, ok) in results.items():
                for x in rows:
                    raw.writerow([gpu, v, n_pairs, L, seed, cells, x["repeat_idx"], x["kernel_ms"], x["total_ms"], int(ok)])
                k = statistics.median(x["kernel_ms"] for x in rows)
                t = statistics.median(x["total_ms"] for x in rows)
                summary.append({
                    "gpu": gpu, "version": v, "n_pairs": n_pairs, "seq_len": L, "cells": cells,
                    "kernel_ms": round(k, 4), "total_ms": round(t, 4),
                    "gcups_kernel": round(cells / (k * 1e6), 3), "gcups_total": round(cells / (t * 1e6), 3),
                    "speedup_total_vs_cpu": round(cpu_med / t, 2) if cpu_med else "",
                    "speedup_kernel_vs_cpu": round(cpu_med / k, 2) if cpu_med else "",
                    "correct": int(ok),
                })
                print(f"{n_pairs:5d} x {L:5d}  {v:4s}  kernel {k:10.3f} ms  total {t:10.3f} ms  "
                      f"{cells / (t * 1e6):8.2f} GCUPS  {'PASS' if ok else 'FAIL'}", flush=True)
            raw_f.flush()

    raw_f.close()
    with open(sum_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    bad = [s for s in summary if not s["correct"]]
    print(f"\nwrote {raw_path}\nwrote {sum_path}")
    print("ALL OUTPUTS MATCH THE CPU REFERENCE" if not bad else f"{len(bad)} configurations FAILED correctness")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
