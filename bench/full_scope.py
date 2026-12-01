#!/usr/bin/env python3
"""Measure the proposal grid, with exact CPU checking and resumable case records.

  python bench/full_scope.py --download --prepare-only
  python bench/full_scope.py --cpu-repeat 1
  python bench/full_scope.py --lens 1000 --pairs 1 --cpu-only --traceback

Default: synthetic/public pairs, lengths 1000..1000000, batches 1 and 4, CPU
and GPU 'tiled'. Million-base comparisons perform ~10^12 cell updates per pair;
the CPU baseline can take a long time. CPU and GPU always use the same inputs.
This runner writes a separate results directory and preserves the original
stage-one benchmark CSVs. Completed cases resume only when inputs, binaries,
repeat counts, selected versions, and traceback settings still match.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.public_dna import DEFAULT_LENS, DEFAULT_PAIRS, positive_list, prepare_grid, save_json, sha256

FIELDS = ["dataset", "gpu", "version", "n_pairs", "seq_len", "seed", "cells", "repeat_idx",
          "kernel_ms", "total_ms", "correct"]
SUMMARY_FIELDS = ["dataset", "gpu", "version", "n_pairs", "seq_len", "cells", "kernel_ms", "total_ms",
                  "gcups_kernel", "gcups_total", "speedup_total_vs_cpu", "speedup_kernel_vs_cpu", "correct"]


def binary(bin_dir, name):
    for suffix in (".exe", ""):
        path = bin_dir / (name + suffix)
        if path.is_file():
            return path.resolve()
    raise ValueError(f"cannot find {name} in {bin_dir}; build first")


def run(command):
    result = subprocess.run([str(x) for x in command], capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"{command[0]} failed: {result.stderr.strip()}")
    return result


def timings(stderr, expected_version, expected_pairs, repeat):
    rows = []
    for line in stderr.splitlines():
        parts = line.strip().split(",")
        if len(parts) != 6 or parts[0] == "version":
            continue
        if parts[0] != expected_version or int(parts[1]) != expected_pairs:
            raise ValueError(f"unexpected timing row: {line}")
        rows.append({"repeat_idx": int(parts[3]), "kernel_ms": float(parts[4]), "total_ms": float(parts[5])})
    if len(rows) != repeat or sorted(r["repeat_idx"] for r in rows) != list(range(repeat)):
        raise ValueError("missing or duplicate timing repeats")
    if any(not math.isfinite(r[field]) or r[field] <= 0 for r in rows for field in ("kernel_ms", "total_ms")):
        raise ValueError("nonpositive or nonfinite timing measurement")
    return rows


def measure_case(case, cpu, gpu, versions, repeat, cpu_repeat, work, traceback=False):
    work.mkdir(parents=True, exist_ok=True)
    reference = work / "cpu_scores.txt"
    cmd = [cpu, "--in", case["input"], "--out", reference, "--repeat", str(cpu_repeat)]
    if traceback:
        cmd += ["--traceback", work / "alignments.tsv"]
    print(f"CPU {case['id']} ({case['cells']:,} cells, {cpu_repeat} repeats) ...", flush=True)
    result = run(cmd)
    cpu_rows = timings(result.stderr, "cpu", case["n_pairs"], cpu_repeat)
    ref = reference.read_bytes()
    if len(ref.splitlines()) != case["n_pairs"]:
        raise ValueError("CPU output has an unexpected number of scores")
    measurements = {"cpu": cpu_rows}
    for version in versions:
        print(f"GPU {version} {case['id']} ({repeat} repeats plus warm-up) ...", flush=True)
        output = work / f"{version}_scores.txt"
        result = run([gpu, "--in", case["input"], "--out", output, "--repeat", str(repeat), "--version", version])
        rows = timings(result.stderr, version, case["n_pairs"], repeat)
        if output.read_bytes() != ref:
            raise ValueError(f"{case['id']}: {version} scores do not match CPU exactly")
        measurements[version] = rows
    return measurements


def aggregate(completed, gpu):
    raw, summary = [], []
    for record in completed:
        case = record["case"]
        results = record["measurements"]
        cpu_ms = statistics.median(x["total_ms"] for x in results["cpu"])
        for version, rows in results.items():
            base = {key: case[key] for key in ("dataset", "n_pairs", "seq_len", "cells")}
            base.update(gpu=gpu, version=version, correct=1)
            for row in rows:
                raw.append({**base, "seed": case["seed"], **row})
            k = statistics.median(row["kernel_ms"] for row in rows)
            t = statistics.median(row["total_ms"] for row in rows)
            summary.append({**base, "kernel_ms": k, "total_ms": t,
                            "gcups_kernel": case["cells"] / (k * 1e6), "gcups_total": case["cells"] / (t * 1e6),
                            "speedup_total_vs_cpu": cpu_ms / t, "speedup_kernel_vs_cpu": cpu_ms / k})
    return raw, summary


def write_tables(out_dir, completed, gpu):
    raw, summary = aggregate(completed, gpu)
    for dataset in sorted({r["dataset"] for r in raw}):
        for kind, records, fields in [("raw", raw, FIELDS), ("summary", summary, SUMMARY_FIELDS)]:
            path = out_dir / f"bench_{kind}_{dataset}.csv"
            pending = path.with_suffix(".csv.tmp")
            with pending.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows({k: r[k] for k in fields} for r in records if r["dataset"] == dataset)
            pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lens", default=DEFAULT_LENS)
    parser.add_argument("--pairs", default=DEFAULT_PAIRS)
    parser.add_argument("--datasets", default="synthetic,public")
    parser.add_argument("--versions", default="tiled", help="GPU versions; tiled supports the long cases")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--cpu-repeat", type=int, help="default: same as --repeat; use 1 for expensive CPU runs")
    parser.add_argument("--bin-dir", type=Path, default=ROOT / "build/bin")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/generated/full_scope")
    parser.add_argument("--public-dir", type=Path, default=ROOT / "data/generated/public")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cpu-only", action="store_true", help="evaluate the CPU reference only")
    parser.add_argument("--traceback", action="store_true", help="recover CPU alignments outside score timing (extra work)")
    args = parser.parse_args()
    cpu_repeat = args.cpu_repeat if args.cpu_repeat is not None else args.repeat
    try:
        if min(args.repeat, cpu_repeat) < 1:
            raise ValueError("repeat counts must be positive")
        versions = [] if args.cpu_only else args.versions.split(",")
        if any(v not in {"v0", "v1", "v2", "v3", "v4", "tiled", "streamed"} for v in versions) or len(set(versions)) != len(versions):
            raise ValueError("unknown or duplicate GPU version")
        lengths, batches = positive_list(args.lens), positive_list(args.pairs)
        if any(v in {"v1", "v2"} for v in versions) and max(lengths) > 4000:
            raise ValueError("use tiled for long sequences; v1/v2 need sequence-sized shared memory")
        manifest = prepare_grid(args.input_dir, lengths, batches, args.datasets.split(","), args.public_dir, args.download)
        if args.prepare_only:
            print(f"Prepared {len(manifest['cases'])} benchmark inputs.")
            return
        cpu = binary(args.bin_dir, "sw_cpu")
        gpu = None if args.cpu_only else binary(args.bin_dir, "sw_gpu")
        device = None if args.cpu_only else binary(args.bin_dir, "devinfo")
        gpu_name = "CPU_only" if args.cpu_only else run([device, "--name"]).stdout.strip()
        if not gpu_name:
            raise ValueError("devinfo did not return a GPU name")
        tag = re.sub(r"[^A-Za-z0-9]+", "_", gpu_name).strip("_")
        out_dir = (args.out_dir or ROOT / "results" / f"full_scope_{tag}").resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        environment = {"gpu": gpu_name, "os": platform.platform(), "cpu": platform.processor(),
                       "python": platform.python_version(), "device": "" if device is None else run([device]).stdout,
                       "cpu_binary_sha256": sha256(cpu), "gpu_binary_sha256": None if gpu is None else sha256(gpu),
                       "repeat": args.repeat, "cpu_repeat": cpu_repeat, "versions": versions,
                       "traceback": args.traceback, "timing": "score only; GPU H2D + kernel + D2H; allocation excluded"}
        save_json(out_dir / "environment.json", environment)
        save_json(out_dir / "inputs.json", manifest)
        completed = []
        all_ids = [case["id"] for case in manifest["cases"]]
        status = {"mode": "cpu_only" if args.cpu_only else "cpu_gpu", "gpu_executed": False,
                  "complete": False, "completed": [], "pending": all_ids}
        save_json(out_dir / "status.json", status)
        for case in manifest["cases"]:
            work = out_dir / "cases" / case["id"]
            work.mkdir(parents=True, exist_ok=True)
            record_path = work / "measurements.json"
            signature = hashlib.sha256(json.dumps({"input_sha256": case["sha256"], "environment": environment},
                                                 sort_keys=True).encode()).hexdigest()
            old = json.loads(record_path.read_text()) if record_path.is_file() else None
            if old and old.get("signature") == signature:
                record = old
                print(f"Resuming completed {case['id']}", flush=True)
            else:
                measurements = measure_case(case, cpu, gpu, versions, args.repeat, cpu_repeat, work, args.traceback)
                record = {"signature": signature, "case": case, "measurements": measurements}
                save_json(record_path, record)
            completed.append(record)
            write_tables(out_dir, completed, gpu_name)
            status["completed"] = [r["case"]["id"] for r in completed]
            status["pending"] = [case_id for case_id in all_ids if case_id not in status["completed"]]
            status["complete"] = not status["pending"]
            status["gpu_executed"] = bool(versions)
            save_json(out_dir / "status.json", status)
        print(f"Wrote {out_dir}")
        print("CPU measurements complete." if args.cpu_only else
              "All selected GPU configurations match CPU scores exactly.")
    except (OSError, ValueError) as e:
        parser.exit(1, f"error: {e}\n")


if __name__ == "__main__":
    main()
