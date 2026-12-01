#!/usr/bin/env python3
"""Check measured copy/compute overlap in a read-only Nsight Systems SQLite export.

  python scripts/check_overlap.py results/nsight/nsys_v4.sqlite --last-kernels 4

Use --require-overlap for a failing exit status when no H2D/D2H transfer actually
overlaps a kernel. Merely using asynchronous APIs does not establish overlap.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def intersection_ns(a, b):
    a, b = union(a), union(b)
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def inspect(path, last_kernels=0):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        kernels = connection.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
        # CUPTI memcpy kinds 1/2 are H2D/D2H. Device-to-device copies are excluded.
        copies = connection.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind IN (1,2)").fetchall()
    if last_kernels:
        kernels = kernels[-last_kernels:]
    if not kernels:
        raise ValueError("trace contains no selected CUDA kernels")
    lo, hi = min(s for s, _ in kernels), max(e for _, e in kernels)
    copies = [(s, e) for s, e in copies if s < hi and e > lo]
    active = peak = 0
    for _, delta in sorted([(s, 1) for s, _ in kernels] + [(e, -1) for _, e in kernels]):
        active += delta
        peak = max(peak, active)
    overlap = intersection_ns(kernels, copies)
    return {"kernels": len(kernels), "max_concurrent_kernels": peak,
            "kernel_sum_ms": sum(e - s for s, e in kernels) / 1e6,
            "kernel_span_ms": (hi - lo) / 1e6,
            "copy_compute_overlap_ms": overlap / 1e6, "copy_compute_overlap_observed": overlap > 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--last-kernels", type=int, default=0, help="select the final N launches; 0 means all")
    parser.add_argument("--require-overlap", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.last_kernels < 0:
        parser.error("--last-kernels must be nonnegative")
    try:
        report = inspect(args.sqlite, args.last_kernels)
    except (OSError, ValueError, sqlite3.Error) as e:
        parser.exit(1, f"error: {e}\n")
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    if args.require_overlap and not report["copy_compute_overlap_observed"]:
        parser.exit(1, "No transfer/compute overlap was observed.\n")


if __name__ == "__main__":
    main()
