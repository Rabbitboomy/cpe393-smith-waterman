#!/usr/bin/env python3
"""Report figures from a bench_summary CSV (needs matplotlib: pip install matplotlib).

  python bench/plots.py results/bench_summary_<gpu>.csv

Writes PNG (slides) and PDF (LaTeX) into results/plots/:
  fig_runtime_vs_len   runtime (incl. transfers) vs sequence length, largest batch, log-log
  fig_speedup_vs_len   speedup over 1 CPU core vs sequence length, largest batch
  fig_speedup_vs_batch speedup over 1 CPU core vs batch size, longest sequence
  fig_versions_gcups   before/after bar chart: GCUPS incl. transfers of v0..v4, largest configuration
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order (never cycled): one colour + one marker per version, so
# figures stay readable in greyscale print. CPU is the neutral reference.
STYLE = {
    "cpu": dict(color="#666666", marker="s", linestyle="--", label="CPU (1 core)"),
    "v0": dict(color="#257de0", marker="o", linestyle="-", label="v0 naive (global)"),
    "v1": dict(color="#f47230", marker="^", linestyle="-", label="v1 + shared mem"),
    "v2": dict(color="#00b894", marker="D", linestyle="-", label="v2 + constant mem"),
    "v3": dict(color="#f2a600", marker="v", linestyle="-", label="v3 + warp shuffle"),
    "v4": dict(color="#ee7fac", marker="P", linestyle="-", label="v4 + streams"),
    "tiled": dict(color="#8e44ad", marker="X", linestyle="-", label="tiled long pair"),
    "streamed": dict(color="#0097a7", marker="*", linestyle="-", label="interleaved streams"),
}
ORDER = ["cpu", "v0", "v1", "v2", "v3", "v4", "tiled", "streamed"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
    "lines.linewidth": 2, "lines.markersize": 6, "figure.dpi": 150,
})


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("n_pairs", "seq_len", "cells"):
            r[k] = int(r[k])
        for k in ("kernel_ms", "total_ms", "gcups_kernel", "gcups_total"):
            r[k] = float(r[k])
    return rows


def save(fig, out_dir, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(out_dir, name + ".png/.pdf"))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rows = load(sys.argv[1])
    datasets = {r["dataset"] for r in rows if "dataset" in r}
    if len(datasets) > 1:
        sys.exit("plot one dataset at a time")
    folder = "plots_" + next(iter(datasets)) if datasets else "plots"
    out_dir = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), folder)
    os.makedirs(out_dir, exist_ok=True)
    gpu = rows[0]["gpu"]
    versions = [v for v in ORDER if any(r["version"] == v for r in rows)]
    big_batch = max(r["n_pairs"] for r in rows)
    long_len = max(r["seq_len"] for r in rows)
    by = defaultdict(dict)  # (version) -> {(n_pairs, seq_len): row}
    for r in rows:
        by[r["version"]][(r["n_pairs"], r["seq_len"])] = r
    lens = sorted({r["seq_len"] for r in rows})
    batches = sorted({r["n_pairs"] for r in rows})

    # 1. runtime vs length (largest batch), log-log
    fig, ax = plt.subplots(figsize=(3.5, 3.4))
    for v in versions:
        xs = [L for L in lens if (big_batch, L) in by[v]]
        ax.plot(xs, [by[v][(big_batch, L)]["total_ms"] for L in xs], **STYLE[v])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(lens, [str(L) for L in lens])
    ax.set_xlabel("Sequence length (bases)")
    ax.set_ylabel("Runtime incl. transfers (ms)")
    ax.set_title(f"Runtime, batch of {big_batch} pairs")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    save(fig, out_dir, "fig_runtime_vs_len")

    # 2. speedup vs length (largest batch)
    gpu_versions = [v for v in versions if v != "cpu"]
    if "cpu" in versions and gpu_versions:
        fig, ax = plt.subplots(figsize=(3.5, 3.4))
        for v in gpu_versions:
            xs = [L for L in lens if (big_batch, L) in by[v]]
            ys = [by["cpu"][(big_batch, L)]["total_ms"] / by[v][(big_batch, L)]["total_ms"] for L in xs]
            ax.plot(xs, ys, **STYLE[v])
        ax.set_xscale("log", base=2)
        ax.set_xticks(lens, [str(L) for L in lens])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Sequence length (bases)")
        ax.set_ylabel("Speedup over 1 CPU core (×)")
        ax.set_title(f"Speedup incl. transfers, {big_batch} pairs")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
        save(fig, out_dir, "fig_speedup_vs_len")

        # 3. speedup vs batch size (longest sequence)
        fig, ax = plt.subplots(figsize=(3.5, 3.4))
        for v in gpu_versions:
            xs = [b for b in batches if (b, long_len) in by[v]]
            ys = [by["cpu"][(b, long_len)]["total_ms"] / by[v][(b, long_len)]["total_ms"] for b in xs]
            ax.plot(xs, ys, **STYLE[v])
        ax.set_xscale("log", base=2)
        ax.set_xticks(batches, [str(b) for b in batches])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Batch size (pairs)")
        ax.set_ylabel("Speedup over 1 CPU core (×)")
        ax.set_title(f"Speedup incl. transfers, length {long_len}")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
        save(fig, out_dir, "fig_speedup_vs_batch")

    # 4. before/after: throughput per version at the largest configuration.
    # Uses total time (incl. transfers), not kernel_ms: v4's kernel_ms is the SUM
    # of overlapping per-chunk kernel times and would understate its throughput.
    key = (big_batch, long_len)
    vs = [v for v in gpu_versions if key in by[v]]
    if not vs:
        print(f"GPU: {gpu}. Wrote CPU runtime figure only.")
        return
    vals = [by[v][key]["gcups_total"] for v in vs]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    bars = ax.bar(range(len(vs)), vals, color=[STYLE[v]["color"] for v in vs], width=0.6,
                  edgecolor="white", linewidth=1.5)
    for b, val in zip(bars, vals):
        ax.annotate(f"{val:.0f}", (b.get_x() + b.get_width() / 2, val), ha="center", va="bottom",
                    fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(range(len(vs)), vs)
    ax.set_ylabel("Throughput incl. transfers (GCUPS)")
    ax.set_title(f"Each optimization, {big_batch} × {long_len}")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(vals) * 1.15)
    save(fig, out_dir, "fig_versions_gcups")

    print(f"\nGPU: {gpu}. Runtimes are medians of the repeats and include H2D/D2H transfers.")


if __name__ == "__main__":
    main()
