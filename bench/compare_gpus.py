#!/usr/bin/env python3
"""Compare the same benchmark sweep across GPUs (needs matplotlib).

  python bench/compare_gpus.py results/bench_summary_*.csv

Prints, per GPU, the throughput of every version at the largest configuration and the
effect of each optimization (v1/v0, v2/v1, v3/v1, v4/v3), and writes
results/plots/fig_gpus_gcups.{png,pdf}: a grouped bar chart, one group per version.
All numbers are total time incl. transfers, median of the repeats.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VERSIONS = ["v0", "v1", "v2", "v3", "v4"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed order, one per GPU


def main():
    paths = [p for p in sys.argv[1:] if not p.endswith("_test.csv")]
    if not paths:
        sys.exit(__doc__)
    data = {}  # gpu -> {version: GCUPS incl. transfers}, at that file's largest configuration
    key_of = {}
    for p in paths:
        rows = list(csv.DictReader(open(p)))
        key = max((int(r["n_pairs"]), int(r["seq_len"])) for r in rows)
        gpu = rows[0]["gpu"]
        data[gpu] = {r["version"]: float(r["gcups_total"]) for r in rows
                     if (int(r["n_pairs"]), int(r["seq_len"])) == key}
        key_of[gpu] = key
    gpus = list(data)

    print(f"{'GPU':<40} " + " ".join(f"{v:>7}" for v in VERSIONS) + "   v1/v0  v2/v1  v3/v1  v4/v3")
    for g in gpus:
        d = data[g]
        ratio = lambda a, b: f"{d[a] / d[b]:6.2f}" if a in d and b in d else "     -"
        print(f"{g[:40]:<40} " + " ".join(f"{d.get(v, float('nan')):7.0f}" for v in VERSIONS)
              + f"  {ratio('v1', 'v0')} {ratio('v2', 'v1')} {ratio('v3', 'v1')} {ratio('v4', 'v3')}"
              + f"   ({key_of[g][0]} x {key_of[g][1]}, GCUPS)")

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e5e5e5", "figure.dpi": 150})
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    w = 0.8 / len(gpus)
    for gi, g in enumerate(gpus):
        xs = [i + (gi - (len(gpus) - 1) / 2) * w for i in range(len(VERSIONS))]
        ax.bar(xs, [data[g].get(v, 0) for v in VERSIONS], width=w, color=COLORS[gi % len(COLORS)],
               edgecolor="white", linewidth=1, label=g.replace("NVIDIA GeForce ", ""))
    ax.set_xticks(range(len(VERSIONS)), VERSIONS)
    ax.set_ylabel("Throughput incl. transfers (GCUPS)")
    ax.set_title("Same kernels on different GPUs")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=8)
    out = os.path.join(os.path.dirname(os.path.abspath(paths[0])), "plots")
    os.makedirs(out, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_gpus_gcups.{ext}"), bbox_inches="tight")
    print(f"\nwrote {os.path.join(out, 'fig_gpus_gcups.png')} (.pdf)")


if __name__ == "__main__":
    main()
