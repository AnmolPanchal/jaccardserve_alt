"""
Generate all figures for the Strategy B paper.

Reads from results/ CSVs produced by:
  - matching_layer_b.py
  - minhash_vs_simhash.py
  - (GPU) ttft_benchmark_b.py

Run:
    python benchmarks/make_figures_b.py
"""

import csv
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

RESULTS_DIR = os.path.join(_ROOT, "results")
FIGURES_DIR = os.path.join(_ROOT, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("matplotlib not installed — skipping figure generation")


def _load_csv(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fig_minhash_vs_simhash_hit_rate():
    """Fig 1: Aligned hit rate — MinHash vs SimHash per workload."""
    rows = _load_csv("minhash_vs_simhash_summary.csv")
    if not rows:
        print("  skip fig1: minhash_vs_simhash_summary.csv not found")
        return

    workloads = sorted(set(r["workload"] for r in rows))
    methods   = ["MinHash/Jaccard", "SimHash/Cosine"]
    colors    = ["#2196F3", "#FF9800"]

    x = list(range(len(workloads)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (method, color) in enumerate(zip(methods, colors)):
        vals = []
        for wl in workloads:
            match = next((r for r in rows if r["workload"] == wl and r["method"] == method), None)
            vals.append(float(match["aligned_hit_rate"]) * 100 if match else 0)
        bars = ax.bar([xi + i * width for xi in x], vals, width, label=method, color=color)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xticks([xi + width/2 for xi in x])
    ax.set_xticklabels(workloads, fontsize=10)
    ax.set_ylabel("Position-aligned hit rate (%)")
    ax.set_title("MinHash vs SimHash — Position-Aligned Match Rate")
    ax.legend()
    ax.set_ylim(0, 110)
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig1_b_minhash_vs_simhash_hitrate.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved {out}")


def fig_coverage_distribution():
    """Fig 2: Coverage fraction distribution for aligned matches."""
    rows = _load_csv("matching_layer_b_hits.csv")
    if not rows:
        print("  skip fig2: matching_layer_b_hits.csv not found")
        return

    workloads = sorted(set(r["workload"] for r in rows))
    fig, axes = plt.subplots(1, len(workloads), figsize=(5 * len(workloads), 4),
                              sharey=False)
    if len(workloads) == 1:
        axes = [axes]

    for ax, wl in zip(axes, workloads):
        covs = [float(r["coverage_fraction"]) for r in rows if r["workload"] == wl]
        ax.hist(covs, bins=20, color="#2196F3", edgecolor="white")
        ax.axvline(sum(covs)/len(covs), color="red", linestyle="--",
                   label=f"mean={sum(covs)/len(covs):.2f}")
        ax.set_xlabel("Coverage fraction")
        ax.set_ylabel("Count")
        ax.set_title(f"{wl}\n(n={len(covs)} aligned hits)")
        ax.legend(fontsize=8)

    plt.suptitle("Strategy B — Coverage Fraction of Aligned Matches", y=1.01)
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig2_b_coverage_distribution.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


def fig_span_start_consistency():
    """Fig 3: Span-start position histogram — shows why templated_chat is better."""
    rows = _load_csv("matching_layer_b_hits.csv")
    if not rows:
        print("  skip fig3: matching_layer_b_hits.csv not found")
        return

    workloads = sorted(set(r["workload"] for r in rows))
    fig, axes = plt.subplots(1, len(workloads), figsize=(5 * len(workloads), 4))
    if len(workloads) == 1:
        axes = [axes]

    for ax, wl in zip(axes, workloads):
        starts = [int(r["span_start"]) for r in rows
                  if r["workload"] == wl and int(r["span_start"]) >= 0]
        import statistics as stat
        std = stat.stdev(starts) if len(starts) > 1 else 0
        ax.hist(starts, bins=30, color="#4CAF50", edgecolor="white")
        ax.set_xlabel("Absolute span start (tokens)")
        ax.set_ylabel("Count")
        ax.set_title(f"{wl}\nstd={std:.1f} tokens")

    plt.suptitle("Span-Start Position Distribution — Strategy B Aligned Matches", y=1.01)
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig3_b_span_start_consistency.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


def fig_projected_ttft():
    """Fig 4: Projected TTFT savings (baseline vs projected Strategy B)."""
    rows = _load_csv("ttft_b_templated_chat_per_request.csv")
    if not rows:
        print("  skip fig4: GPU results not yet generated (run ttft_benchmark_b.py in WSL2)")
        return

    baseline = [float(r["baseline_ttft_ms"]) for r in rows]
    projected = [float(r["projected_strategyb_ttft_ms"]) for r in rows
                 if r["has_aligned_match"] == "True"]

    fig, ax = plt.subplots(figsize=(7, 4))
    import statistics as stat
    ax.axvline(stat.median(baseline), color="#FF5252", linestyle="--",
               label=f"Baseline median {stat.median(baseline):.1f}ms")
    if projected:
        ax.axvline(stat.median(projected), color="#2196F3", linestyle="--",
                   label=f"Projected Strategy B median {stat.median(projected):.1f}ms")
    ax.hist(baseline, bins=30, alpha=0.6, color="#FF5252", label="Baseline")
    if projected:
        ax.hist(projected, bins=30, alpha=0.6, color="#2196F3",
                label="Projected Strategy B (aligned hits)")
    ax.set_xlabel("TTFT (ms)")
    ax.set_ylabel("Count")
    ax.set_title("TTFT Distribution — Baseline vs Projected Strategy B (templated_chat)")
    ax.legend()
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig4_b_projected_ttft.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved {out}")


if __name__ == "__main__":
    if not HAS_MPL:
        sys.exit(0)
    print("Generating Strategy B figures...")
    fig_minhash_vs_simhash_hit_rate()
    fig_coverage_distribution()
    fig_span_start_consistency()
    fig_projected_ttft()
    print("Done.")
