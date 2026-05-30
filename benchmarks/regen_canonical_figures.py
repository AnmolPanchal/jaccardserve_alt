"""
Regenerate Fig 1 and Fig 2 using canonical n=200 numbers for templated_chat.

Fig 1 (hit-rate bar chart):
  - MinHash templated_chat: 35.5%  (from n=200 TTFT benchmark, 71/200 aligned)
  - SimHash templated_chat: 99.3%  (from n=300 minhash_vs_simhash run, unchanged)
  - MinHash multi_doc_summ: 15.7%  (from n=300 run, unchanged)
  - SimHash multi_doc_summ: 38.7%  (from n=300 run, unchanged)

Fig 2 (coverage histogram):
  - templated_chat: 71 aligned rows from ttft_b_templated_chat_per_request.csv
  - multi_doc_summ: 47 aligned rows from matching_layer_b_hits.csv (unchanged)

    python benchmarks/regen_canonical_figures.py
"""

import csv
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

RESULTS_DIR = os.path.join(_ROOT, "results")
FIGURES_DIR = os.path.join(_ROOT, "figures")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statistics


def _load_csv(name):
    path = os.path.join(RESULTS_DIR, name)
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Fig 1 — Position-aligned hit rate bar chart (canonical numbers)
# ---------------------------------------------------------------------------

CANONICAL_HIT_RATES = {
    ("templated_chat", "MinHash/Jaccard"): 35.5,
    ("templated_chat", "SimHash/Cosine"):  99.3,
    ("multi_doc_summ", "MinHash/Jaccard"): 15.7,
    ("multi_doc_summ", "SimHash/Cosine"):  38.7,
}

def fig1_canonical():
    workloads = ["multi_doc_summ", "templated_chat"]
    methods   = ["MinHash/Jaccard", "SimHash/Cosine"]
    colors    = ["#2196F3", "#FF9800"]

    x = list(range(len(workloads)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (method, color) in enumerate(zip(methods, colors)):
        vals = [CANONICAL_HIT_RATES[(wl, method)] for wl in workloads]
        bars = ax.bar([xi + i * width for xi in x], vals, width, label=method, color=color)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xticks([xi + width / 2 for xi in x])
    ax.set_xticklabels(workloads, fontsize=10)
    ax.set_ylabel("Position-aligned hit rate (%)")
    ax.set_title("MinHash vs SimHash — Position-Aligned Match Rate")
    ax.legend()
    ax.set_ylim(0, 115)
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig1_b_minhash_vs_simhash_hitrate.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Fig 2 — Coverage histogram (canonical n=200 for templated_chat)
# ---------------------------------------------------------------------------

def fig2_canonical():
    # templated_chat: from ttft benchmark (n=200 canonical run, 71 aligned)
    ttft_rows = _load_csv("ttft_b_templated_chat_per_request.csv")
    tc_covs = [
        float(r["coverage_fraction"])
        for r in ttft_rows
        if r.get("has_aligned_match") == "True"
    ]

    # multi_doc_summ: from matching_layer_b_hits.csv (n=300, unchanged)
    hit_rows = _load_csv("matching_layer_b_hits.csv")
    md_covs = [
        float(r["coverage_fraction"])
        for r in hit_rows
        if r["workload"] == "multi_doc_summ"
    ]

    workload_data = [
        ("templated_chat", tc_covs),
        ("multi_doc_summ", md_covs),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)

    for ax, (wl, covs) in zip(axes, workload_data):
        mean_cov = statistics.mean(covs)
        ax.hist(covs, bins=20, color="#2196F3", edgecolor="white")
        ax.axvline(mean_cov, color="red", linestyle="--",
                   label=f"mean={mean_cov:.2f}")
        ax.set_xlabel("Coverage fraction")
        ax.set_ylabel("Count")
        ax.set_title(f"{wl}\n(n={len(covs)} aligned hits)")
        ax.legend(fontsize=8)

    plt.suptitle("Coverage Fraction of Aligned Matches", y=1.01)
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig2_b_coverage_distribution.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


if __name__ == "__main__":
    print("Regenerating Fig 1 and Fig 2 with canonical n=200 numbers...")
    fig1_canonical()
    fig2_canonical()
    print("Done.")
