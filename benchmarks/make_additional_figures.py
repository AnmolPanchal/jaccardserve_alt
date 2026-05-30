"""
Generate supplementary figures: S-curve and gateway overhead.
Run after matching_layer_b.py has produced results CSVs.

    python benchmarks/make_additional_figures.py
"""

import csv
import os
import sys
import statistics
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

RESULTS_DIR = os.path.join(_ROOT, "results")
FIGURES_DIR = os.path.join(_ROOT, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Fig 5 — LSH S-curve
# ---------------------------------------------------------------------------

def fig_scurve():
    """
    S-curve for MinHash banded LSH.
    P(candidate | Jaccard=J) = 1 - (1 - J^r)^b
    Plots the configured b=20, r=4 curve alongside alternatives.
    """
    J = np.linspace(0, 1, 500)

    configs = [
        (20, 4, "#2196F3", "solid", "JaccardServe  b=20 r=4  (used)"),
        (20, 2, "#9C27B0", "dashed", "b=20 r=2  (higher recall)"),
        (10, 4, "#FF9800", "dashed", "b=10 r=4  (lower recall)"),
        (20, 8, "#4CAF50", "dotted", "b=20 r=8  (sharper threshold)"),
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for b, r, color, ls, label in configs:
        P = 1 - (1 - J ** r) ** b
        ax.plot(J, P, color=color, linestyle=ls, linewidth=2, label=label)

    # Mark threshold at J=0.5 (used threshold)
    J_thresh = 0.5
    P_at_thresh = 1 - (1 - J_thresh ** 4) ** 20
    ax.axvline(J_thresh, color="gray", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.axhline(P_at_thresh, color="gray", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.annotate(
        f"J=0.5 → P={P_at_thresh:.2f}",
        xy=(J_thresh, P_at_thresh),
        xytext=(0.35, 0.55),
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color="gray"),
        color="gray",
    )

    ax.set_xlabel("Jaccard similarity", fontsize=11)
    ax.set_ylabel("P(candidate pair)", fontsize=11)
    ax.set_title("MinHash LSH S-Curve — Candidate Probability vs Jaccard Similarity", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    out = os.path.join(FIGURES_DIR, "fig5_b_scurve.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Fig 6 — Gateway CPU overhead
# ---------------------------------------------------------------------------

def _measure_overhead(prompts, tok_fn):
    from strategy_b.gateway_b import GatewayB
    gw = GatewayB(
        tokenizer=tok_fn,
        jaccard_threshold=0.5,
        num_bands=20,
        rows_per_band=4,
        shingle_width=5,
        position_tolerance=0,
    )
    latencies_ms = []
    for idx, prompt in enumerate(prompts):
        t0 = time.perf_counter()
        gw.process(f"req_{idx}", prompt)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return latencies_ms


def fig_gateway_overhead():
    """
    Fig 6: Gateway CPU latency distribution per workload.
    Shows median, p99, and per-request scatter.
    """
    try:
        from transformers import AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
        def tok_fn(s):
            return hf_tok(s, add_special_tokens=False)["input_ids"]
    except Exception:
        def tok_fn(s):
            return [hash(w) & 0xFFFF for w in s.split()]

    from benchmarks.templated_chat import generate_prompts
    from benchmarks.multi_doc_summ import generate_multi_doc_workload

    N = 200
    tc_prompts = list(generate_prompts(N, seed=0))
    md_items = generate_multi_doc_workload(
        num_groups=20, docs_per_group=8, queries_per_group=15, docs_per_query=4, seed=42
    )
    md_prompts = [x["prompt"] if isinstance(x, dict) else x for x in md_items[:N]]

    print("  Measuring overhead: templated_chat...")
    tc_lat = _measure_overhead(tc_prompts, tok_fn)
    print("  Measuring overhead: multi_doc_summ...")
    md_lat = _measure_overhead(md_prompts, tok_fn)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, lats, wl in [(axes[0], tc_lat, "templated_chat"), (axes[1], md_lat, "multi_doc_summ")]:
        med = statistics.median(lats)
        p99 = sorted(lats)[int(0.99 * len(lats))]
        mean = statistics.mean(lats)
        ax.hist(lats, bins=40, color="#2196F3", edgecolor="white", alpha=0.85)
        ax.axvline(med,  color="#E53935", linestyle="--", linewidth=1.5, label=f"median {med:.2f}ms")
        ax.axvline(p99,  color="#FF9800", linestyle=":",  linewidth=1.5, label=f"p99 {p99:.2f}ms")
        ax.axvline(mean, color="#4CAF50", linestyle="-.", linewidth=1.5, label=f"mean {mean:.2f}ms")
        ax.set_xlabel("Gateway latency (ms)")
        ax.set_ylabel("Requests")
        ax.set_title(f"{wl}\n(n={len(lats)})")
        ax.legend(fontsize=8)

    plt.suptitle("JaccardServe Gateway CPU Overhead per Request", y=1.01)
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig6_b_gateway_overhead.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")

    # Save overhead summary CSV
    summary = []
    for wl, lats in [("templated_chat", tc_lat), ("multi_doc_summ", md_lat)]:
        s = sorted(lats)
        n = len(s)
        summary.append({
            "workload": wl, "n": n,
            "mean_ms": f"{statistics.mean(lats):.4f}",
            "median_ms": f"{statistics.median(lats):.4f}",
            "p99_ms": f"{s[int(0.99*n)]:.4f}",
            "min_ms": f"{s[0]:.4f}",
            "max_ms": f"{s[-1]:.4f}",
        })
    out_csv = os.path.join(RESULTS_DIR, "gateway_overhead.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)
    print(f"  Saved {out_csv}")
    return summary


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    print("Generating S-curve and overhead figures...")
    fig_scurve()
    overhead = fig_gateway_overhead()
    print("\nGateway overhead summary:")
    for r in overhead:
        print(f"  {r['workload']}: median={r['median_ms']}ms  p99={r['p99_ms']}ms  mean={r['mean_ms']}ms")
    print("Done.")
