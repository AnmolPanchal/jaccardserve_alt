"""
Coverage analysis: post-processes matching_layer_b_hits.csv to characterise
how coverage fraction varies with span length, Jaccard score, and workload.

Run after matching_layer_b.py:
    python analysis/coverage_analysis.py
"""

import csv
import os
import sys
import statistics

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(_ROOT, "results")


def load(path: str) -> list:
    if not os.path.exists(path):
        print(f"Not found: {path}")
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _bucket(val: float, edges: list) -> str:
    for i, edge in enumerate(edges):
        if val < edge:
            return f"<{edge}"
    return f">={edges[-1]}"


def analyse(rows: list, workload: str):
    sub = [r for r in rows if r["workload"] == workload]
    if not sub:
        print(f"  No rows for {workload}")
        return

    covs    = [float(r["coverage_fraction"]) for r in sub]
    jacs    = [float(r["jaccard"]) for r in sub]
    spans   = [int(r["span_len"]) for r in sub]

    print(f"\n{'='*50}")
    print(f"Workload: {workload}  (n={len(sub)} aligned hits)")
    print(f"{'='*50}")
    print(f"  Coverage fraction:")
    print(f"    mean   = {statistics.mean(covs):.3f}")
    print(f"    median = {statistics.median(covs):.3f}")
    print(f"    stdev  = {statistics.stdev(covs) if len(covs)>1 else 0:.3f}")
    print(f"    min    = {min(covs):.3f}  max = {max(covs):.3f}")

    # Buckets by Jaccard
    jac_edges = [0.6, 0.7, 0.8, 0.9]
    jac_buckets: dict[str, list] = {}
    for r in sub:
        jac = float(r["jaccard"])
        cov = float(r["coverage_fraction"])
        b = _bucket(jac, jac_edges)
        jac_buckets.setdefault(b, []).append(cov)

    print(f"\n  Coverage by Jaccard bucket:")
    for b in sorted(jac_buckets):
        vals = jac_buckets[b]
        print(f"    Jaccard {b:6s}: n={len(vals):3d}  "
              f"mean_cov={statistics.mean(vals):.3f}  "
              f"median_cov={statistics.median(vals):.3f}")

    # Buckets by span length
    span_edges = [32, 64, 128, 256]
    span_buckets: dict[str, list] = {}
    for r in sub:
        sp  = int(r["span_len"])
        cov = float(r["coverage_fraction"])
        b = _bucket(sp, span_edges)
        span_buckets.setdefault(b, []).append(cov)

    print(f"\n  Coverage by span-length bucket (tokens):")
    for b in sorted(span_buckets):
        vals = span_buckets[b]
        print(f"    Span {b:8s}: n={len(vals):3d}  "
              f"mean_cov={statistics.mean(vals):.3f}")

    # Histogram: fraction of hits with cov > threshold
    print(f"\n  Fraction of aligned hits with coverage >:")
    for thr in [0.25, 0.50, 0.75, 0.90]:
        frac = sum(1 for c in covs if c > thr) / len(covs)
        print(f"    >{thr:.2f}: {100*frac:.1f}%")


def main():
    hits_path = os.path.join(RESULTS_DIR, "matching_layer_b_hits.csv")
    rows = load(hits_path)
    if not rows:
        print("Run matching_layer_b.py first to generate matching_layer_b_hits.csv")
        return

    workloads = sorted(set(r["workload"] for r in rows))
    for wl in workloads:
        analyse(rows, wl)

    # Save per-bucket summary
    out_rows = []
    for wl in workloads:
        sub = [r for r in rows if r["workload"] == wl]
        covs = [float(r["coverage_fraction"]) for r in sub]
        out_rows.append({
            "workload": wl,
            "n_aligned": len(sub),
            "mean_coverage": f"{statistics.mean(covs):.4f}" if covs else "0",
            "median_coverage": f"{statistics.median(covs):.4f}" if covs else "0",
            "frac_above_50pct": f"{sum(1 for c in covs if c > 0.5)/max(len(covs),1):.4f}",
            "frac_above_75pct": f"{sum(1 for c in covs if c > 0.75)/max(len(covs),1):.4f}",
        })

    out_path = os.path.join(RESULTS_DIR, "coverage_analysis.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_rows[0].keys())
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
