"""
CPU benchmark: position-aligned hit rate and coverage analysis for Strategy B.

Runs GatewayB over both workloads and reports:
  - How many JaccardServe hits are also position-aligned (same absolute span start)
  - Coverage fraction distribution for aligned matches
  - Span-start consistency statistics (std dev) — the key predictor

Run:
    python benchmarks/matching_layer_b.py
"""

import csv
import os
import sys
import statistics
import argparse

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_JS   = os.path.abspath(os.path.join(_ROOT, "..", "jaccardserve"))
for p in (_ROOT, _JS):
    if p not in sys.path:
        sys.path.insert(0, p)

RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_workload(name: str, prompts: list, tokenizer_fn) -> dict:
    from strategy_b.gateway_b import GatewayB
    from strategy_b.block_injector import build_injection_plan, coverage_fraction

    gateway = GatewayB(
        tokenizer=tokenizer_fn,
        jaccard_threshold=0.5,
        num_bands=20,
        rows_per_band=4,
        shingle_width=5,
        position_tolerance=0,
    )

    rows = []
    for idx, prompt in enumerate(prompts):
        rid = f"req_{idx}"
        result = gateway.process(rid, prompt)
        if result.has_injection and result.aligned_match is not None:
            am = result.aligned_match
            n_blocks = (len(am.donor_tokens) + 15) // 16
            donor_blocks = {i: i for i in range(n_blocks)}
            plan = build_injection_plan(am, donor_blocks, block_size=16)
            cov = coverage_fraction(plan)
            rows.append({
                "idx": idx,
                "jaccard": am.jaccard,
                "span_start": am.span_start,
                "span_end": am.span_end,
                "span_len": am.span_end - am.span_start,
                "n_target_tokens": len(am.target_tokens),
                "coverage_fraction": cov,
            })

    s = gateway.stats
    aligned_starts = [r["span_start"] for r in rows]
    coverages = [r["coverage_fraction"] for r in rows]

    return {
        "workload": name,
        "total": s.total,
        "js_hits": s.js_hits,
        "js_hit_rate": s.js_hits / max(s.total, 1),
        "aligned_hits": s.aligned_hits,
        "aligned_hit_rate": s.aligned_hits / max(s.total, 1),
        "alignment_rate_of_hits": s.aligned_hits / max(s.js_hits, 1),
        "span_start_mean": statistics.mean(aligned_starts) if aligned_starts else 0,
        "span_start_std": statistics.stdev(aligned_starts) if len(aligned_starts) > 1 else 0,
        "mean_coverage": statistics.mean(coverages) if coverages else 0,
        "median_coverage": statistics.median(coverages) if coverages else 0,
        "rows": rows,
    }


def main(args):
    try:
        from transformers import AutoTokenizer  # type: ignore
        hf_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
        def tok_fn(s):
            return hf_tok(s, add_special_tokens=False)["input_ids"]
        print("Using Qwen2.5 tokenizer")
    except Exception:
        def tok_fn(s):
            return [hash(w) & 0xFFFF for w in s.split()]
        print("Warning: using whitespace tokenizer (install transformers for exact results)")

    from benchmarks.templated_chat import generate_prompts  # type: ignore
    from benchmarks.multi_doc_summ import generate_multi_doc_workload  # type: ignore

    tc_prompts = list(generate_prompts(args.n, seed=0))
    md_items   = generate_multi_doc_workload(
        num_groups=20, docs_per_group=8,
        queries_per_group=15, docs_per_query=4, seed=42,
    )
    md_prompts = [x["prompt"] if isinstance(x, dict) else x for x in md_items[:args.n]]

    results = []
    all_rows = []
    for name, prompts in [("templated_chat", tc_prompts), ("multi_doc_summ", md_prompts)]:
        print(f"\nRunning {name} ({len(prompts)} prompts)...")
        r = run_workload(name, prompts, tok_fn)
        results.append(r)
        for row in r["rows"]:
            row["workload"] = name
            all_rows.append(row)
        print(f"  JS hits:        {r['js_hits']}/{r['total']} ({100*r['js_hit_rate']:.1f}%)")
        print(f"  Aligned hits:   {r['aligned_hits']}/{r['total']} ({100*r['aligned_hit_rate']:.1f}%)")
        print(f"  Alignment rate (of JS hits): {100*r['alignment_rate_of_hits']:.1f}%")
        print(f"  Span-start std: {r['span_start_std']:.1f} tokens")
        print(f"  Mean coverage:  {r['mean_coverage']:.1%}")

    # Save per-hit CSV
    csv_path = os.path.join(RESULTS_DIR, "matching_layer_b_hits.csv")
    if all_rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            w.writeheader()
            w.writerows(all_rows)

    # Save summary CSV
    summary_path = os.path.join(RESULTS_DIR, "matching_layer_b_summary.csv")
    summary_fields = [
        "workload", "total", "js_hits", "js_hit_rate", "aligned_hits",
        "aligned_hit_rate", "alignment_rate_of_hits",
        "span_start_mean", "span_start_std", "mean_coverage", "median_coverage",
    ]
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in summary_fields})

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {summary_path}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-n", type=int, default=300, help="Prompts per workload")
    main(p.parse_args())
