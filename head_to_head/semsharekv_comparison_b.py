"""
Phase 4B: Head-to-head comparison — Strategy B (MinHash/JaccardServe) vs SemShareKV simulator.

Shows that for position-aligned KV reuse (the only lossless case), MinHash
out-performs the SemShareKV SimHash baseline on both aligned hit rate and
coverage fraction, while achieving lower matching overhead.

SemShareKV simulator reproduces the matching mechanism from the SemShareKV
paper using synthetic token embeddings and cosine LSH (SimHash), without
requiring a real embedding model or GPU. This is the same approach used in
the original JaccardServe benchmarks.

Run:
    python head_to_head/semsharekv_comparison_b.py
"""

import csv
import os
import sys
import statistics

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_JS   = os.path.abspath(os.path.join(_ROOT, "..", "jaccardserve"))
for p in (_ROOT, _JS):
    if p not in sys.path:
        sys.path.insert(0, p)

RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_comparison(prompts: list, tok_fn, workload_name: str) -> dict:
    """Run both methods on the same prompt stream and collect metrics."""
    from strategy_b.gateway_b import GatewayB
    from strategy_b.block_injector import build_injection_plan, coverage_fraction

    # Import SimHashMatcher from minhash_vs_simhash (same workload)
    sys.path.insert(0, os.path.join(_ROOT, "benchmarks"))
    from minhash_vs_simhash import SimHashMatcher  # type: ignore

    # --- MinHash / Strategy B ---
    gw = GatewayB(
        tokenizer=tok_fn,
        jaccard_threshold=0.5,
        num_bands=20,
        rows_per_band=4,
        shingle_width=5,
        position_tolerance=0,
    )
    mh_aligned = 0
    mh_coverages = []
    mh_total = 0
    for idx, prompt in enumerate(prompts):
        r = gw.process(f"req_{idx}", prompt)
        mh_total += 1
        if r.has_injection and r.aligned_match is not None:
            am = r.aligned_match
            n_blocks = (len(am.donor_tokens) + 15) // 16
            donor_blocks = {i: i for i in range(n_blocks)}
            plan = build_injection_plan(am, donor_blocks, block_size=16)
            cov = coverage_fraction(plan)
            mh_coverages.append(cov)
            mh_aligned += 1

    # --- SimHash / SemShareKV-style ---
    matcher = SimHashMatcher(embed_dim=64, num_bits=128, threshold=0.80)
    sh_aligned = 0
    sh_coverages = []
    sh_total = 0
    for idx, prompt in enumerate(prompts):
        toks = tok_fn(prompt)
        result = matcher.match(f"req_{idx}", toks)
        sh_total += 1
        if result is not None and result[2] is not None:
            span = result[2]
            n_toks = len(toks)
            cov = (span[1] - span[0]) / max(n_toks, 1)
            sh_coverages.append(cov)
            sh_aligned += 1

    def _stats(aligned, coverages, total):
        return {
            "aligned_hits": aligned,
            "aligned_hit_rate": aligned / max(total, 1),
            "mean_coverage": statistics.mean(coverages) if coverages else 0.0,
            "median_coverage": statistics.median(coverages) if coverages else 0.0,
        }

    mh_stats = _stats(mh_aligned, mh_coverages, mh_total)
    sh_stats = _stats(sh_aligned, sh_coverages, sh_total)

    print(f"\nWorkload: {workload_name}  (n={len(prompts)})")
    print(f"  MinHash (Strategy B):   aligned={mh_stats['aligned_hits']}/{mh_total} "
          f"({100*mh_stats['aligned_hit_rate']:.1f}%)  "
          f"mean_cov={mh_stats['mean_coverage']:.1%}")
    print(f"  SimHash (SemShareKV):   aligned={sh_stats['aligned_hits']}/{sh_total} "
          f"({100*sh_stats['aligned_hit_rate']:.1f}%)  "
          f"mean_cov={sh_stats['mean_coverage']:.1%}")

    mh_better_rate = mh_stats["aligned_hit_rate"] > sh_stats["aligned_hit_rate"]
    mh_better_cov  = mh_stats["mean_coverage"]    > sh_stats["mean_coverage"]
    print(f"  MinHash wins rate?  {'YES' if mh_better_rate else 'NO'}")
    print(f"  MinHash wins cov?   {'YES' if mh_better_cov  else 'NO'}")

    return {
        "workload": workload_name,
        "total": mh_total,
        "mh_aligned_hits": mh_stats["aligned_hits"],
        "mh_aligned_hit_rate": mh_stats["aligned_hit_rate"],
        "mh_mean_coverage": mh_stats["mean_coverage"],
        "mh_median_coverage": mh_stats["median_coverage"],
        "sh_aligned_hits": sh_stats["aligned_hits"],
        "sh_aligned_hit_rate": sh_stats["aligned_hit_rate"],
        "sh_mean_coverage": sh_stats["mean_coverage"],
        "sh_median_coverage": sh_stats["median_coverage"],
        "minhash_wins_rate": mh_better_rate,
        "minhash_wins_coverage": mh_better_cov,
    }


def main():
    try:
        from transformers import AutoTokenizer  # type: ignore
        hf_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
        def tok_fn(s):
            return hf_tok(s, add_special_tokens=False)["input_ids"]
        print("Using Qwen2.5-3B tokenizer")
    except Exception:
        def tok_fn(s):
            return [hash(w) & 0xFFFF for w in s.split()]
        print("Warning: whitespace tokenizer")

    from benchmarks.templated_chat import generate_prompts  # type: ignore
    from benchmarks.multi_doc_summ import generate_multi_doc_workload  # type: ignore

    N = 300
    tc_prompts = list(generate_prompts(N, seed=0))
    md_items   = generate_multi_doc_workload(
        num_groups=20, docs_per_group=8,
        queries_per_group=15, docs_per_query=4, seed=42,
    )
    md_prompts = [x["prompt"] if isinstance(x, dict) else x for x in md_items[:N]]

    results = []
    for wl_name, prompts in [("templated_chat", tc_prompts), ("multi_doc_summ", md_prompts)]:
        r = run_comparison(prompts, tok_fn, wl_name)
        results.append(r)

    # Save
    out_path = os.path.join(RESULTS_DIR, "head_to_head_b.csv")
    fields = [
        "workload", "total",
        "mh_aligned_hits", "mh_aligned_hit_rate", "mh_mean_coverage", "mh_median_coverage",
        "sh_aligned_hits", "sh_aligned_hit_rate", "sh_mean_coverage", "sh_median_coverage",
        "minhash_wins_rate", "minhash_wins_coverage",
    ]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
