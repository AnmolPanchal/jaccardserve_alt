"""
Phase 2B — TTFT benchmark for Strategy B.

Measures baseline TTFT (full prefill, no KV reuse) for the workload, then
uses GatewayB to identify position-aligned matches and computes the projected
Strategy B TTFT for those requests.

Why projected and not measured:
  Real Strategy B TTFT requires vLLM block-table injection — pre-populating a
  target request's block table with donor physical blocks before prefill, so
  that vLLM only runs prefill on the uncovered positions. That requires patching
  vLLM's block allocator and is left for a subsequent implementation step.

  The projection is based on the measured coverage_fraction per matched request:
      projected_ttft = baseline_ttft × (1 - coverage_fraction)
  This is valid because prefill time scales approximately linearly with the number
  of tokens that require computation. The projection is labeled clearly throughout.

Run in WSL2 (requires vLLM, CUDA):
    cd /home/anmol
    source venv_jaccardserve/bin/activate
    export VLLM_USE_FLASHINFER_SAMPLER=0
    python /mnt/c/Users/anmol/.local/bin/jaccardserve_alt/vllm_integration/ttft_benchmark_b.py \\
        --workload templated_chat \\
        --num-requests 200 \\
        --model Qwen/Qwen2.5-3B-Instruct
"""

import argparse
import csv
import os
import sys
import time
import statistics

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

# Path setup: jaccardserve_alt root
_ALT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ALT_ROOT not in sys.path:
    sys.path.insert(0, _ALT_ROOT)
# jaccardserve sibling
_JS_ROOT = os.path.abspath(os.path.join(_ALT_ROOT, "..", "jaccardserve"))
if os.path.isdir(_JS_ROOT) and _JS_ROOT not in sys.path:
    sys.path.insert(0, _JS_ROOT)

RESULTS_DIR = os.path.join(_ALT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _build_workload(name: str, n: int):
    if name == "multi_doc_summ":
        from benchmarks.multi_doc_summ import generate_multi_doc_workload  # type: ignore
        items = generate_multi_doc_workload(
            num_groups=20, docs_per_group=8,
            queries_per_group=15, docs_per_query=4, seed=42,
        )
        return [x["prompt"] if isinstance(x, dict) else x for x in items[:n]]
    else:
        from benchmarks.templated_chat import generate_prompts  # type: ignore
        return list(generate_prompts(n, seed=0))


def stats(values: list) -> dict:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    return {
        "median_ms": statistics.median(s),
        "p99_ms":    s[int(0.99 * n)],
        "mean_ms":   statistics.mean(s),
        "min_ms":    s[0],
        "max_ms":    s[-1],
        "n":         n,
    }


def run_benchmark(args):
    from vllm import LLM, SamplingParams  # type: ignore

    workload = _build_workload(args.workload, args.num_requests)
    print(f"Workload: {args.workload}  Requests: {len(workload)}")

    print("Loading model...")
    llm = LLM(
        model=args.model,
        enable_prefix_caching=False,   # Strategy B bypasses APC
        gpu_memory_utilization=0.88,
        enforce_eager=True,
        disable_log_stats=True,
    )
    params = SamplingParams(max_tokens=1, temperature=0.0)   # TTFT only

    hf_tok = llm.get_tokenizer()
    def tok_fn(s: str) -> list:
        return hf_tok(s, add_special_tokens=False)["input_ids"]

    # Warmup
    print("Warming up Triton JIT...")
    llm.generate("warmup", params)

    from strategy_b.gateway_b import GatewayB
    from strategy_b.block_injector import build_injection_plan, coverage_fraction

    gateway = GatewayB(
        tokenizer=tok_fn,
        jaccard_threshold=args.jaccard_threshold,
        num_bands=20,
        rows_per_band=4,
        shingle_width=5,
        position_tolerance=0,
    )

    per_request_rows = []
    baseline_ttfts = []
    projected_b_ttfts = []
    coverage_fractions = []

    print(f"Running {len(workload)} requests...")
    for idx, prompt in enumerate(workload):
        rid = f"req_{idx}"

        # Run gateway to check for aligned match
        gw_result = gateway.process(rid, prompt)
        token_ids  = gw_result.target_tokens

        # Measure baseline TTFT (full prefill, no reuse)
        t0 = time.perf_counter()
        llm.generate([{"prompt_token_ids": token_ids}], params)
        baseline_ms = (time.perf_counter() - t0) * 1000.0

        baseline_ttfts.append(baseline_ms)

        # Compute projected Strategy B TTFT
        cov = 0.0
        projected_ms = baseline_ms
        if gw_result.has_injection and gw_result.aligned_match is not None:
            am = gw_result.aligned_match
            n_blocks = (len(am.donor_tokens) + 15) // 16
            donor_blocks = {i: i for i in range(n_blocks)}
            plan = build_injection_plan(am, donor_blocks, block_size=16)
            cov = coverage_fraction(plan)
            projected_ms = baseline_ms * (1.0 - cov)
            projected_b_ttfts.append(projected_ms)
            coverage_fractions.append(cov)

        per_request_rows.append({
            "idx": idx,
            "n_tokens": len(token_ids),
            "has_aligned_match": gw_result.has_injection,
            "jaccard": f"{gw_result.aligned_match.jaccard:.4f}" if gw_result.aligned_match else "",
            "span_start": gw_result.aligned_match.span_start if gw_result.aligned_match else "",
            "span_end": gw_result.aligned_match.span_end if gw_result.aligned_match else "",
            "coverage_fraction": f"{cov:.4f}",
            "baseline_ttft_ms": f"{baseline_ms:.2f}",
            "projected_strategyb_ttft_ms": f"{projected_ms:.2f}",
        })

        if (idx + 1) % 20 == 0:
            print(f"  {idx+1}/{len(workload)}  "
                  f"aligned_hits={gateway.stats.aligned_hits}  "
                  f"baseline_median={statistics.median(baseline_ttfts):.1f}ms")

    # Save per-request CSV
    csv_path = os.path.join(RESULTS_DIR, f"ttft_b_{args.workload}_per_request.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per_request_rows[0].keys())
        w.writeheader()
        w.writerows(per_request_rows)

    # Compute summary stats
    gw  = gateway.stats
    b_stats  = stats(baseline_ttfts)
    pb_stats = stats(projected_b_ttfts) if projected_b_ttfts else {}
    mean_cov = sum(coverage_fractions) / len(coverage_fractions) if coverage_fractions else 0.0

    aligned_rate = gw.aligned_hits / max(gw.total, 1)

    summary = f"""# Phase 2B — Strategy B TTFT Benchmark

**Date**: {time.strftime('%Y-%m-%d')}
**Model**: {args.model}
**Workload**: {args.workload}
**Requests**: {len(workload)}
**vLLM APC**: disabled (Strategy B bypasses APC)

## Gateway Statistics

| Metric | Value |
|--------|-------|
| Total requests | {gw.total} |
| JaccardServe hits | {gw.js_hits} ({100*gw.js_hits/max(gw.total,1):.1f}%) |
| Position-aligned hits | {gw.aligned_hits} ({100*aligned_rate:.1f}%) |
| Not aligned / miss | {gw.misses} ({100*gw.misses/max(gw.total,1):.1f}%) |
| Mean coverage fraction (aligned) | {mean_cov:.3f} |

## TTFT Results

| Metric | Baseline (no reuse) | Projected Strategy B |
|--------|--------------------|--------------------|
| Median TTFT (ms) | {b_stats.get('median_ms', 0):.2f} | {pb_stats.get('median_ms', 0):.2f} |
| p99 TTFT (ms) | {b_stats.get('p99_ms', 0):.2f} | {pb_stats.get('p99_ms', 0):.2f} |
| Mean TTFT (ms) | {b_stats.get('mean_ms', 0):.2f} | {pb_stats.get('mean_ms', 0):.2f} |
| N requests | {b_stats.get('n', 0)} | {pb_stats.get('n', 0)} (aligned hits only) |

Projected Strategy B TTFT = baseline_ttft × (1 − coverage_fraction).
Coverage fraction is the fraction of target tokens covered by fully-aligned
donor blocks (block boundaries fit within the matched span).

## Interpretation

- Aligned hit rate {100*aligned_rate:.1f}%: fraction of requests that get a
  position-aligned match and would benefit from Strategy B block injection.
- Mean coverage {mean_cov:.1%}: fraction of prefill that block injection would skip.
- Projected savings: −{100*(1 - pb_stats.get('median_ms',b_stats.get('median_ms',1))/max(b_stats.get('median_ms',1),1e-9)):.1f}% median TTFT on aligned requests.

## Files

- `results/ttft_b_{args.workload}_per_request.csv` — per-request data
- `results/phase2b_summary.md` — this file
"""

    summary_path = os.path.join(RESULTS_DIR, "phase2b_summary.md")
    with open(summary_path, "w") as f:
        f.write(summary)

    print("\n" + "=" * 60)
    print("PHASE 2B — STRATEGY B TTFT RESULTS")
    print("=" * 60)
    print(f"  Requests:          {len(workload)}")
    print(f"  JS hits:           {gw.js_hits} ({100*gw.js_hits/max(gw.total,1):.1f}%)")
    print(f"  Aligned hits:      {gw.aligned_hits} ({100*aligned_rate:.1f}%)")
    print(f"  Mean coverage:     {mean_cov:.1%}")
    print(f"  Baseline median:   {b_stats.get('median_ms',0):.2f} ms")
    if pb_stats:
        pct = 100*(1-pb_stats['median_ms']/b_stats['median_ms'])
        print(f"  Projected B med:   {pb_stats['median_ms']:.2f} ms  (−{pct:.1f}%)")
    print(f"\nResults saved to {RESULTS_DIR}")


def main():
    p = argparse.ArgumentParser(description="Phase 2B: Strategy B TTFT benchmark")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--workload", default="templated_chat",
                   choices=["templated_chat", "multi_doc_summ"])
    p.add_argument("--num-requests", type=int, default=200)
    p.add_argument("--jaccard-threshold", type=float, default=0.5)
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
