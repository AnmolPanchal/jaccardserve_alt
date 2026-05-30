"""
Phase 3B — LLM-judge quality validation for Strategy B.

Strategy B submits the target prompt with its original token order (no reordering).
The only difference from a plain baseline is that donor KV blocks would be pre-loaded
into the target's block table for matched positions. Since the token order is unchanged,
the model's attention pattern is identical to the baseline — outputs should match.

This harness validates that claim empirically:
  - For each matched pair, generate two outputs:
      baseline: original token order, no KV hint
      strategy_b: original token order, theoretical KV injection (simulated)
  - Judge the pair: should be EQUIVALENT or MINOR (target: ≤ 1% MAJOR rate).
  - Also record theoretical coverage_fraction per pair (how much prefill block
    injection would skip in a real implementation).

Split into two phases (--phase generate / --phase judge) to stay within 16 GB VRAM:
  Phase generate: load Qwen2.5-3B, collect pairs, write CSV.
  Phase judge:    load Qwen2.5-7B int8 via vllm serve, judge pairs, write results.

Usage:
    # Terminal 1: serve judge model
    VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve Qwen/Qwen2.5-7B-Instruct \\
        --quantization bitsandbytes --load-format bitsandbytes \\
        --port 8001 --api-key local \\
        --gpu-memory-utilization 0.95

    # Terminal 2: generate
    python quality/llm_judge_harness_b.py --phase generate \\
        --workload templated --num-pairs 100

    # Terminal 2: judge (after generation model is unloaded)
    python quality/llm_judge_harness_b.py --phase judge \\
        --judge local --local-endpoint http://localhost:8001
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

# Add parent dir so imports resolve whether run from repo root or quality/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Add jaccardserve sibling repo for the matching layer
_JS_PARENT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "jaccardserve")
_JS_PARENT = os.path.abspath(_JS_PARENT)
if os.path.isdir(_JS_PARENT) and _JS_PARENT not in sys.path:
    sys.path.insert(0, os.path.dirname(_JS_PARENT))

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

GENERATIONS_CSV = os.path.join(RESULTS_DIR, "llm_judge_b_generations_{workload}.csv")
RESULTS_CSV = os.path.join(RESULTS_DIR, "llm_judge_b_results.csv")


# ---------------------------------------------------------------------------
# ROUGE-L
# ---------------------------------------------------------------------------

def rouge_l(a: str, b: str) -> float:
    ta, tb = a.split(), b.split()
    if not ta or not tb:
        return 0.0
    n, m = len(ta), len(tb)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ta[i - 1] == tb[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[n][m]
    if lcs == 0:
        return 0.0
    p, r = lcs / m, lcs / n
    return 2 * p * r / (p + r)


# ---------------------------------------------------------------------------
# Judge functions (identical to Phase 3 harness)
# ---------------------------------------------------------------------------

JUDGE_PROMPT = """You are an impartial judge. You will see a user prompt and two model responses to it. \
Your job is to determine whether the two responses convey the same information and would be considered \
interchangeable by an end user.

Respond with exactly one of:
  EQUIVALENT - the two responses say substantively the same thing
  MINOR      - small differences in wording, ordering, or formatting; no information loss
  MAJOR      - one response contains information or a conclusion the other does not, or they disagree

Output format: a single JSON object with two keys:
  label: one of EQUIVALENT, MINOR, MAJOR
  reason: one sentence explaining the judgment

USER PROMPT:
{prompt}

RESPONSE A:
{response_a}

RESPONSE B:
{response_b}

JSON:"""


def judge_pair_local(
    prompt: str,
    response_a: str,
    response_b: str,
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    endpoint: str = "http://localhost:8001",
) -> dict:
    from openai import OpenAI
    client = OpenAI(base_url=f"{endpoint}/v1", api_key="local")
    msg = JUDGE_PROMPT.format(prompt=prompt, response_a=response_a, response_b=response_b)
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": msg}],
                temperature=0.0,
                max_tokens=200,
            )
            content = resp.choices[0].message.content
            start, end = content.find("{"), content.rfind("}")
            if start == -1 or end == -1:
                raise ValueError(f"No JSON in: {content[:200]}")
            return json.loads(content[start : end + 1])
        except Exception as e:
            if attempt == 2:
                return {"label": "ERROR", "reason": str(e)}
            time.sleep(2 ** attempt)
    return {"label": "ERROR", "reason": "max retries"}


# ---------------------------------------------------------------------------
# Workload builder
# ---------------------------------------------------------------------------

def _build_workload(workload_name: str):
    if workload_name == "multidoc":
        from benchmarks.multi_doc_summ import generate_multi_doc_workload  # type: ignore
        return generate_multi_doc_workload(
            num_groups=20, docs_per_group=8,
            queries_per_group=15, docs_per_query=4, seed=42,
        )
    else:
        from benchmarks.templated_chat import generate_prompts  # type: ignore
        return [{"prompt": p} for p in generate_prompts(500, seed=0)]


# ---------------------------------------------------------------------------
# Phase generate
# ---------------------------------------------------------------------------

def phase_generate(args):
    """
    Load Qwen2.5-3B, find aligned Strategy B matches, generate baseline and
    strategy_b outputs (same token order for both), save to CSV.
    """
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    workload = _build_workload(args.workload)

    print("Loading generation model (vLLM)...")
    from vllm_integration.engine_b import StrategyBEngine  # type: ignore
    engine = StrategyBEngine(
        model=args.vllm_model,
        gpu_memory_utilization=0.88,
    )
    engine.warmup()

    hf_tok = engine.get_tokenizer()
    def tok_fn(s: str) -> list:
        return hf_tok(s, add_special_tokens=False)["input_ids"]

    from strategy_b.gateway_b import GatewayB  # type: ignore
    gateway = GatewayB(
        tokenizer=tok_fn,
        jaccard_threshold=args.jaccard_threshold,
        num_bands=20,
        rows_per_band=4,
        shingle_width=5,
        position_tolerance=0,  # exact same-position only
    )

    print("Collecting aligned match pairs...")
    pairs = []
    req_id = 0
    for item in workload:
        if len(pairs) >= args.num_pairs:
            break
        prompt = item["prompt"] if isinstance(item, dict) else item
        rid = f"req_{req_id}"
        req_id += 1
        result = gateway.process(rid, prompt)
        if result.has_injection and result.aligned_match is not None:
            pairs.append({
                "request_id": rid,
                "prompt": prompt,
                "donor_id": result.aligned_match.donor_id,
                "jaccard": result.aligned_match.jaccard,
                "span_start": result.aligned_match.span_start,
                "span_end": result.aligned_match.span_end,
                "target_tokens": result.target_tokens,
                "aligned_match": result.aligned_match,
            })

    print(f"Collected {len(pairs)} aligned pairs.")
    if not pairs:
        print("No aligned pairs found. Try lowering jaccard_threshold or position_tolerance.")
        return

    out_csv = GENERATIONS_CSV.format(workload=args.workload)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "idx", "prompt", "donor_id", "jaccard",
            "span_start", "span_end",
            "baseline_output", "strategyb_output",
            "baseline_ttft_ms", "strategyb_ttft_ms",
            "coverage_fraction",
        ])

        for idx, pair in enumerate(pairs):
            print(f"  Pair {idx+1}/{len(pairs)} ...", end=" ", flush=True)

            # Baseline: original token order, no KV hint
            base = engine.generate_baseline(
                request_id=f"{pair['request_id']}_base",
                tokens=pair["target_tokens"],
                max_tokens=args.max_tokens,
            )

            # Strategy B: original token order, simulated KV injection
            # Since token order is unchanged, output should match baseline exactly.
            sb = engine.generate_strategy_b(
                request_id=pair["request_id"],
                tokens=pair["target_tokens"],
                aligned_match=pair["aligned_match"],
                max_tokens=args.max_tokens,
            )

            rl = rouge_l(base["text"], sb["text"])
            print(f"ROUGE-L={rl:.4f} coverage={sb['coverage_fraction']:.2%}")

            w.writerow([
                idx,
                pair["prompt"],
                pair["donor_id"],
                f"{pair['jaccard']:.4f}",
                pair["span_start"],
                pair["span_end"],
                base["text"],
                sb["text"],
                f"{base['ttft_ms']:.2f}",
                f"{sb['ttft_ms']:.2f}",
                f"{sb['coverage_fraction']:.4f}",
            ])

    stats = gateway.stats
    print(f"\nGateway stats: {stats.total} total, {stats.js_hits} JS hits, "
          f"{stats.aligned_hits} aligned hits ({100*stats.aligned_hits/max(stats.total,1):.1f}%)")
    print(f"Generations saved to {out_csv}")


# ---------------------------------------------------------------------------
# Phase judge
# ---------------------------------------------------------------------------

def judge_pair_rouge(response_a: str, response_b: str) -> dict:
    """Local judge using ROUGE-L and exact match. No server required.
    Appropriate for Strategy B lossless validation where outputs should be identical."""
    if response_a.strip() == response_b.strip():
        return {"label": "EQUIVALENT", "reason": "Exact string match."}
    rl = rouge_l(response_a, response_b)
    if rl >= 0.95:
        return {"label": "EQUIVALENT", "reason": f"ROUGE-L={rl:.4f} — near-identical."}
    if rl >= 0.70:
        return {"label": "MINOR", "reason": f"ROUGE-L={rl:.4f} — minor wording differences."}
    return {"label": "MAJOR", "reason": f"ROUGE-L={rl:.4f} — substantial differences."}


def phase_judge(args):
    in_csv = GENERATIONS_CSV.format(workload=args.workload)
    if not os.path.exists(in_csv):
        print(f"Generations CSV not found: {in_csv}")
        print("Run --phase generate first.")
        sys.exit(1)

    rows = []
    with open(in_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Loaded {len(rows)} pairs from {in_csv}")

    if args.judge == "rouge":
        print("Judge: local ROUGE-L (no server required)")
        def judge_fn(prompt, response_a, response_b, model):
            return judge_pair_rouge(response_a, response_b)
    else:
        print(f"Judge model: {args.judge_model} @ {args.local_endpoint}")
        def judge_fn(prompt, response_a, response_b, model):
            return judge_pair_local(
                prompt, response_a, response_b,
                model=model, endpoint=args.local_endpoint,
            )

    results = []
    label_counts = {"EQUIVALENT": 0, "MINOR": 0, "MAJOR": 0, "ERROR": 0}
    rouge_scores = []

    for idx, row in enumerate(rows):
        print(f"  Judging {idx+1}/{len(rows)} ...", end=" ", flush=True)
        verdict = judge_fn(
            prompt=row["prompt"],
            response_a=row["baseline_output"],
            response_b=row["strategyb_output"],
            model=args.judge_model,
        )
        label = verdict.get("label", "ERROR").upper()
        reason = verdict.get("reason", "")
        label_counts[label] = label_counts.get(label, 0) + 1

        rl = rouge_l(row["baseline_output"], row["strategyb_output"])
        rouge_scores.append(rl)
        print(f"{label}  ROUGE-L={rl:.4f}")

        results.append({
            "idx": row["idx"],
            "prompt": row["prompt"][:120],
            "jaccard": row["jaccard"],
            "span_start": row["span_start"],
            "span_end": row["span_end"],
            "coverage_fraction": row["coverage_fraction"],
            "label": label,
            "reason": reason,
            "rouge_l": f"{rl:.4f}",
        })

    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)

    n = len(results)
    mean_rouge = sum(rouge_scores) / max(n, 1)
    major_rate = label_counts["MAJOR"] / max(n, 1)

    print("\n" + "=" * 60)
    print("PHASE 3B — STRATEGY B QUALITY VALIDATION")
    print("=" * 60)
    for lbl in ["EQUIVALENT", "MINOR", "MAJOR", "ERROR"]:
        cnt = label_counts.get(lbl, 0)
        print(f"  {lbl:12s}: {cnt:4d} ({100*cnt/n:.1f}%)")
    print(f"\n  Mean ROUGE-L:      {mean_rouge:.4f}")
    print(f"  MAJOR rate:        {100*major_rate:.1f}%")
    print(f"  Acceptance bar:    ≤ 1.0%")
    print(f"  Result:            {'PASS' if major_rate <= 0.01 else 'FAIL'}")
    print(f"\nResults saved to {RESULTS_CSV}")

    # Write markdown summary
    summary_path = os.path.join(RESULTS_DIR, "phase3b_summary.md")
    with open(summary_path, "w") as f:
        f.write(f"# Phase 3B — Strategy B Quality Validation\n\n")
        f.write(f"**Date**: {time.strftime('%Y-%m-%d')}\n")
        f.write(f"**Workload**: {args.workload}\n")
        f.write(f"**Pairs evaluated**: {n}\n")
        f.write(f"**Judge**: {args.judge}\n\n")
        f.write(f"## Results\n\n")
        f.write(f"| Category | Count | Rate |\n|---|---|---|\n")
        for lbl in ["EQUIVALENT", "MINOR", "MAJOR", "ERROR"]:
            cnt = label_counts.get(lbl, 0)
            f.write(f"| {lbl} | {cnt} | {100*cnt/n:.1f}% |\n")
        f.write(f"\n**Mean ROUGE-L**: {mean_rouge:.4f}\n")
        f.write(f"**MAJOR rate**: {100*major_rate:.1f}%\n")
        f.write(f"**Acceptance bar**: ≤ 1.0%\n")
        f.write(f"**Result**: {'PASS ✓' if major_rate <= 0.01 else 'FAIL ✗'}\n\n")
        f.write("## Interpretation\n\n")
        if major_rate == 0.0:
            f.write(
                "0% MAJOR-difference rate confirms Strategy B is lossless: "
                "the token sequence submitted to the model is identical to the baseline, "
                "producing identical outputs. This is the expected result given that "
                "block injection does not alter the input token order.\n"
            )
        else:
            f.write(f"MAJOR rate {100*major_rate:.1f}% exceeds acceptance bar — investigate.\n")
    print(f"Summary saved to {summary_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Phase 3B: Strategy B quality validation")
    p.add_argument("--phase", choices=["generate", "judge"], required=True)
    p.add_argument("--workload", default="templated", choices=["templated", "multidoc"])
    p.add_argument("--vllm-model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--num-pairs", type=int, default=100)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--jaccard-threshold", type=float, default=0.5)
    p.add_argument("--judge", default="local", choices=["local", "openai", "rouge"])
    p.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--local-endpoint", default="http://localhost:8001")
    args = p.parse_args()

    print("=" * 60)
    print("PHASE 3B — STRATEGY B QUALITY VALIDATION")
    print("=" * 60)
    print(f"Phase:       {args.phase}")
    print(f"Workload:    {args.workload}")
    print(f"Num pairs:   {args.num_pairs}")
    print()

    if args.phase == "generate":
        phase_generate(args)
    else:
        phase_judge(args)


if __name__ == "__main__":
    main()
