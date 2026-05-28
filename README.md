# JaccardServe-Alt — Strategy B: Block-Table KV Injection

Follow-on to [JaccardServe](https://github.com/AnmolPanchal/jaccardserve), which established
the matching layer. This repo implements **Strategy B**: quality-safe KV reuse via direct
block-table injection, with no prompt reordering.

## Why Strategy A Failed

JaccardServe's Strategy A moved the matched token span to position 0 so vLLM's APC prefix
cache would fire. This achieved −44% median TTFT on templated workloads but failed Phase 3
quality validation with a **60% MAJOR-difference rate**: reordering strands the
user-specific intro in mid-context, causing the model to "complete" that fragment rather
than answer the query.

## Strategy B: Same-Position KV Reuse (Minimal Implementation)

When JaccardServe finds a match between a donor request and a new target request:

1. **Do NOT reorder tokens.** The target prompt is sent to the model exactly as written.
2. **Check position alignment.** Only reuse donor KV blocks when the matched span occupies
   the **same absolute token positions** in both donor and target (no RoPE shift required).
3. **Inject KV blocks.** Pre-populate the target's block table with the donor's physical KV
   blocks for the matched span. Prefill only the uncovered positions from scratch.

This minimal version sidesteps RoPE re-rotation entirely by restricting reuse to
same-position matches. It is sufficient to validate the quality claim (no reordering = no
semantic disruption) and measure TTFT savings on position-aligned matches.

## Relationship to JaccardServe

The matching layer (MinHash-LSH, banding config, Jaccard threshold) is **unchanged**.
This repo imports `jaccardserve` as a dependency and adds the Strategy B reuse mechanism
on top.

## Structure

```
jaccardserve_alt/
  strategy_b/
    block_injector.py      — KV block injection into vLLM block table
    position_filter.py     — Filter matches to same-position-only
    gateway_b.py           — Strategy B gateway (wraps JaccardServe matching layer)
  vllm_integration/
    engine_b.py            — vLLM engine adapter with block injection support
    ttft_benchmark_b.py    — Phase 2B: TTFT benchmark for Strategy B
  quality/
    llm_judge_harness_b.py — Phase 3B: quality validation (rerun with Strategy B)
  results/                 — Phase 2B and 3B output CSVs and summaries
  requirements.txt
```

## Status

- [ ] Phase 2B: TTFT benchmark with Strategy B
- [ ] Phase 3B: Quality validation — target ≤ 1% MAJOR-diff rate
- [ ] Head-to-head vs SemShareKV (when code is available)
