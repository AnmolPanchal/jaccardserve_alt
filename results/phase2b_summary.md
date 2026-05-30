# Phase 2B — Strategy B TTFT Benchmark

**Date**: 2026-05-28
**Model**: Qwen/Qwen2.5-3B-Instruct
**Workload**: templated_chat
**Requests**: 200
**vLLM APC**: disabled (Strategy B bypasses APC)

## Gateway Statistics

| Metric | Value |
|--------|-------|
| Total requests | 200 |
| JaccardServe hits | 191 (95.5%) |
| Position-aligned hits | 71 (35.5%) |
| Not aligned / miss | 129 (64.5%) |
| Mean coverage fraction (aligned) | 0.621 |

## TTFT Results

| Metric | Baseline (no reuse) | Projected Strategy B |
|--------|--------------------|--------------------|
| Median TTFT (ms) | 19.55 | 6.56 |
| p99 TTFT (ms) | 47.16 | 12.51 |
| Mean TTFT (ms) | 18.52 | 6.93 |
| N requests | 200 | 71 (aligned hits only) |

Projected Strategy B TTFT = baseline_ttft × (1 − coverage_fraction).
Coverage fraction is the fraction of target tokens covered by fully-aligned
donor blocks (block boundaries fit within the matched span).

## Interpretation

- Aligned hit rate 35.5%: fraction of requests that get a
  position-aligned match and would benefit from Strategy B block injection.
- Mean coverage 62.1%: fraction of prefill that block injection would skip.
- Projected savings: −66.5% median TTFT on aligned requests.

## Files

- `results/ttft_b_templated_chat_per_request.csv` — per-request data
- `results/phase2b_summary.md` — this file
