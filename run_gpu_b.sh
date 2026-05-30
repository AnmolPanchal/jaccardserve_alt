#!/usr/bin/env bash
# GPU benchmark suite for Strategy B — TTFT projection and quality validation.
# Must be run in WSL2 with vLLM installed and CUDA available.
#
# Prerequisites (WSL2):
#   source ~/venv_jaccardserve/bin/activate
#   export VLLM_USE_FLASHINFER_SAMPLER=0
#   export HF_TOKEN=<your token>          # set in ~/.bashrc, not committed
#
# Usage:
#   bash run_gpu_b.sh                          # defaults
#   bash run_gpu_b.sh --workload multi_doc_summ --num-requests 150

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

WORKLOAD="templated_chat"
NUM_REQUESTS=200
MODEL="Qwen/Qwen2.5-3B-Instruct"

while [[ $# -gt 0 ]]; do
    case $1 in
        --workload)      WORKLOAD=$2;      shift 2 ;;
        --num-requests)  NUM_REQUESTS=$2;  shift 2 ;;
        --model)         MODEL=$2;         shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

PYTHON="${PYTHON:-python}"

echo "========================================"
echo "  Strategy B GPU Benchmarks"
echo "  Workload:     $WORKLOAD"
echo "  Requests:     $NUM_REQUESTS"
echo "  Model:        $MODEL"
echo "========================================"

echo ""
echo "[1/2] Phase 2B — TTFT benchmark (baseline vs projected Strategy B)"
$PYTHON vllm_integration/ttft_benchmark_b.py \
    --workload "$WORKLOAD" \
    --num-requests "$NUM_REQUESTS" \
    --model "$MODEL"

echo ""
echo "[2/2] Phase 3B — Quality validation (lossless check, target ≤1% MAJOR)"
$PYTHON quality/llm_judge_harness_b.py \
    --phase generate \
    --workload "$WORKLOAD" \
    --num-requests 50 \
    --gen-model "$MODEL"

$PYTHON quality/llm_judge_harness_b.py \
    --phase judge \
    --judge-model "Qwen/Qwen2.5-7B-Instruct"

echo ""
echo "[3/2] Re-run figures (now includes GPU TTFT data)"
$PYTHON benchmarks/make_figures_b.py

echo ""
echo "========================================"
echo "  GPU benchmarks complete"
echo "  TTFT results:    results/ttft_b_${WORKLOAD}_per_request.csv"
echo "  Quality summary: results/phase3b_summary.md"
echo "  Figures:         figures/"
echo "========================================"
