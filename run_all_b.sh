#!/usr/bin/env bash
# CPU benchmark suite for Strategy B — MinHash vs SimHash, position-aligned matching.
# Run from the jaccardserve_alt root directory.
#
# Usage:
#   bash run_all_b.sh              # default 300 prompts per workload
#   bash run_all_b.sh -n 100       # quick smoke-test
#
# Requires: numpy, (optionally) transformers, matplotlib

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

N=300
while [[ $# -gt 0 ]]; do
    case $1 in
        -n) N=$2; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

PYTHON="${PYTHON:-python}"

echo "========================================"
echo "  Strategy B CPU Benchmarks  (n=$N)"
echo "========================================"

echo ""
echo "[1/4] Matching layer — position-aligned hit rate & coverage"
$PYTHON benchmarks/matching_layer_b.py -n "$N"

echo ""
echo "[2/4] MinHash vs SimHash — aligned hit rate comparison"
$PYTHON benchmarks/minhash_vs_simhash.py

echo ""
echo "[3/4] Head-to-head — Strategy B vs SemShareKV simulator"
$PYTHON head_to_head/semsharekv_comparison_b.py

echo ""
echo "[4/4] Coverage analysis"
$PYTHON analysis/coverage_analysis.py

echo ""
echo "[5/5] Generate figures"
$PYTHON benchmarks/make_figures_b.py

echo ""
echo "========================================"
echo "  All CPU benchmarks complete"
echo "  Results: $ROOT/results/"
echo "  Figures: $ROOT/figures/"
echo "========================================"
