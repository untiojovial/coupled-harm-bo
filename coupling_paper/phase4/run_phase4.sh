#!/usr/bin/env bash
# Phase 4: frozen confirmatory runs (PROTOCOL4.md section 10). Usage: bash run_phase4.sh <python>
set -euo pipefail
PY=$1
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=../results/phase4/confirmatory
for K in 0 1 2 3; do "$PY" episodes4.py confirmatory --out "$R/episodes" --chunk $K --nchunks 4; done
"$PY" episodes4.py real --out "$R/real"
"$PY" episodes4.py global --out "$R/global"
"$PY" analysis4.py "$R/episodes" --out "$R/analysis4.json" --stage confirmatory
"$PY" analysis_real.py --rgpe "$R/real" --global-split "$R/global" --out "$R/analysis_real.json"
