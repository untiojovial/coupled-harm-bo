#!/usr/bin/env bash
# Phase 3: run the frozen confirmatory study end to end (PROTOCOL.md section 11).
# Usage: bash run_confirmatory.sh <python> <corpus-cache>
set -euo pipefail
PY=$1; CACHE=$2
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=../results/confirmatory
for P in P1 P3 P2; do
    "$PY" tables.py "$P" --cache "$CACHE" --out "$R/tables/$P" --subset confirmatory
    "$PY" episodes.py "$P" --tables "$R/tables/$P" --out "$R/episodes/$P" --subset confirmatory
    "$PY" analysis.py "$R/episodes/$P" --out "$R/analysis_$P.json"
done
# artificial controls in the P1 space, sources drawn from the confirmatory P1 set
"$PY" tables.py P1 --cache "$CACHE" --out "$R/tables/P1_artificial" --subset artificial
"$PY" episodes.py P1 --tables "$R/tables/P1_artificial" "$R/tables/P1" --out "$R/episodes/P1_artificial" --subset artificial
"$PY" analysis.py "$R/episodes/P1_artificial" --out "$R/analysis_P1_artificial.json"
