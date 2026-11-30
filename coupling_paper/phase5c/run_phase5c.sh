#!/usr/bin/env bash
# Phase-5c confirmatory pipeline (PROTOCOL5C.md section 10). Usage: bash run_phase5c.sh <python> <corpus-cache>
# Blocks are restartable (finished datasets are cached); each stays under ~1 h of wall clock with 4 workers.
set -euo pipefail
PY=$1; CACHE=$2
cd "$(dirname "$0")/.."
sha256sum -c phase5c/FROZEN_CODE5C.sha256 --quiet
sha256sum -c study/FROZEN_CODE.sha256 --quiet
cd phase5c
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" tables_test.py P1 confirmatory --cache "$CACHE"
"$PY" tables_test.py P3 confirmatory --cache "$CACHE"
"$PY" episodes5c.py P1 confirmatory
"$PY" episodes5c.py P3 confirmatory
"$PY" band30.py confirmatory
"$PY" analysis5c.py confirmatory ../results/phase5c/confirmatory/analysis5c.json
