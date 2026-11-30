#!/usr/bin/env bash
# Phase-5 confirmatory pipeline (PROTOCOL5.md section 12). Run from coupling_paper/phase5/.
# Each block stays under ~1.5 h of wall clock with 4 workers; blocks are restartable (finished datasets are cached).
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c phase5/FROZEN_CODE5.sha256 --quiet
sha256sum -c study/FROZEN_CODE.sha256 --quiet
cd phase5
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python validate_trees.py p5-trees-confirmatory ../results/phase5/confirmatory/trees.json
python episodes5.py confirmatory --panel P1 --chunk 0 --nchunks 2
python episodes5.py confirmatory --panel P1 --chunk 1 --nchunks 2
python episodes5.py confirmatory --panel P3
python prg.py confirmatory --panel P1
python prg.py confirmatory --panel P3
python analysis5.py confirmatory ../results/phase5/confirmatory/analysis5.json --trees ../results/phase5/confirmatory/trees.json
