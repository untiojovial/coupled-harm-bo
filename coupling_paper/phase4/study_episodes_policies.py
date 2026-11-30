"""Bridge to the frozen phase-3 code for the secondary RGPE-on-P1 replication (G6).

Uses the frozen study/episodes.py Policies (same standardisation and noise as phase 3) and reads the
source and c0 of every phase-3 confirmatory P1 'nearest' record, so phase-4 RGPE episodes are paired
with the phase-3 episodes (same seeds, same worlds, same local trajectories).
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "study"))
import episodes as E3  # noqa: E402  (frozen phase-3 module)

Policies = E3.Policies
RES = HERE.parent / "results/confirmatory"


def load_phase3(out):
    tables = E3.load_tables([RES / "tables/P1"])
    jobs = []
    for p in sorted((RES / "episodes/P1").glob("*__nearest.json.gz")):
        rec = json.load(gzip.open(p, "rt"))
        if "excluded" in rec:
            continue
        jobs.append((rec["target"], rec["source"], np.asarray(tables[rec["target"]]), np.asarray(tables[rec["source"]]),
                     out, rec["c0"]))
    return jobs
