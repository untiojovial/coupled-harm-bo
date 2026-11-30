"""EXPLORATORY (not preregistered; written after seeing G8). Usefulness of the M-lemma as a diagnostic on P1.

The refutation criterion was stated before the phase-4 data were seen: the lemma is useless as a diagnostic if the
bound is rarely below the margin |h(0) - alpha|, or if within an arm it barely explains the variation. For each
arm: median P_0(M > 0) (the bound at rho = 1), number of datasets whose bound at rho = 1 is below the margin
(which would certify 'no flip' from rho = 0 runs alone), and within-arm Spearman of E_0[M] against h(0) and
against |h(1) - h(0)|.
Usage: python exploratory_m.py OUT.json
"""
import json
import sys

import numpy as np
from scipy.stats import spearmanr

import analysis4 as A4
import analysis_real as R

ALPHA = 0.10


def main(out):
    new = R.load(R.RES / "phase4/confirmatory/real")
    old = R.load(R.RES / "confirmatory/episodes/P1")
    res = {}
    for arm in ("local", "transfer", "icm", "icm_0.25", "icm_0.1", "rgpe"):
        em, h0, shift, pm, certified = [], [], [], [], 0
        for k, rec in new.items():
            src = rec if arm in rec["costs"] else old[k]
            c0, M = np.array(rec["c0"]), np.array(rec["M0"][arm])
            a = float(np.mean(np.array(src["costs"][arm]["0.0"]) - c0 > A4.DELTA))
            b = float(np.mean(np.array(src["costs"][arm]["1.0"]) - c0 > A4.DELTA))
            em.append(M.mean()); h0.append(a); shift.append(abs(b - a)); pm.append(float(np.mean(M > 0)))
            certified += pm[-1] < abs(a - ALPHA)
        res[arm] = dict(datasets=len(em), median_P_M_positive=float(np.median(pm)), median_EM=float(np.median(em)),
                        bound_at_1_below_margin=int(certified),
                        spearman_EM_h0=float(spearmanr(em, h0).statistic),
                        spearman_EM_abs_shift=float(spearmanr(em, shift).statistic))
    res["note"] = "exploratory, written after G8 was seen"
    with open(out, "w") as fh:
        fh.write(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
