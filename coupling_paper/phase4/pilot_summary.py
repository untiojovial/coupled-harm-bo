"""Phase-4 pilot summary and the preregistered level-selection rule (PROTOCOL4.md section 4).

Rule (revised before the freeze; see PROTOCOL4.md section 4): for each candidate sigma, the median over
the 24 pilot tasks of the placebo harm h_0 = P(C_0(eta_0) - C_0(xi) > delta). 'low', 'mid', 'high' are the
candidates whose median is closest (in log ratio) to 0.03, 0.15 and 0.35 (alpha = 0.10); ties go to the
smaller sigma. The first rule (median s/delta closest to 0.5, 2, 8) is still reported: it failed because
even the smallest first-round candidate gave s/delta = 5 (D has an atom at 0 and heavy tails). Also reports
flips, overlap and timing per sigma (pilot data are excluded from confirmatory analysis).
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

import analysis4 as A4

TARGETS = {"low": 0.03, "mid": 0.15, "high": 0.35}
FIRST_RULE = {"low": 0.5, "mid": 2.0, "high": 8.0}


def main(directory, out):
    recs = [json.load(gzip.open(p, "rt")) for p in sorted(Path(directory).glob("*.json.gz"))]
    by = {}
    for r in recs:
        D = np.array(r["costs"]["local"]["0.0"]) - np.array(r["c0"])
        st = A4.per_record(r, boot=500)
        by.setdefault(r["sigma"], []).append(dict(ratio=float(D.std() / A4.DELTA), stats=st, diag=r["diagnostic"]))
    table = {}
    for s, rows in sorted(by.items()):
        table[str(s)] = dict(
            tasks=len(rows), median_s_over_delta=float(np.median([x["ratio"] for x in rows])),
            flips_any_primary=int(sum(any(x["stats"][a]["flip"] for a in A4.PRIMARY) for x in rows)),
            flips_per_arm={a: int(sum(x["stats"][a]["flip"] for x in rows)) for a in A4.GRADIENT + ("local",)},
            median_overlap={a: float(np.median([x["stats"][a]["overlap"] for x in rows])) for a in A4.GRADIENT},
            mean_placebo_h0=float(np.mean([x["stats"]["local"]["h"]["0.0"] for x in rows])),
            median_placebo_h0=float(np.median([x["stats"]["local"]["h"]["0.0"] for x in rows])),
            mean_h1_by_arm={a: float(np.mean([x["stats"][a]["h"]["1.0"] for x in rows])) for a in A4.GRADIENT},
            median_diagnostic=float(np.median([x["diag"] for x in rows])))
    chosen, first = {}, {}
    for name, target in TARGETS.items():
        chosen[name] = min(by, key=lambda s: (abs(np.log(max(table[str(s)]["median_placebo_h0"], 1e-6) / target)), s))
    for name, target in FIRST_RULE.items():
        first[name] = min(by, key=lambda s: (abs(np.log(table[str(s)]["median_s_over_delta"] / target)), s))
    res = dict(candidates=table, rule_targets=TARGETS, chosen_levels=chosen, first_rule_targets=FIRST_RULE,
               first_rule_choice=first)
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
