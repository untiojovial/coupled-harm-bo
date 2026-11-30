"""Phase 1.5b: exact check of Proposition C2e on the tree model of exact_trees.py.

PoI(rho) = P(C1(eta) < C0(xi)) + 1/2 P(C1(eta) = C0(xi)). For any exchangeable coupling,
(i) the placebo gives exactly 1/2 and (ii) |PoI(rho) - PoI(0)| <= 2 P(C1(xi) != C0(xi)).
The thresholded harm P(C1 - C0 > 0) has no such bound: its placebo value is
(1 - sum_v P(C0(xi) = v = C0(eta))) / 2, which ranges up to 1/2.
"""
import json
from pathlib import Path

import numpy as np

import exact_trees as E

OUT = Path(__file__).resolve().parent / "results"


def poi_curve(t0, t1):
    L0, L1 = E.leaves(t0), E.leaves(t1)
    out = []
    for r in E.RHO:
        s = 0.0
        for a in L0:
            for b in L1:
                if b[0] < a[0]:
                    s += E.joint(a[1], b[1], r)
                elif b[0] == a[0]:
                    s += 0.5 * E.joint(a[1], b[1], r)
        out.append(s)
    return np.array(out)


def same_world_disagreement(t0, t1):
    """P(C1(xi) != C0(xi)): both trees on the same field (rho = 1 joint)."""
    return sum(E.joint(a[1], b[1], 1.0) for a in E.leaves(t0) for b in E.leaves(t1) if a[0] != b[0])


def main():
    rng = np.random.default_rng(20261130)
    placebo_dev = 0.0
    viol = 0
    ratios = []
    harm_placebo_max = 0.0
    for i in range(300):
        t0 = E.random_tree(rng, range(E.D), int(rng.integers(1, 4)))
        pc = poi_curve(t0, t0)
        placebo_dev = max(placebo_dev, float(np.max(np.abs(pc - 0.5))))
        L0 = E.leaves(t0)
        hp = max(0.5 * (1 - sum(E.joint(a[1], b[1], r) for a in L0 for b in L0 if a[0] == b[0])) for r in (0.0,))
        harm_placebo_max = max(harm_placebo_max, hp)
        t1 = E.perturb(t0, rng) if i % 2 == 0 else E.random_tree(rng, range(E.D), 2)
        pc = poi_curve(t0, t1)
        bound = 2 * same_world_disagreement(t0, t1)
        span = float(np.max(np.abs(pc - pc[E.RHO == 0][0])))
        viol += int(span > bound + 1e-12)
        if bound > 1e-12:
            ratios.append(span / bound)
    rec = dict(placebo_poi_max_abs_dev_from_half=placebo_dev, bound_violations=viol, pairs=300,
               span_over_bound_median=float(np.median(ratios)), span_over_bound_max=float(np.max(ratios)),
               placebo_strict_harm_at_rho0_max=harm_placebo_max)
    OUT.mkdir(exist_ok=True)
    (OUT / "poi_exact.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(rec)


if __name__ == "__main__":
    main()
