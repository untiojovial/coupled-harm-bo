"""Phase 1 addendum: Theorem A.2 for discrete noise fields (the real-HPO noise model).

In HPO the noise of configuration x is which validation split r(x) in {1..R} it receives.
The world is the field r = (r_x) with i.i.d. uniform coordinates. The analogue of the
Ornstein-Uhlenbeck coupling is the Bonami-Beckner noise operator: eta_x = r_x with
probability rho, otherwise a fresh uniform draw (rho in [0,1]). With the Efron-Stein
(Hoeffding) decomposition f = sum_S f_S, T_rho f = sum_S rho^|S| f_S, hence

    h(rho) = sum_S rho^|S| sum_v <(a_v)_S, (b_v)_S>,

a polynomial of degree <= d. The same consequences follow: |h(rho)-h(0)| <= rho*B with B
from marginals, placebo disagreement nonincreasing and concave on [0,1], disjoint coordinates
=> constant. Everything here is computed by exact enumeration of all (xi, eta) pairs.
"""
import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"
D, R = 4, 3
STATES = np.array(list(itertools.product(range(R), repeat=D)))     # R^D states
RHO = np.linspace(0, 1, 41)


def random_tree(rng, coords, depth):
    def build(level, used):
        free = [j for j in coords if j not in used]
        if level == depth or not free or (level > 0 and rng.uniform() < 0.25):
            return ("leaf", int(rng.integers(0, 8)))
        j = int(rng.choice(free))
        subset = frozenset(int(v) for v in rng.choice(R, size=int(rng.integers(1, R)), replace=False))
        return ("node", j, subset, build(level + 1, used | {j}), build(level + 1, used | {j}))
    return build(0, frozenset())


def perturb(tree, rng):
    if tree[0] == "leaf":
        return ("leaf", int(np.clip(tree[1] + rng.integers(-2, 3), 0, 7)))
    _, j, sub, a, b = tree
    if rng.uniform() < 0.3:
        sub = frozenset(int(v) for v in rng.choice(R, size=int(rng.integers(1, R)), replace=False))
    return ("node", j, sub, perturb(a, rng), perturb(b, rng))


def evaluate(tree, s):
    while tree[0] == "node":
        _, j, sub, a, b = tree
        tree = a if s[j] in sub else b
    return tree[1]


def coupling_matrix(rho):
    """P(eta = t | xi = s) for all states (product over coordinates)."""
    single = rho * np.eye(R) + (1 - rho) / R
    M = np.ones((len(STATES), len(STATES)))
    for j in range(D):
        M *= single[STATES[:, j][:, None], STATES[:, j][None, :]]
    return M / len(STATES)          # joint probability of (xi = s, eta = t)


JOINT = {round(r, 10): coupling_matrix(r) for r in RHO}


def harm_curve(c0, c1, delta):
    H = (c1[None, :] - c0[:, None] > delta).astype(float)
    return np.array([(JOINT[round(r, 10)] * H).sum() for r in RHO])


def B_bound(c0, c1, delta):
    vals = np.unique(c0)
    return float(sum(np.sqrt(np.mean(c0 == v) * (1 - np.mean(c0 == v)) * np.mean(c1 > v + delta) * (1 - np.mean(c1 > v + delta)))
                     for v in vals))


def main():
    rng = np.random.default_rng(20261131)
    rec = {}
    for kind, n in (("overlapping", 150), ("shadow", 150), ("disjoint", 100)):
        viol, poly_err, const = 0, 0.0, 0.0
        ratios = []
        for _ in range(n):
            depth = int(rng.integers(1, 4))
            if kind == "disjoint":
                t0, t1 = random_tree(rng, [0, 1], depth), random_tree(rng, [2, 3], depth)
            else:
                t0 = random_tree(rng, range(D), depth)
                t1 = perturb(t0, rng) if kind == "shadow" else random_tree(rng, range(D), depth)
            c0 = np.array([evaluate(t0, s) for s in STATES])
            c1 = np.array([evaluate(t1, s) for s in STATES])
            delta = int(rng.integers(0, 2))
            h = harm_curve(c0, c1, delta)
            B = B_bound(c0, c1, delta)
            gap = np.abs(h - h[0]) - RHO * B
            viol += int(gap.max() > 1e-12)
            if B > 1e-12:
                ratios.append(float(np.max(np.abs(h - h[0])) / B))
            coef = np.polyfit(RHO, h, D)                    # exact polynomial of degree <= D
            poly_err = max(poly_err, float(np.max(np.abs(np.polyval(coef, RHO) - h))))
            if kind == "disjoint":
                const = max(const, float(np.ptp(h)))
        rec[kind] = dict(pairs=n, bound_violations=viol, degree_D_fit_max_err=poly_err,
                         tightness_max=float(max(ratios)) if ratios else None,
                         **({"range_in_rho": const} if kind == "disjoint" else {}))
    worst_inc = worst_conc = 0.0
    for _ in range(200):
        t0 = random_tree(rng, range(D), int(rng.integers(1, 4)))
        c0 = np.array([evaluate(t0, s) for s in STATES])
        same = (c0[:, None] == c0[None, :]).astype(float)
        dl = np.array([1 - (JOINT[round(r, 10)] * same).sum() for r in RHO])
        worst_inc = max(worst_inc, float(np.max(np.diff(dl))))
        worst_conc = max(worst_conc, float(np.max(np.diff(dl, 2))))
    rec["placebo"] = dict(trees=200, max_increase=worst_inc, max_second_difference=worst_conc)
    OUT.mkdir(exist_ok=True)
    (OUT / "exact_discrete.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
