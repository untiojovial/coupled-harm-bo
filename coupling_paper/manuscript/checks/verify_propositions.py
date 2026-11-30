"""Numerical checks of the certification propositions (Appendix A of manuscript/jmlr).

P2a  inter-node protection bound for random Bernstein-class curves (q in 3, 11, 26).
P2b  acceptance ceiling of protected grids: random node bounds, and every real curve of phase 5.
P3   LP dominates the protected grid on the same node data: random instances (piece level, 200 pieces) and
     every real curve of phase 5 (decidable length).
P4   minimum per-stratum size: with n < n_min no count vector gives any acceptance; with n = n_min and zero
     counts the band accepts.
Usage (from coupling_paper/): python manuscript/checks/verify_propositions.py OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase5"))
import band as BD   # noqa: E402

ALPHA, GAMMA = 0.10, 0.05


def d_acc(q):
    return 1 - (1 - ALPHA) ** (1 / q)


def n_min(q):
    return int(np.ceil(np.log(GAMMA / (2 * (q + 1))) / np.log(1 - ALPHA)))


def p2a(rng):
    worst = {}
    for q in (3, 11, 26):
        a = rng.uniform(size=(2000, q + 1))
        r, s = rng.uniform(size=2000), rng.uniform(size=2000)
        hr = np.einsum("ij,ij->i", BD.basis(q, r), a)
        hs = np.einsum("ij,ij->i", BD.basis(q, s), a)
        ratio = np.abs(hr - hs) / (1 - (1 - np.abs(r - s)) ** q)
        worst[q] = float(ratio.max())
    return dict(max_ratio=worst, violations=int(sum(v > 1 + 1e-12 for v in worst.values())))


def p2b(rng, curves):
    nodes = np.array([0, .25, .5, .75, .9, 1.])
    over = 0
    for _ in range(2000):
        hi = rng.uniform(0, ALPHA, len(nodes))
        A, _ = BD.protected_sets(nodes, np.zeros(len(nodes)), hi, ALPHA, 11)
        over += BD._union_length(A) > 2 * (len(nodes) - 1) * d_acc(11) + 1e-12
    real = {}
    for name, N in (("protected_6", 6), ("protected_12", 12), ("protected_24", 24)):
        acc = [r["arms"][a][name]["accept_length"] for p in curves for r in curves[p] for a in r["arms"]]
        real[name] = dict(ceiling=2 * (N - 1) * d_acc(11), max_observed=float(max(acc)),
                          mean_observed=float(np.mean(acc)), exceed=int(sum(x > 2 * (N - 1) * d_acc(11) + 1e-12 for x in acc)))
    return dict(random_exceed=int(over), real=real)


def p3(rng, curves, instances=30):
    nodes = np.linspace(0, 1, 12)
    q, P = 11, BD.LP_PIECES
    viol = 0
    for _ in range(instances):
        a = np.sort(rng.uniform(0, 0.3, q + 1))[::-1] if rng.uniform() < 0.5 else rng.uniform(0, 0.3, q + 1)
        h = BD.curve(a, nodes)
        x = rng.binomial(100, h)
        lo, hi = BD.cp_bounds(x, 100, GAMMA / 24)
        dec, _ = BD.lp_certify(nodes, lo, hi, ALPHA, q)
        A, R = BD.protected_sets(nodes, lo, hi, ALPHA, q)
        for i in range(P):
            a_, b_ = i / P, (i + 1) / P
            if any(s <= a_ and b_ <= t for s, t in A) and dec[i] != 1:
                viol += 1
            if any(s <= a_ and b_ <= t for s, t in R) and dec[i] != -1:
                viol += 1
    real = [(r["arms"][a]["lp_12"]["length"], r["arms"][a]["protected_12"]["length"])
            for p in curves for r in curves[p] for a in r["arms"]]
    return dict(random_instances=instances, piece_violations=int(viol),
                real_curves=len(real), real_lp_below_protected=int(sum(l + 1e-9 < g for l, g in real)),
                real_gap_max=float(max([g - l for l, g in real if l + 1e-9 < g], default=0.0)), lp_piece=1 / P,
                note="length comparisons below one LP piece are resolution effects; the piece-level check is exact")


def p4(rng):
    out = {}
    for q in (11, 26):
        nm = n_min(q)
        below = sum(BD.summary(BD.certify_polynomial(*BD.bernstein_band(rng.integers(0, 3, q + 1), nm - 1, GAMMA),
                                                     ALPHA))["accept_length"] > 0 for _ in range(200))
        zero_below = BD.summary(BD.certify_polynomial(*BD.bernstein_band(np.zeros(q + 1, int), nm - 1, GAMMA), ALPHA))
        zero_at = BD.summary(BD.certify_polynomial(*BD.bernstein_band(np.zeros(q + 1, int), nm, GAMMA), ALPHA))
        out[q] = dict(n_min=nm, accepts_with_n_min_minus_1=int(below), zero_counts_below=zero_below["accept_length"],
                      zero_counts_at_n_min=zero_at["accept_length"])
    return out


def main(out):
    rng = np.random.default_rng(20261129)
    curves = json.loads((ROOT / "results/phase5/confirmatory/analysis5.json").read_text())["curves"]
    res = dict(P2a=p2a(rng), P2b=p2b(rng, curves), P3=p3(rng, curves), P4=p4(rng),
               ceilings={q: {N: 2 * (N - 1) * d_acc(q) for N in (6, 12, 24)} for q in (11, 26)},
               n_min={q: n_min(q) for q in (11, 26)})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
