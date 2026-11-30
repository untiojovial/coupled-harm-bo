"""Independent exact check of three structural claims about the harm curve (refresh coupling, finite fields).

World: n coordinates uniform on {0..R-1}. Refresh coupling: Y_j = X_j with probability rho, else Z_j
(independent uniform; may coincide by chance). Policies: random adaptive decision trees of depth d
(each internal node reads one unread coordinate chosen by the history; leaf cost is an integer).
Everything is enumerated exactly over (X, Z, mask); no Monte Carlo.

  (1) Bernstein/degree claim: h_delta(rho) is a polynomial of degree <= depth of B (number of reads that
      can influence B's cost), not just <= n.
  (2) M-lemma: |h(rho) - h(0)| <= E_0[1 - (1 - rho)^M], with M = number of coordinates read by both A
      (on X) and B (on Z) whose values differ, at rho = 0.
  (3) Transitivity criterion: placebo h_delta is non-increasing and concave for integer costs when
      delta < 1 (relation |a-b| <= delta is equality, transitive); with costs {0,1,2} and delta = 1 it can
      increase near 0.
"""
import itertools
import json
from pathlib import Path

import numpy as np

RHOS = np.linspace(0, 1, 11)


def random_tree(rng, n, depth, costs):
    """Tree as nested tuples: ('leaf', c) or ('read', j, {value: subtree})."""
    def build(unread, level):
        if level == depth or not unread:
            return ("leaf", int(rng.choice(costs)))
        j = int(rng.choice(sorted(unread)))
        return ("read", j, {v: build(unread - {j}, level + 1) for v in range(R)})
    return build(frozenset(range(n)), 0)


def run(tree, field):
    reads = []
    while tree[0] == "read":
        j = tree[1]
        reads.append(j)
        tree = tree[2][field[j]]
    return tree[1], reads


def exact(A, B, n, delta, placebo=False):
    fields = list(itertools.product(range(R), repeat=n))
    masks = list(itertools.product((0, 1), repeat=n))
    runA = {x: run(A, x) for x in fields}
    runB = {x: run(B, x) for x in fields}
    # h(rho) = sum over x, z, mask of P * 1{C_B(y) - C_A(x) > delta}; group by number of kept coords
    by_k = np.zeros(n + 1)
    m_hist = {}
    for x in fields:
        ca, ra = runA[x]
        for z in fields:
            for mask in masks:
                y = tuple(xi if m else zi for xi, zi, m in zip(x, z, mask))
                by_k[sum(mask)] += runB[y][0] - ca > delta
            cb, rb = runB[z]
            M = sum(1 for j in set(ra) & set(rb) if x[j] != z[j])
            m_hist[M] = m_hist.get(M, 0) + 1
    tot = len(fields) ** 2
    h = np.array([sum(by_k[k] / tot * r ** k * (1 - r) ** (n - k) for k in range(n + 1)) for r in RHOS])
    bound = np.array([sum(c / tot * (1 - (1 - r) ** M) for M, c in m_hist.items()) for r in RHOS])
    return h, bound


def degree(h, tol=1e-12):
    for d in range(len(RHOS)):
        coef = np.polyfit(RHOS, h, d)
        if np.max(np.abs(np.polyval(coef, RHOS) - h)) < tol:
            return d
    return None


R = 3


def main():
    rng = np.random.default_rng(20261129)
    n = 4
    out = dict(pairs=0, degree_violations=0, lemma_violations=0, lemma_max_ratio=0.0,
               placebo_transitive_violations=0, placebo_nontransitive_increasing=0)
    for trial in range(120):
        dA, dB = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        A = random_tree(rng, n, dA, [0, 1, 2, 3])
        B = random_tree(rng, n, dB, [0, 1, 2, 3])
        delta = float(rng.choice([0.0, 0.5, 1.0, 1.5]))
        h, bound = exact(A, B, n, delta)
        out["pairs"] += 1
        if degree(h) is None or degree(h) > dB:
            out["degree_violations"] += 1
        gap = np.abs(h - h[0])
        if np.any(gap > bound + 1e-12):
            out["lemma_violations"] += 1
        ok = bound > 1e-12
        if ok.any():
            out["lemma_max_ratio"] = max(out["lemma_max_ratio"], float(np.max(gap[ok] / bound[ok])))
    for trial in range(60):            # placebo: same tree in both worlds
        d = int(rng.integers(1, 4))
        T = random_tree(rng, n, d, [0, 1, 2])
        for delta, transitive in ((0.5, True), (1.0, False)):
            h, _ = exact(T, T, n, delta)
            inc = np.diff(h)
            concave = np.all(np.diff(inc) <= 1e-12)
            if transitive and (np.any(inc > 1e-12) or not concave):
                out["placebo_transitive_violations"] += 1
            if not transitive and np.any(inc > 1e-12):
                out["placebo_nontransitive_increasing"] += 1
    path = Path(__file__).resolve().parents[1] / "results/phase4/verify_exact_identities.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
