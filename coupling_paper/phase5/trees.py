"""Exact validation worlds for the certification bands (PROTOCOL5.md section 5).

World: n coordinates i.i.d. uniform on {0..R-1}. A is an adaptive decision tree read on the reference field X.
B is an adaptive decision tree read on the refreshed field: in the coordinate generator, Y_j = X_j with
probability rho and Z_j otherwise (Z independent; a coincidence X_j = Z_j is allowed). In the chronological
generator used by the Bernstein strata, B's s-th first revelation keeps X_j if mask[s] = 1 and takes Z_j
otherwise; given K = k kept slots, the mask is uniform over the C(q, k) words of weight k (committee F3,
section 3). Harm = 1{C_B - C_A > delta}. Everything is enumerated exactly, so a_k and h(rho) are known.

A full experiment draws fields and masks with the same law as the real-data generator and runs the trees
(through exact lookup tables built by running them on every (X, Z, mask)); it then builds every band and
compares its certified decisions with the exact curve.
"""
import itertools
from math import comb

import numpy as np

import band as BD


# ----------------------------------------------------------------------------------------------- trees
def random_tree(rng, n, R, depth, costs):
    def build(unread, level):
        if level == depth or not unread:
            return ("leaf", int(rng.choice(costs)))
        j = int(rng.choice(sorted(unread)))
        return ("read", j, tuple(build(unread - {j}, level + 1) for _ in range(R)))
    return build(frozenset(range(n)), 0)


def full_tree(n, R, cost_of_field):
    """Non-adaptive tree reading coordinates 0..n-1 in order; leaf cost = cost_of_field(values)."""
    def build(prefix):
        if len(prefix) == n:
            return ("leaf", cost_of_field(tuple(prefix)))
        return ("read", len(prefix), tuple(build(prefix + [v]) for v in range(R)))
    return build([])


def depth(tree):
    return 0 if tree[0] == "leaf" else 1 + max(depth(t) for t in tree[2])


def run(tree, field):
    while tree[0] == "read":
        tree = tree[2][field[tree[1]]]
    return tree[1]


def run_chrono(tree, x, z, mask):
    """B's revelations in chronological order; slot s keeps x if mask[s] else takes z. Revisits reuse the value."""
    seen, s = {}, 0
    while tree[0] == "read":
        j = tree[1]
        if j not in seen:
            seen[j] = x[j] if mask[s] else z[j]
            s += 1
        tree = tree[2][seen[j]]
    return tree[1]


# ----------------------------------------------------------------------------------------------- exact
class World:
    """Exact tables for one (A, B, n, R, delta) case."""

    def __init__(self, A, B, n, R, delta, name, alpha=0.10):
        self.A, self.B, self.n, self.R, self.delta, self.name, self.alpha = A, B, n, R, delta, name, alpha
        self.q = max(depth(B), 1)
        self.fields = list(itertools.product(range(R), repeat=n))
        self.digits = np.array(self.fields)
        self.powers = R ** np.arange(n)[::-1]
        self.CA = np.array([run(A, f) for f in self.fields], float)
        self.CB = np.array([run(B, f) for f in self.fields], float)
        self.masks = list(itertools.product((0, 1), repeat=self.q))
        self.mask_weight = np.array([sum(m) for m in self.masks])
        nf, nm = len(self.fields), len(self.masks)
        self.mask_bits = np.array(self.masks, np.int8).reshape(nm, self.q)
        xi, zi, mi = np.meshgrid(np.arange(nf), np.arange(nf), np.arange(nm), indexing="ij")
        xi, zi, mi = xi.ravel(), zi.ravel(), mi.ravel()
        cb = self._chrono_vec(B, xi, zi, mi)
        self.H = (cb - self.CA[xi] > delta).reshape(nf, nf, nm)
        self.a = np.array([self.H[:, :, self.mask_weight == k].mean() for k in range(self.q + 1)])
        self.by_weight = [np.flatnonzero(self.mask_weight == k) for k in range(self.q + 1)]

    def _chrono_vec(self, tree, xi, zi, mi):
        """run_chrono for every (x, z, mask) index triple at once; the trees used here never revisit a
        coordinate on a path, so B's slot equals its depth (checked against run_chrono in the tests)."""
        cost = np.empty(len(xi))
        stack = [(tree, np.arange(len(xi)), 0)]
        while stack:
            node, idx, s = stack.pop()
            if not len(idx):
                continue
            if node[0] == "leaf":
                cost[idx] = node[1]
                continue
            j = node[1]
            val = np.where(self.mask_bits[mi[idx], s] == 1, self.digits[xi[idx], j], self.digits[zi[idx], j])
            for v, child in enumerate(node[2]):
                stack.append((child, idx[val == v], s + 1))
        return cost

    def h(self, r):
        return BD.curve(self.a, r)

    def h_direct(self, r):
        """Coordinate generator, enumerated exactly (checks the Bernstein identity)."""
        out = 0.0
        for xi in range(len(self.fields)):
            x = self.digits[xi]
            for zi in range(len(self.fields)):
                z = self.digits[zi]
                for m in itertools.product((0, 1), repeat=self.n):
                    m = np.array(m)
                    y = np.where(m == 1, x, z)
                    w = r ** m.sum() * (1 - r) ** (self.n - m.sum())
                    out += w * (self.CB[int(y @ self.powers)] - self.CA[xi] > self.delta)
        return out / len(self.fields) ** 2

    # ------------------------------------------------------------------------------- full experiments
    def strata_counts(self, rng, n_k, reps):
        nf = len(self.fields)
        counts = np.zeros((reps, self.q + 1), int)
        for k in range(self.q + 1):
            xi = rng.integers(0, nf, (reps, n_k))
            zi = rng.integers(0, nf, (reps, n_k))
            mi = self.by_weight[k][rng.integers(0, len(self.by_weight[k]), (reps, n_k))]
            counts[:, k] = self.H[xi, zi, mi].sum(1)
        return counts

    def node_counts(self, rng, nodes, m, reps):
        nf = len(self.fields)
        counts = np.zeros((reps, len(nodes)), int)
        for g, s in enumerate(nodes):
            xi = rng.integers(0, nf, (reps, m))
            zi = rng.integers(0, nf, (reps, m))
            u = rng.uniform(size=(reps, m, self.n))
            y = np.where(u < s, self.digits[xi], self.digits[zi])
            yi = y @ self.powers
            counts[:, g] = (self.CB[yi] - self.CA[xi] > self.delta).sum(1)
        return counts


def make_cases(seed, label):
    """Preregistered case list (PROTOCOL5.md section 5.1): three fixed committee examples plus random tree
    pairs sorted into shape categories by their exact curves (selection uses exact truth only)."""
    cases = []
    lvl = {(0, 0, 0): 0, (0, 0, 1): 2}
    T3 = full_tree(3, 2, lambda f: lvl.get(f, 1))
    cases.append(World(T3, T3, 3, 2, 1.5, "committee_interior_max", alpha=1 / 60))
    T2 = full_tree(2, 2, lambda f: {(0, 0): 0, (1, 1): 2}.get(f, 1))
    cases.append(World(T2, T2, 2, 2, 1.5, "committee_convex", alpha=1 / 32))
    # leaf cost 2*x1 + x_{2+x1}: reading x2 when x1 = 0 and x3 when x1 = 1 (coordinates 1 and 2 here)
    Tc = ("read", 0, (("read", 1, (("leaf", 0), ("leaf", 1))), ("read", 2, (("leaf", 2), ("leaf", 3)))))
    cases.append(World(Tc, Tc, 3, 2, 0.0, "committee_adaptive_tree"))
    want = {"interior": 4, "crossing": 4, "hugging": 4, "low": 3, "high": 3, "random": 4, "deep": 2}
    got = {k: 0 for k in want}
    rng = np.random.default_rng(BD_seed(seed, label))
    r = np.linspace(0, 1, 401)
    tries = 0
    while any(got[k] < want[k] for k in want) and tries < 4000:
        tries += 1
        deep = got["deep"] < want["deep"] and tries % 10 == 0
        if deep:
            n, R, dA, dB = 8, 2, int(rng.integers(2, 5)), 7
        else:
            n = int(rng.integers(3, 6))
            R = int(rng.choice([2, 3])) if n <= 4 else 2
            dA, dB = int(rng.integers(1, n + 1)), int(rng.integers(1, n + 1))
        costs = [0, 1, 2, 3, 4]
        A = random_tree(rng, n, R, dA, costs)
        B = random_tree(rng, n, R, dB, costs)
        delta = float(rng.choice([0.0, 0.5, 1.0, 1.5, 2.5]))
        w = World(A, B, n, R, delta, "")
        h = w.h(r)
        a = 0.10
        ends = max(h[0], h[-1])
        if deep:
            cat = "deep"
        elif h.max() - ends > 0.015:
            cat = "interior"          # adversarial: alpha between the admissible ends and the interior maximum
            w.alpha = float((ends + h.max()) / 2)
        elif (h[0] - a) * (h[-1] - a) < 0 and min(abs(h[0] - a), abs(h[-1] - a)) > 0.03:
            cat = "crossing"
        elif np.abs(h - a).max() < 0.03:
            cat = "hugging"
        elif 0 < h.max() < 0.03:
            cat = "low"
        elif h.min() > 0.3:
            cat = "high"
        else:
            cat = "random"
        if got[cat] < want[cat]:
            got[cat] += 1
            w.name = f"{cat}_{got[cat]}"
            cases.append(w)
    return cases, dict(tries=tries, found=got, wanted=want)


def BD_seed(seed, label):
    import hashlib
    return int(hashlib.sha256(f"{label}|{seed}".encode()).hexdigest()[:12], 16)


def evaluate(world, rng, n_k, reps, gamma=0.05, with_lp=False, lp_reps=50):
    """Full experiments for every method on one exact world; returns coverage, decision errors, lengths."""
    q, alpha = world.q, world.alpha
    fine = np.linspace(0, 1, 20001)
    hf = world.h(fine)
    per_piece = hf[:-1].reshape(BD.PIECES, -1)
    ends = hf[np.arange(0, 20001, 20)]
    piece_max = np.maximum(per_piece.max(1), ends[1:])
    piece_min = np.minimum(per_piece.min(1), ends[1:])
    out = {}
    # Bernstein strata
    counts = world.strata_counts(rng, n_k, reps)
    lo, hi = BD.bernstein_band(counts, n_k, gamma)
    coef_cov = np.all((lo <= world.a + 1e-12) & (world.a <= hi + 1e-12), axis=1)
    Bf = BD.basis(q, fine[::10])
    curve_cov = np.all((Bf @ lo.T <= hf[::10, None] + 1e-12) & (hf[::10, None] <= Bf @ hi.T + 1e-12), axis=0)
    M = BD.restriction(q, BD.PIECES)
    up = np.einsum("pij,rj->rpi", M, hi).max(2)
    dn = np.einsum("pij,rj->rpi", M, lo).min(2)
    acc = up <= alpha - BD.SAFETY
    rej = (dn > alpha + BD.SAFETY) & ~acc
    err = np.any(acc & (piece_max > alpha)[None], 1) | np.any(rej & (piece_min <= alpha)[None], 1)
    out["bernstein"] = dict(miscoverage_coef=float(1 - coef_cov.mean()), miscoverage_curve=float(1 - curve_cov.mean()),
                            decision_error=float(err.mean()), mean_length=float((acc | rej).mean()),
                            budget=n_k * (q + 1))
    budget = n_k * (q + 1)
    grids = {"protected_6": (np.array([0, .25, .5, .75, .9, 1.]), budget // 6),
             "protected_12": (np.linspace(0, 1, 12), budget // 12),
             "protected_24": (np.linspace(0, 1, 24), budget // 24)}
    for name, (nodes, m) in grids.items():
        if m < 1:
            continue
        c = world.node_counts(rng, nodes, m, reps)
        glo, ghi = BD.cp_bounds(c, m, gamma / (2 * len(nodes)))
        truth_nodes = world.h(nodes)
        node_cov = np.all((glo <= truth_nodes + 1e-12) & (truth_nodes <= ghi + 1e-12), axis=1)
        above = np.concatenate([[0], np.cumsum(hf > alpha)])
        below = np.concatenate([[0], np.cumsum(hf <= alpha)])

        def hits(cum, a_, b_):
            i, j = np.searchsorted(fine, max(a_, 0.0), "left"), np.searchsorted(fine, min(b_, 1.0), "right")
            return j > i and cum[j] - cum[i] > 0
        errs, lens = 0, []
        for rr in range(reps):
            A_, R_ = BD.protected_sets(nodes, glo[rr], ghi[rr], alpha, q)
            errs += any(hits(above, a_, b_) for a_, b_ in A_) or any(hits(below, a_, b_) for a_, b_ in R_)
            lens.append(BD._union_length(A_) + BD._union_length(R_))
        out[name] = dict(miscoverage_nodes=float(1 - node_cov.mean()), decision_error=errs / reps,
                         mean_length=float(np.mean(lens)), budget=m * len(nodes))
        if with_lp and name == "protected_12":
            lp_reps = min(reps, lp_reps)
            le, ll = 0, []
            for rr in range(lp_reps):
                dec, ok = BD.lp_certify(nodes, glo[rr], ghi[rr], alpha, q)
                pmax = hf[:-1].reshape(BD.LP_PIECES, -1).max(1)
                pmin = hf[:-1].reshape(BD.LP_PIECES, -1).min(1)
                le += bool(np.any((dec == 1) & (pmax > alpha)) or np.any((dec == -1) & (pmin <= alpha)))
                ll.append(float(np.mean(dec != 0)))
            out["lp_12"] = dict(decision_error=le / lp_reps, mean_length=float(np.mean(ll)), reps=lp_reps)
    return out
