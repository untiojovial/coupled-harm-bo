"""Phase 1.2: exact (Monte-Carlo-free) verification of Theorem A.2 and A.3.

Adaptive policies are random decision trees over a standard Gaussian noise field
xi in R^d: each internal node queries a coordinate not yet used on its path and
branches on xi_j > s. Leaves carry integer costs (ties allowed). Arm A runs on xi,
arm B on eta = rho*xi + sqrt(1-rho^2)*xi'. Because leaf regions are products of
half-lines over distinct coordinates and coordinates are independent, every joint
leaf probability is a product of bivariate-normal rectangle probabilities, computed
in closed form with Owen's T function. Independently, the Hermite (Mehler) series of
each factor is multiplied out to obtain the power-series coefficients c_k of h(rho).

Checks, over many random policy pairs:
  E1  closed form == truncated Mehler series (|rho| <= 0.9)      [Theorem A.2(1)]
  E2  |h(rho) - h(0)| <= |rho| B on a grid of [-1, 1]              [A.2(2)]
  E3  placebo disagreement nonincreasing and concave on [0, 1],
      Delta(rho) >= (1-rho) Delta(0)                               [A.2(3)]
  E4  disjoint coordinate sets => h constant in rho                [A.2(4)]
  E5  h(rho) inside the exact LP (transport) bounds; Makarov
      formula equals LP; conditioning tightens bounds              [A.3]
Also validates the Owen-T bivariate CDF against numerical quadrature.
"""
import json
from pathlib import Path

import numpy as np
from scipy import integrate
from scipy.optimize import linprog
from scipy.special import ndtr, owens_t
from scipy.stats import norm

OUT = Path(__file__).resolve().parent / "results"
K = 240           # Hermite truncation
D = 6             # noise coordinates
RHO = np.round(np.linspace(-1, 1, 81), 10)


# ---------- bivariate normal CDF (Owen 1956) and rectangle probabilities ----------
def phi2(h, k, rho):
    """P(X <= h, Y <= k) for standard bivariate normal with correlation rho; h, k may be +-inf."""
    if h == -np.inf or k == -np.inf:
        return 0.0
    if h == np.inf:
        return float(ndtr(k))
    if k == np.inf:
        return float(ndtr(h))
    if rho >= 1:
        return float(ndtr(min(h, k)))
    if rho <= -1:
        return float(max(0.0, ndtr(h) + ndtr(k) - 1))
    r = np.sqrt(1 - rho * rho)
    if h == 0 and k == 0:
        return 0.25 + np.arcsin(rho) / (2 * np.pi)
    # Owen's formula; handle zero arguments by symmetric limits
    def t(x, y):
        if x == 0:
            return 0.25 * np.sign(y) if y != 0 else 0.0
        return float(owens_t(x, (y - rho * x) / (x * r)))
    beta = 0.0 if (h * k > 0 or (h * k == 0 and h + k >= 0)) else 0.5
    return float(0.5 * ndtr(h) + 0.5 * ndtr(k) - t(h, k) - t(k, h) - beta)


def rect(I, J, rho):
    (a1, b1), (a2, b2) = I, J
    return phi2(b1, b2, rho) - phi2(a1, b2, rho) - phi2(b1, a2, rho) + phi2(a1, a2, rho)


def phi2_quad(h, k, rho):
    r = np.sqrt(1 - rho * rho)
    val, _ = integrate.quad(lambda x: norm.pdf(x) * ndtr((k - rho * x) / r), -np.inf, h,
                            epsabs=1e-14, epsrel=1e-13, limit=200)
    return val


# ---------- Hermite coefficients of interval indicators ----------
def hermite_coef(I):
    """c_m = E[1{Z in (a,b]} He_m(Z)] / sqrt(m!), m = 0..K, via h_m = (z h_{m-1} - sqrt(m-1) h_{m-2}) / sqrt(m)."""
    a, b = I
    c = np.zeros(K + 1)
    c[0] = ndtr(b) - ndtr(a)
    for z, sign in ((a, 1.0), (b, -1.0)):
        if not np.isfinite(z):
            continue
        pz = norm.pdf(z)
        hm2, hm1 = 0.0, 1.0            # h_{m-2}, h_{m-1} with h_0 = 1
        for m in range(1, K + 1):
            c[m] += sign * pz * hm1 / np.sqrt(m)       # uses h_{m-1}
            hm = (z * hm1 - np.sqrt(m - 1) * hm2) / np.sqrt(m)  # h_m
            hm2, hm1 = hm1, hm
    return c


# ---------- random adaptive trees ----------
def random_tree(rng, coords, depth):
    def build(level, used):
        free = [j for j in coords if j not in used]
        if level == depth or not free or (level > 0 and rng.uniform() < 0.25):
            return ("leaf", int(rng.integers(0, 11)))
        j = int(rng.choice(free))
        return ("node", j, float(rng.normal()), build(level + 1, used | {j}), build(level + 1, used | {j}))
    return build(0, frozenset())


def perturb(tree, rng):
    if tree[0] == "leaf":
        return ("leaf", int(np.clip(tree[1] + rng.integers(-2, 3), 0, 10)))
    _, j, s, hi, lo = tree
    return ("node", j, s + 0.3 * rng.normal(), perturb(hi, rng), perturb(lo, rng))


def leaves(tree):
    """List of (cost, {coord: (a, b]}) for each leaf."""
    out = []
    def walk(node, box):
        if node[0] == "leaf":
            out.append((node[1], dict(box)))
            return
        _, j, s, hi, lo = node
        walk(hi, {**box, j: (s, np.inf)})
        walk(lo, {**box, j: (-np.inf, s)})
    walk(tree, {})
    return out


FULL = (-np.inf, np.inf)


def joint(l0, l1, rho):
    p = 1.0
    for j in set(l0) | set(l1):
        p *= rect(l0.get(j, FULL), l1.get(j, FULL), rho)
    return p


def pair_series(l0, l1, coef_cache):
    s = np.zeros(K + 1)
    s[0] = 1.0
    for j in set(l0) | set(l1):
        a = coef_cache(l0.get(j, FULL))
        b = coef_cache(l1.get(j, FULL))
        s = np.convolve(s, a * b)[:K + 1]
    return s


def analyse(t0, t1, delta, cache):
    L0, L1 = leaves(t0), leaves(t1)
    harm_pairs = [(a, b) for a in L0 for b in L1 if b[0] - a[0] > delta]
    h = np.array([sum(joint(a[1], b[1], r) for a, b in harm_pairs) for r in RHO])
    coeffs = sum((pair_series(a[1], b[1], cache) for a, b in harm_pairs), np.zeros(K + 1))
    # marginals
    p0 = {}
    for c, box in L0:
        p0[c] = p0.get(c, 0) + joint(box, {}, 0.0)
    p1 = {}
    for c, box in L1:
        p1[c] = p1.get(c, 0) + joint({}, box, 0.0)
    V0, V1 = sorted(p0), sorted(p1)
    P0 = np.clip(np.array([p0[v] for v in V0]), 0, 1)
    P1 = np.clip(np.array([p1[v] for v in V1]), 0, 1)
    B = sum(np.sqrt(P0[i] * (1 - P0[i]) * q * (1 - q)) for i, v in enumerate(V0)
            for q in [min(1.0, P1[np.array(V1) > v + delta].sum())])
    # exact sharp bounds by LP over couplings of the discrete marginals
    M = np.array([[1.0 if w - v > delta else 0.0 for w in V1] for v in V0])
    A_eq = []
    for i in range(len(V0)):
        row = np.zeros((len(V0), len(V1))); row[i, :] = 1; A_eq.append(row.ravel())
    for j in range(len(V1)):
        row = np.zeros((len(V0), len(V1))); row[:, j] = 1; A_eq.append(row.ravel())
    b_eq = np.r_[P0, P1]
    lo = linprog(M.ravel(), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs").fun
    hi = -linprog(-M.ravel(), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs").fun
    # Makarov formula with left limits on the discrete support
    # integer costs and delta: every jump location is an integer, so half-integer
    # and integer y cover all one-sided limits of the step functions
    grid = np.arange(-2.0, 14.0, 0.5)
    F0l = lambda y: P0[np.array(V0) < y - delta].sum()          # F0((y-delta)-)
    F1 = lambda y: P1[np.array(V1) <= y].sum()
    mk_lo = max(0.0, max(F0l(y) - F1(y) for y in grid))
    mk_hi = 1 - max(0.0, max(F1(y) - F0l(y) for y in grid))
    return dict(h=h, coeffs=coeffs, B=B, lp=(lo, hi), makarov=(mk_lo, mk_hi),
                marg=(V0, P0, V1, P1))


def placebo_delta(t0, cache):
    L0 = leaves(t0)
    same = [(a, b) for a in L0 for b in L0 if a[0] == b[0]]
    return np.array([1 - sum(joint(a[1], b[1], r) for a, b in same) for r in RHO])


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261128)
    # Owen-T CDF against quadrature
    owen_err = 0.0
    for _ in range(400):
        h, k, r = rng.normal(0, 1.5), rng.normal(0, 1.5), rng.uniform(-0.999, 0.999)
        owen_err = max(owen_err, abs(phi2(h, k, r) - phi2_quad(h, k, r)))
    store = {}
    def cache(I):
        key = (float(I[0]), float(I[1]))
        if key not in store:
            store[key] = hermite_coef(I)
        return store[key]
    rec = dict(owen_vs_quadrature_max_abs_error=owen_err, pairs={})
    inner = np.abs(RHO) <= 0.9 + 1e-12
    pos = RHO >= -1e-12
    for kind, n in (("overlapping", 150), ("shadow", 150), ("disjoint", 100)):
        e1 = e2 = e4 = 0.0
        e2_viol = e5_viol = 0
        mk_gap = 0.0
        ratios, vacuous, widths = [], 0, []
        for _ in range(n):
            depth = int(rng.integers(1, 4))
            if kind == "disjoint":
                t0 = random_tree(rng, range(0, 3), depth)
                t1 = random_tree(rng, range(3, 6), depth)
            else:
                t0 = random_tree(rng, range(D), depth)
                t1 = perturb(t0, rng) if kind == "shadow" else random_tree(rng, range(D), depth)
            delta = int(rng.integers(0, 2))
            r = analyse(t0, t1, delta, cache)
            series = np.array([np.polyval(r["coeffs"][::-1], x) for x in RHO])
            e1 = max(e1, float(np.max(np.abs(series - r["h"])[inner])))
            h0 = r["h"][RHO == 0][0]
            assert np.isfinite(r["B"]) and np.isfinite(r["h"]).all()
            gap = np.abs(r["h"] - h0) - np.abs(RHO) * r["B"]
            e2 = max(e2, float(gap.max()))
            e2_viol += int(gap.max() > 1e-10)
            span = float(np.max(np.abs(r["h"] - h0)))
            vacuous += int(r["B"] >= 1)
            if r["B"] > 1e-12:
                ratios.append(span / r["B"])
            widths.append(r["lp"][1] - r["lp"][0])
            lo, hi = r["lp"]
            e5_viol += int(np.any(r["h"] < lo - 1e-9) or np.any(r["h"] > hi + 1e-9))
            mk_gap = max(mk_gap, abs(r["makarov"][0] - lo), abs(r["makarov"][1] - hi))
            if kind == "disjoint":
                e4 = max(e4, float(np.ptp(r["h"])))
        rec["pairs"][kind] = dict(n=n, E1_series_vs_closed_form_max_err=e1, E2_max_excess_over_bound=e2,
                                  E2_violations=e2_viol, E5_outside_LP_bounds=e5_viol,
                                  E5_makarov_minus_LP_max_abs=mk_gap,
                                  B_tightness_median=float(np.median(ratios)) if ratios else None,
                                  B_tightness_max=float(np.max(ratios)) if ratios else None,
                                  B_vacuous_fraction=vacuous / n, LP_width_mean=float(np.mean(widths)),
                                  **({"E4_max_range_in_rho": e4} if kind == "disjoint" else {}))
    # E3 placebo
    worst_mono = worst_conc = worst_chord = 0.0
    for _ in range(200):
        t0 = random_tree(rng, range(D), int(rng.integers(1, 4)))
        dl = placebo_delta(t0, cache)[pos]
        x = RHO[pos]
        worst_mono = max(worst_mono, float(np.max(np.diff(dl))))
        worst_conc = max(worst_conc, float(np.max(np.diff(dl, 2))))
        worst_chord = max(worst_chord, float(np.max((1 - x) * dl[0] - dl)))
    rec["placebo"] = dict(n=200, max_increase_on_0_1=worst_mono, max_second_difference=worst_conc,
                          max_chord_violation=worst_chord)
    # E5b conditioning tightens: mixture of tasks W
    tight_viol = 0
    gains = []
    for _ in range(100):
        tasks = []
        for _ in range(int(rng.integers(2, 6))):
            t0 = random_tree(rng, range(D), 2)
            tasks.append(analyse(t0, random_tree(rng, range(D), 2), 0, cache))
        w = rng.dirichlet(np.ones(len(tasks)))
        cond = np.array([t["lp"] for t in tasks])
        cond_lo, cond_hi = w @ cond[:, 0], w @ cond[:, 1]
        # pooled marginals: mixture over tasks
        p0, p1 = {}, {}
        for wi, t in zip(w, tasks):
            V0, P0, V1, P1 = t["marg"]
            for v, p in zip(V0, P0): p0[v] = p0.get(v, 0) + wi * p
            for v, p in zip(V1, P1): p1[v] = p1.get(v, 0) + wi * p
        V0, V1 = sorted(p0), sorted(p1)
        P0, P1 = np.array([p0[v] for v in V0]), np.array([p1[v] for v in V1])
        M = np.array([[1.0 if b - a > 0 else 0.0 for b in V1] for a in V0]).ravel()
        A = [np.kron(np.eye(len(V0))[i], np.ones(len(V1))) for i in range(len(V0))] + \
            [np.kron(np.ones(len(V0)), np.eye(len(V1))[j]) for j in range(len(V1))]
        lo = linprog(M, A_eq=A, b_eq=np.r_[P0, P1], bounds=(0, None), method="highs").fun
        hi = -linprog(-M, A_eq=A, b_eq=np.r_[P0, P1], bounds=(0, None), method="highs").fun
        tight_viol += int(cond_lo < lo - 1e-9 or cond_hi > hi + 1e-9)
        gains.append((hi - lo) - (cond_hi - cond_lo))
    rec["conditioning"] = dict(n=100, violations=tight_viol, mean_width_reduction=float(np.mean(gains)),
                               min_width_reduction=float(np.min(gains)))
    (OUT / "exact_trees.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
