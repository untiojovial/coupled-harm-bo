"""Phase 1.4: valid estimation of conditional (per-task) sharp harm bounds.

For one task W with cost marginals F0, F1 and tolerance delta, the sharp bounds on
P(C1 - C0 > delta) over all couplings are (one-sided limits matter for atoms)

    lo = max(0, max_v [F0(v) - F1(v + delta)])                v over supp C0
    hi = 1 - max(0, max_w [F1(w) - F0((w - delta)-)])          w over supp C1

The target is the task average E_W lo_W (and E_W hi_W). Estimators with n replicates per
arm and task and m tasks:
  plugin : average of lo(F^_W); normal lower bound. Biased upward (convexity): NOT valid.
  dkw    : plugin - 2 sqrt(pi/2n) (bias bound) - Hoeffding over tasks. Valid, conservative.
  split  : cross-fitted sample splitting. One half picks v^ (or w^), the other evaluates the
           fixed-point bound F0(v^) - F1(v^ + delta), which is an unbiased estimate of a valid
           lower bound for that task; average over tasks; normal or Hoeffding lower bound.
Coverage is measured on the exact tree model of exact_trees.py, where lo_W, hi_W are known.
Then the estimators are applied to the pilot coupling data.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exact_trees as E  # noqa: E402

SUG = HERE.parents[1] / "committee" / "sugerencias_claude"
Z = norm.ppf(0.95)
GAMMA = 0.05


def lo_hi(x0, x1, delta):
    x0, x1 = np.sort(np.asarray(x0, float)), np.sort(np.asarray(x1, float))
    F0 = lambda t: np.searchsorted(x0, t, side="right") / len(x0)
    F0l = lambda t: np.searchsorted(x0, t, side="left") / len(x0)
    F1 = lambda t: np.searchsorted(x1, t, side="right") / len(x1)
    v = np.unique(x0)
    w = np.unique(x1)
    lo_vals = F0(v) - F1(v + delta)
    hi_vals = F1(w) - F0l(w - delta)
    return lo_vals, v, hi_vals, w


def plugin(x0, x1, delta):
    lv, _, hv, _ = lo_hi(x0, x1, delta)
    return max(0.0, lv.max()), 1 - max(0.0, hv.max())


def split_one(a0, a1, b0, b1, delta):
    """Pick on (a0, a1), evaluate on (b0, b1). Returns a valid lower and upper estimate."""
    lv, v, hv, w = lo_hi(a0, a1, delta)
    b0, b1 = np.sort(b0), np.sort(b1)
    if lv.max() > 0:
        t = v[np.argmax(lv)]
        lo = np.searchsorted(b0, t, side="right") / len(b0) - np.searchsorted(b1, t + delta, side="right") / len(b1)
    else:
        lo = 0.0
    if hv.max() > 0:
        t = w[np.argmax(hv)]
        hi = 1 - (np.searchsorted(b1, t, side="right") / len(b1) - np.searchsorted(b0, t - delta, side="left") / len(b0))
    else:
        hi = 1.0
    return lo, hi


def split(x0, x1, delta, rng):
    x0, x1 = rng.permutation(x0), rng.permutation(x1)
    h0, h1 = len(x0) // 2, len(x1) // 2
    l1, u1 = split_one(x0[:h0], x1[:h1], x0[h0:], x1[h1:], delta)
    l2, u2 = split_one(x0[h0:], x1[h1:], x0[:h0], x1[:h1], delta)
    return (l1 + l2) / 2, (u1 + u2) / 2


def aggregate(los, his, n):
    los, his = np.asarray(los), np.asarray(his)
    m = len(los)
    se_l, se_h = los.std(ddof=1) / np.sqrt(m), his.std(ddof=1) / np.sqrt(m)
    return dict(lo_point=float(los.mean()), hi_point=float(his.mean()),
                lo_normal=float(los.mean() - Z * se_l), hi_normal=float(his.mean() + Z * se_h),
                lo_hoeffding=float(los.mean() - np.sqrt(2 * np.log(1 / GAMMA) / m)),
                hi_hoeffding=float(his.mean() + np.sqrt(2 * np.log(1 / GAMMA) / m)))


def estimators(samples, delta, rng):
    """samples: list over tasks of (x0, x1)."""
    n = min(min(len(a), len(b)) for a, b in samples)
    pl = [plugin(a, b, delta) for a, b in samples]
    sp = [split(np.asarray(a), np.asarray(b), delta, rng) for a, b in samples]
    out = {"plugin": aggregate([p[0] for p in pl], [p[1] for p in pl], n),
           "split": aggregate([s[0] for s in sp], [s[1] for s in sp], n)}
    bias = 2 * np.sqrt(np.pi / (2 * n))
    m = len(samples)
    hoeff = np.sqrt(np.log(1 / GAMMA) / (2 * m))
    out["dkw"] = dict(lo_valid=float(max(0.0, out["plugin"]["lo_point"] - bias - hoeff)),
                      hi_valid=float(min(1.0, out["plugin"]["hi_point"] + bias + hoeff)))
    return out


def coverage_study(rng):
    store = {}
    cache = lambda I: store.setdefault((float(I[0]), float(I[1])), E.hermite_coef(I))
    population = []
    for _ in range(300):
        t0 = E.random_tree(rng, range(E.D), int(rng.integers(1, 4)))
        t1 = E.perturb(t0, rng) if rng.uniform() < 0.5 else E.random_tree(rng, range(E.D), 2)
        r = E.analyse(t0, t1, 0, cache)
        V0, P0, V1, P1 = r["marg"]
        population.append((np.array(V0, float), P0 / P0.sum(), np.array(V1, float), P1 / P1.sum(), r["lp"]))
    theta_lo = float(np.mean([p[4][0] for p in population]))
    theta_hi = float(np.mean([p[4][1] for p in population]))
    # closed-form bounds equal the LP on exact marginals (sanity)
    cf_err = 0.0
    for V0, P0, V1, P1, (lo, hi) in population[:100]:
        x0 = np.repeat(V0, np.round(P0 * 1e6).astype(int))
        x1 = np.repeat(V1, np.round(P1 * 1e6).astype(int))
        l, h = plugin(x0, x1, 0)
        cf_err = max(cf_err, abs(l - lo), abs(h - hi))
    results = {"theta_lo": theta_lo, "theta_hi": theta_hi, "closed_form_vs_LP_max_err_1e6_atoms": cf_err, "designs": []}
    for m, n in ((40, 40), (40, 200), (100, 40)):
        hits = {k: [0, 0] for k in ("plugin_normal", "split_normal", "split_hoeffding", "dkw")}
        vals = {k: [] for k in hits}
        reps = 400
        for _ in range(reps):
            idx = rng.integers(0, len(population), m)
            samples = [(rng.choice(population[i][0], n, p=population[i][1]),
                        rng.choice(population[i][2], n, p=population[i][3])) for i in idx]
            est = estimators(samples, 0, rng)
            pairs = {"plugin_normal": (est["plugin"]["lo_normal"], est["plugin"]["hi_normal"]),
                     "split_normal": (est["split"]["lo_normal"], est["split"]["hi_normal"]),
                     "split_hoeffding": (est["split"]["lo_hoeffding"], est["split"]["hi_hoeffding"]),
                     "dkw": (est["dkw"]["lo_valid"], est["dkw"]["hi_valid"])}
            for k, (l, h) in pairs.items():
                hits[k][0] += l <= theta_lo
                hits[k][1] += h >= theta_hi
                vals[k].append((l, h))
        results["designs"].append(dict(tasks=m, replicates=n, reps=reps, **{
            k: dict(lower_coverage=hits[k][0] / reps, upper_coverage=hits[k][1] / reps,
                    mean_lower=float(np.mean([v[0] for v in vals[k]])), mean_upper=float(np.mean([v[1] for v in vals[k]])))
            for k in hits}))
    return results


def coverage_continuous(rng, reps=400):
    """Continuous marginals (Gaussian costs per task): plug-in sup of ECDF differences is biased."""
    grid = np.linspace(-12, 12, 200001)
    pop = []
    for _ in range(300):
        m0, m1 = rng.normal(0, 1), rng.normal(0, 1)
        s0, s1 = rng.uniform(.3, 2), rng.uniform(.3, 2)
        d = 0.0
        F0 = norm.cdf((grid - d - m0) / s0)
        F1 = norm.cdf((grid - m1) / s1)
        lo = max(0.0, float(np.max(F0 - F1)))
        hi = 1 - max(0.0, float(np.max(F1 - F0)))
        pop.append((m0, s0, m1, s1, lo, hi))
    theta_lo = float(np.mean([p[4] for p in pop]))
    theta_hi = float(np.mean([p[5] for p in pop]))
    out = {"theta_lo": theta_lo, "theta_hi": theta_hi, "designs": []}
    for m, n in ((40, 40), (40, 200), (100, 40)):
        hits = {k: [0, 0] for k in ("plugin_normal", "split_normal")}
        width = {k: [] for k in hits}
        for _ in range(reps):
            idx = rng.integers(0, len(pop), m)
            samples = [(rng.normal(pop[i][0], pop[i][1], n), rng.normal(pop[i][2], pop[i][3], n)) for i in idx]
            est = estimators(samples, 0.0, rng)
            for k, e in (("plugin_normal", est["plugin"]), ("split_normal", est["split"])):
                hits[k][0] += e["lo_normal"] <= theta_lo
                hits[k][1] += e["hi_normal"] >= theta_hi
                width[k].append(e["hi_normal"] - e["lo_normal"])
        out["designs"].append(dict(tasks=m, replicates=n, **{k: dict(lower_coverage=hits[k][0] / reps,
                                   upper_coverage=hits[k][1] / reps, mean_width=float(np.mean(width[k])))
                                   for k in hits}))
    return out


def pilot_data(rng):
    rows = [json.loads(l) for l in (SUG / "results" / "coupling_tasks.jsonl").open()]
    out = {}
    for sd in sorted({r["sd"] for r in rows}):
        for k in ("local", "transfer", "icm"):
            samples = [(r["base"]["local"], r["base"][k]) for r in rows if r["sd"] == sd]
            out[f"{sd}|{k}"] = estimators(samples, 0.01, rng)
    return out


def main():
    rng = np.random.default_rng(20261129)
    res = {"coverage": coverage_study(rng), "coverage_continuous": coverage_continuous(rng), "pilot": pilot_data(rng)}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "conditional_bounds.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["coverage_continuous"], indent=1))
    for k, v in res["pilot"].items():
        print(k, {e: {kk: round(vv, 4) for kk, vv in d.items()} for e, d in v.items()})


if __name__ == "__main__":
    main()
