"""Frozen analysis of the confirmatory study (PROTOCOL.md, sections 5-6).

Unit of inference: dataset. For each (dataset, regime, arm) and rho:
  h(rho)   = P(C_arm(eta_rho) - C_0(xi) > delta)         (harm probability)
  PoI(rho) = P(D < 0) + 1/2 P(D = 0)                       (antisymmetric metric)
  mean D   (coupling invariant up to Monte Carlo error)
Decision at level alpha: transfer acceptable iff h <= alpha. A decision flip between rho=0
and rho=1 requires opposite sides of alpha AND a paired bootstrap 95 % interval for
h(1) - h(0) that excludes 0 (2,000 resamples of episodes).

Primary hypotheses (panel P1, regime 'nearest', delta = 0.005, alpha = 0.10), Holm at 0.05:
  H1  flip proportion (either primary arm: mixture, ICM 0.5) > 0.05   exact one-sided binomial
  H2  Spearman(same-world query overlap, h(0) - h(1)) > 0   dataset-cluster bootstrap, one-sided
  H3  proportion of datasets with placebo h(0) >= 0.05 > 0.5   exact one-sided binomial
  H4  range_rho h > range_rho PoI (dataset means)        one-sided Wilcoxon signed-rank
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr, wilcoxon

import common as C

sys.path.insert(0, str(C.ROOT / "coupling_paper/phase1"))
from conditional_bounds import plugin, split  # noqa: E402

TRANSFER_ARMS = C.GRADIENT_ARMS


def load(directory):
    return [json.load(gzip.open(p, "rt")) for p in sorted(Path(directory).glob("*.json.gz"))]


def per_record(rec, delta, alpha, boot=2000):
    c0 = np.array(rec["c0"])
    rng = np.random.default_rng(C.seed_of("boot", rec["panel"], rec["target"], rec["regime"]))
    idx = rng.integers(0, len(c0), (boot, len(c0)))
    out = {}
    for arm in C.ARMS:
        D = {r: np.array(rec["costs"][arm][r]) - c0 for r in rec["costs"][arm]}
        h = {r: float(np.mean(d > delta)) for r, d in D.items()}
        poi = {r: float(np.mean(d < 0) + 0.5 * np.mean(d == 0)) for r, d in D.items()}
        diff = (D["1.0"] > delta).astype(float) - (D["0.0"] > delta).astype(float)
        ci = np.quantile(diff[idx].mean(1), [0.025, 0.975])
        acc0, acc1 = h["0.0"] <= alpha, h["1.0"] <= alpha
        c1 = np.array(rec["costs"][arm]["1.0"])
        vals, counts = np.unique(c0, return_counts=True)
        p = counts / len(c0)
        q = np.array([np.mean(c1 > v + delta) for v in vals])
        B = float(np.sum(np.sqrt(np.clip(p * (1 - p) * q * (1 - q), 0, None))))
        lo_pl, hi_pl = plugin(c0, c1, delta)
        lo_sp, hi_sp = split(c0, c1, delta, np.random.default_rng(C.seed_of("split", rec["target"], arm)))
        out[arm] = dict(h=h, poi=poi, meanD={r: float(d.mean()) for r, d in D.items()},
                        h1_minus_h0=float(diff.mean()), ci=[float(ci[0]), float(ci[1])],
                        flip=bool(acc0 != acc1 and (ci[0] > 0 or ci[1] < 0)),
                        agreement=float(np.mean(rec["same_trajectory"][arm])),
                        overlap=float(np.mean(rec["overlap"][arm])),
                        divergence_mean=float(np.mean(rec["divergence"][arm])),
                        B=B, B_informative=bool(B < 1), gap_exceeds_B=bool(abs(diff.mean()) > B),
                        makarov_plugin=[lo_pl, hi_pl], makarov_split=[lo_sp, hi_sp],
                        range_h=float(max(h.values()) - min(h.values())),
                        range_poi=float(max(poi.values()) - min(poi.values())))
    out["sanity"] = dict(placebo_rho1_all_identical=bool(all(rec["same_trajectory"]["local"])),
                         placebo_h_rho1=out["local"]["h"]["1.0"],
                         meanD_spread_max=float(max(np.ptp(list(out[a]["meanD"].values())) for a in TRANSFER_ARMS)))
    return out


def cluster_spearman(rows, boot=4000, seed=7):
    keys = sorted({r["target"] for r in rows})
    by = {k: [r for r in rows if r["target"] == k] for k in keys}
    x = np.array([r["agreement"] for r in rows])
    y = np.array([r["h0_minus_h1"] for r in rows])
    rho = spearmanr(x, y).statistic if np.ptp(x) > 0 and np.ptp(y) > 0 else 0.0
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(boot):
        sample = [r for k in rng.choice(keys, len(keys)) for r in by[k]]
        xs = np.array([r["agreement"] for r in sample]); ys = np.array([r["h0_minus_h1"] for r in sample])
        stats.append(spearmanr(xs, ys).statistic if np.ptp(xs) > 0 and np.ptp(ys) > 0 else 0.0)
    stats = np.nan_to_num(np.array(stats))
    return float(rho), float(np.quantile(stats, 0.05)), float(np.mean(stats <= 0))


def holm(pvals):
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[k]))
        out[k] = running
    return out


def hypotheses(table, regime="nearest", alpha=C.ALPHA):
    recs = [t for t in table if t["regime"] == regime]
    n = len(recs)
    flips = sum(any(t["stats"][a]["flip"] for a in C.PRIMARY_ARMS) for t in recs)
    h1 = binomtest(flips, n, 0.05, alternative="greater")
    rows = [dict(target=t["target"], agreement=t["stats"][a]["overlap"],
                 h0_minus_h1=t["stats"][a]["h"]["0.0"] - t["stats"][a]["h"]["1.0"]) for t in recs for a in TRANSFER_ARMS]
    rho, lower, p2 = cluster_spearman(rows)
    placebo = sum(t["stats"]["local"]["h"]["0.0"] >= 0.05 for t in recs)
    h3 = binomtest(placebo, n, 0.5, alternative="greater")
    rh = np.array([np.mean([t["stats"][a]["range_h"] for a in TRANSFER_ARMS]) for t in recs])
    rp = np.array([np.mean([t["stats"][a]["range_poi"] for a in TRANSFER_ARMS]) for t in recs])
    h4 = wilcoxon(rh, rp, alternative="greater") if np.any(rh != rp) else None
    p = {"H1": h1.pvalue, "H2": p2, "H3": h3.pvalue, "H4": h4.pvalue if h4 else 1.0}
    adj = holm(p)
    return dict(datasets=n,
                H1=dict(flips=flips, proportion=flips / n if n else None, ci95=list(h1.proportion_ci(0.95)) if n else None,
                        p=p["H1"], p_holm=adj["H1"],
                        per_arm={a: sum(t["stats"][a]["flip"] for t in recs) for a in TRANSFER_ARMS}),
                agreement_by_arm={a: float(np.median([t["stats"][a]["agreement"] for t in recs])) if n else None for a in TRANSFER_ARMS},
                overlap_by_arm={a: float(np.median([t["stats"][a]["overlap"] for t in recs])) if n else None for a in TRANSFER_ARMS},
                H2=dict(spearman=rho, one_sided_lower_95=lower, p_bootstrap=p2, p_holm=adj["H2"]),
                H3=dict(datasets_placebo_ge_005=placebo, proportion=placebo / n if n else None, p=p["H3"], p_holm=adj["H3"],
                        median_placebo_h0=float(np.median([t["stats"]["local"]["h"]["0.0"] for t in recs])) if n else None),
                H4=dict(median_range_h=float(np.median(rh)) if n else None, median_range_poi=float(np.median(rp)) if n else None,
                        p=p["H4"], p_holm=adj["H4"]),
                supported={k: bool(adj[k] < 0.05) for k in adj})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    loaded = load(args.episodes)
    recs = [r for r in loaded if "excluded" not in r]
    excluded = sorted({(r["target"], r["excluded"]) for r in loaded if "excluded" in r})
    table = [dict(target=r["target"], regime=r["regime"], source=r["source"],
                  stats=per_record(r, C.DELTA, C.ALPHA)) for r in recs]
    summary = dict(excluded=excluded, primary=hypotheses(table, "nearest"), random_source=hypotheses(table, "random"),
                   sanity=dict(placebo_identical_all=all(t["stats"]["sanity"]["placebo_rho1_all_identical"] for t in table),
                               meanD_spread_max=max(t["stats"]["sanity"]["meanD_spread_max"] for t in table),
                               B_informative_fraction=float(np.mean([t["stats"][a]["B_informative"] for t in table for a in TRANSFER_ARMS])),
                               gap_exceeds_B=int(sum(t["stats"][a]["gap_exceeds_B"] for t in table for a in TRANSFER_ARMS))),
                   sensitivity={})
    for delta in (0.0, 0.002, 0.01, 0.02):
        t2 = [dict(target=r["target"], regime=r["regime"], stats=per_record(r, delta, C.ALPHA, boot=500)) for r in recs]
        summary["sensitivity"][f"delta={delta}"] = hypotheses(t2, "nearest")
    for alpha in (0.05, 0.2):
        t2 = [dict(target=r["target"], regime=r["regime"], stats=per_record(r, C.DELTA, alpha, boot=500)) for r in recs]
        summary["sensitivity"][f"alpha={alpha}"] = hypotheses(t2, "nearest", alpha)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, datasets=table), indent=1) + "\n")
    print(json.dumps(summary["primary"], indent=1))
    print(json.dumps(summary["sanity"], indent=1))


if __name__ == "__main__":
    main()
