"""Phase-4 analysis (PROTOCOL4.md sections 5-6).

Per record and arm: h(rho), PoI(rho), mean D, paired-bootstrap CI of h(1) - h(0), decision flip
(alpha = 0.10, delta = 0.005, as in phase 3), overlap, agreement, B, and the bias-corrected squared
shifts between rho = 0 and rho = 1:
    theta_h = mean(d_h)^2 - var(d_h)/n,  d_h = 1{D_1 > delta} - 1{D_0 > delta}
    theta_p = mean(d_p)^2 - var(d_p)/n,  d_p = k(D_0) - k(D_1),  k(D) = 1{D < 0} + 1/2 1{D = 0}
(var with ddof = 1), unbiased for the squared population shifts because episodes are iid.

Confirmatory hypotheses (suite, regime 'related'; Holm at 0.05 over G1-G5; clusters = 24 families):
  G1  flip proportion (any of transfer, icm, rgpe) at level 'mid' > 0.05: one-sided t-test on family means
  G2  Spearman(overlap, h(0) - h(1)) > 0 over task x {transfer, icm, icm_0.25, icm_0.1, rgpe} at 'mid':
      family-cluster bootstrap (4000), one-sided
  G3  flip proportion at level 'mid' > at level 'low': one-sided paired t-test on family means
  G4  mixture arm at 'mid': theta_h - theta_p > 0: one-sided t-test on family means
  G5  pre-evaluation diagnostic predicts flips: AUC > 0.5 over task x level, family-cluster bootstrap
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, spearmanr, ttest_1samp, ttest_rel

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "study"))
import common as C  # noqa: E402

DELTA, ALPHA = C.DELTA, C.ALPHA
PRIMARY = ("transfer", "icm", "rgpe")
GRADIENT = ("transfer", "icm", "icm_0.25", "icm_0.1", "rgpe")


def load(directory):
    return [json.load(gzip.open(p, "rt")) for p in sorted(Path(directory).glob("*.json.gz"))]


def unbiased_sq(d):
    d = np.asarray(d, float)
    return float(d.mean() ** 2 - d.var(ddof=1) / len(d))


def clopper_pearson(k, n, tail):
    return (0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - tail, k + 1, n - k)))


STRICT_TAIL = 0.05 / (4 * 3)   # committee F3 rule (arms x endpoints x tails) with the 3 primary arms, per task


def kappa(D):
    return (D < 0).astype(float) + 0.5 * (D == 0)


def per_record(rec, delta=DELTA, alpha=ALPHA, boot=2000):
    c0 = np.array(rec["c0"])
    rng = np.random.default_rng(C.seed_of("p4-boot", rec["target"], rec.get("level", ""), rec["regime"]))
    idx = rng.integers(0, len(c0), (boot, len(c0)))
    out = {}
    for arm in rec["costs"]:
        D = {r: np.array(v) - c0 for r, v in rec["costs"][arm].items()}
        h = {r: float(np.mean(d > delta)) for r, d in D.items()}
        poi = {r: float(kappa(d).mean()) for r, d in D.items()}
        dh = (D["1.0"] > delta).astype(float) - (D["0.0"] > delta).astype(float)
        dp = kappa(D["0.0"]) - kappa(D["1.0"])
        ci = np.quantile(dh[idx].mean(1), [0.025, 0.975])
        acc0, acc1 = h["0.0"] <= alpha, h["1.0"] <= alpha
        c1 = np.array(rec["costs"][arm]["1.0"])
        vals, counts = np.unique(c0, return_counts=True)
        p = counts / len(c0)
        q = np.array([np.mean(c1 > v + delta) for v in vals])
        B = float(np.sum(np.sqrt(np.clip(p * (1 - p) * q * (1 - q), 0, None))))
        n_ep = len(c0)
        L0, U0 = clopper_pearson(int(np.sum(D["0.0"] > delta)), n_ep, STRICT_TAIL)
        L1, U1 = clopper_pearson(int(np.sum(D["1.0"] > delta)), n_ep, STRICT_TAIL)
        out[arm] = dict(h=h, poi=poi,
                        flip_strict=bool(L0 > alpha and U1 <= alpha), flip_strict_reverse=bool(L1 > alpha and U0 <= alpha), meanD={r: float(d.mean()) for r, d in D.items()},
                        h1_minus_h0=float(dh.mean()), ci=[float(ci[0]), float(ci[1])],
                        flip=bool(acc0 != acc1 and (ci[0] > 0 or ci[1] < 0)),
                        flip_direction=("reject_at_0" if (not acc0 and acc1) else "reject_at_1" if (acc0 and not acc1) else None),
                        overlap=float(np.mean(rec["overlap"][arm])), agreement=float(np.mean(rec["same_trajectory"][arm])),
                        B=B, gap_exceeds_B=bool(abs(dh.mean()) > B),
                        theta_h=unbiased_sq(dh), theta_p=unbiased_sq(dp),
                        shift_h=float(-dh.mean()), shift_poi=float(dp.mean()))
    out["sanity"] = dict(placebo_rho1_identical=bool(all(rec["same_trajectory"]["local"])),
                         meanD_spread_max=float(max(np.ptp(list(out[a]["meanD"].values())) for a in out if a != "local")))
    return out


def summarise(rec, stats):
    return dict(target=rec["target"], family=rec.get("family", rec["target"]), level=rec.get("level"),
                regime=rec["regime"], diagnostic=rec.get("diagnostic"), stats=stats)


def family_means(rows, value):
    fams = sorted({r["family"] for r in rows})
    return np.array([np.mean([value(r) for r in rows if r["family"] == f]) for f in fams]), fams


def any_flip(r, arms=PRIMARY):
    return float(any(r["stats"][a]["flip"] for a in arms if a in r["stats"]))


def cluster_spearman(rows, arms, boot=4000, seed=7):
    fams = sorted({r["family"] for r in rows})
    pts = {f: [(r["stats"][a]["overlap"], r["stats"][a]["h"]["0.0"] - r["stats"][a]["h"]["1.0"])
               for r in rows if r["family"] == f for a in arms if a in r["stats"]] for f in fams}

    def rho_of(sample):
        x, y = np.array(sample).T
        return spearmanr(x, y).statistic if np.ptp(x) > 0 and np.ptp(y) > 0 else 0.0
    obs = rho_of([p for f in fams for p in pts[f]])
    rng = np.random.default_rng(seed)
    bs = np.nan_to_num([rho_of([p for f in rng.choice(fams, len(fams)) for p in pts[f]]) for _ in range(boot)])
    return float(obs), float(np.quantile(bs, 0.05)), float(np.mean(bs <= 0))


def auc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    return float(gt)


def cluster_auc(rows, boot=4000, seed=11):
    fams = sorted({r["family"] for r in rows})
    by = {f: [r for r in rows if r["family"] == f] for f in fams}
    obs = auc([r["diagnostic"] for r in rows], [any_flip(r) for r in rows])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(boot):
        s = [r for f in rng.choice(fams, len(fams)) for r in by[f]]
        bs.append(auc([r["diagnostic"] for r in s], [any_flip(r) for r in s]))
    bs = np.array(bs, float)
    bs = bs[np.isfinite(bs)]
    return float(obs), float(np.quantile(bs, 0.05)) if len(bs) else None, float(np.mean(bs <= 0.5)) if len(bs) else 1.0


def holm(p):
    order = sorted(p, key=p.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * p[k]))
        out[k] = run
    return out


def one_sided_t(x, mu=0.0):
    x = np.asarray(x, float)
    if np.ptp(x) == 0:              # constant: t undefined; p = 0 if strictly above mu, else 1
        return 0.0 if x.mean() > mu else 1.0
    return float(ttest_1samp(x, mu, alternative="greater").pvalue)


def confirmatory(rows):
    rel = [r for r in rows if r["regime"] == "related"]
    mid = [r for r in rel if r["level"] == "mid"]
    low = {r["target"]: r for r in rel if r["level"] == "low"}
    fm1, fams = family_means(mid, any_flip)
    g1p = one_sided_t(fm1, 0.05)
    rho, lower, g2p = cluster_spearman(mid, GRADIENT)
    paired = [r for r in mid if r["target"] in low]
    fmid, _ = family_means(paired, any_flip)
    flow, _ = family_means([low[r["target"]] for r in paired], any_flip)
    g3p = float(ttest_rel(fmid, flow, alternative="greater").pvalue) if np.ptp(fmid - flow) > 0 else (0.0 if np.all(fmid > flow) else 1.0)
    fm4, _ = family_means(mid, lambda r: r["stats"]["transfer"]["theta_h"] - r["stats"]["transfer"]["theta_p"])
    g4p = one_sided_t(fm4, 0.0)
    a, a_lower, g5p = cluster_auc(rel)
    p = {"G1": g1p, "G2": g2p, "G3": g3p, "G4": g4p, "G5": g5p}
    adj = holm(p)
    lv = sorted({r["level"] for r in rel})
    return dict(
        tasks_mid=len(mid), families=len(fams),
        G1=dict(flips=int(sum(any_flip(r) for r in mid)), proportion=float(np.mean([any_flip(r) for r in mid])),
                family_mean=float(fm1.mean()), per_arm={a_: int(sum(r["stats"][a_]["flip"] for r in mid)) for a_ in GRADIENT + ("local",)},
                p=g1p, p_holm=adj["G1"]),
        G1_strict=dict(flips=int(sum(any(r["stats"][a_]["flip_strict"] for a_ in PRIMARY) for r in mid)),
                       reverse=int(sum(any(r["stats"][a_]["flip_strict_reverse"] for a_ in PRIMARY) for r in mid)),
                       note="secondary: Clopper-Pearson sides certified per arm (committee F3)"),
        G2=dict(spearman=rho, one_sided_lower_95=lower, p_bootstrap=g2p, p_holm=adj["G2"],
                within_arm_spearman={a_: float(spearmanr([r["stats"][a_]["overlap"] for r in mid],
                                                          [r["stats"][a_]["h"]["0.0"] - r["stats"][a_]["h"]["1.0"] for r in mid]).statistic)
                                     for a_ in GRADIENT},
                overlap_median={a_: float(np.median([r["stats"][a_]["overlap"] for r in mid])) for a_ in GRADIENT}),
        G3=dict(flip_proportion_by_level={l: float(np.mean([any_flip(r) for r in rel if r["level"] == l])) for l in lv},
                family_mean_mid_minus_low=float((fmid - flow).mean()), p=g3p, p_holm=adj["G3"]),
        G4=dict(mean_theta_h=float(np.mean([r["stats"]["transfer"]["theta_h"] for r in mid])),
                mean_theta_p=float(np.mean([r["stats"]["transfer"]["theta_p"] for r in mid])),
                family_mean_difference=float(fm4.mean()), p=g4p, p_holm=adj["G4"]),
        G5=dict(auc=a, one_sided_lower_95=a_lower, p_bootstrap=g5p, p_holm=adj["G5"], units=len(rel)),
        supported={k: bool(adj[k] < 0.05) for k in adj})


def descriptives(rows):
    out = {}
    for (lvl, reg) in sorted({(r["level"], r["regime"]) for r in rows}):
        sub = [r for r in rows if r["level"] == lvl and r["regime"] == reg]
        arms = [a for a in sub[0]["stats"] if a != "sanity"]
        out[f"{lvl}|{reg}"] = dict(
            tasks=len(sub), flips_any_primary=int(sum(any_flip(r) for r in sub)),
            per_arm={a: dict(flips=int(sum(r["stats"][a]["flip"] for r in sub)),
                             median_h0=float(np.median([r["stats"][a]["h"]["0.0"] for r in sub])),
                             mean_h0_minus_h1=float(np.mean([r["stats"][a]["h"]["0.0"] - r["stats"][a]["h"]["1.0"] for r in sub])),
                             mean_poi0_minus_poi1=float(np.mean([r["stats"][a]["poi"]["0.0"] - r["stats"][a]["poi"]["1.0"] for r in sub])),
                             mean_theta_h=float(np.mean([r["stats"][a]["theta_h"] for r in sub])),
                             mean_theta_p=float(np.mean([r["stats"][a]["theta_p"] for r in sub])),
                             median_overlap=float(np.median([r["stats"][a]["overlap"] for r in sub])),
                             directions=sorted({r["stats"][a]["flip_direction"] for r in sub if r["stats"][a]["flip"]}, key=str))
                     for a in arms},
            placebo_h_curve={rho: float(np.mean([r["stats"]["local"]["h"][rho] for r in sub])) for rho in sub[0]["stats"]["local"]["h"]},
            placebo_poi_minus_half={rho: float(np.mean([r["stats"]["local"]["poi"][rho] - 0.5 for r in sub])) for rho in sub[0]["stats"]["local"]["poi"]},
            median_diagnostic=float(np.median([r["diagnostic"] for r in sub])) if sub[0]["diagnostic"] is not None else None)
    return out


def sanity(rows):
    return dict(placebo_identical_all=all(r["stats"]["sanity"]["placebo_rho1_identical"] for r in rows),
                meanD_spread_max=max(r["stats"]["sanity"]["meanD_spread_max"] for r in rows),
                meanD_spread_median=float(np.median([r["stats"]["sanity"]["meanD_spread_max"] for r in rows])),
                gap_exceeds_B=int(sum(r["stats"][a]["gap_exceeds_B"] for r in rows for a in r["stats"] if a not in ("sanity", "local"))),
                cases=int(sum(1 for r in rows for a in r["stats"] if a not in ("sanity", "local"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["pilot", "confirmatory"], required=True)
    args = ap.parse_args()
    recs = load(args.episodes)
    rows = [summarise(r, per_record(r)) for r in recs]
    summary = dict(sanity=sanity(rows), descriptives=descriptives(rows))
    if args.stage == "confirmatory":
        summary["confirmatory"] = confirmatory(rows)
        summary["sensitivity"] = {}
        for delta in (0.0, 0.002, 0.01, 0.02):
            r2 = [summarise(r, per_record(r, delta=delta, boot=500)) for r in recs]
            summary["sensitivity"][f"delta={delta}"] = confirmatory(r2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, records=rows), indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "descriptives"}, indent=1))


if __name__ == "__main__":
    main()
