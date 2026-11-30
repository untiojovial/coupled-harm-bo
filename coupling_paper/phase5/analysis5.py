"""Phase-5 analysis (PROTOCOL5.md sections 6-8).

Per (panel, dataset, arm): certified decisions of every band at delta = 0.005, alpha = 0.10, gamma = 0.05.
  B2 (P1) and B3 (P3), Holm: mean over datasets of d = mean over arms of (l_bernstein - l_best_protected) > 0.05,
      where l is the decidable length of [0,1] and best_protected is the per-curve best of the protected grids
      with 6, 12 and 24 nodes at equal B budget. One-sided t-test on dataset-level d; cluster bootstrap CI.
  V1  validity on exact worlds: Holm-adjusted exact binomial tests of H0 'curve miscoverage <= 0.05' for every
      (case, n_k); validity is refuted if any is rejected.
  R1, R2 (PRG, Bonferroni over the two): R1 harm ratio PRG-Bayes / always-transfer at rho = 1 (pooled arms and
      datasets), supported if the one-sided 97.5% bootstrap upper bound is < 0.7. R2 excess mean cost of
      PRG-Bayes over the always/never randomised frontier at matched harm (rho = 1), supported if the 97.5% upper
      bound is < 0. Draft-C discard rule: point ratio > 0.7, or the 95% lower bound of the excess > 0.
Secondary (no correction): S1 equivalence of Bernstein and the LP grid (TOST, margin 0.05), each protected grid, crossings, accept/reject lengths, DKW vs CP,
pointwise width at the direct nodes, hidden-point validity and point-estimate error, costs and timing,
PRG per arm, at rho = 0 and in P3.
Usage: python analysis5.py STAGE OUT.json [--trees TREES.json]
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_1samp

import band as BD

RES = Path(__file__).resolve().parents[1] / "results"
DELTA, ALPHA, GAMMA, Q = 0.005, 0.10, 0.05, 11
MARGIN = 0.05
BOOT = 4000
ARMS = ("transfer", "icm")
PROTECTED = {"protected_6": "direct6", "protected_12": "grid12", "protected_24": "grid24"}


def holm(ps):
    order = np.argsort(ps)
    out, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def harm_count(D7, delta=DELTA):
    return int(np.sum(np.array(D7) > delta))


def per_curve(rec, arm, lp=True):
    st = rec[arm]
    n = rec["stratum_n"]
    counts = np.array([harm_count(s["D7"]) for s in st["bernstein"]])
    lo, hi = BD.bernstein_band(counts, n, GAMMA)
    out = dict(counts=counts.tolist())
    out["bernstein"] = BD.summary(BD.certify_polynomial(lo, hi, ALPHA))
    out["bernstein_200"] = BD.summary(BD.certify_polynomial(lo, hi, ALPHA, pieces=BD.LP_PIECES))
    for name, key in PROTECTED.items():
        cells = st[key]
        nodes = np.array([c["rho"] for c in cells])
        m = len(cells[0]["D7"])
        x = np.array([harm_count(c["D7"]) for c in cells])
        glo, ghi = BD.cp_bounds(x, m, GAMMA / (2 * len(nodes)))
        out[name] = BD.protected_summary(nodes, glo, ghi, ALPHA, Q)
        if key == "grid12" and lp:
            dec, ok = BD.lp_certify(nodes, glo, ghi, ALPHA, Q)
            out["lp_12"] = dict(BD.summary(dec), feasible=ok)
        if key == "direct6":
            d_lo, d_hi, d_nodes, d_est = glo, ghi, nodes, x / m
    out["best_protected"] = max(out[k]["length"] for k in PROTECTED)
    # DKW (simultaneous in delta) at the primary delta and decidable area over delta in [0, 0.02]
    Ds = [s["D7"] for s in st["bernstein"]]
    klo, khi = BD.dkw_band(Ds, DELTA, GAMMA)
    out["dkw"] = BD.summary(BD.certify_polynomial(klo, khi, ALPHA))
    area = []
    for d in np.linspace(0, 0.02, 21):
        a_lo, a_hi = BD.dkw_band(Ds, d, GAMMA)
        area.append(BD.summary(BD.certify_polynomial(a_lo, a_hi, ALPHA, pieces=200))["length"])
    out["dkw_area"] = float(np.mean(area))
    # pointwise precision at the direct-grid nodes
    out["width_nodes_bernstein"] = (BD.curve(hi, d_nodes) - BD.curve(lo, d_nodes)).tolist()
    out["width_nodes_direct"] = (d_hi - d_lo).tolist()
    # hidden points: band validity and point-estimate error against the high-precision reference
    est = counts / n
    g12 = st["grid12"]
    g12_nodes = np.array([c["rho"] for c in g12])
    g12_est = np.array([harm_count(c["D7"]) / len(c["D7"]) for c in g12])
    hid = []
    dec = BD.certify_polynomial(lo, hi, ALPHA)
    for cell in st["hidden"]:
        r, nh = cell["rho"], len(cell["D7"])
        xh = harm_count(cell["D7"])
        rlo, rhi = BD.cp_bounds(xh, nh, 0.005)
        blo, bhi = float(BD.curve(lo, r)[0]), float(BD.curve(hi, r)[0])
        piece = dec[min(int(r * BD.PIECES), BD.PIECES - 1)]
        hid.append(dict(rho=r, ref=xh / nh, band=[blo, bhi], disjoint=bool(rhi < blo or rlo > bhi),
                        decision=int(piece),
                        decision_contradicted=bool((piece == 1 and rlo > ALPHA) or (piece == -1 and rhi <= ALPHA)),
                        err_bernstein=float(BD.curve(est, r)[0] - xh / nh),
                        err_direct6=float(np.interp(r, d_nodes, d_est) - xh / nh),
                        err_grid12=float(np.interp(r, g12_nodes, g12_est) - xh / nh)))
    out["hidden"] = hid
    return out


def load(d):
    return [json.load(gzip.open(p, "rt")) for p in sorted(Path(d).glob("*.json.gz"))]


def boot_mean_ci(x, seed, reps=BOOT):
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), (reps, len(x)))
    m = x[idx].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))], m


def panel_summary(rows, seed):
    """rows: per dataset {'arms': {arm: per_curve}} -> hypothesis statistic and secondaries."""
    n = len(rows)
    d = np.array([np.mean([r["arms"][a]["bernstein"]["length"] - r["arms"][a]["best_protected"] for a in ARMS]) for r in rows])
    t = ttest_1samp(d, MARGIN, alternative="greater")
    ci, _ = boot_mean_ci(d, seed)
    out = dict(datasets=n, mean_d=float(d.mean()), sd_d=float(d.std(ddof=1)), p_t=float(t.pvalue), ci95=ci)
    methods = ["bernstein", "bernstein_200", "protected_6", "protected_12", "protected_24", "lp_12", "dkw"]
    out["mean_length"] = {m: float(np.mean([r["arms"][a][m]["length"] for r in rows for a in ARMS])) for m in methods}
    out["mean_length"]["best_protected"] = float(np.mean([r["arms"][a]["best_protected"] for r in rows for a in ARMS]))
    out["mean_length_by_arm"] = {a: {m: float(np.mean([r["arms"][a][m]["length"] for r in rows])) for m in methods} for a in ARMS}
    out["accept_reject"] = {m: dict(accept=float(np.mean([r["arms"][a][m]["accept_length"] for r in rows for a in ARMS])),
                                    reject=float(np.mean([r["arms"][a][m]["reject_length"] for r in rows for a in ARMS])))
                            for m in methods}
    out["crossings_datasets"] = {m: int(sum(any(r["arms"][a][m]["crossing"] for a in ARMS) for r in rows)) for m in methods}
    out["crossings_curves"] = {m: int(sum(r["arms"][a][m]["crossing"] for r in rows for a in ARMS)) for m in methods}
    dl = np.array([np.mean([r["arms"][a]["bernstein"]["length"] - r["arms"][a]["lp_12"]["length"] for a in ARMS]) for r in rows])
    tost = max(ttest_1samp(dl, -MARGIN, alternative="greater").pvalue, ttest_1samp(dl, MARGIN, alternative="less").pvalue)
    out["vs_lp12"] = dict(mean=float(dl.mean()), ci95=boot_mean_ci(dl, seed + 1)[0], tost_p=float(tost),
                          equivalent_within_margin=bool(tost < 0.05))
    out["lp_infeasible_curves"] = int(sum(not r["arms"][a]["lp_12"]["feasible"] for r in rows for a in ARMS))
    for k in PROTECTED:
        dk = np.array([np.mean([r["arms"][a]["bernstein"]["length"] - r["arms"][a][k]["length"] for a in ARMS]) for r in rows])
        out[f"vs_{k}"] = dict(mean=float(dk.mean()), ci95=boot_mean_ci(dk, seed + 2)[0])
    out["dkw_area_mean"] = float(np.mean([r["arms"][a]["dkw_area"] for r in rows for a in ARMS]))
    wb = np.array([r["arms"][a]["width_nodes_bernstein"] for r in rows for a in ARMS])
    wd = np.array([r["arms"][a]["width_nodes_direct"] for r in rows for a in ARMS])
    out["width_at_direct_nodes"] = dict(nodes=[0, .25, .5, .75, .9, 1], bernstein=wb.mean(0).tolist(), direct=wd.mean(0).tolist())
    hid = [h for r in rows for a in ARMS for h in r["arms"][a]["hidden"]]
    out["hidden"] = dict(points=len(hid), band_disjoint_from_ref99=int(sum(h["disjoint"] for h in hid)),
                         certified=int(sum(h["decision"] != 0 for h in hid)),
                         certified_contradicted=int(sum(h["decision_contradicted"] for h in hid)),
                         rmse=dict(bernstein=float(np.sqrt(np.mean([h["err_bernstein"] ** 2 for h in hid]))),
                                   direct6=float(np.sqrt(np.mean([h["err_direct6"] ** 2 for h in hid]))),
                                   grid12=float(np.sqrt(np.mean([h["err_grid12"] ** 2 for h in hid])))))
    tm = {}
    for key in ("bernstein", "grid12", "grid24", "direct6", "hidden"):
        tm[key] = float(np.mean([r["timing"][f"{a}_{key}"] for r in rows for a in ARMS]))
    tm["a_base"] = float(np.mean([r["timing"]["a_base"] for r in rows]))
    out["mean_seconds_per_curve"] = tm
    out["checks_all_pass"] = bool(all(all(r["checks"][a].values()) for r in rows for a in ARMS))
    return out, d


def trees_summary(path):
    tr = json.loads(Path(path).read_text())
    tests, rows = [], []
    for c in tr["cases"]:
        for nk, run in c["runs"].items():
            b = run["bernstein"]
            x = int(round(b["miscoverage_curve"] * tr["reps"]))
            p = binomtest(x, tr["reps"], GAMMA, alternative="greater").pvalue
            tests.append(p)
            rows.append(dict(case=c["name"], n_k=int(nk), miscoverage_curve=b["miscoverage_curve"],
                             miscoverage_coef=b["miscoverage_coef"], decision_error=b["decision_error"],
                             length=b["mean_length"],
                             protected=dict({k: dict(decision_error=run[k]["decision_error"], length=run[k]["mean_length"])
                                             for k in ("protected_6", "protected_12", "protected_24") if k in run}),
                             lp_12=run.get("lp_12")))
    ph = holm(np.array(tests))
    for r, p in zip(rows, ph):
        r["p_holm"] = float(p)
    worst = max(rows, key=lambda r: r["miscoverage_curve"])
    others = [e for r in rows for e in [v["decision_error"] for v in r["protected"].values()]]
    return dict(cases=len(tr["cases"]), tests=len(rows), refuted=bool(np.any(ph < 0.05)),
                max_miscoverage_curve=worst["miscoverage_curve"], worst_case=worst["case"],
                max_decision_error_bernstein=max(r["decision_error"] for r in rows),
                max_decision_error_protected=max(others) if others else None,
                max_decision_error_lp=max((r["lp_12"]["decision_error"] for r in rows if r["lp_12"]), default=None),
                mean_length=dict(bernstein=float(np.mean([r["length"] for r in rows])),
                                 best_protected=float(np.mean([max(v["length"] for v in r["protected"].values()) for r in rows]))),
                rows=rows)


# ------------------------------------------------------------------------------------------------- PRG
def prg_rows(stage, panel):
    out = []
    old_dir = RES / ("pilot" if stage == "pilot" else "confirmatory") / "episodes" / panel
    for rec in load(RES / "phase5" / stage / "prg" / panel):
        old = json.load(gzip.open(old_dir / f"{rec['target']}__nearest.json.gz", "rt"))
        row = dict(target=rec["target"], prefix_ok=rec["prefix_matches_phase3"], arms={})
        for arm in ARMS:
            dec = {"never": [], "always": [], "bayes": [], "robust": []}
            for ep in rec["ep"]:
                means = [mdl[arm]["mean"] for mdl in ep["models"]]
                dec["never"].append(False)
                dec["always"].append(True)
                dec["bayes"].append(float(np.dot(ep["w"], means)) <= 0)
                dec["robust"].append(max(means) <= 0)
            res = {}
            for g, ds in dec.items():
                for rho in ("0.0", "1.0"):
                    c0 = np.array(old["c0"][:len(ds)])
                    cg = np.array([old["costs"][arm][rho][m] if t else old["costs"]["local"][rho][m] for m, t in enumerate(ds)])
                    res[f"{g}|{rho}"] = dict(harm=float(np.mean(cg - c0 > DELTA)), cost=float(np.mean(cg - c0)),
                                             share=float(np.mean(ds)))
            row["arms"][arm] = res
        out.append(row)
    return out


def prg_summary(rows, seed, rho="1.0"):
    def pooled(idx, g, key):
        return float(np.mean([rows[i]["arms"][a][f"{g}|{rho}"][key] for i in idx for a in ARMS]))

    def stats(idx):
        hA, hN, hG = pooled(idx, "always", "harm"), pooled(idx, "never", "harm"), pooled(idx, "bayes", "harm")
        cA, cN, cG = pooled(idx, "always", "cost"), pooled(idx, "never", "cost"), pooled(idx, "bayes", "cost")
        ratio = hG / hA if hA > 0 else np.nan
        lam = np.clip((hG - hN) / (hA - hN), 0, 1) if hA != hN else 0.0
        excess = cG - (cN + lam * (cA - cN))
        return ratio, excess
    n = len(rows)
    ratio, excess = stats(range(n))
    rng = np.random.default_rng(seed)
    bs = np.array([stats(rng.integers(0, n, n)) for _ in range(BOOT)])
    res = dict(datasets=n, rho=rho, ratio=float(ratio), ratio_upper975=float(np.nanquantile(bs[:, 0], 0.975)),
               excess=float(excess), excess_upper975=float(np.quantile(bs[:, 1], 0.975)),
               excess_lower95=float(np.quantile(bs[:, 1], 0.05)))
    res["by_gate"] = {g: {a: dict(harm=float(np.mean([r["arms"][a][f"{g}|{rho}"]["harm"] for r in rows])),
                                  cost=float(np.mean([r["arms"][a][f"{g}|{rho}"]["cost"] for r in rows])),
                                  share=float(np.mean([r["arms"][a][f"{g}|{rho}"]["share"] for r in rows])))
                          for a in ARMS} for g in ("never", "always", "bayes", "robust")}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("pilot", "confirmatory"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--trees", type=Path, default=None)
    ap.add_argument("--panels", default="P1,P3")
    args = ap.parse_args()
    summary, curves = {}, {}
    ps, keys = [], []
    for k, panel in enumerate(args.panels.split(",")):
        recs = load(RES / "phase5" / args.stage / "episodes" / panel)
        if not recs:
            continue
        rows = [dict(target=r["target"], timing=r["timing"], checks=r["checks"],
                     arms={a: per_curve(r, a) for a in ARMS}) for r in recs]
        s, d = panel_summary(rows, 100 + k)
        summary[panel] = s
        curves[panel] = rows
        ps.append(s["p_t"])
        keys.append(panel)
    if ps:
        for panel, p in zip(keys, holm(np.array(ps))):
            summary[panel]["p_holm"] = float(p)
            summary[panel]["supported"] = bool(p < 0.05)
    if args.trees:
        summary["V1"] = trees_summary(args.trees)
    prg = {}
    for k, panel in enumerate(args.panels.split(",")):
        if not (RES / "phase5" / args.stage / "prg" / panel).exists():
            continue
        rows = prg_rows(args.stage, panel)
        if not rows:
            continue
        prg[panel] = {rho: prg_summary(rows, 300 + k, rho) for rho in ("1.0", "0.0")}
        prg[panel]["prefix_all_match"] = bool(all(r["prefix_ok"] for r in rows))
    if "P1" in prg:
        s = prg["P1"]["1.0"]
        summary["R1"] = dict(ratio=s["ratio"], upper975=s["ratio_upper975"], supported=bool(s["ratio_upper975"] < 0.7))
        summary["R2"] = dict(excess=s["excess"], upper975=s["excess_upper975"], supported=bool(s["excess_upper975"] < 0),
                             discard_rule_triggered=bool(s["ratio"] > 0.7 or s["excess_lower95"] > 0))
    summary["PRG"] = prg
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, curves=curves), indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "V1"} | ({"V1": {k: v for k, v in summary["V1"].items() if k != "rows"}} if "V1" in summary else {}), indent=1))


if __name__ == "__main__":
    main()
