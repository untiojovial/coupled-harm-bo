"""Phase-5c analysis (PROTOCOL5C.md sections 6-7).

Per (panel, dataset, condition, arm, scoring s in {f, ft}): h(0), h(1) with harm = C_B - C_A > delta on the
7-decimal costs; decision at alpha = 0.10 (accept iff h <= alpha); flip = phase-3 definition (opposite sides
of alpha AND paired bootstrap 95 % interval of h(1) - h(0) excluding 0; 2,000 resamples of episodes drawn
once per dataset from seed_of('boot', panel, target, 'nearest'), as study/analysis.py); strict flip =
phase-3 A-1 (one-sided Clopper-Pearson, tail 0.05/8 per limit, L(0) > alpha and U(1) <= alpha).

Confirmatory (panel P1, scoring ft = independent bench, Holm at 0.05 over K1-K5):
  K1  (B1) ei15: proportion of datasets with a flip in a primary arm (transfer or icm) > 0.05; exact binomial
  K2  (B3) ei15: proportion of datasets with a piBO flip > 0.05; exact binomial
  K3  (B3) ei15: mean over datasets of h_piBO(0) - h_piBO(1) > 0; one-sided t-test
  K4  (B2) ucb15: as K1
  K5  (B2) ei30: as K1
Secondary (no correction): scoring f (in-sample) and the phase-3 reproduction; agreement f vs ft; per-arm flips,
strict flips and direction; overlap; placebo harm; P3 replication; the budget-30 band (q = 26) against the
6-node protected grid and against phase 5 (q = 11) on the same datasets, at n_k = 100 and at equal cost
(first 44 episodes per stratum, 27 x 44 = 1188 B runs); the acceptance ceiling of protected grids.
Usage: python analysis5c.py STAGE OUT.json
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_1samp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase5"))
import band as BD             # noqa: E402  (phase-5 band, D5-1 corrected)
from policies5c import C, CONDITIONS   # noqa: E402

RES = HERE.parent / "results"
DELTA, ALPHA, GAMMA = C.DELTA, C.ALPHA, 0.05
PRIMARY = ("transfer", "icm")
HYP = {"K1": ("ei15", PRIMARY), "K2": ("ei15", ("pibo",)), "K4": ("ucb15", PRIMARY), "K5": ("ei30", PRIMARY)}
EQUAL_COST_NK = 44


def holm(ps):
    order = np.argsort(ps)
    out, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def load(d):
    return [json.load(gzip.open(p, "rt")) for p in sorted(Path(d).glob("*.json.gz"))]


def per_record(rec, boot=2000):
    n = rec["episodes"]
    rng = np.random.default_rng(C.seed_of("boot", rec["panel"], rec["target"], "nearest"))
    idx = rng.integers(0, n, (boot, n))
    out = {}
    for c, spec in CONDITIONS.items():
        out[c] = {}
        for s in ("f", "ft"):
            c0 = np.array(rec["c0"][c][s])
            out[c][s] = {}
            for arm in spec["arms"]:
                D0 = np.array(rec["costs"][c][arm]["0.0"][s]) - c0
                D1 = np.array(rec["costs"][c][arm]["1.0"][s]) - c0
                x0, x1 = int(np.sum(D0 > DELTA)), int(np.sum(D1 > DELTA))
                h0, h1 = x0 / n, x1 / n
                diff = (D1 > DELTA).astype(float) - (D0 > DELTA).astype(float)
                ci = np.quantile(diff[idx].mean(1), [0.025, 0.975])
                flip = bool((h0 <= ALPHA) != (h1 <= ALPHA) and (ci[0] > 0 or ci[1] < 0))
                L0, U0 = BD.cp_bounds(x0, n, 0.05 / 8)
                L1, U1 = BD.cp_bounds(x1, n, 0.05 / 8)
                out[c][s][arm] = dict(h0=h0, h1=h1, flip=flip, flip_reject0_accept1=bool(flip and h0 > ALPHA),
                                      strict=bool(L0 > ALPHA and U1 <= ALPHA), strict_reverse=bool(L1 > ALPHA and U0 <= ALPHA),
                                      ci=[float(ci[0]), float(ci[1])], mean_cost_diff0=float(D0.mean()),
                                      mean_cost_diff1=float(D1.mean()))
        out[c]["overlap"] = {a: float(np.mean(rec["overlap"][c][a])) for a in spec["arms"]}
    return out


def panel_summary(recs):
    rows = [dict(target=r["target"], corr_f_ft=r["corr_f_ft"], argmax_same=r["argmax"]["f"] == r["argmax"]["ft"],
                 stats=per_record(r)) for r in recs]
    n = len(rows)
    out = dict(datasets=n, checks=dict(phase3_reproduced=all(r["check_phase3_reproduced"] for r in recs),
                                       placebo_rho1=all(all(r["check_placebo_rho1"].values()) for r in recs)))
    hyp = {}
    for k, (c, arms) in HYP.items():
        for s in ("ft", "f"):
            x = sum(any(r["stats"][c][s][a]["flip"] for a in arms) for r in rows)
            p = binomtest(x, n, 0.05, alternative="greater").pvalue
            hyp.setdefault(k, {})[s] = dict(condition=c, arms=list(arms), flips=int(x), proportion=x / n, p=float(p))
    for s in ("ft", "f"):
        d = np.array([r["stats"]["ei15"][s]["pibo"]["h0"] - r["stats"]["ei15"][s]["pibo"]["h1"] for r in rows])
        t = ttest_1samp(d, 0.0, alternative="greater") if np.ptp(d) > 0 else None
        hyp.setdefault("K3", {})[s] = dict(condition="ei15", arms=["pibo"], mean=float(d.mean()), sd=float(d.std(ddof=1)),
                                           p=float(t.pvalue) if t is not None else (0.0 if d.mean() > 0 else 1.0))
    out["hypotheses"] = hyp
    # secondaries
    per_arm = {}
    for c, spec in CONDITIONS.items():
        for s in ("f", "ft"):
            for a in spec["arms"]:
                st = [r["stats"][c][s][a] for r in rows]
                per_arm[f"{c}|{s}|{a}"] = dict(
                    flips=int(sum(x["flip"] for x in st)), flips_reject0_accept1=int(sum(x["flip_reject0_accept1"] for x in st)),
                    strict=int(sum(x["strict"] for x in st)), strict_reverse=int(sum(x["strict_reverse"] for x in st)),
                    h0_median=float(np.median([x["h0"] for x in st])), h1_median=float(np.median([x["h1"] for x in st])),
                    h0_minus_h1_mean=float(np.mean([x["h0"] - x["h1"] for x in st])),
                    overlap_median=float(np.median([r["stats"][c]["overlap"][a] for r in rows])),
                    mean_cost_diff0=float(np.mean([x["mean_cost_diff0"] for x in st])))
    out["per_arm"] = per_arm
    agree = {}
    for c, spec in CONDITIONS.items():
        for a in spec["arms"]:
            ff = np.array([r["stats"][c]["f"][a]["flip"] for r in rows])
            ft = np.array([r["stats"][c]["ft"][a]["flip"] for r in rows])
            h_f = np.array([[r["stats"][c]["f"][a]["h0"], r["stats"][c]["f"][a]["h1"]] for r in rows])
            h_t = np.array([[r["stats"][c]["ft"][a]["h0"], r["stats"][c]["ft"][a]["h1"]] for r in rows])
            dec_f, dec_t = h_f <= ALPHA, h_t <= ALPHA
            agree[f"{c}|{a}"] = dict(flips_f=int(ff.sum()), flips_ft=int(ft.sum()), flips_both=int((ff & ft).sum()),
                                     decisions_agree=float(np.mean(dec_f == dec_t)),
                                     corr_h0=float(np.corrcoef(h_f[:, 0], h_t[:, 0])[0, 1]) if np.ptp(h_f[:, 0]) > 0 else None)
    out["f_vs_ft"] = agree
    out["objective"] = dict(corr_f_ft_median=float(np.median([r["corr_f_ft"] for r in rows if r["corr_f_ft"] is not None])),
                            argmax_same=int(sum(r["argmax_same"] for r in rows)))
    out["timing_mean"] = {c: float(np.mean([r["timing"][c] for r in recs])) for c in CONDITIONS}
    return out, rows


def band30_summary(stage):
    recs = load(RES / "phase5c" / stage / "band30")
    if not recs:
        return None
    q = recs[0]["q"]
    phase5 = {}
    p5 = RES / "phase5" / stage / "analysis5.json"
    if p5.exists():
        for r in json.loads(p5.read_text())["curves"].get("P1", []):
            phase5[r["target"]] = {a: r["arms"][a]["bernstein"]["length"] for a in PRIMARY}
    rows = []
    for rec in recs:
        for a in PRIMARY:
            row = dict(target=rec["target"], arm=a)
            for s in ("f", "ft"):
                for label, nk in (("nk100", rec["stratum_n"]), ("equal_cost", EQUAL_COST_NK)):
                    counts = np.array([int(np.sum(np.array(st[s][:nk]) > DELTA)) for st in rec["bernstein"][a]])
                    lo, hi = BD.bernstein_band(counts, nk, GAMMA)
                    row[f"bernstein_{label}_{s}"] = BD.summary(BD.certify_polynomial(lo, hi, ALPHA))
                cells = rec["direct6"][a]
                nodes = np.array([c["rho"] for c in cells])
                m = len(cells[0][s])
                x = np.array([int(np.sum(np.array(c[s]) > DELTA)) for c in cells])
                glo, ghi = BD.cp_bounds(x, m, GAMMA / (2 * len(nodes)))
                row[f"protected6_{s}"] = BD.protected_summary(nodes, glo, ghi, ALPHA, q)
            row["phase5_q11_bernstein_f"] = phase5.get(rec["target"], {}).get(a)
            rows.append(row)

    def mean(key, sub="length"):
        v = [r[key][sub] for r in rows]
        return float(np.mean(v))
    out = dict(datasets=len(recs), curves=len(rows), q=q,
               checks_all_pass=bool(all(all(v.values()) for r in recs for v in r["checks"].values())))
    for s in ("f", "ft"):
        out[s] = dict(bernstein_nk100=mean(f"bernstein_nk100_{s}"), bernstein_equal_cost=mean(f"bernstein_equal_cost_{s}"),
                      protected6=mean(f"protected6_{s}"),
                      accept_reject_nk100=[mean(f"bernstein_nk100_{s}", "accept_length"), mean(f"bernstein_nk100_{s}", "reject_length")],
                      crossings_nk100=int(sum(r[f"bernstein_nk100_{s}"]["crossing"] for r in rows)))
    p5v = [r["phase5_q11_bernstein_f"] for r in rows if r["phase5_q11_bernstein_f"] is not None]
    out["phase5_q11_same_datasets_f"] = float(np.mean(p5v)) if p5v else None
    out["ceiling"] = {f"q{qq}": {f"accept_N{N}": float(2 * (N - 1) * (1 - (1 - ALPHA) ** (1 / qq))) for N in (6, 12, 24)}
                      for qq in (11, q)}
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("pilot", "confirmatory"))
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    summary, details = {}, {}
    for panel in ("P1", "P3"):
        recs = load(RES / "phase5c" / args.stage / "episodes" / panel)
        if recs:
            summary[panel], details[panel] = panel_summary(recs)
    if "P1" in summary:
        keys = ["K1", "K2", "K3", "K4", "K5"]
        ph = holm(np.array([summary["P1"]["hypotheses"][k]["ft"]["p"] for k in keys]))
        summary["confirmatory"] = {k: dict(**summary["P1"]["hypotheses"][k]["ft"], p_holm=float(p), supported=bool(p < 0.05))
                                   for k, p in zip(keys, ph)}
    b = band30_summary(args.stage)
    if b:
        summary["band30"], details["band30"] = b
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, details=details), indent=1) + "\n")
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
