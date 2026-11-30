"""Phase-5c exploratory analyses (outside the frozen code; labelled exploratory in FASE5C_RESULTADOS.md).

X1  Mechanism ordering, paired by dataset: h(0) - h(1) of the mixture against pi-BO, and pi-BO against ICM
    (one-sided paired t and sign counts; uncorrected).
X2  Overlap against the coupling shift h(0) - h(1): Spearman within each arm and pooled over the transfer arms,
    and the mean shift by overlap bin (the data of figure 4).
X3  Do the transfer flips coincide with flips of the placebo (A against itself, arm "local")?
X4  Budget-30 band: certified crossings at q = 11 (phase 5) on the same 50 datasets and arms; curves accepted
    on the whole of [0, 1]; equal-cost acceptance (Proposition 4 predicts none, n_k = 44 < 67).
Usage (from phase5c/): python exploratory5c.py ANALYSIS5C.json OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RES = Path(__file__).resolve().parents[1] / "results"
TRANSFER_ARMS = ("transfer", "icm", "pibo")


def shifts(rows, cond, score, arm):
    return np.array([r["stats"][cond][score][arm]["h0"] - r["stats"][cond][score][arm]["h1"] for r in rows])


def x1(details):
    out = {}
    for panel, rows in details.items():
        for cond in ("ei15", "ei30"):
            for a, b in (("transfer", "pibo"), ("pibo", "icm")):
                d = shifts(rows, cond, "ft", a) - shifts(rows, cond, "ft", b)
                t = stats.ttest_1samp(d, 0.0, alternative="greater")
                out[f"{panel}|{cond}|{a}>{b}"] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), p=float(t.pvalue),
                                                     greater=int((d > 0).sum()), less=int((d < 0).sum()), n=len(d))
    return out


def x2(details):
    out = {}
    bins = [0.0, 0.5, 0.7, 0.9, 0.98, 1.0001]
    for panel, rows in details.items():
        for cond in ("ei15", "ucb15", "ei30"):
            arms = [a for a in TRANSFER_ARMS if a in rows[0]["stats"][cond]["ft"]]
            ov_all, sh_all = [], []
            for a in arms:
                ov = np.array([r["stats"][cond]["overlap"][a] for r in rows])
                sh = shifts(rows, cond, "ft", a)
                rho = stats.spearmanr(ov, sh)
                out[f"{panel}|{cond}|{a}"] = dict(spearman=float(rho.statistic), p=float(rho.pvalue))
                ov_all.append(ov)
                sh_all.append(sh)
            ov, sh = np.concatenate(ov_all), np.concatenate(sh_all)
            rho = stats.spearmanr(ov, sh)
            idx = np.digitize(ov, bins) - 1
            out[f"{panel}|{cond}|pooled"] = dict(
                spearman=float(rho.statistic), p=float(rho.pvalue),
                by_bin={f"[{bins[i]:.2f},{min(bins[i + 1], 1):.2f}]": dict(n=int((idx == i).sum()),
                                                                          mean_shift=float(sh[idx == i].mean()) if (idx == i).any() else None)
                        for i in range(len(bins) - 1)})
    return out


def x3(details):
    out = {}
    for panel, rows in details.items():
        for cond in ("ei15", "ucb15", "ei30"):
            arms = [a for a in TRANSFER_ARMS if a in rows[0]["stats"][cond]["ft"]]
            placebo = {r["target"] for r in rows if r["stats"][cond]["ft"]["local"]["flip"]}
            for a in arms:
                fl = {r["target"] for r in rows if r["stats"][cond]["ft"][a]["flip"]}
                out[f"{panel}|{cond}|{a}"] = dict(flips=len(fl), also_placebo=len(fl & placebo), placebo_flips=len(placebo))
    return out


def x4(rows_band):
    p5 = json.loads((RES / "phase5" / "confirmatory" / "analysis5.json").read_text())["curves"]["P1"]
    p5 = {r["target"]: r for r in p5}
    targets = sorted({r["target"] for r in rows_band})
    out = dict(curves=len(rows_band))
    out["phase5_q11_crossings_same"] = int(sum(p5[r["target"]]["arms"][r["arm"]]["bernstein"]["crossing"] for r in rows_band))
    for s in ("f", "ft"):
        out[s] = dict(
            nk100_accept_whole=int(sum(r[f"bernstein_nk100_{s}"]["accept_length"] >= 1 - 1e-9 for r in rows_band)),
            nk100_any_reject=int(sum(r[f"bernstein_nk100_{s}"]["reject_length"] > 0 for r in rows_band)),
            nk100_undecided_whole=int(sum(r[f"bernstein_nk100_{s}"]["length"] == 0 for r in rows_band)),
            equal_cost_any_accept=int(sum(r[f"bernstein_equal_cost_{s}"]["accept_length"] > 0 for r in rows_band)),
            equal_cost_any_reject=int(sum(r[f"bernstein_equal_cost_{s}"]["reject_length"] > 0 for r in rows_band)),
            nk100_by_arm={a: float(np.mean([r[f"bernstein_nk100_{s}"]["length"] for r in rows_band if r["arm"] == a]))
                          for a in ("transfer", "icm")})
    out["targets"] = len(targets)
    return out


def main(path, out_path):
    a = json.loads(Path(path).read_text())
    details = {p: a["details"][p] for p in ("P1", "P3")}
    res = dict(x1_mechanism_ordering=x1(details), x2_overlap_vs_shift=x2(details),
               x3_flips_vs_placebo=x3(details), x4_band30=x4(a["details"]["band30"]))
    Path(out_path).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
