"""Phase-5 exploratory analyses (outside the frozen code; labelled exploratory in FASE5_RESULTADOS.md).

E1  Certified crossings vs the phase-3 strict decision changes (A-1 of FASE3_RESULTADOS.md: one-sided
    Clopper-Pearson with tail 0.05/8 per limit, L(0) > 0.10 and U(1) <= 0.10 in one arm), per dataset,
    and the direction / location of each Bernstein crossing.
E2  PRG-robust (and PRG-Bayes) against the randomised always/never frontier, pooled over arms.
E3  LP-12 decision errors in the exact case interior_3 (n_k = 100, first 50 experiments): are they all
    in experiments whose 12 node intervals miss the exact h at some node?
Usage (from phase5/): python exploratory5.py ANALYSIS5.json OUT.json
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

import analysis5 as A
import band as BD
import trees as T

RES = Path(__file__).resolve().parents[1] / "results"


def e1(curves):
    out = {}
    for panel in ("P1", "P3"):
        strict = set()
        for f in sorted((RES / "confirmatory" / "episodes" / panel).glob("*__nearest.json.gz")):
            o = json.load(gzip.open(f, "rt"))
            c0, name = np.array(o["c0"]), f.name.split("__")[0]
            for arm in A.ARMS:
                x = {r: int(np.sum(np.array(o["costs"][arm][r]) - c0 > A.DELTA)) for r in ("0.0", "1.0")}
                L0, _ = BD.cp_bounds(x["0.0"], len(c0), 0.05 / 8)
                _, U1 = BD.cp_bounds(x["1.0"], len(c0), 0.05 / 8)
                if L0 > A.ALPHA and U1 <= A.ALPHA:
                    strict.add(name)
        sets = {m: sorted(r["target"] for r in curves[panel] if any(r["arms"][a][m]["crossing"] for a in A.ARMS))
                for m in ("bernstein", "protected_6", "protected_12", "lp_12")}
        loc = []
        for r in curves[panel]:
            for a in A.ARMS:
                c = r["arms"][a]
                if not c["bernstein"]["crossing"]:
                    continue
                lo, hi = BD.bernstein_band(np.array(c["counts"]), 100, A.GAMMA)
                d = BD.certify_polynomial(lo, hi, A.ALPHA)
                acc, rej = np.where(d == 1)[0] / BD.PIECES, np.where(d == -1)[0] / BD.PIECES
                loc.append(dict(target=r["target"], arm=a, reject=[float(rej.min()), float(rej.max() + 1 / BD.PIECES)],
                                accept=[float(acc.min()), float(acc.max() + 1 / BD.PIECES)]))
        out[panel] = dict(phase3_strict=sorted(strict), crossings=sets,
                          inside_phase3=({m: len(set(v) & strict) for m, v in sets.items()}), bernstein_locations=loc)
    return out


def e2():
    out = {}
    for panel in ("P1", "P3"):
        rows = A.prg_rows("confirmatory", panel)
        for rho in ("1.0", "0.0"):
            def pooled(g, key):
                return float(np.mean([r["arms"][a][f"{g}|{rho}"][key] for r in rows for a in A.ARMS]))
            hA, hN, cA, cN = pooled("always", "harm"), pooled("never", "harm"), pooled("always", "cost"), pooled("never", "cost")
            for g in ("bayes", "robust"):
                hG, cG = pooled(g, "harm"), pooled(g, "cost")
                lam = float(np.clip((hG - hN) / (hA - hN), 0, 1))
                out[f"{panel}|{rho}|{g}"] = dict(ratio=hG / hA, excess=cG - (cN + lam * (cA - cN)), cost=cG,
                                                 frontier_cost=cN + lam * (cA - cN))
    return out


def e3(label="p5-trees-confirmatory", name="interior_3", n_k=100, reps=2000, lp_reps=50):
    cases, _ = T.make_cases(1, label)
    ci = [c.name for c in cases].index(name)
    w = cases[ci]
    rng = np.random.default_rng(T.BD_seed(f"{ci}|{n_k}", label + "|experiments"))
    w.strata_counts(rng, n_k, reps)                       # same stream order as trees.evaluate
    budget = n_k * (w.q + 1)
    w.node_counts(rng, np.array([0, .25, .5, .75, .9, 1.]), budget // 6, reps)
    nodes = np.linspace(0, 1, 12)
    c = w.node_counts(rng, nodes, budget // 12, reps)
    glo, ghi = BD.cp_bounds(c, budget // 12, A.GAMMA / (2 * len(nodes)))
    tn = w.h(nodes)
    cov = np.all((glo <= tn + 1e-12) & (tn <= ghi + 1e-12), axis=1)
    hf = w.h(np.linspace(0, 1, 20001))
    pmax = hf[:-1].reshape(BD.LP_PIECES, -1).max(1)
    pmin = hf[:-1].reshape(BD.LP_PIECES, -1).min(1)
    errs = []
    for rr in range(lp_reps):
        dec, _ = BD.lp_certify(nodes, glo[rr], ghi[rr], w.alpha, w.q)
        errs.append(bool(np.any((dec == 1) & (pmax > w.alpha)) or np.any((dec == -1) & (pmin <= w.alpha))))
    errs = np.array(errs)
    return dict(case=name, lp_reps=lp_reps, lp_errors=int(errs.sum()),
                node_miss_first50=int((~cov[:lp_reps]).sum()), node_miss_rate_all=float(1 - cov.mean()),
                errors_with_node_miss=int((errs & ~cov[:lp_reps]).sum()),
                errors_with_node_cover=int((errs & cov[:lp_reps]).sum()))


def main(analysis, out):
    curves = json.loads(Path(analysis).read_text())["curves"]
    res = dict(E1=e1(curves), E2=e2(), E3=e3())
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(E1={p: dict(inside=v["inside_phase3"], strict=len(v["phase3_strict"])) for p, v in res["E1"].items()},
                          E2=res["E2"], E3=res["E3"]), indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
