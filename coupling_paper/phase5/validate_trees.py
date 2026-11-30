"""Phase-5 validity check V1 (PROTOCOL5.md section 5): full experiments on exact enumerable worlds.

Cases from trees.make_cases(seed=1, label) (label 'p5-trees-dev' during development, 'p5-trees-confirmatory'
after the freeze). For each case and per-stratum size n_k in (30, 100): 2000 full experiments of every method at
equal budget (q+1)*n_k; the LP grid on the first 50 experiments at n_k = 100. Writes JSON with per-case results.
Usage: python validate_trees.py LABEL OUT.json
"""
import json
import sys
from pathlib import Path

from multiprocessing import Pool

import numpy as np

import trees as T

REPS = 2000
NK = (30, 100)


def one(args):
    label, ci = args
    w = T.make_cases(1, label)[0][ci]
    r = np.linspace(0, 1, 401)
    h = w.h(r)
    row = dict(name=w.name, n=w.n, R=w.R, q=w.q, delta=w.delta, alpha=w.alpha, a=w.a.tolist(),
               h0=float(h[0]), h1=float(h[-1]), hmax=float(h.max()), hmin=float(h.min()), runs={})
    for nk in NK:
        rng = np.random.default_rng(T.BD_seed(f"{ci}|{nk}", label + "|experiments"))
        row["runs"][str(nk)] = T.evaluate(w, rng, nk, REPS, with_lp=(nk == 100))
    print(w.name, json.dumps(row["runs"]["100"]["bernstein"]), flush=True)
    return row


def main(label, out):
    cases, info = T.make_cases(1, label)
    res = dict(label=label, search=info, reps=REPS)
    with Pool(4) as pool:
        res["cases"] = pool.map(one, [(label, ci) for ci in range(len(cases))])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
