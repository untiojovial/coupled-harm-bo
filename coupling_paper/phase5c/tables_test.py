"""Phase-5c B1: independent evaluation bench (PROTOCOL5C.md section 3).

For every target dataset: REPLICATES new 70/30 splits (stratified for classification) drawn with the seed
seed_of('splits-test', key), independent of the phase-3 split seed seed_of('splits', key). Every configuration
is fitted and scored exactly as in the frozen study/tables.py (same fit_score, same failure rule). The test
objective is f_test(x) = mean over the new splits; optimisers keep observing the phase-3 table U[x, r_x], so
observation noise and the evaluation objective no longer share any split.
Usage: python tables_test.py PANEL STAGE --cache DIR [--workers 4]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "study"))
import common as C          # noqa: E402  (frozen)
import tables as T          # noqa: E402  (frozen fit_score)

RES = HERE.parent / "results"


def one(job):
    panel, key, cache, out = job
    target = out / f"{key}.json"
    if target.exists():
        return key, "cached"
    spec = C.PANELS[panel]
    data = np.load(cache / f"{key}{'' if spec['corpus'] == 'classification' else '-reg'}.npz")
    X, y = data["X"].astype(float), data["y"]
    seed = C.seed_of("splits-test", key)
    splitter = (StratifiedShuffleSplit if spec["corpus"] == "classification" else ShuffleSplit)(
        n_splits=C.REPLICATES, test_size=0.3, random_state=seed % (2 ** 31))
    cfgs = C.space(spec["model"], X.shape[1])
    worst = 0.0 if spec["corpus"] == "classification" else -1.0
    U = np.full((len(cfgs), C.REPLICATES), np.nan)
    failures, started = 0, time.perf_counter()
    for r, (tr, va) in enumerate(splitter.split(X, y)):
        for i, cfg in enumerate(cfgs):
            try:
                U[i, r] = T.fit_score(spec["model"], cfg, X[tr], y[tr], X[va], y[va], seed=r)
            except Exception:
                U[i, r] = worst
                failures += 1
    rec = dict(panel=panel, key=key, model=spec["model"], metric=spec["metric"], split_seed_label="splits-test",
               U=U.tolist(), failures=failures, seconds=round(time.perf_counter() - started, 2))
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec) + "\n")
    tmp.replace(target)
    return key, rec["seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", choices=("P1", "P3"))
    ap.add_argument("stage", choices=("pilot", "confirmatory"))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    corpus = C.PANELS[args.panel]["corpus"]
    keys = C.pilot_keys(corpus) if args.stage == "pilot" else [d["key"] for d in C.confirmatory(corpus)]
    out = RES / "phase5c" / args.stage / "tables_test" / args.panel
    out.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        for key, status in pool.imap_unordered(one, [(args.panel, k, args.cache, out) for k in keys]):
            print(key, status, flush=True)


if __name__ == "__main__":
    main()
