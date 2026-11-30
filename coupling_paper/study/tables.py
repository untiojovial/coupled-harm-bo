"""Utility tables U[config, replicate] for one panel (see PROTOCOL.md, section 3).

For each dataset: REPLICATES stratified (classification) or plain (regression) 70/30
train/validation splits with seeds derived from the dataset key; every configuration of
the panel's search space is fitted on each training part (standardisation inside the
pipeline) and scored on the validation part. One JSON file per dataset, written atomically,
so interrupted runs resume. Failed fits are recorded and scored as the worst value of the
metric (0 for balanced accuracy, -1 for clipped R^2), a rule fixed in advance.
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

import common as C


def fit_score(model, cfg, Xtr, ytr, Xva, yva, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model == "svc":
            est = make_pipeline(StandardScaler(), SVC(C=cfg["C"], gamma=cfg["gamma"], max_iter=200000, cache_size=500))
            est.fit(Xtr, ytr)
            return float(balanced_accuracy_score(yva, est.predict(Xva)))
        if model == "hgb":
            est = HistGradientBoostingClassifier(learning_rate=cfg["learning_rate"], max_leaf_nodes=cfg["max_leaf_nodes"],
                                                 max_iter=100, early_stopping=False, random_state=seed)
            est.fit(Xtr, ytr)
            return float(balanced_accuracy_score(yva, est.predict(Xva)))
        if model == "svr":
            mu, sd = ytr.mean(), ytr.std() or 1.0
            est = make_pipeline(StandardScaler(), SVR(C=cfg["C"], gamma=cfg["gamma"], epsilon=0.1, max_iter=200000, cache_size=500))
            est.fit(Xtr, (ytr - mu) / sd)
            return float(max(-1.0, r2_score(yva, est.predict(Xva) * sd + mu)))
    raise ValueError(model)


def one(job):
    panel, key, cache, out = job
    target = out / f"{key}.json"
    if target.exists():
        return key, "cached"
    spec = C.PANELS[panel]
    data = np.load(cache / f"{key}{'' if spec['corpus'] == 'classification' else '-reg'}.npz")
    X, y = data["X"].astype(float), data["y"]
    seed = C.seed_of("splits", key)
    splitter = (StratifiedShuffleSplit if spec["corpus"] == "classification" else ShuffleSplit)(
        n_splits=C.REPLICATES, test_size=0.3, random_state=seed % (2 ** 31))
    cfgs = C.space(spec["model"], X.shape[1])
    worst = 0.0 if spec["corpus"] == "classification" else -1.0
    U = np.full((len(cfgs), C.REPLICATES), np.nan)
    failures, started = 0, time.perf_counter()
    for r, (tr, va) in enumerate(splitter.split(X, y)):
        for i, cfg in enumerate(cfgs):
            try:
                U[i, r] = fit_score(spec["model"], cfg, X[tr], y[tr], X[va], y[va], seed=r)
            except Exception:
                U[i, r] = worst
                failures += 1
    rec = dict(panel=panel, key=key, model=spec["model"], metric=spec["metric"], configs=cfgs, U=U.tolist(),
               failures=failures, seconds=round(time.perf_counter() - started, 2), n=int(len(y)), d=int(X.shape[1]))
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec) + "\n")
    tmp.replace(target)
    return key, rec["seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", choices=list(C.PANELS))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subset", choices=["pilot", "confirmatory", "artificial"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    corpus = C.PANELS[args.panel]["corpus"]
    keys = {"pilot": C.pilot_keys(corpus), "confirmatory": [d["key"] for d in C.confirmatory(corpus)],
            "artificial": [d["key"] for d in C.artificial_datasets(corpus)]}[args.subset]
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.panel, k, args.cache, args.out) for k in keys]
    with Pool(args.workers) as pool:
        for key, status in pool.imap_unordered(one, jobs):
            print(key, status, flush=True)


if __name__ == "__main__":
    main()
