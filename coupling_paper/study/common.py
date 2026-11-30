"""Frozen definitions shared by the confirmatory study (see coupling_paper/PROTOCOL.md).

Panels
  P1  primary      : real classification datasets, RBF-SVC search space, balanced accuracy
  P2  robustness   : same datasets, HistGradientBoosting search space, balanced accuracy
  P3  generalisation: real regression datasets, RBF-SVR search space, R^2 clipped at -1
Pilot datasets (3 per corpus, drawn with a fixed seed) are excluded from confirmatory analysis.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFESTS = {"classification": ROOT / "coupling_paper/phase2/results/corpus_manifest.json",
             "regression": ROOT / "coupling_paper/phase2/results/corpus_manifest_regression.json"}
sys.path.insert(0, str(ROOT / "reference"))

PANELS = {
    "P1": dict(corpus="classification", model="svc", metric="balanced_accuracy"),
    "P2": dict(corpus="classification", model="hgb", metric="balanced_accuracy"),
    "P3": dict(corpus="regression", model="svr", metric="r2_clipped"),
}
REPLICATES = 10            # validation splits r = 0..9 per dataset (70/30, stratified for classification)
GRID_SIDE = 8              # 8 x 8 = 64 configurations per search space
BUDGET = 15                # total queries including the 3-query prefix
PREFIX = 3
EPISODES = 200             # per dataset and source regime
RHOS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
ARMS = ("local", "transfer", "icm", "icm_0.25", "icm_0.1")   # local = placebo arm
PRIMARY_ARMS = ("transfer", "icm")                           # H1 decision arms
GRADIENT_ARMS = ("transfer", "icm", "icm_0.25", "icm_0.1")   # H2/H4: shadowing gradient
ICM_ARM_CORRELATION = {"icm": 0.5, "icm_0.25": 0.25, "icm_0.1": 0.1}
REGIMES = ("nearest", "random")
DELTA = 0.005              # primary harm tolerance (utility units)
ALPHA = 0.10               # tolerated harm probability for the transfer decision
LENGTH_SCALE = 0.25
MIXTURE_FLOOR = 0.1
PILOT_SEED = 20261128


def seed_of(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def grid_points():
    u = np.linspace(0, 1, GRID_SIDE)
    return np.array([(a, b) for a in u for b in u])


def space(model, d):
    """Configuration list in the same order as grid_points(). gamma is scaled by 1/d."""
    out = []
    if model in ("svc", "svr"):
        for a in np.linspace(-2, 3, GRID_SIDE):            # log10 C
            for b in np.linspace(-3, 2, GRID_SIDE):        # log10 (gamma * d)
                out.append(dict(C=10 ** a, gamma=10 ** b / d))
    elif model == "hgb":
        for a in np.linspace(-2.5, 0, GRID_SIDE):          # log10 learning rate
            for b in range(2, 2 + GRID_SIDE):              # log2 max_leaf_nodes = 2..9
                out.append(dict(learning_rate=10 ** a, max_leaf_nodes=2 ** b))
    else:
        raise ValueError(model)
    return out


def manifest(corpus):
    return json.loads(MANIFESTS[corpus].read_text())


def real_datasets(corpus):
    return sorted((d for d in manifest(corpus)["datasets"] if not d["artificial"]), key=lambda d: d["key"])


def artificial_datasets(corpus):
    return sorted((d for d in manifest(corpus)["datasets"] if d["artificial"]), key=lambda d: d["key"])


def pilot_keys(corpus):
    keys = [d["key"] for d in real_datasets(corpus)]
    rng = np.random.default_rng(PILOT_SEED + (0 if corpus == "classification" else 1))
    return sorted(rng.choice(keys, 3, replace=False).tolist())


def confirmatory(corpus):
    pilot = set(pilot_keys(corpus))
    return [d for d in real_datasets(corpus) if d["key"] not in pilot]


def metafeatures(d, corpus):
    """For nearest-source selection: available before any target outcome."""
    base = [np.log(max(d.get("rows") or d["n_used"], 1)), np.log(d["d_used"])]
    if corpus == "classification":
        props = d["fingerprint"][1]
        base += [np.log(d["classes_used"] + 1), np.log(max(min(props), 1e-3))]
    return np.array(base)
