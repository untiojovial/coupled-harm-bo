"""Phase-5 secondary study: posterior paired-rollout gate (PRG, draft C) on the real panels (PROTOCOL5.md §8).

Decision time t = 3 (after the shared prefix). For phase-3 episodes m = 0..49 (same seeds, so same prefix and
prefix observations as the archived episodes), the gate decides between local and arm B in {transfer, icm}
using two world models, the arms' own Bayesian models of the target on the standardised scale:
  W0  local GP (RBF, length scale 0.25, noise as the policies) conditioned on the prefix;
  W1  fixed ICM (correlation 0.5) conditioned on the source archive and the prefix.
For each model, S = 16 joint posterior draws f over the 64 configurations; observations f + N(0, noise),
prefix fixed to its real values; local, transfer and icm continue from their real post-prefix states on the
same simulated world (pathwise coupling); D = C_B(f) - C_local(f) (mean simple regret, queries 4..15).
Stored per episode and arm: per-model mean of D, per-model share of D > delta / sd, and the posterior model
weights from the exact marginal likelihoods of the prefix. Decisions and their evaluation (with the
phase-3 archived costs of the gated arm at every rho) are in analysis5.py.
"""
import argparse
import copy
import gzip
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "study"))
import common as C            # noqa: E402
import episodes as E          # noqa: E402
from axisforge_bo.models import ExactGP, StationaryKernel  # noqa: E402

from episodes5 import Runner  # noqa: E402

RES = HERE.parent / "results"
EPISODES = 50
SAMPLES = 16
ARMS = ("transfer", "icm")


def gauss_logpdf(r, cov):
    sign, logdet = np.linalg.slogdet(cov)
    return float(-0.5 * (r @ np.linalg.solve(cov, r) + logdet + len(r) * np.log(2 * np.pi)))


def world_models(rn, prefix, zp):
    noise = rn.P.noise
    gp = ExactGP(StationaryKernel(length_scale=C.LENGTH_SCALE), noise_variance=noise).fit(E.GRID[prefix], zp)
    m0, S0 = gp.predict_joint(E.GRID)
    l0 = gp.log_marginal_likelihood()
    icm = copy.deepcopy(rn.P.proto["icm"])
    tx = np.column_stack((E.GRID[prefix], np.full(len(prefix), icm.task)))
    pm, pc = icm.model.predict_joint(tx)
    l1 = gauss_logpdf(zp - pm, pc + noise * np.eye(len(prefix)))
    for i, v in zip(prefix, zp):
        icm.observe(E.GRID[i], v)
    m1, S1 = icm.model.predict_joint(np.column_stack((E.GRID, np.full(len(E.GRID), icm.task))))
    return [(m0, S0, l0), (m1, S1, l1)]


def sample_paths(mean, cov, n, rng):
    vals, vecs = np.linalg.eigh((cov + cov.T) / 2)
    root = vecs * np.sqrt(np.clip(vals, 0, None))
    return mean + rng.normal(size=(n, len(mean))) @ root.T


def run_target(job):
    panel, target, source, tables, archive, out = job
    path = out / f"{target}__nearest.json.gz"
    if path.exists():
        return target, "cached"
    U_t = np.array(json.loads((tables / f"{target}.json").read_text())["U"])
    U_s = np.array(json.loads((tables / f"{source}.json").read_text())["U"])
    rn = Runner(U_t, U_s)
    N, R = rn.N, rn.R
    old = json.load(gzip.open(archive, "rt"))
    delta_std = C.DELTA / rn.P.sd
    rec = dict(panel=panel, target=target, source=source, episodes=EPISODES, samples=SAMPLES, delta_std=delta_std,
               prefix_matches_phase3=True, ep=[])
    for m in range(EPISODES):
        rng = np.random.default_rng(C.seed_of("episode", panel, target, "nearest", m))   # phase-3 generator order
        prefix = rng.choice(N, C.PREFIX, replace=False)
        xi = rng.integers(0, R, N)
        rec["prefix_matches_phase3"] &= prefix.tolist() == old["prefix"][m]
        zx = rn.z(xi)
        zp = zx[prefix]
        states = {k: rn.state(k, prefix, zx) for k in ("local",) + ARMS}
        prng = np.random.default_rng(C.seed_of("p5-prg", panel, target, m))
        ep = dict(logml=[], models=[])
        for mean, cov, logml in world_models(rn, prefix, zp):
            ep["logml"].append(logml)
            D = {a: [] for a in ARMS}
            for f in sample_paths(mean, cov, SAMPLES, prng):
                sim = f + prng.normal(0, np.sqrt(rn.P.noise), N)
                sim[prefix] = zp
                c = {k: E.cost(rn.continue_run(states[k], prefix, lambda s, j: sim[j]), f) for k in states}
                for a in ARMS:
                    D[a].append(c[a] - c["local"])
            ep["models"].append({a: dict(mean=float(np.mean(D[a])), harm=float(np.mean(np.array(D[a]) > delta_std)),
                                         D=[round(v, 6) for v in D[a]]) for a in ARMS})
        lml = np.array(ep["logml"])
        ep["w"] = (np.exp(lml - logsumexp(lml))).tolist()
        rec["ep"].append(ep)
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump(rec, fh)
    tmp.replace(path)
    return target, "done"


def jobs(stage, panel):
    base = RES / ("pilot" if stage == "pilot" else "confirmatory")
    tables, episodes = base / "tables" / panel, base / "episodes" / panel
    out = RES / "phase5" / stage / "prg" / panel
    js = []
    for p in sorted(episodes.glob("*__nearest.json.gz")):
        r = json.load(gzip.open(p, "rt"))
        if "excluded" in r:
            continue
        js.append((panel, r["target"], r["source"], tables, p, out))
    return js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("pilot", "confirmatory"))
    ap.add_argument("--panel", required=True, choices=("P1", "P3"))
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    js = jobs(args.stage, args.panel)[args.chunk::args.nchunks]
    if args.limit:
        js = js[:args.limit]
    with Pool(args.workers) as pool:
        for target, status in pool.imap_unordered(run_target, js):
            print(target, status, flush=True)


if __name__ == "__main__":
    main()
