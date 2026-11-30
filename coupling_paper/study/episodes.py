"""Coupled paired episodes on the utility tables (see PROTOCOL.md, section 4).

World: a split index r_x ~ U{0..R-1} for every configuration x; observing x returns U[x, r_x].
Latent objective: f(x) = mean_r U[x, r]. Cost: mean simple regret of f over queries 4..B.
Arm A is always local GP-EI on world xi. Arm B in {local (placebo), transfer (archived
prequential mixture), icm (archived fixed ICM)} runs on eta_rho: each non-prefix coordinate keeps
xi_x with probability rho (common uniform u_x across rho values) and otherwise takes an
independent draw. The prefix (3 random configurations) and its noise are shared.
"""
import argparse
import copy
import gzip
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common as C
from research_grasping.contextual_transfer.baselines import FixedICM
from research_grasping.contextual_transfer.model import AdaptiveTransfer, Source

GRID = C.grid_points()


class FixedICMnd(FixedICM):
    """Archived fixed-ICM baseline; only change: observe() keeps every input coordinate
    (the archived version stores x[0], i.e. assumes one dimension)."""

    def observe(self, x, y):
        x = np.asarray(x, float).ravel()
        new_x = np.vstack((self.x, np.r_[x, self.task][None, :]))
        new_y = np.append(self.y, y)
        from axisforge_bo.models import ExactGP
        self.model = ExactGP(self.kernel, self.noise).fit(new_x, new_y)
        self.x, self.y = new_x, new_y
        self.target_y.append(float(y))


def load_tables(directories):
    return {p.stem: np.array(json.loads(p.read_text())["U"]) for d in directories for p in sorted(Path(d).glob("*.json"))}


def choose_source(target, pool, regime, panel, corpus, meta):
    others = sorted(k for k in pool if k != target)
    if regime == "random":
        return others[np.random.default_rng(C.seed_of("random-source", panel, target)).integers(len(others))]
    M = np.array([C.metafeatures(meta[k], corpus) for k in sorted(pool)])
    mu, sd = M.mean(0), np.where(M.std(0) > 0, M.std(0), 1)
    z = {k: (C.metafeatures(meta[k], corpus) - mu) / sd for k in pool}
    return min(others, key=lambda k: (float(np.sum((z[k] - z[target]) ** 2)), k))


class Policies:
    """Fresh archived policy objects for one (target, source) pair; models are deep-copied per run."""

    def __init__(self, U_source):
        f_src = U_source.mean(1)
        self.mu, self.sd = float(f_src.mean()), float(max(f_src.std(), 1e-3))
        self.noise = float(max(1e-4, (np.median(U_source.std(1)) / self.sd) ** 2))
        src = Source("source", np.array([0.]), GRID, (f_src - self.mu) / self.sd, 0.)
        kw = dict(target_time=1., dimension=2, length_scale=C.LENGTH_SCALE, noise_variance=self.noise, k=1,
                  floor=C.MIXTURE_FLOOR)
        self.proto = {"local": AdaptiveTransfer([0.], [], **kw), "transfer": AdaptiveTransfer([0.], [src], **kw)}
        for arm, corr in C.ICM_ARM_CORRELATION.items():
            self.proto[arm] = FixedICMnd([src], noise=self.noise, length_scale=C.LENGTH_SCALE, correlation=corr)

    def run(self, kind, obs, prefix):
        model = copy.deepcopy(self.proto[kind])
        z = (obs - self.mu) / self.sd
        selected = list(prefix)
        for i in selected:
            model.observe(GRID[i], z[i])
        while len(selected) < C.BUDGET:
            a = model.acquisition(GRID)
            a[selected] = -np.inf
            i = int(np.argmax(a))
            model.observe(GRID[i], z[i])
            selected.append(i)
        return selected


def cost(indices, f):
    regret = np.minimum.accumulate(f.max() - f[np.asarray(indices)])
    return float(regret[C.PREFIX:].mean())


def run_target(job):
    panel, target, regime, source, U_t, U_s, out = job
    path = out / f"{target}__{regime}.json.gz"
    if path.exists():
        return target, regime, "cached"
    f = U_t.mean(1)
    R = U_t.shape[1]
    if np.ptp(f) == 0:          # PROTOCOL section 10: constant objective -> excluded and reported
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with gzip.open(tmp, "wt") as fh:
            json.dump(dict(panel=panel, target=target, regime=regime, source=source, excluded="constant objective"), fh)
        tmp.replace(path)
        return target, regime, "excluded"
    pol = Policies(U_s)
    n = len(GRID)
    rec = dict(panel=panel, target=target, regime=regime, source=source, episodes=C.EPISODES, rhos=list(C.RHOS),
               c0=[], costs={a: {str(r): [] for r in C.RHOS} for a in C.ARMS},
               same_trajectory={a: [] for a in C.ARMS}, divergence={a: [] for a in C.ARMS},
               overlap={a: [] for a in C.ARMS}, prefix=[])
    for m in range(C.EPISODES):
        rng = np.random.default_rng(C.seed_of("episode", panel, target, regime, m))
        prefix = rng.choice(n, C.PREFIX, replace=False)
        xi = rng.integers(0, R, n)
        fresh = rng.integers(0, R, n)
        u = rng.uniform(size=n)
        obs_a = U_t[np.arange(n), xi]
        traj0 = pol.run("local", obs_a, prefix)
        rec["c0"].append(round(cost(traj0, f), 7))
        rec["prefix"].append(prefix.tolist())
        for rho in C.RHOS:
            eta = np.where(u < rho, xi, fresh)
            eta[prefix] = xi[prefix]
            obs_b = U_t[np.arange(n), eta]
            for arm in C.ARMS:
                traj = pol.run(arm, obs_b, prefix)   # placebo at rho=1 re-run: determinism check
                rec["costs"][arm][str(rho)].append(round(cost(traj, f), 7))
                if rho == 1.0:
                    rec["same_trajectory"][arm].append(bool(traj == traj0))
                    rec["divergence"][arm].append(next((t for t in range(C.PREFIX, C.BUDGET) if traj[t] != traj0[t]), C.BUDGET))
                    shared = len(set(traj[C.PREFIX:]) & set(traj0[C.PREFIX:]))
                    rec["overlap"][arm].append(round(shared / (C.BUDGET - C.PREFIX), 4))
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump(rec, fh)
    tmp.replace(path)
    return target, regime, "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", choices=list(C.PANELS))
    ap.add_argument("--tables", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subset", choices=["pilot", "confirmatory", "artificial"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    corpus = C.PANELS[args.panel]["corpus"]
    tables = load_tables(args.tables)
    meta = {d["key"]: d for d in C.manifest(corpus)["datasets"]}
    keys = {"pilot": C.pilot_keys(corpus), "confirmatory": [d["key"] for d in C.confirmatory(corpus)],
            "artificial": [d["key"] for d in C.artificial_datasets(corpus)]}[args.subset]
    # source pool: the analysed subset itself (pilot sources come from the pilot set; artificial
    # controls draw sources from the confirmatory set, whose tables must then be passed in --tables)
    pool = [k for k in (keys if args.subset != "artificial" else [d["key"] for d in C.confirmatory(corpus)]) if k in tables]
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for t in keys:
        for regime in C.REGIMES:
            s = choose_source(t, pool if t in pool else pool + [t], regime, args.panel, corpus, meta)
            jobs.append((args.panel, t, regime, s, tables[t], tables[s], args.out))
    with Pool(args.workers) as p:
        for res in p.imap_unordered(run_target, jobs):
            print(*res, flush=True)


if __name__ == "__main__":
    main()
