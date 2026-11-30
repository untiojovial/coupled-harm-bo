"""Phase-4 coupled paired episodes (see PROTOCOL4.md).

Suite jobs (primary): target = instance i of a synthetic family, latent utility u (suite.latent).
  World: a standard Gaussian noise field xi over the 64 grid configurations; observing x returns
  u(x) + sigma * xi_x.  Coupling: Ornstein-Uhlenbeck / Mehler, eta_rho = rho xi + sqrt(1-rho^2) zeta
  with zeta common to all rho; the 3-query prefix and its noise are shared (eta = xi on the prefix).
  Source regimes: 'related' = instance 1 of the same family, 'unrelated' = instance 1 of another
  family chosen with a fixed seed.  Noise level sigma in {LEVELS}.
Real jobs (secondary G6): phase-3 P1 tables, the frozen phase-3 discrete coupling and episode seeds,
  arms local (recomputed; c0 must equal the phase-3 record) and rgpe.
Arms: local (placebo), transfer (archived mixture), icm / icm_0.25 / icm_0.1 (archived fixed ICM,
  n-d observe), rgpe (archived BoTorch-tutorial-style RGPE, n-d observe; its internal sampling seed
  is common to both worlds and to all rho).
Pre-evaluation diagnostic (G5): DIAG_PAIRS independent pairs of local runs that share only the
  prefix and its noise, with seeds disjoint from the evaluation episodes; d = P(C' - C > delta).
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "study"))
import common as C  # noqa: E402
import suite as S  # noqa: E402
from episodes import FixedICMnd  # noqa: E402  (frozen phase-3 class, reused unchanged)
from research_grasping.contextual_transfer.baselines import RGPE  # noqa: E402
from research_grasping.contextual_transfer.model import AdaptiveTransfer, Source  # noqa: E402
from axisforge_bo.models import ExactGP  # noqa: E402

GRID = C.grid_points()
N = len(GRID)
ARMS = ("local", "transfer", "icm", "icm_0.25", "icm_0.1", "rgpe")
REAL_ARMS = ("local", "rgpe")
M_ARMS = ("local", "transfer", "icm", "icm_0.25", "icm_0.1", "rgpe")   # arms with M recorded / global world
RHOS = C.RHOS
EPISODES = 200
DIAG_PAIRS = 100
DELTA = C.DELTA
LEVELS = {"low": 0.001, "mid": 0.01, "high": 0.1}   # frozen from the pilot rule (PROTOCOL4.md section 4)
REGIMES = ("related", "unrelated")
CANDIDATE_SIGMAS = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)   # first pilot used the last five


class RGPEnd(RGPE):
    """Archived RGPE; only change: observe() keeps every input coordinate (archived: reshape(1, 1))."""

    def __init__(self, sources, *, dimension, **kw):
        super().__init__(sources, **kw)
        self.x = np.empty((0, dimension))

    def observe(self, x, y):
        new_x = np.vstack((self.x, np.asarray(x, float).reshape(1, -1)))
        new_y = np.append(self.y, float(y))
        self.target = ExactGP(self.kernel, self.noise).fit(new_x, new_y)
        self.x, self.y = new_x, new_y
        self.weights = self.rank_weights()


class Policies4:
    def __init__(self, f_src, noise_sd, arms):
        self.mu, self.sd = float(f_src.mean()), float(max(f_src.std(), 1e-3))
        self.noise = float(max(1e-4, (noise_sd / self.sd) ** 2))
        src = Source("source", np.array([0.]), GRID, (f_src - self.mu) / self.sd, 0.)
        kw = dict(target_time=1., dimension=2, length_scale=C.LENGTH_SCALE, noise_variance=self.noise, k=1,
                  floor=C.MIXTURE_FLOOR)
        proto = {"local": AdaptiveTransfer([0.], [], **kw), "transfer": AdaptiveTransfer([0.], [src], **kw),
                 "rgpe": RGPEnd([src], dimension=2, noise=self.noise, length_scale=C.LENGTH_SCALE, seed=0)}
        for arm, corr in C.ICM_ARM_CORRELATION.items():
            proto[arm] = FixedICMnd([src], noise=self.noise, length_scale=C.LENGTH_SCALE, correlation=corr)
        self.proto = {a: proto[a] for a in arms}

    def run(self, kind, obs, prefix, seed=0):
        model = copy.deepcopy(self.proto[kind])
        if kind == "rgpe":
            model.seed = int(seed)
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


def _record(rec, arm, rho, traj, traj0, f):
    rec["costs"][arm][str(rho)].append(round(cost(traj, f), 7))
    if rho == 1.0:
        rec["same_trajectory"][arm].append(bool(traj == traj0))
        rec["divergence"][arm].append(next((t for t in range(C.PREFIX, C.BUDGET) if traj[t] != traj0[t]), C.BUDGET))
        rec["overlap"][arm].append(round(len(set(traj[C.PREFIX:]) & set(traj0[C.PREFIX:])) / (C.BUDGET - C.PREFIX), 4))


def _empty(arms, **head):
    return dict(head, episodes=EPISODES, rhos=list(RHOS), c0=[], prefix=[],
                costs={a: {str(r): [] for r in RHOS} for a in arms},
                same_trajectory={a: [] for a in arms}, divergence={a: [] for a in arms},
                overlap={a: [] for a in arms})


def unrelated_source(family):
    others = [f for f in S.FAMILIES if f != family]
    return others[np.random.default_rng(C.seed_of("p4-unrelated", family)).integers(len(others))]


def diagnostic(task, sigma, u, pol, pairs=DIAG_PAIRS):
    hits = []
    for j in range(pairs):
        rng = np.random.default_rng(C.seed_of("p4-diag", task, sigma, j))
        prefix = rng.choice(N, C.PREFIX, replace=False)
        a, b = rng.standard_normal(N), rng.standard_normal(N)
        b[prefix] = a[prefix]
        c1 = cost(pol.run("local", u + sigma * a, prefix), u)
        c2 = cost(pol.run("local", u + sigma * b, prefix), u)
        hits.append(bool(c2 - c1 > DELTA))
    return float(np.mean(hits))


def suite_job(job):
    family, instance, level, sigma, regime, out, episodes, arms = job
    task = S.key(family, instance)
    path = out / f"{task}__{level}__{regime}.json.gz"
    if path.exists():
        return task, level, regime, "cached"
    u = S.latent(family, instance)
    src_family = family if regime == "related" else unrelated_source(family)
    pol = Policies4(S.latent(src_family, S.SOURCE_INSTANCE), sigma, arms)
    rec = _empty(arms, domain="suite", target=task, family=family, instance=instance, level=level, sigma=sigma,
                 regime=regime, source=S.key(src_family, S.SOURCE_INSTANCE))
    rec["episodes"] = episodes
    for m in range(episodes):
        rng = np.random.default_rng(C.seed_of("p4-episode", task, sigma, regime, m))
        prefix = rng.choice(N, C.PREFIX, replace=False)
        xi, zeta = rng.standard_normal(N), rng.standard_normal(N)
        rseed = C.seed_of("p4-rgpe", task, sigma, regime, m) % (2 ** 31)
        traj0 = pol.run("local", u + sigma * xi, prefix)
        rec["c0"].append(round(cost(traj0, u), 7))
        rec["prefix"].append(prefix.tolist())
        for rho in RHOS:
            eta = rho * xi + np.sqrt(max(0.0, 1 - rho ** 2)) * zeta
            eta[prefix] = xi[prefix]
            obs = u + sigma * eta
            for arm in arms:
                _record(rec, arm, rho, pol.run(arm, obs, prefix, rseed), traj0, u)
    rec["diagnostic"] = diagnostic(task, sigma, u, pol)
    _write(path, rec)
    return task, level, regime, "done"


def real_job(job):
    target, source, U_t, U_s, out, phase3_c0 = job
    path = out / f"{target}__nearest.json.gz"
    if path.exists():
        return target, "nearest", "cached"
    f, R = U_t.mean(1), U_t.shape[1]
    from study_episodes_policies import Policies as P3     # frozen phase-3 policy wrapper (noise from tables)
    p3 = P3(U_s)
    pol = Policies4(U_s.mean(1), 0.0, REAL_ARMS)
    pol.mu, pol.sd, pol.noise = p3.mu, p3.sd, p3.noise   # identical standardisation and noise to phase 3
    pol.proto = {"local": p3.proto["local"],
                 "rgpe": RGPEnd([Source("source", np.array([0.]), GRID, (U_s.mean(1) - p3.mu) / p3.sd, 0.)],
                                dimension=2, noise=p3.noise, length_scale=C.LENGTH_SCALE, seed=0)}
    rec = _empty(REAL_ARMS, domain="P1", panel="P1", target=target, regime="nearest", source=source)
    m_arms = M_ARMS
    rec["M0"] = {a: [] for a in m_arms}
    rec["c_rho0"] = {a: [] for a in m_arms}
    for m in range(C.EPISODES):
        rng = np.random.default_rng(C.seed_of("episode", "P1", target, "nearest", m))   # phase-3 seeds
        prefix = rng.choice(N, C.PREFIX, replace=False)
        xi, fresh, u = rng.integers(0, R, N), rng.integers(0, R, N), rng.uniform(size=N)
        rseed = C.seed_of("p4-rgpe", "P1", target, m) % (2 ** 31)
        traj0 = pol.run("local", U_t[np.arange(N), xi], prefix)
        rec["c0"].append(round(cost(traj0, f), 7))
        rec["prefix"].append(prefix.tolist())
        for rho in RHOS:
            eta = np.where(u < rho, xi, fresh)
            eta[prefix] = xi[prefix]
            obs = U_t[np.arange(N), eta]
            for arm in REAL_ARMS:
                traj = pol.run(arm, obs, prefix, rseed)
                _record(rec, arm, rho, traj, traj0, f)
        # M-lemma (committee F3 section 5): reads 4..14 of A on xi and of B on eta_0 (= fresh off the prefix)
        eta0 = fresh.copy()
        eta0[prefix] = xi[prefix]
        obs0 = U_t[np.arange(N), eta0]
        obs_a = U_t[np.arange(N), xi]
        relevant_a = set(traj0[C.PREFIX:C.BUDGET - 1])
        for arm in m_arms:
            trajb = pol.run(arm, obs0, prefix, rseed) if arm in REAL_ARMS else p3.run(arm, obs0, prefix)
            shared = relevant_a & set(trajb[C.PREFIX:C.BUDGET - 1])
            rec["M0"][arm].append(int(sum(obs_a[j] != obs0[j] for j in shared)))
            rec["c_rho0"][arm].append(round(cost(trajb, f), 7))
    rec["c0_matches_phase3"] = bool(rec["c0"] == phase3_c0)
    _write(path, rec)
    return target, "nearest", "done"


def global_job(job):
    """Global-split world (committee F3 item 5): one validation split r shared by all configurations.
    Episode: prefix, r, r' ~ U{0..R-1} independent; A on split r; B observes the prefix on r and the
    continuation on r (rho = 1) or on r' (rho = 0, may coincide with r). With a single refreshable
    coordinate, h(rho) = (1 - rho) h(0) + rho h(1) exactly, so only rho in {0, 1} is simulated."""
    target, source, U_t, U_s, out, _ = job
    path = out / f"{target}__global.json.gz"
    if path.exists():
        return target, "global", "cached"
    f, R = U_t.mean(1), U_t.shape[1]
    from study_episodes_policies import Policies as P3
    p3 = P3(U_s)
    rg = RGPEnd([Source("source", np.array([0.]), GRID, (U_s.mean(1) - p3.mu) / p3.sd, 0.)],
                dimension=2, noise=p3.noise, length_scale=C.LENGTH_SCALE, seed=0)
    arms = M_ARMS
    rec = dict(domain="P1-global", panel="P1", target=target, regime="global", source=source, episodes=C.EPISODES,
               rhos=[0.0, 1.0], c0=[], prefix=[], splits=[],
               costs={a: {"0.0": [], "1.0": []} for a in arms}, same_trajectory={a: [] for a in arms},
               divergence={a: [] for a in arms}, overlap={a: [] for a in arms})

    def run(arm, obs, prefix, seed):
        if arm != "rgpe":
            return p3.run(arm, obs, prefix)
        model = copy.deepcopy(rg)
        model.seed = int(seed)
        z = (obs - p3.mu) / p3.sd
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

    for m in range(C.EPISODES):
        rng = np.random.default_rng(C.seed_of("p4-global", target, m))
        prefix = rng.choice(N, C.PREFIX, replace=False)
        r, r2 = int(rng.integers(R)), int(rng.integers(R))
        rseed = C.seed_of("p4-rgpe-global", target, m) % (2 ** 31)
        obs1 = U_t[:, r].copy()
        obs0 = U_t[:, r2].copy()
        obs0[prefix] = U_t[prefix, r]
        traj0 = run("local", obs1, prefix, rseed)
        rec["c0"].append(round(cost(traj0, f), 7))
        rec["prefix"].append(prefix.tolist())
        rec["splits"].append([r, r2])
        for arm in arms:
            for rho, obs in ((0.0, obs0), (1.0, obs1)):
                _record(rec, arm, rho, run(arm, obs, prefix, rseed), traj0, f)
    _write(path, rec)
    return target, "global", "done"


def _write(path, rec):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump(rec, fh)
    tmp.replace(path)


def suite_jobs(stage, out, levels, episodes):
    instances = (S.PILOT_INSTANCE,) if stage == "pilot" else S.TARGET_INSTANCES
    regimes = ("related",) if stage == "pilot" else REGIMES
    jobs = []
    for fam in S.FAMILIES:
        for inst in instances:
            for level, sigma in levels.items():
                for regime in regimes:
                    if stage == "confirmatory" and regime == "unrelated" and level != "mid":
                        continue      # unrelated sources only at the middle noise level (secondary)
                    jobs.append((fam, inst, level, sigma, regime, out, episodes, ARMS))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "confirmatory", "real", "global"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="pilot/timing only: first N jobs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("real", "global"):
        sys.path.insert(0, str(HERE))
        from study_episodes_policies import load_phase3   # noqa
        jobs = load_phase3(args.out)
        fn = real_job if args.stage == "real" else global_job
    else:
        levels = ({f"s{s}": s for s in CANDIDATE_SIGMAS} if args.stage == "pilot" else LEVELS)
        if not levels:
            raise SystemExit("LEVELS not frozen yet")
        jobs = suite_jobs(args.stage, args.out, levels, 100 if args.stage == "pilot" else EPISODES)
        fn = suite_job
    jobs = jobs[args.chunk::args.nchunks][:args.limit]
    with Pool(args.workers) as p:
        for res in p.imap_unordered(fn, jobs):
            print(*res, flush=True)


if __name__ == "__main__":
    main()
