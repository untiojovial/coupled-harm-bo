"""Exploratory coupling pilot: Ornstein-Uhlenbeck couplings of candidate-indexed noise fields.

For each task the latent function and the three-point prefix (with its noise) are fixed.
Arm A always runs local GP-EI on a field xi; arm B runs on eta = rho*xi + sqrt(1-rho^2)*xi'
(non-prefix coordinates), so both arms keep the same Gaussian marginal law for every rho.
rho = 1 is the pathwise (same-world) coupling, 0 independence, -1 antithetic fields.
Arms B: local (placebo), the archived mixture ('transfer') and fixed ICM ('icm').
"""
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import lab

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
BUDGET, DELTA, PAIRS = 10, 0.01, 40
RHOS = (-1.0, -0.5, 0.0, 0.5, 0.8, 0.95, 1.0)
ARMS = ("local", "transfer", "icm")
COHORTS = {0.025: 650000, 0.10: 660000}
TASKS = 40


def run_arm(kind, prefix, measured, truth):
    return lab.cost(lab.continue_policy(lab.start(kind, prefix, measured), prefix, measured, BUDGET), truth)


def one(args):
    sd, seed = args
    t = lab.make_task(seed, "hill", noise_sd=sd)
    truth, prefix = t["truth"], list(map(int, t["order"][:3]))
    rng = np.random.default_rng(seed + 9_000_000)
    base = {k: [] for k in ARMS}            # C_k(xi_i): marginal samples
    coupled = {(k, r): [] for k in ARMS for r in RHOS}   # C_k(eta_i(rho))
    for _ in range(PAIRS):
        xi, xi2 = rng.normal(0, sd, (2, len(truth)))
        xi[prefix] = xi2[prefix] = t["noise"][prefix]
        for k in ARMS:
            base[k].append(run_arm(k, prefix, truth + xi, truth))
        for r in RHOS:
            eta = r * xi + np.sqrt(max(1 - r * r, 0.0)) * xi2
            eta[prefix] = t["noise"][prefix]
            for k in ARMS:
                coupled[(k, r)].append(run_arm(k, prefix, truth + eta, truth))
    return dict(sd=sd, seed=seed, base={k: v for k, v in base.items()},
                coupled={f"{k}|{r}": v for (k, r), v in coupled.items()})


def sharp(c0, c1, delta=DELTA):
    """Exact min/max of P(C1 - C0 > delta) over couplings of two uniform empirical marginals."""
    harm = (np.asarray(c1)[None, :] - np.asarray(c0)[:, None] > delta).astype(float)
    lo = harm[linear_sum_assignment(harm)].mean()
    hi = harm[linear_sum_assignment(-harm)].mean()
    return float(lo), float(hi)


def main():
    OUT.mkdir(exist_ok=True)
    started = time.perf_counter()
    jobs = [(sd, s) for sd, s0 in COHORTS.items() for s in range(s0, s0 + TASKS)]
    with Pool(4) as pool:
        rows = pool.map(one, jobs, chunksize=2)
    (OUT / "coupling_tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {"elapsed_seconds": None}
    for sd in COHORTS:
        group = [r for r in rows if r["sd"] == sd]
        c0 = np.array([r["base"]["local"] for r in group])            # tasks x pairs
        block = {}
        for k in ARMS:
            curve = {}
            for rho in RHOS:
                ck = np.array([r["coupled"][f"{k}|{rho}"] for r in group])
                d = ck - c0
                curve[str(rho)] = dict(harm=float(np.mean(d > DELTA)), mean_D=float(d.mean()),
                                       soft_agreement=float(np.mean(np.exp(-d ** 2 / (2 * DELTA ** 2)))),
                                       identical_cost=float(np.mean(d == 0)))
            ck1 = np.array([r["base"][k] for r in group])
            per_task = [sharp(a, b) for a, b in zip(c0, ck1)]
            pooled = sharp(c0.ravel(), ck1.ravel())
            # Chaos bound |h(1)-h(0)| <= sum_v sd(1{C0=v}) sd(1{C1>v+delta}), from marginals only.
            bound, gap = [], []
            for r, a, b in zip(group, c0, ck1):
                vals, counts = np.unique(a, return_counts=True)
                p = counts / len(a)
                q = np.array([np.mean(b > v + DELTA) for v in vals])
                bound.append(float(min(1.0, np.sum(np.sqrt(p * (1 - p) * q * (1 - q))))))
                h1 = np.mean(np.array(r["coupled"][f"{k}|1.0"]) - a > DELTA)
                h0 = np.mean(np.array(r["coupled"][f"{k}|0.0"]) - a > DELTA)
                gap.append(float(abs(h1 - h0)))
            block[k] = dict(curve=curve,
                            chaos_bound_mean=float(np.mean(bound)), observed_gap_mean=float(np.mean(gap)),
                            tasks_gap_above_bound=int(np.sum(np.array(gap) > np.array(bound) + 1e-12)),
                            conditional_bounds=[float(np.mean([p[0] for p in per_task])), float(np.mean([p[1] for p in per_task]))],
                            pooled_bounds=list(pooled))
        # Mehler monotonicity check for the placebo soft agreement on [0,1] (per task, with CRN).
        violations = 0
        for r in group:
            a0 = np.array(r["base"]["local"])
            ag = [np.mean(np.exp(-(np.array(r["coupled"][f"local|{rho}"]) - a0) ** 2 / (2 * DELTA ** 2)))
                  for rho in (0.0, 0.5, 0.8, 0.95, 1.0)]
            violations += int(np.any(np.diff(ag) < -1e-12))
        block["placebo_monotonicity_violations_per_task"] = violations
        summary[str(sd)] = block
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    (OUT / "coupling_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
