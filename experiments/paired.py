"""Reconstruct paired fixed-budget searches from independent seeded task tables."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from axisforge_bo.benchmarks import PROBLEMS
from research_grasping.contextual_transfer.model import AdaptiveTransfer, Source
from research_grasping.contextual_transfer.baselines import FixedICM, RGPE


def hill(x, center, width):
    return np.exp(-0.5 * ((x - center) / width) ** 2)


def task(seed, family):
    rng = np.random.default_rng(seed)
    if family in {"hill", "shift"}:
        grid = np.linspace(0, 1, 51)[:, None]
        s = grid[:, 0]
        prior = hill(s, .27, .14)
        center = rng.choice([.27, .72], p=[.7, .3]) + rng.normal(0, .05)
        truth = hill(s, center, rng.uniform(.08, .20))
        if family == "shift":
            truth = 0.6 * hill(s, .2, .18) + hill(s, rng.uniform(.65, .95), .04)
        noise = .025
    else:
        problem = PROBLEMS[family]
        grid = rng.uniform(size=(81, problem.dimension))
        # Fixed source-only unit conversion. All comparisons use this same scale.
        scale = {"branin": 100, "hartmann3": 4, "ackley": 22, "rosenbrock": 1200}[family]
        prior = -problem(grid) / scale
        shift = rng.uniform(-.18, .18, size=problem.dimension)
        truth = -problem(np.clip(grid + shift, 0, 1)) / scale
        noise = .025
    archive_ids = np.arange(0, len(grid), 4)
    source = Source("history", np.array([0.]), grid[archive_ids], prior[archive_ids], 0.)
    observed = truth + rng.normal(0, noise, len(grid))
    order = rng.permutation(len(grid))
    return grid, truth, observed, source, order


def run(seed, family="hill", full=False, budget=10):
    grid, truth, measured, source, order = task(seed, family)
    d = grid.shape[1]
    prefix = order[:3]
    def mixture(sources):
        return AdaptiveTransfer([0.], sources, target_time=1., dimension=d,
                                length_scale=.16, noise_variance=.025**2)

    # Predictor uses only archived source observations and three prefix outcomes.
    prior_gp = mixture([source]).models[1]
    prior_mean, _ = prior_gp.predict(grid[prefix])
    residuals = measured[prefix] - prior_mean
    features = [float(np.mean(abs(residuals))), float(np.mean(residuals)),
                float(np.max(measured[prefix]) - np.max(prior_mean)), float(np.std(measured[prefix]))]
    methods = ["local", "transfer"]
    if full:
        methods += ["random", "ucb"]
        if d == 1:
            methods += ["rgpe", "icm"]
    curves = {}
    for method in methods:
        start = time.perf_counter()
        model = mixture([source] if method == "transfer" else [])
        if method == "rgpe":
            model = RGPE([source], noise=.025**2, length_scale=.16, seed=seed, samples=128)
        if method == "icm":
            model = FixedICM([source], noise=.025**2, length_scale=.16, correlation=.5)
        selected = list(map(int, prefix))
        for i in selected:
            if method != "random":
                model.observe(grid[i], measured[i])
        while len(selected) < budget:
            if method == "random":
                i = int(order[len(selected)])
            else:
                if method == "ucb":
                    m, v = model.predict(grid)
                    values = m + 2 * np.sqrt(v)
                else:
                    values = model.acquisition(grid)
                values[selected] = -np.inf
                i = int(np.argmax(values))
                model.observe(grid[i], measured[i])
            selected.append(i)
        instantaneous = np.max(truth) - truth[selected]
        regret = np.minimum.accumulate(instantaneous)
        curves[method] = dict(indices=selected, simple=regret.tolist(),
                              cumulative=np.cumsum(instantaneous).tolist(),
                              cost=float(np.mean(regret[3:])), seconds=time.perf_counter()-start)
    return dict(seed=seed, family=family, features=features, methods=curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--family", default="hill", choices=["hill","shift","branin","hartmann3","ackley","rosenbrock"])
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--budget", type=int, default=10)
    args = parser.parse_args()
    if args.budget < 4 or args.budget > 51 or args.count < 1:
        raise ValueError("Invalid episode length or count")
    args.output.mkdir(parents=True, exist_ok=True)
    # Atomic per-episode checkpoints allow a failed batch to resume exactly.
    for seed in range(args.start, args.start + args.count):
        target = args.output / f"{args.family}-{seed}.json"
        if target.exists():
            record = json.loads(target.read_text())
            if record["seed"] != seed or record["family"] != args.family or len(record["methods"]["local"]["simple"]) != args.budget or ("random" in record["methods"]) != args.full:
                raise ValueError(f"Conflicting checkpoint: {target}")
            continue
        record = run(seed, args.family, args.full, args.budget)
        temp = target.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(record, allow_nan=False) + "\n")
        temp.replace(target)


if __name__ == "__main__":
    main()
