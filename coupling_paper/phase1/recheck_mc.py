"""Phase 1.3: high-precision recheck of every pilot task that violated a Theorem A.2 prediction.

The pilot (phase1/pilot/study_coupling.py, 40 noise pairs per task) showed
13 tasks whose placebo soft-agreement curve was non-monotone on [0,1] and 5 (task, arm)
cases with |h(1)-h(0)| above the plug-in bound B. We rerun exactly those tasks with the same
seeds and 1000 pairs (the first 40 pairs coincide with the pilot) and attach paired bootstrap
intervals over noise pairs. The theorem concerns expectations, so a genuine counterexample
would be a violation whose interval excludes zero.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SUG = HERE / "pilot"   # exploratory coupling pilot (inputs of phase 1)
sys.path.insert(0, str(SUG))
import study_coupling as sc  # noqa: E402

PAIRS = 1000
RHOS = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0)
DELTA = sc.DELTA
MONO_RHOS = (0.0, 0.5, 0.8, 0.95, 1.0)


def soft(x, y):
    return np.exp(-(np.asarray(x) - np.asarray(y)) ** 2 / (2 * DELTA ** 2))


def flagged():
    rows = [json.loads(l) for l in (SUG / "results" / "coupling_tasks.jsonl").open()]
    out = {}
    for r in rows:
        a0 = np.array(r["base"]["local"])
        ag = [soft(a0, r["coupled"][f"local|{rho}"]).mean() for rho in MONO_RHOS]
        reasons = []
        if np.any(np.diff(ag) < -1e-12):
            reasons.append("placebo_monotonicity")
        for k in sc.ARMS:
            b = np.array(r["base"][k])
            vals, counts = np.unique(a0, return_counts=True)
            p = counts / len(a0)
            q = np.array([np.mean(b > v + DELTA) for v in vals])
            bound = min(1.0, np.sum(np.sqrt(p * (1 - p) * q * (1 - q))))
            gap = abs(np.mean(np.array(r["coupled"][f"{k}|1.0"]) - a0 > DELTA)
                      - np.mean(np.array(r["coupled"][f"{k}|0.0"]) - a0 > DELTA))
            if gap > bound + 1e-12:
                reasons.append(f"bound_{k}")
        if reasons:
            out[(r["sd"], r["seed"])] = reasons
    return out


def boot_mean(x, reps=4000, seed=0):
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), (reps, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), [float(v) for v in np.quantile(m, [0.025, 0.975])]


def analyse(job):
    (sd, seed), reasons = job
    r = sc.one((sd, seed))
    a0 = np.array(r["base"]["local"])
    out = dict(sd=sd, seed=seed, reasons=reasons)
    ag = {rho: soft(a0, r["coupled"][f"local|{rho}"]) for rho in RHOS}
    diffs = []
    for lo, hi in zip(RHOS[:-1], RHOS[1:]):
        mean, ci = boot_mean(ag[hi] - ag[lo])
        diffs.append(dict(rho=[lo, hi], diff=mean, ci=ci, significant_violation=ci[1] < 0))
    out["placebo_soft_agreement_increments"] = diffs
    for k in sc.ARMS:
        b = np.array(r["base"][k])
        vals, counts = np.unique(a0, return_counts=True)
        p = counts / len(a0)
        q = np.array([np.mean(b > v + DELTA) for v in vals])
        bound = float(min(1.0, np.sum(np.sqrt(p * (1 - p) * q * (1 - q)))))
        d1 = (np.array(r["coupled"][f"{k}|1.0"]) - a0 > DELTA).astype(float)
        d0 = (np.array(r["coupled"][f"{k}|0.0"]) - a0 > DELTA).astype(float)
        mean, ci = boot_mean(d1 - d0)
        out[f"arm_{k}"] = dict(B=bound, h1_minus_h0=mean, ci=ci,
                               significant_violation=bool(min(abs(ci[0]), abs(ci[1])) > bound and ci[0] * ci[1] > 0))
    return out


def main():
    sc.PAIRS = PAIRS
    sc.RHOS = RHOS
    jobs = sorted(flagged().items())
    print(len(jobs), "flagged tasks")
    with Pool(4) as pool:
        res = pool.map(analyse, jobs)
    summary = dict(pairs=PAIRS, flagged_tasks=len(jobs),
                   significant_placebo_violations=sum(any(d["significant_violation"] for d in r["placebo_soft_agreement_increments"]) for r in res),
                   significant_bound_violations=sum(r[f"arm_{k}"]["significant_violation"] for r in res for k in sc.ARMS),
                   tasks=res)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "recheck_mc.json").write_text(json.dumps(summary, indent=1) + "\n")
    print({k: v for k, v in summary.items() if k != "tasks"})


if __name__ == "__main__":
    main()
