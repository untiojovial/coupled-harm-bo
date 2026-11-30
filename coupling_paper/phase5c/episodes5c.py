"""Phase-5c episodes (PROTOCOL5C.md section 5): B1 bench, B2 UCB and budget 30, B3 piBO.

Per (panel, target), regime 'nearest' with the phase-3 source, 200 episodes with the phase-3 seeds
seed_of('episode', panel, target, 'nearest', m): same prefix, reference field xi, fresh field and uniforms as
phase 3. Only the endpoints rho in {0, 1} are run. For every condition c in policies5c.CONDITIONS:
  A_c = the condition's local policy on xi;  B in the condition's arms on eta_rho (rho = 0: fresh field
  outside the shared prefix; rho = 1: xi).
Each trajectory is scored twice: 'f' = in-sample objective (mean of the phase-3 table, the frozen cost) and
'ft' = independent bench (mean of the tables_test table). Costs rounded to 7 decimals as in phase 3.
Check (aborts the dataset on failure): condition ei15, arms local/transfer/icm, scoring 'f' reproduces the
phase-3 archived c0 and costs at rho = 0 and 1 in all 200 episodes.
Usage: python episodes5c.py PANEL STAGE [--workers 4] [--limit N]
"""
import argparse
import gzip
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import policies5c as P5
from policies5c import C

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
RHOS = ("0.0", "1.0")
PHASE3_ARMS = ("local", "transfer", "icm")


def run_target(job):
    panel, stage, target, source = job
    out = RES / "phase5c" / stage / "episodes" / panel
    path = out / f"{target}__nearest.json.gz"
    if path.exists():
        return target, "cached"
    base = RES / ("pilot" if stage == "pilot" else "confirmatory")
    U_t = np.array(json.loads((base / "tables" / panel / f"{target}.json").read_text())["U"])
    U_s = np.array(json.loads((base / "tables" / panel / f"{source}.json").read_text())["U"])
    Ut = np.array(json.loads((RES / "phase5c" / stage / "tables_test" / panel / f"{target}.json").read_text())["U"])
    old = json.load(gzip.open(base / "episodes" / panel / f"{target}__nearest.json.gz", "rt"))
    assert old["source"] == source
    f, ft = U_t.mean(1), Ut.mean(1)
    pol = P5.Policies5c(U_s)
    n, R = U_t.shape
    ar = np.arange(n)
    rec = dict(panel=panel, target=target, source=source, regime="nearest", episodes=C.EPISODES,
               conditions=P5.CONDITIONS, kappa=P5.KAPPA, pibo=dict(sd=P5.PIBO_SD, beta_fraction=P5.PIBO_BETA_FRACTION,
                                                                   centre=pol.pibo_centre),
               argmax=dict(f=int(np.argmax(f)), ft=int(np.argmax(ft))),
               corr_f_ft=float(np.corrcoef(f, ft)[0, 1]) if np.ptp(ft) > 0 else None,
               c0={c: {"f": [], "ft": []} for c in P5.CONDITIONS},
               costs={c: {a: {r: {"f": [], "ft": []} for r in RHOS} for a in s["arms"]} for c, s in P5.CONDITIONS.items()},
               overlap={c: {a: [] for a in s["arms"]} for c, s in P5.CONDITIONS.items()},
               same_trajectory={c: {a: [] for a in s["arms"]} for c, s in P5.CONDITIONS.items()},
               timing={})
    for c, spec in P5.CONDITIONS.items():
        t0 = time.time()
        B = spec["budget"]
        for m in range(C.EPISODES):
            rng = np.random.default_rng(C.seed_of("episode", panel, target, "nearest", m))
            prefix = rng.choice(n, C.PREFIX, replace=False)
            xi = rng.integers(0, R, n)
            fresh = rng.integers(0, R, n)
            rng.uniform(size=n)                      # u: drawn to keep the phase-3 stream; only rho in {0,1} used
            traj0 = pol.run(c, "local", U_t[ar, xi], prefix)
            rec["c0"][c]["f"].append(round(P5.cost(traj0, f), 7))
            rec["c0"][c]["ft"].append(round(P5.cost(traj0, ft), 7))
            for rho in RHOS:
                eta = xi.copy() if rho == "1.0" else fresh.copy()
                eta[prefix] = xi[prefix]
                obs_b = U_t[ar, eta]
                for arm in spec["arms"]:
                    traj = pol.run(c, arm, obs_b, prefix)
                    rec["costs"][c][arm][rho]["f"].append(round(P5.cost(traj, f), 7))
                    rec["costs"][c][arm][rho]["ft"].append(round(P5.cost(traj, ft), 7))
                    if rho == "1.0":
                        rec["same_trajectory"][c][arm].append(bool(traj == traj0))
                        shared = len(set(traj[C.PREFIX:]) & set(traj0[C.PREFIX:]))
                        rec["overlap"][c][arm].append(round(shared / (B - C.PREFIX), 4))
        rec["timing"][c] = round(time.time() - t0, 2)
    # reproduction check against the archived phase-3 episodes
    ok = rec["c0"]["ei15"]["f"] == old["c0"] and all(
        rec["costs"]["ei15"][a][r]["f"] == old["costs"][a][r] for a in PHASE3_ARMS for r in RHOS)
    rec["check_phase3_reproduced"] = bool(ok)
    if not ok:
        raise RuntimeError(f"phase-3 reproduction failed: {panel} {target}")
    rec["check_placebo_rho1"] = {c: bool(all(rec["same_trajectory"][c]["local"])) for c in P5.CONDITIONS}
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump(rec, fh)
    tmp.replace(path)
    return target, "done"


def jobs(panel, stage, limit=None):
    base = RES / ("pilot" if stage == "pilot" else "confirmatory") / "episodes" / panel
    out = []
    for p in sorted(base.glob("*__nearest.json.gz")):
        rec = json.load(gzip.open(p, "rt"))
        if "excluded" in rec:
            continue
        out.append((panel, stage, rec["target"], rec["source"]))
    return out[:limit] if limit else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", choices=("P1", "P3"))
    ap.add_argument("stage", choices=("pilot", "confirmatory"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(run_target, jobs(args.panel, args.stage, args.limit)):
            print(*res, flush=True)


if __name__ == "__main__":
    main()
