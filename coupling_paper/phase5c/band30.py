"""Phase-5c B2 secondary (PROTOCOL5C.md section 7): the Bernstein band at budget 30 (q = 26).

Same construction as phase5/episodes5.py with the budget-30 GP-EI policies (policies5c, condition ei30):
q = 30 - 3 - 1 = 26 influential revelations (reads 4..29; read 30 cannot change the cost).
Datasets: 50 P1 confirmatory targets drawn with seed_of('p5c-band30-subset') (pilot: the 3 P1 pilot targets).
Base worlds i = 0..199 (seed 'p5c-base'): prefix, reference field x, fresh field z, uniforms u.
  bernstein  strata k = 0..26 x 100 (base worlds 0..99), uniform k-subset of the q chronological slots
             (seed 'p5c-mask'); slot s keeps x at B's s-th new revelation, else z.        2700 B runs
  direct6    nodes (0, .25, .5, .75, .9, 1) x 200 (base worlds 0..199).                     1200 B runs
Arms transfer and icm; each trajectory scored with f (in-sample) and ft (independent bench).
Check: for base world 0 and each arm, the chronological runner with k = 0 and k = q reproduces Policies5c.run.
Usage: python band30.py STAGE [--workers 4]
"""
import argparse
import copy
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
COND = "ei30"
BUDGET = P5.CONDITIONS[COND]["budget"]
Q = BUDGET - C.PREFIX - 1                  # 26
ARMS = ("transfer", "icm")
STRATUM_N = 100
DIRECT = ((0.0, 0.25, 0.5, 0.75, 0.9, 1.0), 200)
BASE_N = 200
SUBSET_N = 50


def subset(stage):
    corpus = C.PANELS["P1"]["corpus"]
    if stage == "pilot":
        return C.pilot_keys(corpus)
    keys = sorted(d["key"] for d in C.confirmatory(corpus))
    rng = np.random.default_rng(C.seed_of("p5c-band30-subset"))
    return sorted(rng.choice(keys, SUBSET_N, replace=False).tolist())


def base_world(panel, target, i, N, R):
    rng = np.random.default_rng(C.seed_of("p5c-base", panel, target, i))
    prefix = rng.choice(N, C.PREFIX, replace=False)
    return prefix, rng.integers(0, R, N), rng.integers(0, R, N), rng.uniform(size=N)


class Runner:
    def __init__(self, U_t, U_s, Ut):
        self.U, self.f, self.ft = U_t, U_t.mean(1), Ut.mean(1)
        self.N, self.R = U_t.shape
        self.P = P5.Policies5c(U_s)
        self.ar = np.arange(self.N)

    def z(self, field):
        return (self.U[self.ar, field] - self.P.mu) / self.P.sd

    def state(self, arm, prefix, zx):
        model = copy.deepcopy(self.P.proto[COND][arm])
        for i in prefix:
            model.observe(P5.GRID[i], zx[i])
        return model

    def continue_run(self, state, prefix, z_of_slot):
        model = copy.deepcopy(state)
        selected, slot = list(prefix), 0
        while len(selected) < BUDGET:
            a = model.acquisition(P5.GRID)
            a[selected] = -np.inf
            i = int(np.argmax(a))
            model.observe(P5.GRID[i], z_of_slot(slot, i))
            selected.append(i)
            slot += 1
        return selected

    def costs(self, traj):
        return round(P5.cost(traj, self.f), 7), round(P5.cost(traj, self.ft), 7)


def run_target(job):
    stage, target, source = job
    panel = "P1"
    out = RES / "phase5c" / stage / "band30"
    path = out / f"{target}.json.gz"
    if path.exists():
        return target, "cached"
    base = RES / ("pilot" if stage == "pilot" else "confirmatory")
    U_t = np.array(json.loads((base / "tables" / panel / f"{target}.json").read_text())["U"])
    U_s = np.array(json.loads((base / "tables" / panel / f"{source}.json").read_text())["U"])
    Ut = np.array(json.loads((RES / "phase5c" / stage / "tables_test" / panel / f"{target}.json").read_text())["U"])
    rn = Runner(U_t, U_s, Ut)
    N, R = rn.N, rn.R
    rec = dict(panel=panel, target=target, source=source, q=Q, budget=BUDGET, stratum_n=STRATUM_N,
               direct=dict(nodes=list(DIRECT[0]), m=DIRECT[1]), timing={}, checks={})
    t0 = time.time()
    bw = [base_world(panel, target, i, N, R) for i in range(BASE_N)]
    zx = [rn.z(x) for _, x, _, _ in bw]
    zf = [rn.z(fr) for _, _, fr, _ in bw]
    ca = [rn.costs(rn.P.run(COND, "local", rn.U[rn.ar, x], prefix)) for prefix, x, _, _ in bw]
    rec["c_a"] = dict(f=[c[0] for c in ca], ft=[c[1] for c in ca])
    rec["timing"]["a"] = round(time.time() - t0, 2)
    for arm in ARMS:
        states = [rn.state(arm, bw[i][0], zx[i]) for i in range(BASE_N)]
        prefix, x, fr, _ = bw[0]
        y0 = fr.copy()
        y0[prefix] = x[prefix]
        ok0 = rn.continue_run(states[0], prefix, lambda s, i: zf[0][i]) == rn.P.run(COND, arm, rn.U[rn.ar, y0], prefix)
        okq = rn.continue_run(states[0], prefix, lambda s, i: zx[0][i]) == rn.P.run(COND, arm, rn.U[rn.ar, x], prefix)
        rec["checks"][arm] = dict(k0_matches=bool(ok0), kq_matches=bool(okq))
        if not (ok0 and okq):
            raise RuntimeError(f"chronological runner mismatch {target} {arm}")
        t0 = time.time()
        strata = []
        for k in range(Q + 1):
            D = {"f": [], "ft": []}
            for i in range(STRATUM_N):
                rng = np.random.default_rng(C.seed_of("p5c-mask", panel, target, k, i))
                mask = np.zeros(Q + 1, bool)
                mask[rng.choice(Q, k, replace=False)] = True
                mask[Q] = True
                cb = rn.costs(rn.continue_run(states[i], bw[i][0],
                                              lambda s, j, i=i, mask=mask: zx[i][j] if mask[s] else zf[i][j]))
                D["f"].append(round(cb[0] - ca[i][0], 7))
                D["ft"].append(round(cb[1] - ca[i][1], 7))
            strata.append(D)
        rec.setdefault("bernstein", {})[arm] = strata
        rec["timing"][f"{arm}_bernstein"] = round(time.time() - t0, 2)
        t0 = time.time()
        cells = []
        for s in DIRECT[0]:
            D = {"f": [], "ft": []}
            for i in range(DIRECT[1]):
                prefix, x, fr, u = bw[i]
                eta = np.where(u < s, x, fr)
                eta[prefix] = x[prefix]
                ze = rn.z(eta)
                cb = rn.costs(rn.continue_run(states[i], prefix, lambda sl, j, ze=ze: ze[j]))
                D["f"].append(round(cb[0] - ca[i][0], 7))
                D["ft"].append(round(cb[1] - ca[i][1], 7))
            cells.append(dict(rho=s, **D))
        rec.setdefault("direct6", {})[arm] = cells
        rec["timing"][f"{arm}_direct6"] = round(time.time() - t0, 2)
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump(rec, fh)
    tmp.replace(path)
    return target, "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("pilot", "confirmatory"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    base = RES / ("pilot" if args.stage == "pilot" else "confirmatory") / "episodes" / "P1"
    js = []
    for t in subset(args.stage):
        rec = json.load(gzip.open(base / f"{t}__nearest.json.gz", "rt"))
        js.append((args.stage, t, rec["source"]))
    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(run_target, js):
            print(*res, flush=True)


if __name__ == "__main__":
    main()
