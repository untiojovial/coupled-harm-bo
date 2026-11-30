"""Phase-5 real-data episodes for the certification comparison (PROTOCOL5.md section 4).

Per (panel, target) in the 'nearest' regime, arms B in {transfer (archived mixture), icm (archived ICM 0.5)},
A = local GP-EI, with the frozen phase-3 policies, tables, sources and standardisation (study/episodes.py).
World and coupling are the phase-3 discrete refresh: a split index per configuration; the 3-query prefix and
its observations are shared; q = 11 influential revelations (reads 4..14; read 15 cannot change the cost).

Base worlds i = 0..199 (seed 'p5-base'): prefix, reference field x, fresh field z, uniforms u. A runs once per
base world on x; every method and both arms reuse the same base worlds (paired comparison).
  bernstein     strata k = 0..11, base worlds 0..99; slot mask = uniform k-subset of the q chronological
                slots (seed 'p5-mask'); slot s keeps x at B's s-th new revelation, else z.          1200 B runs
  grid12        nodes j/11, base worlds 0..99, eta = x where u < rho else z.                        1200 B runs
  grid24        nodes j/23, base worlds 0..49.                                                      1200 B runs
  direct6       nodes (0, .25, .5, .75, .9, 1), base worlds 0..199 (the phase-3 design).            1200 B runs
  hidden        rho in (0.15, 0.4, 0.65, 0.95), 400 independent base worlds (seed 'p5-hidden'):
                high-precision reference at points that are nodes of no method.                     1600 B runs
Stored: D = C_B - C_A unrounded and D7 = round(C_B, 7) - round(C_A, 7) (phase-3 compatible; harm is D7 > delta).
Check: for base world 0 and each arm, the chronological runner with k = 0 and k = q reproduces the frozen
Policies.run on the corresponding fields (recorded; a mismatch aborts the dataset).
"""
import argparse
import copy
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "study"))
import common as C            # noqa: E402  (frozen phase-3 definitions)
import episodes as E          # noqa: E402  (frozen phase-3 policies and cost)

RES = HERE.parent / "results"
ARMS = ("transfer", "icm")
Q = C.BUDGET - C.PREFIX - 1               # 11
STRATUM_N = 100
GRIDS = {"grid12": (tuple(np.linspace(0, 1, 12)), 100),
         "grid24": (tuple(np.linspace(0, 1, 24)), 50),
         "direct6": ((0.0, 0.25, 0.5, 0.75, 0.9, 1.0), 200)}
HIDDEN = (0.15, 0.4, 0.65, 0.95)
HIDDEN_N = 400
BASE_N = 200


def base_world(label, panel, target, i, N, R):
    rng = np.random.default_rng(C.seed_of(label, panel, target, i))
    prefix = rng.choice(N, C.PREFIX, replace=False)
    return prefix, rng.integers(0, R, N), rng.integers(0, R, N), rng.uniform(size=N)


class Runner:
    """Frozen phase-3 policies; B continues from a cached post-prefix state (identical to Policies.run)."""

    def __init__(self, U_t, U_s):
        self.U, self.f = U_t, U_t.mean(1)
        self.N, self.R = U_t.shape
        self.P = E.Policies(U_s)
        self.ar = np.arange(self.N)

    def z(self, field):
        return (self.U[self.ar, field] - self.P.mu) / self.P.sd

    def state(self, arm, prefix, zx):
        model = copy.deepcopy(self.P.proto[arm])
        for i in prefix:
            model.observe(E.GRID[i], zx[i])
        return model

    def continue_run(self, state, prefix, z_of_slot):
        model = copy.deepcopy(state)
        selected = list(prefix)
        slot = 0
        while len(selected) < C.BUDGET:
            a = model.acquisition(E.GRID)
            a[selected] = -np.inf
            i = int(np.argmax(a))
            model.observe(E.GRID[i], z_of_slot(slot, i))
            selected.append(i)
            slot += 1
        return selected

    def cost(self, traj):
        return E.cost(traj, self.f)


def run_target(job):
    panel, target, source, tables, out, arms = job
    path = out / f"{target}__nearest.json.gz"
    if path.exists():
        return target, "cached"
    U_t = np.array(json.loads((tables / f"{target}.json").read_text())["U"])
    U_s = np.array(json.loads((tables / f"{source}.json").read_text())["U"])
    rn = Runner(U_t, U_s)
    N, R = rn.N, rn.R
    t_start = time.time()
    rec = dict(panel=panel, target=target, source=source, regime="nearest", q=Q, arms=list(arms),
               stratum_n=STRATUM_N, grids={k: dict(nodes=list(v[0]), m=v[1]) for k, v in GRIDS.items()},
               hidden=dict(rhos=list(HIDDEN), n=HIDDEN_N), timing={}, b_runs={}, checks={})
    # base worlds and A
    t0 = time.time()
    bw = [base_world("p5-base", panel, target, i, N, R) for i in range(BASE_N)]
    zx = [rn.z(x) for _, x, _, _ in bw]
    zf = [rn.z(fr) for _, _, fr, _ in bw]
    ca = [rn.cost(rn.P.run("local", rn.U[rn.ar, x], prefix)) for prefix, x, _, _ in bw]
    rec["c_a"] = [round(c, 7) for c in ca]
    rec["timing"]["a_base"] = time.time() - t0
    for arm in arms:
        states = [rn.state(arm, bw[i][0], zx[i]) for i in range(BASE_N)]
        # check: chronological runner vs frozen Policies.run at k = 0 and k = q (base world 0)
        prefix, x, fr, _ = bw[0]
        y0 = fr.copy()
        y0[prefix] = x[prefix]
        ok0 = rn.continue_run(states[0], prefix, lambda s, i: zf[0][i]) == rn.P.run(arm, rn.U[rn.ar, y0], prefix)
        okq = rn.continue_run(states[0], prefix, lambda s, i: zx[0][i]) == rn.P.run(arm, rn.U[rn.ar, x], prefix)
        rec["checks"][arm] = dict(k0_matches=bool(ok0), kq_matches=bool(okq))
        if not (ok0 and okq):
            raise RuntimeError(f"chronological runner mismatch {panel} {target} {arm}")
        res = {}
        t0 = time.time()
        strata = []
        for k in range(Q + 1):
            D, D7 = [], []
            for i in range(STRATUM_N):
                rng = np.random.default_rng(C.seed_of("p5-mask", panel, target, k, i))
                mask = np.zeros(Q + 1, bool)
                mask[rng.choice(Q, k, replace=False)] = True
                mask[Q] = True         # read 15: its observation cannot change the selections (any value)
                traj = rn.continue_run(states[i], bw[i][0], lambda s, j, i=i, mask=mask: zx[i][j] if mask[s] else zf[i][j])
                cb = rn.cost(traj)
                D.append(cb - ca[i])
                D7.append(round(cb, 7) - rec["c_a"][i])
            strata.append(dict(D=D, D7=D7))
        res["bernstein"] = strata
        rec["timing"][f"{arm}_bernstein"] = time.time() - t0
        for name, (nodes, m) in GRIDS.items():
            t0 = time.time()
            cells = []
            for s in nodes:
                D, D7 = [], []
                for i in range(m):
                    prefix, x, fr, u = bw[i]
                    eta = np.where(u < s, x, fr)
                    eta[prefix] = x[prefix]
                    ze = rn.z(eta)
                    cb = rn.cost(rn.continue_run(states[i], prefix, lambda sl, j, ze=ze: ze[j]))
                    D.append(cb - ca[i])
                    D7.append(round(cb, 7) - rec["c_a"][i])
                cells.append(dict(rho=s, D=D, D7=D7))
            res[name] = cells
            rec["timing"][f"{arm}_{name}"] = time.time() - t0
        rec["b_runs"][arm] = dict(bernstein=(Q + 1) * STRATUM_N, **{k: len(v[0]) * v[1] for k, v in GRIDS.items()},
                                  hidden=len(HIDDEN) * HIDDEN_N)
        rec[arm] = res
    # hidden points: independent base worlds, shared by both arms
    t0 = time.time()
    hw = [base_world("p5-hidden", panel, target, j, N, R) for j in range(HIDDEN_N)]
    hz = [rn.z(x) for _, x, _, _ in hw]
    hca = [rn.cost(rn.P.run("local", rn.U[rn.ar, x], prefix)) for prefix, x, _, _ in hw]
    rec["timing"]["a_hidden"] = time.time() - t0
    for arm in arms:
        t0 = time.time()
        cells = []
        hstates = [rn.state(arm, hw[j][0], hz[j]) for j in range(HIDDEN_N)]
        for s in HIDDEN:
            D7 = []
            for j in range(HIDDEN_N):
                prefix, x, fr, u = hw[j]
                eta = np.where(u < s, x, fr)
                eta[prefix] = x[prefix]
                ze = rn.z(eta)
                cb = rn.cost(rn.continue_run(hstates[j], prefix, lambda sl, jj, ze=ze: ze[jj]))
                D7.append(round(cb, 7) - round(hca[j], 7))
            cells.append(dict(rho=s, D7=D7))
        rec[arm]["hidden"] = cells
        rec["timing"][f"{arm}_hidden"] = time.time() - t0
    rec["timing"]["total"] = time.time() - t_start
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump(rec, fh)
    tmp.replace(path)
    return target, "done"


def jobs(stage, panel, arms):
    if stage == "pilot":
        tables = RES / "pilot/tables" / panel
        episodes = RES / "pilot/episodes" / panel
    else:
        tables = RES / "confirmatory/tables" / panel
        episodes = RES / "confirmatory/episodes" / panel
    out = RES / "phase5" / stage / "episodes" / panel
    js = []
    for p in sorted(episodes.glob("*__nearest.json.gz")):
        r = json.load(gzip.open(p, "rt"))
        if "excluded" in r:
            continue
        js.append((panel, r["target"], r["source"], tables, out, arms))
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
    js = jobs(args.stage, args.panel, ARMS)[args.chunk::args.nchunks]
    if args.limit:
        js = js[:args.limit]
    with Pool(args.workers) as pool:
        for target, status in pool.imap_unordered(run_target, js):
            print(target, status, flush=True)


if __name__ == "__main__":
    main()
