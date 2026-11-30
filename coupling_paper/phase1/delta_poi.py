"""Phase 1.5: tolerance sensitivity and the probability-of-improvement metric under coupling.

Uses the stored pilot (phase1/pilot/results/coupling_tasks.jsonl). For every
noise level, arm, tolerance delta and correlation rho we compute the harm probability
h_delta(rho) and the rliable-style probability of improvement
    PoI(rho) = P(C1(eta) < C0(xi)) + 1/2 P(C1(eta) = C0(xi)),
plus the Mann-Whitney estimate over all cross pairs within a task (the independent coupling
that such metrics use implicitly).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SUG = HERE / "pilot"   # exploratory coupling pilot (inputs of phase 1)
DELTAS = (0.0, 0.005, 0.01, 0.02, 0.05)
RHOS = ("-1.0", "0.0", "0.5", "0.95", "1.0")


def main():
    rows = [json.loads(l) for l in (SUG / "results" / "coupling_tasks.jsonl").open()]
    out = {}
    for sd in sorted({r["sd"] for r in rows}):
        group = [r for r in rows if r["sd"] == sd]
        c0 = np.array([r["base"]["local"] for r in group])
        for arm in ("local", "transfer", "icm"):
            block = {"harm": {}, "poi": {}}
            for rho in RHOS:
                ck = np.array([r["coupled"][f"{arm}|{rho}"] for r in group])
                d = ck - c0
                block["harm"][rho] = {str(dl): float(np.mean(d > dl)) for dl in DELTAS}
                block["poi"][rho] = float(np.mean(d < 0) + 0.5 * np.mean(d == 0))
            base = np.array([r["base"][arm] for r in group])
            cross = base[:, None, :] - c0[:, :, None]          # task x i x j
            block["poi_mann_whitney_independent"] = float(np.mean(cross < 0) + 0.5 * np.mean(cross == 0))
            block["ties_rho1"] = float(np.mean(np.array([r["coupled"][f"{arm}|1.0"] for r in group]) == c0))
            out[f"{sd}|{arm}"] = block
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "delta_poi.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, "PoI", {r: round(p, 3) for r, p in v["poi"].items()}, "MW", round(v["poi_mann_whitney_independent"], 3),
              "ties@1", round(v["ties_rho1"], 3))
        print("   harm(rho=0 | rho=1) by delta:",
              {dl: (round(v["harm"]["0.0"][dl], 4), round(v["harm"]["1.0"][dl], 4)) for dl in v["harm"]["0.0"]})


if __name__ == "__main__":
    main()
