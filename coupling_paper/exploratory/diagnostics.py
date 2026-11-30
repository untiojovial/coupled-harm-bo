"""EXPLORATORY (not preregistered) diagnostics of a confirmatory panel.

Reads the frozen analysis output and the utility tables; never modifies confirmatory files.
Everything here is post hoc and must be reported as exploratory (PROTOCOL.md section 7 lists
the preregistered secondary analyses; these are additional).

  E1  placebo curve h(rho) and PoI(rho) - 1/2 (theory: PoI = 1/2 exactly, h decreasing concave)
  E2  signed hierarchy: mean over datasets of h(0) - h(1) versus PoI(0) - PoI(1), per arm
  E3  H4 confound: the range statistic is biased upward by Monte Carlo noise, more for PoI
      (Bernoulli variance near 1/2) than for h (near 0); placebo PoI range is pure noise
  E4  decision flips versus target noise scale sigma / delta
  E5  mechanism: overlap of mixture flips with placebo flips
Usage: python diagnostics.py <panel> [--regime nearest]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
ARMS = ("local", "transfer", "icm", "icm_0.25", "icm_0.1")
GRAD = ARMS[1:]
DELTA = 0.005


def bootstrap_mean(x, rng, b=4000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (b, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel")
    ap.add_argument("--regime", default="nearest")
    args = ap.parse_args()
    A = json.loads((RES / f"confirmatory/analysis_{args.panel}.json").read_text())
    T = [t for t in A["datasets"] if t["regime"] == args.regime]
    rhos = list(T[0]["stats"]["local"]["h"])
    rng = np.random.default_rng(11)
    out = dict(panel=args.panel, regime=args.regime, datasets=len(T), note="EXPLORATORY, post hoc")

    # E1 placebo curves
    e1 = {}
    for r in rhos:
        e1[r] = dict(h=bootstrap_mean([t["stats"]["local"]["h"][r] for t in T], rng),
                     poi_minus_half=bootstrap_mean([t["stats"]["local"]["poi"][r] - 0.5 for t in T], rng))
    hs = np.array([e1[r]["h"][0] for r in rhos]); xs = np.array([float(r) for r in rhos])
    slopes = np.diff(hs) / np.diff(xs)
    out["E1_placebo"] = dict(by_rho=e1, mean_h_slopes=slopes.round(5).tolist(),
                             decreasing=bool(np.all(np.diff(hs) <= 0)),
                             concave=bool(np.all(np.diff(slopes) <= 1e-12)))

    # E2 signed hierarchy
    e2 = {}
    for a in ARMS:
        dh = [t["stats"][a]["h"]["0.0"] - t["stats"][a]["h"]["1.0"] for t in T]
        dp = [t["stats"][a]["poi"]["0.0"] - t["stats"][a]["poi"]["1.0"] for t in T]
        e2[a] = dict(h0_minus_h1=bootstrap_mean(dh, rng), poi0_minus_poi1=bootstrap_mean(dp, rng),
                     median_overlap=float(np.median([t["stats"][a]["overlap"] for t in T])),
                     median_agreement=float(np.median([t["stats"][a]["agreement"] for t in T])))
    out["E2_signed"] = e2

    # E3 range statistic under the placebo, whose PoI is exactly 1/2 in population
    rp = np.array([t["stats"]["local"]["range_poi"] for t in T])
    rh = np.array([t["stats"]["local"]["range_h"] for t in T])
    n_ep = 200
    out["E3_range_confound"] = dict(
        placebo_median_range_poi=float(np.median(rp)), placebo_median_range_h=float(np.median(rh)),
        bernoulli_se_at_half=float(np.sqrt(0.25 / n_ep)),
        bernoulli_se_at_median_h0=float(np.sqrt(np.median([t["stats"]["local"]["h"]["0.0"] for t in T]) * 0.975 / n_ep)),
        comment="Population PoI range of the placebo is 0 (Prop. C2e); the observed range is Monte Carlo noise. "
                "A range statistic compares noise floors, not coupling sensitivity.")
    sh = np.array([np.mean([t["stats"][a]["h"]["0.0"] - t["stats"][a]["h"]["1.0"] for a in GRAD]) for t in T])
    spo = np.array([np.mean([abs(t["stats"][a]["poi"]["0.0"] - t["stats"][a]["poi"]["1.0"]) for a in GRAD]) for t in T])
    spi = np.array([np.mean([t["stats"][a]["poi"]["0.0"] - t["stats"][a]["poi"]["1.0"] for a in GRAD]) for t in T])
    out["E3_signed_alternative"] = dict(
        mean_signed_h_shift=float(sh.mean()), mean_signed_poi_shift=float(spi.mean()), mean_abs_poi_shift=float(spo.mean()),
        wilcoxon_signed_h_gt_signed_poi_p=float(wilcoxon(sh, spi, alternative="greater").pvalue))

    # E4 flips versus noise scale of the target table
    tabdir = RES / f"confirmatory/tables/{args.panel}"
    sig = {}
    for t in T:
        U = np.array(json.loads((tabdir / f"{t['target']}.json").read_text())["U"])
        sig[t["target"]] = float(np.median(U.std(1)))
    flip = np.array([any(t["stats"][a]["flip"] for a in ("transfer", "icm")) for t in T])
    ratio = np.array([sig[t["target"]] / DELTA for t in T])
    bins = [0, 0.5, 1, 2, 4, np.inf]
    out["E4_noise_scale"] = dict(
        median_sigma=float(np.median(list(sig.values()))),
        spearman_sigma_placebo_h0=float(spearmanr(ratio, [t["stats"]["local"]["h"]["0.0"] for t in T]).statistic),
        flips_by_sigma_over_delta={f"[{lo},{hi})": [int(flip[(ratio >= lo) & (ratio < hi)].sum()), int(((ratio >= lo) & (ratio < hi)).sum())]
                                   for lo, hi in zip(bins[:-1], bins[1:])})

    # E5 mechanism
    F = {a: {t["target"] for t in T if t["stats"][a]["flip"]} for a in ARMS}
    out["E5_mechanism"] = dict(flips={a: len(F[a]) for a in ARMS},
                               transfer_flips_also_placebo=len(F["transfer"] & F["local"]),
                               direction_all_reject_at_0_accept_at_1={a: all(t["stats"][a]["h"]["1.0"] <= 0.1 for t in T if t["target"] in F[a]) for a in ARMS})
    # E6 scale of the placebo difference D = C0(eta_0) - C0(xi) (regret units) against delta
    import gzip
    epdir = RES / f"confirmatory/episodes/{args.panel}"
    sdD, mc0 = {}, {}
    for t in T:
        rec = json.load(gzip.open(epdir / f"{t['target']}__{args.regime}.json.gz", "rt"))
        D = np.array(rec["costs"]["local"]["0.0"]) - np.array(rec["c0"])
        sdD[t["target"]], mc0[t["target"]] = float(D.std()), float(np.mean(rec["c0"]))
    s = np.array([sdD[t["target"]] for t in T])
    out["E6_regret_scale"] = dict(
        median_sd_placebo_D=float(np.median(s)), median_mean_local_cost=float(np.median(list(mc0.values()))),
        fraction_sd_below_delta=float(np.mean(s < DELTA)),
        spearman_sdD_placebo_h0=float(spearmanr(s, [t["stats"]["local"]["h"]["0.0"] for t in T]).statistic),
        flips_sd_below_delta=int(flip[s < DELTA].sum()), flips_sd_above_delta=int(flip[s >= DELTA].sum()),
        datasets_sd_above_delta=int((s >= DELTA).sum()))
    dst = RES / f"exploratory/diagnostics_{args.panel}_{args.regime}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
