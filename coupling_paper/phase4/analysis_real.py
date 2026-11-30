"""Phase-4 secondary analyses on the phase-3 real data (PROTOCOL4.md section 7).

G7  global-split world on P1 (one validation split shared by all configurations; committee F3 item 5)
G8  M-lemma bound and E_0[M] as a within-arm predictor (committee F3 section 5)
G6  RGPE on P1 (phase-4 episodes paired with the phase-3 'nearest' episodes): flips (exact binomial vs
    0.05, reported without multiplicity correction), overlap, and the phase-3 H2 recomputed with RGPE
    added to the gradient arms. Sanity: every recomputed c0 equals the phase-3 c0.
R1  Re-analysis (descriptive, data already seen): the bias-corrected squared-shift statistic of G4
    applied to the phase-3 mixture arm in P1, P2, P3 and the artificial controls.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr, ttest_1samp

import analysis4 as A4

RES = Path(__file__).resolve().parents[1] / "results"


def load(d):
    return {(r["target"], r["regime"]): r for r in (json.load(gzip.open(p, "rt")) for p in sorted(Path(d).glob("*.json.gz")))
            if "excluded" not in r}


def g6(rgpe_dir):
    new = load(rgpe_dir)
    old = load(RES / "confirmatory/episodes/P1")
    rows = []
    for k, rec in sorted(new.items()):
        s_new = A4.per_record(rec)
        s_old = A4.per_record(old[k])
        stats = {a: s_old[a] for a in ("transfer", "icm", "icm_0.25", "icm_0.1")}
        stats["rgpe"] = s_new["rgpe"]
        stats["local"] = s_new["local"]
        rows.append(dict(target=k[0], family=k[0], regime=k[1], level=None, diagnostic=None, stats=stats,
                         c0_match=rec["c0_matches_phase3"], placebo_identical=s_new["sanity"]["placebo_rho1_identical"]))
    n = len(rows)
    flips = sum(r["stats"]["rgpe"]["flip"] for r in rows)
    rho, lower, p = A4.cluster_spearman(rows, A4.GRADIENT)
    return dict(datasets=n, all_c0_match=all(r["c0_match"] for r in rows), placebo_identical=all(r["placebo_identical"] for r in rows),
                rgpe=dict(flips=int(flips), proportion=flips / n, p_binomial_vs_005=float(binomtest(flips, n, 0.05, alternative="greater").pvalue),
                          directions=sorted({r["stats"]["rgpe"]["flip_direction"] for r in rows if r["stats"]["rgpe"]["flip"]}, key=str),
                          median_overlap=float(np.median([r["stats"]["rgpe"]["overlap"] for r in rows])),
                          median_agreement=float(np.median([r["stats"]["rgpe"]["agreement"] for r in rows])),
                          median_h0=float(np.median([r["stats"]["rgpe"]["h"]["0.0"] for r in rows])),
                          mean_h0_minus_h1=float(np.mean([r["stats"]["rgpe"]["h"]["0.0"] - r["stats"]["rgpe"]["h"]["1.0"] for r in rows])),
                          mean_poi0_minus_poi1=float(np.mean([r["stats"]["rgpe"]["poi"]["0.0"] - r["stats"]["rgpe"]["poi"]["1.0"] for r in rows])),
                          gap_exceeds_B=int(sum(r["stats"]["rgpe"]["gap_exceeds_B"] for r in rows))),
                any_primary_with_rgpe=int(sum(any(r["stats"][a]["flip"] for a in ("transfer", "icm", "rgpe")) for r in rows)),
                H2_with_rgpe=dict(spearman=rho, one_sided_lower_95=lower, p_bootstrap=p)), rows


def g7(global_dir):
    """Global-split world on P1 (one split shared by all configurations), paired at dataset level with phase 3."""
    recs = load(global_dir)
    old = load(RES / "confirmatory/episodes/P1")
    rows = []
    for (t, _), rec in sorted(recs.items()):
        st = A4.per_record(rec)
        rows.append(dict(target=t, stats=st, percfg=A4.per_record(old[(t, "nearest")], boot=200)))
    arms = [a for a in rows[0]["stats"] if a not in ("sanity",)]
    n = len(rows)
    flips = sum(any(r["stats"][a]["flip"] for a in A4.PRIMARY) for r in rows)
    out = dict(datasets=n, placebo_identical=all(r["stats"]["sanity"]["placebo_rho1_identical"] for r in rows),
               meanD_rho0_minus_rho1_max=float(max(abs(r["stats"][a]["meanD"]["0.0"] - r["stats"][a]["meanD"]["1.0"]) for r in rows for a in arms)),
               flips_any_primary=int(flips), proportion=flips / n,
               p_binomial_vs_005=float(binomtest(flips, n, 0.05, alternative="greater").pvalue),
               strict_flips=int(sum(any(r["stats"][a]["flip_strict"] for a in A4.PRIMARY) for r in rows)),
               strict_reverse=int(sum(any(r["stats"][a]["flip_strict_reverse"] for a in A4.PRIMARY) for r in rows)),
               per_arm={a: dict(flips=int(sum(r["stats"][a]["flip"] for r in rows)),
                                directions=sorted({r["stats"][a]["flip_direction"] for r in rows if r["stats"][a]["flip"]}, key=str),
                                mean_h0=float(np.mean([r["stats"][a]["h"]["0.0"] for r in rows])),
                                mean_h1=float(np.mean([r["stats"][a]["h"]["1.0"] for r in rows])),
                                median_overlap=float(np.median([r["stats"][a]["overlap"] for r in rows])),
                                mean_theta_h=float(np.mean([r["stats"][a]["theta_h"] for r in rows])),
                                mean_theta_p=float(np.mean([r["stats"][a]["theta_p"] for r in rows])))
                        for a in arms},
               placebo_h0_global_vs_percfg=dict(
                   mean_global=float(np.mean([r["stats"]["local"]["h"]["0.0"] for r in rows])),
                   mean_percfg=float(np.mean([r["percfg"]["local"]["h"]["0.0"] for r in rows])),
                   spearman=float(spearmanr([r["stats"]["local"]["h"]["0.0"] for r in rows],
                                            [r["percfg"]["local"]["h"]["0.0"] for r in rows]).statistic)),
               note="h(rho) is exactly linear in rho in this world (one refreshable coordinate)")
    return out


def g8(rgpe_dir):
    """M-lemma (committee F3 section 5) on the P1 per-configuration world: |h(rho) - h(0)| <= E_0[1 - (1-rho)^M]."""
    new = load(rgpe_dir)
    old = load(RES / "confirmatory/episodes/P1")
    out = {}
    for arm in ("local", "transfer", "icm", "icm_0.25", "icm_0.1", "rgpe"):
        viol, viol2se, informative, pred, shift = 0, 0, 0, [], []
        reproduces = True
        for k, rec in new.items():
            src = rec if arm in rec["costs"] else old[k]
            c0 = np.array(rec["c0"])
            M = np.array(rec["M0"][arm])
            if arm not in rec["costs"]:
                reproduces &= rec["c_rho0"][arm] == old[k]["costs"][arm]["0.0"]
            ind0 = np.array(src["costs"][arm]["0.0"]) - c0 > A4.DELTA
            for rho in src["costs"][arm]:
                r = float(rho)
                if r == 0.0:
                    continue
                d = (np.array(src["costs"][arm][rho]) - c0 > A4.DELTA).astype(float) - ind0
                bound = float(np.mean(1 - (1 - r) ** M))
                gap = abs(d.mean())
                viol += gap > bound
                viol2se += gap > bound + 2 * d.std(ddof=1) / np.sqrt(len(d))
                informative += bound < 1 - 1e-12
            pred.append(float(np.mean(M)))
            shift.append(abs(np.mean(np.array(src["costs"][arm]["1.0"]) - c0 > A4.DELTA) - np.mean(ind0)))
        out[arm] = dict(cases=len(new) * 5, violations=int(viol), violations_beyond_2se=int(viol2se),
                        bound_below_one=int(informative), mean_M0=float(np.mean(pred)),
                        within_arm_spearman_EM_vs_abs_shift=float(spearmanr(pred, shift).statistic),
                        rho0_costs_reproduce_phase3=bool(reproduces))
    return out


def r1():
    out = {}
    for panel in ("P1", "P2", "P3", "P1_artificial"):
        recs = [r for r in load(RES / f"confirmatory/episodes/{panel}").values() if r["regime"] == "nearest"]
        st = [A4.per_record(r, boot=200)["transfer"] for r in recs]
        d = np.array([s["theta_h"] - s["theta_p"] for s in st])
        out[panel] = dict(datasets=len(recs), mean_theta_h=float(np.mean([s["theta_h"] for s in st])),
                          mean_theta_p=float(np.mean([s["theta_p"] for s in st])),
                          p_one_sided_t=float(ttest_1samp(d, 0, alternative="greater").pvalue),
                          note="descriptive re-analysis of already-seen data; not confirmatory")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgpe", type=Path, required=True)
    ap.add_argument("--global-split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    g, rows = g6(args.rgpe)
    out = dict(G6=g, G7=g7(args.global_split), G8=g8(args.rgpe), R1=r1())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=out, records=rows), indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
