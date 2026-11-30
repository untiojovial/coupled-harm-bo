"""Check the main numbers quoted in the JMLR manuscript against the hashed result files.

Usage (from coupling_paper/):  python manuscript/jmlr/checks/check_numbers.py
Every assertion names the place in the manuscript where the number appears. Exit code 1 on any mismatch.
"""
import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parents[3] / "results"
fails = []


def load(*p):
    return json.loads(RES.joinpath(*p).read_text())


def check(where, got, want, tol=0.0):
    ok = abs(got - want) <= tol if isinstance(want, float) else got == want
    print(("ok  " if ok else "FAIL"), where, got, "expected", want)
    if not ok:
        fails.append(where)


p1 = load("confirmatory", "analysis_P1.json")["summary"]
pr = p1["primary"]
check("Table 1 / Sec 7.1: P1 flips", pr["H1"]["flips"], 25)
check("Table 1: P1 Holm p of flips", pr["H1"]["p_holm"], 9.4e-7, 0.05e-7)
check("Sec 7.1: mixture flips", pr["H1"]["per_arm"]["transfer"], 24)
check("Sec 7.1: ICM 0.5 flips", pr["H1"]["per_arm"]["icm"], 3)
check("Sec 7.2: ICM 0.25 flips", pr["H1"]["per_arm"]["icm_0.25"], 7)
check("Sec 7.2: ICM 0.1 flips", pr["H1"]["per_arm"]["icm_0.1"], 12)
check("Sec 7.2: mixture overlap", round(pr["overlap_by_arm"]["transfer"], 3), 0.985)
check("Table 1: Spearman overlap-shift P1", round(pr["H2"]["spearman"], 2), 0.35)
check("Table 1: placebo >= 0.05", pr["H3"]["datasets_placebo_ge_005"], 58)
check("Table 1: median range h", round(pr["H4"]["median_range_h"], 3), 0.016)
check("Table 1: median range PoI", round(pr["H4"]["median_range_poi"], 3), 0.034)
for key, want in (("delta=0.0", 135), ("delta=0.002", 70), ("delta=0.01", 7), ("delta=0.02", 3),
                  ("alpha=0.05", 44), ("alpha=0.2", 8)):
    check(f"Table 3: {key}", p1["sensitivity"][key]["H1"]["flips"], want)
check("Table 3: random source", p1["random_source"]["H1"]["flips"], 26)
p3 = load("confirmatory", "analysis_P3.json")["summary"]["primary"]
check("Sec 7.1: P3 flips", p3["H1"]["flips"], 13)
check("Sec 7.2: Spearman P3", round(p3["H2"]["spearman"], 2), 0.44)
p2 = load("confirmatory", "analysis_P2.json")["summary"]["primary"]
check("Sec 7.1: P2 flips", p2["H1"]["flips"], 7)
check("Sec 6.2: P2 data sets", p2["datasets"], 155)

s4 = load("phase4", "confirmatory", "analysis4.json")["summary"]
d = s4["descriptives"]
check("Table 1: suite flips, middle noise", d["mid|related"]["flips_any_primary"], 76)
check("Sec 7.2: suite flips, low noise", d["low|related"]["flips_any_primary"], 0)
check("Sec 7.2: suite flips, high noise (16%)", d["high|related"]["flips_any_primary"], 15)
check("Sec 7.2: mixture overlap, high noise", round(d["high|related"]["per_arm"]["transfer"]["median_overlap"], 2), 0.65)
for arm in ("icm", "icm_0.25", "icm_0.1", "rgpe"):
    check(f"Sec 7.2: suite middle-noise flips, {arm}", d["mid|related"]["per_arm"][arm]["flips"], 0)
real = load("phase4", "confirmatory", "analysis_real.json")["summary"]
check("Sec 7.3: global-split world flips", real["G7"]["flips_any_primary"], 20)
check("Sec 7.3: global-split world strict flips", real["G7"]["strict_flips"], 7)

a5 = load("phase5", "confirmatory", "analysis5.json")["summary"]
for panel, b, prot6 in (("P1", 0.558, 0.042), ("P3", 0.471, 0.041)):
    m = a5[panel]["mean_length"]
    check(f"Fig 5 / Sec 7.4: Bernstein length {panel}", round(m["bernstein"], 3), b)
    check(f"Fig 5: Protected-6 length {panel}", round(m["protected_6"], 3), prot6)
check("Sec 7.4: LP share P1 (88%)", round(a5["P1"]["mean_length"]["lp_12"] / a5["P1"]["mean_length"]["bernstein"], 2), 0.88)
check("Sec 7.4: LP share P3 (90%)", round(a5["P3"]["mean_length"]["lp_12"] / a5["P3"]["mean_length"]["bernstein"], 2), 0.90)
check("Table 1: gain P1", round(a5["P1"]["mean_d"], 3), 0.508)
check("Table 1: gain P3", round(a5["P3"]["mean_d"], 3), 0.404)

c = load("phase5c", "confirmatory", "analysis5c.json")["summary"]
k = c["confirmatory"]
check("Table 1: K1 flips", k["K1"]["flips"], 23)
check("Table 1: K2 flips", k["K2"]["flips"], 7)
check("Table 1: K3 mean", round(k["K3"]["mean"], 3), 0.013)
check("Table 1: K4 flips", k["K4"]["flips"], 18)
check("Table 1: K5 flips", k["K5"]["flips"], 13)
check("Table 1: K5 Holm p", round(k["K5"]["p_holm"], 2), 0.10)
check("Sec 7.3: P1 f-scoring reproduces study 1", c["P1"]["hypotheses"]["K1"]["f"]["flips"], 25)
check("Sec 7.3: P3 flips on bench", c["P3"]["hypotheses"]["K1"]["ft"]["flips"], 15)
check("Sec 7.3: P3 UCB flips", c["P3"]["hypotheses"]["K4"]["ft"]["flips"], 10)
check("Sec 7.3: P3 budget-30 flips", c["P3"]["hypotheses"]["K5"]["ft"]["flips"], 11)
b30 = c["band30"]
check("Sec 7.4: q = 26 equal-cost acceptance", b30["ft"]["accept_reject_nk100"][0] > 0 and True, True)
check("Sec 7.4: Protected-6 at q = 26", round(b30["f"]["protected6"], 3), 0.022)
print("\n%d mismatches" % len(fails))
sys.exit(1 if fails else 0)
