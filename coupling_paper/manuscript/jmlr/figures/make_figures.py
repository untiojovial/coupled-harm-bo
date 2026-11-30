"""Regenerate every figure of the JMLR manuscript from the hashed result files.

Usage (from coupling_paper/):  python manuscript/jmlr/figures/make_figures.py
Inputs (read only):
  results/phase5c/confirmatory/analysis5c.json   Figures 1, 4, 5
  results/phase5/confirmatory/analysis5.json     Figures 2, 3
Outputs: manuscript/jmlr/figures/fig*.pdf and figure_data.json (the numbers plotted, for the text audit).
The band in Figure 2 is computed with the coupledharm package (software/coupledharm), which reproduces the
frozen phase-5 code (see its tests).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

import coupledharm as ch

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent

# Light-mode reference palette (dataviz skill), validated all-pairs for the three hues; gray is the reference arm.
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#7a7a7a"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ALPHA, DELTA = 0.10, 0.005
WIDTH = 6.0  # JMLR text width in inches

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.5,
})

ARM_NAME = {"local": "placebo (A vs. A)", "transfer": "mixture", "pibo": "πBO", "icm": "ICM"}
ARM_SHORT = {"local": "placebo", "transfer": "mixture", "pibo": "πBO", "icm": "ICM 0.5"}
ARM_COLOR = {"local": GRAY, "transfer": BLUE, "pibo": ORANGE, "icm": AQUA}
data = {}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def figure1(a5c):
    """Harm at the two endpoints, one point per data set (P1, EI, budget 15, in-sample scoring = phase 3)."""
    rows = a5c["details"]["P1"]
    arms = ["local", "transfer", "pibo", "icm"]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.15), sharex=True, sharey=True)
    data["fig1"] = {}
    for ax, arm in zip(axes, arms):
        h0 = np.array([r["stats"]["ei15"]["f"][arm]["h0"] for r in rows])
        h1 = np.array([r["stats"]["ei15"]["f"][arm]["h1"] for r in rows])
        flip = np.array([r["stats"]["ei15"]["f"][arm]["flip"] for r in rows])
        ov = np.median([r["stats"]["ei15"]["overlap"][arm] for r in rows])
        ax.axvspan(ALPHA, 0.5, ymax=ALPHA / 0.5, color=GRID, lw=0, zorder=0)
        ax.axvline(ALPHA, color=INK2, lw=0.8, ls=(0, (3, 2)))
        ax.axhline(ALPHA, color=INK2, lw=0.8, ls=(0, (3, 2)))
        ax.plot([0, 0.5], [0, 0.5], color=AXIS, lw=0.8)
        ax.scatter(h0[~flip], h1[~flip], s=9, color=BLUE, alpha=0.55, lw=0)
        ax.scatter(h0[flip], h1[flip], s=14, color=ORANGE, lw=0.6, edgecolor="white", zorder=3)
        ax.set_title(f"{ARM_SHORT[arm]}\noverlap {ov:.3f}", color=INK)
        ax.text(0.49, 0.012, f"{int(flip.sum())} flips", ha="right", va="bottom", color=INK)
        ax.set_xlim(0, 0.5)
        ax.set_ylim(0, 0.5)
        ax.set_xticks([0, 0.1, 0.3, 0.5], ["0", ".1", ".3", ".5"])
        ax.set_yticks([0, 0.1, 0.3, 0.5], ["0", ".1", ".3", ".5"])
        data["fig1"][arm] = dict(flips=int(flip.sum()), overlap_median=float(ov), n=len(rows))
    axes[0].set_ylabel("same world  h(1)")
    fig.supxlabel("independent worlds  h(0)", fontsize=9, y=0.0)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig1_endpoints.pdf")


def figure2(a5):
    """Bernstein bands of two certified crossings (mixture arm)."""
    picks = [("P1", "openml-1068"), ("P3", "pmlb-auto_insurance_losses")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True)
    grid = np.linspace(0, 1, 501)
    data["fig2"] = {}
    for ax, (panel, target) in zip(axes, picks):
        c = [c for c in a5["curves"][panel] if c["target"] == target][0]["arms"]["transfer"]
        counts = np.array(c["counts"])
        n = 100
        q = len(counts) - 1
        band = ch.BernsteinBand.from_counts(counts, n, 0.05)
        cert = band.certify(ALPHA)
        assert abs(cert.length - c["bernstein"]["length"]) < 1e-9, "band differs from the frozen analysis"
        lo, hi = band(grid)
        est = ch.basis(q, grid) @ (counts / n)
        ax.fill_between(grid, lo, hi, color=BLUE, alpha=0.18, lw=0, label="simultaneous 95% band")
        ax.plot(grid, est, color=BLUE, lw=1.5, label="plug-in curve")
        ax.scatter(np.arange(q + 1) / q, counts / n, s=10, color=BLUE, zorder=3, lw=0,
                   label="stratum estimates $\\hat a_k$ at $k/q$")
        ax.axhline(ALPHA, color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.text(0.995, ALPHA + 0.006, "α = 0.10", ha="right", va="bottom", color=INK)
        for (s, t) in cert.reject_intervals:
            ax.plot([s, t], [-0.025, -0.025], color=ORANGE, lw=4, solid_capstyle="butt")
            ax.text((s + t) / 2, -0.045, "reject", ha="center", va="top", color=INK)
        for (s, t) in cert.accept_intervals:
            ax.plot([s, t], [-0.025, -0.025], color=AQUA, lw=4, solid_capstyle="butt")
            ax.text(t, -0.045, "accept", ha="right", va="top", color=INK)
        r1, r2 = cert.threshold()
        ax.annotate("", xy=(r2, 0.585), xytext=(r1, 0.585),
                    arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8))
        ax.text(r2, 0.60, f"crossing in ({r1:.2f}, {r2:.2f})", ha="right", va="bottom", color=INK)
        ax.set_title(f"{panel}: {target}", color=INK)
        ax.set_xlabel("coupling ρ")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.09, 0.66)
        ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        data["fig2"][f"{panel}|{target}"] = dict(counts=counts.tolist(), reject=cert.reject_intervals,
                                                 accept=cert.accept_intervals, threshold=[r1, r2])
    axes[0].set_ylabel("harm  h(ρ)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), handlelength=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig2_band.pdf")


def figure3(a5):
    """Mean decidable length of [0, 1] by certification method, equal cost (1,200 runs of B per curve)."""
    methods = [("bernstein", "Bernstein band"), ("lp_12", "LP-12 (grid + degree-q)"), ("protected_6", "Protected-6"),
               ("protected_12", "Protected-12"), ("protected_24", "Protected-24"), ("dkw", "DKW band")]
    ceiling = {"protected_6": 0.095, "protected_12": 0.210, "protected_24": 0.438}
    s = a5["summary"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    y = np.arange(len(methods))[::-1]
    hgt = 0.36
    data["fig3"] = {}
    for off, panel, col in ((hgt / 2 + 0.02, "P1", BLUE), (-hgt / 2 - 0.02, "P3", ORANGE)):
        vals = [s[panel]["mean_length"][m] for m, _ in methods]
        ax.barh(y + off, vals, height=hgt, color=col, label=f"{panel} ({s[panel]['datasets']} data sets)")
        for yy, v in zip(y + off, vals):
            ax.text(v + 0.006 if v > 0.2 else 0.1 + 0.006 if v < 0.09 else v + 0.006, yy, f"{v:.3f}",
                    va="center", ha="left", color=INK, fontsize=8.5)
        data["fig3"][panel] = dict(zip([m for m, _ in methods], vals))
    for i, (m, _) in enumerate(methods):
        if m in ceiling:
            ax.plot([ceiling[m]] * 2, [y[i] - 0.42, y[i] + 0.42], color=INK, lw=1.6,
                    label="acceptance ceiling (q = 11)" if m == "protected_6" else None)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in methods])
    ax.set_xlim(0, 0.68)
    ax.set_xlabel("mean decidable length of [0, 1] (accept or reject certified)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3)
    save(fig, "fig3_length.pdf")


def figure4(a5c):
    """Coupling shift against shadowing, per arm and condition (independent-bench scoring)."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), sharey=True)
    marker = {"ei15": "o", "ucb15": "s", "ei30": "^"}
    data["fig4"] = {}
    for ax, panel in zip(axes, ("P1", "P3")):
        pa = a5c["summary"][panel]["per_arm"]
        for key, v in pa.items():
            cond, score, arm = key.split("|")
            if score != "ft":
                continue
            ax.scatter(v["overlap_median"], v["h0_minus_h1_mean"], s=34, marker=marker[cond],
                       color=ARM_COLOR[arm], edgecolor="white", lw=0.6, zorder=3)
            data["fig4"][f"{panel}|{key}"] = [v["overlap_median"], v["h0_minus_h1_mean"]]
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_title(panel, color=INK)
        ax.set_xlim(0.45, 1.05)
        ax.set_ylim(-0.012, 0.1)
    lab = {"P1": {"local": (0.97, 0.062), "transfer": (0.955, 0.022), "pibo": (0.585, 0.022), "icm": (0.66, -0.006)},
           "P3": {"local": (0.97, 0.097), "transfer": (0.955, 0.042), "pibo": (0.56, 0.022), "icm": (0.64, -0.006)}}
    for ax, panel in zip(axes, ("P1", "P3")):
        for arm, (x, y) in lab[panel].items():
            ax.text(x, y, ARM_SHORT[arm], color=INK, ha="right" if arm in ("local", "transfer") else "center",
                    va="center", fontsize=8.5)
    axes[0].set_ylabel("mean shift  h(0) − h(1)")
    fig.supxlabel("median overlap of B's queries with A's, same world", fontsize=9, y=0.0)
    handles = [plt.Line2D([], [], marker=m, ls="", color=INK2, label=c, markersize=5)
               for c, m in (("EI, budget 15", "o"), ("UCB, budget 15", "s"), ("EI, budget 30", "^"))]
    axes[0].legend(handles=handles, loc="upper left", handletextpad=0.3)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig4_mechanism.pdf")


def figure5(a5c):
    """Share of data sets with a decision change (mixture or ICM), by condition and scoring."""
    conds = [("ei15", "EI, 15"), ("ucb15", "UCB, 15"), ("ei30", "EI, 30")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1), sharey=True)
    data["fig5"] = {}
    for ax, panel in zip(axes, ("P1", "P3")):
        hyp = a5c["summary"][panel]["hypotheses"]
        n = a5c["summary"][panel]["datasets"]
        key = {"ei15": "K1", "ucb15": "K4", "ei30": "K5"}
        x = np.arange(len(conds))
        w = 0.36
        for off, score, col, lab in ((-w / 2 - 0.02, "f", BLUE, "same table (f)"),
                                     (w / 2 + 0.02, "ft", ORANGE, "independent bench (f_test)")):
            vals = [100 * hyp[key[c]][score]["proportion"] for c, _ in conds]
            ax.bar(x + off, vals, width=w, color=col, label=lab)
            for xx, v, (c, _) in zip(x + off, vals, conds):
                ax.text(xx, v + 0.5, f"{hyp[key[c]][score]['flips']}", ha="center", va="bottom", color=INK,
                        fontsize=8.5)
            data["fig5"][f"{panel}|{score}"] = vals
        ax.axhline(5, color=INK, lw=0.8, ls=(0, (3, 2)), label="5% null rate" if panel == "P1" else None)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in conds])
        ax.set_title(f"{panel} ({n} data sets)", color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("data sets with a flip (%)")
    axes[0].set_ylim(0, 26)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig5_robustness.pdf")


def main():
    a5c = json.loads((RES / "phase5c" / "confirmatory" / "analysis5c.json").read_text())
    a5 = json.loads((RES / "phase5" / "confirmatory" / "analysis5.json").read_text())
    figure1(a5c)
    figure2(a5)
    figure3(a5)
    figure4(a5c)
    figure5(a5c)
    (OUT / "figure_data.json").write_text(json.dumps(data, indent=1))
    print(json.dumps(data, indent=1)[:3000])


if __name__ == "__main__":
    main()
