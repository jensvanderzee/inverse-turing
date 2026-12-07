# -*- coding: utf-8 -*-
# Paper: Figure 3
"""
Figure 3: boxplots of the final learned parameters of the synthetic experiment for one site (red), the data-volume
control with four sites that all receive the one-site rainfall (grey), and four sites with different rainfall (blue),
30 runs each. Question: does four times the data from ONE rainfall regime pin the parameters down, or only rainfall
diversity? (Section 3.1, Supplementary Section 6.3.)

Style as in the original two-condition figure: box + jittered points, ground truth dashed, y window +-55 % of the
truth. Runs outside the window are reported on stdout.
Reads:  results/synthetic_invPDE_1site/results, results/synthetic_invPDE_4site_samerain/results,
        results/synthetic_invPDE_4site/results (result_*.json; train_invPDE_synthetic_batch_1site.py,
        train_invPDE_synthetic_4site_samerain.py, train_invPDE_synthetic_batch.py)
Writes: results/param_comparison_1site_vs_4site/final_params_1site_control_4site.{png,pdf}
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from synthetic.compare_1site_vs_4site_relerr import GROUND_TRUTH  # noqa: E402  (one source for the truth)

OUT_DIR = os.path.join("results", "param_comparison_1site_vs_4site")
OUT = os.path.join(OUT_DIR, "final_params_1site_control_4site")
REGIMES = [("1 site", os.path.join("results", "synthetic_invPDE_1site", "results"), "#d62728"),
           ("4 sites,\nsame rain", os.path.join("results", "synthetic_invPDE_4site_samerain", "results"), "#7f7f7f"),
           ("4 sites,\ndifferent rain", os.path.join("results", "synthetic_invPDE_4site", "results"), "#1f77b4")]
PARAMS = [("infiltration_rate", "Infiltration rate"), ("seepage_rate", "Seepage rate"),
          ("plant_uptake_rate", "Plant uptake rate"), ("mortality_rate", "Mortality rate"),
          ("evaporation_rate", "Evaporation rate"), ("water_use_efficiency", "Water use efficiency"),
          ("surface_water_diffusion_coeff", "Surface water diffusion"),
          ("soil_water_diffusion_coeff", "Soil water diffusion"), ("biomass_diffusion_coeff", "Biomass diffusion")]
N_RUNS, NUM_EPOCHS = 30, 7500
Y_MARGIN_FRAC = 0.55
FONT_SIZE = 15
plt.rcParams.update({"font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE, "axes.labelsize": FONT_SIZE,
                     "xtick.labelsize": FONT_SIZE - 2, "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE - 1})


def load(folder):
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(folder, "result_*.json")))]
    assert len(runs) == N_RUNS and all(r["num_epochs"] == NUM_EPOCHS for r in runs), folder
    return {p: np.array([r["parameter_history"][-1][p] for r in runs]) for p, _ in PARAMS}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = {lab: load(folder) for lab, folder, _ in REGIMES}
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    rng = np.random.default_rng(0)
    pos = np.arange(len(REGIMES))
    for ax, (p, title) in zip(axes.flat, PARAMS):
        vals = [data[lab][p] for lab, _, _ in REGIMES]
        bp = ax.boxplot(vals, positions=pos, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", linewidth=1.5), whiskerprops=dict(color="gray"),
                        capprops=dict(color="gray"))
        for patch, (_, _, col) in zip(bp["boxes"], REGIMES):
            patch.set_facecolor(col); patch.set_alpha(0.35); patch.set_edgecolor(col)
        truth = GROUND_TRUTH[p]
        lo, hi = truth * (1 - Y_MARGIN_FRAC), truth * (1 + Y_MARGIN_FRAC)
        for j, (v, (lab, _, col)) in enumerate(zip(vals, REGIMES)):
            ax.scatter(j + rng.uniform(-0.12, 0.12, len(v)), v, color=col, alpha=0.75, s=22, edgecolor="white",
                       linewidth=0.5, zorder=3)
            out = int(np.sum((v < lo) | (v > hi)))
            if out:
                print(f"WARNING {title}, {lab!r}: {out} runs outside the y window")
        ax.axhline(truth, color="k", linestyle="--", linewidth=1.3, label=f"Ground truth = {truth:g}")
        ax.set_ylim(lo, hi)
        ax.set_xticks(pos, [lab for lab, _, _ in REGIMES])
        ax.set_title(title, fontsize=15)
        ax.set_ylabel("Parameter value")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=10, loc="best", framealpha=0.85)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}.{ext}", dpi=150)
    print(f"Saved {OUT}.png/.pdf")


if __name__ == "__main__":
    main()
