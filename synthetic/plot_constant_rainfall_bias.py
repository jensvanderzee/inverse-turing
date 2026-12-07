# -*- coding: utf-8 -*-
# Paper: Figure 11
"""
Supplementary Figure 11: final learned parameters of the four-site synthetic experiment trained on the true rainfall
(30 runs) and on rainfall multiplied by a constant factor alpha = 0.8 or 1.25 (10 runs each), plotted against the
resulting mean annual rainfall of the four sites. Question: does training absorb a constant rainfall bias entirely in
the water use efficiency (j -> j / alpha, the exact invariance of Eq. 2.1), leaving the other eight parameters at the
truth? All runs of a condition end within ~1e-5, so the boxes collapse to their median line; j / alpha is drawn as
short dotted lines. Y axis per panel: +-55 % of the truth as in Figure 3, widened in the j panel to include j / alpha.
Reads:  results/synthetic_invPDE_4site/results (true rainfall; train_invPDE_synthetic_batch.py),
        results/synthetic_invPDE_4site_rainbias_const{0.8,1.25}/results (train_invPDE_synthetic_4site_rainbias.py)
Writes: results/revision_experiments/final_params_constant_rainfall_bias.{png,pdf}
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from synthetic.compare_1site_vs_4site_relerr import GROUND_TRUTH  # noqa: E402  (one source for the truth)

OUT_DIR = os.path.join("results", "revision_experiments")
OUT = os.path.join(OUT_DIR, "final_params_constant_rainfall_bias")
CONDS = [("synthetic_invPDE_4site_rainbias_const0.8", 0.8, "#9e9e9e"),     # ordered dry -> wet
         ("synthetic_invPDE_4site", 1.0, "#1f77b4"),
         ("synthetic_invPDE_4site_rainbias_const1.25", 1.25, "#525252")]
ANNUAL_TOTALS = np.linspace(16.5, 24.5, 4)    # annual rainfall of the four synthetic sites (data generator units)
MEAN_RAIN = float(ANNUAL_TOTALS.mean())        # 20.5
PARAMS = [("infiltration_rate", "Infiltration rate"), ("seepage_rate", "Seepage rate"),
          ("plant_uptake_rate", "Plant uptake rate"), ("mortality_rate", "Mortality rate"),
          ("evaporation_rate", "Evaporation rate"), ("water_use_efficiency", "Water use efficiency"),
          ("surface_water_diffusion_coeff", "Surface water diffusion"),
          ("soil_water_diffusion_coeff", "Soil water diffusion"), ("biomass_diffusion_coeff", "Biomass diffusion")]
NUM_EPOCHS = 7500
Y_MARGIN_FRAC = 0.55
BOX_W = 2.2                                    # box width in rainfall units
FONT_SIZE = 15
plt.rcParams.update({"font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE, "axes.labelsize": FONT_SIZE,
                     "xtick.labelsize": FONT_SIZE - 2, "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE - 1})


def load(folder):
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join("results", folder, "results", "result_*.json")))]
    assert len(runs) >= 10 and all(r["num_epochs"] == NUM_EPOCHS for r in runs), folder
    return {p: np.array([r["parameter_history"][-1][p] for r in runs]) for p, _ in PARAMS}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = {tag: load(tag) for tag, _, _ in CONDS}
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    rng = np.random.default_rng(0)
    pos = [MEAN_RAIN * a for _, a, _ in CONDS]                       # 16.4, 20.5, 25.6
    labels = [f"{x:.1f}" + ("\n(true)" if a == 1.0 else "") for x, (_, a, _) in zip(pos, CONDS)]
    for ax, (p, title) in zip(axes.flat, PARAMS):
        vals = [data[tag][p] for tag, _, _ in CONDS]
        bp = ax.boxplot(vals, positions=pos, widths=BOX_W, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", linewidth=1.5), whiskerprops=dict(color="gray"),
                        capprops=dict(color="gray"))
        for patch, (*_, col) in zip(bp["boxes"], CONDS):
            patch.set_facecolor(col); patch.set_alpha(0.35); patch.set_edgecolor(col)
        for x, v, (*_, col) in zip(pos, vals, CONDS):
            ax.scatter(x + rng.uniform(-0.22, 0.22, len(v)) * BOX_W, v, color=col, alpha=0.85, s=22,
                       edgecolor="white", linewidth=0.5, zorder=3)
        truth = GROUND_TRUTH[p]
        ax.axhline(truth, color="k", linestyle="--", linewidth=1.3, label=f"Ground truth = {truth:g}")
        lo, hi = truth * (1 - Y_MARGIN_FRAC), truth * (1 + Y_MARGIN_FRAC)
        if p == "water_use_efficiency":
            for x, (_, a, _) in zip(pos, CONDS):
                if a != 1.0:
                    ax.plot([x - 0.65 * BOX_W, x + 0.65 * BOX_W], [truth / a] * 2, color="k", lw=1.6, ls=":",
                            zorder=4)
            ax.plot([], [], color="k", lw=1.6, ls=":", label="expected: truth / α")
        assert all(lo <= v.min() and v.max() <= hi for v in vals), title
        ax.set_ylim(lo, hi)
        ax.set_xlim(pos[0] - 2.5, pos[-1] + 2.5)
        ax.set_xticks(pos, labels)
        ax.get_xticklabels()[1].set_fontweight("bold")
        ax.set_title(title, fontsize=15)
        ax.set_ylabel("Parameter value")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=10, loc="best", framealpha=0.85)
    for ax in axes[-1]:
        ax.set_xlabel("mean annual rainfall, 4 sites (mm yr$^{-1}$)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}.{ext}", dpi=150)
    print(f"Saved {OUT}.png/.pdf")
    for tag, a, _ in CONDS:
        j = data[tag]["water_use_efficiency"]
        print(f"  rain x{a:<5g} j median {np.median(j):.4f}, expected {GROUND_TRUTH['water_use_efficiency'] / a:.4f}")


if __name__ == "__main__":
    main()
