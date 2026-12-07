# -*- coding: utf-8 -*-
# Paper: check of the integration time step used for Figure 7b
"""
Time-step convergence of the long-term simulations: final mean biomass after 1000 years from subsite a, for a
learned real-data model at a fixed annual rainfall, as a function of the number
of integration sub-steps per week (dt = 1 / (52 * steps) yr).

Uses bifurcation_parallel.py's own model builder, initial condition, rainfall
shape and simulator (only STEPS_PER_WEEK is varied). Results are appended to the
CSV one point at a time; rerunning skips points already done. Needs the outputs
of realdata_train_invPDE.py and realdata_parameter_analysis.py.

Writes results/real_data/timestep_convergence/{timestep_convergence.csv,
timestep_convergence.png}.
"""
#%%
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import long_term.bifurcation_parallel as bp

MODELS = [95, 2]                     # best model on the test sites at 5 and at 3 steps per week
ANNUAL_PRECIP_MM = 318.0             # highest Fig 7b inset
STEPS_PER_WEEK = [2, 3, 4, 6, 8, 16]
OUT_DIR = os.path.join("results", "real_data", "timestep_convergence")
CSV = os.path.join(OUT_DIR, "timestep_convergence.csv")


def run_points():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = pd.read_csv(bp.PARAM_CSV, index_col=0)
    ib = bp.load_initial_conditions(device)
    done = pd.read_csv(CSV) if os.path.exists(CSV) else pd.DataFrame(columns=["model_id", "steps_per_week"])
    for mid in MODELS:
        model = bp.build_model_from_dict(params.loc[mid].to_dict(), device)
        for spw in STEPS_PER_WEEK:
            if ((done.model_id == mid) & (done.steps_per_week == spw)).any():
                continue
            bp.STEPS_PER_WEEK = spw
            t0 = time.time()
            mean_b, field = bp.simulate_final_biomass(model, ib, ANNUAL_PRECIP_MM, bp.NUM_YEARS,
                                                      device, return_spatial=True)
            finite = bool(np.isfinite(field).all())
            row = pd.DataFrame([{"model_id": mid, "steps_per_week": spw, "dt_yr": 1.0 / (52 * spw),
                                 "annual_precip_mm": ANNUAL_PRECIP_MM, "years": bp.NUM_YEARS,
                                 "final_mean_biomass": mean_b if finite else np.nan,
                                 "min_biomass": float(np.nanmin(field)), "all_finite": finite,
                                 "seconds": time.time() - t0}])
            row.to_csv(CSV, mode="a", header=not os.path.exists(CSV), index=False)
            print(f"model {mid}, {spw:2d} steps/week: mean biomass {mean_b:.1f} g/m^2, "
                  f"finite={finite}, {time.time() - t0:.0f} s", flush=True)


def plot():
    df = pd.read_csv(CSV)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for mid, g in df.groupby("model_id"):
        g = g.sort_values("dt_yr")
        ax.plot(g.dt_yr * 365, g.final_mean_biomass, "o-", label=f"model {mid}")
    for spw, ls in [(3, "--"), (4, ":")]:
        ax.axvline(365 / (52 * spw), color="grey", ls=ls, lw=1,
                   label=f"{spw} steps/week ({'training' if spw == 3 else '1000-yr simulations'})")
    ax.set_xlabel("Time step dt [days]")
    ax.set_ylabel("Mean biomass after 1000 yr [g/m$^2$]")
    ax.set_title(f"Time-step convergence, {ANNUAL_PRECIP_MM:.0f} mm/yr, from subsite a", fontsize=11)
    ax.set_xlim(left=0)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "timestep_convergence.png"), dpi=200)


#%%
if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    run_points()
    plot()
    print(pd.read_csv(CSV).to_string(index=False))
