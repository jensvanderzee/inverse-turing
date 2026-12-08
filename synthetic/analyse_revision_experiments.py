# -*- coding: utf-8 -*-
# Paper: Table 2 (all three columns) and the numbers of Supplementary Section 6.3
"""
Parameter recovery in the revision experiments (Table 2 and Supplementary Section 6.3; reviewer comments 4.3, 1.5, 4.1),
with the Table 2 metric: |learned - truth| / truth of the last saved parameters, mean and standard deviation
(ddof = 0, as in Table 2) over runs.

Conditions (one results folder each, same JSON format; all trained with learning-rate decay 0.999):
    1 site                      results/synthetic_invPDE_1site                (Table 2)
    4 sites                     results/synthetic_invPDE_4site                (Table 2)
    4 sites, same rain          results/synthetic_invPDE_4site_samerain       (data-volume control, Table 2)
    constant bias x0.8, x1.25   results/synthetic_invPDE_4site_rainbias_const<a>  (rainfall bias, Figure 11)

Runs are paired by run ID: run k starts from the same initial parameters in every condition. A run counts as
complete if it reached all epochs with a finite final loss; incomplete runs are listed but left out of the statistics.
The rain use efficiency R is Eq. 3.1 (as for Table 3) with the mean biomass of the condition's training data; the
loss at the true parameters is one forward simulation per site with the generator's parameters, as in training.

Usage:  python -m synthetic.analyse_revision_experiments
Reads:  the folders above, results/revision_data/data_4site{,_samerain}.pt (make_revision_data.py)
Writes: results/revision_experiments/relerr_by_condition.csv (Table 2, rainfall-bias numbers of Section 6.3),
        relerr_per_run.csv, loss_at_truth.json
"""
import csv
import json
import math
import os
from glob import glob

import numpy as np
import torch
import torch.nn as nn

# Ground truth and names exactly as for Table 2 (one source); checked against the data generator.
from synthetic.compare_1site_vs_4site_relerr import GROUND_TRUTH, PARAM_NAMES, PRETTY_NAMES
# Rain use efficiency R exactly as for Table 3 (Eq. 3.1)
from real_data.compare_invPDE_realdata_params_with_composite import compute_composite
from synthetic.train_invPDE_synthetic_batch import EcologicalParameters as EP
from synthetic.train_invPDE_synthetic_batch import invRietkerk

NUM_EPOCHS = 7500
RES = "results"
DATA_DIR = os.path.join(RES, "revision_data")
OUT = os.path.join(RES, "revision_experiments")
TRUTH_IN_GENERATOR = {
    "infiltration_rate": EP.INFILTRATION_RATE, "seepage_rate": EP.SEEPAGE_RATE,
    "plant_uptake_rate": EP.PLANT_UPTAKE_RATE, "mortality_rate": EP.MORTALITY_RATE,
    "evaporation_rate": EP.EVAPORATION_RATE, "water_use_efficiency": EP.WATER_USE_EFFICIENCY,
    "surface_water_diffusion_coeff": EP.SURFACE_WATER_DIFFUSION,
    "soil_water_diffusion_coeff": EP.SOIL_WATER_DIFFUSION, "biomass_diffusion_coeff": EP.BIOMASS_DIFFUSION,
}
assert TRUTH_IN_GENERATOR == GROUND_TRUTH, "Table 2 ground truth differs from the data generator"

# (label, results folder, training data: (data file, number of sites), rainfall factor alpha)
# The one-site data are site 0 of the same-rain file: same generator, rainfall and noise stream.
CONDITIONS = [
    ("1 site", "synthetic_invPDE_1site", ("data_4site_samerain.pt", 1), 1.0),
    ("4 sites", "synthetic_invPDE_4site", ("data_4site.pt", 4), 1.0),
    ("4 sites, same rain", "synthetic_invPDE_4site_samerain", ("data_4site_samerain.pt", 4), 1.0),
    ("constant bias x0.8", "synthetic_invPDE_4site_rainbias_const0.8", ("data_4site.pt", 4), 0.8),
    ("constant bias x1.25", "synthetic_invPDE_4site_rainbias_const1.25", ("data_4site.pt", 4), 1.25),
]


def mean_training_biomass(spec):
    """B for Eq. 3.1: mean biomass over all training snapshots of the condition (the synthetic counterpart
    of Table 3's mean over the training images)."""
    fname, n_sites = spec
    sites = torch.load(os.path.join(DATA_DIR, fname), weights_only=False)["training_data"][:n_sites]
    return float(np.mean([t.mean().item() for s in sites for t in s]))


def loss_at_truth(spec):
    """Training loss (summed over sites, steps_per_week = 1) of the TRUE parameters on the condition's data."""
    fname, n_sites = spec
    d = torch.load(os.path.join(DATA_DIR, fname), weights_only=False)
    model, mse, total = invRietkerk(trainable=False), nn.MSELoss(), 0.0
    eq, data = d["equilibrium_state"], d["training_data"]
    with torch.no_grad():
        for s in range(n_sites):
            H, W = torch.zeros(1, 1, 128, 128), torch.zeros(1, 1, 128, 128)
            B = eq.clone()
            prev_B, prev_T = B.clone(), B.clone()
            for y in range(len(data[s])):
                H, W, B = model.simulate_year_weekly(H, W, B, weekly_precipitation=d["profiles"][s], steps_per_week=1)
                total += mse(B - prev_B, data[s][y] - prev_T).item()
                prev_B, prev_T = B, data[s][y]
    return total


def load_runs(folder):
    """{run_id: dict(relerr=array(9), complete=bool, epochs=int, final_loss=float, min_late_loss, last)}"""
    runs = {}
    for path in sorted(glob(os.path.join(folder, "results", "result_*.json"))):
        with open(path) as f:
            r = json.load(f)
        last = r["parameter_history"][-1]
        rel = np.array([abs(last[n] - GROUND_TRUTH[n]) / GROUND_TRUTH[n] for n in PARAM_NAMES])
        fl = r.get("final_loss", float("nan"))
        complete = r.get("num_epochs", 0) == NUM_EPOCHS and fl is not None and math.isfinite(fl) \
            and bool(np.all(np.isfinite(rel)))
        # lowest loss over the last 500 epochs: the end of training oscillates, so the final loss is
        # only a phase; compare this with the loss at the true parameters
        tail = [x for x in r.get("loss_history", [])[-500:] if x is not None and math.isfinite(x)]
        runs[int(r["run_id"])] = dict(relerr=rel, complete=complete, epochs=r.get("num_epochs"), final_loss=fl,
                                      min_late_loss=min(tail) if tail else float("nan"), last=last)
    return runs


def main():
    os.makedirs(OUT, exist_ok=True)
    data, r_true, l_true, alpha = {}, {}, {}, {}
    for label, folder, spec, a in CONDITIONS:
        runs = load_runs(os.path.join(RES, folder))
        assert runs, f"no runs in {folder}"
        bad = sorted(k for k, v in runs.items() if not v["complete"])
        print(f"{label:22s}: {len(runs)} runs, {len(runs) - len(bad)} complete"
              + (f"; incomplete: {', '.join(f'{k} ({runs[k]['epochs']} epochs)' for k in bad)}" if bad else ""))
        B = mean_training_biomass(spec)
        r_true[label] = compute_composite(GROUND_TRUTH, B)
        l_true[label] = loss_at_truth(spec) if a == 1.0 else float("nan")
        for v in runs.values():
            v["R"] = compute_composite(v["last"], B)
            v["R_relerr"] = abs(v["R"] - r_true[label]) / r_true[label]
        data[label], alpha[label] = runs, a

    labels = list(data)
    stats = {}
    for label in labels:
        good = [v for v in data[label].values() if v["complete"]]
        rel = np.array([v["relerr"] for v in good])
        stats[label] = dict(n=len(good), mean=rel.mean(axis=0), std=rel.std(axis=0),
                            late=np.median([v["min_late_loss"] for v in good]),
                            R_mean=np.mean([v["R"] for v in good]), R_std=np.std([v["R"] for v in good]),
                            R_relerr=np.mean([v["R_relerr"] for v in good]),
                            j_median=np.median([v["last"]["water_use_efficiency"] for v in good]))

    # ---- Table 2: mean |rel err| (std) per parameter and condition
    print("\nMean |relative error| (std) over complete runs, relative to the true parameters")
    print(f"{'parameter':28s}" + "".join(f"{l[:22]:>24s}" for l in labels))
    for i, name in enumerate(PARAM_NAMES):
        print(f"{PRETTY_NAMES[name]:28s}" + "".join(
            f"{stats[l]['mean'][i]:>13.4f} ({stats[l]['std'][i]:.4f})" for l in labels))
    for title, fmt in [("Overall mean", lambda s: f"{s['mean'].mean():>13.4f}{'':11s}"),
                       ("|rel err| of R", lambda s: f"{s['R_relerr']:>13.4f}{'':11s}"),
                       ("n complete runs", lambda s: f"{s['n']:>13d}{'':11s}"),
                       ("lowest late loss (median)", lambda s: f"{s['late']:>13.4f}{'':11s}")]:
        print(f"{title:28s}" + "".join(fmt(stats[l]) for l in labels))
    print(f"{'loss at true parameters':28s}" + "".join(
        f"{l_true[l]:>13.4f}{'':11s}" if math.isfinite(l_true[l]) else f"{'-':>13s}{'':11s}" for l in labels))

    # ---- rainfall bias (Section 6.3, Figure 11): j -> j / alpha, other parameters unchanged, R -> R / alpha
    ref = stats["4 sites"]
    others = [i for i, n in enumerate(PARAM_NAMES) if n != "water_use_efficiency"]
    print("\nConstant rainfall bias (expected: j / alpha, other eight parameters as with the true rainfall)")
    for l in labels:
        if l.startswith("constant") or l == "4 sites":
            s, a = stats[l], alpha[l]
            print(f"  {l:22s} j median {s['j_median']:.4f} (j / alpha = {GROUND_TRUTH['water_use_efficiency'] / a:.4f});"
                  f" largest mean rel. err. of the other eight {s['mean'][others].max():.4f};"
                  f" R / R(4 sites) = {s['R_mean'] / ref['R_mean']:.4f} (1 / alpha = {1 / a:.4f})")

    with open(os.path.join(OUT, "relerr_by_condition.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "alpha", "n_complete", "n_runs"] + [f"{n}_mean" for n in PARAM_NAMES]
                   + [f"{n}_std" for n in PARAM_NAMES]
                   + ["overall_mean", "min_loss_last500_median", "loss_at_truth", "R_true", "R_mean", "R_std",
                      "R_relerr_mean", "water_use_efficiency_median"])
        for l in labels:
            s = stats[l]
            w.writerow([l, alpha[l], s["n"], len(data[l])] + [f"{x:.6g}" for x in s["mean"]]
                       + [f"{x:.6g}" for x in s["std"]] + [f"{s['mean'].mean():.6g}", f"{s['late']:.6g}",
                                                           f"{l_true[l]:.6g}", f"{r_true[l]:.6g}",
                                                           f"{s['R_mean']:.6g}", f"{s['R_std']:.6g}",
                                                           f"{s['R_relerr']:.6g}", f"{s['j_median']:.6g}"])

    # ---- paired per run: overall mean |rel err| next to the same run ID in the one- and four-site conditions
    with open(os.path.join(OUT, "relerr_per_run.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "run_id", "complete", "epochs", "final_loss", "min_loss_last500"] + PARAM_NAMES
                   + ["overall_mean", "overall_mean_1site_same_id", "overall_mean_4site_same_id"])
        for l in labels:
            for k, v in sorted(data[l].items()):
                refs = [data.get(r, {}).get(k) for r in ("1 site", "4 sites")]
                w.writerow([l, k, v["complete"], v["epochs"], v["final_loss"], f"{v['min_late_loss']:.6g}"]
                           + [f"{x:.6g}" for x in v["relerr"]] + [f"{v['relerr'].mean():.6g}"]
                           + ["" if x is None else f"{x['relerr'].mean():.6g}" for x in refs])

    with open(os.path.join(OUT, "loss_at_truth.json"), "w", encoding="utf-8") as f:
        json.dump({l: v for l, v in l_true.items() if math.isfinite(v)}, f, indent=1)
    print(f"\nWrote {OUT}/relerr_by_condition.csv, relerr_per_run.csv, loss_at_truth.json")


if __name__ == "__main__":
    main()
