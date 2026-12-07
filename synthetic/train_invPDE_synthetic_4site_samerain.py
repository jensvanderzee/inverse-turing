# -*- coding: utf-8 -*-
# Paper: data-volume control runs (Figure 3, Table 6)
"""
Data-volume control for reviewer comment 4.3: four synthetic sites that all
receive the SAME rainfall (the one-site level, 16.5), so that the training data
are as large as in the four-site experiment but contain no rainfall diversity.

Everything else is identical to the published four-site experiment
(train_invPDE_synthetic_batch.py, which this script imports): same ground truth,
same initial (equilibrium) state, same seasonal rainfall shape, observation noise
sigma = 0.05, 1 integration step per week, 7500 epochs, lr 0.1, run seed 42 + id.
The four sites therefore share one true trajectory and differ only in their
independent observation-noise realisations. With the same run IDs, run k starts
from the same initial parameters as run k of the published 1-site and 4-site
experiments, so the three conditions can be compared run by run.

    one site (16.5)          -> results/synthetic_invPDE_1site   (published)
    four sites, 16.5..24.5   -> results/synthetic_invPDE_4site   (published)
    four sites, all 16.5     -> results/synthetic_invPDE_4site_samerain (this script)

Usage:  python -m synthetic.train_invPDE_synthetic_4site_samerain --start 0 --end 9 --gpu 0
        python -m synthetic.train_invPDE_synthetic_4site_samerain --start 3 --end 3 --device cpu \
               --data_file results/revision_data/data_4site_samerain.pt   (one run on one CPU core)
        (--epochs 3 for a smoke test)
        Continue finished runs to 15000 epochs (not used in the manuscript):
        python -m synthetic.train_invPDE_synthetic_4site_samerain --start 0 --end 0 --device cpu \
               --data_file results/revision_data/data_4site_samerain.pt --epochs 15000 \
               --continue_from results/synthetic_invPDE_4site_samerain_cpu \
               --output_dir results/synthetic_invPDE_4site_samerain_cpu_cont15000
        (result JSONs then hold the full 15000-epoch histories; elapsed_seconds covers the continuation only)
Writes: results/synthetic_invPDE_4site_samerain/{models,results}/ and summary_XX-XX.json,
        in the same format as the published runs.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from synthetic.train_invPDE_synthetic_batch import SyntheticDataGenerator, generate_weekly_precipitation, set_seed
# Same loop as train_model_adam, plus checkpoint/resume; with the same rainfall every year it is
# identical to train_model_adam (train_invPDE_synthetic_4site_rainnoise.py --check).
from synthetic.train_invPDE_synthetic_4site_rainnoise import (get_data, pick_device, train_model_adam_forcing,
                                                    write_json_atomic)

# ---------------------------------------------------------------- settings
SAME_RAIN = 16.5             # annual rainfall of every site (= the one-site level)
N_SITES = 4
NOISE_LEVEL = 0.05           # observation noise, as published
EQUILIBRIUM_RAIN = 19.0      # initial state, as published
EQUILIBRIUM_YEARS = 100
YEARS = 10
NUM_EPOCHS = 7500
LEARNING_RATE = 0.1
OUT_DEFAULT = os.path.join("results", "synthetic_invPDE_4site_samerain")
ANNUAL_TOTALS = [SAME_RAIN] * N_SITES


def make_data(device):
    """The control's training data, generated exactly like the published four-site data."""
    set_seed(42)  # same ground truth and noise stream as the published runs
    gen = SyntheticDataGenerator(grid_size=(128, 128), device=device)
    equilibrium_state = gen.generate_equilibrium_state(
        equilibrium_precipitation=EQUILIBRIUM_RAIN, equilibrium_years=EQUILIBRIUM_YEARS)
    profiles = [generate_weekly_precipitation(annual_total=at, peak_week=26.0, amplitude_fraction=0.7)
                for at in ANNUAL_TOTALS]
    training_data = gen.generate_training_data(profiles, equilibrium_state, time_series_years=YEARS,
                                               noise_level=NOISE_LEVEL, steps_per_week=1)
    return equilibrium_state, profiles, training_data


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=9)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads per run (1 is fastest per core)")
    ap.add_argument("--data_file", default=None, help="training data made by make_revision_data.py "
                                                       "(required on a CPU)")
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="only for smoke tests")
    ap.add_argument("--output_dir", default=OUT_DEFAULT)
    ap.add_argument("--continue_from", default=None,
                    help="folder of FINISHED runs: copy each run's final checkpoint into --output_dir and train on "
                         "to --epochs (same optimiser and learning-rate state, so the schedule keeps decaying). "
                         "The source folder is only read.")
    args = ap.parse_args()
    if args.continue_from:
        assert os.path.abspath(args.continue_from) != os.path.abspath(args.output_dir), \
            "--output_dir must differ from --continue_from (never overwrite the finished runs)"

    device = pick_device(args.device, args.gpu, args.threads)
    print(f"Using device: {device}" + (f" ({torch.get_num_threads()} threads)" if device.type == "cpu" else ""),
          flush=True)
    for sub in ("models", "results", "checkpoints"):
        os.makedirs(os.path.join(args.output_dir, sub), exist_ok=True)

    equilibrium_state, profiles, training_data = get_data(
        args, device, ANNUAL_TOTALS, NOISE_LEVEL, lambda: make_data(device))
    annual_totals = ANNUAL_TOTALS

    summary = []
    for run_id in range(args.start, args.end + 1):
        print(f"\n{'=' * 60}\n Starting run ID {run_id}\n{'=' * 60}", flush=True)
        run_seed = 42 + run_id
        t0 = time.time()
        forcing = [[p] * YEARS for p in profiles]     # same rainfall every year, as published
        ckpt = os.path.join(args.output_dir, "checkpoints", f"run_{run_id:02d}.pt")
        if args.continue_from and not os.path.exists(ckpt):
            src = os.path.join(args.continue_from, "checkpoints", f"run_{run_id:02d}.pt")
            done = json.load(open(os.path.join(args.continue_from, "results", f"result_{run_id:02d}.json")))
            ck = torch.load(src, map_location="cpu", weights_only=False)
            assert ck["epoch"] + 1 == done["num_epochs"] == len(ck["loss_history"]), \
                f"{src} is not the final checkpoint of a finished run"
            assert args.epochs > done["num_epochs"], "--epochs must exceed the finished runs' epochs"
            assert ck["loss_history"] == done["loss_history"], "checkpoint and result disagree"
            tmp = ckpt + ".tmp"
            torch.save(ck, tmp)
            os.replace(tmp, ckpt)
            print(f"Continuing run {run_id} from {src} (epoch {ck['epoch'] + 1} of {args.epochs})", flush=True)
        loss_history, model, initial_params, parameter_history = train_model_adam_forcing(
            training_data, equilibrium_state, forcing, args.epochs, LEARNING_RATE, device, run_seed,
            ckpt_path=ckpt)
        elapsed = time.time() - t0
        final_loss = loss_history[-1] if loss_history else float("nan")

        torch.save(model.state_dict(), os.path.join(args.output_dir, "models", f"invPDE_run_{run_id:02d}.pt"))
        result = {"run_id": run_id, "seed": run_seed, "initial_params": initial_params,
                  "parameter_history": parameter_history, "loss_history": loss_history,
                  "num_epochs": len(loss_history), "final_loss": final_loss, "elapsed_seconds": elapsed,
                  "annual_totals": annual_totals, "noise_level": NOISE_LEVEL,
                  "device": str(device), "data_file": args.data_file}
        path = os.path.join(args.output_dir, "results", f"result_{run_id:02d}.json")
        write_json_atomic(path, result)
        print(f"  Saved -> {path}", flush=True)
        summary.append({k: result[k] for k in ("run_id", "seed", "num_epochs", "final_loss", "elapsed_seconds")})

    write_json_atomic(os.path.join(args.output_dir, f"summary_{args.start:02d}-{args.end:02d}.json"), summary)
    losses = [s["final_loss"] for s in summary if not math.isnan(s["final_loss"])]
    print(f"\n{len(summary)} runs done; final loss mean {np.mean(losses):.6f}" if losses else "no finite losses",
          flush=True)


if __name__ == "__main__":
    main()
