# -*- coding: utf-8 -*-
# Paper: rainfall-bias runs (Figure 11, Supplementary Section 6.3)
"""
Rainfall-bias experiment (reviewer comments 1.5 and 4.1):
how well are the parameters recovered when the ANNUAL rainfall used for training is wrong, but the seasonal shape
within each year is right? Companion of train_invPDE_synthetic_4site_rainnoise.py (weekly forcing error), whose data,
training loop and helpers are imported unchanged.

Two modes, both on the published four-site data (true rainfall linspace(16.5, 24.5, 4), seasonal shape, noise):
  --mode annual --sigma s   training rainfall = true seasonal profile x f[site, year], where f[site, year] is the
                            ANNUAL-TOTAL error of the weekly forcing-error experiment with the same s and forcing seed
                            (sum of its weekly rainfall / true annual total). So the annual totals are identical to
                            that experiment, and only the within-year pattern differs: the pair separates errors in
                            the annual amounts from errors in the weekly timing and intensity.
  --mode constant --alpha a training rainfall = a x true rainfall. Eq. 2.1 is exactly invariant under p -> a p,
                            j -> j / a (H, W start at zero), so the
                            expected result is j / a with all other parameters at the truth. This tests whether
                            TRAINING finds that solution (Adam and the parameter clamp are not scale-invariant).
Run seeds 42 + id, as in the published experiments (run k starts from the same initial parameters as run k there).
--mode constant --alpha 1 reproduces the four-site run (rainnoise script, sigma 0) exactly (smoke-tested).
The manuscript reports the constant mode (alpha = 0.8 and 1.25, runs 0-9; Supplementary Section 6.3, Figure 11).

Usage:  python -m synthetic.train_invPDE_synthetic_4site_rainbias --mode constant --alpha 0.8 --start 0 --end 9 --device cpu \
            --data_file results/revision_data/data_4site.pt --output_dir results/synthetic_invPDE_4site_rainbias_const0.8
Writes: OUT/{models,results,checkpoints}/ in the published format, plus forcing.npz (forcing used, clean profiles,
        annual factors).
"""
import argparse
import math
import os
import time

import numpy as np
import torch

from synthetic.train_invPDE_synthetic_4site_rainnoise import (ANNUAL_TOTALS, LEARNING_RATE, NOISE_LEVEL, NUM_EPOCHS, YEARS,
                                                    get_data, make_data, perturbed_forcing, pick_device,
                                                    train_model_adam_forcing, write_json_atomic, write_npz_once)


def annual_factors(profiles, sigma, years, seed):
    """Annual-total error f[site, year] of the weekly forcing-error experiment with this sigma and seed."""
    clean = np.asarray(profiles, dtype=float)
    weekly = perturbed_forcing(profiles, sigma, years, seed)                  # (sites, years, weeks)
    return weekly.sum(axis=2) / clean.sum(axis=1)[:, None]


def biased_forcing(profiles, mode, sigma, alpha, years, seed):
    clean = np.asarray(profiles, dtype=float)
    if mode == "annual":
        f = annual_factors(profiles, sigma, years, seed)
    else:
        f = np.full((clean.shape[0], years), float(alpha))
    return clean[:, None, :] * f[:, :, None], f


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--mode", choices=["annual", "constant"], required=True)
    ap.add_argument("--sigma", type=float, default=None, help="annual mode: s of the weekly experiment to match")
    ap.add_argument("--alpha", type=float, default=None, help="constant mode: rainfall factor")
    ap.add_argument("--forcing_seed", type=int, default=0, help="as in the weekly experiment (0)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=9)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--data_file", default=None)
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="only for smoke tests")
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()
    assert (args.mode == "annual") == (args.sigma is not None) and (args.mode == "constant") == (args.alpha is not None), \
        "--mode annual needs --sigma, --mode constant needs --alpha"

    device = pick_device(args.device, args.gpu, args.threads)
    print(f"Using device: {device}" + (f" ({torch.get_num_threads()} threads)" if device.type == "cpu" else ""),
          flush=True)
    out = args.output_dir
    for sub in ("models", "results", "checkpoints"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    equilibrium_state, profiles, training_data = get_data(args, device, ANNUAL_TOTALS, NOISE_LEVEL,
                                                          lambda: make_data(device, NOISE_LEVEL))
    forcing, f = biased_forcing(profiles, args.mode, args.sigma, args.alpha, YEARS, args.forcing_seed)
    write_npz_once(os.path.join(out, "forcing.npz"), forcing=forcing, clean=np.asarray(profiles), annual_factor=f)
    print(f"mode {args.mode} (sigma {args.sigma}, alpha {args.alpha}): annual totals / truth, per site-year: "
          f"mean {f.mean():.3f}, min {f.min():.3f}, max {f.max():.3f}", flush=True)

    summary = []
    for run_id in range(args.start, args.end + 1):
        print(f"\n{'=' * 60}\n Starting run ID {run_id}\n{'=' * 60}", flush=True)
        run_seed, t0 = 42 + run_id, time.time()
        loss_history, model, initial_params, parameter_history = train_model_adam_forcing(
            training_data, equilibrium_state, forcing.tolist(), args.epochs, LEARNING_RATE, device, run_seed,
            ckpt_path=os.path.join(out, "checkpoints", f"run_{run_id:02d}.pt"))
        final_loss = loss_history[-1] if loss_history else float("nan")
        torch.save(model.state_dict(), os.path.join(out, "models", f"invPDE_run_{run_id:02d}.pt"))
        result = {"run_id": run_id, "seed": run_seed, "initial_params": initial_params,
                  "parameter_history": parameter_history, "loss_history": loss_history,
                  "num_epochs": len(loss_history), "final_loss": final_loss, "elapsed_seconds": time.time() - t0,
                  "mode": args.mode, "sigma": args.sigma, "alpha": args.alpha, "forcing_seed": args.forcing_seed,
                  "device": str(device), "data_file": args.data_file}
        path = os.path.join(out, "results", f"result_{run_id:02d}.json")
        write_json_atomic(path, result)
        print(f"  Saved -> {path}" + ("" if math.isfinite(final_loss) else " (non-finite final loss)"), flush=True)
        summary.append({k: result[k] for k in ("run_id", "seed", "num_epochs", "final_loss", "elapsed_seconds")})
    write_json_atomic(os.path.join(out, f"summary_{args.start:02d}-{args.end:02d}.json"), summary)


if __name__ == "__main__":
    main()
