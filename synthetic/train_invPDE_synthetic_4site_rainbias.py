# -*- coding: utf-8 -*-
# Paper: rainfall-bias runs (Figure 11, Supplementary Section 6.3)
"""
Rainfall-bias experiment (reviewer comments 1.5 and 4.1):
how well are the parameters recovered when the rainfall used for training is a constant factor alpha times the
true rainfall? Data, training loop and helpers are those of train_invPDE_synthetic_4site.py, imported unchanged.

The data are the published four-site data (true rainfall linspace(16.5, 24.5, 4), seasonal shape, noise); the
training rainfall is alpha x true rainfall. Eq. 2.1 is exactly invariant under p -> a p, j -> j / a (H, W start
at zero), so the expected result is j / alpha with all other parameters at the truth. This tests whether
TRAINING finds that solution (Adam and the parameter clamp are not scale-invariant).
Run seeds 42 + id, as in the published experiments (run k starts from the same initial parameters as run k there).
--alpha 1 reproduces the four-site run exactly. The manuscript reports alpha = 0.8 and 1.25, runs 0-9
(Supplementary Section 6.3, Figure 11).

Usage:  python -m synthetic.train_invPDE_synthetic_4site_rainbias --alpha 0.8 --start 0 --end 9 --device cpu \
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

from synthetic.train_invPDE_synthetic_4site import (ANNUAL_TOTALS, LEARNING_RATE, NOISE_LEVEL, NUM_EPOCHS, YEARS,
                                                    get_data, make_data, pick_device, train_model_adam_forcing,
                                                    write_json_atomic, write_npz_once)


def biased_forcing(profiles, alpha, years):
    """forcing[site, year, week] = alpha x true weekly rainfall; also returns the factor per site-year."""
    clean = np.asarray(profiles, dtype=float)
    f = np.full((clean.shape[0], years), float(alpha))
    return clean[:, None, :] * f[:, :, None], f


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--alpha", type=float, required=True, help="rainfall factor")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=9)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--data_file", default=None)
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="only for smoke tests")
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    device = pick_device(args.device, args.gpu, args.threads)
    print(f"Using device: {device}" + (f" ({torch.get_num_threads()} threads)" if device.type == "cpu" else ""),
          flush=True)
    out = args.output_dir
    for sub in ("models", "results", "checkpoints"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    equilibrium_state, profiles, training_data = get_data(args, device, ANNUAL_TOTALS, NOISE_LEVEL,
                                                          lambda: make_data(device, NOISE_LEVEL))
    forcing, f = biased_forcing(profiles, args.alpha, YEARS)
    write_npz_once(os.path.join(out, "forcing.npz"), forcing=forcing, clean=np.asarray(profiles), annual_factor=f)
    print(f"alpha {args.alpha}: training rainfall = {args.alpha} x true rainfall", flush=True)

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
                  "alpha": args.alpha, "device": str(device), "data_file": args.data_file}
        path = os.path.join(out, "results", f"result_{run_id:02d}.json")
        write_json_atomic(path, result)
        print(f"  Saved -> {path}" + ("" if math.isfinite(final_loss) else " (non-finite final loss)"), flush=True)
        summary.append({k: result[k] for k in ("run_id", "seed", "num_epochs", "final_loss", "elapsed_seconds")})
    write_json_atomic(os.path.join(out, f"summary_{args.start:02d}-{args.end:02d}.json"), summary)


if __name__ == "__main__":
    main()
