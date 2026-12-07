# -*- coding: utf-8 -*-
# Paper: with --sigma 0, the included four-site runs (Figures 3, 4, 5 and 11, Tables 2 and 6); sigma > 0 is not used
"""
Forcing-error experiment for reviewer comments 1.5 and 4.1: how well are the
parameters recovered when the rainfall used for TRAINING is wrong?

The ground truth is generated exactly as in the published four-site experiment
(train_invPDE_synthetic_batch.py, imported here): same parameters, initial state,
four annual rainfall levels linspace(16.5, 24.5, 4), seasonal shape, observation
noise, 1 integration step per week. The model is then trained on a perturbed
copy of that rainfall: every week of every year at every site is multiplied by
an independent lognormal factor exp(sigma*z - sigma^2/2), z ~ N(0, 1), whose
mean is 1. The expected annual total is unchanged; timing and intensity are not.
In the manuscript this script is used only with sigma = 0, which trains on the
true rainfall: these are the four-site runs of Table 2 and Figures 3-5
(results/synthetic_invPDE_4site). The forcing-error runs (sigma > 0) are not
reported. The constant rainfall bias is train_invPDE_synthetic_4site_rainbias.py.

One forcing-error realisation is drawn per (sigma, --forcing_seed) and shared by
all runs, as for real data, where there is one ERA5 record and many
initialisations. Run seeds are 42 + id, so run k starts from the same initial
parameters as run k of the published experiments.

Scale of sigma: ERA5 against the Niamey AMMA-CATCH gauge network (1 deg box at
13.5N 2.5E, daily, June-September 2002-2019) has bias -1.78 mm/d, bias-corrected
RMSD 8.3 mm/d and correlation 35 % (GIRAFE v1, Table 4; ESSD 17:4097, 2025).

The training loop below is train_model_adam with the rainfall indexed by year;
with sigma = 0 it reproduces train_model_adam exactly (checked with --check).

Usage:  python -m synthetic.train_invPDE_synthetic_4site_rainnoise --sigma 0.5 --start 0 --end 9 --gpu 0
        python -m synthetic.train_invPDE_synthetic_4site_rainnoise --sigma 0.5 --start 3 --end 3 --device cpu \
               --data_file results/revision_data/data_4site.pt         (one run on one CPU core)
        python -m synthetic.train_invPDE_synthetic_4site_rainnoise --check     (sigma = 0 and resume checks, GPU)
Writes: results/synthetic_invPDE_4site_rainnoise<sigma>[_obs<obs>]/{models,results}/,
        same format as the published runs, plus the forcing used (forcing.npz).
"""
import argparse
import json
import math
import os
import time
from typing import List

import numpy as np
import torch
import torch.nn as nn

from synthetic.train_invPDE_synthetic_batch import (SyntheticDataGenerator, generate_weekly_precipitation,
                                          invRietkerk, set_seed, train_model_adam)

# ---------------------------------------------------------------- settings
ANNUAL_TOTALS = torch.linspace(16.5, 24.5, 4).tolist()   # as published
NOISE_LEVEL = 0.05           # observation noise, as published (override with --obs_noise)
EQUILIBRIUM_RAIN = 19.0
EQUILIBRIUM_YEARS = 100
YEARS = 10
NUM_EPOCHS = 7500
LEARNING_RATE = 0.1


def perturbed_forcing(profiles: List[List[float]], sigma: float, years: int, seed: int) -> np.ndarray:
    """forcing[site, year, week] = clean weekly rate * lognormal factor with mean 1."""
    clean = np.asarray(profiles, dtype=float)                     # (sites, weeks)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((clean.shape[0], years, clean.shape[1]))
    return clean[:, None, :] * np.exp(sigma * z - 0.5 * sigma ** 2)


def train_model_adam_forcing(training_data, equilibrium_state, forcing, num_epochs, learning_rate,
                             device, seed, save_interval=10, steps_per_week=1,
                             ckpt_path=None, ckpt_every=250, _stop_after=None):
    """train_model_adam (train_invPDE_synthetic_batch.py) with forcing[site][year] instead of one
    profile per site. Everything else, including optimiser, schedule and clamping, is unchanged.

    If ckpt_path is given, the model, optimiser, scheduler and histories are saved there every
    ckpt_every epochs, and a run that finds the file resumes after the saved epoch. Training is
    deterministic after initialisation, so a resumed run continues exactly (checked with --check).
    _stop_after is for that check only: it returns early as if the process had been killed."""
    if seed is not None:
        set_seed(seed)
    model = invRietkerk(trainable=True).to(device)
    loss_function = nn.MSELoss()
    initial_params = {n: p.item() for n, p in model.named_parameters() if p.data.shape == torch.Size([1])}
    parameter_history = []
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.95), eps=1e-8)
    # Learning-rate decay 0.999 per epoch, as in the revised manuscript (Sec. 2.2.3) and all reported synthetic runs.
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.999)
    loss_history = []
    start_epoch = 0
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        initial_params, parameter_history, loss_history = ck["initial_params"], ck["parameter_history"], ck["loss_history"]
        start_epoch = ck["epoch"] + 1
        print(f"Resuming from {ckpt_path} at epoch {start_epoch}", flush=True)

    def save_checkpoint(epoch):
        tmp = ckpt_path + ".tmp"
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "initial_params": initial_params,
                    "parameter_history": parameter_history, "loss_history": loss_history}, tmp)
        os.replace(tmp, ckpt_path)   # never leave a half-written checkpoint

    def compute_loss():
        total_loss = 0
        for site_idx in range(len(training_data)):
            pred_surface_water = torch.zeros(1, 1, 128, 128, device=device)
            pred_soil_water = torch.zeros(1, 1, 128, 128, device=device)
            pred_biomass = equilibrium_state.clone()
            prev_pred_biomass = pred_biomass.clone()
            prev_target_biomass = pred_biomass.clone()
            for year_idx in range(len(training_data[site_idx])):
                pred_surface_water, pred_soil_water, pred_biomass = model.simulate_year_weekly(
                    pred_surface_water, pred_soil_water, pred_biomass,
                    weekly_precipitation=forcing[site_idx][year_idx], steps_per_week=steps_per_week)
                target_biomass = training_data[site_idx][year_idx]
                total_loss += loss_function(pred_biomass - prev_pred_biomass,
                                            target_biomass - prev_target_biomass)
                prev_pred_biomass = pred_biomass
                prev_target_biomass = target_biomass
        return total_loss

    def capture_parameters(epoch):
        params = {"epoch": epoch}
        for name, param in model.named_parameters():
            if param.data.shape == torch.Size([1]):
                params[name] = param.item()
        return params

    for epoch in range(start_epoch, num_epochs):
        optimizer.zero_grad()
        loss = compute_loss()
        loss.backward()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for param in model.parameters():
                if param.data.shape == torch.Size([1]):
                    param.data.clamp_(0.0001, 10000)
        loss_value = loss.item()
        loss_history.append(loss_value)
        if epoch % save_interval == 0:
            parameter_history.append(capture_parameters(epoch))
        if math.isnan(loss_value):
            print(f"NaN loss encountered at epoch {epoch}", flush=True)
            break
        if epoch % 100 == 0 or epoch == num_epochs - 1:
            print(f"Epoch {epoch:4d}, Loss: {loss_value:.6f}", flush=True)
        if ckpt_path and (epoch + 1) % ckpt_every == 0:
            save_checkpoint(epoch)
        if _stop_after is not None and epoch + 1 >= _stop_after:
            return None
    if (num_epochs - 1) % save_interval != 0:
        parameter_history.append(capture_parameters(num_epochs - 1))
    return loss_history, model, initial_params, parameter_history


def make_data(device, obs_noise):
    set_seed(42)  # same ground truth and noise stream as the published runs
    gen = SyntheticDataGenerator(grid_size=(128, 128), device=device)
    equilibrium_state = gen.generate_equilibrium_state(
        equilibrium_precipitation=EQUILIBRIUM_RAIN, equilibrium_years=EQUILIBRIUM_YEARS)
    profiles = [generate_weekly_precipitation(annual_total=at, peak_week=26.0, amplitude_fraction=0.7)
                for at in ANNUAL_TOTALS]
    data = gen.generate_training_data(profiles, equilibrium_state, time_series_years=YEARS,
                                      noise_level=obs_noise, steps_per_week=1)
    return equilibrium_state, profiles, data


# ---------------------------------------------------------------- data files and device
# The synthetic truth (random initial state, observation noise) is drawn with torch.rand/randn on
# the device, and the CPU and CUDA generators give different numbers for the same seed: data made
# on a CPU are a different synthetic world from the published (GPU) one. So the data are made once
# on a GPU (make_revision_data.py) and CPU runs load them. CPU training on GPU-made data reproduces
# the published losses to ~1e-6 (checked 25 Nov 2026).
def save_data_file(path, equilibrium_state, profiles, training_data, annual_totals, obs_noise):
    payload = {"equilibrium_state": equilibrium_state.cpu(), "profiles": profiles,
               "training_data": [[t.cpu() for t in site] for site in training_data],
               "annual_totals": [float(a) for a in annual_totals], "noise_level": float(obs_noise),
               "generated_on": str(equilibrium_state.device), "torch": torch.__version__}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_data_file(path, device, annual_totals, obs_noise):
    d = torch.load(path, map_location="cpu", weights_only=False)
    if d["annual_totals"] != [float(a) for a in annual_totals] or d["noise_level"] != float(obs_noise):
        raise ValueError(f"{path} holds annual totals {d['annual_totals']} and noise {d['noise_level']}, "
                         f"not {list(annual_totals)} and {obs_noise}")
    if not d["generated_on"].startswith("cuda"):
        raise ValueError(f"{path} was generated on {d['generated_on']}, not on a GPU")
    print(f"Loaded training data from {path} (generated on {d['generated_on']}, torch {d['torch']})", flush=True)
    return (d["equilibrium_state"].to(device), d["profiles"],
            [[t.to(device) for t in site] for site in d["training_data"]])


def pick_device(name, gpu, threads):
    """name: 'auto' (GPU if available), 'cuda' or 'cpu'. On the CPU, use `threads` threads
    (1 is fastest per core for this model: the grid is small and time goes to per-operation overhead)."""
    if name in ("auto", "cuda"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if name == "cuda":
            raise RuntimeError("--device cuda requested but no GPU is available")
    torch.set_num_threads(threads)
    return torch.device("cpu")


def get_data(args, device, annual_totals, obs_noise, make):
    """Load --data_file if given; otherwise generate, which is only allowed on a GPU."""
    if args.data_file:
        return load_data_file(args.data_file, device, annual_totals, obs_noise)
    if device.type != "cuda":
        raise RuntimeError("On a CPU, pass --data_file (made with make_revision_data.py on a GPU): "
                           "data generated on a CPU differ from the published synthetic data")
    print("Generating training data...", flush=True)
    return make()


def write_npz_once(path, **arrays):
    """Write arrays to path unless it already exists. Many array tasks start at the same moment and
    write the same file, so each uses its own temporary name (pid) and an atomic rename: no task can
    remove another's temporary file, and no reader sees a half-written file. If the rename fails
    because another task is writing the same file at that moment (Windows refuses that, Linux allows
    it), the file it writes has the same content, so the task carries on. (The first version used one
    shared temporary name, and tasks that lost the race crashed at start-up; cluster job 44430945.)"""
    if os.path.exists(path):
        return
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(tmp, **arrays)
    try:
        if not os.path.exists(path):
            os.replace(tmp, path)
    except OSError:
        if not os.path.exists(path):
            raise
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_json_atomic(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(path + ".tmp", path)


def check_equivalence(device, epochs=3):
    """sigma = 0 must reproduce train_model_adam exactly."""
    eq, profiles, data = make_data(device, NOISE_LEVEL)
    forcing = perturbed_forcing(profiles, 0.0, YEARS, seed=0)
    assert np.array_equal(forcing, np.broadcast_to(np.asarray(profiles)[:, None, :], forcing.shape))
    ref, _, _, _ = train_model_adam(data, eq, profiles, num_epochs=epochs, learning_rate=LEARNING_RATE,
                                    device=device, seed=42, save_interval=10, steps_per_week=1)
    new, _, _, _ = train_model_adam_forcing(data, eq, forcing.tolist(), epochs, LEARNING_RATE, device, seed=42)
    print("train_model_adam        :", ref)
    print("train_model_adam_forcing:", new)
    print("sigma=0:", "IDENTICAL" if ref == new else f"DIFFERENT, max |diff| {max(abs(a - b) for a, b in zip(ref, new)):.3g}")

    # resume: 6 epochs straight vs. killed after 3 and resumed from the checkpoint
    import tempfile
    noisy = perturbed_forcing(profiles, 0.5, YEARS, seed=0).tolist()
    straight, m1, _, h1 = train_model_adam_forcing(data, eq, noisy, 6, LEARNING_RATE, device, seed=42)
    with tempfile.TemporaryDirectory() as tmp:
        ck = os.path.join(tmp, "run.pt")
        assert train_model_adam_forcing(data, eq, noisy, 6, LEARNING_RATE, device, seed=42,
                                        ckpt_path=ck, ckpt_every=3, _stop_after=3) is None
        resumed, m2, _, h2 = train_model_adam_forcing(data, eq, noisy, 6, LEARNING_RATE, device, seed=42,
                                                      ckpt_path=ck, ckpt_every=3)
    same_params = all(torch.equal(a, b) for a, b in zip(m1.parameters(), m2.parameters()))
    print("straight:", straight)
    print("resumed :", resumed)
    print("resume:", "IDENTICAL" if straight == resumed and same_params and h1 == h2 else "DIFFERENT")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--sigma", type=float, default=0.5, help="sd of log rainfall error per week")
    ap.add_argument("--obs_noise", type=float, default=NOISE_LEVEL)
    ap.add_argument("--forcing_seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=9)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads per run (1 is fastest per core)")
    ap.add_argument("--data_file", default=None, help="training data made by make_revision_data.py "
                                                       "(required on a CPU)")
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="only for smoke tests")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--check", action="store_true", help="sigma = 0 equivalence test and exit")
    args = ap.parse_args()

    device = pick_device(args.device, args.gpu, args.threads)
    print(f"Using device: {device}" + (f" ({torch.get_num_threads()} threads)" if device.type == "cpu" else ""),
          flush=True)
    if args.check:
        check_equivalence(device)
        return

    out = args.output_dir or os.path.join(
        "results", f"synthetic_invPDE_4site_rainnoise{args.sigma:g}"
        + ("" if args.obs_noise == NOISE_LEVEL else f"_obs{args.obs_noise:g}")
        + ("" if args.forcing_seed == 0 else f"_fseed{args.forcing_seed}"))
    for sub in ("models", "results", "checkpoints"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    equilibrium_state, profiles, training_data = get_data(
        args, device, ANNUAL_TOTALS, args.obs_noise, lambda: make_data(device, args.obs_noise))
    forcing = perturbed_forcing(profiles, args.sigma, YEARS, args.forcing_seed)   # numpy: same on CPU and GPU
    clean_annual = np.asarray(profiles).sum(axis=1) * 7.0
    annual_ratio = forcing.sum(axis=2) * 7.0 / clean_annual[:, None]      # (sites, years)
    # many tasks share this folder; the content is identical for all of them
    write_npz_once(os.path.join(out, "forcing.npz"), forcing=forcing, clean=np.asarray(profiles),
                   annual_ratio=annual_ratio)
    print(f"sigma {args.sigma}: annual totals / truth, per site-year: "
          f"mean {annual_ratio.mean():.3f}, min {annual_ratio.min():.3f}, max {annual_ratio.max():.3f}", flush=True)

    summary = []
    for run_id in range(args.start, args.end + 1):
        print(f"\n{'=' * 60}\n Starting run ID {run_id}\n{'=' * 60}", flush=True)
        run_seed = 42 + run_id
        t0 = time.time()
        loss_history, model, initial_params, parameter_history = train_model_adam_forcing(
            training_data, equilibrium_state, forcing.tolist(), args.epochs, LEARNING_RATE, device, run_seed,
            ckpt_path=os.path.join(out, "checkpoints", f"run_{run_id:02d}.pt"))
        elapsed = time.time() - t0
        final_loss = loss_history[-1] if loss_history else float("nan")

        torch.save(model.state_dict(), os.path.join(out, "models", f"invPDE_run_{run_id:02d}.pt"))
        result = {"run_id": run_id, "seed": run_seed, "initial_params": initial_params,
                  "parameter_history": parameter_history, "loss_history": loss_history,
                  "num_epochs": len(loss_history), "final_loss": final_loss, "elapsed_seconds": elapsed,
                  "sigma": args.sigma, "obs_noise": args.obs_noise, "forcing_seed": args.forcing_seed,
                  "device": str(device), "data_file": args.data_file}
        path = os.path.join(out, "results", f"result_{run_id:02d}.json")
        write_json_atomic(path, result)
        print(f"  Saved -> {path}", flush=True)
        summary.append({k: result[k] for k in ("run_id", "seed", "num_epochs", "final_loss", "elapsed_seconds")})

    write_json_atomic(os.path.join(out, f"summary_{args.start:02d}-{args.end:02d}.json"), summary)
    losses = [s["final_loss"] for s in summary if not math.isnan(s["final_loss"])]
    print(f"\n{len(summary)} runs done; final loss mean {np.mean(losses):.6f}" if losses else "no finite losses",
          flush=True)


if __name__ == "__main__":
    main()
