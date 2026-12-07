# -*- coding: utf-8 -*-
# Paper: NDVI-to-biomass multiplier runs (Figures 8 and 9)
"""
Fit the inverse PDE to the four training sites with a different
NDVI-to-biomass multiplier (Supplementary Section 6.2, Figs. 8 and 9).

Every multiplier starts from the same initial parameters (seed 7, found with
find_stable_seed.py) and is trained for 7500 epochs with learning rate 0.2, as
in realdata_train_invPDE.py. Steps per week follow the original runs
(STEPS_PER_WEEK below).

Usage (from the repository root, one multiplier per call):
    python -m real_data.realdata_train_multiplier --multiplier 750

Writes results/real_data/models_multiplier_check/models/model_<mult>_00.pth and
.../parameters/model_<mult>_00_params.pkl, which multiplier_check_analysis.py reads.
"""

import argparse
import math
import os
import pickle

import torch

from real_data.realdata_train_invPDE import RealDataLoader, train_model_real_data

DATA_DIR       = r"./data"
SAVE_DIR       = r"./results/real_data/models_multiplier_check"
SELECTED_SITES = ['b', 'i', 'c', 'e']
SEED           = 7
NUM_EPOCHS     = 7500
LEARNING_RATE  = 0.2

# Integration sub-steps per week used in the original runs. 750, 1500 and 3000
# are taken from their cluster logs, 1000 from its data_info.json. The value for
# 2250 was not recorded; it was run together with 1000 and is assumed to match.
STEPS_PER_WEEK = {750: 4, 1000: 5, 1500: 4, 2250: 5, 3000: 4}


def main():
    parser = argparse.ArgumentParser(description="Train with one NDVI-to-biomass multiplier")
    parser.add_argument("--multiplier", type=int, required=True, choices=sorted(STEPS_PER_WEEK))
    args = parser.parse_args()
    mult = args.multiplier
    steps_per_week = STEPS_PER_WEEK[mult]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Multiplier {mult}, seed {SEED}, {steps_per_week} steps per week, "
          f"{NUM_EPOCHS} epochs, lr {LEARNING_RATE}", flush=True)

    os.makedirs(os.path.join(SAVE_DIR, "models"), exist_ok=True)
    os.makedirs(os.path.join(SAVE_DIR, "parameters"), exist_ok=True)

    loader = RealDataLoader(DATA_DIR, selected_sites=SELECTED_SITES,
                            device=device, use_weekly_precip=True)
    training_data = loader.get_training_data(ndvi_to_biomass_multiplier=mult)

    loss_history, model, _, parameter_history = train_model_real_data(
        training_data=training_data,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        device=device,
        seed=SEED,
        save_interval=10,
        steps_per_week=steps_per_week,
        use_delta_loss=True,
    )

    if len(loss_history) < NUM_EPOCHS or math.isnan(loss_history[-1]):
        raise RuntimeError(f"Training stopped at epoch {len(loss_history)} "
                           f"(last loss {loss_history[-1]}); nothing saved.")

    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "models", f"model_{mult}_00.pth"))
    with open(os.path.join(SAVE_DIR, "parameters", f"model_{mult}_00_params.pkl"), "wb") as f:
        pickle.dump(parameter_history, f)
    print(f"Final loss {loss_history[-1]:.6f}; saved to {SAVE_DIR}", flush=True)


if __name__ == "__main__":
    main()
