# -*- coding: utf-8 -*-
# Paper: synthetic training data files in results/synthetic_data/ (needs a GPU)
"""
Write the synthetic training data of the four-site experiments to files, generated on a GPU exactly as for
the reported synthetic runs, so that the training runs can then be spread over CPU cores.

Why a GPU: the synthetic truth (random initial state, observation noise) is drawn with
torch.rand/randn on the device, and the CPU and CUDA generators give different numbers for the
same seed. Data generated on a CPU would be a different synthetic world from the reported one.
CPU training on these GPU-made files reproduces the reported losses to ~1e-6.

Writes (2.7 MB each):
    results/synthetic_data/data_4site.pt           four sites, rainfall 16.5..24.5 (reported data;
                                                  input of the four-site and rainfall-bias runs)
    results/synthetic_data/data_4site_samerain.pt  four sites, all at 16.5 (data-volume control)

Usage:  python -m synthetic.make_synthetic_data            (needs a CUDA GPU; takes seconds)
"""
import os

import torch

import synthetic.train_invPDE_synthetic_4site as rn
import synthetic.train_invPDE_synthetic_4site_samerain as sr

OUT_DIR = os.path.join("results", "synthetic_data")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("make_synthetic_data.py must run on a GPU (see the docstring)")
    device = torch.device("cuda")

    eq, profiles, data = rn.make_data(device, rn.NOISE_LEVEL)
    path = os.path.join(OUT_DIR, "data_4site.pt")
    rn.save_data_file(path, eq, profiles, data, rn.ANNUAL_TOTALS, rn.NOISE_LEVEL)
    print(f"wrote {path}")

    eq, profiles, data = sr.make_data(device)
    path = os.path.join(OUT_DIR, "data_4site_samerain.pt")
    rn.save_data_file(path, eq, profiles, data, sr.ANNUAL_TOTALS, sr.NOISE_LEVEL)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
