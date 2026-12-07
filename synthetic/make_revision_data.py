# -*- coding: utf-8 -*-
# Paper: synthetic training data files in results/revision_data/ (needs a GPU)
"""
Write the training data of the revision experiments to files, generated on a GPU exactly as for
the published synthetic runs, so that the training runs can then be spread over CPU cores.

Why a GPU: the synthetic truth (random initial state, observation noise) is drawn with
torch.rand/randn on the device, and the CPU and CUDA generators give different numbers for the
same seed. Data generated on a CPU would be a different synthetic world from the published one.
CPU training on these GPU-made files reproduces the published losses to ~1e-6.

Writes (2.7 MB each):
    results/revision_data/data_4site.pt           four sites, rainfall 16.5..24.5 (published data;
                                                  input of the rainfall-error experiment)
    results/revision_data/data_4site_samerain.pt  four sites, all at 16.5 (4.3 control)

Usage:  python -m synthetic.make_revision_data            (needs a CUDA GPU; takes seconds)
"""
import os

import torch

import synthetic.train_invPDE_synthetic_4site_rainnoise as rn
import synthetic.train_invPDE_synthetic_4site_samerain as sr

OUT_DIR = os.path.join("results", "revision_data")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("make_revision_data.py must run on a GPU (see the docstring)")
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
