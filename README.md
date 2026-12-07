# Inverse PDE modelling of dryland vegetation patterns

Code and data for the manuscript

> van der Zee, J., Marcos, D., and Siero, E. *Leveraging scientific machine learning to infer
> ecohydrological dynamics from remote sensing time series: towards quantitative prediction of
> dryland vegetation Turing patterns.* Submitted to *Ecological Informatics* (revised version).

The vegetation model (surface water `H`, soil water `W`, biomass `B`; Eq. 2.1 of the
manuscript) is written as a PyTorch module with an explicit finite-difference time
integrator. Its nine coefficients are learned by gradient descent on the year-to-year
change in biomass (Eq. 2.2). The repository contains the synthetic experiment
(1-site vs 4-site parameter recovery, a data-volume control and a rainfall-bias test,
and the comparison with a recurrent convolutional network, RCNN) and the real-data
experiment (Landsat 8 NDVI and ERA5 precipitation for eight sites in the West Sahel).

## Layout

All scripts live in the repository root and are run from there. They read inputs from
`data/` and write everything to `results/`, which is created on first use. Each training
script takes `--start` and `--end` (run IDs, inclusive), so the runs can be split across
GPUs or jobs; the seed of a run depends only on its ID, and run *k* starts from the same
initial parameters in every synthetic condition.

| path | contents |
|:--|:--|
| `data/subsite_<x>/subsite_<x>_ndvi/` | December Landsat 8 surface reflectance, 2013–2022, one GeoTIFF per year (band 1 red, band 2 NIR) |
| `data/subsite_<x>/subsite_<x>_precip/` | ERA5 precipitation: annual totals (`*_precip.csv`) and weekly mean rates in mm/day (`*_weekly_precip.csv`) |
| `data/subsite_<x>/aoi`, `aoi.txt` | Site bounding box (lon/lat corner coordinates) |
| `results/` | Outputs of the scripts; the learned parameters and training histories of all reported runs are included (see "Included results") |

Site roles (Section 2.3.2):

| role | subsites |
|:--|:--|
| Training | `b`, `i`, `c`, `e` |
| Test (model selection) | `f`, `k`, `j` |
| Validation (initial condition for long-term simulations) | `a` |

## Scripts, by figure and table

### Synthetic experiment (Sections 2.2, 3.1; Supplementary Section 6.3)

| step | script | produces |
|:--|:--|:--|
| 1 | `train_invPDE_synthetic_batch_1site.py --start 0 --end 29` | 30 inverse-PDE runs on one site → `results/synthetic_invPDE_1site/` |
| 2 | `train_invPDE_synthetic_batch.py --start 0 --end 29` | 30 inverse-PDE runs on four sites → `results/synthetic_invPDE_4site/` (see "Synthetic runs: settings and hardware") |
| 3 | `train_rcnn_batch.py --start 0 --end 29` | 30 RCNN runs on four sites → `results/synthetic_rcnn_4site_retrain/` |
| 4 | `make_revision_data.py` | Training data of steps 2, 5 and 6 as files (`results/revision_data/`; needs a CUDA GPU) |
| 5 | `train_invPDE_synthetic_4site_samerain.py --start 0 --end 29 --data_file results/revision_data/data_4site_samerain.pt` | Data-volume control: four sites that all receive the one-site rainfall → `results/synthetic_invPDE_4site_samerain/` |
| 6 | `train_invPDE_synthetic_4site_rainbias.py --mode constant --alpha <0.8\|1.25> --start 0 --end 9 --data_file results/revision_data/data_4site.pt --output_dir results/synthetic_invPDE_4site_rainbias_const<alpha>` | Four sites trained on rainfall multiplied by a constant factor |
| 7 | `compare_1site_control_4site_params.py` | **Fig. 3** (final parameters: 1 site, control, 4 sites) |
| 8 | `compare_1site_vs_4site_relerr.py` | **Table 2** (relative errors, `results/param_comparison_1site_vs_4site/relerr_summary.csv`) |
| 9 | `compare_invPDE_synthetic_params.py` | **Fig. 4** (parameter trajectories, 4 sites) |
| 10 | `rcnn_extrapolation_test.py` | **Fig. 5** (100-year extrapolation, inverse PDE vs RCNN; `final_year_snapshots.png`) |
| 11 | `analyse_revision_experiments.py` | **Table 6** and the numbers of Supplementary Section 6.3 (`results/revision_experiments/relerr_by_condition.csv`) |
| 12 | `plot_constant_rainfall_bias.py` | **Fig. 11** (final parameters under a constant rainfall bias) |

Steps 7–12 read the included results and run in seconds to minutes; steps 1–6 retrain.

### Real satellite data (Sections 2.3, 3.2)

| step | script | produces |
|:--|:--|:--|
| 1 | `realdata_train_invPDE.py --start 0 --end 99` | 100 inverse-PDE runs on the four training sites → `results/real_data/models/` |
| 2 | `realdata_parameter_analysis.py` | Final parameter values of all runs (`results/parameter_history_analysis/four_site_final_parameter_values.csv`), used by the steps below |
| 3 | `realdata_test_invPDE.py` | Test MSE per model on the held-out sites, at 4 sub-steps per week (`results/real_data/test_results/test_metrics.csv`) |
| 4 | `compare_invPDE_realdata_params_with_composite.py` | **Fig. 6** (parameter trajectories), **Table 3** (mean and CV, incl. rain use efficiency), **Table 5** (all successful runs with test MSE) |
| 5 | `bifurcation_parallel.py` | Equilibrium biomass vs annual precipitation for every model, 1000-year runs from subsite `a` (`results/real_data/bifurcation/bifurcation_data.csv`) |
| 6 | `plot_bifurcation.py` | **Fig. 7b** (from the saved sweep) |
| 7 | `check_timestep_convergence.py` | 1000-year biomass vs integration sub-steps per week (see "Time step of the real-data model") |

### Supplementary material

| script | produces |
|:--|:--|
| `find_stable_seed.py` | Seed used for the NDVI-to-biomass multiplier runs (Section 6.2) |
| `realdata_train_multiplier.py --multiplier <750\|1000\|1500\|2250\|3000>` | One real-data run per multiplier, all from seed 7 → `results/real_data/models_multiplier_check/`. Sub-steps per week follow the original runs (4 for 750, 1500 and 3000; 5 for 1000); the value for 2250 was not recorded and is set to 5 |
| `multiplier_check_analysis.py` | **Figs. 8 and 9** (rain use efficiency and parameter trajectories for multipliers 750–3000) |
| `plot_site_map.py` | **Fig. 10** (site map) |
| `measure_runtime.py` | **Table 4**, estimated runtime and peak GPU memory per experiment (20 timed iterations, extrapolated). The measured runtimes in Table 4 are the `elapsed_seconds` of the included synthetic result files (median and range over 30 runs) |
| `analyse_revision_experiments.py`, `plot_constant_rainfall_bias.py` | **Table 6**, **Fig. 11** (see the synthetic experiment, steps 11–12) |

### Data preparation

| script | purpose |
|:--|:--|
| `download_missing_weekly_precip.py` | Weekly ERA5 precipitation from hourly `total_precipitation` via Google Earth Engine (`--project <Earth Engine project>`), as described in Section 2.3.2 |

The NDVI GeoTIFFs were exported from Landsat 8 Collection 2 Level-2 scenes selected by
visual inspection (December, cloud- and dust-free, closest to mid-December); this
selection was done by hand and has no script.

## Included results

Training takes hours per run (Table 4), so the outputs needed for the figures and tables
are included. The training histories hold the parameters every 10th epoch and the loss
of every epoch; checkpoints are not included.

| path | contents |
|:--|:--|
| `results/synthetic_invPDE_1site/` | 30 one-site runs: `results/result_<id>.json` (parameter and loss history, final parameters, run time), final model weights in `models/`, `summary_*.json` |
| `results/synthetic_invPDE_4site/` | 30 four-site runs, same format |
| `results/synthetic_invPDE_4site_samerain/` | 30 runs of the data-volume control, same format |
| `results/synthetic_invPDE_4site_rainbias_const0.8/`, `..._const1.25/` | 10 runs per rainfall factor, same format, plus the forcing used (`forcing.npz`) |
| `results/synthetic_rcnn_4site_retrain/` | 30 RCNN runs: weights `run_<id>.pt` and `summary_00-29.json` (used by step 10 to pick the best run) |
| `results/revision_data/` | Synthetic training data of the four-site experiment and the control (step 4) |
| `results/real_data/models/parameters/model_<id>_params.pkl` | Parameter history (every 10th epoch) of the 75 real-data runs that saved one |
| `results/parameter_history_analysis/four_site_final_parameter_values.csv` | Final parameter values of 47 real-data runs; read by the real-data steps 3, 5, 6 and 7 |

The real-data scripts select the 32 runs reported in Tables 3 and 5 themselves: they drop
runs whose history is shorter than 90 % of the longest (stopped early) or that end with
any parameter ≤ 10⁻⁴ (`bifurcation_parallel.py`, `plot_bifurcation.py`). The values are in
grid units of the model (30 m pixels, years); multiply the diffusion coefficients `d1`–`d3`
and the rates `r1`, `r2` by 900 to obtain the units of Table 5. The trained real-data
model weights (`.pth`) are not included; the scripts above do not need them.

## Synthetic runs: settings and hardware

All synthetic inverse-PDE runs reported in the manuscript use Adam (learning rate 0.1,
betas 0.9 and 0.95) with a learning-rate decay of 0.999 per iteration, 7500 iterations,
as set in the training scripts. The submitted version of the manuscript stated 0.9999;
the one-site runs had in fact used 0.999, and the four-site runs were retrained with 0.999
for the revision, so that all synthetic conditions share one setting.

The one-site and RCNN runs were trained on a GPU with the scripts of steps 1 and 3. The
four-site runs, the control and the rainfall-bias runs were trained on single CPU cores
from the data files of step 4 (`--device cpu --data_file ...`). Those files must be made on
a GPU: the random initial state and observation noise are drawn on the device, and the CPU
and CUDA random number generators give different numbers for the same seed, so data
generated on a CPU are a different synthetic data set. Training on a CPU from the
GPU-made files reproduces GPU training to about 10⁻⁶ in the loss. The included four-site
runs were made with `train_invPDE_synthetic_4site_rainnoise.py --sigma 0 --device cpu
--data_file results/revision_data/data_4site.pt`; with `--sigma 0` this script trains on
the true rainfall and its training loop is identical to that of step 2 (the forcing-error
option `--sigma > 0` is not used in the manuscript). Step 2 on a GPU gives the same runs up
to floating-point differences between hardware.

## Time step of the real-data model

Training (`realdata_train_invPDE.py`) uses 3 integration sub-steps per week. The learned
models are evaluated with a finer step of 4 sub-steps per week: test scoring
(`realdata_test_invPDE.py`) and the 1000-year simulations (`bifurcation_parallel.py`,
`plot_bifurcation.py`).

- Between 4 and 5 sub-steps the test MSE of every reported model changes by less than 0.1
  and the ranking is unchanged; at 3 the MSE differs by up to 13 and the ranking changes.
- For the two models checked with `check_timestep_convergence.py` (1000 years at 318 mm),
  4, 6, 8 and 16 sub-steps agree to within 0.5%, while 3 gives 8% and 27% less biomass.

The explicit scheme is only conditionally stable: with 2 sub-steps per week the 1000-year
simulations diverge.

## Requirements

Python with PyTorch, `numpy`, `pandas`, `matplotlib`, `rasterio`, `scikit-learn`,
`tqdm` and `Pillow`. `plot_site_map.py` also needs `contextily` and `pyproj`;
`download_missing_weekly_precip.py` needs `earthengine-api`.

The release was checked with Python 3.14.3, torch 2.10.0, numpy 2.4.2, pandas 3.0.1,
matplotlib 3.10.8, rasterio 1.5.0, scikit-learn 1.8.0, tqdm 4.67.3 and Pillow 12.1.1. The
package versions of the cluster environment in which the published runs were trained
were not recorded. Training results are not bit-for-bit reproducible across hardware and
library versions.

Run time per training run (Table 4): measured median 1.3 h (synthetic, 1 site), 3.1 h
(synthetic, 4 sites) and 0.4 h (RCNN) on the cluster GPUs; extrapolated about 25 h on an
NVIDIA A100 for a real-data run. The synthetic model (128 × 128 grid) runs about as fast on
one CPU core as on a GPU.

## Data sources

- **Landsat 8.** The NDVI GeoTIFFs in `data/` are derived from Landsat 8 Collection 2
  Level-2 surface reflectance. Landsat Collection 2 Level-2 image courtesy of the U.S.
  Geological Survey.
- **ERA5.** The precipitation files in `data/` are derived from ERA5 hourly
  `total_precipitation` (Hersbach et al., 2020; Earth Engine collection `ECMWF/ERA5/HOURLY`).
  Generated using Copernicus Climate Change Service information 2026. Neither the European
  Commission nor ECMWF is responsible for any use that may be made of the Copernicus
  information or data it contains.

Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal
Meteorological Society* 146(730): 1999–2049. https://doi.org/10.1002/qj.3803

## License

The code is released under the MIT license, see [`LICENSE`](LICENSE). The data in `data/`
remain subject to the terms of their sources (see "Data sources").
