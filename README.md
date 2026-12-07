# Inverse PDE modelling of dryland vegetation patterns

Code and data for

> van der Zee, J., Marcos, D., and Siero, E. *Leveraging scientific machine learning to infer
> ecohydrological dynamics from remote sensing time series: towards quantitative prediction of
> dryland vegetation Turing patterns.* Submitted to *Ecological Informatics* (revised version).

A vegetation model (surface water, soil water, biomass; Eq. 2.1) is written as a PyTorch
module, and its nine coefficients are learned by gradient descent from yearly biomass maps.
The repository covers the synthetic experiment (parameter recovery, comparison with a
recurrent convolutional network, RCNN) and the real-data experiment (Landsat 8 NDVI and ERA5
rainfall for eight West Sahel sites).

## Layout

| folder | contents |
|:--|:--|
| `synthetic/` | Synthetic experiment: training, analysis and figures |
| `real_data/` | Real-data experiment: training, testing, analysis and figures |
| `long_term/` | 1000-year simulations with the learned models (Fig. 7b) |
| `tools/` | Runtime measurement (Table 4) and the ERA5 download |
| `data/` | NDVI GeoTIFFs and ERA5 precipitation per site (`subsite_<x>/`) |
| `results/` | Outputs; the results of all reported runs are included |

Run scripts as modules from the repository root, for example

```
python -m synthetic.compare_1site_vs_4site_relerr
```

Each script's header says what it reads and writes.

## Reproducing the paper

Training takes hours per run, so the trained results are included. The scripts in the
following table rebuild the figures and tables from those results in seconds to minutes.

| output | module |
|:--|:--|
| Fig. 3 | `synthetic.compare_1site_control_4site_params` |
| Table 2 | `synthetic.compare_1site_vs_4site_relerr` |
| Fig. 4 | `synthetic.compare_invPDE_synthetic_params` |
| Fig. 5 | `synthetic.rcnn_extrapolation_test` |
| Fig. 6, Tables 3 and 5 | `real_data.realdata_test_invPDE`, then `real_data.compare_invPDE_realdata_params_with_composite` |
| Fig. 7b | `long_term.bifurcation_parallel` (hours), then `long_term.plot_bifurcation` |
| Figs. 8 and 9 | `real_data.multiplier_check_analysis` |
| Fig. 10 | `real_data.plot_site_map` |
| Table 4 | `tools.measure_runtime` |
| Table 6, Fig. 11 | `synthetic.analyse_revision_experiments`, `synthetic.plot_constant_rainfall_bias` |

To retrain, run the training modules with `--start` and `--end` (run IDs, inclusive; the seed
depends only on the run ID). The modules are:

- **Synthetic:** `synthetic.train_invPDE_synthetic_batch_1site` (1 site), `synthetic.train_invPDE_synthetic_batch` (4 sites),
  `synthetic.train_invPDE_synthetic_4site_samerain` (data-volume control),
  `synthetic.train_invPDE_synthetic_4site_rainbias` (rainfall bias) and `synthetic.train_rcnn_batch` (RCNN).
- **Real data:** `real_data.realdata_train_invPDE`, plus `real_data.realdata_train_multiplier` for the NDVI-to-biomass multiplier runs.

## Notes

- **Learning-rate decay.** All synthetic runs use a decay of 0.999 per iteration, as set in the
  scripts. The submitted manuscript stated 0.9999.
- **Synthetic data must be generated on a GPU.**
  - The reported four-site runs, the control and the rainfall-bias runs were trained on CPU
    cores from data files made on a GPU by `synthetic.make_revision_data`. The files are
    included in `results/revision_data/`.
  - Data generated on a CPU are a different data set, because CPU and CUDA random numbers
    differ for the same seed. Training on a CPU from the GPU-made files matches GPU training
    to about 10⁻⁶ in the loss.
- **Time step.** Real-data training uses 3 integration sub-steps per week. Testing and the
  1000-year simulations use 4, which is converged (`long_term.check_timestep_convergence`).
- **Real-data units.** The real-data parameters are in model grid units (30 m pixels, years).
  Multiply `d1`–`d3`, `r1` and `r2` by 900 to obtain the units of Table 5.
- **Reproducibility.** Training results are not bit-for-bit reproducible across hardware and
  library versions.

## Requirements

- **Packages:** PyTorch, `numpy`, `pandas`, `matplotlib`, `rasterio`, `scikit-learn`, `tqdm` and `Pillow`.
- **For two scripts only:** the site map also needs `contextily` and `pyproj`, and the ERA5 download needs `earthengine-api`.
- **Checked with:** Python 3.14.3, torch 2.10.0, numpy 2.4.2, pandas 3.0.1, matplotlib 3.10.8, rasterio 1.5.0,
  scikit-learn 1.8.0, tqdm 4.67.3 and Pillow 12.1.1.

## Data sources

- **Landsat 8.** NDVI derived from Landsat 8 Collection 2 Level-2 surface reflectance. The
  scenes (December, cloud- and dust-free) were selected by hand. Landsat Collection 2 Level-2
  image courtesy of the U.S. Geological Survey.
- **ERA5.** Precipitation derived from ERA5 hourly `total_precipitation` (Hersbach et al., 2020;
  Earth Engine collection `ECMWF/ERA5/HOURLY`). Generated using Copernicus Climate Change
  Service information 2026. Neither the European Commission nor ECMWF is responsible for any
  use that may be made of the Copernicus information or data it contains.

Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal
Meteorological Society* 146(730): 1999–2049. https://doi.org/10.1002/qj.3803

## License

The code is released under the MIT license, see [`LICENSE`](LICENSE). The data in `data/`
remain subject to the terms of their sources.
