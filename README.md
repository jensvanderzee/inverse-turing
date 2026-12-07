# Inverse PDE modelling of dryland vegetation patterns

Code and data for van der Zee, J., Marcos, D., and Siero, E. *Leveraging scientific machine
learning to infer ecohydrological dynamics from remote sensing time series: towards
quantitative prediction of dryland vegetation Turing patterns.* Submitted to *Ecological
Informatics*.

## How to run

The scripts are grouped in `synthetic/`, `real_data/`, `long_term/` (1000-year simulations)
and `tools/`. Run them as modules from the repository root, for example

```
python -m synthetic.compare_1site_vs_4site_relerr
```

Inputs are read from `data/` and outputs are written to `results/`. The results of all
reported training runs are included, so the figures and tables can be rebuilt without
retraining:

| output | module |
|:--|:--|
| Figs. 3, 4, 5, 11; Tables 2, 6 | `synthetic.compare_1site_control_4site_params`, `synthetic.compare_invPDE_synthetic_params`, `synthetic.rcnn_extrapolation_test`, `synthetic.plot_constant_rainfall_bias`; `synthetic.compare_1site_vs_4site_relerr`, `synthetic.analyse_revision_experiments` |
| Fig. 6; Tables 3, 5 | `real_data.realdata_test_invPDE`, then `real_data.compare_invPDE_realdata_params_with_composite` |
| Fig. 7b | `long_term.bifurcation_parallel` (hours), then `long_term.plot_bifurcation` |
| Figs. 8, 9, 10; Table 4 | `real_data.multiplier_check_analysis`, `real_data.plot_site_map`; `tools.measure_runtime` |

The training scripts (names containing `train`) take `--start` and `--end` (run IDs), except
`real_data.realdata_train_multiplier`, which takes `--multiplier`. Synthetic training
data must be generated on a GPU: `synthetic.make_revision_data` writes the data files, which
are included in `results/revision_data/`.

## Requirements

Python with PyTorch, `numpy`, `pandas`, `matplotlib`, `rasterio`, `scikit-learn`, `tqdm` and
`Pillow`. Two scripts need extra packages: the site map needs `contextily` and `pyproj`, and
the ERA5 download needs `earthengine-api`.

Tested with Python 3.14.3, torch 2.10.0, numpy 2.4.2, pandas 3.0.1, matplotlib 3.10.8,
rasterio 1.5.0, scikit-learn 1.8.0, tqdm 4.67.3 and Pillow 12.1.1.

## Data sources

- **Landsat 8.** NDVI derived from Landsat 8 Collection 2 Level-2 surface reflectance.
  Landsat Collection 2 Level-2 image courtesy of the U.S. Geological Survey.
- **ERA5.** Precipitation derived from ERA5 hourly `total_precipitation` (Hersbach et al.,
  2020; Earth Engine collection `ECMWF/ERA5/HOURLY`). Generated using Copernicus Climate
  Change Service information 2026. Neither the European Commission nor ECMWF is responsible
  for any use that may be made of the Copernicus information or data it contains.

Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal
Meteorological Society* 146(730): 1999–2049. https://doi.org/10.1002/qj.3803

The code is released under the MIT license ([`LICENSE`](LICENSE)); the data remain subject
to the terms of their sources.
