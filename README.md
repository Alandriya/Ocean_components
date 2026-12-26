# Ocean_components

Python workflows for processing ERA5 reanalysis data, estimating stochastic-model coefficients, analysing stationary distributions and copulas, computing spatial eigenmodes, and forecasting ocean–atmosphere variables over the North Atlantic.

The main stochastic model is the Itô SDE

\[
 dX_t = a(t,X_t)\,dt + b(t,X_t)\,dW_t,
\]

where \(X_t\) represents one or more observed fields, \(a\) is the drift, \(b\) is the diffusion coefficient, and \(W_t\) is a Wiener process. The current workflows use daily ERA5-derived fields for sensible and latent heat fluxes, total heat flux (`Flux`), sea-surface temperature (`SST`), and surface pressure (`Pressure`). The nominal full-period dataset is 1979–2026; the final part of 2026 may be incomplete.

## 1. Repository layout

The Git repository contains source code and documentation. Large input arrays, intermediate products, model checkpoints, logs, and generated figures are stored separately under `DATA_ROOT` (see [Data and code locations](#2-data-and-code-locations)).

```text
Ocean_Components/
├── project_paths.py          # The single configuration point for the data directory
├── main.py                   # Numerical and data-processing task runner
├── main_plotter.py           # Plotting task runner
├── Coefficients/             # 1D/2D drift and diffusion estimation, bridges, BBT, C/F
├── Data_processing/          # ERA5/GRIB parsing, field I/O, collection, diagnostics
├── Eigenvalues/              # Spatial eigenvalue/eigenvector calculations
├── Functional/               # Stationary PDFs, hybrid tails, copulas, Fokker–Planck
├── Plotting/                 # Maps, coefficient plots, distributions, copulas, videos
├── Forecast_nn/              # Neural and generative forecasting models
├── Forecast_1d/              # Point-series extraction and 1D forecasting
├── Forecast_probs/           # Graph/probabilistic forecasting experiments
├── scripts/                  # Standalone audit and smoke-test utilities
├── tests/                    # Core regression and numerical tests
├── video examples/           # Selected example figures/videos
├── requirements.txt
├── README.md
└── README_RU.md
```

`Cluster/` is intentionally excluded by `.gitignore`. It is a local, cluster-specific directory for Slurm (`.sbatch`) and Docker launcher files. It is not part of a normal Git checkout: keep a separate copy of those launchers on the cluster and restore it after cloning or replacing the repository. The tracked `Forecast_1d/jobs/` directory is separate from this local-only `Cluster/` directory.

### Main code areas

| Directory / file | Purpose |
|---|---|
| `project_paths.py` | Defines the code root and the one active data root. |
| `main.py` | Selects and runs numerical tasks: coefficient estimation/assembly, diagnostics, SDE conditions, stationary distributions, copulas, eigenvalues, and ERA5 processing. |
| `main_plotter.py` | Selects plotting tasks: fields, eigenmodes, mean-year maps, coefficient frames/videos, stationary PDFs, copulas, Fokker–Planck comparisons, and stationary spatial diagnostics. |
| `Coefficients/` | 1D and 2D NP/SP estimators, parallel period calculations, cross-period bridges, collection, \(BB^T\), and derived \(C/F/FS\) fields. |
| `Data_processing/` | GRIB parsing, daily field loading/collection, mean-year calculations, SDE-condition preparation, and data diagnostics. |
| `Functional/` | Stationary-density calculations, empirical/hybrid tail treatment, copula calculations, and 2D Fokker–Planck workflows. |
| `Eigenvalues/` | Eigenvalue/eigenvector and spectral workflows. |
| `Plotting/` | Plotting functions and workflow orchestration. Figure output is routed to `DATA_ROOT/Plots/`. |
| `Forecast_nn/` | Spatial neural forecasting, SDE-informed models, and generative forecasting. See its [dedicated README](Forecast_nn/README.md) and [generative-model notes](Forecast_nn/GENERATIVE_README.md). |
| `Forecast_1d/` | Extraction and forecasting of 15 offshore point series. See [README_FORECASTING.md](Forecast_1d/README_FORECASTING.md). |
| `Forecast_probs/` | Earlier graph-based/probabilistic forecasting experiments. |

### Consolidated modules (Refactoring 2.0)

The existing directory layout and numerical workflows are retained. Related source modules now have one canonical implementation:

| Module | Responsibility |
|---|---|
| `Eigenvalues/eigenvalues.py` | Spectral estimation, period execution and chronological collection. |
| `Forecast_1d/models/baselines.py` | Persistence, mean and seasonal baselines. |
| `Forecast_1d/models/advanced.py` | N-BEATS, N-HiTS, PatchTST, DLinear and TiDE. |
| `Forecast_1d/audit.py` | Five independent forecast diagnostic commands. |
| `Forecast_nn/runtime.py` | Runtime setup, checkpoint loading and console logging. |
| `Forecast_probs/graph.py` | Legacy graph forecasting and its launcher. |
| `Functional/copula.py` | Copula estimation, diagnostics and joint quantile classes. |
| `Functional/stationary.py` | Stationary density estimation and spatial diagnostics. |
| `Plotting/component_plots.py` | Mixture maps, tracks and diagnostic plots. |
| `Plotting/stationary_plots.py` | Stationary distributions and spatial stationary plots. |
| `Plotting/hybrid_stationary_plots.py` | Hybrid densities and 2D Fokker–Planck marginal comparisons. |

See [REFACTORING_V2.md](REFACTORING_V2.md) for the migration map, removed paths and validation results. The Russian-language project guide is [README_RU.md](README_RU.md).

## 2. Data and code locations

**Keep the Git checkout and the data directory separate.** `project_paths.py` is the single source of truth for the data location. The code root is inferred automatically from the location of that file; it must not be set to the data directory.

Open `project_paths.py` and leave exactly one `DATA_ROOT` assignment active. The repository currently has the work-laptop path active:

```python
from pathlib import Path

# --- Choose ONE data directory and comment out the other two ---
DATA_ROOT = Path(r"D:/Nastya/Data/OceanFull/")       # Work laptop
# DATA_ROOT = Path("/home/aosipova/OceanFull/")      # Cluster
# DATA_ROOT = Path(r"C:/OceanFull/")                 # Second laptop
```

For the cluster, the intended layout is:

```text
/home/aosipova/
├── Ocean_Components/    # Git checkout: Python source and the local Cluster/ launchers
└── OceanFull/           # Data, coefficients, plots, checkpoints, and results
```

On the cluster, activate the second `DATA_ROOT` line and comment out the laptop paths. On either laptop, activate the corresponding Windows path. Do not put `OceanFull` inside the Git checkout and do not point `DATA_ROOT` at `Ocean_Components`.

`project_paths.py` exposes:

- `CODE_ROOT`: absolute path to the Git checkout;
- `DATA_ROOT`: absolute path to the selected data directory;
- `files_path_prefix`: the same data root as a string with a trailing separator, retained for older functions that concatenate paths.

Check the selected configuration from the repository root:

```bash
python -m project_paths
python -m project_paths --data-root
python -m project_paths --code-root
python -m project_paths --check
```

The `--check` option checks that the code checkout contains `Forecast_nn/` and that the configured data root and its `DATA/` directory exist. It does not validate every dataset or coefficient file; use `Forecast_nn.check_sources` for the forecasting inputs.

### Typical data-directory layout

The following is a guide to the principal data and output locations. Some optional folders are created only when their corresponding workflow is run.

```text
OceanFull/
├── DATA/
│   ├── Fluxes/
│   │   ├── sensible_1979-2026_grouped.npy
│   │   ├── latent_1979-2026_grouped.npy
│   │   └── Flux_1979-2026_grouped.npy
│   ├── SST/SST_1979-2026_grouped.npy
│   ├── Pressure/Pressure_1979-2026_grouped.npy
│   ├── GRIB/                  # Source GRIB files, when retained
│   └── mask                  # Binary ocean mask
├── Coefficients/              # Period and assembled coefficient arrays
├── Eigenvalues/               # Calculated spectral data
├── Functional/                # Stationary PDFs, copulas, FP data, diagnostics
├── Plots/                     # All generated figures and videos
└── Forecast/
    └── Results/               # Forecast checkpoints, predictions, and metrics
```

The suffix `1979-2026` identifies the nominal data period; it does **not** mean that the final observation is 2026-12-31. The actual final date is inferred from the array length. In particular, do not assume a complete 2026 calendar year when aligning observations, coefficients, or forecast splits.

### Coefficient storage and compatibility paths

The assembled full-period 2D coefficient arrays are stored under the period directory, for example:

```text
Coefficients/1979-2026/sensible_latent/
├── A_1979-2026_sp.npy
├── B_1979-2026_sp.npy
├── B_with_reg_1979-2026_sp.npy
├── A_1979-2026_np.npy
└── B_1979-2026_np.npy
```

One-dimensional arrays are stored under the corresponding period and variable, for example:

```text
Coefficients/1979-2026/1d_bins_144/sensible/Semiparametric/
├── A_<first>-<last>.npy
└── B_<first>-<last>.npy
```

Decadal coefficient estimates and their daily/collected inputs remain in their period-specific directories. The bridge workflow assembles the available periods and their boundary transitions into the full-period arrays.

**`Coefficients/continuous/` remains part of the data layout.** It contains manifests used by existing workflows, derived `C/F/FS` products, and backward-compatible paths for some assembled 2D `A/B` arrays. Depending on the filesystem, those legacy paths can be hard links, symbolic links, or physical copies of the canonical arrays under `Coefficients/1979-2026`. A physical-copy fallback can therefore consume additional disk space. The current storage behavior is intentionally unchanged; this note is informational only.

## 3. Installation

Clone the repository and work from its root directory (the directory containing `project_paths.py`):

```bash
git clone https://github.com/Alandriya/Ocean_components.git
cd Ocean_components
python -m venv .venv
```

Activate the environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the common dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Additional runtime requirements:

- `Forecast_nn/` and neural models in `Forecast_1d/` use PyTorch. Install a compatible build following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/); it is managed separately from the common `requirements.txt`. The neural training scripts use `torch.amp.GradScaler`.
- GRIB decoding uses `eccodes`; TIGGE download and conversion use `cdsapi` and `rasterio`. These Python packages are listed in `requirements.txt`; the platform must also provide compatible native ecCodes/GDAL libraries and a valid CDS/ECDS credential for downloads.
- The common list also includes packages used by legacy fits, interactive plots and video encoding. A compatible system FFmpeg executable can be used instead of the bundled encoder where supported. Use `python -m pip install pytest` for development tests. NumPy 2 or later is required by the use of `numpy.trapezoid`.

After selecting `DATA_ROOT`, run `python -m project_paths --check` before starting a long calculation.

## 4. Numerical workflows: `main.py`

`main.py` is the entry point for numerical calculations and data-processing tasks. Select one task by editing the `task` assignment in the corresponding parameter section. Task-specific settings are grouped nearby; common settings are collected near the bottom of the file.

```python
task = "bridge_coefficients"
```

The current task catalogue includes:

| Task | Purpose |
|---|---|
| `coefficients` | Estimate 1D and/or 2D daily NP/SP drift and diffusion coefficients. Parallel CPU workers and collection options are configured in the same section. |
| `bridge_coefficients` | Calculate missing transitions at period boundaries and assemble continuous 1D/2D coefficient arrays. |
| `bbt`, `validate_bbt` | Calculate and validate the diffusion covariance product \(BB^T\). |
| `derived_cf` | Calculate rolling derived `C`, `F`, and `FS` fields from continuous 2D coefficients. |
| `eigenvalues`, `collect_eigenvalues` | Calculate spectral modes and collect period results. |
| `sde_conditions` | Calculate SDE constants/conditions for selected variable pairs. |
| `mean_year` | Calculate annual mean fields. |
| `stationary` | Estimate one-dimensional stationary-distribution characteristics. |
| `copulas` | Estimate copula-related characteristics for selected variables. |
| `fokker_planck_2d_prepare`, `fokker_planck_2d_solve` | Prepare and solve the 2D stationary Fokker–Planck problem. |
| `stationary_spatial` | Prepare spatial stationary diagnostics, including model-based classes and observed-data summaries. |
| `copula_quintiles` | Estimate joint quantile-class probabilities from cached copula fits. |
| `components`, `trends` | Fit spatial mixture components and calculate long-term trends. |
| `fp2d_validate`, `fp_followup_validate` | Run validation workflows for the 2D Fokker–Planck solver and hybrid tails. |
| `extract_1d_features` | Extract point-based historical meteorological features. |
| `quantile_diagnostics`, `quantile_diagnostics_1d` | Run daily 2D or 1D quantile diagnostics. |
| `coefficient_validation` | Validate NP/SP moments and compare quantile resolutions and the scalar point baseline. |
| `quantile_hourly`, `quantile_hourly_resampling` | Analyse hourly GRIB data and the effect of temporal/spatial thinning. |
| `grib`, `grib-check` | Process GRIB input or compare old and new grouped arrays. |
| `collect` | Collect selected period variables into a single array. |
| `extract_1d_series` | Extract configured offshore point series and neighbourhood data. |

The current `main.py` selects `fp_followup_validate` in the shipped configuration. Change `task` explicitly before running if another calculation is intended.

### Period selection

Both `main.py` and `main_plotter.py` currently use `start_year = 19792026` as a sentinel for the full 1979–2026 interval. The entry point converts it to `start_year = 1979`, `end_year = 2026`. For a decadal calculation, set `start_year` to the decade's first year (for example, `2009` selects 2009–2019); the final period beginning in 2019 ends in 2026. The actual final observation date is still determined by the available data.

## 5. Plotting workflows: `main_plotter.py`

`main_plotter.py` reads previously calculated data and produces figures; it does not run the numerical coefficient-estimation task. Select a plotting task in its corresponding section:

| Task | Output |
|---|---|
| `variables` | Maps of the selected fields. |
| `eigenvalues` | Eigenvalue/eigenvector and spectral-mode figures. |
| `mean_year` | Annual mean maps. |
| `coefficient_frames` | Individual coefficient maps for a selected time interval. |
| `videos` | Videos assembled from previously generated coefficient frames. |
| `stationary` | Stationary densities with observed-data histograms. |
| `stationary_hybrid` | Hybrid stationary densities with the central FP fit and empirical/GPD tail treatment. |
| `copulas` | Saved copula and joint-density visualizations. |
| `functional_fits` | Drift/diffusion functional-fit diagnostics. |
| `fokker_planck_2d_compare` | Empirical versus 2D Fokker–Planck stationary density comparisons. |
| `fokker_planck_2d_convergence` | Comparison of already-solved spatial resolutions. |
| `hybrid_fp2d_marginal_overlay` | Hybrid and 2D FP marginal-density comparison. |
| `stationary_spatial`, `stationary_isolines`, `stationary_regions`, `stationary_classes` | Spatial stationary diagnostics or selected figure types. |
| `components`, `components_diagnostics` | Spatial mixture component maps and diagnostic distributions. |
| `trends` | Long-term trend figures. |

The current `main_plotter.py` selects `videos` in the shipped configuration. Change `task` explicitly before running if another plot is intended.

All project figures are routed through `Plotting/paths.py` to the configured data directory's `Plots/` folder, with thematic subdirectories. This includes figures produced by legacy plotting functions. The `video examples/` directory in the Git repository contains selected examples, not the live output directory.

## 6. Neural forecasting: `Forecast_nn/`

`Forecast_nn/` contains the main gridded forecasting framework. Its default targets are sensible and latent heat flux; `Flux`, `SST`, and `Pressure` are also registered for later experiments. The grouped input paths are resolved from `DATA_ROOT` by `Forecast_nn/source_paths.py` and `Forecast_nn/config.py`.

The expected full-period grouped arrays include:

```text
DATA/Fluxes/sensible_1979-2026_grouped.npy
DATA/Fluxes/latent_1979-2026_grouped.npy
DATA/Fluxes/Flux_1979-2026_grouped.npy
DATA/SST/SST_1979-2026_grouped.npy
DATA/Pressure/Pressure_1979-2026_grouped.npy
```

For SDE-informed experiments, the code can also read the full-period 1D coefficient arrays and the joint 2D sensible–latent `A/B` arrays. The joint 2D `B` channel convention used by the current forecasting code is diagonal-first: `[B11, B22, B12, B21]`.

First validate the configured inputs and coefficient paths. This checks NPY headers and lengths without loading the full multi-year arrays into RAM:

```bash
python -m Forecast_nn.check_sources
```

Typical training and evaluation commands:

```bash
# Train a gridded model for sensible heat flux
python -m Forecast_nn.train --model simvp --variable sensible --amp

# Evaluate on validation data
python -m Forecast_nn.test --model simvp --variable sensible --split val

# Train/evaluate a model for latent heat flux
python -m Forecast_nn.train --model simvp --variable latent --amp
python -m Forecast_nn.test --model simvp --variable latent --split val
```

Other registered architectures, SDE-informed variants, DDPM/GAN/EOF-VAR experiments, and DDM-inspired models have separate command-line entry points. See [Forecast_nn/README.md](Forecast_nn/README.md) and [Forecast_nn/GENERATIVE_README.md](Forecast_nn/GENERATIVE_README.md) for model options, SDE inputs, checkpoint conventions, logs, and experiment-specific commands. GPU training requires a suitable PyTorch/CUDA environment.

## 7. Point forecasting: `Forecast_1d/`

`Forecast_1d/` is a separate workflow for 15 offshore point series extracted from the full sensible/latent fields. It includes persistence, input-mean, seasonal and SARIMA baselines, neural models, and history-feature experiments. The default `points.json` defines 15 points; `points_10.json` retains the ten-point configuration. The point dataset is created from the grouped ERA5 fields and ocean mask; it is stored under the data root, not in the Git checkout.

```bash
# Validate extraction inputs without writing the dataset
python -m Forecast_1d.extract_points --dry-run

# Extract the point dataset
python -m Forecast_1d.extract_points

# Fit SARIMA parameters
python -m Forecast_1d.train --model sarima

# Evaluate baselines and SARIMA
python -m Forecast_1d.test --model all --split val
python -m Forecast_1d.test --model all --split test
```

See [Forecast_1d/README_FORECASTING.md](Forecast_1d/README_FORECASTING.md) for chronological splits, supported backends, saved-result structure, plotting, and cluster launch examples.

The consolidated audit CLI preserves each independent diagnostic's arguments:

```bash
python -m Forecast_1d.audit --help
python -m Forecast_1d.audit future-weather --help
python -m Forecast_1d.audit oracle-drivers --help
python -m Forecast_1d.audit predictability --help
python -m Forecast_1d.audit sst-vs-atmosphere --help
python -m Forecast_1d.audit training --help
```

Future-weather and oracle scenarios use actual future observations for hindsight diagnostics, not operational forecasting.

## 8. ERA5 GRIB processing

The streaming parser in `Data_processing/grib.py` reads GRIB messages without loading the complete multi-year file into memory. It can process one requested variable at a time, validates timestamps, and groups the selected UTC observations (normally 00, 06, 12, and 18 UTC) into one daily mean. Its output arrays are written under the configured data root.

Install the GRIB decoder and inspect the parser options:

```bash
python -m pip install eccodes
python -m Data_processing.grib --help
```

Alternatively, select `task = "grib"` or `task = "grib-check"` in `main.py` and configure the GRIB input paths and variable names in the corresponding parameter block. Incomplete final days are not treated as complete four-observation daily means.

## 9. Legacy probabilistic forecasting: `Forecast_probs/`

`Forecast_probs/` contains an earlier graph-based forecasting experiment. It is separate from the current `Forecast_nn` grouped-array pipeline. In particular, `python -m Forecast_probs.graph` runs the legacy experiment and expects the legacy `DATA/FLUX_mini_diff.npy` input and `DATA/mask`; that file is not automatically generated from the modern `sensible/latent/Flux_1979-2026_grouped.npy` arrays.

## 10. Tests and diagnostics

The repository contains regression and synthetic-data tests in:

- `tests/` — coefficient bridges/collection, stationary distributions, tails, copulas, Fokker–Planck, GRIB, quantile diagnostics, and data alignment;
- `Forecast_nn/tests/` — neural forecasting, SDE inputs/losses, generative models, and logging;
- `Forecast_1d/tests/` — point extraction and forecasting.

Standalone audit and smoke-test scripts are in `scripts/`. Many tests use synthetic inputs and do not require the full ERA5 archive. Install `pytest` in the development environment to run the pytest-style tests, for example:

```bash
python -m pytest tests Forecast_nn/tests Forecast_1d/tests -q
```

For a lightweight pre-run check of the paths and forecast sources:

```bash
python -m project_paths --check
python -m Forecast_nn.check_sources
```

### Figure language

`main_plotter.py` sets `plot_language` explicitly (`ru` in the shipped configuration). Change it to `en` for English figures. Standalone plotting CLI commands use `OCEAN_PLOT_LANGUAGE` (default `en`), and individual decorated plotting functions can accept `language="en"` or `language="ru"`. The localization dictionary and Matplotlib adapter are in `Plotting/language.py`. Comments and docstrings are English; Russian UI labels remain available. A language change may overwrite a previously saved figure at the same output path.

## 11. Selected visual examples

The following images are examples committed to the repository. Newly generated figures are saved under `DATA_ROOT/Plots/`.

![Example: averaged total heat flux, SST, and surface pressure](https://raw.githubusercontent.com/Alandriya/Ocean_components/main/video%20examples/16436.png)

![Example: first three pressure eigenvectors](https://raw.githubusercontent.com/Alandriya/Ocean_components/main/video%20examples/press-press_eigenvectors.png)

## 12. Related publications

If you use this repository in your work, please consider citing the relevant publications:

- Gorshenin A. K., Osipova A. A., Belyaev K. P. “Stochastic analysis of air-sea heat fluxes variability in the North Atlantic in 1979–2022 based on reanalysis data.” *Computers and Geosciences*, 2023, vol. 181, article 105461. [https://doi.org/10.1016/j.cageo.2023.105461](https://doi.org/10.1016/j.cageo.2023.105461)
- Belyaev K., Gorshenin A., Korolev V., Osipova A. “Comparison of statistical approaches for reconstructing random coefficients in the problem of stochastic modeling of air–sea heat flux increments.” *Mathematics*, 2024, vol. 12, no. 2, article 288. [https://doi.org/10.3390/math12020288](https://doi.org/10.3390/math12020288)
- Gorshenin A. K., Osipova A. A., Belyaev K. P. “Eigenvector decomposition for joint analysis of spatial characteristics in the North Atlantic from 1979 to 2024.” *Computers & Geosciences*, 2026, vol. 207, article 106062. [https://doi.org/10.1016/j.cageo.2025.106062](https://doi.org/10.1016/j.cageo.2025.106062)
- Osipova A. A. “Statistical analysis of the equivalence of algorithms for estimating the parameters of dynamical-stochastic models of ocean–atmosphere turbulent heat exchange.” *Systems and Means of Informatics*, 2026, vol. 36, no. 2, pp. 40–61. [https://doi.org/10.14357/08696527260203](https://doi.org/10.14357/08696527260203)

### Compact coefficient-estimator validation (version 2)

The `coefficient_validation` task in `main.py` runs the numerical comparison.
The default settings are 10 EM initializations per group, 100 independent
Monte Carlo replicates per synthetic scenario, joint resolutions 6, 12 and 24
intervals per coordinate and 20 daily ERA5 transitions (every seventh day
in January, April, July and October 2025). The original point method uses
100 fixed scalar quantile intervals and is not changed by the joint window.
The minimum group size is 5.

Use `validation_mode = "synthetic"`, `"era5"` or `"both"`.
The two default synthetic scenarios are:

- `separable`: the previous exact experiment. Drift is
  `(-0.4*x0, -0.6*x1)`, and each noise scale depends on its own coordinate.
- `coupled`: drift is `(-0.4*x0 - 0.65*x1, 0.65*x0 - 0.6*x1)`;
  the noise scales are `0.25 + 0.1*tanh(0.7*x0 + 0.6*x1)` and
  `0.35 + 0.1*tanh(0.6*x0 - 0.7*x1)`.

Both use independent initial coordinates uniform on [-2, 2], the same fixed
initial design and random innovation seeds, correlated Gaussian Euler
increments with correlation 0.4, and the same Lipschitz/trace-bound
construction. The Lipschitz constant is computed from the drift matrix's
spectral norm times dt; the trace bound is dt times the sum of squared
maximum noise scales. In the coupled scenario the scalar point baseline
cannot recover the joint conditional coefficients, so its errors quantify
loss from omitting a conditioning coordinate as well as finite-sample error.
The point method does not estimate cross-diffusion.

Use `validation_scenarios = ("coupled",)` to run a single scenario.
`validation_resume = True` restarts each synthetic scenario from the last
completed replicate, including the saved RNG state. A changed configuration
requires a new `validation_run_tag` or `validation_resume = False`;
do not run concurrent processes against the same scenario/output directory.
The ERA5 stage is recalculated when requested. A complete run with two models
and ten starts can take several hours on a laptop. For a smoke test, use a
different tag, fewer replicates, and fewer initializations.

Input for ERA5 is the existing daily paired field and ocean mask; select the
period containing the requested dates (default 1979–2026). Outputs are under
`DATA_ROOT/Functional/Diagnostics/coefficient_validation/<pair>/<period>/em10_v2/`,
in subdirectories `synthetic_separable/`, `synthetic_coupled/` and `era5/`.
The tag isolates the new run from the old flat directory and preserves the
earlier results. No input fields or existing coefficient caches are modified.

- `synthetic_replicates.csv`, `synthetic_summary.csv`: matched-node losses,
  exact conditional MSE and its theoretical upper bound, Monte Carlo standard
  error, window widths and group sizes, moment residuals, total fitted and
  nonconverged groups, full-matrix D and off-diagonal D12 errors.
- `era5_daily.csv`, `era5_summary.csv`, `era5_monthly_summary.csv`: descriptive
  matched-node differences against the reference resolution and the scalar
  point baseline. These are differences between estimates, not ground-truth
  errors. Spatial nodes and successive days are not treated as independent.
- `synthetic_w2.csv`, `era5_w2.csv`: representative small, medium and large
  cells, the squared theoretical bound, and two independent calculations.
  Weighted discrete OT compares the empirical support with samples from
  each fitted Gaussian (scrambled Sobol draws with exactly preserved mixture
  weights). Every empirical increment is used when the group has at most
  `validation_w2_cap` values (128). For larger groups, all empirical mass is
  retained by compression into weighted representatives; the explicit
  compression cost bounds the change in W2. The sampled lower/upper columns
  account for compression only, not the mixture discretization error.
  Each Gaussian uses 512 support points per scramble, increased to 2048 when
  the median sampled estimate approaches the theoretical bound; three
  scrambles are performed. The approximation may still exceed the bound.
  The additional `w2_squared_coupling_upper` transports the **full** empirical
  measure to discrete Gaussian labels, then draws conditionally independently
  from each Gaussian. Its cost is an upper bound for the continuous-mixture
  W2 squared, independent of sampling and empirical compression. The CSV
  records marginal residuals and numerical comparison with the theorem bound.
  Both coordinates must have compatible units (the default pair is heat flux).
- `stat_tests.csv`: Friedman tests and paired Wilcoxon comparisons of losses
  against the point baseline **and between every pair of joint resolutions**,
  with Holm correction across all pairwise comparisons within each metric and
  method. Full-D and cross-D12 comparisons are also included, without a point
  baseline. A negative median loss difference favors the first named method.
- Config JSON, NPZ files and restart checkpoints store settings, the fixed
  initial design, quantile edges and seed state.

The scalar point reconstruction follows the fixed-grid transition-frequency
method in [Belyaev et al. (2024), Sections 3.1–3.2](https://doi.org/10.3390/math12020288).
Both the uncentered second moment and a centered version are reported for
comparison with the diagonal of D = B B^T.

The corresponding task in `main_plotter.py` uses the matching
`validation_run_tag` to plot cached results beneath
`DATA_ROOT/Plots/Diagnostics/coefficient_validation/<pair>/<period>/em10_v2/`.
Two synthetic comparison figures, one ERA5 figure and a Wasserstein
comparison figure are generated when all results are available.

Run regression tests with
`python -m unittest discover -s tests -p test_estimator_validation.py -v`.
