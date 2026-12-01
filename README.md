# PINTO diffusion experiments

Physics-informed neural operator experiments for transient and steady-state diffusion.
Existing script filenames are preserved; their folders separate tasks.

## Layout

```text
steady_state/
  training/
  evaluation/
    accuracy/
    physics/
    source_experiments/
    speed/                 # Timing measurements AND timing plots
  plotting/
transient/
  training/
  evaluation/
    accuracy/
    generalization/
    physics/
    speed/                 # Timing measurements AND timing plots
    visualization/         # Local Napari and spatial-interpolation figures
    notebooks/
  plotting/
  legacy_2d/
scripts/                   # Shared runtime utilities
 datasets.py, model_3d.py, diffusion_3d.py, train_steps_3d.py  # Shared code
saved_models/, saved_dataset/, results/, numpy_data/, napari_npy_data/
```

Data/model/output directories were not moved. They are local artifacts, not supplied by cloning the code repository. Old generated documentation, temporary inspection scripts and code-verification tests were removed; scientific physics evaluations remain.

## Environment and running scripts

Run commands **from the repository root**, using your configured Python environment:

```bash
python -m pip install -r requirements-local.txt
```

Analysis scripts additionally use `pandas` and some notebooks use `scikit-image` and Jupyter. For local Napari visualization, use a desktop environment with `napari[all]` and a compatible Qt backend. GUI rendering was not tested as part of this reorganization.

```bash
python -m pip install pandas scikit-image jupyterlab
# In your local visualization environment, if not already installed:
python -m pip install 'napari[all]'
```

GPU-specific scripts may require CUDA and GPU indices matching your machine. Check the device configuration before running long training or timing jobs. A script without an argument parser must be configured by editing its settings; `--help` is not safe for those scripts because it may start computation.

Examples below using `<RUN_DIR>` require substituting an actual folder (without angle brackets). On this checkout the steady-state model is at:

```text
saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697
```

Some older scripts still have local machine/data paths in their configuration. Set those to your local paths before running. Source-grid resolution and output-query resolution are separate settings. Saved numerical references are needed for accuracy plots; prediction-only scripts do not create them.

All documented defaults below are code defaults, not necessarily settings used for the best trained run. CLI argument tables are transcribed from the actual parsers; expressions refer to constants in the same file. Boolean `store_true` flags are off unless supplied. Paths without defaults are optional unless marked required or positional. Mutually exclusive options must not be used together (for example `--sample-index` and `--all-test`).

## Script reference

### `steady_state/training/train_diffusion_3d_steady_state.py`

Train or resume the steady-state source-to-solution model using PDE and Robin losses; save model checkpoints, configuration and loss history.

**Run:**

```bash
python steady_state/training/train_diffusion_3d_steady_state.py
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `--epochs` | `type=int`<br>`default=100` | Epochs to run now; with --resume-run these are ADDITIONAL epochs |
| `--resume-run` | `type=Path`<br>`default=None` | Continue from best.keras in this run folder, using a fresh Adam optimizer |
| `--examples` | `type=int`<br>`default=20` |  |
| `--single-source` | `action='store_true'` | Fit one Gaussian at changing continuous positions; fixed monitoring positions |
| `--grid-size` | `type=int`<br>`default=16` |  |
| `--num-queries` | `type=int`<br>`default=128` |  |
| `--num-boundary` | `type=int`<br>`default=96` |  |
| `--val-num-queries` | `type=int`<br>`default=2048` |  |
| `--val-num-boundary` | `type=int`<br>`default=2048` |  |
| `--val-chunk-size` | `type=int`<br>`default=128` |  |
| `--embed-dim` | `type=int`<br>`default=32` |  |
| `--num-heads` | `type=int`<br>`default=2` |  |
| `--learning-rate` | `type=float`<br>`default=0.0001` |  |
| `--diffusion` | `type=float`<br>`default=0.1` |  |
| `--absorption` | `type=float`<br>`default=0.01` |  |
| `--robin-beta` | `type=float`<br>`default=None` |  |
| `--weight-res` | `type=float`<br>`default=1.0` |  |
| `--weight-bc` | `type=float`<br>`default=1.0` |  |
| `--patience` | `type=int`<br>`default=20` |  |
| `--seed` | `type=int`<br>`default=42` |  |
| `--dataset` | `type=Path`<br>`default=None` |  |
| `--splits` | `type=Path`<br>`default=None` |  |
| `--output-dir` | `type=Path`<br>`default=Path('saved_models/steady_state')` |  |

### `steady_state/evaluation/accuracy/evaluate_steady_state.py`

Compare steady-state predictions with numerical references; save per-sample MSE, MAE, RMSE, relative L2, maximum error, volumes and plots. Supports full and independent test sets.

**Run:**

```bash
python steady_state/evaluation/accuracy/evaluate_steady_state.py <RUN_DIR>
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `run_dir` | `positional`<br>`type=Path` |  |
| `--sample-index` | `type=int`<br>`default=0` |  |
| `--all-test` | `action='store_true'` | Evaluate every test source and save averaged metrics |
| `--testset-dir` | `type=Path` | Additional dataset folder containing dataset.npz, splits.npz and metadata.json |
| `--include-original-test` | `action='store_true'` | Report original and additional sets separately and combined |
| `--chunk-size` | `type=int`<br>`default=128` |  |
| `--checkpoint` | `default='best'`<br>`choices=('best', 'last')` |  |
| `--output-grid-size` | `type=int`<br>`default=None` | Evaluate on an N³ grid; source inputs remain unchanged |

### `steady_state/evaluation/accuracy/predict_steady_state.py`

Predict a steady-state volume in query chunks without solving the numerical reference; save predictions, timing information and slices.

**Run:**

```bash
python steady_state/evaluation/accuracy/predict_steady_state.py <RUN_DIR>
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `run_dir` | `positional`<br>`type=Path` |  |
| `--sample-index` | `type=int`<br>`default=0` |  |
| `--checkpoint` | `default='best'`<br>`choices=('best', 'last')` |  |
| `--output-grid-size` | `type=int`<br>`default=64` |  |
| `--chunk-size` | `type=int`<br>`default=128` |  |

### `steady_state/evaluation/accuracy/numerical_steady_state_solver.py`

Numerical steady-state diffusion solvers with Robin boundaries: sparse finite differences and a separable solver. Direct execution runs the solver comparison demo.

**Run:**

```bash
python steady_state/evaluation/accuracy/numerical_steady_state_solver.py
```

**Arguments:** none. Edit the configuration in this file before running.

### `steady_state/evaluation/accuracy/generate_steady_state_testset.py`

Generate additional independent Gaussian sources with recorded parameters, seed and provenance; no model training.

**Run:**

```bash
python steady_state/evaluation/accuracy/generate_steady_state_testset.py <RUN_DIR>
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `run_dir` | `positional`<br>`type=Path` |  |
| `--examples` | `type=int`<br>`default=100` |  |
| `--seed` | `type=int`<br>`default=20261123` |  |
| `--output-dir` | `type=Path`<br>`default=None` |  |

### `steady_state/evaluation/accuracy/check_steady_state_validation.py`

Measure steady-state physics losses on additional validation points to check sensitivity to monitoring locations.

**Run:**

```bash
python steady_state/evaluation/accuracy/check_steady_state_validation.py <RUN_DIR>
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `run_dir` | `positional`<br>`type=Path` |  |
| `--checkpoint` | `default='best'`<br>`choices=('best', 'last')` |  |
| `--points` | `type=int`<br>`default=2048` | Independent interior AND boundary points per source |
| `--chunk-size` | `type=int`<br>`default=128` |  |
| `--seed` | `type=int`<br>`default=20261117` |  |

### `steady_state/evaluation/physics/compute_steady_state_pde_accuracy.py`

Evaluate steady-state PDE and Robin residuals with automatic differentiation; save per-source and aggregated physical-accuracy metrics.

**Run:**

```bash
python steady_state/evaluation/physics/compute_steady_state_pde_accuracy.py <RUN_DIR>
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `run_dir` | `positional`<br>`type=Path` |  |
| `--idx, --sample-index` | `type=int`<br>`default=None` | Evaluate one sample. Default: entire selected split. |
| `--split` | `default='test'`<br>`choices=['train', 'val', 'test']` |  |
| `--checkpoint` | `default='best'`<br>`choices=['best', 'last']` |  |
| `--grid-size` | `type=int`<br>`default=16` | Diagnostic query grid, not source-input grid. |
| `--step` | `type=int`<br>`default=1` |  |
| `--chunk-size` | `type=int`<br>`default=32` |  |
| `--testset-dir` | `type=Path` |  |
| `--all-test` | `action='store_true'` | Explicitly evaluate the whole test split (also the default). |
| `--include-original-test` | `action='store_true'` | Combine original tests with --testset-dir, retaining group summaries. |

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
FACE_NAMES = ['x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max']
```

### `steady_state/evaluation/source_experiments/evaluate_two_sources.py`

Evaluate the sum of two test-source fields and compare predictions with a numerical reference.

**Run:**

```bash
python steady_state/evaluation/source_experiments/evaluate_two_sources.py <RUN_DIR>
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `run_dir` | `positional`<br>`type=Path` |  |
| `--sample-indices` | `type=int`<br>`default=[0, 1]`<br>`nargs=2` | Two distinct indices in the held-out test set |
| `--checkpoint` | `default='best'`<br>`choices=('best', 'last')` |  |
| `--output-grid-size` | `type=int`<br>`default=None` |  |
| `--chunk-size` | `type=int`<br>`default=128` |  |

### `steady_state/evaluation/source_experiments/evaluate_line_source.py`

Evaluate a smooth finite line source, compare prediction with the numerical solution and save metrics and slices.

**Run:**

```bash
python steady_state/evaluation/source_experiments/evaluate_line_source.py <RUN_DIR>
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `run_dir` | `positional`<br>`type=Path` |  |
| `--start` | `type=float`<br>`default=[0.2, 0.5, 0.5]`<br>`nargs=3` |  |
| `--end` | `type=float`<br>`default=[0.8, 0.5, 0.5]`<br>`nargs=3` |  |
| `--width` | `type=float`<br>`default=0.08` |  |
| `--amplitude` | `type=float`<br>`default=1.0` |  |
| `--output-grid-size` | `type=int`<br>`default=None` |  |
| `--chunk-size` | `type=int`<br>`default=128` |  |
| `--checkpoint` | `default='best'`<br>`choices=('best', 'last')` |  |

### `steady_state/evaluation/source_experiments/evaluate_gaussian_width_sweep.py`

Evaluate six Gaussian widths at fixed center and peak amplitude; save reference/prediction volumes, MSE, relative L2, MAE, reference/error norms and two plots.

**Run:**

```bash
python steady_state/evaluation/source_experiments/evaluate_gaussian_width_sweep.py
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `--run-dir` | `type=Path`<br>`default=DEFAULT_RUN` |  |
| `--output-grid-size` | `type=int`<br>`default=16` |  |
| `--chunk-size` | `type=int`<br>`default=128` |  |
| `--center` | `type=float`<br>`default=CENTER`<br>`nargs=3` |  |

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
SIGMAS = [0.1, 0.13, 0.16, 0.19, 0.22, 0.25]
CENTER = [0.5, 0.5, 0.5]
AMPLITUDE = 1.0
DEFAULT_RUN = Path(__file__).resolve().parents[3] / 'saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697'
```

### `steady_state/evaluation/source_experiments/evaluate_gaussian_width_multiple_centers.py`

Run the six-width experiment at five fixed centers (30 cases); save combined results and width-versus-error plots.

**Run:**

```bash
python steady_state/evaluation/source_experiments/evaluate_gaussian_width_multiple_centers.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
CENTERS = [(0.5, 0.5, 0.5), (0.3, 0.5, 0.5), (0.3, 0.3, 0.5), (0.3, 0.3, 0.3), (0.7, 0.6, 0.4)]
```

### `steady_state/evaluation/speed/time_analysis_for_steady.py`

Benchmark steady-state PINTO chunk sizes and output resolutions, numerical solves and reused LU solves; save timing tables/plots. LU-only mode skips PINTO.

**Run:**

```bash
python steady_state/evaluation/speed/time_analysis_for_steady.py
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `--reused-lu-only` | `action='store_true'` | Only time solves with one reused LU factorization |
| `--grid-size` | `type=int`<br>`default=64` | Output resolution for the LU-only benchmark |
| `--repeats` | `type=int`<br>`default=N_REPEATS` | Timed solves for the LU-only benchmark |

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
BASE_DIR = Path(__file__).resolve().parents[3]
RUN_DIR = BASE_DIR / 'saved_models/steady_state' / 'run_11_20__01_21_53_808290' / 'run_11_22__02_13_03_954697'
TESTSET_DIR = RUN_DIR / 'independent_testsets' / 'gaussians_100_seed_20261123'
RESULTS_DIR = RUN_DIR / 'evaluation' / 'speed_benchmark'
CHECKPOINT = 'best'
SAMPLE_INDEX = 0
GRID_SIZES = [16, 32, 64]
CHUNK_SIZE = 128
CHUNK_SIZES = [64, 128, 256, 512, 1024, 2048]
N_REPEATS = 10
N_CHUNK_REPEATS = 10
BENCHMARK_REUSED_FACTORIZATION = True
all_chunk_results = []
dataset_path = Path(test_config['dataset'])
df_chunks = pd.concat(all_chunk_results, ignore_index=True)
```

### `steady_state/evaluation/speed/time_analysis_steady_pinto_only.py`

Measure steady-state PINTO CPU prediction time across output resolutions with warm-up and repeated measurements.

**Run:**

```bash
python steady_state/evaluation/speed/time_analysis_steady_pinto_only.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
BASE_DIR = Path(__file__).resolve().parents[3]
RUN_DIR = BASE_DIR / 'saved_models' / 'steady_state' / 'run_11_20__01_21_53_808290' / 'run_11_22__02_13_03_954697'
RESULTS_DIR = RUN_DIR / 'evaluation' / 'speed_benchmark'
GRID_SIZES = [16, 32, 64]
CHUNK_SIZE = 2048
N_REPEATS = 3
SAMPLE_INDEX = 0
```

### `steady_state/evaluation/speed/time_analysis_steady_plotting.py`

Plot saved chunk-size measurements and the runtime comparison values configured in the script; no inference. Some comparison times are hardcoded Windows CPU measurements.

**Run:**

```bash
python steady_state/evaluation/speed/time_analysis_steady_plotting.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
RESULTS_DIR = Path('/Users/petrakuralt/Downloads/NEW_PINTO_GITHUB_CLEAN/saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697/evaluation/speed_benchmark')
df_chunks = pd.read_csv(RESULTS_DIR / 'chunk_size_benchmark.csv')
FONT_TITLE = 17
FONT_LABEL = 15
FONT_TICKS = 13
FONT_LEGEND = 12
chunk_sizes = sorted(df_chunks['Chunk size'].unique())
```

### `steady_state/plotting/steady_state_ad_plotting.py`

Plot distributions of steady-state PDE and Robin residual MSE from saved physics evaluations.

**Run:**

```bash
python steady_state/plotting/steady_state_ad_plotting.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
original_metrics_path = Path('saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697/physics_evaluation/best/test_all_grid_16_step_1/test_set_ad_metrics.json')
independent_metrics_path = Path('saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697/independent_testsets/gaussians_100_seed_20261123/physics_evaluation/best/test_all_grid_16_step_1/test_set_ad_metrics.json')
FONT_TITLE = 21
FONT_LABEL = 19
FONT_TICKS = 17
FONT_LEGEND = 17
FONT_TEXT = 16
save_dir = Path('results')
```

### `steady_state/plotting/steady_state_ad_plotting_2.py`

Plot Gaussian width versus relative prediction L2 error, PDE MSE and Robin MSE for 110 sources, with Pearson correlations.

**Run:**

```bash
python steady_state/plotting/steady_state_ad_plotting_2.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
project_dir = Path(__file__).resolve().parents[2]
run_dir = project_dir / Path('saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697')
independent_dir = run_dir / 'independent_testsets' / 'gaussians_100_seed_20261123'
physics_subpath = Path('physics_evaluation/best/test_all_grid_16_step_1/test_set_ad_metrics.json')
samples_original = sorted(original_report['samples'], key=lambda s: s['sample_index'])
samples_independent = sorted(independent_report['samples'], key=lambda s: s['sample_index'])
samples_all = samples_original + samples_independent
evaluation_dir = independent_dir / 'evaluation'
output_grid_size = 16
source_centers = source_params[:, :3]
source_sigma = source_params[:, 3]
FONT_TITLE = 21
FONT_LABEL = 16
FONT_TICKS = 17
FONT_LEGEND = 16
output_dir = project_dir / 'results'
```

### `steady_state/plotting/steady_state_ad_plotting_3.py`

Same source-width analysis with prediction MSE in the first panel; save plots.

**Run:**

```bash
python steady_state/plotting/steady_state_ad_plotting_3.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
project_dir = Path(__file__).resolve().parents[2]
run_dir = project_dir / Path('saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697')
independent_dir = run_dir / 'independent_testsets' / 'gaussians_100_seed_20261123'
physics_subpath = Path('physics_evaluation/best/test_all_grid_16_step_1/test_set_ad_metrics.json')
samples_original = sorted(original_report['samples'], key=lambda s: s['sample_index'])
samples_independent = sorted(independent_report['samples'], key=lambda s: s['sample_index'])
samples_all = samples_original + samples_independent
evaluation_dir = independent_dir / 'evaluation'
output_grid_size = 16
source_centers = source_params[:, :3]
source_sigma = source_params[:, 3]
FONT_TITLE = 21
FONT_LABEL = 16
FONT_TICKS = 17
FONT_LEGEND = 16
output_dir = project_dir / 'results'
```

### `steady_state/plotting/steady_state_ad_plotting_4.py`

Plot source width versus the discrete norm of the saved numerical reference, PDE MSE and Robin MSE; save individual reference norms and plots.

**Run:**

```bash
python steady_state/plotting/steady_state_ad_plotting_4.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
project_dir = Path(__file__).resolve().parents[2]
run_dir = project_dir / Path('saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697')
independent_dir = run_dir / 'independent_testsets' / 'gaussians_100_seed_20261123'
physics_subpath = Path('physics_evaluation/best/test_all_grid_16_step_1/test_set_ad_metrics.json')
samples_original = sorted(original_report['samples'], key=lambda s: s['sample_index'])
samples_independent = sorted(independent_report['samples'], key=lambda s: s['sample_index'])
samples_all = samples_original + samples_independent
evaluation_dir = independent_dir / 'evaluation'
output_grid_size = 16
source_centers = source_params[:, :3]
source_sigma = source_params[:, 3]
FONT_TITLE = 21
FONT_LABEL = 16
FONT_TICKS = 17
FONT_LEGEND = 16
output_dir = project_dir / 'results'
```

### `steady_state/plotting/plot_steady_state_resolution_comparison.py`

Choose an independent test source near the median relative L2 error; compare 16³/32³/64³ predictions, references and errors with shared color scales and a single fixed input source.

**Run:**

```bash
python steady_state/plotting/plot_steady_state_resolution_comparison.py
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `--run-dir` | `type=Path`<br>`default=Path(__file__).resolve().parents[2] / 'saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697'` |  |
| `--plane` | `default='xy'`<br>`choices=['xy', 'xz', 'yz']` |  |
| `--slice-position` | `type=float`<br>`default=0.5` | Physical coordinate of the slice; default: domain midpoint (0.5) |

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
THEME = 'default'
SOURCE_CMAP = 'magma'
SOLUTION_CMAP = 'magma'
ERROR_CMAP = 'BuPu'
TITLE_SIZE = 32
LABEL_SIZE = 28
COLORBAR_TICK_SIZE = 25
FIGSIZE = (23, 16)
TITLE_PAD = 6
```

### `steady_state/plotting/plot_steady_state_slices.py`

Plot saved steady-state solution and physical-residual slices for spatial analysis.

**Run:**

```bash
python steady_state/plotting/plot_steady_state_slices.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
REPORT_PATH = Path('/Users/petrakuralt/Downloads/NEW_PINTO_GITHUB_CLEAN/saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697/independent_testsets/gaussians_100_seed_20261123/evaluation/combined_test_set_metrics.json')
OUTPUT_DIR = REPORT_PATH.parent / 'figures'
MAIN_CMAP = 'viridis'
SOURCE_CMAP = 'viridis'
ERROR_CMAP = 'magma'
FONT_TITLE = 17
FONT_LABEL = 15
FONT_TICKS = 12
FONT_CBAR = 13
```

### `steady_state/plotting/visualize_steady_state_sample.py`

Generate one Gaussian source, solve its steady-state reference and visualize the solution.

**Run:**

```bash
python steady_state/plotting/visualize_steady_state_sample.py
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `--grid-size` | `type=int`<br>`default=20` |  |
| `--seed` | `type=int`<br>`default=42` |  |
| `--diffusion` | `type=float`<br>`default=0.1` |  |
| `--absorption` | `type=float`<br>`default=0.01` |  |
| `--robin-beta` | `type=float`<br>`default=None` |  |
| `--output-dir` | `type=Path`<br>`default=Path('results/steady_state_sample')` |  |
| `--show` | `action='store_true'` | Also open an interactive plot window |

### `transient/training/train_diffusion_3d.py`

Train the transient 3D diffusion model with initial-condition, PDE and boundary losses; save checkpoints and training progress.

**Run:**

```bash
python transient/training/train_diffusion_3d.py
```

**Arguments:** none. Edit the configuration in this file before running.

### `transient/evaluation/accuracy/structured_eval_piton.py`

Evaluate transient test sources over time against numerical diffusion; save accuracy, mass and mass-drift metrics and predictions.

**Run:**

```bash
python transient/evaluation/accuracy/structured_eval_piton.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
model_path = 'saved_models/32x32x32_dataset_t_do_06_60_timesteps_40_examples_CASUAL_2.keras'
dataset_path = 'saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz'
split_path = 'saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz'
results_dir = Path('results')
model_name = Path(model_path).stem
predictions_dir = results_dir / f'{model_name}_predictions'
T = 60
H = W = D = 32
query_chunk_size = 1024
times = np.linspace(0.0, 0.6, T)
B = test_set['query_coords'].shape[0]
results_by_sample = []
sample_indices = np.array([r['sample_index'] for r in results_by_sample])
sample_mae = np.array([r['mae'] for r in results_by_sample])
sample_mse = np.array([r['mse'] for r in results_by_sample])
npz_path = results_dir / f'{model_name}_metrics.npz'
summary_path = results_dir / f'{model_name}_summary.csv'
per_timestep_path = results_dir / f'{model_name}_per_timestep.csv'
```

### `transient/evaluation/accuracy/evaluate_results_3d.py`

Legacy transient 3D model evaluation and visualization with paths/settings configured in the file.

**Run:**

```bash
python transient/evaluation/accuracy/evaluate_results_3d.py
```

**Arguments:** none. Edit the configuration in this file before running.

### `transient/evaluation/accuracy/predict_one_sample.py`

Predict and evaluate one transient sample from a selected split in query chunks.

**Run:**

```bash
python transient/evaluation/accuracy/predict_one_sample.py
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `--gpu` | `type=str`<br>`default='0'`<br>`choices=['0', '1']` | Physical GPU index (0 or 1) |
| `--idx` | `type=int`<br>`default=1` | Sample index within the selected dataset split |
| `--split` | `type=str`<br>`default='test'`<br>`choices=['train', 'test']` | Dataset split |
| `--chunk-size` | `type=int`<br>`default=128` | Number of query points per prediction chunk |

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
MODEL_PATH = 'saved_models/32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual_bc_w_bigger_01.keras'
DATASET_PATH = 'saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz'
SPLIT_PATH = 'saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz'
H = W = D = 32
T = 60
DIFFUSION_COEFFICIENT = 0.1
DT_SUB = 0.001
BC_MODE = 'mirror'
model_name = Path(MODEL_PATH).stem
results_dir = Path('results')
predictions_dir = results_dir / f'{model_name}_predictions'
num_samples = selected_set['query_coords'].shape[0]
sample = {k: v[idx:idx + 1] for k, v in selected_set.items()}
times = np.linspace(0.0, 0.6, T)
save_path = predictions_dir / filename
```

### `transient/evaluation/accuracy/numerical_diffusion_solver.py`

Numerically evolve a 3D initial concentration field by diffusion; used as the transient reference solver.

**Use as an imported module** (no command-line parser):

```python
import transient.evaluation.accuracy.numerical_diffusion_solver
```

Public functions/classes and their parameters:

- `diffuse_step(u, dt, D=0.1, bc_mode='nearest', cval=0.0)`
- `numerical_diffusion_solver(ic_img, times, dt_sub, D=0.1, bc_mode='nearest', cval=0.0)`

### `transient/evaluation/generalization/evaluate_pinto_interpolation.py`

Evaluate transient predictions on a different spatial query grid and compare with numerical reference solutions.

**Run:**

```bash
python transient/evaluation/generalization/evaluate_pinto_interpolation.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_NAME = '32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual'
MODEL_PATH = BASE_DIR / 'saved_models' / f'{MODEL_NAME}.keras'
DATASET_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz'
SPLIT_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz'
OUTPUT_DIR = BASE_DIR / 'results' / f'{MODEL_NAME}_interpolation'
SAMPLE_INDEX = 5
BASE_GRID = 32
FINE_GRID = 64
CHUNK_SIZE = 512
D_DIFF = 0.1
BC_MODE = 'mirror'
DT_32 = 0.001
DT_64 = 0.0002
TIME_INTERVAL_INDICES = range(59)
REQUIRE_GPU = True
SPACE_TIMES = [0.0, 0.3, 0.6]
sample = {k: v[SAMPLE_INDEX:SAMPLE_INDEX + 1] for k, v in test_set.items()}
train_times = np.linspace(0.0, 0.6, 60, dtype=np.float64)
mid_times = (train_times[:-1] + train_times[1:]) / 2.0
time_requests = sorted([('Prvotna časovna mreža', float(t)) for t in train_times] + [('Vmesni čas', float(t)) for t in mid_times], key=lambda item: item[1])
all_times = [t for _, t in time_requests]
rows_time = []
df_time = pd.DataFrame(rows_time)
```

### `transient/evaluation/generalization/evaluate_pinto_interpolation_multigrid.py`

Evaluate transient spatial interpolation across several output grids; save per-grid/time accuracy measurements.

**Run:**

```bash
python transient/evaluation/generalization/evaluate_pinto_interpolation_multigrid.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_NAME = '32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual'
MODEL_PATH = BASE_DIR / 'saved_models' / f'{MODEL_NAME}.keras'
DATASET_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz'
SPLIT_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz'
SAMPLE_INDEX = 8
OUTPUT_DIR = BASE_DIR / 'results' / f'{MODEL_NAME}_interpolation' / f'test_sample_{SAMPLE_INDEX}'
BASE_GRID = 32
SPATIAL_GRIDS = [24, 32, 48, 64, 96]
RUN_TEMPORAL = True
CHUNK_SIZE = 1048
D_DIFF = 0.1
BC_MODE = 'mirror'
DT_32 = 0.001
DT_64 = 0.0002
TIME_INTERVAL_INDICES = range(59)
REQUIRE_GPU = True
SPACE_TIMES = [0.0, 0.3, 0.6]
sample = {k: v[SAMPLE_INDEX:SAMPLE_INDEX + 1] for k, v in test_set.items()}
```

### `transient/evaluation/generalization/analyse_posplositev_na_ic.py`

Evaluate transient generalization to initial conditions different from the training Gaussians, including multiple Gaussians and smooth noise.

**Run:**

```bash
python transient/evaluation/generalization/analyse_posplositev_na_ic.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
model_name = '32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual'
model_path = Path('saved_models') / f'{model_name}.keras'
H = W = D = 32
training_times = np.linspace(0.0, 0.6, 60)
times_ood = training_times[[0, 10, 30, 59]]
query_chunk_size = 128
results_dir = Path('results') / f'{model_name}_posplositev_na_ic'
```

### `transient/evaluation/physics/compute_pde_bc_accuracy.py`

Evaluate transient PDE and boundary-condition residuals by automatic differentiation on sampled grid points and selected times.

**Run:**

```bash
python transient/evaluation/physics/compute_pde_bc_accuracy.py
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `--device` | `default='cpu'`<br>`choices=['cpu', 'auto', 'gpu']` | auto uses a detected GPU, otherwise CPU; default: cpu |
| `--gpu` | `default='0'`<br>`choices=['0', '1']` | CUDA GPU index, used only with --device auto/gpu |
| `--idx` | `type=int`<br>`default=1` | Position within --split, not original dataset ID |
| `--split` | `default='test'`<br>`choices=['train', 'val', 'test']` |  |
| `--step` | `type=int`<br>`default=8` | Grid-index stride (1-30); include indices 0 and 31; larger is cheaper |
| `--chunk-size` | `type=int`<br>`default=4` | Query points per autodiff chunk; IC tokens stay complete |
| `--time-indices` | `type=int`<br>`nargs='+'` | Stored timestep indices 0-59; default: 0 30 59 |
| `--all-times` | `action='store_true'` | Evaluate all 60 stored times (more expensive) |
| `--model-path` | `type=Path`<br>`default=Path(MODEL_PATH)` |  |
| `--dataset-path` | `type=Path`<br>`default=Path(DATASET_PATH)` |  |
| `--split-path` | `type=Path`<br>`default=Path(SPLIT_PATH)` |  |
| `--output-dir` | `type=Path` | Default: results/<model>_predictions; existing files are refused |
| `--dry-run` | `action='store_true'` | Print workload without importing TensorFlow or evaluating the model |

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
BASE = '32x32x32_dataset_t_do_06_60_timesteps_40_examples'
MODEL_PATH = 'saved_models/' + BASE + '_no_casual.keras'
DATASET_PATH = 'saved_dataset/' + BASE + '.npz'
SPLIT_PATH = 'saved_dataset/' + BASE + '_splits.npz'
DIFFUSION_COEFFICIENT = 0.1
FACE_NAMES = ['x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max']
FACE_NORMALS = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]], dtype=np.float32)
```

### `transient/evaluation/physics/physics_diagnostics_3d.py`

Analyze transient physical residuals, solution errors and mass balance; produce diagnostic tables and figures for selected dataset IDs.

**Run:**

```bash
python transient/evaluation/physics/physics_diagnostics_3d.py
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `--sample-ids` | `type=int`<br>`default=[1, 18]`<br>`nargs='+'` | Original dataset IDs, NOT test positions |
| `--grid-points` | `type=int`<br>`default=1024` | Random subset of original interior nodes; 0 = ALL 30^3 nodes (slow) |
| `--continuous-points` | `type=int`<br>`default=1024` |  |
| `--face-axis-points` | `type=int`<br>`default=17` |  |
| `--chunk-size` | `type=int`<br>`default=8` |  |
| `--time-stride` | `type=int`<br>`default=1` | Physics time subsampling; always includes first and last |
| `--seed` | `type=int`<br>`default=20261115` |  |
| `--gpu-memory-mb` | `type=int`<br>`default=2048` |  |
| `--volumes-only` | `action='store_true'` | Analyze saved predictions without loading TensorFlow |
| `--training-log` | `type=Path` | Optional log from the baseline run, not the later BC=0.1 run |
| `--weights` | `type=float`<br>`default=[3.5, 3000, 0.01]`<br>`nargs=3` | Baseline run weights; evaluation proxy, not historical training losses |

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
BASE = '32x32x32_dataset_t_do_06_60_timesteps_40_examples'
MODEL = BASE + '_no_casual'
FACES = ('x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max')
FACE_TITLES = {face: f'{axis} = {side}' for axis in 'xyz' for side, face in enumerate((f'{axis}_min', f'{axis}_max'))}
PLOT_STYLE = {'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'figure.titlesize': 18, 'legend.fontsize': 12}
```

### `transient/evaluation/physics/mass_balance_AD.py`

Compute transient mass-balance terms with automatic differentiation, including volume PDE residual and boundary flux contributions.

**Run:**

```bash
python transient/evaluation/physics/mass_balance_AD.py
```

**Arguments:**

| Argument | Settings / default | Description |
|---|---|---|
| `--device` | `default='auto'`<br>`choices=['auto', 'cpu', '0', '1']` |  |
| `--gpu-memory-mb` | `type=int`<br>`default=2048` |  |
| `--manual-device` | `action='store_true'` | You check GPU availability; skip automatic availability guards |

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_NAME = '32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual'
MODEL_PATH = BASE_DIR / 'saved_models' / f'{MODEL_NAME}.keras'
DATASET_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz'
SPLIT_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz'
OUTPUT_DIR = BASE_DIR / 'results' / f'{MODEL_NAME}_mass_balance'
SAMPLE_INDICES = list(range(8))
GRID_N = 32
N_TIMES = 60
CHUNK_SIZE = 64
DIFFUSION = 0.1
T_END = 0.6
```

### `transient/evaluation/physics/mass_balance_check.py`

Mass-balance decomposition template. Requires adapting the model wrapper and loading model/data before use; it is not a ready-to-run evaluator.

**Run:**

```bash
python transient/evaluation/physics/mass_balance_check.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
D = 0.1
N = 32
T_END = 0.6
N_T = 20
CHUNK = 4096
```

### `transient/evaluation/speed/time_analysis.py`

Benchmark transient prediction and numerical-solver runtimes at requested physical times using configured devices and repeat counts.

**Run:**

```bash
python transient/evaluation/speed/time_analysis.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
DEVICE = 'cpu'
MODEL_NAME = '32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual'
BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = BASE_DIR / 'saved_models' / f'{MODEL_NAME}.keras'
DATASET_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz'
SPLIT_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz'
RESULTS_DIR = BASE_DIR / 'results' / f'{MODEL_NAME}_time_analysis_{DEVICE}'
H = W = DEPTH = 32
SAMPLE_INDEX = 5
TARGET_TIMES = [0.05, 0.15, 0.3, 0.45, 0.6]
CHUNK_SIZES = [128, 256, 512, 1024, 2048]
N_REPEATS = 10
DIFFUSION_COEFFICIENT = 0.1
DT_SUB = 0.001
BC_MODE = 'mirror'
sample = {k: v[SAMPLE_INDEX:SAMPLE_INDEX + 1] for k, v in test_set.items()}
numerical_by_time = {r['Target time']: r for r in numerical_results}
```

### `transient/evaluation/speed/time_analysis_resolution.py`

Benchmark transient runtimes across spatial output resolutions.

**Run:**

```bash
python transient/evaluation/speed/time_analysis_resolution.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
MODEL_NAME = '32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual'
BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = BASE_DIR / 'saved_models' / f'{MODEL_NAME}.keras'
DATASET_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz'
SPLIT_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz'
RESULTS_DIR = BASE_DIR / 'results' / f'{MODEL_NAME}_spatial_runtime_cpu_128'
IC_GRID_SIZE = 32
SAMPLE_INDEX = 5
OUTPUT_GRID_SIZES = [128]
TARGET_TIMES = [0.6]
QUERY_CHUNK_SIZE = 2048
N_REPEATS = 10
DIFFUSION_COEFFICIENT = 0.1
BC_MODE = 'mirror'
DT_BY_GRID = {32: 0.001, 64: 0.0002, 128: 0.0001}
sample = {key: value[SAMPLE_INDEX:SAMPLE_INDEX + 1] for key, value in test_set.items()}
```

### `transient/evaluation/speed/time_analysis_pinto_cpu.py`

Benchmark transient PINTO on CPU only, with configured target times, output resolution, chunk size and repeat count.

**Run:**

```bash
python transient/evaluation/speed/time_analysis_pinto_cpu.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
model_name = '32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual'
BASE_DIR = Path(__file__).resolve().parents[3]
model_path = BASE_DIR / 'saved_models' / f'{model_name}.keras'
dataset_path = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz'
split_path = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz'
results_dir = BASE_DIR / 'results'
H = W = D = 32
sample_index = 1
target_times = [0.05, 0.15, 0.3, 0.45, 0.6]
query_chunk_size = 128
n_repeats = 10
sample = {key: value[sample_index:sample_index + 1] for key, value in test_set.items()}
prediction_path = results_dir / f'{model_name}_predictions' / f'{model_name}_sample_{sample_index}.npy'
```

### `transient/evaluation/speed/pinto_time_analysis_just_cpu.py`

Alternative local transient PINTO CPU benchmark; retains its own settings rather than being merged with the other CPU script.

**Run:**

```bash
python transient/evaluation/speed/pinto_time_analysis_just_cpu.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
model_name = '32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual'
BASE_DIR = Path(__file__).resolve().parents[3]
model_path = BASE_DIR / 'saved_models' / f'{model_name}.keras'
dataset_path = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz'
split_path = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz'
results_dir = BASE_DIR / 'results'
IC_GRID_SIZE = 32
H = W = D = 128
sample_index = 5
target_times = [0.6]
query_chunk_size = 2048
n_repeats = 1
sample = {key: value[sample_index:sample_index + 1] for key, value in test_set.items()}
```

### `transient/evaluation/speed/time_analysis_plottinggg.py`

Plot configured transient chunk-size and resolution runtime measurements; no inference.

**Run:**

```bash
python transient/evaluation/speed/time_analysis_plottinggg.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
USE_LOG_Y = True
SAVE_FIG = True
OUTPUT_DIR = Path('results')
chunk_sizes = np.array([128, 256, 512, 1024, 2048])
pinto_cpu_chunk = np.array([32.0, 20.2, 14.5, 11.8, 11.37])
pinto_gpu_chunk = np.array([4.88, 2.48, 1.33, 0.69, 0.44])
grid_sizes = np.array([32, 64, 128])
COLORS = {'numerical_cpu': '#3AC74D', 'pinto_cpu': '#11BCFF', 'pinto_gpu': '#3626E8'}
```

### `transient/plotting/plot_razlicne_resolucije.py`

Plot saved transient interpolation slices across resolutions at a configured time.

**Run:**

```bash
python transient/plotting/plot_razlicne_resolucije.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
RESULTS_DIR = Path('results/interpolation')
RESOLUTIONS = [24, 32, 48, 64, 96]
TIME_LABEL = '0.000'
FONT_TITLE = 18
FONT_TICKS = 15
SAVE_PNG = RESULTS_DIR / 'spatial_slices_t000.png'
SAVE_PDF = RESULTS_DIR / 'spatial_slices_t000.pdf'
COLORMAP = cmap_blue_cream
VMIN = 0.0
VMAX = max((np.max(slice_2d) for _, slice_2d in cases))
```

### `transient/evaluation/visualization/plot_napari_light_theme.py`

Render transient predictions, numerical reference and errors in Napari with a light theme; export images/montages from local arrays.

**Run:**

```bash
python transient/evaluation/visualization/plot_napari_light_theme.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
T = 60
H = W = D = 32
SHOW_VIEWER = False
model_path = 'napari_npy_data/32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual_sample_5.npy'
sample_at_t0 = np.load('napari_npy_data/32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual_gt_ic_sample_5.npy', allow_pickle=True)
times = np.linspace(0.0, 0.6, T)
time_indices = [0, 10, 30, 59]
model_name = Path(model_path).stem
n_timepoints = pred.shape[0]
selected_timesteps = [0, 15, 30, 45, 59]
base_dir = Path('napari_3d_exports')
individual_dir = base_dir / 'individual'
gt_dir = individual_dir / 'ground_truth'
pred_dir = individual_dir / 'prediction'
err_dir = individual_dir / 'absolute_error'
MAIN_COLORMAP = 'magma'
MAIN_COLORMAP_MPL = 'magma'
ERR_COLORMAP_MPL = colormaps['BuPu']
ERR_COLORMAP = Colormap(colors=ERR_COLORMAP_MPL(np.linspace(0, 1, 256)), name='RdBu_r_custom')
CAMERA_ANGLES = (45, 15, 100)
CAMERA_ZOOM = 15
RENDERING = 'attenuated_mip'
RENDER_DELAY = 0.1
TILE_WIDTH = 480
TILE_HEIGHT = 380
LEFT_MARGIN = 75
TOP_MARGIN = 65
RIGHT_MARGIN = 15
BOTTOM_MARGIN = 15
COLUMN_GAP = 0
ROW_GAP = 5
COLORBAR_WIDTH = 115
COLORBAR_GAP = 5
RIGHT_MARGIN = 15
FONT_TITLE_SIZE = 40
FONT_ROW_SIZE = 32
FONT_TILE_SIZE = 28
FONT_COLORBAR_SIZE = 20
BG_COLOR = (255, 255, 255)
TEXT_COLOR = 'black'
FONT_TITLE = load_font(FONT_TITLE_SIZE, bold=False)
FONT_ROW = load_font(FONT_ROW_SIZE, bold=False)
FONT_TILE = load_font(FONT_TILE_SIZE, bold=False)
montage_path = base_dir / f'YlOrRd_3row_3d_montage.png'
```

### `transient/evaluation/visualization/plot_spatial_interpolation.py`

Plot spatial interpolation accuracy at a selected time from the multigrid evaluation CSV.

**Run:**

```bash
python transient/evaluation/visualization/plot_spatial_interpolation.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
CSV_PATH = Path('napari_npy_data/interpolation/spatial_interpolation.csv')
OUTPUT_DIR = Path('results/spatial_interpolation_figures')
TARGET_TIME = 0.6
TRAIN_GRID = 32
FONT_TITLE = 17
FONT_LABEL = 15
FONT_TICKS = 13
```

### `transient/evaluation/visualization/mag_local_evaluation_napari_generalization.py`

Visualize transient generalization examples (multiple Gaussians and smooth noise) using local saved volumes and Napari.

**Run:**

```bash
python transient/evaluation/visualization/mag_local_evaluation_napari_generalization.py
```

**Arguments:** none. Edit the configuration in this file before running.

**In-file settings** (paths, device/data selection and/or plotting configuration):

```python
results_dir = Path('napari_npy_data') / '32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual_posplositev_na_ic'
time_indices = [0, 1, 3]
```

### `transient/legacy_2d/model.py`

Legacy 2D neural model construction utilities.

**Use as an imported module** (no command-line parser):

```python
import transient.legacy_2d.model
```

Public functions/classes and their parameters:

- `dense_mlp(x, units, name_prefix='mlp', activation='tanh')`
- `fourier_embedding(x, num_frequencies=16, scale=10.0, seed=None)`
- `build_pinto_model(embed_dim=64, num_heads=2)`
- `build_pinto_model_3d(embed_dim=64, num_heads=2)`

### `transient/legacy_2d/diffusion_2d.py`

Legacy 2D diffusion PDE definitions.

**Use as an imported module** (no command-line parser):

```python
import transient.legacy_2d.diffusion_2d
```

Public functions/classes and their parameters:

- `DiffusionPDE(self, D=0.1, weight_res=1.0, weight_ic=1.0, weight_bc=0.1, bc_eps=1e-06, bc_type='dirichlet', dirichlet_value=0.0, Nt=10, causal=False, causal_eps=40.0, image_shape=(32, 32))`

### `transient/legacy_2d/train_steps.py`

Legacy 2D training-step and loss implementation.

**Use as an imported module** (no command-line parser):

```python
import transient.legacy_2d.train_steps
```

Public functions/classes and their parameters:

- `PINTOTrainer(self, model, optimizer, pde: DiffusionPDE)`

### `transient/legacy_2d/train_diffusion.py`

Train the legacy 2D transient model with settings in the file.

**Run:**

```bash
python transient/legacy_2d/train_diffusion.py
```

**Arguments:** none. Edit the configuration in this file before running.

### `transient/legacy_2d/evaluate_results.py`

Evaluate and visualize the legacy 2D model.

**Run:**

```bash
python transient/legacy_2d/evaluate_results.py
```

**Arguments:** none. Edit the configuration in this file before running.

### `datasets.py`

Generate/load/split datasets; evaluate analytic Gaussian sources for steady-state training and evaluation.

**Use as an imported module** (no command-line parser):

```python
import datasets
```

Public functions/classes and their parameters:

- `make_gaussian_ic(H=32, W=32)`
- `make_gaussian_ic_3d(H=16, W=16, D=16)`
- `load_pinto_dataset(dataset_path, split_path)`
- `generate_small_dataset(batch_size=5, H=32, W=32, T=10)`
- `generate_small_dataset_3d(batch_size=5, H=16, W=16, D=16, T=10)`
- `evaluate_gaussian_source_3d(coords, source_params)`
- `generate_small_dataset_3d_steady_state(batch_size=5, H=16, W=16, D=16, seed=None)`
- `split_pinto_dataset(batch_np, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, save_path=None, seed=None)`
- `main()`

### `model_3d.py`

Shared Fourier embeddings and transient/steady-state model builders. Kept at the root for both models and saved-model compatibility.

**Use as an imported module** (no command-line parser):

```python
import model_3d
```

Public functions/classes and their parameters:

- `dense_mlp(x, units, name_prefix='mlp', activation='tanh')`
- `FourierEmbedding(self, num_frequencies=16, scale=10.0, seed=None, **kwargs)`
- `fourier_embedding(x, num_frequencies=16, scale=10.0, seed=None)`
- `build_pinto_model(embed_dim=64, num_heads=2)`
- `build_pinto_model_3d(embed_dim=64, num_heads=2)`
- `build_pinto_model_3d_steady_state(embed_dim=64, num_heads=2, seed=42)`

### `diffusion_3d.py`

Shared transient and steady-state PDE definitions and physical parameters.

**Use as an imported module** (no command-line parser):

```python
import diffusion_3d
```

Public functions/classes and their parameters:

- `SteadyStateDiffusionPDE(self, D, delta_a, weight_res=1.0, weight_bc=1.0, robin_beta=None)`
- `DiffusionPDE(self, D=0.1, weight_res=1.0, weight_ic=1.0, weight_bc=0.1, bc_eps=1e-06, bc_type='dirichlet', dirichlet_value=0.0, Nt=10, causal=False, causal_eps=40.0, image_shape=(32, 32, 32))`

### `train_steps_3d.py`

Shared transient and steady-state training steps and differentiable physics losses.

**Use as an imported module** (no command-line parser):

```python
import train_steps_3d
```

Public functions/classes and their parameters:

- `SteadyStatePINTOTrainer(self, model, optimizer, pde: SteadyStateDiffusionPDE)`
- `PINTOTrainer(self, model, optimizer, pde: DiffusionPDE)`

### `scripts/gpu_selection.py`

Shared runtime CPU/GPU selection helpers.

**Use as an imported module** (no command-line parser):

```python
import scripts.gpu_selection
```

Public functions/classes and their parameters:

- `inspect_gpus()`
- `blocking_gpu_processes(snapshot, uuid, own_pid=None)`
- `select_gpu(snapshot, requested, cap_mb)`
- `ensure_gpu_still_idle(chosen)`

### `scripts/pinto_derivatives.py`

Shared model-derivative helpers for physical diagnostics.

**Use as an imported module** (no command-line parser):

```python
import scripts.pinto_derivatives
```

Public functions/classes and their parameters:

- `make_derivative_function(model, ic_coords, ic_values)`

### `scripts/training_progress.py`

Shared training-progress and checkpoint/resume validation utilities.

**Use as an imported module** (no command-line parser):

```python
import scripts.training_progress
```

Public functions/classes and their parameters:

- `TrainingProgress(self)`
- `validate_resume_checkpoint(path)`

### `scripts/validation_sampling.py`

Shared reproducible validation spatial sampling utilities.

**Use as an imported module** (no command-line parser):

```python
import scripts.validation_sampling
```

Public functions/classes and their parameters:

- `make_validation_spatial_indices(image_shape, points_per_axis=2)`

## Notebooks

Launch from the repository root with `python -m jupyterlab`. Each notebook has an initial cell that locates the project root and restores existing relative data paths. Run that cell first. There are no CLI arguments; edit the settings cells. Existing outputs are preserved and may describe earlier runs.

### `transient/evaluation/notebooks/structured_evaluation.ipynb`

Transient test metrics, mass conservation, PDE/BC diagnostics and comparisons.

```bash
python -m jupyterlab transient/evaluation/notebooks/structured_evaluation.ipynb
```

### `transient/evaluation/notebooks/eval_3d_notebook.ipynb`

Transient prediction inspection, volume visualization and animation.

```bash
python -m jupyterlab transient/evaluation/notebooks/eval_3d_notebook.ipynb
```

### `transient/evaluation/notebooks/mag_local_evaluation.ipynb`

Local transient evaluation and visualization, including local saved volume inputs.

```bash
python -m jupyterlab transient/evaluation/notebooks/mag_local_evaluation.ipynb
```

## Interpretation and reproducibility

- MSE and MAE are absolute errors; relative L2 divides the error norm by the numerical-reference norm. Per-sample means differ from a pooled relative L2.
- The original 10 test cases and independent 100 cases retain their group and source IDs. Report the independent set separately when discussing generalization.
- Timing results depend on hardware, warm-up, repeats and chunk size. Do not mix timings from different machines without labeling them.
- Gaussian width sweeps fix peak amplitude, not total integrated source power.
- Plotting scripts may overwrite their named output figures. Timing and evaluation scripts may perform expensive computations; check their settings first.
- Moving files does not require retraining. The shared `model_3d.py` and its registered Fourier layer remain at the repository root.
