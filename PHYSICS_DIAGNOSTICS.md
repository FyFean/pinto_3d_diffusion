# Existing-model diffusion diagnostics

This evaluates `32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual`.
It never trains, updates weights, or changes the architecture. Original dataset
IDs **1 and 18** map to test-split positions **4 and 2**.

## Run

```python
# Jupyter: import does not load TensorFlow, configure GPUs, or run evaluation.
from physics_diagnostics_3d import main
main([])
```

Alternatively:

```text
python physics_diagnostics_3d.py
python physics_diagnostics_3d.py --volumes-only
```

The default uses 1,024 reproducibly selected original-grid interior nodes,
1,024 uniformly random continuous interior points, 17×17 points on each face,
and all 60 saved times. Points stay fixed across time and samples. Derivatives
use chunks of eight queries and one GPU capped at 2 GB (CPU is also supported).
Memory is bounded, but AD with the full IC context can still take substantial time.

For **every original interior node**, use `--grid-points 0`. This evaluates all
30³ interior nodes per time, without including boundaries in the PDE average.
It is considerably slower. `--time-stride 10` provides a quick time-subsampled
check; endpoint times are always included. All actual settings and coordinates
are saved. A subset is explicitly a subset, not an exhaustive volume check.

Results go into `results/<model>_diagnostics/dataset_id_<id>_test_index_<idx>/`.
Existing predictions and model files are untouched. A rerun replaces diagnostic
files in that directory, so copy the directory to retain alternative settings.

## What to inspect

- **boundary_faces.png / .csv**: each outward normal derivative separately,
  pointwise and area-weighted MSE. High values mean zero-flux violations.
  Signed face integrals also show whether violations add or cancel in total mass.
  Edges belong to both incident faces; each face uses its own outward normal.
- **pde_original_grid.csv, pde_continuous.csv, pde_terms.png**: RMS `u_t`,
  `D Laplacian(u)`, and their difference. Matching magnitudes alone do not imply
  matching values; the residual tests that. The early-time panel zooms to t≤0.1.
  A grid/continuous discrepancy suggests inadequate spatial coverage but also
  depends on sample count and their different spatial distributions. Interior
  grid nodes exclude the outermost cells; continuous points include those regions.
- **pde_full_grid_fd.png / .csv**: independent finite-difference evaluation at
  *every* original interior node and all 58 central times, for prediction and
  numerical GT. It supplies a full-grid cross-check cheaply; stencil errors mean
  its values need not equal AD values. Exact temporal endpoints are excluded.
- **mass_budget.png / .csv**: for r = u_t − D Laplacian(u),
  `dM/dt = D integral_boundary(du/dn) + integral_volume(r)`.
  Boundary leakage and interior inconsistency both affect mass and can cancel.
  The Monte Carlo mean of the continuous residual estimates its volume integral
  on the unit cube. Standard errors and the Laplacian/flux quadrature gap expose
  integration uncertainty; a coarse estimate does not prove the cause.
- **spatial_comparison.png**: prediction, numerical GT, and absolute error near
  t=0, 0.3 and 0.6. Prediction and GT share one fixed concentration scale across
  all times. The slice passes through the initial peak; axes are physical x/y.
- **solution_and_mass.png, selected_times.csv, solution_over_time.csv**: full
  volume relative L2, MSE, extrema, negative fraction, trapezoidal mass, and mass
  error relative to the *true initial* mass. Initial bias is included. The
  numerical reference mass is shown separately to check reference conservation.
- **loss_balance_proxy.png / .csv**: raw evaluation losses multiplied by baseline
  weights `[3.5, 3000, 0.01]`. These are evaluation proxies, not recovered training
  losses or parameter-gradient norms. BC sampling and spatial/time sampling differ
  from training. The current training script's BC=0.1 belongs to the later run;
  it must not silently replace the baseline setting.

The original baseline log was recovered from the user's earlier attachment and
its actual raw/weighted losses are saved as `historical_losses.csv` and
`historical_losses.png` in the diagnostic root. Its provenance file records the
source, weights, and restored best checkpoint (epoch 1714). Only logged snapshots
are available; the exact best epoch is not one of those snapshots. The local
`train_diffusion_3d.log` contains only a GPU listing. For future logs use
`--training-log path/to/baseline.log`. A small weighted BC term suggests limited scalar contribution,
but does not establish weak optimizer gradients or justify increasing its weight.

## Reference and numerical safeguards

Saved full-volume `.npz` evaluations are reused when present. For older flattened
`.npy` predictions, the existing `numerical_diffusion_solver` regenerates GT using
the stored metric settings (`mirror`, D=0.1, substep 0.001). Dataset ICs and time
endpoints are checked. A small t=0 prediction check verifies that cached predictions
match the loaded model. This is a safeguard, not a full model fingerprint.

Coordinate derivatives are float32 AD with float64 aggregation. This is independent
of the finite-difference diagnostic on exported volumes. Summed-output AD is valid
for this PINTO because queries attend to fixed IC tokens, not to each other.
The implementation must change for an architecture with query self-attention.

Nonzero IC boundary gradients may make t=0 incompatible with zero-flux conditions.
Inspect positive-time residuals as well as the exact initial snapshot; an initial
spike alone cannot establish a training failure.

## Verification

```text
python -m unittest discover -s tests -p test_physics_diagnostics_3d.py
```

Manufactured solutions check first/second derivatives, all six outward normals,
the divergence theorem, an exact Neumann diffusion solution, and mass quadrature.
