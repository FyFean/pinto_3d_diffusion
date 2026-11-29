# Running PDE and boundary diagnostics locally

Use the existing TensorFlow environment from the repository root:

```bash
/Users/petrakuralt/pinto/bin/python compute_pde_bc_accuracy.py --device cpu --idx 1 --split test --step 8
```

The defaults are CPU, query chunks of four, step eight, and stored time indices
0, 30, 59 (approximately 0, 0.30508, 0.6). The index selects a position within
the split; the original dataset ID is printed and saved. All 32768 IC tokens
remain in each evaluation. Only the selected sample is loaded.

`--step` is a stride in original grid indices, not physical units. Each axis
contains indices `0, step, 2*step, ...` and always includes 31. Boundary face
groups exclude edges and corners, as in the original evaluator.

| Step | Interior PDE points per time | BC points per face per time |
|---:|---:|---:|
| 4 | 343 | 49 |
| 8 | 27 | 9 |
| 16 | 1 | 1 |

Larger steps cost less but provide coarser diagnostics. Residual MSEs are
arithmetic means of the sampled residual squares, preserving the earlier
evaluator's definition; they are not volume/surface quadrature estimates.

Preview the workload without importing TensorFlow or running inference:

```bash
/Users/petrakuralt/pinto/bin/python compute_pde_bc_accuracy.py --step 8 --dry-run
```

Choose different stored times or all 60:

```bash
/Users/petrakuralt/pinto/bin/python compute_pde_bc_accuracy.py --step 8 --time-indices 0 10 30 59
/Users/petrakuralt/pinto/bin/python compute_pde_bc_accuracy.py --step 8 --all-times
```

`--device auto` uses a detected TensorFlow GPU or falls back to CPU if none is
detected. CPU is the tested Mac configuration; GPU higher-order autodiff was
not tested. The old GPU-only 2 GB virtual-device setup has been removed.

Outputs default to `results/<model>_predictions/`, with the split, sample,
step, and time selection in the filename. Existing files are refused. Use a
fresh `--output-dir` to repeat an evaluation. Saved NPZs include raw residuals,
per-time/per-face MSEs, coordinates, grid step, time indices, dataset ID, and
split-local index. No training or model modifications occur.

Executed validation: six tests passed with
`/Users/petrakuralt/pinto/bin/python -m unittest -v test_compute_pde_bc_accuracy.py`.
A real CPU evaluation at step 16 and times 0, 30, 59 completed with finite
residuals and is saved in `prediction_analysis/physics_cpu_smoke_2026-11-16/`.
The step-8 dry run correctly reported 243 total query evaluations.
