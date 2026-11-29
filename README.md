## Local Python environment (Apple silicon Mac)

The existing Mac environment was verified with TensorFlow 2.20.0 and Keras
3.12.0, including a small model training and validation step. Activate it
before running this project's scripts:

```bash
source "$HOME/Desktop/mag 2.letnik/Magisterska/pinto_public_repo/pinto_env/bin/activate"
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices())"
```

To create a separate environment with Python 3.11 once disk space is available:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.txt
```

This setup uses CPU TensorFlow; the optional Apple Metal GPU plugin is not installed.
The steady-state training entry point currently requires two GPUs at startup;
its device-selection block needs adapting before running that script on this Mac.

## Steady-state dataset (new, separate from transient training)

Generate source fields without time or initial-condition labels:

```python
import numpy as np
from datasets import generate_small_dataset_3d_steady_state, split_pinto_dataset

batch = generate_small_dataset_3d_steady_state(
    batch_size=40, H=32, W=32, D=32, seed=42,
)
np.savez("saved_dataset/steady_state_gaussian_sources.npz", **batch)
train_set, val_set, test_set = split_pinto_dataset(
    batch, seed=42,
    save_path="saved_dataset/steady_state_gaussian_sources_splits.npz",
)
```

Here `D` means grid depth, not the PDE diffusion coefficient. The source spans
the full grid; query points are interior only. Source values are stored only
once: `batch["source_values"][b, batch["query_source_indices"][b]]` selects S at
example b's query points. Subsample `query_source_indices` together with
`query_coords`. `source_params` stores center x/y/z, width, and peak amplitude
for analytical source evaluation at new points. `bc_normals` contains outward
unit normals at face samples excluding edges/corners.

These are source data, not solution labels. Use the new steady-state model
builder; the existing training scripts and `datasets.py` main still run the
transient problem. The steady-state trainer can now run individual steps:

```python
import tensorflow as tf
from model_3d import build_pinto_model_3d_steady_state
from diffusion_3d import SteadyStateDiffusionPDE
from train_steps_3d import SteadyStatePINTOTrainer

# Small demonstration batch; choose physical coefficients/scaling for your study.
small_batch = generate_small_dataset_3d_steady_state(batch_size=1, H=4, W=4, D=4, seed=42)
model = build_pinto_model_3d_steady_state(embed_dim=8, num_heads=2)
pde = SteadyStateDiffusionPDE(D=0.1, delta_a=0.01, robin_beta=0.2)
trainer = SteadyStatePINTOTrainer(model, tf.keras.optimizers.Adam(1e-4), pde)
batch_tf = {k: tf.convert_to_tensor(v) for k, v in small_batch.items()}
train_metrics = trainer.train_step(batch_tf)
val_metrics = trainer.val_step(batch_tf)  # demonstration only; use held-out sources for validation
```

Both methods return `loss`, `loss_res`, and `loss_bc`. The trainer uses all
supplied points and keeps source conditioning fixed when differentiating query
coordinates. For larger grids, subsample queries and boundary points using
the paired arrays described above.

Run the full steady-state epoch loop with:

```bash
python train_diffusion_3d_steady_state.py
```

Both single-source and multi-source runs now sample continuous interior/face
positions. For each training source, new query positions are generated each
update and S is evaluated analytically using that source's `source_params`.
Source keys/values stay fixed. Validation uses held-out sources with fixed
continuous positions, sampled once before the epoch loop. Imported datasets
must include Gaussian `source_params`; the old `sample_points` helper remains
available for grid-based experiments but is not selected by this entry point.
Saved `validation_points.npz` contains query/face coordinates and normals,
without `query_source_indices`, in both modes.

For a small workflow check:

```bash
python train_diffusion_3d_steady_state.py --epochs 2 --examples 10 --grid-size 4 --num-queries 3 --num-boundary 6 --embed-dim 8
```

Use `--help` for coefficients, loss weights, and sampling options. To load an
existing model for evaluation, keep using `load_model`: Fourier projections
are saved non-trainable weights and are restored with the model. New training
runs now seed the query Fourier embedding with `--seed` and the key embedding
with `--seed + 1`, making those projections repeatable between runs. Query and
key embeddings are intentionally distinct. Older saved models remain usable.
To load an
existing steady-state dataset, supply both `--dataset PATH` and `--splits PATH`.
Each run creates a unique directory under `saved_models/steady_state` containing
configuration, loss history, fixed validation points, and `best.keras` with
its best epoch/validation loss in `best.json`. Generated datasets and splits
are saved there too. `best.keras` is an inference/model-selection export;
Adam optimizer-state restoration is not implemented. Test sources are held out from
training and model selection. Physics losses alone do not measure solution error.

Continue training from a run's best saved model with:

```bash
python train_diffusion_3d_steady_state.py --resume-run saved_models/steady_state/run_YOUR_RUN_FOLDER --epochs 2000 --patience 2000
```

Here `--epochs 2000` means 2,000 ADDITIONAL epochs after the saved best epoch.
The model weights (including Fourier projections), dataset, splits, coefficients,
source mode, point counts, and fixed monitoring positions come from that run.
Omit those inherited settings from the command. `--learning-rate` may optionally
override the previous rate. A new output folder holds the continuation, inherited
history through the restored epoch, and the best model including the original
baseline; the parent folder is unchanged. This is weight-based continuation,
not exact optimizer/RNG restoration: Adam starts fresh, and a new reproducible
training sample sequence is used. Runs must have continuous sampling and include
`best.keras`, `best.json`, `history.json`, `config.json`, and
`validation_points.npz`, plus their saved dataset/split files. Evaluate the NEW
run folder after continuation using the usual evaluation command.

The independent steady-state numerical reference is now available:

```python
from numerical_steady_state_solver import numerical_steady_state_solver

# Match this shape to the H, W, D used when generating the dataset.
source_volume = batch["source_values"][0].reshape(32, 32, 32)
reference = numerical_steady_state_solver(
    source_volume, D=0.1, delta_a=0.01, robin_beta=0.2,
)
```

Use exactly the model run's recorded diffusion, absorption, and Robin
coefficients. Input/output ordering is `(H, W, Z)` on `[0,1]^3`, including
boundary nodes. The solver uses sparse finite differences with Robin ghost
samples eliminated, including contributions from all meeting faces at edges
and corners. It solves a linear system directly; no time steps or initial
condition are needed. Direct sparse solves can use substantial memory on
large grids. Model/reference comparison and plotting remain a separate step.

Check the solver with:

```bash
python -m unittest -v test_numerical_steady_state_solver.py
```

Visualize one generated Gaussian and its numerical solution with:

```bash
python visualize_steady_state_sample.py
```

The figure and full 3D arrays are saved under `results/steady_state_sample/`.
Add `--show` for an interactive window, or use `--diffusion`, `--absorption`,
`--robin-beta`, `--grid-size`, and `--seed` to change the example. The two rows
show the source and solution at matching slice positions, with separate color
scales. This example does not load a trained neural model.

Evaluate a trained steady-state model on one held-out test source:

For a diagnostic fit of just ONE source, start on a small grid:

```bash
python train_diffusion_3d_steady_state.py --single-source --grid-size 8 --epochs 500 --patience 500 --weight-res 1.0 --weight-bc 1.0
```

This mode generates one Gaussian and samples new continuous interior/face
positions each update. `--num-queries` and `--num-boundary` control the counts
(defaults 128 and 96); `--grid-size` controls the fixed source key/value grid.
Monitoring uses a separately sampled, fixed set of positions on the same
source. It checks spatial accuracy, not generalization to new sources.
There is no held-out source test set. Edges/corners remain excluded from
face sampling; continuous sampling does not add their constraints.
One epoch gives one optimizer update, whereas the 28-source run gave 28.
`zero_baseline.json` records the loss of predicting zero at the fixed monitoring
positions. Their coordinates/normals are stored in `validation_points.npz`;
continuous queries have no `query_source_indices`. Gaussian forcing is
evaluated analytically from `source_params`. Use the evaluation
command below to compare the fitted source with the numerical solver; in this
mode results go under `evaluation/single_source_fit/` and are labeled as a fit
diagnostic. For ordinary runs the evaluation uses a held-out test source.

```bash
python evaluate_steady_state.py saved_models/steady_state/run_YOUR_RUN_FOLDER
```

The script loads `best.keras` and its recorded coefficients, solves the same
source numerically, and predicts the entire grid in small chunks. It prints
relative L2, maximum absolute, and mean absolute errors. Results are saved
under the run's `evaluation/test_sample_0/` directory: `metrics.json`,
`volumes.npz`, and `comparison.png`. The plot shows matching source, reference,
prediction, and error slices; reference/prediction share their color scale.
Use `--sample-index 1` for the second test source and `--chunk-size 64` to
reduce prediction memory. This evaluates one source per invocation, not the
whole test set. Errors are relative to the finite-grid numerical reference.

1. you run this mac vesrion of code with pyhton environment that you created (ne conda) in sicer to activate it you run:
source ~/Desktop/mag\ 2.letnik/Magisterska/pinto_public_repo/pinto_env/bin/activate
you start training with (ni treba python3.10 ker mas ti ze python virtual env): 
python train_diffusion.py  


2. to generate a dataset, run dataset.py ONCE

3. verzije:
 - ti mas pr seb na kompu verzijo called PINTO_PUBLIC_REPO (old + new code kao za github optimized)
 - na windows kompu mas NEW_PINTO_GITHUB_CLEAN code k je sam ta novi pomembni filei iz maca
 - testing ce je ista koda, mas pa na macu v downloadsih NEW_PINTO_GITHUB_CLEAN k je ubisvtu copy paste windows kode za testiranje ce sta enaki. Vse isto razen  tf.** goes v  ops.** v fourier embeddingu
 - version k jo lhko postas na github je v downloadsih pod mapco called NEW_PINTO_GITHUB_CLEAN_tega_lahko_postas_na_github
 - version k je na macu k se uci se parameters weights ampk je ubistvu isti optimized NEW_PINTO je v mapci called PINTO_PUBLIC_REPO:
 /Users/petrakuralt/Desktop/mag 2.letnik/Magisterska/pinto_public_repo/pinto_solver/trainer.py
PINTO 3D DIFFUSION JE ZDJ NA GITHUBU CALLED pinto_2d BC I WAS HIGH IN UBISTVU BI MOGU BIT 3D BUT YEA

4. keras je api za tensorflow. 
tf version on mac: 2.20.0
keras version on mac: 3.12.0

tf version on windows event-horizont: 2.10.0
keras version on windows event-horizont: 2.10.0

you can call tf.linalg.matmul(x, B) on older keras versions, but not on new ones, you have to do ops.matmul(x, B)

tf version on windows event-horizont: 2.10.0
keras version on windows event-horizont: 2.10.0
tf version on windows event-horizont: 2.10.0
keras version on windows event-horizont: 2.10.0



5. da pozenes v sshju da ti ne crkne terminal. logga ti v train.log:
Start-Process powershell -ArgumentList '-NoProfile -Command "cd C:\Users\petra\Desktop\3d_diffusion_github\pinto_2d; python train_diffusion_3d.py *> train.log"' -WindowStyle Hidden


ker zdj runnajo v backgroundu jih mors izklopt!!!!! careful with this!:
- first check keri runnajo:
Get-CimInstance Win32_Process | Where-Object {$_.CommandLine -match "train_diffusion_3d.py"} | Select-Object ProcessId, Name, CommandLine

- nato kill them:
 Stop-Process -Id 123

-------------------------------------- 3d diffusion --------------------------------------------
- model_3d, diffusion_3d, train_diffusion_3d, train_steps_3d. run by train_diffusion_3d
- dataset loader rabi se load_dataset() funkcijo v 3d!!!!
- WE FIRST TRAIN WITHOUT CAUSAL TRAINING!!!
- ti mas zdj 8*8*8*10 koordinat kot input za attention, torej (W*H*Z*T, 4) veliko matriko query, key je (W*H*Z, 4) in values (W*H*Z, 1)



TODO:
- check kko se generira dataset in keri so training in keri test indexi
- how to correctly rescale
- do i need log scale, check
- you should scale ic na same scale kt je tvoj ceu sequenece


3d volume rendering tools (4d)
- slicer 3d (lhko allegendly delas s 4d podakti, medical data, ti mors sam exportat v pravem formatu)
- vpt but only one time sequnce
- open3d not sure ce ima za voxle al je sam za grid aka mesh

