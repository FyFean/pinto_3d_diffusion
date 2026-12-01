"""Evaluate PINTO's temporal and spatial interpolation with a fixed 32^3 IC context.

Run from an environment with TensorFlow, NumPy, SciPy, pandas and Matplotlib.
Place this script next to saved_models/ and saved_dataset/.
"""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import os
# Uncomment BEFORE importing TensorFlow to force CPU. GPU is recommended for 64^3.
# os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from scipy.interpolate import RegularGridInterpolator

from datasets import load_pinto_dataset
from model_3d import FourierEmbedding
from transient.evaluation.accuracy.numerical_diffusion_solver import numerical_diffusion_solver

BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_NAME = '32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual'
MODEL_PATH = BASE_DIR / 'saved_models' / f'{MODEL_NAME}.keras'
DATASET_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz'
SPLIT_PATH = BASE_DIR / 'saved_dataset' / '32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz'
SAMPLE_INDEX = 8  # Index within test set (not global dataset ID), 5 smo ze testiral
OUTPUT_DIR = BASE_DIR / 'results' / f'{MODEL_NAME}_interpolation' / f'test_sample_{SAMPLE_INDEX}'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BASE_GRID = 32
SPATIAL_GRIDS = [24, 32, 48, 64, 96]  # Add 96 if runtime permits.
RUN_TEMPORAL = True  # Already completed; set True if needed.
CHUNK_SIZE = 1048  # Use a safe value established by your chunk-size benchmark.
D_DIFF = 0.1
BC_MODE = 'mirror'  # MUST match your validated reference solver.
DT_32 = 0.001
DT_64 = 0.0002  # Reference numerical timestep at 64^3.

def timestep_for_grid(n):
    """Scale dt with h^2, maintaining original dt choices at 32 and 64."""
    if n == BASE_GRID:
        dt = DT_32
    else:
        dt = min(DT_32, DT_64 * (63.0 / (n - 1)) ** 2)
    limit = (1.0 / (n - 1)) ** 2 / (6.0 * D_DIFF)
    if not dt < limit:
        raise ValueError(f"Unstable explicit Euler step: n={n}, dt={dt}, limit={limit}")
    return dt


# Evaluate all 60 original time coordinates and all 59 interval midpoints.
# Both sets cover the same physical interval [0, 0.6].
TIME_INTERVAL_INDICES = range(59)

# Set True to require GPU execution rather than silently falling back to CPU.
REQUIRE_GPU = True
# Evaluate spatial grids at the same physical times.
SPACE_TIMES = [0.0, 0.3, 0.6]

assert MODEL_PATH.is_file(), MODEL_PATH
assert DATASET_PATH.is_file(), DATASET_PATH
assert SPLIT_PATH.is_file(), SPLIT_PATH
_, _, test_set = load_pinto_dataset(str(DATASET_PATH), str(SPLIT_PATH))
sample = {k: v[SAMPLE_INDEX:SAMPLE_INDEX + 1] for k, v in test_set.items()}
model = tf.keras.models.load_model(
    str(MODEL_PATH),
    custom_objects={'PINTO>FourierEmbedding': FourierEmbedding},
    compile=False,
)
visible_gpus = tf.config.list_physical_devices('GPU')
print('Visible GPUs:', visible_gpus)
if REQUIRE_GPU and not visible_gpus:
    raise RuntimeError(
        'TensorFlow ne vidi GPU-ja. Preveri okolje, tensorflow-metal/CUDA in '
        'da CUDA_VISIBLE_DEVICES ni nastavljen na -1. '
        'Za namerno izvajanje na CPU nastavi REQUIRE_GPU = False.'
    )

ic_coords_np = np.asarray(sample['ic_coords'][0, :, :3], dtype=np.float64)
ic_values_np = np.asarray(sample['ic_values'][0, :, 0], dtype=np.float64)
assert len(ic_coords_np) == BASE_GRID ** 3

# Rebuild the initial condition on a canonical (x,y,z) grid, independent
# of the dataset's flattening/meshgrid convention.
axes = [np.unique(ic_coords_np[:, d]) for d in range(3)]
assert all(len(axis) == BASE_GRID for axis in axes), 'Unexpected IC coordinate grid'
ix = [np.searchsorted(axes[d], ic_coords_np[:, d]) for d in range(3)]
assert all(np.allclose(axes[d][ix[d]], ic_coords_np[:, d], atol=1e-6) for d in range(3))
ic_32 = np.empty((BASE_GRID,) * 3, dtype=np.float64)
ic_32[tuple(ix)] = ic_values_np
# Make sure the IC indices form a unique complete regular grid.
flat_positions = np.ravel_multi_index(tuple(ix), ic_32.shape)
assert np.unique(flat_positions).size == BASE_GRID ** 3, 'Duplicate IC coordinates'

ic_interpolator = RegularGridInterpolator(
    axes, ic_32, method='linear', bounds_error=True
)

ic_coords_tf = tf.convert_to_tensor(sample['ic_coords'], dtype=tf.float32)
ic_values_tf = tf.convert_to_tensor(sample['ic_values'], dtype=tf.float32)


def spatial_grid(n):
    """Full [0,1]^3 domain, n points along each axis, XYZ indexing."""
    xyz = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return np.stack(np.meshgrid(xyz, xyz, xyz, indexing='ij'), -1).reshape(-1, 3)


def pinto_volume(t, n):
    xyz = spatial_grid(n)
    out = np.empty((len(xyz),), dtype=np.float32)
    for start in range(0, len(xyz), CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, len(xyz))
        q = tf.convert_to_tensor(
            np.column_stack([
                xyz[start:end],
                np.full(end - start, float(t), dtype=np.float32)
            ])[None, ...], dtype=tf.float32
        )
        result = model([
            q[..., 0:1], q[..., 1:2], q[..., 2:3], q[..., 3:4],
            ic_coords_tf[..., 0:1], ic_coords_tf[..., 1:2],
            ic_coords_tf[..., 2:3], ic_coords_tf[..., 3:4],
            ic_values_tf,
        ], training=False)
        out[start:end] = np.asarray(result.numpy()).reshape(-1)
    return out.reshape((n, n, n))


def initial_condition(n):
    # At n=32 this reconstructs the same physical IC, reordered in XYZ format.
    return ic_interpolator(spatial_grid(n)).reshape((n, n, n))


def reference_volume(t, n):
    dt = timestep_for_grid(n)
    if t == 0:
        return initial_condition(n)
    sol = numerical_diffusion_solver(
        ic_img=initial_condition(n),
        times=[float(t)],
        dt_sub=dt,
        D=D_DIFF,
        bc_mode=BC_MODE,
    )
    return np.asarray(sol[0]).reshape((n, n, n))


def metrics(pred, gt):
    pred, gt = np.asarray(pred, dtype=np.float64), np.asarray(gt, dtype=np.float64)
    diff = pred - gt
    return {
        'MSE': float(np.mean(diff ** 2)),
        'Relative L2 (%)': float(100.0 * np.linalg.norm(diff.ravel()) /
                                 max(np.linalg.norm(gt.ravel()), 1e-15)),
    }


if RUN_TEMPORAL:
    # 1) Temporal interpolation: the entire [0, 0.6] interval.
    # Original times: 60, midpoint times: 59. Spatial queries remain 32^3.
    train_times = np.linspace(0.0, 0.6, 60, dtype=np.float64)
    mid_times = (train_times[:-1] + train_times[1:]) / 2.0

    # Keep every requested time in chronological order. Each original time is
    # measured only once (the last original point has no following midpoint).
    time_requests = sorted(
        [('Prvotna časovna mreža', float(t)) for t in train_times] +
        [('Vmesni čas', float(t)) for t in mid_times],
        key=lambda item: item[1],
    )
    assert len(time_requests) == 119
    print(f'Časovna evalvacija: {len(train_times)} prvotnih in '
          f'{len(mid_times)} vmesnih časov; t ∈ [0, 0.6].', flush=True)

    # For efficient reference computation, evolve the numerical solver once
    # through all requested times rather than restarting from t=0 for each time.
    # The reference solver must return one volume per requested time, in order.
    all_times = [t for _, t in time_requests]
    print('Računam numerične reference za vseh 119 časov ...', flush=True)
    all_references = numerical_diffusion_solver(
        ic_img=initial_condition(BASE_GRID),
        times=all_times,
        dt_sub=DT_32,
        D=D_DIFF,
        bc_mode=BC_MODE,
    )
    assert len(all_references) == len(time_requests), (
        'Numerični reševalnik ni vrnil enega volumna za vsak zahtevani čas.'
    )

    rows_time = []
    for i, ((kind, t), gt) in enumerate(zip(time_requests, all_references), start=1):
        print(f'Temporal [{i}/{len(time_requests)}]: {kind}, t={t:.6f}', flush=True)
        pred = pinto_volume(t, BASE_GRID)
        rows_time.append({'Type': kind, 'Time': t,
                          **metrics(pred, np.asarray(gt).reshape((BASE_GRID,) * 3))})

        # Progress survives even if the longer run is interrupted.
        if i % 10 == 0 or i == len(time_requests):
            pd.DataFrame(rows_time).to_csv(
                OUTPUT_DIR / 'temporal_interpolation.csv', index=False
            )

    df_time = pd.DataFrame(rows_time)
    df_time.to_csv(OUTPUT_DIR / 'temporal_interpolation.csv', index=False)
    print('\nTEMPORAL RESULTS\n', df_time.to_string(index=False))

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for kind, grp in df_time.groupby('Type'):
        grp = grp.sort_values('Time')
        axs[0].plot(grp['Time'], grp['MSE'], label=kind, linewidth=1.8)
        axs[1].plot(grp['Time'], grp['Relative L2 (%)'], label=kind, linewidth=1.8)
    for ax, ylabel in zip(axs, ['MSE', 'Relativna napaka L2 (%)']):
        ax.set(xlabel='Čas', ylabel=ylabel, xlim=(0.0, 0.6))
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'temporal_interpolation.png', dpi=250)
    plt.close(fig)

# 2) Spatial resolution study: keep 32^3 context; ONLY query grid changes.
rows_space = []
for t in SPACE_TIMES:
    for n in SPATIAL_GRIDS:
        print(f'Spatial: n={n}, t={t:.6f}, dt={timestep_for_grid(n):.7f}', flush=True)
        pred = pinto_volume(float(t), n)
        gt = reference_volume(float(t), n)
        rows_space.append({'Grid': f'{n}^3', 'Grid size': n, 'Time': float(t),
                           'Queries': n ** 3, 'Numerical dt': timestep_for_grid(n),
                           **metrics(pred, gt)})
        # Save one central slice for reproducibility, not all huge volumes.
        np.savez_compressed(
            OUTPUT_DIR / f'spatial_{n}cubed_t{t:.3f}.npz',
            prediction_slice=pred[:, :, n // 2],
            reference_slice=gt[:, :, n // 2],
            error_slice=np.abs(pred[:, :, n // 2] - gt[:, :, n // 2]),
            time=float(t),
            grid_size=n,
        )

df_space = pd.DataFrame(rows_space)
df_space.to_csv(OUTPUT_DIR / 'spatial_interpolation.csv', index=False)
print('\nSPATIAL RESULTS\n', df_space.to_string(index=False))

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for n, grp in df_space.groupby('Grid', sort=False):
    grp = grp.sort_values('Time')
    axs[0].plot(grp['Time'], grp['MSE'], 'o-', label=n)
    axs[1].plot(grp['Time'], grp['Relative L2 (%)'], 'o-', label=n)
for ax, ylabel in zip(axs, ['MSE', 'Relativna napaka L2 (%)']):
    ax.set(xlabel='Čas', ylabel=ylabel)
    ax.grid(alpha=0.25)
    ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / 'spatial_interpolation.png', dpi=250)
plt.close(fig)
print('\nResults saved in:', OUTPUT_DIR)
