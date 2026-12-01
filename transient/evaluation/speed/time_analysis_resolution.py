"""Benchmark single-time 3D diffusion: PINTO GPU vs. finite differences CPU.

For each output grid, both approaches produce ONE complete volume at TARGET_TIMES.
PINTO always conditions on the ORIGINAL 32^3 initial-condition tokens.
The CPU numerical solver starts from the same IC resampled to each output grid.

Run on the Windows GPU workstation from your repository directory:
    python time_analysis_spatial_resolution.py

Requires: numpy, pandas, matplotlib, scipy, tensorflow and local project modules.
Results are saved in results/<model_name>_spatial_runtime_gpu/.
"""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import os

# Select a GPU BEFORE importing tensorflow. The default targets workstation GPU 1;
# override with CUDA_VISIBLE_DEVICES in PowerShell if needed.
# os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without requiring a GUI window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.ndimage import map_coordinates

from transient.evaluation.accuracy.numerical_diffusion_solver import numerical_diffusion_solver
from datasets import load_pinto_dataset
from model_3d import FourierEmbedding


# ============================================================
# CONFIGURATION
# ============================================================
MODEL_NAME = "32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual"
BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = BASE_DIR / "saved_models" / f"{MODEL_NAME}.keras"
DATASET_PATH = BASE_DIR / "saved_dataset" / "32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz"
SPLIT_PATH = BASE_DIR / "saved_dataset" / "32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz"

RESULTS_DIR = BASE_DIR / "results" / f"{MODEL_NAME}_spatial_runtime_cpu_128"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IC_GRID_SIZE = 32
SAMPLE_INDEX = 5

OUTPUT_GRID_SIZES = [128]
TARGET_TIMES = [0.6]
QUERY_CHUNK_SIZE = 2048
N_REPEATS = 10

DIFFUSION_COEFFICIENT = 0.1
BC_MODE = "mirror"

DT_BY_GRID = {
    32: 0.001,
    64: 0.0002,
    128: 0.0001,
}

# ============================================================
# BENCHMARK UTILITIES
# ============================================================
def measure_runtime(fn, repeats):
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()  # PINTO .numpy() below synchronizes GPU computation.
        durations.append(time.perf_counter() - start)

    durations = np.asarray(durations, dtype=np.float64)
    return {
        "median_ms": float(np.median(durations) * 1000),
        "mean_ms": float(np.mean(durations) * 1000),
        "std_ms": float(np.std(durations) * 1000),
        "q25_ms": float(np.percentile(durations, 25) * 1000),
        "q75_ms": float(np.percentile(durations, 75) * 1000),
    }


def validate_dt(grid_size, dt):
    dx = 1.0 / (grid_size - 1)
    maximum = dx**2 / (6.0 * DIFFUSION_COEFFICIENT)
    if dt > maximum:
        raise ValueError(
            f"Unstable Euler step on {grid_size}^3: dt={dt} > {maximum:.8f}"
        )
    return maximum


def resample_ic(ic_32, grid_size):
    """Linear interpolation of the SAME 32^3 IC to the output grid.

    Interpolate at physical coordinates on [0,1]^3 (endpoints included).
    The three array axes are treated consistently with the original stored IC.
    """
    if grid_size == IC_GRID_SIZE:
        return ic_32.copy()

    source_idx = np.linspace(0.0, IC_GRID_SIZE - 1, grid_size, dtype=np.float64)
    a, b, c = np.meshgrid(source_idx, source_idx, source_idx, indexing="ij")
    new_ic = map_coordinates(
        ic_32, [a, b, c], order=1, mode="nearest", prefilter=False
    )
    return new_ic.astype(np.float32)


def make_query_coordinates(grid_size):
    """Same [0,1]^3 and same xy indexing/order as training queries."""
    axis = np.linspace(0, 1, grid_size, dtype=np.float32)
    xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="xy")
    return np.stack([xx, yy, zz], axis=-1).reshape(1, grid_size**3, 3)


# ============================================================
# LOAD MODEL AND FIXED INPUT CONDITION (NOT TIMED)
# ============================================================
gpus = tf.config.list_physical_devices("GPU")
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("TensorFlow visible GPUs:", gpus)
# if not gpus:
#     raise RuntimeError("TensorFlow sees no GPU. Check CUDA_VISIBLE_DEVICES and environment.")

# # Keep model/tensors on just ONE selected visible GPU.
# try:
#     tf.config.set_visible_devices(gpus[0], "GPU")
#     tf.config.experimental.set_memory_growth(gpus[0], True)
# except RuntimeError as exc:
#     raise RuntimeError("GPU was initialized before device configuration") from exc

# for file_path in (MODEL_PATH, DATASET_PATH, SPLIT_PATH):
#     if not file_path.is_file():
#         raise FileNotFoundError(file_path)

# _, _, test_set = load_pinto_dataset(str(DATASET_PATH), str(SPLIT_PATH))
# sample = {key: value[SAMPLE_INDEX:SAMPLE_INDEX + 1] for key, value in test_set.items()}

# with tf.device("/GPU:0"):
#     model = tf.keras.models.load_model(
#         str(MODEL_PATH),
#         custom_objects={"PINTO>FourierEmbedding": FourierEmbedding},
#         compile=False,
#     )
#     ic_coords = tf.convert_to_tensor(sample["ic_coords"], dtype=tf.float32)
#     ic_values = tf.convert_to_tensor(sample["ic_values"], dtype=tf.float32)

gpus = tf.config.list_physical_devices("GPU")
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("TensorFlow visible GPUs:", gpus)

if gpus:
    raise RuntimeError("CPU benchmark requested, but GPUs are still visible.")

for file_path in (MODEL_PATH, DATASET_PATH, SPLIT_PATH):
    if not file_path.is_file():
        raise FileNotFoundError(file_path)

_, _, test_set = load_pinto_dataset(str(DATASET_PATH), str(SPLIT_PATH))
sample = {
    key: value[SAMPLE_INDEX:SAMPLE_INDEX + 1]
    for key, value in test_set.items()
}

with tf.device("/CPU:0"):
    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects={"PINTO>FourierEmbedding": FourierEmbedding},
        compile=False,
    )

    ic_coords = tf.convert_to_tensor(sample["ic_coords"], dtype=tf.float32)
    ic_values = tf.convert_to_tensor(sample["ic_values"], dtype=tf.float32)


n_ic = IC_GRID_SIZE**3
assert ic_coords.shape[1] == n_ic and ic_values.shape[1] == n_ic
ic_32 = sample["ic_values"][0].reshape(IC_GRID_SIZE, IC_GRID_SIZE, IC_GRID_SIZE)

ic_inputs = [
    ic_coords[..., 0:1],
    ic_coords[..., 1:2],
    ic_coords[..., 2:3],
    ic_coords[..., 3:4],
    ic_values,
]

# Ensure 32^3 query ordering exactly matches the original dataset.
original_query_spatial = sample["query_coords"][:, :n_ic, :3].astype(np.float32)
assert np.allclose(original_query_spatial, make_query_coordinates(32)), (
    "New query coordinate ordering differs from training dataset."
)


def predict_pinto_at_time(t, grid_size, spatial_coords):
    n_queries = grid_size**3
    t_coords = np.full((1, n_queries, 1), t, dtype=np.float32)
    queries_np = np.concatenate((spatial_coords, t_coords), axis=-1)
    out = np.empty((n_queries, 1), dtype=np.float32)

    # with tf.device("/GPU:0"):
    with tf.device("/CPU:0"):
        queries = tf.convert_to_tensor(queries_np, dtype=tf.float32)
        for start in range(0, n_queries, QUERY_CHUNK_SIZE):
            end = min(start + QUERY_CHUNK_SIZE, n_queries)
            q = queries[:, start:end, :]
            prediction = model(
                [
                    q[..., 0:1],
                    q[..., 1:2],
                    q[..., 2:3],
                    q[..., 3:4],
                    *ic_inputs,
                ],
                training=False,
            )
            # Synchronize GPU work and include CPU transfer in benchmark.
            out[start:end] = prediction.numpy()[0]

    return out.reshape(grid_size, grid_size, grid_size)


def predict_numerically(t, initial_condition, dt_sub):
    """CPU SciPy implementation, restarted from t=0 for EACH measurement."""
    return numerical_diffusion_solver(
        ic_img=initial_condition,
        times=[float(t)],
        dt_sub=dt_sub,
        D=DIFFUSION_COEFFICIENT,
        bc_mode=BC_MODE,
    )[0]


# ============================================================
# RUN MEASUREMENTS
# ============================================================
rows = []
print(f"\nSample index {SAMPLE_INDEX}, original IC tokens: {n_ic}")
print(f"PINTO: GPU, chunk={QUERY_CHUNK_SIZE}; numerical solver: CPU")
print("Model loading, initial-condition interpolation, and setup are NOT timed.")

for grid_size in OUTPUT_GRID_SIZES:
    dt_sub = DT_BY_GRID[grid_size]
    dt_max = validate_dt(grid_size, dt_sub)
    grid_ic = resample_ic(ic_32, grid_size)
    spatial_coords = make_query_coordinates(grid_size)
    number_of_chunks = int(np.ceil(grid_size**3 / QUERY_CHUNK_SIZE))

    print(
        f"\n=== {grid_size}^3: queries={grid_size**3}, chunks={number_of_chunks}, "
        f"dt={dt_sub:g} (stability limit {dt_max:.6g}) ===",
        flush=True,
    )

    # Warm up each shape and both algorithms separately (not timed).
    print("Warm-up...", flush=True)
    _ = predict_pinto_at_time(TARGET_TIMES[-1], grid_size, spatial_coords)
    # _ = predict_numerically(TARGET_TIMES[0], grid_ic, dt_sub)

    for t in TARGET_TIMES:
        print(f"Measuring grid {grid_size}^3 at t={t:g}...", flush=True)
        # numerical_stats = measure_runtime(
        #     lambda t=t: predict_numerically(t, grid_ic, dt_sub), N_REPEATS
        # )
        pinto_stats = measure_runtime(
            lambda t=t: predict_pinto_at_time(t, grid_size, spatial_coords), N_REPEATS
        )

        # numerical_median = numerical_stats["median_ms"]
        pinto_median = pinto_stats["median_ms"]
        rows.append({
            "Sample index (test set)": SAMPLE_INDEX,
            "Output grid": grid_size,
            "Output points": grid_size**3,
            "IC tokens": n_ic,
            "Query chunk size": QUERY_CHUNK_SIZE,
            "Number of chunks": number_of_chunks,
            "Target time": float(t),
            "Numerical dt": dt_sub,
            "Euler steps (approx.)": int(np.ceil(t / dt_sub)),
            "Numerical device": "CPU",
            "PINTO device": "CPU",
            # "Numerical median (ms)": numerical_median,
            # "Numerical mean (ms)": numerical_stats["mean_ms"],
            # "Numerical std (ms)": numerical_stats["std_ms"],
            # "Numerical q25 (ms)": numerical_stats["q25_ms"],
            # "Numerical q75 (ms)": numerical_stats["q75_ms"],
            "PINTO median (ms)": pinto_median,
            "PINTO mean (ms)": pinto_stats["mean_ms"],
            "PINTO std (ms)": pinto_stats["std_ms"],
            "PINTO q25 (ms)": pinto_stats["q25_ms"],
            "PINTO q75 (ms)": pinto_stats["q75_ms"],

            # "Speedup (Numerical / PINTO)": numerical_median / pinto_median,
        })

        # Save after every measured (grid, time) pair.
        path = RESULTS_DIR / "spatial_runtime_benchmark.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        print(
            f"PINTO CPU: {pinto_median / 1000:.3f}s",
            flush=True,
        )

# ============================================================
# SUMMARY PLOT (ONE OR MULTIPLE TIME POINTS)
# ============================================================
# df = pd.DataFrame(rows)
# print("\nRESULTS:")
# print(df[[
#     "Output grid", "Target time", "Numerical dt",
#     "Numerical median (ms)", "PINTO median (ms)",
#     "Speedup (Numerical / PINTO)",
# ]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# if len(TARGET_TIMES) == 1:
#     grouped = df.sort_values("Output grid")
#     x = np.arange(len(grouped))
#     width = 0.36
#     fig, ax = plt.subplots(figsize=(7.5, 4.5))
#     ax.bar(
#         x - width / 2, grouped["Numerical median (ms)"] / 1000,
#         width, label="Numerični reševalnik (CPU)",
#     )
#     ax.bar(
#         x + width / 2, grouped["PINTO median (ms)"] / 1000,
#         width, label="PINTO (GPU)",
#     )
#     ax.set_xticks(x, [f"{n}³" for n in grouped["Output grid"]])
#     ax.set_title(f"Primerjava časa izvajanja pri t = {TARGET_TIMES[0]:g}")
#     ax.set_xlabel("Prostorska ločljivost")
#     ax.set_ylabel("Čas izvajanja (s)")
#     ax.grid(axis="y", alpha=0.25)
#     ax.legend()
# else:
#     fig, ax = plt.subplots(figsize=(8, 4.5))
#     for grid_size, group in df.groupby("Output grid", sort=True):
#         group = group.sort_values("Target time")
#         ax.plot(
#             group["Target time"], group["Numerical median (ms)"] / 1000,
#             "o--", label=f"Numerični CPU {grid_size}³",
#         )
#         ax.plot(
#             group["Target time"], group["PINTO median (ms)"] / 1000,
#             "o-", label=f"PINTO GPU {grid_size}³",
#         )
#     ax.set_xlabel("Zahtevani čas")
#     ax.set_ylabel("Čas izvajanja (s)")
#     ax.grid(alpha=0.25)
#     ax.legend()

# fig.tight_layout()
# fig.savefig(RESULTS_DIR / "spatial_runtime_benchmark.png", dpi=300, bbox_inches="tight")
# fig.savefig(RESULTS_DIR / "spatial_runtime_benchmark.pdf", bbox_inches="tight")
# plt.close(fig)
# print(f"\nDone. Results saved in: {RESULTS_DIR}")

# ============================================================
# SUMMARY AND PLOT — PINTO CPU ONLY
# ============================================================
df = pd.DataFrame(rows)

print("\nRESULTS:")
print(
    df[[
        "Output grid",
        "Target time",
        "Query chunk size",
        "PINTO median (ms)",
        "PINTO std (ms)",
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.bar(
    [f"{n}³" for n in df["Output grid"]],
    df["PINTO median (ms)"] / 1000,
    color="tab:orange",
    width=0.45,
)

ax.set_title(f"PINTO CPU pri t = {TARGET_TIMES[0]:g}")
ax.set_xlabel("Prostorska ločljivost")
ax.set_ylabel("Čas izvajanja (s)")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(
    RESULTS_DIR / "spatial_runtime_cpu.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

print(f"\nDone. Results saved in: {RESULTS_DIR}")
