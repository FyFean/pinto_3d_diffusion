"""Benchmark PINTO single-time inference at multiple query chunk sizes.

Run:
    python time_analysis.py

Set DEVICE to 'cpu' or 'gpu' below. Paths are relative to this script.
"""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import os

# Set this BEFORE importing TensorFlow (or any module that imports TensorFlow).
DEVICE = "cpu"  # "cpu" or "gpu"
if DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
elif DEVICE != "gpu":
    raise ValueError("DEVICE must be 'cpu' or 'gpu'")

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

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
RESULTS_DIR = BASE_DIR / "results" / f"{MODEL_NAME}_time_analysis_{DEVICE}"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

H = W = DEPTH = 32
SAMPLE_INDEX = 5   # Test-set index 1 is dataset ID 35 with your current split.
TARGET_TIMES = [0.05, 0.15, 0.30, 0.45, 0.60]
CHUNK_SIZES = [128, 256, 512, 1024, 2048]  # Add 1024 only if RAM/VRAM permits.
N_REPEATS = 10

DIFFUSION_COEFFICIENT = 0.1
DT_SUB = 0.001
BC_MODE = "mirror"  # Must match numerical reference-generation settings.


# ============================================================
# HELPERS
# ============================================================
def measure_runtime(fn, repeats):
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()  # PINTO's .numpy() below synchronizes any GPU work.
        durations.append(time.perf_counter() - start)

    durations = np.asarray(durations, dtype=np.float64)
    return {
        "median_ms": float(np.median(durations) * 1000),
        "mean_ms": float(np.mean(durations) * 1000),
        "std_ms": float(np.std(durations) * 1000),
        "q25_ms": float(np.percentile(durations, 25) * 1000),
        "q75_ms": float(np.percentile(durations, 75) * 1000),
    }


def save_csv(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved: {path}")


# ============================================================
# DEVICE CHECK
# ============================================================
gpus = tf.config.list_physical_devices("GPU")
print("Requested device:", DEVICE)
print("Visible GPUs:", gpus)
if DEVICE == "cpu" and gpus:
    raise RuntimeError("CPU benchmark requested, but GPUs are still visible. Restart Python.")
if DEVICE == "gpu" and not gpus:
    raise RuntimeError("GPU benchmark requested, but TensorFlow cannot see any GPU.")

for path in (MODEL_PATH, DATASET_PATH, SPLIT_PATH):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input file: {path}")


# ============================================================
# LOAD MODEL AND TEST SAMPLE (NOT TIMED)
# ============================================================
_, _, test_set = load_pinto_dataset(str(DATASET_PATH), str(SPLIT_PATH))
sample = {k: v[SAMPLE_INDEX:SAMPLE_INDEX + 1] for k, v in test_set.items()}
model = tf.keras.models.load_model(
    str(MODEL_PATH),
    custom_objects={"PINTO>FourierEmbedding": FourierEmbedding},
    compile=False,
)

n_spatial = H * W * DEPTH
ic_coords = tf.convert_to_tensor(sample["ic_coords"], dtype=tf.float32)
ic_values = tf.convert_to_tensor(sample["ic_values"], dtype=tf.float32)
ic_img = sample["ic_values"][0].reshape(H, W, DEPTH)

# Dataset stores all spatial positions for the first time slice first.
query_spatial = sample["query_coords"][:, :n_spatial, :3].astype(np.float32)
assert query_spatial.shape == (1, n_spatial, 3), query_spatial.shape

ic_inputs = [
    ic_coords[..., 0:1],
    ic_coords[..., 1:2],
    ic_coords[..., 2:3],
    ic_coords[..., 3:4],
    ic_values,
]


def predict_pinto_at_time(t, chunk_size):
    """Return a full 32^3 NumPy volume, with fixed 32^3 IC tokens."""
    time_coords = np.full((1, n_spatial, 1), t, dtype=np.float32)
    queries = tf.convert_to_tensor(
        np.concatenate((query_spatial, time_coords), axis=-1),
        dtype=tf.float32,
    )
    out = np.empty((n_spatial, 1), dtype=np.float32)

    for start in range(0, n_spatial, chunk_size):
        end = min(start + chunk_size, n_spatial)
        q = queries[:, start:end, :]
        pred = model(
            [
                q[..., 0:1],
                q[..., 1:2],
                q[..., 2:3],
                q[..., 3:4],
                *ic_inputs,
            ],
            training=False,
        )
        # Materialize output before stopping the timer (also synchronizes GPU).
        out[start:end] = pred.numpy()[0]

    return out.reshape(H, W, DEPTH)


def predict_numerically(t):
    """Restart from the same IC at t=0, advance to ONE requested time."""
    return numerical_diffusion_solver(
        ic_img=ic_img,
        times=[float(t)],
        dt_sub=DT_SUB,
        D=DIFFUSION_COEFFICIENT,
        bc_mode=BC_MODE,
    )[0]


# ============================================================
# WARM-UP AND NUMERICAL BENCHMARK (ONCE PER TARGET TIME)
# ============================================================
print("\nWarming up the numerical solver...")
predict_numerically(TARGET_TIMES[0])

numerical_results = []
for t in TARGET_TIMES:
    print(f"Numerical benchmark at t={t:.3f}", flush=True)
    stats = measure_runtime(lambda t=t: predict_numerically(t), N_REPEATS)
    numerical_results.append({
        "Target time": t,
        "Euler steps (approx.)": int(np.ceil(t / DT_SUB)),
        "Numerical median (ms)": stats["median_ms"],
        "Numerical mean (ms)": stats["mean_ms"],
        "Numerical std (ms)": stats["std_ms"],
        "Numerical q25 (ms)": stats["q25_ms"],
        "Numerical q75 (ms)": stats["q75_ms"],
    })

save_csv(numerical_results, RESULTS_DIR / "numerical_benchmark.csv")
numerical_by_time = {r["Target time"]: r for r in numerical_results}


# ============================================================
# PINTO BENCHMARK FOR EVERY CHUNK SIZE AND TARGET TIME
# ============================================================
all_rows = []
reference_prediction = None
verification_t = TARGET_TIMES[-1]

for chunk_size in CHUNK_SIZES:
    print(f"\n=== Chunk size {chunk_size} ({int(np.ceil(n_spatial / chunk_size))} chunks) ===", flush=True)

    # First call with this shape isn't included in the timing.
    warmup_prediction = predict_pinto_at_time(verification_t, chunk_size)
    if reference_prediction is None:
        reference_prediction = warmup_prediction
        max_abs_diff = 0.0
        mse_diff = 0.0
    else:
        delta = warmup_prediction - reference_prediction
        max_abs_diff = float(np.max(np.abs(delta)))
        mse_diff = float(np.mean(delta ** 2))
    print(f"Consistency vs. first chunk: max |diff| = {max_abs_diff:.6g}, MSE = {mse_diff:.6g}")

    chunk_rows = []
    for t in TARGET_TIMES:
        print(f"  PINTO at t={t:.3f}", flush=True)
        stats = measure_runtime(
            lambda t=t, chunk_size=chunk_size: predict_pinto_at_time(t, chunk_size),
            N_REPEATS,
        )
        numerical = numerical_by_time[t]
        row = {
            "Device": DEVICE,
            "Sample index (test set)": SAMPLE_INDEX,
            "Chunk size": chunk_size,
            "Number of chunks": int(np.ceil(n_spatial / chunk_size)),
            "Target time": t,
            "Euler steps (approx.)": numerical["Euler steps (approx.)"],
            "Numerical median (ms)": numerical["Numerical median (ms)"],
            "Numerical std (ms)": numerical["Numerical std (ms)"],
            "PINTO median (ms)": stats["median_ms"],
            "PINTO mean (ms)": stats["mean_ms"],
            "PINTO std (ms)": stats["std_ms"],
            "PINTO q25 (ms)": stats["q25_ms"],
            "PINTO q75 (ms)": stats["q75_ms"],
            "Speedup (Numerical / PINTO)": (
                numerical["Numerical median (ms)"] / stats["median_ms"]
            ),
            "Max abs diff vs first chunk": max_abs_diff,
            "MSE vs first chunk": mse_diff,
        }
        chunk_rows.append(row)
        all_rows.append(row)

        # Checkpoint all accumulated measurements even if a later chunk runs out of memory.
        pd.DataFrame(all_rows).to_csv(RESULTS_DIR / "all_chunk_sizes.csv", index=False)

    save_csv(chunk_rows, RESULTS_DIR / f"chunk_{chunk_size}_benchmark.csv")


# ============================================================
# SUMMARY AND PLOT
# ============================================================
df = pd.DataFrame(all_rows)
print("\nALL RESULTS:")
print(df[[
    "Chunk size", "Target time", "Numerical median (ms)",
    "PINTO median (ms)", "Speedup (Numerical / PINTO)",
]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(
    [r["Target time"] for r in numerical_results],
    [r["Numerical median (ms)"] / 1000 for r in numerical_results],
    "o--", linewidth=2, label="Numerical solver (CPU)",
)
for chunk_size, group in df.groupby("Chunk size", sort=True):
    group = group.sort_values("Target time")
    ax.plot(
        group["Target time"],
        group["PINTO median (ms)"] / 1000,
        "o-", linewidth=1.7, label=f"PINTO {DEVICE.upper()}, chunk {chunk_size}",
    )
ax.set_xlabel("Requested physical time")
ax.set_ylabel("Time to compute one 32³ volume (s)")
ax.set_title(f"Single-time inference benchmark ({DEVICE.upper()})")
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "runtime_by_time_and_chunk.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Compare chunk sizes at the largest requested physical time.
last_t = TARGET_TIMES[-1]
last_rows = df[np.isclose(df["Target time"], last_t)].sort_values("Chunk size")
fig, ax = plt.subplots(figsize=(8, 5))
ax.errorbar(
    last_rows["Chunk size"],
    last_rows["PINTO median (ms)"] / 1000,
    yerr=last_rows["PINTO std (ms)"] / 1000,
    marker="o", capsize=4,
)
ax.set_xticks(CHUNK_SIZES)
ax.set_xlabel("Query chunk size")
ax.set_ylabel("PINTO inference time (s)")
ax.set_title(f"Chunk-size comparison at t={last_t:g} ({DEVICE.upper()})")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "runtime_by_chunk.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"\nDone. Results saved in: {RESULTS_DIR}")
