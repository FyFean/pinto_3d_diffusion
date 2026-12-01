"""CPU-only copy of time_analysis.py for transient PINTO prediction timing.

Run in a fresh process: python time_analysis_pinto_cpu.py
Model loading and warm-up are excluded; query preparation, inference and
materializing the complete predicted volume are included, as in the original.
"""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1" # WE GO NA CPU PRIMERJAVO DELAT!!

import tensorflow as tf

# Also disables Metal GPUs on macOS; CUDA_VISIBLE_DEVICES alone does not.
tf.config.set_visible_devices([], "GPU")
print("Visible GPUs (must be empty):", tf.config.get_visible_devices("GPU"))


import time
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt

# Import from your existing modules:
from datasets import load_pinto_dataset

from model_3d import FourierEmbedding


# ============================================================
# CONFIGURATION
# ============================================================

model_name = "32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual"

BASE_DIR = Path(__file__).resolve().parents[3]

model_path = BASE_DIR / "saved_models" / f"{model_name}.keras"

dataset_path = BASE_DIR / "saved_dataset" / "32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz"

split_path = BASE_DIR / "saved_dataset" / "32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz"

results_dir = BASE_DIR / "results"
results_dir.mkdir(exist_ok=True)

print("Model exists:", model_path.is_file())
print("Dataset exists:", dataset_path.is_file())
print("Split exists:", split_path.is_file())
import zipfile

print("Model path:", model_path)
print("File exists:", model_path.is_file())
print("File size (MB):", model_path.stat().st_size / 1024**2)
print("Valid ZIP:", zipfile.is_zipfile(model_path))


print("TensorFlow:", tf.__version__)
print("Keras:", tf.keras.__version__)
IC_GRID_SIZE = 32
H = W = D = 128  # Output resolution; the IC context remains 32^3.

sample_index = 5

target_times = [0.60]

query_chunk_size = 2048
n_repeats = 1



# ============================================================
# LOAD MODEL AND SAMPLE
# ============================================================

_, _, test_set = load_pinto_dataset(dataset_path, split_path)

sample = {
    key: value[sample_index:sample_index + 1]
    for key, value in test_set.items()
}

model = tf.keras.models.load_model(
    str(model_path),
    custom_objects={"PINTO>FourierEmbedding": FourierEmbedding},
    compile=False
)

# Initial condition
ic_coords = tf.convert_to_tensor(
    sample["ic_coords"], dtype=tf.float32
)

ic_values = tf.convert_to_tensor(
    sample["ic_values"], dtype=tf.float32
)

ic_img = sample["ic_values"][0].reshape((IC_GRID_SIZE,) * 3)
assert ic_coords.shape[1] == IC_GRID_SIZE**3
assert ic_values.shape[1] == IC_GRID_SIZE**3

# Extract spatial coordinates from the first timestep.
# Assumes query coordinates are ordered time-first.
n_spatial = H * W * D

axis = np.linspace(0.0, 1.0, H, dtype=np.float32)
xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="xy")
query_spatial = np.stack([xx, yy, zz], axis=-1).reshape(1, n_spatial, 3)

print("Initial condition:", ic_img.shape)
print("Spatial queries:", query_spatial.shape)
print("Visible GPUs:", tf.config.get_visible_devices("GPU"))





# ============================================================
# PINTO SINGLE-TIME INFERENCE
# ============================================================

def predict_pinto_at_time(t):
    # Construct query coordinates (x, y, z, t)
    time_coords = np.full(
        (1, n_spatial, 1),
        t,
        dtype=np.float32
    )

    query_coords = tf.convert_to_tensor(
        np.concatenate([query_spatial, time_coords], axis=-1)
    )

    # Preallocate complete volume prediction
    u_pred = np.empty((n_spatial, 1), dtype=np.float32)

    for start in range(0, n_spatial, query_chunk_size):
        end = min(start + query_chunk_size, n_spatial)

        q_chunk = query_coords[:, start:end, :]

        pred_chunk = model(
            [
                q_chunk[..., 0:1],
                q_chunk[..., 1:2],
                q_chunk[..., 2:3],
                q_chunk[..., 3:4],
                ic_coords[..., 0:1],
                ic_coords[..., 1:2],
                ic_coords[..., 2:3],
                ic_coords[..., 3:4],
                ic_values,
            ],
            training=False,
        )

        # Materialize each prediction before the timing can finish.
        u_pred[start:end] = pred_chunk.numpy()[0]

    return u_pred.reshape(H, W, D)



# ============================================================
# BENCHMARK FUNCTIONS
# ============================================================

def measure_runtime(function, repeats=5):
    durations = []

    for _ in range(repeats):
        start = time.perf_counter()

        _ = function()

        duration = time.perf_counter() - start
        durations.append(duration)

    return np.median(durations), np.std(durations)


# ============================================================
# WARM-UP
# ============================================================

print("Warming up PINTO...")
_ = predict_pinto_at_time(target_times[0])

print("Warm-up complete.")


# ============================================================
# RUN BENCHMARK
# ============================================================

benchmark_results = []

for t in target_times:
    print(f"\nBenchmarking t = {t:.3f}")

    pinto_median, pinto_std = measure_runtime(
        lambda: predict_pinto_at_time(t),
        repeats=n_repeats
    )

    benchmark_results.append({
        "Target time": t,
        "Device": "CPU",
        "Output grid": H,
        "IC grid": IC_GRID_SIZE,
        "Query chunk size": query_chunk_size,
        "Repeats": n_repeats,
        "PINTO (ms)": pinto_median * 1000,
        "PINTO std (ms)": pinto_std * 1000,
    })

df_benchmark = pd.DataFrame(benchmark_results)

print("\nBENCHMARK RESULTS")
print(df_benchmark.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

df_benchmark.to_csv(
    results_dir / f"{model_name}_pinto_cpu_benchmark_{H}cubed.csv",
    index=False
)




# ============================================================
# VERIFY AGAINST SAVED PREDICTION
# ============================================================

if H == IC_GRID_SIZE:
    prediction_path = (
    results_dir
    / f"{model_name}_predictions"
    / f"{model_name}_sample_{sample_index}.npy"
)

    saved_prediction = np.load(prediction_path).reshape(
    60, H, W, D
)

# Compare at t=0, which is the first saved timestep
    new_prediction = predict_pinto_at_time(0.0)

    difference = new_prediction - saved_prediction[0]

    print("MSE:", np.mean(difference**2))
    print("Maximum absolute difference:", np.max(np.abs(difference)))
    print(
    "Close:",
    np.allclose(new_prediction, saved_prediction[0], rtol=1e-4, atol=1e-5)
    )
else:
    print("Skipping comparison against saved 32^3 predictions: output grid is", H)







fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    df_benchmark["Target time"],
    df_benchmark["PINTO (ms)"],
    "o-",
    linewidth=2,
    label="PINTO (CPE)"
)

ax.set_xlabel("Requested physical time")
ax.set_ylabel("Execution time (ms)")
ax.set_title(f"PINTO CPU prediction time — {H}³ output, {IC_GRID_SIZE}³ IC")
ax.grid(alpha=0.3)
ax.legend()

plt.tight_layout()
fig.savefig(results_dir / f"{model_name}_pinto_cpu_benchmark_{H}cubed.png", dpi=300,
            bbox_inches="tight")
plt.show()
