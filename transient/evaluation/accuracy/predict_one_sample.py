
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import os
import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm
### PREPISANA SKRIPTA IZ EVAL_3D_NOTEBOOK KI TI SHRANI SAMO PO ENO NAPOVED SAMPLE NAENKRAT 

### ARGUMENTI ZA POGANJAT: python eval_3d_piton.py --gpu 0 --idx 1

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "saved_models/32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual_bc_w_bigger_01.keras"
DATASET_PATH = "saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz"
SPLIT_PATH = "saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz"

H = W = D = 32
T = 60

DIFFUSION_COEFFICIENT = 0.1
DT_SUB = 1e-3
BC_MODE = "mirror"


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        choices=["0", "1"],
        help="Physical GPU index (0 or 1)"
    )

    parser.add_argument(
        "--idx",
        type=int,
        default=1,
        help="Sample index within the selected dataset split"
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "test"],
        help="Dataset split"
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=128,
        help="Number of query points per prediction chunk"
    )

    return parser.parse_args()


args = parse_arguments()


# ============================================================
# GPU CONFIGURATION
# Must happen BEFORE loading the model or initializing GPU
# ============================================================

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")

if not gpus:
    raise RuntimeError("No GPU available to TensorFlow.")

# Limit GPU memory to 2 GB
tf.config.set_logical_device_configuration(
    gpus[0],
    [
        tf.config.LogicalDeviceConfiguration(
            memory_limit=2048
        )
    ]
)

# Verify configuration
config = tf.config.get_logical_device_configuration(gpus[0])

print("Physical GPU selected:", args.gpu)
print("TensorFlow logical GPU:", tf.config.list_logical_devices("GPU"))
print("Configured memory limit (MB):", config[0].memory_limit)


# ============================================================
# PROJECT IMPORTS
# ============================================================

from datasets import load_pinto_dataset
from model_3d import FourierEmbedding
from transient.evaluation.accuracy.numerical_diffusion_solver import numerical_diffusion_solver


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

model_name = Path(MODEL_PATH).stem

results_dir = Path("results")

predictions_dir = results_dir / f"{model_name}_predictions"

predictions_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATASET AND SELECT SAMPLE
# ============================================================

train_set, val_set, test_set = load_pinto_dataset(
    DATASET_PATH,
    SPLIT_PATH
)

if args.split == "train":
    selected_set = train_set
else:
    selected_set = test_set

idx = args.idx

num_samples = selected_set["query_coords"].shape[0]

if not 0 <= idx < num_samples:
    raise ValueError(
        f"Sample index {idx} is invalid. "
        f"Valid indices: 0 to {num_samples - 1}"
    )

# Keep batch dimension
sample = {
    k: v[idx:idx + 1]
    for k, v in selected_set.items()
}

print(f"\nDataset split: {args.split}")
print(f"Selected sample: {idx}")
print(f"Total samples in split: {num_samples}")


# ============================================================
# PREPARE MODEL INPUTS
# ============================================================

query_coords = tf.convert_to_tensor(sample["query_coords"])
ic_coords = tf.convert_to_tensor(sample["ic_coords"])
ic_values = tf.convert_to_tensor(sample["ic_values"])

Nq = int(query_coords.shape[1])

if Nq != T * H * W * D:
    raise ValueError(
        f"Expected {T * H * W * D} query points, got {Nq}."
    )

print(f"Number of query points: {Nq}")
print(f"Query chunk size: {args.chunk_size}")


# ============================================================
# LOAD MODEL
# ============================================================

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "PINTO>FourierEmbedding": FourierEmbedding
    },
    compile=False
)

print("\nModel loaded successfully.")


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

def predict_in_chunks(
    model,
    query_coords,
    ic_coords,
    ic_values,
    chunk_size
):
    """
    Predict all query points in smaller chunks to limit
    GPU memory usage.

    Returns:
        u_pred: (Nq, 1)
    """

    Nq = int(query_coords.shape[1])

    # Allocate prediction array on CPU
    u_pred = np.empty((Nq, 1), dtype=np.float32)

    for start in tqdm(
        range(0, Nq, chunk_size),
        desc="Predicting"
    ):

        end = min(start + chunk_size, Nq)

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

        # Copy predictions directly to CPU
        u_pred[start:end] = pred_chunk.numpy()[0]

    return u_pred


u_pred = predict_in_chunks(
    model,
    query_coords,
    ic_coords,
    ic_values,
    chunk_size=args.chunk_size
)

print("Prediction complete:", u_pred.shape)


# ============================================================
# RESHAPE PREDICTIONS
# ============================================================

u_pred_4d = u_pred.reshape(T, H, W, D)

# Original initial condition
gt_ic = sample["ic_values"][0].reshape(H, W, D)

# Time coordinates
times = np.linspace(0.0, 0.6, T)


# ============================================================
# GENERATE NUMERICAL GROUND TRUTH
# ============================================================

u_gt_4d = numerical_diffusion_solver(
    ic_img=gt_ic,
    times=times,
    dt_sub=DT_SUB,
    D=DIFFUSION_COEFFICIENT,
    bc_mode=BC_MODE,
)

print("Numerical ground truth complete:", u_gt_4d.shape)


# ============================================================
# SAVE RESULTS
# ============================================================

# Preserve existing evaluation filenames for test samples.
# Prefix training samples to avoid overwriting test results.
if args.split == "test":
    filename = f"sample_{idx}.npz"
else:
    filename = f"train_sample_{idx}.npz"

save_path = predictions_dir / filename

np.savez_compressed(
    save_path,
    prediction=u_pred_4d,
    ground_truth=u_gt_4d,
    initial_condition=gt_ic,
    times=times,
)

print("\n========== RESULTS SAVED ==========")
print("File:", save_path)
print("Prediction shape:", u_pred_4d.shape)
print("Ground truth shape:", u_gt_4d.shape)
print("Initial condition shape:", gt_ic.shape)
print("===================================")