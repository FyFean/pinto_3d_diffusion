
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import os
from pathlib import Path

# Use physical GPU 1 (the second NVIDIA GPU)!!!!!!!!!!!!!!

which_gpu = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = which_gpu

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")

if not gpus:
    raise RuntimeError("No GPU available to TensorFlow.")

# Limit TensorFlow GPU memory to 4 GB.
tf.config.set_logical_device_configuration(
    gpus[0],
    [tf.config.LogicalDeviceConfiguration(memory_limit=4096)]
)
# Verify the configuration.
config = tf.config.get_logical_device_configuration(gpus[0])

print("********* Physical GPU selected:", which_gpu)
print("TensorFlow logical GPU:", tf.config.list_logical_devices("GPU"))
print("Configured memory limit (MB):", config[0].memory_limit)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import time
import os
from datasets import load_pinto_dataset
from transient.evaluation.accuracy.numerical_diffusion_solver import *
from model_3d import FourierEmbedding


def compute_l2_over_time(prediction, ground_truth):
    """
    Calculate L2 and relative L2 error for each timestep.

    Input shapes: (T, H, W, D)
    Output shapes: (T,)

    L2 error: magnitude of the prediction error.
    Relative L2: error relative to the magnitude of ground truth.
                 For example, 0.1 means 10% relative error. Also upper limit ni omejen.
    """

    prediction = np.asarray(prediction, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)

    if prediction.ndim != 4 or prediction.shape != ground_truth.shape:
        raise ValueError("Expected matching arrays of shape (T, H, W, D)")

    error = prediction - ground_truth

    # da izracunamo samo po spatial axes zato da dobimo error per timestep
    spatial_axes = (1, 2, 3)

    l2_error = np.sqrt(np.sum(error**2, axis=spatial_axes))

    # Calculate the L2 magnitude of the ground truth at each timestep.
    gt_l2_error = np.sqrt(np.sum(ground_truth**2, axis=spatial_axes))

    # Normalize the error by the magnitude of the ground truth.
    relative_l2 = np.zeros_like(l2_error)

    for t in range(len(l2_error)):
        if gt_l2_error[t] > 0:
            relative_l2[t] = l2_error[t] / gt_l2_error[t] # delimo z magnitude of gt
        elif l2_error[t] > 0:
            relative_l2[t] = np.inf # Ground truth is zero, but prediction has an error: Set relative L2 to infinity (division by zero).
        # Otherwise both are zero, so relative_l2[t] stays 0.

    return {
        "l2": l2_error,
        "relative_l2": relative_l2
    }




def compute_mass_drift_over_time(prediction, initial_condition, ground_truth):
    """
    Compute total mass and relative mass drift over time.

    prediction:        (T, H, W, D)
    initial_condition: (H, W, D)
    ground_truth:      (T, H, W, D)

    Mass drift = (mass(t) - initial_mass) / initial_mass

    Returns one mass and mass drift value per timestep.
    """

    prediction = np.asarray(prediction, dtype=np.float64)
    initial_condition = np.asarray(initial_condition, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)

    if prediction.ndim != 4 or prediction.shape != ground_truth.shape:
        raise ValueError("Prediction and ground truth must have matching (T, H, W, D) shapes.")

    if initial_condition.shape != prediction.shape[1:]:
        raise ValueError("Initial condition must have shape (H, W, D).")

    H, W, D = initial_condition.shape

    # Trapezoidal integration weights:
    # interior points have weight 1; boundary points have weight 0.5.
    weights_x = np.ones(H)
    weights_y = np.ones(W)
    weights_z = np.ones(D)

    for weights in (weights_x, weights_y, weights_z):
        weights[0] = 0.5
        weights[-1] = 0.5

    # Combine weights for the 3D volume.
    weights_3d = (
        weights_x[:, None, None]
        * weights_y[None, :, None]
        * weights_z[None, None, :]
    )

    # Grid spacing for the spatial domain [0, 1]^3.
    dx = 1.0 / (H - 1)
    dy = 1.0 / (W - 1)
    dz = 1.0 / (D - 1)

    voxel_volume = dx * dy * dz

    # Total initial mass.
    initial_mass = np.sum(
        initial_condition * weights_3d
    ) * voxel_volume

    # Total predicted and numerical mass at every timestep.
    predicted_mass = np.sum(
        prediction * weights_3d,
        axis=(1, 2, 3)
    ) * voxel_volume

    gt_mass = np.sum(
        ground_truth * weights_3d,
        axis=(1, 2, 3)
    ) * voxel_volume

    # Relative mass drift compared to the initial condition.
    if initial_mass == 0:
        raise ValueError("Initial mass is zero; relative mass drift is undefined.")

    predicted_drift = (predicted_mass - initial_mass) / initial_mass
    gt_drift = (gt_mass - initial_mass) / initial_mass

    return {
        "initial_mass": initial_mass,
        "predicted_mass": predicted_mass,
        "gt_mass": gt_mass,
        "predicted_drift": predicted_drift,
        "gt_drift": gt_drift
    }



#########################################################################################
##### tvoja mami je debela #####
#########################################################################################


model_path = "saved_models/32x32x32_dataset_t_do_06_60_timesteps_40_examples_CASUAL_2.keras"
dataset_path = "saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz"
split_path = "saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz"

# Create results folder if it doesn't exist.
results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)

# Use the model filename to identify the experiment.
model_name = Path(model_path).stem


# Folder for saving the actually predicted volumes
predictions_dir = results_dir / f"{model_name}_predictions"
predictions_dir.mkdir(parents=True, exist_ok=True)


T = 60
H = W = D = 32
query_chunk_size = 1024 #128

train_set, val_set, test_set = load_pinto_dataset(dataset_path, split_path)
model = tf.keras.models.load_model(
    model_path,
    custom_objects={"PINTO>FourierEmbedding": FourierEmbedding},
    compile=False,
)

#########################################################################################
##### COMPUTE MSE, MAE FOR ALL THE TEST SET SAMPLES, !!!! pazi da nastavis times array pravilno!!!! #####
#########################################################################################


times = np.linspace(0.0, 0.6, T)   # must match dataset times
dt_sub = 1e-3                      # choose stable substep
D_diff = 0.1
B = test_set["query_coords"].shape[0]
# B = 1 # POJDDI CEZ SAMO EN TEST SAMPLE ZAENKRAT!!

total_mae = 0.0
total_mse = 0.0
n_points_total = 0

# One small metrics dictionary per test sample; no full volumes retained.
results_by_sample = []

#loop though test samples
for idx in range(B):

    sample = {k: v[idx:idx+1] for k, v in test_set.items()} # da ohranimo batch dimenzijo, v[2:3] → (1, Nq, 4)

    query_coords = tf.convert_to_tensor(sample["query_coords"])
    ic_coords    = tf.convert_to_tensor(sample["ic_coords"])
    ic_values    = tf.convert_to_tensor(sample["ic_values"])

    Nq = int(query_coords.shape[1])  # derive this for the current sample
    # pred_chunks = []

    # Allocate result on CPU.
    u_pred = np.empty(Nq, dtype=np.float32)


    # loop through the volume in chunks of size query_chunk_size
    for start in range(0, Nq, query_chunk_size): # od 0 do Nq (torej 16*16*16*timesteps) s korakom query_chunk_size: 0, 4096, 8192
        end = min(start + query_chunk_size, Nq) # izracuna konec, zacne se na start torej npr 0, konca na Nq, ker ni nujno da se ravno equally porazdelijo po veckratnikih

        q_chunk = query_coords[:, start:end, :]   # (1, chunk, 4)

        chunk = model(
            [
                q_chunk[..., 0:1],   # x
                q_chunk[..., 1:2],   # y
                q_chunk[..., 2:3],   # z
                q_chunk[..., 3:4],   # t
                ic_coords[..., 0:1], # xic
                ic_coords[..., 1:2], # yic
                ic_coords[..., 2:3], # zic
                ic_coords[..., 3:4], # tic
                ic_values,           # uic
            ],
            training=False,
        )

        # pred_chunks.append(chunk)
        u_pred[start:end] = chunk.numpy()[0, :, 0]

    # u_pred = tf.concat(pred_chunks, axis=1)   # (1, Nq, 1)

    # u_pred = u_pred.numpy()[0,:,0]
    # reshape to space-time grid
    u_pred_4d = u_pred.reshape(T, H, W, D)


    reshaped_ic = sample["ic_values"][0].reshape(H, W, D)
    u_gt_4d = numerical_diffusion_solver(
        ic_img=reshaped_ic,
        times=times,
        dt_sub=dt_sub,
        D=D_diff,
        bc_mode="mirror", # nearest je za neumann, kao za trapezoidal integration pri mass driftu dela boljse ce je mirror
    )  # shape: (T, H, W, D)

    # Save predicted and numerical volumes for this test sample
    np.savez_compressed(
        predictions_dir / f"sample_{idx}.npz",
        prediction=u_pred_4d,
        ground_truth=u_gt_4d,
        initial_condition=reshaped_ic,
        times=times,
    )

    print(f"Saved predictions for sample {idx}")




    diff = u_pred_4d - u_gt_4d

    sample_mae = np.mean(np.abs(diff))
    sample_mse = np.mean(diff**2)

    # MSE and MAE for each timestep, shape (T,)
    mse_per_t = np.mean(diff**2, axis=(1, 2, 3))
    mae_per_t = np.mean(np.abs(diff), axis=(1, 2, 3))

    print(f"Sample {idx} → MAE: {sample_mae:.6f}, MSE: {sample_mse:.6f}")

    # Additional metrics: each array has one value for each timestep.
    l2_results = compute_l2_over_time(u_pred_4d, u_gt_4d)
    mass_results = compute_mass_drift_over_time(u_pred_4d, reshaped_ic, u_gt_4d)

    results_by_sample.append({
        "sample_index": idx,
        "mae": sample_mae,
        "mse": sample_mse,
        "mse_per_t": mse_per_t,
        "mae_per_t": mae_per_t,
        "l2": l2_results,
        "mass": mass_results,
    })


    total_mae += np.sum(np.abs(diff))
    total_mse += np.sum(diff**2)
    n_points_total += diff.size  # diff.size -> T*H*W*D za en sample


# izracunaj metrike cez ceu testset
mae = total_mae / n_points_total
mse = total_mse / n_points_total

# Shape: (B, T)
relative_l2_all = np.array([
    result["l2"]["relative_l2"]
    for result in results_by_sample
])

# Average across test examples per timestep -> (T,)
relative_l2_per_t = np.mean(relative_l2_all, axis=0)

# Average across all testset and timesteps -> scalar
relative_l2_mean = np.mean(relative_l2_all)

# Shape: (B, T)
mass_drift_all = np.array([
    result["mass"]["predicted_drift"]
    for result in results_by_sample
])

gt_mass_drift_all = np.array([
    result["mass"]["gt_drift"]
    for result in results_by_sample
])

# Average signed drift at each timestep za ceu testset
mean_mass_drift_per_t = np.mean(mass_drift_all, axis=0)

# Average absolute drift at each timestep, zato da nimamo recimo ce ma sample_a= 0.1 sample_b = -0.1 da ni pol mass drift = 0
mean_absolute_mass_drift_per_t = np.mean(
    np.abs(mass_drift_all), axis=0
)

# One scalar summarizing mass conservation across the test set.
mean_absolute_mass_drift = np.mean(np.abs(mass_drift_all))

# Shape (B, T)
mse_per_t_all = np.array([
    r["mse_per_t"] for r in results_by_sample
])

mae_per_t_all = np.array([
    r["mae_per_t"] for r in results_by_sample
])

# Test-set averages per timestep, shape (T,)
mean_mse_per_t = np.mean(mse_per_t_all, axis=0)
mean_mae_per_t = np.mean(mae_per_t_all, axis=0)


print("Mean absolute mass drift (%):", mean_absolute_mass_drift * 100)
print("Mean relative L2:", relative_l2_mean)
print("Mean relative L2 (%):", relative_l2_mean * 100)


print("---------------------------")
print("Testset MAE:", mae)
print("Testset MSE:", mse)



#########################################################################################
########## SAVE EVALUATION RESULTS ##########
#########################################################################################


import csv

# -------- Collect results from all test samples --------

sample_indices = np.array([r["sample_index"] for r in results_by_sample])
sample_mae = np.array([r["mae"] for r in results_by_sample])
sample_mse = np.array([r["mse"] for r in results_by_sample])

# Shape (B, T): each row corresponds to one test sample.
l2_all = np.array([r["l2"]["l2"] for r in results_by_sample])

predicted_mass_all = np.array([
    r["mass"]["predicted_mass"] for r in results_by_sample
])

gt_mass_all = np.array([
    r["mass"]["gt_mass"] for r in results_by_sample
])

initial_mass_all = np.array([
    r["mass"]["initial_mass"] for r in results_by_sample
])


# -------- Save everything to NumPy .npz --------

npz_path = results_dir / f"{model_name}_metrics.npz"

np.savez_compressed(
    npz_path,

    # Experiment settings
    times=times,
    image_shape=np.array([H, W, D]),
    diffusion_coefficient=D_diff,
    dt_sub=dt_sub,
    bc_mode="mirror",
    query_chunk_size=query_chunk_size,

    # Overall test-set metrics
    test_mae=mae,
    test_mse=mse,
    test_relative_l2=relative_l2_mean,
    test_absolute_mass_drift=mean_absolute_mass_drift,

    # Per-sample metrics
    sample_indices=sample_indices,
    sample_mae=sample_mae,
    sample_mse=sample_mse,
    sample_initial_mass=initial_mass_all,

    # Per-sample, per-timestep metrics (B, T)
    sample_l2=l2_all,
    sample_relative_l2=relative_l2_all,
    sample_predicted_mass=predicted_mass_all,
    sample_gt_mass=gt_mass_all,
    sample_predicted_mass_drift=mass_drift_all,
    sample_gt_mass_drift=gt_mass_drift_all,

    # Mean values at each timestep (T,)
    mean_relative_l2_per_t=relative_l2_per_t,
    mean_mass_drift_per_t=mean_mass_drift_per_t,
    mean_absolute_mass_drift_per_t=mean_absolute_mass_drift_per_t,
    # Per-sample, per-timestep metrics
    sample_mse_per_t=mse_per_t_all,
    sample_mae_per_t=mae_per_t_all,

    # Test-set averages per timestep
    mean_mse_per_t=mean_mse_per_t,
    mean_mae_per_t=mean_mae_per_t,

)


# -------- Save overall metrics to CSV --------
summary_path = results_dir / f"{model_name}_summary.csv"

with open(summary_path, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow(["Metric", "Value"])
    writer.writerow(["Model", model_name])
    writer.writerow(["Test samples", B])
    writer.writerow(["MSE", mse])
    writer.writerow(["MAE", mae])
    writer.writerow(["Mean relative L2 (%)", relative_l2_mean * 100])
    writer.writerow(["Mean absolute mass drift (%)", mean_absolute_mass_drift * 100])
    writer.writerow(["Diffusion coefficient", D_diff])
    writer.writerow(["Numerical dt", dt_sub])
    writer.writerow(["Boundary mode", "mirror"])

# -------- Save per-timestep results to CSV --------

per_timestep_path = results_dir / f"{model_name}_per_timestep.csv"

with open(per_timestep_path, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "sample_index",
        "time",
        "mse",
        "mae",
        "l2",
        "relative_l2",
        "relative_l2_percent",
        "initial_mass",
        "predicted_mass",
        "gt_mass",
        "predicted_mass_drift",
        "predicted_mass_drift_percent",
        "gt_mass_drift",
        "gt_mass_drift_percent",
    ])

    for b in range(B):
        for t in range(len(times)):
            writer.writerow([
                sample_indices[b],
                times[t],
                mse_per_t_all[b, t],
                mae_per_t_all[b, t],
                l2_all[b, t],
                relative_l2_all[b, t],
                relative_l2_all[b, t] * 100,
                initial_mass_all[b],
                predicted_mass_all[b, t],
                gt_mass_all[b, t],
                mass_drift_all[b, t],
                mass_drift_all[b, t] * 100,
                gt_mass_drift_all[b, t],
                gt_mass_drift_all[b, t] * 100,
            ])



print("\n========== RESULTS SAVED ==========")
print("NumPy:", npz_path)
print("Summary:", summary_path)
print("Per timestep:", per_timestep_path)
