
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.ndimage import gaussian_filter
from model_3d import FourierEmbedding

from numerical_diffusion_solver import numerical_diffusion_solver


# ============================================================
# CONFIGURATION
# ============================================================

model_name = "32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual"

model_path = Path("saved_models") / f"{model_name}.keras"

H = W = D = 32

times_ood = np.array([0.0, 0.1, 0.3, 0.6], dtype=np.float32)

query_chunk_size = 128

diffusion_coefficient = 0.1
dt_sub = 0.001

rng = np.random.default_rng(42)

results_dir = Path("results") / f"{model_name}_posplositev_na_ic"
results_dir.mkdir(parents=True, exist_ok=True)



# ============================================================
# GENERATE OUT-OF-DISTRIBUTION INITIAL CONDITIONS
# ============================================================

xs = np.linspace(0, 1, W, dtype=np.float32)
ys = np.linspace(0, 1, H, dtype=np.float32)
zs = np.linspace(0, 1, D, dtype=np.float32)

xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="xy")


def gaussian_3d(center, sigma):
    """Generate a 3D Gaussian with optional anisotropic widths."""

    if np.isscalar(sigma):
        sigma = (sigma, sigma, sigma)

    mux, muy, muz = center
    sx, sy, sz = sigma

    return np.exp(
        -0.5 * (
            ((xx - mux) / sx)**2
            + ((yy - muy) / sy)**2
            + ((zz - muz) / sz)**2
        )
    ).astype(np.float32)


# 1. Narrow Gaussian (outside training sigma range)
narrow_gaussian = gaussian_3d(
    center=(0.5, 0.5, 0.5),
    sigma=0.05
)

# 2. Two Gaussians
two_gaussians = (
    gaussian_3d((0.3, 0.3, 0.4), 0.12)
    + gaussian_3d((0.7, 0.7, 0.6), 0.12)
)

# 3. Three Gaussians - niso normalizirani to see kako performa (torej gre lahko nad 1)
three_gaussians = (
    gaussian_3d((0.25, 0.35, 0.4), 0.10)
    + gaussian_3d((0.7, 0.3, 0.6), 0.12)
    + gaussian_3d((0.5, 0.75, 0.5), 0.10)
)

# 4. Anisotropic Gaussian
anisotropic_gaussian = gaussian_3d(
    center=(0.5, 0.5, 0.5),
    sigma=(0.08, 0.22, 0.12)
)

# 5. Smooth random field (Perlin-like)
smooth_noise = gaussian_filter(
    rng.random((H, W, D)).astype(np.float32),
    sigma=4.0,
    mode="reflect"
)

smooth_noise = (
    (smooth_noise - smooth_noise.min())
    / (smooth_noise.max() - smooth_noise.min())
)

# Store all examples
ood_ics = {
    "Narrow Gaussian": narrow_gaussian,
    "Two Gaussians": two_gaussians,
    "Three Gaussians": three_gaussians,
    "Anisotropic Gaussian": anisotropic_gaussian,
    "Smooth noise": smooth_noise,
}

for name, ic in ood_ics.items():
    print(
        f"{name:22s} "
        f"min={ic.min():.4f} "
        f"max={ic.max():.4f} "
        f"mean={ic.mean():.4f}"
    )



# ============================================================
# VISUALIZE INITIAL CONDITIONS
# ============================================================

fig, axes = plt.subplots(1, len(ood_ics), figsize=(16, 3.5))

for ax, (name, ic) in zip(axes, ood_ics.items()):
    im = ax.imshow(
        ic[:, :, D // 2],
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    ax.set_title(name)
    ax.axis("off")

fig.colorbar(im, ax=axes, shrink=0.75, label="Concentration")

plt.show()


# ============================================================
# PREPARE COORDINATES
# ============================================================

spatial_coords = np.stack(
    [xx, yy, zz],
    axis=-1
).reshape(-1, 3)

n_spatial = H * W * D

# IC coordinates at t = 0
ic_coords_np = np.concatenate([spatial_coords, np.zeros((n_spatial, 1), dtype=np.float32)], axis=-1)[None, ...]

ic_coords = tf.convert_to_tensor(ic_coords_np)


# ============================================================
# LOAD MODEL
# ============================================================

model = tf.keras.models.load_model(
    model_path,
    custom_objects={"PINTO>FourierEmbedding": FourierEmbedding},
    compile=False
)



# ============================================================
# PINTO PREDICTION FOR CUSTOM IC
# ============================================================

def predict_pinto_ood(ic, target_times):

    ic_values = tf.convert_to_tensor(
        ic.reshape(1, n_spatial, 1),
        dtype=tf.float32
    )

    predictions = []

    for t in target_times:

        # Query entire spatial volume at time t
        query = np.concatenate(
            [
                spatial_coords,
                np.full((n_spatial, 1), t, dtype=np.float32)
            ],
            axis=-1
        )

        query = tf.convert_to_tensor(query[None, ...])

        pred_volume = np.empty(n_spatial, dtype=np.float32)

        for start in range(0, n_spatial, query_chunk_size):

            end = min(start + query_chunk_size, n_spatial)

            q_chunk = query[:, start:end, :]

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

            pred_volume[start:end] = pred_chunk.numpy()[0, :, 0]

        predictions.append(pred_volume.reshape(H, W, D))

    return np.stack(predictions, axis=0) #output ma obliko (len(target_times), H, W, D)




# ============================================================
# OOD EVALUATION — PINTO VS NUMERICAL SOLVER, gremo cez vse razlicne IC-je in napovedujemo 
# ============================================================

ood_results = {}

for name, ic in ood_ics.items():

    print(f"Evaluating: {name}")

    # Numerical reference solution
    gt = numerical_diffusion_solver(
        ic_img=ic,
        times=times_ood,
        dt_sub=dt_sub,
        D=diffusion_coefficient,
        bc_mode="nearest"
    )

    # PINTO prediction
    pred = predict_pinto_ood(ic, times_ood)

    # Save results in memory
    ood_results[name] = {
        "ic": ic,
        "gt": gt,
        "pred": pred,
    }

    # Save arrays for Napari
    np.savez_compressed(
        results_dir / f"{name.lower().replace(' ', '_')}.npz",
        ic=ic,
        gt=gt,
        pred=pred,
        times=times_ood
    )

print("\nOOD evaluation complete!")




# ============================================================
# OOD EVALUATION METRICS - izracunamo l2, mass loss, mse
# ============================================================

metric_rows = []

for name, data in ood_results.items():

    pred = data["pred"]
    gt = data["gt"]
    ic = data["ic"]

    # MSE at every evaluated timestep
    mse_per_t = np.mean(
        (pred - gt)**2,
        axis=(1, 2, 3)
    )

    # Relative L2 at every timestep
    relative_l2_per_t = (
        np.linalg.norm((pred - gt).reshape(len(times_ood), -1), axis=1)
        / np.linalg.norm(gt.reshape(len(times_ood), -1), axis=1)
    ) * 100

    # Relative mass drift (%)
    # Same discrete spatial weights for IC and predictions
    initial_mass = np.sum(ic, dtype=np.float64)

    predicted_mass = np.sum(pred, axis=(1, 2, 3), dtype=np.float64)

    mass_drift_per_t = (
        (predicted_mass - initial_mass) / initial_mass
    ) * 100

    for j, t in enumerate(times_ood):
        metric_rows.append({
            "IC type": name,
            "Time": t,
            "MSE": mse_per_t[j],
            "Relative L2 (%)": relative_l2_per_t[j],
            "Mass drift (%)": mass_drift_per_t[j],
        })

df_ood = pd.DataFrame(metric_rows)

display(df_ood.round(5))




# ============================================================
# COMPARE OOD PERFORMANCE, plottamo 
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

for name, group in df_ood.groupby("IC type", sort=False):

    axes[0].plot(
        group["Time"],
        group["MSE"],
        marker="o",
        label=name
    )

    axes[1].plot(
        group["Time"],
        group["Relative L2 (%)"],
        marker="o",
        label=name
    )

axes[0].set_title("OOD prediction MSE")
axes[0].set_ylabel("MSE")

axes[1].set_title("OOD relative L2 error")
axes[1].set_ylabel("Relative L2 (%)")

for ax in axes:
    ax.set_xlabel("Time")
    ax.grid(alpha=0.3)

axes[1].legend(bbox_to_anchor=(1.05, 1), loc="upper left")

plt.tight_layout()
plt.show()
