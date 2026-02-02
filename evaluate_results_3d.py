import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy.ndimage import laplace
from matplotlib.gridspec import GridSpec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import time
import os



def diffuse_step(u, dt, D=0.1, bc_mode="nearest", cval=0.0):
    """
    One explicit diffusion step:
        u_{t+dt} = u_t + dt * D * Laplacian(u)
    """
    lap = laplace(u, mode=bc_mode, cval=cval)
    return u + dt * D * lap


def numerical_diffusion_solver(
    ic_img,
    times,
    dt_sub,
    D=0.1,
    bc_mode="nearest",
    cval=0.0,
):
    """
    Solve diffusion equation du/dt = D ∇²u
    using small substeps and return frames at requested times.
    """

    times = np.asarray(times, dtype=float)
    u = ic_img.astype(np.float32).copy()

    frames = []
    t_curr = 0.0
    save_idx = 0
    t_next = times[0]

    while t_curr < times[-1] - 1e-12:
        u = diffuse_step(u, dt_sub, D=D, bc_mode=bc_mode, cval=cval)
        t_curr += dt_sub

        if t_curr + 1e-12 >= t_next:
            frames.append(u.copy())
            save_idx += 1
            if save_idx < len(times):
                t_next = times[save_idx]
            else:
                break

    return np.stack(frames, axis=0)  # (T, H, W)




def extract_query_times(query_coords):
    """
    query_coords : (1, Nq, 3)
    returns sorted unique times (T,)
    """
    t_all = query_coords[0, :, 2].numpy()
    times = np.unique(t_all)
    return np.sort(times)






def plot_diffusion_with_numerical_and_error(
    model_path,
    dataset_path,
    split_indices_path,
    test_id=2,
    image_shape=(32, 32),
    dt_sub=1e-3,
    D=0.1,
    bc_mode="nearest",
    cval=0.0,
    cmap_u="viridis",
    cmap_err="magma",
):
    """
    Plot:
      Row 1: PINTO prediction
      Row 2: Numerical diffusion
      Row 3: |Error| (absolute difference)

    Also prints MSE per timestep.
    """

    print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))



    # ================= Load dataset =================
    data = np.load(dataset_path)
    batch = {k: data[k] for k in data.files}

    split = np.load(split_indices_path)
    idx_test = split["idx_test"]

    if test_id >= len(idx_test):
        raise ValueError("test_id out of range")

    orig_index = idx_test[test_id]
    print(f"📌 TEST sample #{test_id} (original idx {orig_index})")

    # ================= Load model =================
    model = tf.keras.models.load_model(model_path)

    # ================= Extract sample =================

    sample = {k: v[orig_index:orig_index+1] for k, v in batch.items()}
    sample = {k: tf.convert_to_tensor(v) for k, v in sample.items()}

    query_coords = sample["query_coords"]
    ic_coords    = sample["ic_coords"]
    ic_values    = sample["ic_values"]
    bc_coords    = sample["bc_coords"]

    # ================= PINTO prediction =================

    coords_all = tf.concat([query_coords, bc_coords], axis=1)

    u_all = model(
        [
            coords_all[..., 0:1],
            coords_all[..., 1:2],
            coords_all[..., 2:3],
            ic_coords[..., 0:1],
            ic_coords[..., 1:2],
            ic_coords[..., 2:3],
            ic_values,
        ],
        training=False,
    )

    Nq = query_coords.shape[1]
    H, W = image_shape

    u_pred = u_all[:, :Nq, :].numpy()

    # Extract times directly from query_coords
    times = np.unique(query_coords.numpy()[0, :, 2])
    times = np.sort(times)
    T = len(times)

    u_pred = u_pred.reshape(1, T, H, W)[0]  # (T,H,W)

    # ================= Numerical diffusion =================
    ic_img = ic_values.numpy().reshape(H, W)

    t0 = time.time()
    u_num = numerical_diffusion_solver(
        ic_img,
        times,
        dt_sub=dt_sub,
        D=D,
        bc_mode=bc_mode,
        cval=cval,
    )
    print(f"⏱ Numerical solver time: {time.time() - t0:.3f} s")

    # ================= Compute MSE =================
    mses = []
    for k in range(T):
        mse = float(np.mean((u_pred[k] - u_num[k]) ** 2))
        mses.append(mse)
        print(f"t={times[k]:.5f}  MSE = {mse:.6e}")

    print(f"\n📊 Avg MSE over {T} timesteps: {np.mean(mses):.6e}")

    # ================= Plot =================


    # sanity: IC from dataset vs first predicted frame
    plt.figure(figsize=(8,3))
    plt.subplot(1,3,1)
    plt.imshow(ic_img)
    plt.title("IC from dataset")
    plt.colorbar()

    plt.subplot(1,3,2)
    plt.imshow(u_pred[0])
    plt.title("PINTO t=0")
    plt.colorbar()

    plt.subplot(1,3,3)
    plt.imshow(np.abs(ic_img - u_pred[0]))
    plt.title("|IC - PINTO(t=0)|")
    plt.colorbar()
    plt.show()






    vmin = float(min(u_pred.min(), u_num.min()))
    vmax = float(max(u_pred.max(), u_num.max()))

    err_vals = np.abs(u_pred - u_num)
    err_vmin = 0.0
    err_vmax = float(err_vals.max())

    fig = plt.figure(figsize=(3 * T + 2.0, 9))
    gs = GridSpec(
        nrows=3,
        ncols=T + 1,
        width_ratios=[1] * T + [0.05],
        hspace=0.15,
        wspace=0.05,
        figure=fig,
    )

    axes = np.empty((3, T), dtype=object)
    for r in range(3):
        for c in range(T):
            axes[r, c] = fig.add_subplot(gs[r, c])

    for c in range(T):
        axes[0, c].imshow(u_pred[c], cmap=cmap_u, vmin=vmin, vmax=vmax)
        axes[0, c].set_title(f"PINTO t={times[c]:.3f}", fontsize=9)
        axes[0, c].axis("off")

        axes[1, c].imshow(u_num[c], cmap=cmap_u, vmin=vmin, vmax=vmax)
        axes[1, c].set_title(f"NUM t={times[c]:.3f}", fontsize=9)
        axes[1, c].axis("off")

        axes[2, c].imshow(err_vals[c], cmap=cmap_err, vmin=err_vmin, vmax=err_vmax)
        axes[2, c].set_title(f"|Err| t={times[c]:.3f}", fontsize=9)
        axes[2, c].axis("off")

    # -------- Colorbars --------
    sm_u = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap_u)
    sm_u.set_array([])

    sm_err = ScalarMappable(norm=Normalize(vmin=err_vmin, vmax=err_vmax), cmap=cmap_err)
    sm_err.set_array([])

    fig.colorbar(sm_u, cax=fig.add_subplot(gs[0, -1]))
    fig.colorbar(sm_u, cax=fig.add_subplot(gs[1, -1]))
    fig.colorbar(sm_err, cax=fig.add_subplot(gs[2, -1]))

    bc_label = "Neumann (nearest)" if bc_mode == "nearest" else f"Dirichlet (c={cval:g})"
    fig.suptitle(
        f"PINTO vs Numerical Diffusion + Error\n{model_path} | {bc_label}",
        fontsize=14,
        y=0.995,
    )

    plt.show()

# plot_diffusion_with_numerical_and_error(
#     model_path="saved_models/moja_rita.keras",
#     dataset_path="saved_dataset/full_dataset.npz",
#     split_indices_path="saved_dataset/pinto_split_indices.npz",
#     test_id=0,
#     image_shape=(8, 8),
#     dt_sub=1e-3,
#     D=0.1,
#     bc_mode="nearest",  # change to "constant" for Dirichlet
# )











def simple_3d_eval():
    # -------------------------
    # paths to 3d model
    # -------------------------
    model_path   = "saved_models/moja_rita_3d.keras"
    dataset_path = "saved_dataset/full_dataset_3d.npz"

    H = W = D = 8
    T = 10
    
    z_slice = D // 2   # middle slice

    # -------------------------
    # load dataset
    # -------------------------
    data = np.load(dataset_path)
    batch = {k: data[k] for k in data.files}

    # take FIRST TRAINING SAMPLE!!!!!!!
    sample = {k: v[:1] for k, v in batch.items()}

    query_coords = tf.convert_to_tensor(sample["query_coords"])
    ic_coords    = tf.convert_to_tensor(sample["ic_coords"])
    ic_values    = tf.convert_to_tensor(sample["ic_values"])
    bc_coords    = tf.convert_to_tensor(sample["bc_coords"])

    # -------------------------
    # load model 
    # -------------------------
    model = tf.keras.models.load_model(model_path)

    # -------------------------
    # forward pass
    # -------------------------
    coords_all = tf.concat([query_coords, bc_coords], axis=1)

    u_all = model(
        [
            coords_all[..., 0:1],  # x
            coords_all[..., 1:2],  # y
            coords_all[..., 2:3],  # z
            coords_all[..., 3:4],  # t
            ic_coords[..., 0:1],
            ic_coords[..., 1:2],
            ic_coords[..., 2:3],
            ic_coords[..., 3:4],
            ic_values,
        ],
        training=False,
    )

    # keep only interior predictions
    Nq = query_coords.shape[1]
    u_pred = u_all[:, :Nq, :].numpy()[0]  # (Nq, 1)

    # -------------------------
    # reshape to (T, D, H, W)
    # -------------------------
    u_pred = u_pred.reshape(T, D, H, W)

    u_t0   = u_pred[0,  z_slice]
    u_tend = u_pred[-1, z_slice]

    # -------------------------
    # plot
    # -------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(u_t0, cmap="viridis")
    axes[0].set_title("Prediction at t = 0 (mid-z slice)")
    axes[0].axis("off")

    axes[1].imshow(u_tend, cmap="viridis")
    axes[1].set_title("Prediction at t = final (mid-z slice)")
    axes[1].axis("off")

    plt.suptitle("3D PINTO Prediction – Training Sample 0")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    simple_3d_eval()


