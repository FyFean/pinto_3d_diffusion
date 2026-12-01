
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy.ndimage import laplace
from matplotlib.gridspec import GridSpec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import time
import os
from datasets import load_pinto_dataset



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

#     batch_np = {
        # "ic_coords":    (B, ...),
        # "ic_values":    (B, ...),
        # "query_coords": (B, ...),
        # "bc_coords":    (B, ...),
#     }
# NAS DATASET QUERY POINT SO T*H*W*D 


    

    model_path   = "saved_models/moja_rita_3d.keras"
    dataset_path = "saved_dataset/full_dataset_3d.npz"
    split_path   = "saved_dataset/pinto_split_indices_3d.npz"

    H = W = D = 8
    T = 10

    # based on randomly shuffled indicies of training and test set, zdj extractamo te indices
    train_set, val_set, test_set = load_pinto_dataset( dataset_path, split_path )

    # take the inx-th example of the test set
    idx = 2
    sample = {k: v[idx:idx+1] for k, v in test_set.items()}


    query_coords = tf.convert_to_tensor(sample["query_coords"])
    ic_coords    = tf.convert_to_tensor(sample["ic_coords"])
    ic_values    = tf.convert_to_tensor(sample["ic_values"])
    bc_coords    = tf.convert_to_tensor(sample["bc_coords"])



    model = tf.keras.models.load_model(model_path)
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


######################### PLOT STATIC 2D SLICES FOR IC, 3 rows: PRED, GT, ERROR #######################

    print("u_pred.shape:", u_pred.shape)
    print("u_pred[0].shape:", u_pred[0].shape)

    # preditcion je se vedno v T*H*W*D zato reshapamo v (T, H, W, D) in vzamemo prediction od IC to compare
    u_pred_4d = u_pred[:, 0].reshape(T, H, W, D)
    u_pred_t0 = u_pred_4d[0]   # (H, W, D)

    # ground truth IC
    u_ic = sample["ic_values"][0].reshape(H, W, D)

    # compute error absolute one
    error = np.abs(u_pred_t0 - u_ic)

    # shared color scale
    z_slices = [0, 1, 2, 3, 4, 5, 6, 7]

    vmin = min(u_ic.min(), u_pred_t0.min())
    vmax = max(u_ic.max(), u_pred_t0.max())

    # Row 0 → Prediction
    # Row 1 → Ground truth (IC)
    # Row 3 → Absolute error
    fig, axes = plt.subplots(
        3, len(z_slices),
        figsize=(3 * len(z_slices), 9)
    )

    for j, z in enumerate(z_slices):

        # Row 0: Prediction
        im_pred = axes[0, j].imshow(
            u_pred_t0[:, :, z],
            cmap="viridis",
            vmin=vmin,
            vmax=vmax
        )
        axes[0, j].set_title(f"z = {z}")
        axes[0, j].axis("off")

        # Row 1: Ground truth / IC
        im_gt = axes[1, j].imshow(
            u_ic[:, :, z],
            cmap="viridis",
            vmin=vmin,
            vmax=vmax
        )
        axes[1, j].axis("off")

        # Row 2: Absolute error
        im_err = axes[2, j].imshow(
            error[:, :, z],
            cmap="magma"
        )
        axes[2, j].axis("off")

    # Row labels (cleaner than repeating titles)
    axes[0, 0].set_ylabel("Prediction", fontsize=12)
    axes[1, 0].set_ylabel("IC / Ground Truth", fontsize=12)
    axes[2, 0].set_ylabel("|Error|", fontsize=12)


    # Colorbars za prve dva grafa si delita istiga
    fig.colorbar(
        im_pred,
        ax=axes[0:2, :].ravel().tolist(),
        shrink=0.8,
        label="u value"
    )

    # colorbar za error graph
    fig.colorbar(
        im_err,
        ax=axes[2, :].ravel().tolist(),
        shrink=0.8,
        label="|u_pred - u_ic|"
    )

    plt.suptitle("Prediction vs IC vs Error at t = 0 (by z-slice)")
    # plt.tight_layout()
    plt.show()




######################### PLOT ANIMATED IN TIME 2D SLICES, 3 rows: PRED, GT, ERROR #######################
    # compute numerical evolution, can use same funcion as for 2d ker laplac dela v katerikoli dimenziji
    import matplotlib.animation as animation

    times = np.linspace(0.0, 0.1, T)   # must match dataset times
    dt_sub = 1e-3                      # choose stable substep
    D_diff = 0.1

    u_gt_4d = numerical_diffusion_solver(
        ic_img=u_ic,
        times=times,
        dt_sub=dt_sub,
        D=D_diff,
        bc_mode="nearest", # nearest je za neumann
    )  # shape: (T, H, W, D)

    # error array over time
    error_4d = np.abs(u_pred_4d - u_gt_4d)  # (T, H, W, D)


    vmin = min(u_pred_4d.min(), u_gt_4d.min())
    vmax = max(u_pred_4d.max(), u_gt_4d.max())

    print("min u_pred_4d: ", u_pred_4d.min())
    print("min u_gt_4d: ", u_gt_4d.min())

    print("max u_pred_4d: ", u_pred_4d.max())
    print("max u_gt_4d: ", u_gt_4d.max())

    print("vmin: ", vmin)
    print("vmax ", vmax)







    
    fig, axes = plt.subplots(
        3, len(z_slices),
        figsize=(3 * len(z_slices), 9)
    )

    pred_ims = []
    gt_ims   = []
    err_ims  = []   

    for j, z in enumerate(z_slices):
        # prediction (t=0)
        im_pred = axes[0, j].imshow(
            u_pred_4d[0, :, :, z],
            cmap="viridis",
            vmin = vmin,
            vmax = vmax
        )
        pred_ims.append(im_pred)

        # ground truth sequence (t=0)
        im_gt = axes[1, j].imshow(
            u_gt_4d[0, :, :, z],
            cmap="viridis",
            vmin = vmin,
            vmax = vmax
        )
        gt_ims.append(im_gt)

        # error
        im_err = axes[2, j].imshow(
            error_4d[0, :, :, z],
            cmap="magma"
        )

        err_ims.append(im_err)

        for i in range(3):
            axes[i, j].axis("off")

        axes[0, j].set_title(f"z = {z}")

    # row labels
    axes[0, 0].set_ylabel("Prediction")
    axes[1, 0].set_ylabel("IC / GT")
    axes[2, 0].set_ylabel("|Error|")

    # shared colorbars za pred & GT
    fig.colorbar(
        pred_ims[0],
        ax=axes[0:2, :].ravel().tolist(),
        shrink=0.8,
        label="u value"
    )

    # error colorbar
    fig.colorbar(
        err_ims[0],
        ax=axes[2, :].ravel().tolist(),
        shrink=0.8,
        label="|u_pred - u_ic|"
    )

    # update function
    def update(t):
        for j, z in enumerate(z_slices):
            pred_ims[j].set_data(u_pred_4d[t, :, :, z])
            gt_ims[j].set_data(u_gt_4d[t, :, :, z])
            err_ims[j].set_data(error_4d[t, :, :, z])

        fig.suptitle(
            f"Prediction vs Numerical GT vs Error — t = {times[t]:.4f}",
            fontsize=14
        )
        return pred_ims + gt_ims + err_ims


    # animate
    ani = animation.FuncAnimation(
        fig,
        update,
        frames=T,
        interval=600,
        blit=False
    )

    plt.show()


    # -----------------------------------
    # choose slice and row
    # -----------------------------------
    t_idx = 0
    z_idx = 3            # <-- slice you are confused about
    y_idx = H // 2       # middle row (change if you want)

    # -----------------------------------
    # extract rows
    # -----------------------------------
    pred_row = u_pred_4d[t_idx, y_idx, :, z_idx]
    gt_row   = u_gt_4d[t_idx, y_idx, :, z_idx]
    err_row  = np.abs(pred_row - gt_row)

    # -----------------------------------
    # print nicely
    # -----------------------------------
    np.set_printoptions(precision=5, suppress=True)

    print(f"\n=== t = {t_idx}, z = {z_idx}, y = {y_idx} ===")
    print("Prediction row:")
    print(pred_row)

    print("\nGround truth row:")
    print(gt_row)

    print("\nAbsolute error row:")
    print(err_row)

    print("\nStats:")
    print(f"Pred min/max: {pred_row.min():.5e}, {pred_row.max():.5e}")
    print(f"GT   min/max: {gt_row.min():.5e}, {gt_row.max():.5e}")
    print(f"Err  min/max: {err_row.min():.5e}, {err_row.max():.5e}")


    ####### print the entire thing t_idx = 0
    # t_idx = 0
    # u_gt_t0   = u_gt_4d[t_idx]
    # u_pred_t0 = u_pred_4d[t_idx]

    # print("u_gt at t=0:")
    # np.set_printoptions(precision=20, suppress=False)
    # print(u_gt_t0)

    # print("\nu_pred at t=0:")
    # print(u_pred_t0)

    # u = u_gt_4d.numpy() if hasattr(u_gt_4d, "numpy") else u_gt_4d

    # mask = (np.abs(u) > 0) & (np.abs(u) < 1e-18)
    # count = np.sum(mask)

    # print(f"values with 0 < |u| < 1e-18: {count}")
    # print(f"fraction: {count / u.size:.3%}")





 ####################### MAKE HISTOGRAM OF VLAUES FOR GT AND PRED ####################

    # If these are TF tensors
    # u_pred = u_pred_4d.numpy() if hasattr(u_pred_4d, "numpy") else u_pred_4d
    # u_gt   = u_gt_4d.numpy()   if hasattr(u_gt_4d, "numpy")   else u_gt_4d

    # u_pred_flat = u_pred.ravel()
    # u_gt_flat   = u_gt.ravel()


    # plt.figure()
    # plt.hist(u_gt_flat, bins=100, alpha=0.6, label="u_gt", density=True)
    # plt.hist(u_pred_flat, bins=100, alpha=0.6, label="u_pred", density=True)

    # plt.axvline(0.0, linestyle="--", linewidth=1)
    # plt.legend()
    # plt.xlabel("value")
    # plt.ylabel("density")
    # plt.title("Histogram of u values")
    # plt.show()





 
 ####################### MAKE A 3D STATIC PLOT OF PREDICTED THEN OF THE IC ####################

    # from mpl_toolkits.mplot3d import Axes3D

    # # -----------------------------------
    # # choose time slice
    # # -----------------------------------
    # t_idx = 0   # change this to inspect other times

    # # -----------------------------------
    # # extract coordinates
    # # -----------------------------------
    # coords = query_coords[0].numpy()   # (Nq, 4)

    # x_all = coords[:, 0]
    # y_all = coords[:, 1]
    # z_all = coords[:, 2]
    # t_all = coords[:, 3]

    # t_unique = np.unique(t_all)
    # assert len(t_unique) == T

    # # -----------------------------------
    # # reshape predictions
    # # -----------------------------------
    # u_flat = u_pred.reshape(T, -1)   # (T, 512)

    # # -----------------------------------
    # # select spatial points at chosen time
    # # -----------------------------------
    # t_val = t_unique[t_idx]
    # time_mask = np.isclose(t_all, t_val)

    # x0 = x_all[time_mask]
    # y0 = y_all[time_mask]
    # z0 = z_all[time_mask]

    # # -----------------------------------
    # # log-scaled magnitude
    # # -----------------------------------
    # u = np.abs(u_flat[t_idx])   # (512,)

    # log_u = np.log10(u + 1e-30)
    # log_u = (log_u - log_u.min()) / (log_u.max() - log_u.min())
    # log_u = np.clip(log_u, 0.05, 1.0)

    # # -----------------------------------
    # # optional masking (static)
    # # -----------------------------------
    # mask = log_u > 0.1

    # x = x0[mask]
    # y = y0[mask]
    # z = z0[mask]
    # log_u = log_u[mask]

    # # -----------------------------------
    # # size scaling
    # # -----------------------------------
    # s_min = 10
    # s_max = 300
    # sizes = s_min + (s_max - s_min) * log_u

    # # -----------------------------------
    # # plot
    # # -----------------------------------
    # fig = plt.figure(figsize=(6, 6))
    # ax = fig.add_subplot(111, projection="3d")

    # sc = ax.scatter(
    #     x, y, z,
    #     c=log_u,
    #     s=sizes,
    #     cmap="inferno",
    #     alpha=0.9,
    # )

    # ax.set_xlabel("x")
    # ax.set_ylabel("y")
    # ax.set_zlabel("z")
    # ax.set_title(f"3D PINN magnitude (t = {t_idx})")

    # plt.show()



    # ############################### PLOT 3D IC ##############################
    # from mpl_toolkits.mplot3d import Axes3D

    # # -----------------------------------
    # # load dataset
    # # -----------------------------------
    # data = np.load("saved_dataset/full_dataset_3d.npz")

    # ic_values = data["ic_values"]   # (B, H*W*D, 1)

    # H = W = D = 8

    # # choose which training sample to inspect
    # b = 0

    # u_ic = ic_values[b].reshape(H, W, D)

    # # -----------------------------------
    # # build coordinates
    # # -----------------------------------
    # x, y, z = np.indices((H, W, D))

    # x = x.flatten()
    # y = y.flatten()
    # z = z.flatten()

    # u = np.abs(u_ic.flatten())

    # # -----------------------------------
    # # log scaling (same as before)
    # # -----------------------------------
    # log_u = np.log10(u + 1e-30)
    # log_u = (log_u - log_u.min()) / (log_u.max() - log_u.min())
    # log_u = np.clip(log_u, 0.05, 1.0)

    # # -----------------------------------
    # # optional masking
    # # -----------------------------------
    # mask = log_u > 0.1

    # x = x[mask]
    # y = y[mask]
    # z = z[mask]
    # log_u = log_u[mask]

    # # -----------------------------------
    # # size scaling
    # # -----------------------------------
    # s_min = 10
    # s_max = 300
    # sizes = s_min + (s_max - s_min) * log_u

    # # -----------------------------------
    # # plot
    # # -----------------------------------
    # fig = plt.figure(figsize=(6, 6))
    # ax = fig.add_subplot(111, projection="3d")

    # ax.scatter(
    #     x, y, z,
    #     c=log_u,
    #     s=sizes,
    #     cmap="inferno",
    #     alpha=0.9,
    # )

    # ax.set_xlabel("x")
    # ax.set_ylabel("y")
    # ax.set_zlabel("z")
    # ax.set_title(f"Initial Condition (sample {b})")

    # ax.set_box_aspect((H, W, D))

    # plt.show()





    ###################################################################################
    # plot multiple slices in time sequence as animation 
    # ###################################################################################


    # import matplotlib.animation as animation

    # # choose z slices to visualize
    # z_slices = [1, 2,3, 4]

    # fig, axes = plt.subplots(
    #     1, len(z_slices),
    #     figsize=(4 * len(z_slices), 4),
    # )

    # # shared color scale
    # vmin = u_pred.min()
    # vmax = u_pred.max()

    # ims = []

    # # initial frame (t = 0)
    # for ax, z in zip(axes, z_slices):
    #     im = ax.imshow(
    #         u_pred[0, z],
    #         cmap="viridis",
    #         vmin=vmin,
    #         vmax=vmax,
    #     )
    #     ax.set_title(f"z = {z}")
    #     ax.axis("off")
    #     ims.append(im)

    # plt.tight_layout()

    # # -------------------------
    # # animation update function
    # # -------------------------
    # def update(t):
    #     for im, z in zip(ims, z_slices):
    #         im.set_data(u_pred[t, z])
    #     fig.suptitle(f"t = {t}", fontsize=14)
    #     return ims  # IMPORTANT

    # # -------------------------
    # # create animation
    # # -------------------------
    # ani = animation.FuncAnimation(
    #     fig,
    #     update,
    #     frames=T,
    #     interval=300,
    #     blit=False,
    # )

    # plt.show()



    #
    ###############################################################################
    # plot 3d plot with animation allegedly
    # ##############################################################################
#     from mpl_toolkits.mplot3d import Axes3D
#     import matplotlib.animation as animation


#     # -----------------------------------
# # extract coordinates (single sample)
# # -----------------------------------
#     coords = query_coords[0].numpy()   # (Nq, 4)

#     x_all = coords[:, 0]
#     y_all = coords[:, 1]
#     z_all = coords[:, 2]
#     t_all = coords[:, 3]

#     # unique sorted time values
#     t_unique = np.unique(t_all)
#     assert len(t_unique) == T

#     # -----------------------------------
#     # reshape predictions
#     # -----------------------------------
#     u_flat = u_pred.reshape(T, -1)  # (T, 512)

#     # -----------------------------------
#     # build SPATIAL mask from max over time
#     # -----------------------------------
#     u_abs_max = np.max(np.abs(u_flat), axis=0)   # (512,)

#     log_vals = np.log10(u_abs_max + 1e-30)
#     log_norm = (log_vals - log_vals.min()) / (
#         log_vals.max() - log_vals.min()
#     )

#     spatial_mask = log_norm > 0.1    # (512,)

#     # -----------------------------------
#     # extract coordinates at ONE time slice
#     # -----------------------------------
#     t0 = t_unique[0]
#     time_mask = np.isclose(t_all, t0)

#     x0 = x_all[time_mask]
#     y0 = y_all[time_mask]
#     z0 = z_all[time_mask]

#     # sanity check
#     assert x0.shape[0] == spatial_mask.shape[0], \
#         "Spatial size mismatch — check grid ordering"

#     # -----------------------------------
#     # apply spatial mask
#     # -----------------------------------
#     x = x0[spatial_mask]
#     y = y0[spatial_mask]
#     z = z0[spatial_mask]

#     u_flat = u_flat[:, spatial_mask]   # (T, N_visible)

#     # -----------------------------------
#     # optional downsampling
#     # -----------------------------------
#     # max_points = 3000
#     # if x.shape[0] > max_points:
#     #     idx = np.random.choice(x.shape[0], max_points, replace=False)
#     #     x = x[idx]
#     #     y = y[idx]
#     #     z = z[idx]
#     #     u_flat = u_flat[:, idx]

#     # -----------------------------------
#     # size scaling
#     # -----------------------------------
#     s_min = 10
#     s_max = 300

#     # -----------------------------------
#     # create figure
#     # -----------------------------------
#     fig = plt.figure(figsize=(6, 6))
#     ax = fig.add_subplot(111, projection="3d")

#     # initial frame
#     u0 = np.abs(u_flat[0])
#     log0 = np.log10(u0 + 1e-30)
#     log0 = (log0 - log_vals.min()) / (log_vals.max() - log_vals.min())
#     log0 = np.clip(log0, 0.05, 1.0)

#     sizes0 = s_min + (s_max - s_min) * log0

#     sc = ax.scatter(
#         x, y, z,
#         c=log0,
#         s=sizes0,
#         cmap="inferno",
#         alpha=0.9,
#     )

#     ax.set_xlabel("x")
#     ax.set_ylabel("y")
#     ax.set_zlabel("z")
#     ax.set_title("3D PINN magnitude (t = 0)")

#     # -----------------------------------
#     # animation update
#     # -----------------------------------
#     def update(t):
#         u = np.abs(u_flat[t])

#         log_u = np.log10(u + 1e-30)
#         log_u = (log_u - log_vals.min()) / (log_vals.max() - log_vals.min())
#         log_u = np.clip(log_u, 0.05, 1.0)

#         sizes = s_min + (s_max - s_min) * log_u

#         sc.set_array(log_u)
#         sc.set_sizes(sizes)

#         ax.set_title(f"3D PINN magnitude (t = {t})")
#         return sc,

#     # -----------------------------------
#     # animate
#     # -----------------------------------
#     ani = animation.FuncAnimation(
#         fig,
#         update,
#         frames=T,
#         interval=300,
#         blit=False,
#     )
#     print("x:", x.shape)
#     print("u_flat:", u_flat.shape)

#     plt.show()










if __name__ == "__main__":
    simple_3d_eval()


