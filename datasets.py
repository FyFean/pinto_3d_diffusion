import numpy as np
import tensorflow as tf
import os
import matplotlib.pyplot as plt

def make_gaussian_ic(H=32, W=32):
    """
    Create a single Gaussian blob initial condition (H, W, 1)
    """
    x = np.linspace(0, 1, W)
    y = np.linspace(0, 1, H)
    xx, yy = np.meshgrid(x, y, indexing="xy")

    # Random Gaussian parameters
    mux = np.random.uniform(0.2, 0.8)
    muy = np.random.uniform(0.2, 0.8)
    sigma = np.random.uniform(0.5, 0.15)

    gaussian = np.exp(-((xx-mux)**2 + (yy-muy)**2) / (2*sigma**2))
    gaussian = gaussian[..., None]  # (H, W, 1)
    return gaussian.astype("float32")



def make_gaussian_ic_3d(H=16, W=16, D=16):
    """
    Create a single 3D Gaussian blob initial condition (H, W, D, 1)
    """
    x = np.linspace(0, 1, W)
    y = np.linspace(0, 1, H)
    z = np.linspace(0, 1, D)

    xx, yy, zz = np.meshgrid(x, y, z, indexing="xy")

    # Random Gaussian parameters
    mux = np.random.uniform(0.2, 0.8)
    muy = np.random.uniform(0.2, 0.8)
    muz = np.random.uniform(0.2, 0.8)
    sigma = np.random.uniform(0.10, 0.25)

    gaussian = np.exp(
        -((xx - mux)**2 + (yy - muy)**2 + (zz - muz)**2)
        / (2 * sigma**2)
    )

    gaussian = gaussian[..., None]  # (H, W, D, 1)
    return gaussian.astype("float32")





def load_pinto_dataset(dataset_path, split_path):
    """
    Loads full dataset and split indices, returns train/val/test dicts
    """
    data = np.load(dataset_path)
    splits = np.load(split_path)

    batch_np = {k: data[k] for k in data.files}

    def extract(indices):
        return {k: v[indices] for k, v in batch_np.items()}

    train_set = extract(splits["idx_train"])
    val_set   = extract(splits["idx_val"])
    test_set  = extract(splits["idx_test"])

    print("Train indices:", splits["idx_train"])
    print("Val indices:  ", splits["idx_val"])
    print("Test indices: ", splits["idx_test"])

    return train_set, val_set, test_set




def generate_small_dataset(batch_size=5, H=32, W=32, T=10):
    """
    Create a dummy mini dataset for PINTOTrainer.
    Output batch matches trainer expectations:
    batch = {
        "ic_coords":    (B, H·W, 3),
        "ic_values":    (B, H·W, 1),
        "query_coords": (B, T·H·W, 3),
        "bc_coords":    (B, 2H+2W-4, 3),
    }
    """
    #   1. create a spatial gird velikosti od 0 do 1
    xs = np.linspace(0, 1, W)
    ys = np.linspace(0, 1, H)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    #    2. create ic coordinates: reshapamo v matrix k je (H*W,3) torej (xi, yi, 0)
    ic_coords = np.stack([xx, yy, np.zeros_like(xx)], axis=-1)  # (H,W,3) najprej to pol pa reshape v (W*H,3)
    ic_coords = ic_coords.reshape(-1, 3)  # (1024,3)

    #    3. create query coordinates for all time steps, so matrix (H*W*T, 3), torej (xi, yi, ti)
    ts = np.linspace(0, 0.1, T) # make 10 timesteps od 0 do 0.1
    query_list = []
    for t in ts:
        tt = np.full_like(xx, t)
        coords_t = np.stack([xx, yy, tt], axis=-1)  # (H,W,3)
        query_list.append(coords_t.reshape(-1, 3))
    query_coords = np.concatenate(query_list, axis=0)  # (T*H*W,3)

    #    4. make bc coordinates. matrix size (2H+2W−4,3) torej (xi_boundary, yi_boundary, 0) ker je time t=0
    bmask = np.logical_or.reduce((
        np.isclose(xx, 0), np.isclose(xx, 1),
        np.isclose(yy, 0), np.isclose(yy, 1),
    ))
    bc_coords = np.stack([xx[bmask], yy[bmask], np.zeros(np.sum(bmask))], axis=-1)

    #    5. batchamo ic, query in bc coords za batch size (B, ..., 3)
    batch_ic_coords = np.repeat(ic_coords[None, ...], batch_size, axis=0)
    batch_query_coords = np.repeat(query_coords[None, ...], batch_size, axis=0)
    batch_bc_coords = np.repeat(bc_coords[None, ...], batch_size, axis=0)

    #    6. create toliko kot imas batch size (torej toliko kot mas razlicnih ic) ic values with Gaussian blobs (B, H*W, 1)
    batch_ic_values = np.zeros((batch_size, ic_coords.shape[0], 1), dtype="float32")
    for b in range(batch_size):
        ic = make_gaussian_ic(H, W)  # (H,W,1)
        batch_ic_values[b] = ic.reshape(-1, 1)

    batch = {
        "ic_coords": batch_ic_coords.astype("float32"),
        "ic_values": batch_ic_values.astype("float32"),
        "query_coords": batch_query_coords.astype("float32"),
        "bc_coords": batch_bc_coords.astype("float32"),
    }

    #plot shapes of the batch arrays
    print("Generated small dataset with shapes:")
    for k, v in batch.items():
        print(f"  {k}: {v.shape}")  

    return batch



def generate_small_dataset_3d(batch_size=5, H=16, W=16, D=16, T=10):
    """
    3D PINTO dataset with Gaussian ICs
    """

    # --- Spatial grid ---
    xs = np.linspace(0, 1, W)
    ys = np.linspace(0, 1, H)
    zs = np.linspace(0, 1, D)

    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="xy")

    # --- Initial condition coords at t=0 ---
    ic_coords = np.stack(
        [xx, yy, zz, np.zeros_like(xx)], axis=-1
    )  # (H,W,D,4)

    ic_coords = ic_coords.reshape(-1, 4)  # (H*W*D, 4)

    # --- Query coords for all time steps ---
    ts = np.linspace(0, 0.6, T)
    print("Generated time steps (ts):", ts)
    query_list = []

    for t in ts:
        tt = np.full_like(xx, t)
        coords_t = np.stack([xx, yy, zz, tt], axis=-1)
        query_list.append(coords_t.reshape(-1, 4))

    query_coords = np.concatenate(query_list, axis=0)

    # --- Boundary coords (3D box boundary) ---
    bmask = np.logical_or.reduce((
        np.isclose(xx, 0), np.isclose(xx, 1),
        np.isclose(yy, 0), np.isclose(yy, 1),
        np.isclose(zz, 0), np.isclose(zz, 1),
    ))

    bc_coords = np.stack(
        [xx[bmask], yy[bmask], zz[bmask], np.zeros(np.sum(bmask))],
        axis=-1
    )

    # --- Batch repeat ---
    batch_ic_coords = np.repeat(ic_coords[None, ...], batch_size, axis=0)
    batch_query_coords = np.repeat(query_coords[None, ...], batch_size, axis=0)
    batch_bc_coords = np.repeat(bc_coords[None, ...], batch_size, axis=0)

    # --- IC values ---
    batch_ic_values = np.zeros(
        (batch_size, ic_coords.shape[0], 1), dtype="float32"
    )

    for b in range(batch_size):
        ic = make_gaussian_ic_3d(H, W, D)
        batch_ic_values[b] = ic.reshape(-1, 1)

    return {
        "ic_coords": batch_ic_coords.astype("float32"),
        "ic_values": batch_ic_values,
        "query_coords": batch_query_coords.astype("float32"),
        "bc_coords": batch_bc_coords.astype("float32"),
    }






def evaluate_gaussian_source_3d(coords, source_params):
    """Evaluate one source at arbitrary (..., 3) coordinates.

    source_params = [center_x, center_y, center_z, sigma, amplitude].
    Amplitude is the peak strength, not the total integrated source power.
    ce mamo source_params = [0.5, 0.5, 0.5, 0.15, 1.0] potem the Gaussian is centered in the middle of your normalized domain, has standard deviation 0.15, and reaches a maximum of 1.0
    """
    coords = np.asarray(coords, dtype=np.float32)
    params = np.asarray(source_params, dtype=np.float32)

    if coords.shape[-1] != 3 or params.shape != (5,):
        raise ValueError("Expected coordinates (..., 3) and source_params (5,).")
    if params[3] <= 0:
        raise ValueError("Gaussian sigma must be positive.")
    
    distance_sq = np.sum((coords - params[:3]) ** 2, axis=-1, keepdims=True)
    return (params[4] * np.exp(-distance_sq / (2 * params[3] ** 2))).astype("float32")


def generate_small_dataset_3d_steady_state(batch_size=5, H=16, W=16, D=16, seed=None):
    """Generate Gaussian source fields on [0, 1]^3, without solution labels.

    D is the grid depth, NOT the diffusion coefficient.
    Every returned array has a leading batch dimension, for the existing loader.
    Volume flattening follows the old (H, W, D) ordering.
    """
    if any(not isinstance(n, (int, np.integer)) or n < 3 for n in (H, W, D)):
        raise ValueError("Each grid dimension must be an integer >= 3.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    rng = np.random.default_rng(seed)
    axes = [np.linspace(0, 1, n, dtype=np.float32) for n in (W, H, D)]

    xx, yy, zz = np.meshgrid(*axes, indexing="xy")

    # KEYS: Where the Gaussian source is sampled (previously IC coords).
    source_coords_KEYS = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)


    # QUERIES: positions where we ask the model to predict the solution u but only the INTERIOR!!, without time blocks. torej ce mamo 16x16x16 potem coveramo smao 14x14x14 za pde
    # Queries select interior entries of the source grid. Keep their indices so the PDE loss can select from source_VALUES instead of storing S twice.
    # torej tuki mamo samo indexe za interior tocke na katerih zelimo resitev, torej ker na robovih ne mamo potem za source values [0.1, 0.2, 0.1, 0.4, 0.1] -> indexe [1,2,3] brez robnih
    query_source_indices = np.arange(H * W * D, dtype=np.int32).reshape(H, W, D)[
        1:-1, 1:-1, 1:-1
    ].reshape(-1)

    solution_coords_QUERIES = source_coords_KEYS[query_source_indices]

    # check:
    # explicit outward normals prepare for a Robin boundary loss.
    # Sample each face away from edges/corners, where the normal is ambiguous.
    faces, normals = [], []
    for axis in range(3):
        other_axes = [i for i in range(3) if i != axis]
        a, b = np.meshgrid(*(axes[i][1:-1] for i in other_axes), indexing="ij")
        for side, sign in ((0.0, -1.0), (1.0, 1.0)):
            face = np.empty((a.size, 3), dtype=np.float32)
            face[:, axis] = side
            face[:, other_axes[0]] = a.ravel()
            face[:, other_axes[1]] = b.ravel()
            normal = np.zeros_like(face)
            normal[:, axis] = sign
            faces.append(face)
            normals.append(normal)

    source_params = np.column_stack([
        rng.uniform(0.2, 0.8, size=(batch_size, 3)),
        rng.uniform(0.10, 0.25, size=batch_size),
        rng.uniform(0.5, 1.5, size=batch_size),
    ]).astype("float32")

    def repeat(coords):
        return np.repeat(coords[None, ...], batch_size, axis=0)

    # VALUES: The actual Gaussian values, evaluated at the keys torej kordinatah sourca
    source_VALUES = np.stack([
        evaluate_gaussian_source_3d(source_coords_KEYS, p) for p in source_params
    ])

    # Dictionary names stay compatible with the loader/model input convention.
    return {
        "source_coords": repeat(source_coords_KEYS),  # KEYS: (B, H*W*D, 3)
        "source_values": source_VALUES,  # VALUES: (B, H*W*D, 1)
        "query_coords": repeat(solution_coords_QUERIES),  # QUERIES: (B, (H-2)*(W-2)*(D-2), 3)
        # One stored source field: source_VALUES[b, query_source_indices] gives
        # S at that example's queries. Subsample these indices with the queries.
        "query_source_indices": repeat(query_source_indices),  # (B, Nq), integers
        
        "source_params": source_params,  # (B, 5)  # Keep parameters to evaluate S analytically at future off-grid queries.
        "bc_coords": repeat(np.concatenate(faces, axis=0)),
        "bc_normals": repeat(np.concatenate(normals, axis=0)),
    }


def split_pinto_dataset(
        batch_np,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1,
        save_path=None,
        seed=None
    ):
    """
    Splits dataset (dict of np arrays) into train/val/test sets.
    Splits on the batch dimension (axis=0), which is correct for PINTO data.

    Returns
    -------
    train_set, val_set, test_set : dicts with same keys as input
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    # CHANGED: both transient IC datasets and steady-state source datasets split
    # by samoke, not by spatial point, preventing source leakage across splits.
    B = batch_np["query_coords"].shape[0] # prej je bilo B = batch_np["ic_coords"].shape[0], torje je prestel kok IC gaussov mas, zdj pa presteje kok sourcov mas, ker vzamemo prvo dimenzijo torej [batch, x*y*z, 3], dela tudi s prejsno kodo ker mamo isto [batch, x*y*z*t, 3]

    # Generate shuffled indices so splitting is random
    idx = np.arange(B) # ustvarimo tok indexov kot imamo IC-jev, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    # CHANGED: honor an explicit split seed; preserve old behavior without one.
    if seed is None:
        np.random.shuffle(idx)
    else:
        np.random.default_rng(seed).shuffle(idx)

    # Compute splits
    n_train = int(train_ratio * B) # iz tega permutiranga seznama vzamemo 0.7*10=7 training examplov,...
    n_val   = int(val_ratio   * B)
    n_test  = B - n_train - n_val

    idx_train = idx[:n_train]
    idx_val   = idx[n_train:n_train+n_val]
    idx_test  = idx[n_train+n_val:]

    def extract_subset(indices): # select the train, val in test indices iz batcha
        subset = {}
        for k, v in batch_np.items():
            subset[k] = v[indices]
        return subset

    train_set = extract_subset(idx_train)
    val_set   = extract_subset(idx_val)
    test_set  = extract_subset(idx_test)


    split_info = {
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
    }

    # ---- save split info if path given ----
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(save_path, **split_info)
        print(f"📁 Saved dataset split indices to: {save_path}")



    return train_set, val_set, test_set




def main():
    from mpl_toolkits.mplot3d import Axes3D
    from matplotlib import cm
    from matplotlib.colors import Normalize
    import numpy as np
    import matplotlib.pyplot as plt


    
    os.makedirs("saved_dataset", exist_ok=True)

    # --- Generate 2d dataset ---
    # batch_np = generate_small_dataset(
    #     batch_size=20,
    #     H=32,
    #     W=32,
    #     T=10
    # )

    # # --- Save full dataset ---
    # np.savez("saved_dataset/2d_full_dataset_t_do_01_10_timesteps.npz", **batch_np)
    # print("✅ Saved full dataset")

    # # --- Split & save indices ---
    # train_set, val_set, test_set = split_pinto_dataset(
    #     batch_np,
    #     train_ratio=0.7,
    #     val_ratio=0.1,
    #     test_ratio=0.2,
    #     save_path="saved_dataset/2d_pinto_split_indices_t_do_01_10_timesteps.npz",
    #     seed=42
    # )

    # print("✅ Saved dataset splits")

    # # --- Plot ICs ---
    # ic_values = batch_np["ic_values"]  # (B, H*W, 1)
    # B = ic_values.shape[0]
    # H, W = 8,8
    # # --- Plot ---
    # fig, axes = plt.subplots(1, B, figsize=(3*B, 3))

    # if B == 1:
    #     axes = [axes]  # handle single-sample case

    # for b in range(B):
    #     img = ic_values[b].reshape(H, W)
    #     axes[b].imshow(img, cmap="viridis")
    #     axes[b].set_title(f"Sample {b}")
    #     axes[b].axis("off")

    # plt.suptitle("Initial Conditions (t = 0)", fontsize=14)
    # plt.tight_layout()
    # plt.show()



    ######################
    # --- Generate 3D dataset ---
    # tuki lahko manually nastavs velikost volumna in timesteps. Potem mas pa v funkciji generate_small_dataset_3d 
    # se za doloct od kok do kok gre casovno torej ts = np.linspace(0, 0.4, T) gre do 0.4 z T steps in between.
    ######################

    os.makedirs("saved_dataset", exist_ok=True)

    # --- Generate 3D dataset ONCE ---
    batch_np = generate_small_dataset_3d(
        batch_size=40,
        H=32,
        W=32,
        D=32,
        T=60
    )

    # # --- Save full dataset ---
    import numpy as np
    np.savez("saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz", **batch_np)
    print("✅ Saved full 3D dataset")

    # --- Split & save indices ---
    train_set, val_set, test_set = split_pinto_dataset(
        batch_np,
        train_ratio=0.7,
        val_ratio=0.1,
        test_ratio=0.2, save_path="saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz",
        seed=42
    )

    print("✅ Saved dataset splits")





    ### plot 3d ics
    
    # # # ---- Load IC ----
    # data = np.load("saved_dataset/32x32x32_dataset_t_do_02_40_timesteps.npz")
    # ic_values = data["ic_values"]   # (B, H*W*D, 1)

    # print("ic_values shape:", ic_values.shape)
    # query_coords = data["query_coords"]   # (B, N_total, 4)


    # H = W = D = 32
    # u = ic_values[4].reshape(H, W, D)


    # print("query_coords shape:", query_coords.shape)
    # print("u.min(), u.max():", u.min(), u.max())

    # idx = 4
    # t_vals = query_coords[idx, :, 3]   # all time coordinates for this sample
    # t_unique = np.unique(t_vals)

    # print("Unique time values:")
    # print(t_unique)

    # print(f"t_min = {t_unique.min():.6f}")
    # print(f"t_max = {t_unique.max():.6f}")
    # print(f"Nt    = {len(t_unique)}")


    # ############# PLOT JUST THE SIMPLE Z SLICES OF THE IC ############
   
    H = W = D = 32

    data = np.load("saved_dataset/32x32x32_dataset_t_do_06_60_timesteps.npz")
    ic_values = data["ic_values"]   # (B, H*W*D, 1)

    z_slice = D // 2

    # choose which ICs to plot
    indices = [0, 1, 2, 3, 4, 5,6,7]

    fig, axes = plt.subplots(
        1, len(indices),
        figsize=(3 * len(indices), 3)
    )

    # shared color scale
    all_vals = []
    for idx in indices:
        u_ic = ic_values[idx].reshape(H, W, D)
        all_vals.append(u_ic[:, :, z_slice])

    vmin = np.min(all_vals)
    vmax = np.max(all_vals)

    for j, idx in enumerate(indices):
        u_ic = ic_values[idx].reshape(H, W, D)

        im = axes[j].imshow(
            u_ic[:, :, z_slice],
            cmap="viridis",
            vmin=vmin,
            vmax=vmax
        )
        axes[j].set_title(f"IC #{idx}")
        axes[j].axis("off")

    fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        shrink=0.8,
        label="u value"
    )

    plt.suptitle(f"Initial Conditions (z = {z_slice})")
    plt.show()





    # # # ---- 3D GRAPH Magnitude → alpha (log-scaled) ----
    # values = np.abs(u)
    # print("values.min(), values.max():", values.min(), values.max())

    # log_vals = np.log10(values + 1e-30)

    # print("Log values[:2, :2, :2]:")
    # print(log_vals[:2, :2, :2])

    # print("log_vals.min(), log_vals.max():", log_vals.min(), log_vals.max())




    # log_norm = (log_vals - log_vals.min()) / (
    #     log_vals.max() - log_vals.min()
    # )

    # print("log_norm[:2, :2, :2]:")
    # print(log_norm[:2, :2, :2])


    # print("log_norm.min(), log_norm.max():", log_norm.min(), log_norm.max())





    # cmap = cm.inferno   # or viridis, plasma, magma, etc.

    # colors = cmap(log_norm)   # shape: (H, W, D, 4)

    # colors[..., 3] = 0.4   # fixed opacity for all voxels


    # fig = plt.figure(figsize=(6, 6))
    # ax = fig.add_subplot(111, projection="3d")

    # filled = np.ones_like(log_norm, dtype=bool)

    # ax.voxels(
    #     filled,
    #     facecolors=colors,
    #     edgecolor=None
    # )

    # ax.set_xlim(0, H)
    # ax.set_ylim(0, W)
    # ax.set_zlim(0, D)

    # ax.set_box_aspect((H, W, D))
    # ax.view_init(elev=25, azim=45)

    # ax.set_title("IC colored by log-magnitude")

    # plt.tight_layout()
    # plt.show()






    # alpha = np.clip(log_norm, 0.05, 1.0)



    # x, y, z = np.indices(u.shape)
    # mask = alpha > 0.1

    # # Size scaling (tune these two numbers)
    # s_min = 10
    # s_max = 300

    # sizes = s_min + (s_max - s_min) * alpha[mask]

    # fig = plt.figure()
    # ax = fig.add_subplot(projection="3d")

    # ax.scatter(
    #     x[mask], y[mask], z[mask],
    #     c=alpha[mask],
    #     s=sizes,
    #     cmap="inferno",
    #     alpha=0.9
    # )

    # ax.set_box_aspect((H, W, D))
    # plt.show()





































    # ---- Create voxel grid ----filled = np.ones_like(u, dtype=bool)

    # filled = np.ones_like(u, dtype=bool)

    # norm = Normalize(vmin=u.min(), vmax=u.max())
    # colors = cm.viridis(norm(u))
    # # colors[..., -1] = 0.1   # IMPORTANT

    # fig = plt.figure(figsize=(6, 6))
    # ax = fig.add_subplot(111, projection="3d")

    # ax.voxels(
    #     filled,
    #     facecolors=colors,
    #     edgecolor="k",
    #     linewidth=0.1
    # )

    # plt.show()



if __name__ == "__main__":
    main()

