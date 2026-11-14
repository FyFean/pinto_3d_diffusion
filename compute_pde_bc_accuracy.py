import os
import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = (
    "saved_models/"
    "32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual_bc_w_bigger_01.keras"
)

DATASET_PATH = (
    "saved_dataset/"
    "32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz"
)

SPLIT_PATH = (
    "saved_dataset/"
    "32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz"
)

DIFFUSION_COEFFICIENT = 0.1

T = 60
T_MAX = 0.6

# Names and outward normal directions of the six faces
FACE_NAMES = [
    "x_min", "x_max",
    "y_min", "y_max",
    "z_min", "z_max",
]

FACE_NORMALS = np.array([
    [-1,  0,  0],
    [ 1,  0,  0],
    [ 0, -1,  0],
    [ 0,  1,  0],
    [ 0,  0, -1],
    [ 0,  0,  1],
], dtype=np.float32)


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
    )

    parser.add_argument(
        "--idx",
        type=int,
        default=1,
        help="Sample index within the selected dataset split",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=8,
        help="Number of query points evaluated simultaneously",
    )

    parser.add_argument(
        "--n-interior",
        type=int,
        default=8,
        help="Number of interior spatial points per timestep",
    )

    parser.add_argument(
        "--n-boundary",
        type=int,
        default=4,
        help="Number of points per boundary face per timestep",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


args = parse_arguments()

if (
    args.chunk_size < 1
    or args.n_interior < 1
    or args.n_boundary < 1
):
    raise ValueError("Chunk size and sample counts must be positive.")


# ============================================================
# GPU CONFIGURATION da mamo limited to 2 gb 
# ============================================================

# Must be set before importing TensorFlow.
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")

if not gpus:
    raise RuntimeError("No GPU available to TensorFlow.")

# Limit TensorFlow GPU memory to 2 GB.
tf.config.set_logical_device_configuration(
    gpus[0],
    [
        tf.config.LogicalDeviceConfiguration(
            memory_limit=2048
        )
    ],
)

config = tf.config.get_logical_device_configuration(gpus[0])

print("\n========== GPU CONFIGURATION ==========")
print("Physical GPU selected:", args.gpu)
print("TensorFlow logical GPU:", tf.config.list_logical_devices("GPU"))
print("Memory limit (MB):", config[0].memory_limit)



# ============================================================
# LOAD MODEL AND DATASET
# ============================================================

from datasets import load_pinto_dataset
from model_3d import FourierEmbedding

def load_model_and_sample():

    train_set, val_set, test_set = load_pinto_dataset(
        DATASET_PATH,
        SPLIT_PATH,
    )

    datasets = {
        "train": train_set,
        "val": val_set,
        "test": test_set,
    }

    selected_set = datasets[args.split]

    num_samples = selected_set["query_coords"].shape[0]

    if not 0 <= args.idx < num_samples:
        raise ValueError(
            f"Invalid sample index {args.idx}. "
            f"Valid range: 0 to {num_samples - 1}"
        )

    sample = {
        k: v[args.idx:args.idx + 1]
        for k, v in selected_set.items()
    }

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "PINTO>FourierEmbedding": FourierEmbedding
        },
        compile=False,
    )

    print("\n========== MODEL AND DATASET ==========")
    print("Model:", Path(MODEL_PATH).stem)
    print("Split:", args.split)
    print("Sample:", args.idx)
    print("Model loaded successfully.")

    return model, sample


# ============================================================
# GENERATE FIXED SPATIAL EVALUATION POINTS
# ============================================================

def select_evaluation_points(
    query_coords,
    times,
    n_interior=32,
    n_boundary=16,
    seed=42,
):
    """
    Select spatial points directly from the FROM DATASET QUERY COORDS!!!

    The same spatial points are used at every timestep.

    Parameters
    ----------
    query_coords : ndarray (1, Nq, 4)
        Dataset query coordinates (x, y, z, t).

    times : ndarray (T,)
        Dataset timesteps.

    n_interior : int
        Number of interior points to sample.

    n_boundary : int
        Number of points to sample on each boundary face.

    Returns
    -------
    spatial_points : ndarray (N, 3)
        Selected spatial coordinates.

    point_types : ndarray (N,)
        -1 = interior point
         0..5 = boundary face ID

    spatial_indices : ndarray (N,)
        Indices of selected points within the spatial grid.
    """

    rng = np.random.default_rng(seed)

    coords = np.asarray(query_coords)[0]

    T = len(times)

    if len(coords) % T != 0:
        raise ValueError("Query count is not divisible by T.")

    Nxyz = len(coords) // T

    # Reshape to (T, Nxyz, 4)
    coords = coords.reshape(T, Nxyz, 4)

    # Verify that each time block uses the same spatial grid
    if not np.allclose(coords[:, :, :3], coords[0:1, :, :3]):
        raise ValueError("Spatial query ordering changes across time.")

    if not np.allclose(coords[:, :, 3], times[:, None]):
        raise ValueError("Query times do not match supplied times.")

    # Extract spatial coordinates at the first timestep
    xyz = coords[0, :, :3]

    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]

    # Identify domain boundaries
    x_min = np.isclose(x, 0.0)
    x_max = np.isclose(x, 1.0)

    y_min = np.isclose(y, 0.0)
    y_max = np.isclose(y, 1.0)

    z_min = np.isclose(z, 0.0)
    z_max = np.isclose(z, 1.0)

    # Interior points: not on any boundary
    interior_mask = ~(
        x_min | x_max |
        y_min | y_max |
        z_min | z_max
    )

    interior_candidates = np.flatnonzero(interior_mask)

    # Exclude edges and corners from the face samples.
    # This keeps the six boundary groups separate.
    face_masks = [
        x_min & ~(y_min | y_max | z_min | z_max),
        x_max & ~(y_min | y_max | z_min | z_max),

        y_min & ~(x_min | x_max | z_min | z_max),
        y_max & ~(x_min | x_max | z_min | z_max),

        z_min & ~(x_min | x_max | y_min | y_max),
        z_max & ~(x_min | x_max | y_min | y_max),
    ]

    def sample_indices(candidates, count):
        if count > len(candidates):
            raise ValueError(
                f"Requested {count} points, "
                f"but only {len(candidates)} are available."
            )

        return rng.choice(
            candidates,
            size=count,
            replace=False,
        )

    # Sample interior points iz dejanskega dataseta
    # selected_indices = [
    #     sample_indices(interior_candidates, n_interior)
    # ]
# ============================================================
# SELECT REGULARLY SPACED GRID POINTS
# ============================================================

    grid_size = 32
    step = 4  # Every 2nd, 4th, step-th grid point

  
    # Include both boundaries (indices 0 and 31)
    axis_indices = np.unique(
        np.append(np.arange(0, grid_size, step), grid_size - 1)
    )

    # Generate a coarse 3D grid using selected indices
    i, j, k = np.meshgrid(
        axis_indices,
        axis_indices,
        axis_indices,
        indexing="ij"
    )

    # Convert 3D grid indices into flattened spatial indices
    selected_flat_indices = np.ravel_multi_index(
        (i.ravel(), j.ravel(), k.ravel()),
        (grid_size, grid_size, grid_size)
    )

    # ============================================================
    # INTERIOR POINTS
    # ============================================================

    interior_indices = selected_flat_indices[
        interior_mask[selected_flat_indices]
    ]

    selected_indices = [interior_indices]

    point_types = [
        np.full(len(interior_indices), -1, dtype=np.int32)
    ]

    # ============================================================
    # BOUNDARY POINTS
    # ============================================================

    for face_id, mask in enumerate(face_masks):

        face_indices = selected_flat_indices[
            mask[selected_flat_indices]
        ]

        selected_indices.append(face_indices)

        point_types.append(
            np.full(len(face_indices), face_id, dtype=np.int32)
        )

    # ============================================================
    # COMBINE
    # ============================================================

    spatial_indices = np.concatenate(selected_indices)
    point_types = np.concatenate(point_types)
    spatial_points = xyz[spatial_indices]

    return spatial_points, point_types, spatial_indices


# ============================================================
# AUTOMATIC DIFFERENTIATION
# ============================================================

def compute_derivatives_ad(
    model,
    query_coords,
    ic_coords,
    ic_values,
):
    """
    Evaluate PINTO and compute derivatives using TensorFlow AD.

    Query shape: (1, Nq, 4)
    IC coords:   (1, Nic, 4)
    IC values:   (1, Nic, 1)

    Returns:
        du_dt, du_dx, du_dy, du_dz,
        d2u_dx2, d2u_dy2, d2u_dz2

    All returned arrays have shape (Nq,).
    """

    query_coords = tf.convert_to_tensor(
        query_coords, dtype=tf.float32
    )

    # Split query coordinates
    x = query_coords[..., 0:1]
    y = query_coords[..., 1:2]
    z = query_coords[..., 2:3]
    t = query_coords[..., 3:4]

    # Outer tape calculates second spatial derivatives.
    with tf.GradientTape(persistent=True) as tape2:

        tape2.watch([x, y, z])

        # Inner tape calculates first derivatives.
        with tf.GradientTape() as tape1:

            tape1.watch([x, y, z, t])

            u = model(
                [
                    x,
                    y,
                    z,
                    t,
                    ic_coords[..., 0:1],
                    ic_coords[..., 1:2],
                    ic_coords[..., 2:3],
                    ic_coords[..., 3:4],
                    ic_values,
                ],
                training=False,
            )

        # First-order derivatives
        du_dx, du_dy, du_dz, du_dt = tape1.gradient(
            u,
            [x, y, z, t],
        )

    if any(
        derivative is None
        for derivative in [du_dx, du_dy, du_dz, du_dt]
    ):
        raise ValueError("A first-order derivative is undefined.")

    # Second-order spatial derivatives
    d2u_dx2 = tape2.gradient(du_dx, x)
    d2u_dy2 = tape2.gradient(du_dy, y)
    d2u_dz2 = tape2.gradient(du_dz, z)

    del tape2

    derivatives = [
        du_dt,
        du_dx,
        du_dy,
        du_dz,
        d2u_dx2,
        d2u_dy2,
        d2u_dz2,
    ]

    if any(d is None for d in derivatives):
        raise ValueError("A required derivative is undefined.")

    # Convert derivatives to CPU NumPy arrays.
    return tuple(
        d.numpy()[0, :, 0]
        for d in derivatives
    )


# ============================================================
# EVALUATE PDE AND NEUMANN BC
# ============================================================

def evaluate_physics(
    model,
    sample,
    times,
    spatial_points,
    point_types,
    chunk_size,
):
    """
    Evaluate PDE and BC residuals at every timestep.

    PDE:
        du/dt - D * Laplacian(u) = 0

    Neumann BC:
        grad(u) dot n = 0

    The model is evaluated in small chunks.

    Returns:
        PDE MSE per timestep
        BC MSE per timestep
        BC MSE per face per timestep
        Raw sampled PDE and BC residuals
    """

    ic_coords = tf.convert_to_tensor(
        sample["ic_coords"],
        dtype=tf.float32,
    )

    ic_values = tf.convert_to_tensor(
        sample["ic_values"],
        dtype=tf.float32,
    )

    n_points = len(spatial_points)
    n_interior = np.sum(point_types == -1)

    n_faces = len(FACE_NAMES)

    # Store residuals for each timestep.
    pde_residuals = np.empty(
        (len(times), n_interior),
        dtype=np.float64,
    )

    # bc_residuals = np.empty(
    #     (len(times), n_faces, args.n_boundary),
    #     dtype=np.float64,
    # )

    n_boundary_per_face = np.sum(point_types == 0)

    bc_residuals = np.empty(
        (len(times), n_faces, n_boundary_per_face),
        dtype=np.float64,
    )



    for time_idx, time_value in enumerate(
        tqdm(times, desc="Evaluating physics")
    ):

        # Construct query coordinates (x,y,z,t).
        time_column = np.full(
            (n_points, 1),
            time_value,
            dtype=np.float32,
        )

        queries = np.concatenate(
            [spatial_points, time_column],
            axis=1,
        )

        # Output derivatives for this timestep.
        derivatives = [
            np.empty(n_points, dtype=np.float64)
            for _ in range(7)
        ]

        # Evaluate in GPU-friendly chunks.
        for start in range(0, n_points, chunk_size):

            end = min(start + chunk_size, n_points)

            q_chunk = queries[start:end][None, ...]

            chunk_derivatives = compute_derivatives_ad(
                model,
                q_chunk,
                ic_coords,
                ic_values,
            )

            for d, values in zip(
                derivatives, chunk_derivatives
            ):
                d[start:end] = values

        (
            du_dt,
            du_dx,
            du_dy,
            du_dz,
            d2u_dx2,
            d2u_dy2,
            d2u_dz2,
        ) = derivatives

        # ----------------------------------------------------
        # PDE RESIDUAL AT INTERIOR POINTS
        # ----------------------------------------------------

        laplacian = (
            d2u_dx2
            + d2u_dy2
            + d2u_dz2
        )

        pde_r = (
            du_dt
            - DIFFUSION_COEFFICIENT * laplacian
        )

        pde_residuals[time_idx] = pde_r[
            point_types == -1
        ]

        # ----------------------------------------------------
        # NEUMANN BC RESIDUAL AT BOUNDARY POINTS
        # ----------------------------------------------------

        # Spatial gradient at all evaluated points.
        gradients = np.stack(
            [du_dx, du_dy, du_dz],
            axis=1,
        )

        for face_id in range(n_faces):

            face_mask = point_types == face_id

            face_gradients = gradients[face_mask]

            # Outward normal of the current face.
            normal = FACE_NORMALS[face_id]

            # Neumann residual: grad(u) dot n
            normal_derivative = (
                face_gradients @ normal
            )

            bc_residuals[time_idx, face_id] = (
                normal_derivative
            )

    # ========================================================
    # AGGREGATE METRICS
    # ========================================================

    # PDE MSE for each timestep
    pde_mse_per_t = np.mean(
        pde_residuals**2,
        axis=1,
    )

    # BC MSE for each face and timestep: (T, 6)
    bc_mse_per_face_per_t = np.mean(
        bc_residuals**2,
        axis=2,
    )

    # BC MSE per timestep, averaging all faces and points
    bc_mse_per_t = np.mean(
        bc_residuals**2,
        axis=(1, 2),
    )

    return {
        "pde_residuals": pde_residuals,
        "bc_residuals": bc_residuals,
        "pde_mse_per_t": pde_mse_per_t,
        "bc_mse_per_t": bc_mse_per_t,
        "bc_mse_per_face_per_t": bc_mse_per_face_per_t,
        "pde_mse": np.mean(pde_mse_per_t),
        "bc_mse": np.mean(bc_mse_per_t),
    }


# ============================================================
# SAVE METRICS
# ============================================================

def save_results(
    results,
    times,
    spatial_points,
    point_types,
    spatial_indices
):
    model_name = Path(MODEL_PATH).stem

    results_dir = Path("results")

    predictions_dir = (
        results_dir / f"{model_name}_predictions"
    )

    predictions_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Do not overwrite previously saved volume predictions.
    filename = f"physics_ad_{args.split}_sample_{args.idx}_all_times.npz"

    save_path = predictions_dir / filename

    np.savez_compressed(
        save_path,

        # Evaluation settings
        times=times,
        diffusion_coefficient=DIFFUSION_COEFFICIENT,
        sample_index=args.idx,
        split=args.split,
        seed=args.seed,
        n_interior=np.sum(point_types == -1),
        n_boundary_per_face=np.sum(point_types == 0),
        spatial_indices=spatial_indices,
        grid_step=4,

        # Evaluation coordinates
        spatial_points=spatial_points,
        point_types=point_types,
        face_names=np.array(FACE_NAMES),

        # Raw residuals
        pde_residuals=results["pde_residuals"],
        bc_residuals=results["bc_residuals"],

        # Time-dependent metrics
        pde_mse_per_t=results["pde_mse_per_t"],
        bc_mse_per_t=results["bc_mse_per_t"],
        bc_mse_per_face_per_t=results[
            "bc_mse_per_face_per_t"
        ],

        # Overall metrics
        pde_mse=results["pde_mse"],
        bc_mse=results["bc_mse"],
    )

    print("\n========== RESULTS SAVED ==========")
    print(save_path)


# ============================================================
# MAIN
# ============================================================
def main():

    model, sample = load_model_and_sample()

    # Use the actual dataset time coordinates
    query_coords = np.asarray(sample["query_coords"])[0]

    # All timesteps from the dataset
    all_times = np.unique(query_coords[:, 3])

    # Select evaluation points using the complete dataset
    spatial_points, point_types, spatial_indices = (
        select_evaluation_points(
            query_coords=sample["query_coords"],
            times=all_times,
            n_interior=args.n_interior,
            n_boundary=args.n_boundary,
            seed=args.seed,
        )
    )

    # Evaluate only the first timestep
    # times = all_times[:1]
    times = all_times


    print("\n========== EVALUATION SETTINGS ==========")
    print("Interior points:", np.sum(point_types == -1))
    print("Boundary points per face:", np.sum(point_types == 0))
    print("Timesteps:", len(times))
    print("Total spatial points:", len(spatial_points))

    results = evaluate_physics(
        model=model,
        sample=sample,
        times=times,
        spatial_points=spatial_points,
        point_types=point_types,
        chunk_size=args.chunk_size,
    )

    print("\n========== PHYSICS RESULTS ==========")
    print(f"PDE MSE: {results['pde_mse']:.8e}")
    print(f"Neumann BC MSE: {results['bc_mse']:.8e}")

    for i, face_name in enumerate(FACE_NAMES):
        face_mse = np.mean(
            results["bc_mse_per_face_per_t"][:, i]
        )
        print(f"{face_name}: {face_mse:.8e}")

    save_results(
        results,
        times,
        spatial_points,
        point_types,
        spatial_indices,
    )


if __name__ == "__main__":
    main()
