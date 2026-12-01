"""Evaluate transient PINTO PDE/Neumann residuals on a configurable subgrid.

Defaults: CPU, step 8, chunks of 4, and first/middle/last stored times.
Larger --step means fewer query points; all IC tokens are always retained.
"""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import os
from pathlib import Path
import zipfile

import numpy as np

BASE = '32x32x32_dataset_t_do_06_60_timesteps_40_examples'
MODEL_PATH = 'saved_models/' + BASE + '_no_casual.keras'
DATASET_PATH = 'saved_dataset/' + BASE + '.npz'
SPLIT_PATH = 'saved_dataset/' + BASE + '_splits.npz'
DIFFUSION_COEFFICIENT = 0.1
FACE_NAMES = ['x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max']
FACE_NORMALS = np.array([[-1,0,0], [1,0,0], [0,-1,0], [0,1,0], [0,0,-1], [0,0,1]], dtype=np.float32)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'auto', 'gpu'], default='cpu',
                        help='auto uses a detected GPU, otherwise CPU; default: cpu')
    parser.add_argument('--gpu', choices=['0', '1'], default='0', help='CUDA GPU index, used only with --device auto/gpu')
    parser.add_argument('--idx', type=int, default=1, help='Position within --split, not original dataset ID')
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    parser.add_argument('--step', type=int, default=8,
                        help='Grid-index stride (1-30); include indices 0 and 31; larger is cheaper')
    parser.add_argument('--chunk-size', type=int, default=4, help='Query points per autodiff chunk; IC tokens stay complete')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--time-indices', type=int, nargs='+', help='Stored timestep indices 0-59; default: 0 30 59')
    group.add_argument('--all-times', action='store_true', help='Evaluate all 60 stored times (more expensive)')
    parser.add_argument('--model-path', type=Path, default=Path(MODEL_PATH))
    parser.add_argument('--dataset-path', type=Path, default=Path(DATASET_PATH))
    parser.add_argument('--split-path', type=Path, default=Path(SPLIT_PATH))
    parser.add_argument('--output-dir', type=Path, help='Default: results/<model>_predictions; existing files are refused')
    parser.add_argument('--dry-run', action='store_true', help='Print workload without importing TensorFlow or evaluating the model')
    args = parser.parse_args(argv)
    if args.chunk_size < 1 or not 1 <= args.step <= 30 or args.idx < 0:
        parser.error('Chunk size must be positive, --step must be 1-30, and --idx must be nonnegative.')
    if args.time_indices is not None:
        if len(set(args.time_indices)) != len(args.time_indices) or any(i < 0 or i >= 60 for i in args.time_indices):
            parser.error('--time-indices must be distinct indices from 0 through 59.')
        args.time_indices.sort()
    return args


def read_dataset_row(path, key, index):
    """Read one NPY row from an NPZ, following phase 1's bounded loading pattern."""
    with zipfile.ZipFile(path) as archive, archive.open(key + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
        if fortran or dtype.hasobject or not 0 <= index < shape[0]:
            raise ValueError('Expected a C-order numeric array with a valid sample index.')
        count = int(np.prod(shape[1:]))
        stream.seek(stream.tell() + index * count * dtype.itemsize)
        raw = stream.read(count * dtype.itemsize)
        if len(raw) != count * dtype.itemsize:
            raise ValueError('Incomplete dataset member: ' + key)
        return np.frombuffer(raw, dtype=dtype).reshape(shape[1:])


def load_sample(args):
    with np.load(args.split_path, allow_pickle=False) as splits:
        ids = splits['idx_' + args.split]
        if not 0 <= args.idx < len(ids):
            raise ValueError(f'Invalid {args.split} index {args.idx}; expected 0 through {len(ids)-1}.')
        dataset_id = int(ids[args.idx])
    sample = {key: read_dataset_row(args.dataset_path, key, dataset_id)[None]
              for key in ['query_coords', 'ic_coords', 'ic_values']}
    if sample['query_coords'].shape != (1, 60*32**3, 4):
        raise ValueError('Expected 60 time-major query blocks on the original 32³ grid.')
    if sample['ic_coords'].shape != (1,32**3,4) or sample['ic_values'].shape != (1,32**3,1):
        raise ValueError('Expected all 32768 IC tokens.')
    np.testing.assert_allclose(sample['ic_coords'][0,:,3], 0)
    np.testing.assert_array_equal(sample['query_coords'][0,:32**3,:3], sample['ic_coords'][0,:,:3])
    if not all(np.isfinite(a).all() for a in sample.values()):
        raise ValueError('Non-finite dataset values.')
    return sample, dataset_id


def select_evaluation_points(query_coords, times, step=8):
    """Use deterministic original-grid nodes, retaining both endpoints per axis.

    Boundary edges and corners are excluded, preserving the old face grouping.
    """
    if not isinstance(step, (int, np.integer)) or not 1 <= step <= 30:
        raise ValueError('--step must be an integer from 1 through 30.')
    coords = np.asarray(query_coords)
    if coords.shape != (1, len(times)*32**3, 4):
        raise ValueError('Expected (1, T*32³, 4) coordinates.')
    coords = coords[0].reshape(len(times),32**3,4)
    axis = np.linspace(0,1,32, dtype=np.float32)
    xyz = np.stack(np.meshgrid(axis,axis,axis,indexing='xy'),axis=-1).reshape(-1,3)
    for i, frame in enumerate(coords):
        np.testing.assert_array_equal(frame[:,:3], xyz)
        np.testing.assert_allclose(frame[:,3], times[i], atol=1e-7)
    indices = np.unique(np.append(np.arange(0,32,step),31))
    iy,ix,iz = np.meshgrid(indices,indices,indices,indexing='ij')
    flat = np.ravel_multi_index((iy.ravel(),ix.ravel(),iz.ravel()),(32,32,32))
    points = xyz[flat]
    walls = np.isclose(points,0) | np.isclose(points,1)
    interior = ~walls.any(axis=1)
    groups = [flat[interior]]
    types = [np.full(interior.sum(),-1,dtype=np.int32)]
    for face in range(6):
        normal_axis = face//2
        mask = np.isclose(points[:,normal_axis], face%2) & (walls.sum(axis=1)==1)
        groups.append(flat[mask])
        types.append(np.full(mask.sum(),face,dtype=np.int32))
    flat = np.concatenate(groups)
    return xyz[flat], np.concatenate(types), flat


def configure_tensorflow(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1' if args.device == 'cpu' else args.gpu
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    if args.device == 'cpu':
        tf.config.set_visible_devices([], 'GPU')
        device = '/CPU:0'
    elif gpus:
        tf.config.set_visible_devices([gpus[0]], 'GPU')
        try:
            tf.config.experimental.set_memory_growth(gpus[0], True)
        except (ValueError, RuntimeError) as error:
            print('GPU memory-growth control unavailable:', error)
        device = '/GPU:0'
    elif args.device == 'gpu':
        raise RuntimeError('No TensorFlow GPU detected. Use --device cpu or --device auto.')
    else:
        device = '/CPU:0'
        print('No TensorFlow GPU detected; using CPU.')
    print('Execution device:', device)
    return tf, device


def load_model(args, tf):
    from model_3d import FourierEmbedding
    return tf.keras.models.load_model(args.model_path,
        custom_objects={'PINTO>FourierEmbedding': FourierEmbedding}, compile=False)


# Autodiff and residual aggregation retain the existing evaluator's definitions.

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

    import tensorflow as tf

    query_coords = tf.convert_to_tensor(
        query_coords, dtype=tf.float32
    )

    # Split query coordinates
    x = query_coords[..., 0:1]
    y = query_coords[..., 1:2]
    z = query_coords[..., 2:3]
    t = query_coords[..., 3:4]

    # Outer tape calculates second spatial derivatives.
    with tf.GradientTape(persistent=True, watch_accessed_variables=False) as tape2:

        tape2.watch([x, y, z])

        # Inner tape calculates first derivatives.
        with tf.GradientTape(watch_accessed_variables=False) as tape1:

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
    arrays = tuple(d.numpy()[0, :, 0] for d in derivatives)
    if not all(np.isfinite(d).all() for d in arrays):
        raise FloatingPointError("Non-finite autodiff derivative encountered.")
    return arrays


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

    import tensorflow as tf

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


    n_boundary_per_face = np.sum(point_types == 0)

    bc_residuals = np.empty(
        (len(times), n_faces, n_boundary_per_face),
        dtype=np.float64,
    )



    for time_idx, time_value in enumerate(times):
        print(f'Evaluating physics: {time_idx+1}/{len(times)}, t={time_value:.5f}', flush=True)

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

        # Bound the attention and autodiff working memory with small chunks.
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

        # pde_r ima one residual for every sampled spatial point, including boundary points
        pde_r = (du_dt - DIFFUSION_COEFFICIENT * laplacian)

        # selects only the PDE residuals at interior points torej points of type -1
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




def output_path(args, time_indices):
    directory = args.output_dir or Path('results') / (args.model_path.stem + '_predictions')
    label = 'all_times' if len(time_indices) == 60 else 'times_' + '-'.join(map(str,time_indices))
    filename = f'physics_ad_{args.split}_sample_{args.idx}_step_{args.step}_{label}.npz'
    return directory / filename


def save_results(path, args, dataset_id, results, times, time_indices, points, types, indices, device):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create protects historical evaluations and repeated invocations.
    with path.open('xb') as handle:
        np.savez_compressed(handle, times=times, time_indices=time_indices,
            diffusion_coefficient=DIFFUSION_COEFFICIENT, sample_index=args.idx,
            dataset_id=dataset_id, split=args.split, n_interior=np.sum(types == -1),
            n_boundary_per_face=np.sum(types == 0), grid_step=args.step,
            query_chunk_size=args.chunk_size, device=device, model_path=str(args.model_path),
            spatial_indices=indices, spatial_points=points, point_types=types,
            face_names=np.array(FACE_NAMES), **results)
    print('Results saved:', path)


def main(argv=None):
    args = parse_arguments(argv)
    sample, dataset_id = load_sample(args)
    frames = sample['query_coords'][0].reshape(60,32**3,4)
    all_times = frames[:,0,3]
    np.testing.assert_allclose(all_times, np.linspace(0,.6,60), atol=1e-7)
    points, types, indices = select_evaluation_points(sample['query_coords'], all_times, args.step)
    if args.all_times:
        time_indices = np.arange(len(all_times))
    elif args.time_indices is not None:
        time_indices = np.array(args.time_indices)
    else:
        time_indices = np.array([0, len(all_times)//2, len(all_times)-1])
    times = all_times[time_indices]
    path = output_path(args, time_indices)
    print('Model:', args.model_path)
    print(f'Split: {args.split}; split-local index: {args.idx}; original dataset ID: {dataset_id}')
    print('Grid step:', args.step)
    print('PDE interior points per time:', np.sum(types == -1))
    print('BC points per face per time:', np.sum(types == 0), '(excluding edges and corners)')
    print('Time indices:', time_indices.tolist())
    print('Time coordinates:', times.tolist())
    print('Total evaluated queries:', len(times)*len(points))
    print('Query chunk size:', args.chunk_size, '; full IC tokens:', sample['ic_values'].shape[1])
    print('Output:', path)
    if args.dry_run:
        return
    if path.exists():
        raise FileExistsError(f'Output already exists: {path}. Choose a fresh --output-dir.')
    tf, device = configure_tensorflow(args)
    with tf.device(device):
        model = load_model(args, tf)
        results = evaluate_physics(model, sample, times, points, types, args.chunk_size)
    print(f'PDE MSE: {results["pde_mse"]:.8e}')
    print(f'Neumann BC MSE: {results["bc_mse"]:.8e}')
    for i, face in enumerate(FACE_NAMES):
        print(f'{face}: {np.mean(results["bc_mse_per_face_per_t"][:,i]):.8e}')
    save_results(path, args, dataset_id, results, times, time_indices, points, types, indices, device)


if __name__ == '__main__':
    main()
