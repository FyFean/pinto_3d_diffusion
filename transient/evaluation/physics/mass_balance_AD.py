"""Mass-balance diagnostic for the 3D transient PINTO model.

Run from the repository folder:
    python mass_balance_AD.py --device auto --gpu-memory-mb 2048
    python mass_balance_AD.py --device cpu

After manually checking GPU availability, explicit selection is also supported:
    python mass_balance_AD.py --device 1 --manual-device --gpu-memory-mb 2048

Requires datasets.py, model_3d.py, saved_models/, saved_dataset/.
Numerical spatial/time integration causes quadrature error; confirm convergence
before interpreting PDE-vs-boundary contributions.
"""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


from pathlib import Path
import argparse
import csv
import os
import numpy as np

# ============================================================
# SETTINGS: CHANGE THESE AS NEEDED
# ============================================================
BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_NAME = "32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual"
# To check the higher-BC model, append "_bc_w_bigger_01" above.
MODEL_PATH = BASE_DIR / "saved_models" / f"{MODEL_NAME}.keras"
DATASET_PATH = BASE_DIR / "saved_dataset" / "32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz"
SPLIT_PATH = BASE_DIR / "saved_dataset" / "32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz"
OUTPUT_DIR = BASE_DIR / "results" / f"{MODEL_NAME}_mass_balance"

SAMPLE_INDICES = list(range(8)) # 0-based positions in test_set; use list(range(8)) for all
GRID_N = 32           # Start with 16; repeat with 32 to check convergence
N_TIMES = 60          # Start with 10; repeat with 30 or 60
CHUNK_SIZE = 64       # AD + 32768 IC tokens may use considerable memory
DIFFUSION = 0.1
T_END = 0.6

# ============================================================
# AUTOMATIC DIFFERENTIATION
# ============================================================
def compute_derivatives_ad(model, query_coords, ic_coords, ic_values):
    """Returns u, du/dt, du/dx, du/dy, du/dz, d2u/dx2, d2u/dy2, d2u/dz2.

    query_coords: (1, Nq, 4), ic_coords: (1, Nic, 4),
    ic_values: (1, Nic, 1). Results are vectors of length Nq.
    This method assumes that query predictions do not interact with each other.
    """
    import tensorflow as tf
    q = tf.convert_to_tensor(query_coords, dtype=tf.float32)
    ic = tf.convert_to_tensor(ic_coords, dtype=tf.float32)
    v = tf.convert_to_tensor(ic_values, dtype=tf.float32)

    x, y, z, t = [q[..., i:i+1] for i in range(4)]

    with tf.GradientTape(persistent=True, watch_accessed_variables=False) as tape2:
        tape2.watch([x, y, z])
        with tf.GradientTape(watch_accessed_variables=False) as tape1:
            tape1.watch([x, y, z, t])
            u = model([
                x, y, z, t,
                ic[..., 0:1], ic[..., 1:2],
                ic[..., 2:3], ic[..., 3:4], v,
            ], training=False)
        first = tape1.gradient(u, [x, y, z, t])

    if any(d is None for d in first):
        raise ValueError("Undefined first-order gradient")
    ux, uy, uz, ut = first
    uxx = tape2.gradient(ux, x)
    uyy = tape2.gradient(uy, y)
    uzz = tape2.gradient(uz, z)
    del tape2
    if any(d is None for d in (uxx, uyy, uzz)):
        raise ValueError("Undefined second-order gradient")
    out = [u, ut, ux, uy, uz, uxx, uyy, uzz]
    arrays = [d.numpy().reshape(-1).astype(np.float64) for d in out]
    if not all(np.isfinite(a).all() for a in arrays):
        raise FloatingPointError("Non-finite model value or derivative")
    return arrays


def make_cached_model(model, ic_coords, ic_values):
    """Encode one complete IC once; reuse features only at this fixed model state.

    Inference only: do not reuse this cache after changing model weights or ICs.
    Coordinate differentiation still passes through the entire query network.
    """
    import tensorflow as tf
    if any(isinstance(layer, (tf.keras.layers.BatchNormalization,
                              tf.keras.layers.Dropout)) for layer in model.layers):
        raise ValueError("Context caching requires deterministic query-independent inference")
    key = model.get_layer("key_enc_dense_2").output
    value = model.get_layer("val_enc_dense_2").output
    encoder = tf.keras.Model(model.inputs[4:], [key, value])
    query_model = tf.keras.Model([*model.inputs[:4], key, value], model.output)
    inputs = [tf.convert_to_tensor(ic_coords[..., i:i+1], tf.float32) for i in range(4)]
    inputs.append(tf.convert_to_tensor(ic_values, tf.float32))
    features = encoder(inputs, training=False)

    def cached(inputs, training=False):
        if training:
            raise ValueError("IC feature cache is for inference only")
        return query_model([*inputs[:4], *features], training=False)

    # Validate values AND the first/second coordinate derivatives independently
    # against the original model, including an interior and a boundary point.
    probes = np.array([[[.23, .47, .71, 0.0], [0.0, .36, .64, .3]]], np.float32)
    expected = compute_derivatives_ad(model, probes, ic_coords, ic_values)
    actual = compute_derivatives_ad(cached, probes, ic_coords, ic_values)
    for name, left, right in zip(("u", "ut", "ux", "uy", "uz", "uxx", "uyy", "uzz"), actual, expected):
        np.testing.assert_allclose(left, right, rtol=3e-3, atol=2e-5,
                                   err_msg=f"Cached inference check failed for {name}")
    print("IC context cached; values and coordinate derivatives verified.", flush=True)
    return cached


def trap3(a, coords):
    return float(np.trapz(np.trapz(np.trapz(a, coords, axis=2), coords, axis=1), coords, axis=0))


def trap2(a, coords):
    return float(np.trapz(np.trapz(a, coords, axis=1), coords, axis=0))


def cumulative_trapezoid(y, t):
    return np.r_[0.0, np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))]


def initial_mass_from_tokens(ic_coords, ic_values):
    """Map IC tokens to a 32^3 grid via coordinates; avoid flatten-order assumptions."""
    xyz = np.asarray(ic_coords[0, :, :3], dtype=np.float64)
    vals = np.asarray(ic_values[0, :, 0], dtype=np.float64)
    axes = [np.unique(xyz[:, i]) for i in range(3)]
    shape = tuple(len(a) for a in axes)
    if int(np.prod(shape)) != len(vals):
        raise ValueError("IC tokens are not a complete regular 3D grid")
    indices = [np.searchsorted(axes[i], xyz[:, i]) for i in range(3)]
    flat = np.ravel_multi_index(tuple(indices), shape)
    if np.unique(flat).size != len(vals):
        raise ValueError("Duplicate IC coordinates")
    field = np.empty(shape, dtype=np.float64)
    field[tuple(indices)] = vals
    # original IC is on [0,1]^3
    return float(np.trapz(np.trapz(np.trapz(field, axes[2], axis=2), axes[1], axis=1), axes[0], axis=0))


def evaluate_case(model, ic_coords, ic_values, grid_n, times, chunk_size, diffusion, guard=None):
    cached_model = make_cached_model(model, ic_coords, ic_values)
    xs = np.linspace(0.0, 1.0, grid_n, dtype=np.float32)
    xx, yy, zz = np.meshgrid(xs, xs, xs, indexing="ij")
    xyz = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    shape = (grid_n, grid_n, grid_n)
    masses, pde, flux = [], [], []

    for k, time in enumerate(times):
        if guard is not None:
            guard()
        q = np.column_stack((xyz, np.full(len(xyz), time, dtype=np.float32)))
        chunks = [[] for _ in range(8)]
        for start in range(0, len(q), chunk_size):
            outputs = compute_derivatives_ad(cached_model, q[None, start:start+chunk_size], ic_coords, ic_values)
            for buffer, values in zip(chunks, outputs):
                buffer.append(values)
        u, ut, ux, uy, uz, uxx, uyy, uzz = [
            np.concatenate(parts).reshape(shape) for parts in chunks
        ]
        residual = ut - diffusion * (uxx + uyy + uzz)
        surface_integral = (
            trap2(ux[-1, :, :], xs) - trap2(ux[0, :, :], xs)
            + trap2(uy[:, -1, :], xs) - trap2(uy[:, 0, :], xs)
            + trap2(uz[:, :, -1], xs) - trap2(uz[:, :, 0], xs)
        )
        masses.append(trap3(u, xs))
        pde.append(trap3(residual, xs))
        flux.append(diffusion * surface_integral)
        print(f"  time {k + 1:>2}/{len(times)}: t={time:.3f}, M={masses[-1]:.6g}, "
              f"PDE_rate={pde[-1]:+.6g}, flux_rate={flux[-1]:+.6g}", flush=True)

    masses = np.asarray(masses)
    pde = np.asarray(pde)
    flux = np.asarray(flux)
    pred_initial_mass = masses[0]
    if np.isclose(pred_initial_mass, 0.0):
        raise ValueError("Predicted initial mass too close to zero")
    true_initial_mass = initial_mass_from_tokens(ic_coords, ic_values)

    # All percentages use the same predicted t=0 mass, for self-drift comparison.
    actual = 100.0 * (masses - pred_initial_mass) / pred_initial_mass
    pde_integrated = 100.0 * cumulative_trapezoid(pde, times) / pred_initial_mass
    flux_integrated = 100.0 * cumulative_trapezoid(flux, times) / pred_initial_mass
    total = pde_integrated + flux_integrated
    mismatch = actual - total
    return {
        "t": np.asarray(times), "mass": masses,
        "pde_rate": pde, "flux_rate": flux,
        "actual_pct": actual, "pde_pct": pde_integrated,
        "flux_pct": flux_integrated, "sum_pct": total, "mismatch_pp": mismatch,
        "true_initial_mass": true_initial_mass,
        "pred_initial_mass": pred_initial_mass,
        "initial_mass_error_pct": 100 * (pred_initial_mass - true_initial_mass) / true_initial_mass,
    }


def plot_case(res, label, filepath):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.7))
    t = res["t"]
    ax.plot(t, res["actual_pct"], color="black", linewidth=2.4, label="Dejanska sprememba mase")
    ax.plot(t, res["pde_pct"], "--", linewidth=1.8, label="Prispevek ostanka PDE")
    ax.plot(t, res["flux_pct"], "--", linewidth=1.8, label="Prispevek robnega toka")
    ax.plot(t, res["sum_pct"], ":", linewidth=2, color="gray", label="Vsota prispevkov")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(title=label, xlabel="Čas", ylabel="Sprememba mase glede na PINTO pri t=0 (%)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(filepath, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "0", "1"], default="auto")
    parser.add_argument("--gpu-memory-mb", type=int, default=2048)
    parser.add_argument("--manual-device", action="store_true",
                        help="You check GPU availability; skip automatic availability guards")
    args = parser.parse_args()
    if args.gpu_memory_mb < 1 or (args.manual_device and args.device == "auto"):
        parser.error("Positive GPU memory cap and explicit device for manual selection required")
    from scripts.gpu_selection import inspect_gpus, select_gpu, ensure_gpu_still_idle
    if args.manual_device:
        chosen = None if args.device == "cpu" else args.device
    elif args.device == "cpu":
        chosen = None
    else:
        chosen = select_gpu(inspect_gpus(), args.device, args.gpu_memory_mb)
    # Select the physical GPU before importing TensorFlow or model modules.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1" if chosen is None else chosen
    import tensorflow as tf
    tf.config.experimental.enable_tensor_float_32_execution(False)
    gpus = tf.config.list_physical_devices("GPU")
    if chosen is None:
        tf.config.set_visible_devices([], "GPU")
    elif not gpus:
        raise RuntimeError(f"Requested GPU {chosen}, but TensorFlow detects no GPU")
    else:
        for gpu in gpus:
            tf.config.set_logical_device_configuration(gpu, [
                tf.config.LogicalDeviceConfiguration(memory_limit=args.gpu_memory_mb)])
    guard = (lambda: None) if args.manual_device else lambda: ensure_gpu_still_idle(chosen)
    print("Device:", "CPU" if chosen is None else f"GPU {chosen}",
          "; GPU memory cap (MiB):", args.gpu_memory_mb, flush=True)
    from datasets import load_pinto_dataset
    from model_3d import FourierEmbedding
    for path in (MODEL_PATH, DATASET_PATH, SPLIT_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, test_set = load_pinto_dataset(str(DATASET_PATH), str(SPLIT_PATH))
    guard()
    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects={"PINTO>FourierEmbedding": FourierEmbedding},
        compile=False,
    )
    print("TensorFlow GPUs:", tf.config.list_physical_devices("GPU"))
    times = np.linspace(0.0, T_END, N_TIMES, dtype=np.float32)
    n_test = test_set["ic_values"].shape[0]
    split = np.load(SPLIT_PATH)
    dataset_ids = split["idx_test"]
    summary_rows = []
    for idx in SAMPLE_INDICES:
        if not 0 <= idx < n_test:
            raise IndexError(f"Test index {idx} outside 0..{n_test-1}")
        original_id = int(dataset_ids[idx])
        print(f"\n=== Test position {idx}, dataset ID {original_id} ===", flush=True)
        ic_coords = np.asarray(test_set["ic_coords"][idx:idx+1], dtype=np.float32)
        ic_values = np.asarray(test_set["ic_values"][idx:idx+1], dtype=np.float32)
        guard()
        res = evaluate_case(model, ic_coords, ic_values, GRID_N, times, CHUNK_SIZE, DIFFUSION, guard=guard)
        filename = f"mass_balance_id_{original_id}_n{GRID_N}_nt{N_TIMES}"
        np.savez_compressed(OUTPUT_DIR / f"{filename}.npz", **res)
        plot_case(res, f"Masna bilanca — ID {original_id}", OUTPUT_DIR / f"{filename}.png")
        row = {
            "dataset_id": original_id,
            "test_position": idx,
            "grid_n": GRID_N,
            "n_times": N_TIMES,
            "initial_mass_error_pct": res["initial_mass_error_pct"],
            "final_actual_pct": res["actual_pct"][-1],
            "final_pde_pct": res["pde_pct"][-1],
            "final_boundary_pct": res["flux_pct"][-1],
            "final_sum_pct": res["sum_pct"][-1],
            "final_mismatch_pp": res["mismatch_pp"][-1],
            "max_abs_mismatch_pp": np.max(np.abs(res["mismatch_pp"])),
        }
        summary_rows.append(row)
        print("\nFinal mass-balance comparison (% of PINTO M(t=0)):")
        for key, value in row.items():
            print(f"  {key}: {value:.5g}" if isinstance(value, (float, np.floating)) else f"  {key}: {value}")
    out_csv = OUTPUT_DIR / f"summary_n{GRID_N}_nt{N_TIMES}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    print("\nResults saved to:", OUTPUT_DIR)
    print("IMPORTANT: rerun with finer GRID_N and N_TIMES to verify the integration mismatch converges.")


if __name__ == "__main__":
    main()
