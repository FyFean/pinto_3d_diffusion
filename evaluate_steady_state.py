
"""Compare PINTO's prediction with a numerical steady-state solution."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from model_3d import FourierEmbedding
from numerical_steady_state_solver import numerical_steady_state_solver


# ============================================================
# 1. READ COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=128)

    args = parser.parse_args()

    if args.chunk_size < 1:
        parser.error("Chunk size must be positive.")

    return args


# ============================================================
# 2. LOAD ONE TEST SOURCE
# ============================================================

def load_test_source(run_dir, config, sample_index):

    # Default paths for a generated dataset
    dataset_path = run_dir / "dataset.npz"
    split_path = run_dir / "splits.npz"

    # Use external dataset paths if training used an existing dataset
    if config.get("dataset") is not None:
        dataset_path = Path(config["dataset"])
        split_path = Path(config["splits"])

    # A single-source fitting run has no held-out test set. Evaluate its training
    # source explicitly, without calling the result a generalization test.
    with np.load(split_path) as splits:
        if config.get("single_source", False):
            test_indices = splits["idx_train"]
        else:
            test_indices = splits["idx_test"]

        if sample_index < 0 or sample_index >= len(test_indices):
            raise ValueError("Invalid test sample index.")

        source_index = int(test_indices[sample_index])

        if not config.get("single_source", False):
            if source_index in splits["idx_train"] or source_index in splits["idx_val"]:
                raise ValueError("Test source also appears in training or validation.")

    # Load that source's coordinates and values
    with np.load(dataset_path) as dataset:
        coordinates = dataset["source_coords"][source_index]
        source_values = dataset["source_values"][source_index]

    return coordinates, source_values, source_index


# ============================================================
# 3. RECONSTRUCT THE 3D SOURCE VOLUME
# ============================================================

def reconstruct_source_volume(coordinates, source_values):

    x = np.unique(coordinates[:, 0])
    y = np.unique(coordinates[:, 1])
    z = np.unique(coordinates[:, 2])

    shape = (len(y), len(x), len(z))

    # Check that coordinates form the expected regular grid
    for axis in (x, y, z):
        expected_axis = np.linspace(0, 1, len(axis))

        if len(axis) < 3 or not np.allclose(axis, expected_axis):
            raise ValueError("Expected a regular grid on [0,1]^3.")

    xx, yy, zz = np.meshgrid(x, y, z, indexing="xy")
    expected_coordinates = np.stack(
        [xx, yy, zz], axis=-1
    ).reshape(-1, 3)

    if coordinates.shape != expected_coordinates.shape:
        raise ValueError("Unexpected coordinate shape.")

    if not np.allclose(coordinates, expected_coordinates):
        raise ValueError("Incorrect coordinate ordering.")

    source_volume = source_values.reshape(shape)

    return source_volume, shape


# ============================================================
# 4. PREDICT THE COMPLETE VOLUME USING PINTO
# ============================================================

def predict_volume(model, coordinates, source_values, chunk_size):

    # Source coordinates and values stay the same for every query
    source_coords = coordinates[None, :, :]
    source_values = source_values[None, :, :]

    predictions = []

    # Predict only a small number of query points at a time
    for start in range(0, len(coordinates), chunk_size):

        end = start + chunk_size
        query_coords = coordinates[None, start:end, :]

        model_inputs = [
            query_coords[..., 0:1],
            query_coords[..., 1:2],
            query_coords[..., 2:3],
            source_coords[..., 0:1],
            source_coords[..., 1:2],
            source_coords[..., 2:3],
            source_values,
        ]

        output = model(model_inputs, training=False)

        predictions.append(output.numpy()[0, :, 0])

    return np.concatenate(predictions)


# ============================================================
# 5. CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(reference, prediction):

    error = prediction - reference
    absolute_error = np.abs(error)

    reference_norm = np.linalg.norm(reference)

    relative_l2 = None

    if reference_norm > 0:
        relative_l2 = float(
            np.linalg.norm(error) / reference_norm
        )

    return {
        "relative_l2_error": relative_l2,
        "mean_absolute_error": float(np.mean(absolute_error)),
        "maximum_absolute_error": float(np.max(absolute_error)),
        "root_mean_square_error": float(np.sqrt(np.mean(error**2))),
    }


# ============================================================
# 6. PLOT SOURCE, REFERENCE, PREDICTION, AND ERROR
# ============================================================

def save_slice_plot(source, reference, prediction, output_path):

    # Find where the Gaussian source reaches its maximum
    iy, ix, iz = np.unravel_index(
        np.argmax(source), source.shape
    )

    H, W, Z = source.shape

    error = np.abs(prediction - reference)

    fields = [
        ("Source S", source),
        ("Numerical reference", reference),
        ("PINTO prediction", prediction),
        ("Absolute error", error),
    ]

    # Common color scale for numerical reference and PINTO
    solution_min = min(0.0, reference.min(), prediction.min())
    solution_max = max(reference.max(), prediction.max())

    fig, axes = plt.subplots(
        4, 3, figsize=(12, 13), constrained_layout=True
    )

    for row, (name, volume) in enumerate(fields):

        slices = [
            volume[:, :, iz],
            volume[iy, :, :].T,
            volume[:, ix, :].T,
        ]

        slice_titles = [
            f"XY slice, z={iz/(Z-1):.2f}",
            f"XZ slice, y={iy/(H-1):.2f}",
            f"YZ slice, x={ix/(W-1):.2f}",
        ]

        if name in ("Numerical reference", "PINTO prediction"):
            vmin, vmax = solution_min, solution_max
        else:
            vmin, vmax = 0.0, volume.max()

        if vmax <= vmin:
            vmax = vmin + 1e-12

        for col, slice_2d in enumerate(slices):

            ax = axes[row, col]

            image = ax.imshow(
                slice_2d,
                cmap="magma",
                origin="lower",
                extent=(0, 1, 0, 1),
                vmin=vmin,
                vmax=vmax,
            )

            ax.set_title(f"{name} | {slice_titles[col]}")

            ax.set_xlabel(["x", "x", "y"][col])
            ax.set_ylabel(["y", "z", "z"][col])

        fig.colorbar(image, ax=axes[row, :].tolist(), shrink=0.8)

    fig.suptitle("PINTO vs Numerical Steady-State Solution")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ============================================================
# 7. MAIN EVALUATION
# ============================================================

def main():

    args = parse_args()
    run_dir = args.run_dir

    # Load training configuration and best model
    config = json.loads((run_dir / "config.json").read_text())

    model = tf.keras.models.load_model(
        run_dir / "best.keras",
        compile=False
    )

    # Select one held-out test source
    coordinates, source_values, source_index = load_test_source(
        run_dir, config, args.sample_index
    )

    source, shape = reconstruct_source_volume(
        coordinates, source_values
    )

    if config.get("single_source", False):
        print(f"Evaluating fitted training source {source_index}; NOT a held-out test.")
    else:
        print(f"Evaluating test source {source_index}")

    # Numerical ground truth
    reference = numerical_steady_state_solver(
        source,
        D=config["diffusion"],
        delta_a=config["absorption"],
        robin_beta=config["robin_beta"],
    )

    # PINTO prediction
    prediction = predict_volume(
        model,
        coordinates,
        source_values,
        args.chunk_size,
    ).reshape(shape)

    if not np.isfinite(prediction).all():
        raise ValueError("PINTO produced NaN or infinite values.")

    # Calculate errors run_20261108_211751_076610
    metrics = calculate_metrics(reference, prediction)

    metrics.update({
        "evaluation_mode": "single_source_fit" if config.get("single_source", False) else "held_out_test",
        "test_sample_index": args.sample_index,
        "dataset_source_index": source_index,
        "grid_shape": list(shape),
        "diffusion": config["diffusion"],
        "absorption": config["absorption"],
        "robin_beta": config["robin_beta"],
    })

    # Create output directory
    output_dir = run_dir / "evaluation" / f"test_sample_{args.sample_index}"
    if config.get("single_source", False):
        output_dir = run_dir / "evaluation" / "single_source_fit"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save metrics
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )

    # Save volumes
    np.savez_compressed(
        output_dir / "volumes.npz",
        source=source,
        reference=reference,
        prediction=prediction,
        absolute_error=np.abs(prediction - reference),
    )

    # Save comparison figure
    save_slice_plot(
        source,
        reference,
        prediction,
        output_dir / "comparison.png"
    )

    print("Relative L2:", metrics["relative_l2_error"])
    print("MAE:", metrics["mean_absolute_error"])
    print("RMSE:", metrics["root_mean_square_error"])
    print("Maximum error:", metrics["maximum_absolute_error"])
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()
