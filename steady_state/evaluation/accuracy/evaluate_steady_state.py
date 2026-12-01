
"""Compare PINTO's prediction with a numerical steady-state solution."""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import argparse
import json
import shutil
import tempfile
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from model_3d import FourierEmbedding
from datasets import evaluate_gaussian_source_3d
from steady_state.evaluation.accuracy.numerical_steady_state_solver import numerical_steady_state_solver, numerical_steady_state_separable


# ============================================================
# 1. READ COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("run_dir", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--sample-index", type=int, default=0)
    selection.add_argument("--all-test", action="store_true",
                           help="Evaluate every test source and save averaged metrics")
    parser.add_argument("--testset-dir", type=Path,
                        help="Additional dataset folder containing dataset.npz, splits.npz and metadata.json")
    parser.add_argument("--include-original-test", action="store_true",
                        help="Report original and additional sets separately and combined")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--output-grid-size", type=int, default=None,
                        help="Evaluate on an N³ grid; source inputs remain unchanged")

    args = parser.parse_args()
    if args.testset_dir is not None and not args.all_test:
        parser.error("--testset-dir requires --all-test")
    if args.include_original_test and args.testset_dir is None:
        parser.error("--include-original-test requires --testset-dir")

    if args.chunk_size < 1:
        parser.error("Chunk size must be positive.")
    if args.output_grid_size is not None and args.output_grid_size < 3:
        parser.error("Output grid size must be at least 3.")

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

def predict_volume(model, coordinates, source_values, chunk_size, query_coordinates=None):

    # Source coordinates and values stay the same for every query
    source_coords = coordinates[None, :, :]
    source_values = source_values[None, :, :]
    if query_coordinates is None:
        query_coordinates = coordinates

    predictions = []

    # Predict only a small number of query points at a time
    for start in range(0, len(query_coordinates), chunk_size):

        end = start + chunk_size
        query_coords = query_coordinates[None, start:end, :]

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

    # Average squared error over every voxel, including the boundary.
    mse = float(np.mean(error**2))
    return {
        "relative_l2_error": relative_l2,
        "mean_absolute_error": float(np.mean(absolute_error)),
        "maximum_absolute_error": float(np.max(absolute_error)),
        "mean_squared_error": mse,
        "root_mean_square_error": float(np.sqrt(mse)),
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

def load_evaluation_model(path):
    """Load native Keras archives or legacy HDF5, regardless of extension."""
    if not h5py.is_hdf5(path):
        return tf.keras.models.load_model(path, compile=False)

    # Adapt legacy configuration in memory, preserving the original checkpoint.
    # A temporary .h5 copy selects Keras' HDF5 weight loader by suffix.
    with tempfile.TemporaryDirectory(prefix="pinto-evaluation-") as directory:
        legacy_path = Path(directory) / "model.h5"
        shutil.copyfile(path, legacy_path)
        # Keras 2 understands the original HDF5 configuration, including
        # MultiHeadAttention's saved input shapes. The conversion below is
        # specifically for Keras 3 and removes shapes that Keras 2 requires.
        keras_version = getattr(tf.keras, "__version__", None)
        if keras_version is None or int(keras_version.split(".")[0]) < 3:
            return tf.keras.models.load_model(
                legacy_path,
                custom_objects={"PINTO>FourierEmbedding": FourierEmbedding},
                compile=False,
            )
        with h5py.File(legacy_path, "r") as checkpoint:
            config = json.loads(checkpoint.attrs["model_config"])
            for layer in config["config"]["layers"]:
                if layer["class_name"] == "MultiHeadAttention":
                    shapes = {
                        key: layer["config"].get(key + "_shape")
                        for key in ("query", "key", "value")
                    }
                    # Keras 2 stored key/value tensor references in kwargs as
                    # raw triples. Keras 3 needs explicit symbolic tensors.
                    for index, node in enumerate(layer["inbound_nodes"]):
                        if isinstance(node, list) and len(node) == 1:
                            query = node[0]
                            kwargs = query[3]
                            if "value" not in kwargs:
                                continue

                            def tensor(reference, role):
                                return {
                                    "class_name": "__keras_tensor__",
                                    "config": {
                                        "shape": shapes[role],
                                        "dtype": layer["config"].get("dtype", "float32"),
                                        "keras_history": reference[:3],
                                    },
                                }

                            layer["inbound_nodes"][index] = {
                                "args": [tensor(query, "query"), tensor(kwargs["value"], "value")],
                                "kwargs": {
                                    **{k: v for k, v in kwargs.items() if k not in ("key", "value")},
                                    **({"key": tensor(kwargs["key"], "key")} if "key" in kwargs else {}),
                                },
                            }
                    for key in ("query_shape", "key_shape", "value_shape"):
                        layer["config"].pop(key, None)
            model = tf.keras.Model.from_config(
                config["config"], custom_objects={"PINTO>FourierEmbedding": FourierEmbedding}
            )
            # Keras 3 can order parallel branches differently. Match by layer
            # name, checking coverage and shapes rather than loading by position.
            weights = checkpoint["model_weights"]
            saved_names = {
                name.decode() if isinstance(name, bytes) else name
                for name in weights.attrs["layer_names"]
                if len(weights[name].attrs.get("weight_names", []))
            }
            model_names = {layer.name for layer in model.layers if layer.weights}
            if saved_names != model_names:
                raise ValueError("Checkpoint weighted layers do not match the saved model configuration.")
        model.load_weights(legacy_path, by_name=True, skip_mismatch=False)
        return model


def evaluate_sample(args, config, model):
    """Evaluate and save one sample using an already loaded model."""
    run_dir = args.run_dir

    # Select one held-out test source
    coordinates, source_values, source_index = load_test_source(
        run_dir, config, args.sample_index
    )

    source, shape = reconstruct_source_volume(
        coordinates, source_values
    )
    source_grid_shape = shape
    query_coordinates = coordinates
    if args.output_grid_size is not None:
        # Only output queries change. Attention still sees the original source
        # grid and values, exactly as it did during training.
        axis = np.linspace(0, 1, args.output_grid_size, dtype=np.float32)
        xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="xy")
        query_coordinates = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
        shape = (args.output_grid_size,) * 3  # Volume axes: y, x, z.
        dataset_path = Path(config.get("dataset") or run_dir / "dataset.npz")
        with np.load(dataset_path) as dataset:
            if "source_params" not in dataset:
                raise ValueError("A new output grid requires Gaussian source_params in the dataset.")
            params = dataset["source_params"][source_index]
        # The numerical solver needs S on its own grid. Evaluate the same
        # Gaussian analytically rather than interpolating coarse source values.
        source = evaluate_gaussian_source_3d(query_coordinates, params).reshape(shape)

    if config.get("single_source", False):
        print(f"Evaluating fitted training source {source_index}; NOT a held-out test.")
    else:
        print(f"Evaluating test source {source_index}")

    # Numerical ground truth
    # reference = numerical_steady_state_solver(
    #     source,
    #     D=config["diffusion"],
    #     delta_a=config["absorption"],
    #     robin_beta=config["robin_beta"],
    # )

    # FASTER ONE K SAM ENKRT NARDI LU MATRIKO
    reference = numerical_steady_state_separable(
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
        query_coordinates=query_coordinates,
    ).reshape(shape)

    if not np.isfinite(prediction).all():
        raise ValueError("PINTO produced NaN or infinite values.")

    # Calculate errors run_20261108_211751_076610
    metrics = calculate_metrics(reference, prediction)
    metrics["checkpoint"] = args.checkpoint

    metrics.update({
        "evaluation_mode": "single_source_fit" if config.get("single_source", False) else "held_out_test",
        "test_sample_index": args.sample_index,
        "dataset_source_index": source_index,
        "grid_shape": list(shape),
        "source_grid_shape": list(source_grid_shape),
        "diffusion": config["diffusion"],
        "absorption": config["absorption"],
        "robin_beta": config["robin_beta"],
    })

    # Create output directory
    output_dir = run_dir / "evaluation" / f"test_sample_{args.sample_index}"
    if getattr(args, "evaluation_root", None) is not None:
        output_dir = args.evaluation_root / f"test_sample_{args.sample_index}"
    if config.get("single_source", False):
        output_dir = run_dir / "evaluation" / "single_source_fit"
    # Keep final-epoch results separate from the existing best-model results.
    if args.checkpoint == "last":
        output_dir = output_dir.parent / "last" / output_dir.name
    if args.output_grid_size is not None:
        # Preserve the original coarse-grid evaluation.
        output_dir = output_dir / f"grid_{args.output_grid_size}"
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
        query_coords=query_coordinates,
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
    print("MSE:", metrics["mean_squared_error"])
    print("RMSE:", metrics["root_mean_square_error"])
    print("Maximum error:", metrics["maximum_absolute_error"])
    print("Results saved to:", output_dir)
    return metrics


def evaluate_test_set(run_dir, checkpoint="best", output_grid_size=None, chunk_size=128,
                      testset_dir=None, include_original_test=False):
    """Evaluate all held-out sources and return individual and mean metrics.

    Means give each source equal weight. In particular, mean RMSE is the
    average of the individual RMSEs, not the square root of mean MSE.
    """
    run_dir = Path(run_dir)
    if checkpoint not in ("best", "last") or chunk_size < 1:
        raise ValueError("Choose best/last and a positive chunk size.")
    if output_grid_size is not None and output_grid_size < 3:
        raise ValueError("Output grid size must be at least 3.")
    config = json.loads((run_dir / "config.json").read_text())
    if config.get("single_source", False):
        raise ValueError("Single-source fitting has no held-out test set; use --sample-index 0.")
    if include_original_test and testset_dir is None:
        raise ValueError("Including original tests requires an additional test set.")
    groups = [("original", config, run_dir / "evaluation")]
    summary_root = run_dir / "evaluation"
    if testset_dir is not None:
        from steady_state.evaluation.accuracy.generate_steady_state_testset import file_hash
        testset_dir = Path(testset_dir).resolve()
        metadata = json.loads((testset_dir / "metadata.json").read_text())
        if metadata["frozen_checkpoint_sha256"] != file_hash(run_dir / f"{checkpoint}.keras"):
            raise ValueError("Checkpoint differs from the model frozen when generating this test set.")
        original_dataset = Path(config.get("dataset") or run_dir / "dataset.npz")
        if metadata["original_dataset_sha256"] != file_hash(original_dataset):
            raise ValueError("Additional set was generated for a different original dataset.")
        # Check for accidental overlap even if the additional NPZ was edited.
        with np.load(original_dataset) as old, np.load(testset_dir / "dataset.npz") as new:
            a, b = old["source_params"], new["source_params"]
            if np.all(a[:, None, :] == b[None, :, :], axis=-1).any():
                raise ValueError("Additional sources overlap the original dataset.")
            if len(np.unique(b, axis=0)) != len(b):
                raise ValueError("Additional dataset contains duplicate sources.")
        summary_root = testset_dir / "evaluation"
        additional_config = dict(config, dataset=str(testset_dir / "dataset.npz"),
                                 splits=str(testset_dir / "splits.npz"))
        groups = [("additional", additional_config, summary_root / "additional")]
        if include_original_test:
            groups.insert(0, ("original", config, summary_root / "original"))

    model = load_evaluation_model(run_dir / f"{checkpoint}.keras")
    samples = []
    for group, group_config, evaluation_root in groups:
        split_path = Path(group_config.get("splits") or run_dir / "splits.npz")
        with np.load(split_path) as splits:
            count = len(splits["idx_test"])
        if count == 0:
            raise ValueError(f"The {group} test split is empty.")
        for index in range(count):
            print(f"\n{group} test sample {index + 1}/{count}", flush=True)
            args = argparse.Namespace(run_dir=run_dir, checkpoint=checkpoint,
                                      output_grid_size=output_grid_size,
                                      chunk_size=chunk_size, sample_index=index,
                                      evaluation_root=evaluation_root)
            metrics = evaluate_sample(args, group_config, model)
            metrics["test_group"] = group
            samples.append(metrics)
    number_of_samples = len(samples)

    metric_names = ("relative_l2_error", "mean_absolute_error", "mean_squared_error",
                    "root_mean_square_error", "maximum_absolute_error")
    averages = {}
    valid_counts = {}
    for name in metric_names:
        # Relative L2 is undefined for an identically zero reference. Report
        # its valid sample count rather than silently treating it as zero.
        values = [sample[name] for sample in samples if sample[name] is not None]
        averages[name] = float(np.mean(values)) if values else None
        valid_counts[name] = len(values)
    report = {"checkpoint": checkpoint, "number_of_samples": number_of_samples,
              "averaging": "Arithmetic mean of per-source metrics, equal weight per source",
              "mean_metrics": averages, "valid_sample_counts": valid_counts,
              "worst_absolute_error": max(s["maximum_absolute_error"] for s in samples),
              "samples": samples}
    report["group_summaries"] = {}
    for group, _, _ in groups:
        subset = [s for s in samples if s["test_group"] == group]
        means = {}
        for name in metric_names:
            values = [s[name] for s in subset if s[name] is not None]
            means[name] = float(np.mean(values)) if values else None
        report["group_summaries"][group] = {"number_of_samples": len(subset), "mean_metrics": means}
    if testset_dir is not None:
        report["testset_dir"] = str(testset_dir)
        report["checkpoint_sha256"] = metadata["frozen_checkpoint_sha256"]
    output_dir = summary_root
    if checkpoint == "last":
        output_dir = output_dir / "last"
    if output_grid_size is not None:
        output_dir = output_dir / f"grid_{output_grid_size}"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / ("combined_test_set_metrics.json" if include_original_test else "test_set_metrics.json")
    summary_path.write_text(json.dumps(report, indent=2) + "\n")
    print("\nMean test-set metrics:")
    print(json.dumps(averages, indent=2))
    if testset_dir is not None:
        print("Separate group summaries:")
        print(json.dumps(report["group_summaries"], indent=2))
    print("Summary saved to:", summary_path)
    return report


def main():
    args = parse_args()
    if args.all_test:
        evaluate_test_set(args.run_dir, args.checkpoint, args.output_grid_size, args.chunk_size,
                          args.testset_dir, args.include_original_test)
    else:
        config = json.loads((args.run_dir / "config.json").read_text())
        model = load_evaluation_model(args.run_dir / f"{args.checkpoint}.keras")
        evaluate_sample(args, config, model)


if __name__ == "__main__":
    main()
