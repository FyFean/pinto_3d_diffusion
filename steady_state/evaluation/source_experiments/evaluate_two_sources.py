"""Evaluate a model trained on single Gaussians with two active sources."""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import argparse
import json
from pathlib import Path

import numpy as np

from datasets import evaluate_gaussian_source_3d
from steady_state.evaluation.accuracy.evaluate_steady_state import (
    load_evaluation_model, load_test_source, reconstruct_source_volume,
    predict_volume, calculate_metrics, save_slice_plot,
)
from steady_state.evaluation.accuracy.numerical_steady_state_solver import numerical_steady_state_solver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--sample-indices", type=int, nargs=2, default=[0, 1],
                        help="Two distinct indices in the held-out test set")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--output-grid-size", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=128)
    args = parser.parse_args()
    if args.chunk_size < 1 or (args.output_grid_size is not None and args.output_grid_size < 3):
        parser.error("Chunk size must be positive and output grid size at least 3.")
    if args.sample_indices[0] == args.sample_indices[1]:
        parser.error("Choose two different test examples.")

    config = json.loads((args.run_dir / "config.json").read_text())
    if config.get("single_source", False):
        raise ValueError("This script requires two held-out test sources, not a single-source fit.")
    coords_1, values_1, index_1 = load_test_source(args.run_dir, config, args.sample_indices[0])
    coords_2, values_2, index_2 = load_test_source(args.run_dir, config, args.sample_indices[1])
    if coords_1.shape != coords_2.shape or not np.allclose(coords_1, coords_2):
        raise ValueError("Both sources must use the same coordinate grid.")

    # Two sources in ONE volume: keep the keys and sum their values at each
    # position. Do not concatenate duplicate keys or average the amplitudes.
    combined_values = values_1 + values_2
    source, shape = reconstruct_source_volume(coords_1, combined_values)
    source_shape = shape
    queries = coords_1
    if args.output_grid_size is not None:
        n = args.output_grid_size
        axis = np.linspace(0, 1, n, dtype=np.float32)
        queries = np.stack(np.meshgrid(axis, axis, axis, indexing="xy"), axis=-1).reshape(-1, 3)
        shape = (n, n, n)
        dataset_path = Path(config.get("dataset") or args.run_dir / "dataset.npz")
        with np.load(dataset_path) as dataset:
            if "source_params" not in dataset:
                raise ValueError("A new output grid requires saved Gaussian parameters.")
            source = (evaluate_gaussian_source_3d(queries, dataset["source_params"][index_1])
                      + evaluate_gaussian_source_3d(queries, dataset["source_params"][index_2])).reshape(shape)

    model = load_evaluation_model(args.run_dir / f"{args.checkpoint}.keras")
    print(f"Combining dataset sources {index_1} and {index_2}. No retraining.", flush=True)
    print("Computing numerical reference...", flush=True)
    reference = numerical_steady_state_solver(source, D=config["diffusion"],
                                             delta_a=config["absorption"],
                                             robin_beta=config["robin_beta"])
    print("Predicting the combined source field...", flush=True)
    prediction = predict_volume(model, coords_1, combined_values, args.chunk_size,
                                query_coordinates=queries).reshape(shape)
    if not np.isfinite(prediction).all():
        raise ValueError("Model produced non-finite predictions.")
    metrics = calculate_metrics(reference, prediction)
    metrics.update(checkpoint=args.checkpoint, evaluation_mode="two_source_generalization",
                   test_sample_indices=args.sample_indices, dataset_source_indices=[index_1, index_2],
                   grid_shape=list(shape), source_grid_shape=list(source_shape),
                   diffusion=config["diffusion"], absorption=config["absorption"],
                   robin_beta=config["robin_beta"], source_combination="S1 + S2, no normalization")
    first, second = args.sample_indices
    output = args.run_dir / "evaluation" / "two_sources" / args.checkpoint / f"samples_{first}_{second}"
    if args.output_grid_size is not None:
        output = output / f"grid_{args.output_grid_size}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(output / "volumes.npz", source=source, reference=reference,
                        prediction=prediction, absolute_error=np.abs(prediction - reference),
                        query_coords=queries)
    # As in single-source evaluation, these slices pass through the strongest
    # source-grid peak; a second peak can lie outside the selected planes.
    save_slice_plot(source, reference, prediction, output / "comparison.png")
    print(json.dumps(metrics, indent=2))
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()
