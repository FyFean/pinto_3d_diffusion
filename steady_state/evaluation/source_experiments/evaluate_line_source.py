"""Evaluate the steady-state model with a smooth, finite line source."""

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

from steady_state.evaluation.accuracy.evaluate_steady_state import (
    load_evaluation_model, load_test_source, reconstruct_source_volume,
    predict_volume, calculate_metrics, save_slice_plot,
)
from steady_state.evaluation.accuracy.numerical_steady_state_solver import numerical_steady_state_solver


def line_source(coordinates, start, end, width, amplitude):
    """Gaussian of distance to a segment: a tube with rounded end caps.

    Width is a spatial standard deviation; amplitude is the peak source value,
    not a normalization of the total source strength.
    """
    direction = end - start
    fraction = ((coordinates - start) @ direction) / np.dot(direction, direction)
    closest = start + np.clip(fraction, 0, 1)[:, None] * direction
    distance_squared = np.sum((coordinates - closest)**2, axis=-1)
    return (amplitude * np.exp(-distance_squared / (2 * width**2))).astype(np.float32)[:, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--start", type=float, nargs=3, default=[0.2, 0.5, 0.5], metavar=("X", "Y", "Z"))
    parser.add_argument("--end", type=float, nargs=3, default=[0.8, 0.5, 0.5], metavar=("X", "Y", "Z"))
    parser.add_argument("--width", type=float, default=0.08)
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--output-grid-size", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    args = parser.parse_args()
    start, end = np.asarray(args.start), np.asarray(args.end)
    if not np.isfinite([start, end]).all() or np.any(start < 0) or np.any(start > 1) or np.any(end < 0) or np.any(end > 1):
        parser.error("Endpoints must have finite coordinates in [0,1].")
    if np.linalg.norm(end - start) == 0:
        parser.error("The line endpoints must differ.")
    if not np.isfinite([args.width, args.amplitude]).all() or min(args.width, args.amplitude) <= 0:
        parser.error("Width and amplitude must be finite and positive.")
    if args.chunk_size < 1 or (args.output_grid_size is not None and args.output_grid_size < 3):
        parser.error("Chunk size must be positive and output grid size at least 3.")

    config = json.loads((args.run_dir / "config.json").read_text())
    # Reuse only the original source-coordinate grid; replace Gaussian values.
    coordinates, _, _ = load_test_source(args.run_dir, config, 0)
    source_values = line_source(coordinates, start, end, args.width, args.amplitude)
    source, shape = reconstruct_source_volume(coordinates, source_values)
    source_shape = shape
    queries = coordinates
    if args.output_grid_size is not None:
        n = args.output_grid_size
        axis = np.linspace(0, 1, n, dtype=np.float32)
        queries = np.stack(np.meshgrid(axis, axis, axis, indexing="xy"), axis=-1).reshape(-1, 3)
        shape = (n, n, n)
        source = line_source(queries, start, end, args.width, args.amplitude).reshape(shape)

    model = load_evaluation_model(args.run_dir / f"{args.checkpoint}.keras")
    print("Computing numerical reference for the line source...", flush=True)
    reference = numerical_steady_state_solver(source, D=config["diffusion"],
                                             delta_a=config["absorption"],
                                             robin_beta=config["robin_beta"])
    print("Predicting the line-source solution...", flush=True)
    prediction = predict_volume(model, coordinates, source_values, args.chunk_size,
                                query_coordinates=queries).reshape(shape)
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite model prediction.")
    metrics = calculate_metrics(reference, prediction)
    metrics.update(evaluation_mode="line_source_generalization", checkpoint=args.checkpoint,
                   source_definition="amplitude * exp(-distance_to_segment^2 / (2 * width^2))",
                   start=args.start, end=args.end, width=args.width, amplitude=args.amplitude,
                   source_grid_shape=list(source_shape), grid_shape=list(shape),
                   diffusion=config["diffusion"], absorption=config["absorption"],
                   robin_beta=config["robin_beta"])
    # Encode source parameters in the folder so separate experiments survive.
    name = "start_" + "_".join(map(str, args.start)) + "_end_" + "_".join(map(str, args.end))
    name += f"_width_{args.width}_amplitude_{args.amplitude}"
    output = args.run_dir / "evaluation" / "line_source" / args.checkpoint / name
    if args.output_grid_size is not None:
        output = output / f"grid_{args.output_grid_size}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(output / "volumes.npz", source=source, reference=reference,
                        prediction=prediction, absolute_error=np.abs(prediction-reference),
                        query_coords=queries)
    save_slice_plot(source, reference, prediction, output / "comparison.png")
    print(json.dumps(metrics, indent=2))
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()
