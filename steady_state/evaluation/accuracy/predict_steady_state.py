"""Predict a steady-state volume and measure runtime, without a reference solve."""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from steady_state.evaluation.accuracy.evaluate_steady_state import load_evaluation_model, load_test_source


def query_chunk(start, stop, grid_size):
    """Coordinates in volume order (y, x, z), without building a full mesh."""
    indices = np.arange(start, stop, dtype=np.int64)
    y = indices // (grid_size * grid_size)
    x = (indices // grid_size) % grid_size
    z = indices % grid_size
    return np.stack([x, y, z], axis=-1).astype(np.float32) / (grid_size - 1)


def save_prediction_plot(volume, source_coordinates, source_values, output_path):
    """Show three planes nearest the peak of the supplied source samples."""
    peak = source_coordinates[np.argmax(source_values[:, 0])]
    n = volume.shape[0]
    ix, iy, iz = np.rint(peak * (n - 1)).astype(int)
    # Stored axes are (y, x, z). Transpose the last two views so their
    # horizontal/vertical image axes correspond to the labels below.
    slices = [volume[:, :, iz], volume[iy, :, :].T, volume[:, ix, :].T]
    titles = [f"XY slice, z={iz / (n - 1):.3f}",
              f"XZ slice, y={iy / (n - 1):.3f}",
              f"YZ slice, x={ix / (n - 1):.3f}"]
    # A shared scale makes the slices comparable; inspect only these planes
    # so plotting does not need to copy or scan the entire large volume.
    low = min(float(plane.min()) for plane in slices)
    high = max(float(plane.max()) for plane in slices)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, plane, title, labels in zip(axes, slices, titles,
                                       [("x", "y"), ("x", "z"), ("y", "z")]):
        plotted = ax.imshow(plane, origin="lower", extent=(0, 1, 0, 1),
                            cmap="inferno", vmin=low, vmax=high,
                            interpolation="nearest")
        ax.set(title=title, xlabel=labels[0], ylabel=labels[1])
    fig.colorbar(plotted, ax=axes.tolist(), label="Predicted u")
    fig.suptitle(f"PINTO prediction — {n} × {n} × {n} output grid")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--output-grid-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=128)
    args = parser.parse_args()
    if args.output_grid_size < 2 or args.chunk_size < 1:
        parser.error("Grid size must be at least 2; chunk size must be positive.")

    total_start = perf_counter()
    config = json.loads((args.run_dir / "config.json").read_text())
    coordinates, values, source_index = load_test_source(
        args.run_dir, config, args.sample_index,
    )
    model = load_evaluation_model(args.run_dir / f"{args.checkpoint}.keras")
    source_inputs = [tf.convert_to_tensor(coordinates[None, :, i:i+1])
                     for i in range(3)]
    source_inputs.append(tf.convert_to_tensor(values[None, ...]))
    load_seconds = perf_counter() - total_start

    def predict(points):
        queries = [tf.convert_to_tensor(points[None, :, i:i+1]) for i in range(3)]
        # Same inference path as evaluation. Converting to NumPy waits for
        # device computation, so the timer includes actual completed inference.
        return model(queries + source_inputs, training=False).numpy()[0, :, 0]

    n = args.output_grid_size
    count = n**3
    warmup_start = perf_counter()
    predict(query_chunk(0, min(args.chunk_size, count), n))
    warmup_seconds = perf_counter() - warmup_start

    output_dir = (args.run_dir / "predictions" / args.checkpoint /
                  f"sample_{args.sample_index}" / f"grid_{n}")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Disk-backed output avoids keeping a second full volume in RAM.
    output_path = output_dir / "prediction.npy"
    volume = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float32,
                                     shape=(n, n, n))
    flat = volume.reshape(-1)
    print(f"Source {source_index}: {len(coordinates):,} source points, "
          f"{count:,} output queries; chunk size {args.chunk_size}", flush=True)
    print(f"Loading: {load_seconds:.2f}s; warm-up: {warmup_seconds:.2f}s", flush=True)
    prediction_start = perf_counter()
    last_report = prediction_start
    model_seconds = 0.0
    for start in range(0, count, args.chunk_size):
        stop = min(start + args.chunk_size, count)
        points = query_chunk(start, stop, n)
        step_start = perf_counter()
        prediction = predict(points)
        model_seconds += perf_counter() - step_start
        if not np.isfinite(prediction).all():
            raise ValueError("Non-finite predictions; output volume is incomplete.")
        flat[start:stop] = prediction
        now = perf_counter()
        if now - last_report >= 10 or stop == count:
            elapsed = now - prediction_start
            remaining = elapsed * (count - stop) / stop
            print(f"{100 * stop / count:.1f}% | elapsed {elapsed:.1f}s | "
                  f"estimated remaining {remaining:.1f}s", flush=True)
            last_report = now
    prediction_seconds = perf_counter() - prediction_start
    save_start = perf_counter()
    volume.flush()
    flush_seconds = perf_counter() - save_start
    plot_start = perf_counter()
    plot_path = output_dir / "prediction.png"
    save_prediction_plot(volume, coordinates, values, plot_path)
    plot_seconds = perf_counter() - plot_start
    report = {
        "checkpoint": args.checkpoint, "dataset_source_index": source_index,
        "output_shape": [n, n, n], "axis_order": "y,x,z",
        "source_points": len(coordinates), "chunk_size": args.chunk_size,
        "load_seconds": load_seconds, "warmup_seconds": warmup_seconds,
        "model_call_seconds": model_seconds,
        "prediction_loop_seconds": prediction_seconds,
        "output_flush_seconds": flush_seconds,
        "plot_seconds": plot_seconds,
        "total_seconds_excluding_imports": perf_counter() - total_start,
        "note": "Loop includes coordinate generation and output writes; model calls include tensor conversion and device-to-host transfer. No numerical reference or error metrics.",
    }
    (output_dir / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Volume prediction: {prediction_seconds:.2f}s "
          f"(model calls: {model_seconds:.2f}s)", flush=True)
    print(f"Saved: {output_path}")
    print(f"Preview: {plot_path} (plotting: {plot_seconds:.2f}s)")


if __name__ == "__main__":
    main()
