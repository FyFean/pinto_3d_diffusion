"""Controlled width experiment: fixed Gaussian center and peak amplitude."""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from datasets import evaluate_gaussian_source_3d
from steady_state.evaluation.accuracy.evaluate_steady_state import (
    load_evaluation_model, load_test_source, predict_volume, calculate_metrics,
)
from steady_state.evaluation.accuracy.numerical_steady_state_solver import numerical_steady_state_solver


SIGMAS = [0.10, 0.13, 0.16, 0.19, 0.22, 0.25]
CENTER = [0.5, 0.5, 0.5]
AMPLITUDE = 1.0  # Fixed peak amplitude, not fixed integrated source strength.
DEFAULT_RUN = Path(__file__).resolve().parents[3] / (
    "saved_models/steady_state/run_11_20__01_21_53_808290/"
    "run_11_22__02_13_03_954697"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-grid-size", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--center", type=float, nargs=3, default=CENTER)
    args = parser.parse_args()
    center = args.center
    if not np.isfinite(center).all() or any(c < 0 or c > 1 for c in center):
        parser.error("Center coordinates must be finite and in [0, 1].")
    if args.output_grid_size < 3 or args.chunk_size < 1:
        parser.error("Grid size must be >= 3 and chunk size must be positive.")

    config = json.loads((args.run_dir / "config.json").read_text())
    # Reuse the trained model's source grid, replacing only source values.
    source_coords, _, _ = load_test_source(args.run_dir, config, 0)
    model = load_evaluation_model(args.run_dir / "best.keras")
    n = args.output_grid_size
    axis = np.linspace(0, 1, n, dtype=np.float32)
    queries = np.stack(np.meshgrid(axis, axis, axis, indexing="xy"), axis=-1).reshape(-1, 3)
    output = args.run_dir / "evaluation" / "gaussian_width_sweep" / f"grid_{n}"
    if center != CENTER:
        output = output / ("center_" + "_".join(f"{c:g}" for c in center))
    output.mkdir(parents=True, exist_ok=True)
    rows = []

    for sigma in SIGMAS:
        print(f"Evaluating sigma={sigma:.2f}...", flush=True)
        params = np.array([*center, sigma, AMPLITUDE], dtype=np.float32)
        source_values = evaluate_gaussian_source_3d(source_coords, params)
        source = evaluate_gaussian_source_3d(queries, params).reshape((n,) * 3)
        reference = numerical_steady_state_solver(
            source, D=config["diffusion"], delta_a=config["absorption"],
            robin_beta=config["robin_beta"],
        )
        prediction = predict_volume(
            model, source_coords, source_values, args.chunk_size,
            query_coordinates=queries,
        ).reshape((n,) * 3)
        if not np.isfinite(reference).all() or not np.isfinite(prediction).all():
            raise ValueError("Non-finite prediction or numerical reference.")
        metrics = calculate_metrics(reference, prediction)
        # These discrete norms are the numerator and denominator of relative L2.
        row = dict(sigma=sigma, **metrics,
                   reference_l2_norm=float(np.linalg.norm(reference.ravel())),
                   error_l2_norm=float(np.linalg.norm((prediction-reference).ravel())))
        rows.append(row)
        np.savez_compressed(output / f"sigma_{sigma:.2f}.npz",
                            source=source, source_coords=source_coords,
                            source_values=source_values, query_coords=queries,
                            reference=reference, prediction=prediction)
        print(f"  MSE={row['mean_squared_error']:.6g}; relative L2={100*row['relative_l2_error']:.3f}%", flush=True)

    with (output / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "metrics.json").write_text(json.dumps({
        "run_dir": str(args.run_dir), "checkpoint": "best",
        "center": center, "amplitude": AMPLITUDE,
        "source_grid_size": config["grid_size"], "output_grid_size": n,
        "diffusion": config["diffusion"], "absorption": config["absorption"],
        "robin_beta": config["robin_beta"],
        "note": "Fixed peak amplitude; integrated source strength varies with sigma. No training.",
        "samples": rows,
    }, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for ax, key, scale, label in (
        (axes[0], "mean_squared_error", 1, "MSE napovedi"),
        (axes[1], "relative_l2_error", 100, r"Relativna napaka $L_2$ [%]"),
    ):
        ax.plot(SIGMAS, [scale*r[key] for r in rows], "o-", linewidth=2)
        ax.set_xlabel(r"Širina vira $\sigma$", fontsize=16)
        ax.set_ylabel(label, fontsize=16)
        ax.set_xticks(SIGMAS)
        ax.tick_params(labelsize=13)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    fig.suptitle(f"Fiksno središče {tuple(center)} in amplituda A = 1", fontsize=17)
    fig.savefig(output / "width_comparison.png", dpi=250, bbox_inches="tight")
    fig.savefig(output / "width_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()
