"""Generate one Gaussian source, solve it, and plot three matching slices."""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import argparse
from pathlib import Path

import matplotlib
import numpy as np

from datasets import generate_small_dataset_3d_steady_state
from steady_state.evaluation.accuracy.numerical_steady_state_solver import numerical_steady_state_solver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--diffusion", type=float, default=0.1)
    parser.add_argument("--absorption", type=float, default=0.01)
    parser.add_argument("--robin-beta", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/steady_state_sample"))
    parser.add_argument("--show", action="store_true", help="Also open an interactive plot window")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")  # Save the figure without requiring a desktop window.
    import matplotlib.pyplot as plt

    # Use the same source generator as training. One example contains one volume.
    n = args.grid_size
    batch = generate_small_dataset_3d_steady_state(
        batch_size=1, H=n, W=n, D=n, seed=args.seed,
    )
    source = batch["source_values"][0].reshape(n, n, n)
    beta = 2 * args.diffusion if args.robin_beta is None else args.robin_beta

    # This is the numerical solution, not a neural-network prediction.
    solution = numerical_steady_state_solver(
        source, D=args.diffusion, delta_a=args.absorption, robin_beta=beta,
    )

    # Slice through the sampled source peak. Both rows use identical positions.
    # Arrays are ordered (y, x, z); transpose the yz view so z is vertical.
    iy, ix, iz = np.unravel_index(np.argmax(source), source.shape)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for row, (field, label) in enumerate(((source, "Source S"), (solution, "Solution u"))):
        views = (
            (field[:, :, iz], "x", "y", f"xy at z={iz/(n-1):.2f}"),
            (field[iy, :, :].T, "x", "z", f"xz at y={iy/(n-1):.2f}"),
            (field[:, ix, :].T, "y", "z", f"yz at x={ix/(n-1):.2f}"),
        )
        for column, (image, horizontal, vertical, title) in enumerate(views):
            ax = axes[row, column]
            # One scale per field, shared across its three slices. S and u have
            # different physical meanings, so their color scales are separate.
            heatmap = ax.imshow(
                image, origin="lower", extent=(0, 1, 0, 1),
                cmap="magma", vmin=0, vmax=float(field.max()),
            )
            ax.set_title(f"{label}: {title}")
            ax.set_xlabel(horizontal)
            ax.set_ylabel(vertical)
        fig.colorbar(heatmap, ax=axes[row, :].tolist(), label=label, shrink=0.85)
    fig.suptitle(
        f"Numerical steady-state diffusion | D={args.diffusion:g}, "
        f"absorption={args.absorption:g}, Robin beta={beta:g}\n"
        "Matching slices through the source peak; separate source/solution color scales"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "source_and_solution.png"
    fig.savefig(figure_path, dpi=160)
    # Save the full 3D fields as well as the picture for later inspection.
    np.savez_compressed(
        args.output_dir / "source_and_solution.npz",
        source=source, solution=solution, source_params=batch["source_params"][0],
        D=args.diffusion, delta_a=args.absorption, robin_beta=beta, seed=args.seed,
    )
    print(f"Figure: {figure_path}")
    print(f"Source range: {source.min():.6g} to {source.max():.6g}")
    print(f"Solution range: {solution.min():.6g} to {solution.max():.6g}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
