"""Plot a representative source at three output resolutions, without smoothing."""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


# Appearance: change these settings to customize the whole figure.
THEME = "default"  # Light background; use "dark_background" for a dark theme.
SOURCE_CMAP = "magma"  # Color palette for the input source.
SOLUTION_CMAP = "magma"  # Shared palette for prediction and numerical solution.
ERROR_CMAP = "BuPu"
TITLE_SIZE = 32
LABEL_SIZE = 28
COLORBAR_TICK_SIZE = 25
FIGSIZE = (23, 16)  # Give the square panels enough height to use the wider canvas.
TITLE_PAD = 6  # Space between column titles and plots.


def cell_edges(n):
    # Grid nodes include 0 and 1: display each node on its nearest-node cell.
    nodes = np.linspace(0, 1, n)
    return np.r_[0, (nodes[:-1] + nodes[1:]) / 2, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parents[2] /
                        "saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697")
    parser.add_argument("--plane", choices=["xy", "xz", "yz"], default="xy")
    parser.add_argument("--slice-position", type=float, default=0.5,
                        help="Physical coordinate of the slice; default: domain midpoint (0.5)")
    args = parser.parse_args()
    if args.slice_position is not None and not 0 <= args.slice_position <= 1:
        parser.error("Slice position must be in [0,1].")
    testset = args.run_dir / "independent_testsets/gaussians_100_seed_20261123"
    evaluation = testset / "evaluation"
    report = json.loads((evaluation / "combined_test_set_metrics.json").read_text())
    samples = [s for s in report["samples"] if s["test_group"] == "additional"
               and s["relative_l2_error"] is not None]
    median = float(np.median([s["relative_l2_error"] for s in samples]))
    sample = min(samples, key=lambda s: (abs(s["relative_l2_error"] - median), s["test_sample_index"]))
    index, source_id = sample["test_sample_index"], sample["dataset_source_index"]
    base = evaluation / "additional" / f"test_sample_{index}"
    with np.load(testset / "dataset.npz") as data:
        source = data["source_values"][source_id].reshape(16, 16, 16)
    fixed_coord = {"xy": 2, "xz": 1, "yz": 0}[args.plane]
    position = float(args.slice_position)
    actual_positions = {}

    def take_slice(volume):
        n = volume.shape[0]
        # The same physical plane is requested at every resolution. The saved
        # grids do not share interior nodes: use nearest-node reconstruction,
        # not linear interpolation, and record the actual sampled plane.
        # At the midpoint of an even grid, consistently choose the upper
        # of the two central layers; do not average/interpolate them.
        i = int(np.floor(position * (n - 1) + 0.5))
        actual_positions[str(n)] = i / (n - 1)
        if args.plane == "xy":
            return volume[:, :, i]
        if args.plane == "xz":
            return volume[i, :, :].T
        return volume[:, i, :].T

    source_slice = take_slice(source)
    rows, errors = [], []
    for n in (16, 32, 64):
        folder = base if n == 16 else base / f"grid_{n}"
        info = json.loads((folder / "metrics.json").read_text())
        if info["dataset_source_index"] != source_id or info["source_grid_shape"] != [16]*3:
            raise ValueError("Evaluation source identity or source grid does not match.")
        with np.load(folder / "volumes.npz") as data:
            prediction = take_slice(data["prediction"])
            reference = take_slice(data["reference"])
            rows.append((n, prediction.copy(), reference.copy(), np.abs(prediction-reference)))
        errors.append(info["relative_l2_error"])
    solution_norm = Normalize(min(float(a.min()) for row in rows for a in row[1:3]),
                              max(float(a.max()) for row in rows for a in row[1:3]))
    error_norm = Normalize(0, max(float(row[3].max()) for row in rows))
    plt.style.use(THEME)
    plt.rcParams.update({"font.size": LABEL_SIZE, "axes.labelsize": LABEL_SIZE,
                         "xtick.labelsize": COLORBAR_TICK_SIZE,
                         "ytick.labelsize": COLORBAR_TICK_SIZE})
    # Compress unused space around square plots, not just between subplot cells.
    fig, axes = plt.subplots(3, 4, figsize=FIGSIZE, layout="compressed")
    fig.get_layout_engine().set(wspace=0.02, hspace=0.0, w_pad=0.02, h_pad=0.02)
    for col, title in enumerate(["", "PINTO", "Numerična rešitev", "Absolutna napaka"]):
        axes[0, col].set_title(title, fontsize=TITLE_SIZE, pad=TITLE_PAD)
    for ax in axes[:, 0]:
        ax.axis("off")
    source_ax = axes[1, 0]
    source_ax.set_axis_on()
    source_ax.set_title("Vhodni vir", fontsize=TITLE_SIZE, pad=TITLE_PAD)

    def draw(ax, plane, n, cmap, norm=None):
        mesh = ax.pcolormesh(cell_edges(n), cell_edges(n), plane,
                             shading="flat", cmap=cmap, norm=norm, rasterized=True)
        # Preserve the square domain and equal spatial scale in both directions.
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        return mesh

    source_image = draw(source_ax, source_slice, 16, SOURCE_CMAP)
    source_ax.set_xlabel("16³ — fiksni vhod", fontsize=LABEL_SIZE)
    for row_index, (n, prediction, reference, error) in enumerate(rows):
        axes[row_index, 1].set_ylabel(f"{n}³", fontsize=TITLE_SIZE, rotation=0, labelpad=28)
        solution_image = draw(axes[row_index, 1], prediction, n, SOLUTION_CMAP, solution_norm)
        draw(axes[row_index, 2], reference, n, SOLUTION_CMAP, solution_norm)
        error_image = draw(axes[row_index, 3], error, n, ERROR_CMAP, error_norm)
    source_bar = fig.colorbar(source_image, ax=axes[:, 0].tolist(), orientation="horizontal", shrink=0.85,
                 label=r"$S(x)$", ticks=np.linspace(source_slice.min(), source_slice.max(), 3),
                 format="%.2f")
    solution_bar = fig.colorbar(solution_image, ax=axes[:, 1:3].ravel().tolist(), orientation="horizontal",
                 shrink=0.9, label="Skupna barvna lestvica rešitve")
    error_bar = fig.colorbar(error_image, ax=axes[:, 3].tolist(), orientation="horizontal", shrink=0.9,
                 label="Absolutna napaka",
                 ticks=np.linspace(0, error_norm.vmax, 3), format="%.3f")
    for colorbar in (source_bar, solution_bar, error_bar):
        colorbar.ax.xaxis.labelpad = 14

    slice_title = ("Prerez po sredini domene" if position == 0.5 else "Prerez domene")
    fig.suptitle(slice_title + "\n", fontsize=TITLE_SIZE + 2, linespacing=0.5)
    output = Path(__file__).resolve().parents[2] / "results"
    output.mkdir(exist_ok=True)
    stem = output / f"steady_state_resolutions_sample_{index}_{args.plane}"
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    metadata = {"sample_index": index, "dataset_source_index": source_id,
                "selection": "Nearest to median relative L2 of 100 independent tests at 16³",
                "median_relative_l2": median, "relative_l2_by_resolution": dict(zip([16, 32, 64], errors)),
                "requested_slice_position": position, "sampled_slice_positions": actual_positions,
                "slice_method": "Nearest-node piecewise-constant reconstruction; no smoothing",
                "color_limits": {"solution": [solution_norm.vmin, solution_norm.vmax],
                                 "error": [error_norm.vmin, error_norm.vmax]}}
    stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    print(f"Saved: {stem}.png and .pdf")


if __name__ == "__main__":
    main()
