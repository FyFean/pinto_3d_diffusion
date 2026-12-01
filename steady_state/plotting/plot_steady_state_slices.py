
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


# ============================================================
# SETTINGS
# ============================================================

REPORT_PATH = Path(
    "/Users/petrakuralt/Downloads/NEW_PINTO_GITHUB_CLEAN/"
    "saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697/"
    "independent_testsets/gaussians_100_seed_20261123/"
    "evaluation/combined_test_set_metrics.json"
)

OUTPUT_DIR = REPORT_PATH.parent / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAIN_CMAP = "viridis"
SOURCE_CMAP = "viridis"
ERROR_CMAP = "magma"

FONT_TITLE = 17
FONT_LABEL = 15
FONT_TICKS = 12
FONT_CBAR = 13


# ============================================================
# LOAD METRICS AND SELECT SAMPLES
# ============================================================

def select_representative_samples(report_path):

    with open(report_path, "r") as f:
        report = json.load(f)

    samples = [
        s for s in report["samples"]
        if s["relative_l2_error"] is not None
    ]

    mean_l2 = report["mean_metrics"]["relative_l2_error"]

    best = min(
        samples,
        key=lambda s: s["relative_l2_error"]
    )

    average = min(
        samples,
        key=lambda s: abs(s["relative_l2_error"] - mean_l2)
    )

    worst = max(
        samples,
        key=lambda s: s["relative_l2_error"]
    )

    return [
        ("Najboljši primer", best),
        ("Povprečni primer", average),
        ("Najslabši primer", worst),
    ]


# ============================================================
# FIND VOLUMES
# ============================================================

def get_volumes_path(report_path, sample):

    report_path = Path(report_path)

    group = sample["test_group"]
    index = sample["test_sample_index"]

    # Evaluation structure:
    #
    # evaluation/
    #   combined_test_set_metrics.json
    #   original/test_sample_0/volumes.npz
    #   additional/test_sample_81/volumes.npz

    path = (
        report_path.parent
        / group
        / f"test_sample_{index}"
        / "volumes.npz"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Volumes not found:\n{path}"
        )

    return path


# ============================================================
# LOAD SELECTED VOLUMES
# ============================================================

def load_selected_cases(report_path):

    selected = select_representative_samples(report_path)

    cases = []

    for label, sample in selected:

        path = get_volumes_path(report_path, sample)

        with np.load(path) as data:
            source = data["source"].copy()
            gt = data["reference"].copy()
            pred = data["prediction"].copy()

        if not (source.shape == gt.shape == pred.shape):
            raise ValueError(f"Shape mismatch: {path}")

        error = np.abs(pred - gt)

        cases.append({
            "label": label,
            "group": sample["test_group"],
            "index": sample["test_sample_index"],
            "relative_l2": sample["relative_l2_error"] * 100,
            "source": source,
            "gt": gt,
            "pred": pred,
            "error": error,
        })

        print(
            f"{label}: "
            f"{sample['test_group']} / "
            f"index {sample['test_sample_index']} / "
            f"L2 = {sample['relative_l2_error']*100:.2f}%"
        )

    return cases


# ============================================================
# PLOTTING
# ============================================================

def plot_steady_state_reconstructions(
    report_path,
    output_dir,
    show_source=True,
    slice_axis=2,
    slice_index=None,
):

    cases = load_selected_cases(report_path)

    # --------------------------------------------------------
    # GLOBAL COLOR LIMITS
    # --------------------------------------------------------

    source_min = min(c["source"].min() for c in cases)
    source_max = max(c["source"].max() for c in cases)

    field_min = min(
        min(c["gt"].min(), c["pred"].min())
        for c in cases
    )
    field_max = max(
        max(c["gt"].max(), c["pred"].max())
        for c in cases
    )

    error_max = max(c["error"].max() for c in cases)

    # --------------------------------------------------------
    # COLUMNS
    # --------------------------------------------------------

    if show_source:
        columns = [
            ("source", "Prostorski vir"),
            ("gt", "Numerična rešitev"),
            ("pred", "Napoved PINTO"),
            ("error", "Absolutna napaka"),
        ]
    else:
        columns = [
            ("gt", "Numerična rešitev"),
            ("pred", "Napoved PINTO"),
            ("error", "Absolutna napaka"),
        ]

    nrows = len(cases)
    ncols = len(columns)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.0 * ncols, 3.6 * nrows),
        layout="constrained",
    )

    axes = np.asarray(axes).reshape(nrows, ncols)

    # --------------------------------------------------------
    # DRAW EACH PANEL
    # --------------------------------------------------------

    for row, case in enumerate(cases):

        for col, (key, title) in enumerate(columns):

            ax = axes[row, col]
            volume = case[key]

            idx = (
                volume.shape[slice_axis] // 2
                if slice_index is None
                else slice_index
            )

            image = np.take(
                volume,
                indices=idx,
                axis=slice_axis,
            )

            if key == "source":
                cmap = SOURCE_CMAP
                vmin, vmax = source_min, source_max

            elif key == "error":
                cmap = ERROR_CMAP
                vmin, vmax = 0.0, error_max

            else:
                cmap = MAIN_CMAP
                vmin, vmax = field_min, field_max

            ax.imshow(
                image,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                origin="lower",
                interpolation="nearest",
            )

            ax.set_xticks([])
            ax.set_yticks([])

            if row == 0:
                ax.set_title(
                    title,
                    fontsize=FONT_TITLE,
                    pad=12,
                )

            if col == 0:
                ax.set_ylabel(
                    f"{case['label']}\n"
                    f"L2 = {case['relative_l2']:.2f} %",
                    fontsize=FONT_LABEL,
                    labelpad=14,
                )

    # --------------------------------------------------------
    # SHARED COLORBARS
    # --------------------------------------------------------

    def add_colorbar(col_indices, vmin, vmax, cmap, label):

        mappable = ScalarMappable(
            norm=Normalize(vmin=vmin, vmax=vmax),
            cmap=cmap,
        )

        selected_axes = [
            axes[row, col]
            for row in range(nrows)
            for col in col_indices
        ]

        cbar = fig.colorbar(
            mappable,
            ax=selected_axes,
            shrink=0.75,
            pad=0.02,
            fraction=0.035,
        )

        cbar.set_label(label, fontsize=FONT_CBAR)
        cbar.ax.tick_params(labelsize=FONT_TICKS)

    if show_source:
        add_colorbar(
            [0],
            source_min, source_max,
            SOURCE_CMAP,
            "Vir S",
        )

        field_cols = [1, 2]
        error_col = 3

    else:
        field_cols = [0, 1]
        error_col = 2

    add_colorbar(
        field_cols,
        field_min, field_max,
        MAIN_CMAP,
        "Vrednost polja",
    )

    add_colorbar(
        [error_col],
        0.0, error_max,
        ERROR_CMAP,
        "Absolutna napaka",
    )

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = (
        "steady_state_reconstructions_4cols"
        if show_source
        else "steady_state_reconstructions_3cols"
    )

    fig.savefig(
        output_dir / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output_dir / f"{filename}.pdf",
        bbox_inches="tight",
    )

    plt.show()

    return fig, cases


# ============================================================
# RUN
# ============================================================

fig, cases = plot_steady_state_reconstructions(
    report_path=REPORT_PATH,
    output_dir=OUTPUT_DIR,
    show_source=True,
    slice_axis=2,   # z-axis
    slice_index=None,  # middle slice
)
