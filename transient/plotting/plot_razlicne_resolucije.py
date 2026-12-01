
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap

# ============================================================
# CONFIG
# ============================================================

RESULTS_DIR = Path("results/interpolation")

RESOLUTIONS = [24, 32, 48, 64, 96]
TIME_LABEL = "0.000"

FONT_TITLE = 18
FONT_TICKS = 15

SAVE_PNG = RESULTS_DIR / "spatial_slices_t000.png"
SAVE_PDF = RESULTS_DIR / "spatial_slices_t000.pdf"

# ============================================================
# CUSTOM COLORMAP
# ============================================================

cmap_blue_cream = LinearSegmentedColormap.from_list(
    "blue_cream",
    [
        "#142e50",  # Dark blue
        "#45617c",  # Blue-gray
        "#8494a1",  # Light blue-gray
        "#c1b8a1",  # Warm gray-beige
        "#ffe389",  # Cream
    ]
)

COLORMAP = cmap_blue_cream

# ============================================================
# LOAD STORED 2D SLICES
# ============================================================

cases = []

for resolution in RESOLUTIONS:
    path = RESULTS_DIR / f"spatial_{resolution}cubed_t{TIME_LABEL}.npz"

    if not path.exists():
        print(f"Missing: {path}")
        continue

    with np.load(path) as data:
        prediction_slice = data["prediction_slice"].copy()

    if prediction_slice.shape != (resolution, resolution):
        raise ValueError(
            f"Unexpected shape for {resolution}^3: "
            f"{prediction_slice.shape}"
        )

    cases.append((resolution, prediction_slice))

if not cases:
    raise FileNotFoundError("No spatial interpolation files found.")

# Shared color scale
VMIN = 0.0
VMAX = max(np.max(slice_2d) for _, slice_2d in cases)

# ============================================================
# PLOT — ONE ROW
# ============================================================

fig, axes = plt.subplots(
    1,
    len(cases),
    figsize=(3.2 * len(cases), 4.3),
    constrained_layout=True,
)

axes = np.atleast_1d(axes)

for ax, (resolution, slice_2d) in zip(axes, cases):

    im = ax.imshow(
        slice_2d,
        cmap=COLORMAP,
        vmin=VMIN,
        vmax=VMAX,
        origin="lower",
        extent=[0, 1, 0, 1],
        interpolation="nearest",
    )

    title = rf"${resolution}^3$"

    if resolution == 32:
        title = "Prvotna mreža\n" + title

    ax.set_title(
        title,
        fontsize=FONT_TITLE,
        pad=12,
    )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")

    z_idx = resolution // 2

    ax.set_xlabel(
        rf"$z = {z_idx}$",
        fontsize=14,
        labelpad=8,
    )

cbar = fig.colorbar(
    im,
    ax=axes,
    shrink=0.78,
    pad=0.02,
)
cbar.set_label("Koncentracija", fontsize=15)
cbar.ax.tick_params(labelsize=14)

fig.savefig(SAVE_PNG, dpi=600, bbox_inches="tight")
fig.savefig(SAVE_PDF, bbox_inches="tight")

plt.show()