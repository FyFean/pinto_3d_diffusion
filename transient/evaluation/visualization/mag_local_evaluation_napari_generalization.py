
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import napari

# /Library/Frameworks/Python.framework/Versions/3.10/bin/python3 mag_local_evaluation_napari_generalization.py
# NAPARI PLOTTIN JE TRENUTNO CRKNU LOL

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap

# ============================================================
# CONFIG
# ===============================================,=============

results_dir = Path("napari_npy_data") / "32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual_posplositev_na_ic"

case_files = [
    results_dir / "three_gaussians.npz",
    results_dir / "smooth_noise.npz",
]

case_titles = [
    "Vsota treh Gaussovih porazdelitev",
    "Gladko naključno polje",
]


cmap_blue_cream = LinearSegmentedColormap.from_list(
    "blue_cream",
    [
        "#142e50",  # Dark blue
        "#45617c",  # Blue-gray
        "#8494a1",  # Light blue-gray
        "#ded1af",  # Warm gray-beige
        "#ffe284",  # Cream
    ]
)



# izberi 3 časovne trenutke iz shranjenih 4
time_indices = [0, 1, 3]   # npr. t = 0.000, 0.102, 0.600

# ročna izbira z-prereza
z_slices_custom = {
    "three_gaussians": 15,
    "smooth_noise": None,
}

cmap_signal = cmap_blue_cream #  "magma" # "PuRd" -> purple hihi #"YlOrRd" -> ta oranzn #"BuPu" -> tist ta bel

save_png = results_dir / "ood_generalization_compact_gt.png"
save_pdf = results_dir / "ood_generalization_compact_gt.pdf"


# ============================================================
# LOAD DATA
# ============================================================

cases = []
all_signal_values = []

for file_path, title in zip(case_files, case_titles):
    case_name = file_path.stem
    data = np.load(file_path)

    ic = data["ic"]          # (H, W, D)
    gt = data["gt"]          # (T, H, W, D)
    pred = data["pred"]      # (T, H, W, D)
    times = data["times"]    # (T,)

    z_max = z_slices_custom.get(case_name)

    if z_max is None:
        z_max = int(np.unravel_index(np.argmax(ic), ic.shape)[2])

    if not 0 <= z_max < ic.shape[2]:
        raise ValueError(f"Invalid z-slice {z_max} for {case_name}")

    print(f"{case_name}: selected z-slice = {z_max}")

    pred_slices = pred[time_indices, :, :, z_max]
    gt_slices = gt[time_indices, :, :, z_max]

    all_signal_values.append(pred_slices)
    all_signal_values.append(gt_slices)

    # full-volume metrics for selected times
    mse_per_t = np.mean((pred - gt) ** 2, axis=(1, 2, 3))
    rel_l2_per_t = (
        np.linalg.norm((pred - gt).reshape(pred.shape[0], -1), axis=1)
        / np.linalg.norm(gt.reshape(gt.shape[0], -1), axis=1)
    ) * 100

    cases.append({
        "title": title,
        "times": times[time_indices],
        "z_max": z_max,
        "pred_slices": pred_slices,
        "gt_slices": gt_slices,
        "mse_selected": mse_per_t[time_indices],
        "rel_l2_selected": rel_l2_per_t[time_indices],
        "pred_full": pred,
        "gt_full": gt,
    })

signal_vmin = 0.0
signal_vmax = max(arr.max() for arr in all_signal_values)


# ============================================================
# PLOT
# ============================================================

fig = plt.figure(figsize=(13.5, 4.7))

outer = fig.add_gridspec(
    1, 2,
    left=0.07,
    right=0.89,
    top=0.89,
    bottom=0.08,
    wspace=0.20
)

signal_im = None

for c, case in enumerate(cases):
    # 3 vrstice:
    # 1. PINTO
    # 2. GT
    # 3. tekst z napakami
    sub = outer[0, c].subgridspec(
        3, 3,
        # height_ratios=[1.0, 1.0, 0.22],
        height_ratios=[1.0, 1.0, 0.16],
        hspace=0.0,
        wspace=0.06
    )

    panel_title = f"{case['title']} (z = {case['z_max']})"

    # -----------------------------
    # 1. vrstica: PINTO napoved
    # -----------------------------
    for j in range(3):
        ax = fig.add_subplot(sub[0, j])

        signal_im = ax.imshow(
            case["pred_slices"][j],
            cmap=cmap_signal,
            vmin=signal_vmin,
            vmax=signal_vmax,
            origin="lower"
        )

        ax.set_title(f"t = {case['times'][j]:.3f}", fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])

        if j == 0:
            ax.set_ylabel("Napoved PINTO", fontsize=12)

        if j == 1:
            ax.text(
                0.5, 1.18, panel_title,
                transform=ax.transAxes,
                ha="center", va="bottom",
                fontsize=13, fontweight="bold"
            )

    # -----------------------------
    # 2. vrstica: GT
    # -----------------------------
    for j in range(3):
        ax = fig.add_subplot(sub[1, j])

        ax.imshow(
            case["gt_slices"][j],
            cmap=cmap_signal,
            vmin=signal_vmin,
            vmax=signal_vmax,
            origin="lower"
        )

        ax.set_xticks([])
        ax.set_yticks([])

        if j == 0:
            ax.set_ylabel("Numerična rešitev", fontsize=12)

    # -----------------------------
    # 3. vrstica: tekst napak
    # -----------------------------
    for j in range(3):
        ax = fig.add_subplot(sub[2, j])
        ax.axis("off")

        mse_val = case["mse_selected"][j]
        l2_val = case["rel_l2_selected"][j]

        ax.text(
    0.5, 0.8,  # prej 1.1
    f"MSE = {mse_val:.4f}\nRel. $L^2$ = {l2_val:.1f} %",
    ha="center",
    va="center",
    fontsize=12,
    linespacing=1.1
)

# skupna colorbar
# cbar_ax = fig.add_axes([0.92, 0.23, 0.014, 0.56])
cbar_ax = fig.add_axes([0.91, 0.20, 0.014, 0.62])
cbar = fig.colorbar(signal_im, cax=cbar_ax)
cbar.set_label("Koncentracija", fontsize=11)

# fig.suptitle(
#     "Posploševanje na drugačne prostorske porazdelitve",
#     fontsize=15,
#     y=0.98
# )

plt.savefig(save_png, dpi=300, bbox_inches="tight")
plt.savefig(save_pdf, bbox_inches="tight")
plt.show()











# ============================================================
# NAPARI 3D VISUALIZATION
# ============================================================

vmin = min(float(pred.min()), float(gt.min()))
vmax = max(float(pred.max()), float(gt.max()))
error_vmax = float(error.max())

viewer = napari.Viewer(ndisplay=3)

gt_layer = viewer.add_image(
    gt,
    name="Numerična rešitev",
    colormap="viridis",
    contrast_limits=(vmin, vmax),
    rendering="attenuated_mip",
    opacity=1.0,
    visible=True,
)

pred_layer = viewer.add_image(
    pred,
    name="Napoved PINTO",
    colormap="viridis",
    contrast_limits=(vmin, vmax),
    rendering="attenuated_mip",
    opacity=1.0,
    visible=True,
)

error_layer = viewer.add_image(
    error,
    name="Absolutna napaka",
    colormap="magma",
    contrast_limits=(0, max(error_vmax, 1e-8)),
    rendering="attenuated_mip",
    opacity=1.0,
    visible=True,
)

# Hide layers AFTER adding them
pred_layer.visible = False
error_layer.visible = False
gt_layer.visible = True

# Display first time point
viewer.dims.set_point(0, 0)

napari.run()
