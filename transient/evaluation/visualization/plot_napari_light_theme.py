
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

###### LIGHT THEMED PLOTS
import numpy as np
from transient.evaluation.accuracy.numerical_diffusion_solver import numerical_diffusion_solver
###### NAPARI 3D VOLUME PLOTS — INDIVIDUAL EXPORTS + MONTAGE ######

T = 60
H = W = D = 32
SHOW_VIEWER = False  # True = open Napari, False = export only

model_path = "napari_npy_data/32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual_sample_5.npy"
u_pred = np.load(model_path)

u_pred_4d = u_pred[:, 0].reshape(T, H, W, D)
sample_at_t0 = np.load("napari_npy_data/32x32x32_dataset_t_do_06_60_timesteps_40_examples_no_casual_gt_ic_sample_5.npy", allow_pickle=True)



times = np.linspace(0.0, 0.6, T)
dt_sub = 1e-3
D_diff = 0.1

z_slices = [13, 14, 15, 16, 17, 18, 19, 20]
time_indices = [0, 10, 30, 59]  # 0-based indices; 59 is the last step if T=60

# Numerical ground truth
u_gt_4d = numerical_diffusion_solver(
    ic_img=sample_at_t0,
    times=times,
    dt_sub=dt_sub,
    D=D_diff,
    bc_mode="mirror",
)

# Absolute error
error_4d = np.abs(u_pred_4d - u_gt_4d)

# Shared color scale for prediction and GT
vmin = min(u_pred_4d.min(), u_gt_4d.min())
vmax = max(u_pred_4d.max(), u_gt_4d.max())

# Shared error scale
err_vmin = 0
err_vmax = error_4d.max()

import napari
import numpy as np
import matplotlib.pyplot as plt

from matplotlib import colors, colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from matplotlib.colors import LinearSegmentedColormap
from napari.utils.colormaps import Colormap

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from qtpy.QtWidgets import QApplication

import time


# =========================================================
# 1. INPUT DATA
# =========================================================
# Original shape: (T, H, W, Z)
# Napari shape:   (T, Z, H, W)

pred = np.moveaxis(u_pred_4d, -1, 1) 
gt   = np.moveaxis(u_gt_4d, -1, 1)
err  = np.moveaxis(error_4d, -1, 1)

assert pred.shape == gt.shape == err.shape

model_name = Path(model_path).stem
n_timepoints = pred.shape[0]


# =========================================================
# 2. SETTINGS
# =========================================================

# ---------------------------------------------------------
# Timesteps
# ---------------------------------------------------------

selected_timesteps = [0, 15, 30, 45, 59]


# ---------------------------------------------------------
# Output directories
# ---------------------------------------------------------

base_dir = Path("napari_3d_exports")
individual_dir = base_dir / "individual"

gt_dir = individual_dir / "ground_truth"
pred_dir = individual_dir / "prediction"
err_dir = individual_dir / "absolute_error"

for folder in [base_dir, gt_dir, pred_dir, err_dir]:
    folder.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Colormaps and contrast
# ---------------------------------------------------------
# Your original Matplotlib colormap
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

################################################################ # Try "inferno", "magma", "cividis", "turbo" BuPu YlOrRd Blues -> blues in cividis za error

# Convert Matplotlib colormap to Napari
napari_blue_cream = Colormap(
    colors=cmap_blue_cream(np.linspace(0, 1, 256)),
    name="blue_cream",
)

# Prediction and GT use identical colormap + contrast
# MAIN_COLORMAP = napari_blue_cream
# MAIN_COLORMAP_MPL = cmap_blue_cream

MAIN_COLORMAP = "magma"
MAIN_COLORMAP_MPL = "magma"

# Keep your selected RdBu_r error palette, but convert it for Napari
# so that Napari and Matplotlib use precisely the same color mapping.
ERR_COLORMAP_MPL = colormaps["BuPu"]
ERR_COLORMAP = Colormap(
    colors=ERR_COLORMAP_MPL(np.linspace(0, 1, 256)),
    name="RdBu_r_custom",
)



vmin_main = float(min(pred.min(), gt.min()))
vmax_main = float(max(pred.max(), gt.max()))

err_vmin = 0.0
err_vmax = float(err.max())

if vmax_main <= vmin_main:
    vmax_main = vmin_main + 1e-8

if err_vmax <= err_vmin:
    err_vmax = err_vmin + 1e-8


# ---------------------------------------------------------
# 3D camera
# ---------------------------------------------------------

CAMERA_ANGLES = (45, 15, 100)
CAMERA_ZOOM = 15

RENDERING = "attenuated_mip"
RENDER_DELAY = 0.10


# ---------------------------------------------------------
# Montage layout
# ---------------------------------------------------------

TILE_WIDTH = 480
TILE_HEIGHT = 380

LEFT_MARGIN = 75
TOP_MARGIN = 65
RIGHT_MARGIN = 15
BOTTOM_MARGIN = 15

COLUMN_GAP = 0
ROW_GAP = 5

COLORBAR_WIDTH = 115   # Total width, including numbers
COLORBAR_GAP = 5
RIGHT_MARGIN = 15


# ---------------------------------------------------------
# Fonts
# ---------------------------------------------------------

FONT_TITLE_SIZE = 40
FONT_ROW_SIZE = 32
FONT_TILE_SIZE = 28
FONT_COLORBAR_SIZE = 20  # Correct variable name; used for tick labels

BG_COLOR = (255, 255, 255)
TEXT_COLOR = "black"


# =========================================================
# 3. FONT HELPERS
# =========================================================

def load_font(size=30, bold=False):
    """Load TrueType font with platform fallbacks."""

    if bold:
        candidates = [
            "DejaVuSans-Bold.ttf",
            "arialbd.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
    else:
        candidates = [
            "DejaVuSans.ttf",
            "arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]

    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue

    return ImageFont.load_default()


FONT_TITLE = load_font(FONT_TITLE_SIZE, bold=False)
FONT_ROW = load_font(FONT_ROW_SIZE, bold=False)
FONT_TILE = load_font(FONT_TILE_SIZE, bold=False)


# =========================================================
# 4. CREATE NAPARI VIEWER
# =========================================================

# Start in 2D, then switch to 3D after loading layers.
viewer = napari.Viewer(ndisplay=2)
viewer.theme = "light"

gt_layer = viewer.add_image(
    gt,
    name="Ground truth",
    colormap=MAIN_COLORMAP,
    contrast_limits=(vmin_main, vmax_main),
    rendering=RENDERING,
    blending="translucent",
    opacity=1.0,
    visible=False,
)

pred_layer = viewer.add_image(
    pred,
    name="Prediction",
    colormap=MAIN_COLORMAP,
    contrast_limits=(vmin_main, vmax_main),
    rendering=RENDERING,
    blending="translucent",
    opacity=1.0,
    visible=True,
)

err_layer = viewer.add_image(
    err,
    name="Absolute error",
    colormap=ERR_COLORMAP,
    contrast_limits=(err_vmin, err_vmax),
    rendering=RENDERING,
    blending="translucent",
    opacity=1.0,
    visible=False,
)

all_layers = [gt_layer, pred_layer, err_layer]

viewer.axes.visible = False
viewer.scale_bar.visible = False
viewer.text_overlay.visible = False

viewer.dims.ndisplay = 3
viewer.dims.set_current_step(0, 0)

viewer.reset_view()
viewer.camera.angles = CAMERA_ANGLES
viewer.camera.zoom = CAMERA_ZOOM

if SHOW_VIEWER:
    viewer.show(block=False)
else:
    viewer.window._qt_window.hide()

QApplication.processEvents()

# =========================================================
# 5. HELPER: SHOW ONLY ONE LAYER
# =========================================================

def set_only_visible(target_layer):
    """Hide all other layers."""

    for layer in all_layers:
        layer.visible = (layer is target_layer)

    QApplication.processEvents()


# =========================================================
# 6. HELPER: FIXED 3D CAMERA
# =========================================================

def prepare_3d_view(timestep):
    """Set timestep while preserving camera orientation."""

    viewer.dims.ndisplay = 3
    viewer.dims.set_current_step(0, int(timestep))

    viewer.camera.angles = CAMERA_ANGLES
    viewer.camera.zoom = CAMERA_ZOOM

    QApplication.processEvents()
    time.sleep(RENDER_DELAY)
    QApplication.processEvents()


# =========================================================
# 7. HELPER: CAPTURE VOLUME
# =========================================================

def capture_volume(layer, timestep):
    """Capture a single 3D layer at one timestep."""

    set_only_visible(layer)
    prepare_3d_view(timestep)

    screenshot = viewer.screenshot(
        canvas_only=True,
        flash=False,
    )

    return Image.fromarray(screenshot).convert("RGB")


# =========================================================
# 8. HELPER: CENTERED TEXT
# =========================================================

def draw_centered_text(draw, text, center_x, y, font):

    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]

    draw.text(
        (center_x - text_width / 2, y),
        text,
        font=font,
        fill=TEXT_COLOR,
    )


# =========================================================
# 9. HELPER: VERTICAL ROW LABEL
# =========================================================

def paste_vertical_label(canvas, text, center_x, center_y):
    """Draw text rotated 90 degrees counterclockwise."""

    bbox = FONT_ROW.getbbox(text)

    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    padding = 12

    txt_img = Image.new(
        "RGBA",
        (w + 2 * padding, h + 2 * padding),
        (0, 0, 0, 0),
    )

    txt_draw = ImageDraw.Draw(txt_img)

    txt_draw.text(
        (padding - bbox[0], padding - bbox[1]),
        text,
        font=FONT_ROW,
        fill=TEXT_COLOR
    )

    rotated = txt_img.rotate(90, expand=True)

    x = int(center_x - rotated.width / 2)
    y = int(center_y - rotated.height / 2)

    canvas.paste(
        rotated,
        (x, y),
        rotated,
    )


# =========================================================
# 10. HELPER: COLORBAR
# =========================================================

def make_colorbar(
    cmap_name,
    vmin,
    vmax,
    height,
    width=125,
    label=None,
):
    """Create compact vertical colorbar."""

    dpi = 100

    fig = plt.Figure(
        figsize=(width / dpi, height / dpi),
        dpi=dpi,
        facecolor="white",
    )

    FigureCanvasAgg(fig)

    # Colored bar occupies 30% of total colorbar width.
    # Remaining space is reserved for numerical labels.
    ax = fig.add_axes([0.06, 0.10, 0.10, 0.80])

    norm = colors.Normalize(vmin=vmin, vmax=vmax)

    sm = plt.cm.ScalarMappable(
        norm=norm,
        cmap=colormaps[cmap_name] if isinstance(cmap_name, str) else cmap_name,
    )

    cbar = fig.colorbar(
        sm,
        cax=ax,
        orientation="vertical",
    )

    cbar.ax.tick_params(
    colors="black",
    labelsize=FONT_COLORBAR_SIZE,
    length=3,
    width=1,
    pad=5,
)

    cbar.outline.set_edgecolor("black")

    cbar.locator = MaxNLocator(nbins=4)
    cbar.formatter = FormatStrFormatter("%.2f")
    cbar.update_ticks()

    if label:
        cbar.set_label(
            label,
            color="black",
            fontsize=FONT_COLORBAR_SIZE,
            labelpad=8,
        )

    fig.canvas.draw()

    rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    img = Image.fromarray(rgba).convert("RGB")

    plt.close(fig)

    return img


# =========================================================
# 11. HELPER: INDIVIDUAL IMAGE WITH COLORBAR
# =========================================================

def make_individual_image(
    screenshot,
    timestep,
    layer_name,
    cmap_name,
    vmin,
    vmax,
):
    """Create labeled individual PNG with its own colorbar."""

    w, h = screenshot.size

    title_height = 65
    bottom_height = 55
    padding = 15

    total_w = w + COLORBAR_GAP + COLORBAR_WIDTH
    total_h = title_height + h + bottom_height

    canvas = Image.new(
        "RGB",
        (total_w, total_h),
        BG_COLOR,
    )

    draw = ImageDraw.Draw(canvas)

    # Title
    draw.text(
        (padding, 12),
        layer_name,
        font=FONT_TITLE,
        fill=TEXT_COLOR,
    )

    # Screenshot
    canvas.paste(
        screenshot,
        (0, title_height),
    )

    # Timestep
    draw_centered_text(
        draw,
        f"t = {times[timestep]:.3f}",
        center_x=w / 2,
        y=title_height + h + 8,
        font=FONT_TILE,
    )

    # Individual colorbar
    colorbar = make_colorbar(
        cmap_name=cmap_name,
        vmin=vmin,
        vmax=vmax,
        height=h,
        width=COLORBAR_WIDTH,
        label=None,
    )

    canvas.paste(
        colorbar,
        (w + COLORBAR_GAP, title_height),
    )

    return canvas


# =========================================================
# 12. EXPORT INDIVIDUAL 3D VOLUMES
# =========================================================

if not selected_timesteps:
    raise ValueError("selected_timesteps must not be empty.")

if any(t < 0 or t >= n_timepoints for t in selected_timesteps):
    raise ValueError(
        f"Timesteps must be between 0 and {n_timepoints - 1}"
    )

gt_images = []
pred_images = []
err_images = []

# Row order:
# 1. Prediction
# 2. Ground truth
# 3. Absolute error

layer_configs = [
    {
        "layer": pred_layer,
        "label": "PINTO napoved",
        "folder": pred_dir,
        "prefix": "pred",
        "cmap": MAIN_COLORMAP_MPL,
        "vmin": vmin_main,
        "vmax": vmax_main,
        "images": pred_images,
    },
    {
        "layer": gt_layer,
        "label": "Referenčna rešitev",
        "folder": gt_dir,
        "prefix": "gt",
        "cmap": MAIN_COLORMAP_MPL,
        "vmin": vmin_main,
        "vmax": vmax_main,
        "images": gt_images,
    },
    {
        "layer": err_layer,
        "label": "Absolutna napaka",
        "folder": err_dir,
        "prefix": "err",
        "cmap": ERR_COLORMAP_MPL,
        "vmin": err_vmin,
        "vmax": err_vmax,
        "images": err_images,
    },
]

print("Starting individual 3D exports...")

for config in layer_configs:

    for t in selected_timesteps:

        screenshot = capture_volume(
            config["layer"],
            t,
        )

        # Store raw screenshot for montage
        config["images"].append(screenshot)

        # Create labeled individual image
        final_image = make_individual_image(
            screenshot=screenshot,
            timestep=t,
            layer_name=config["label"],
            cmap_name=config["cmap"],
            vmin=config["vmin"],
            vmax=config["vmax"],
        )

        output_path = (
            config["folder"]
            / f"{config['prefix']}_t{t:03d}.png"
        )

        final_image.save(output_path)

        print(f"Saved: {output_path}")


# =========================================================
# 13. CREATE 3-ROW MONTAGE
# =========================================================

n_cols = len(selected_timesteps)
n_rows = len(layer_configs)

canvas_w = (
    LEFT_MARGIN
    + n_cols * TILE_WIDTH
    + (n_cols - 1) * COLUMN_GAP
    + COLORBAR_GAP
    + COLORBAR_WIDTH
    + RIGHT_MARGIN
)

canvas_h = (
    TOP_MARGIN
    + n_rows * TILE_HEIGHT
    + (n_rows - 1) * ROW_GAP
    + BOTTOM_MARGIN
)

montage = Image.new(
    "RGB",
    (canvas_w, canvas_h),
    BG_COLOR,
)

draw = ImageDraw.Draw(montage)


# =========================================================
# 14. COLUMN HEADERS
# =========================================================

for col_idx, t in enumerate(selected_timesteps):

    x0 = LEFT_MARGIN + col_idx * (
        TILE_WIDTH + COLUMN_GAP
    )

    center_x = x0 + TILE_WIDTH / 2

    draw_centered_text(
        draw,
        f"t = {times[t]:.3f}",
        center_x,
        12,
        FONT_TITLE,
    )


# =========================================================
# 15. ROWS + COLORBARS
# =========================================================

for row_idx, config in enumerate(layer_configs):

    y0 = TOP_MARGIN + row_idx * (
        TILE_HEIGHT + ROW_GAP
    )

    center_y = y0 + TILE_HEIGHT / 2

    # Vertical label
    paste_vertical_label(
        montage,
        config["label"],
        center_x=LEFT_MARGIN / 2,
        center_y=center_y,
    )

    # Volume screenshots
    for col_idx, img in enumerate(config["images"]):

        x0 = LEFT_MARGIN + col_idx * (
            TILE_WIDTH + COLUMN_GAP
        )

        img_resized = img.resize(
            (TILE_WIDTH, TILE_HEIGHT),
            Image.Resampling.LANCZOS,
        )

        montage.paste(
            img_resized,
            (x0, y0),
        )

    # One colorbar per row
    colorbar_x = (
        LEFT_MARGIN
        + n_cols * TILE_WIDTH
        + (n_cols - 1) * COLUMN_GAP
        + COLORBAR_GAP
    )

    colorbar = make_colorbar(
        cmap_name=config["cmap"],
        vmin=config["vmin"],
        vmax=config["vmax"],
        height=TILE_HEIGHT,
        width=COLORBAR_WIDTH,
        label=None,
    )

    montage.paste(
        colorbar,
        (colorbar_x, y0),
    )


# =========================================================
# 16. SAVE MONTAGE
# =========================================================

montage_path = (
    base_dir / f"YlOrRd_3row_3d_montage.png"
)

montage.save(
    montage_path,
    dpi=(300, 300),
)

print()
print("========================================")
print("ALL EXPORTS COMPLETED")
print("========================================")
print(f"Montage: {montage_path}")
print(f"Individual PNGs: {individual_dir}")
print(f"Image resolution: {montage.size}")
print()


# =========================================================
# 17. RESTORE VIEWER
# =========================================================

# Show only Prediction for interactive vi ewing
gt_layer.visible = False
pred_layer.visible = True
err_layer.visible = False

viewer.layers.selection.active = pred_layer
viewer.dims.set_current_step(0, 0)

if SHOW_VIEWER:
    napari.run()
else:
    viewer.close()
