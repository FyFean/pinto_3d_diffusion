
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

# ============================================================
# STEADY-STATE PHYSICS — DISTRIBUTION OF MSE ACROSS TEST CASES
# ============================================================

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

# Original test set (10 samples)
original_metrics_path = Path(
    "saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697/"
    "physics_evaluation/best/test_all_grid_16_step_1/test_set_ad_metrics.json"
)

# Independent test set (100 samples)
independent_metrics_path = Path(
    "saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697/"
    "independent_testsets/gaussians_100_seed_20261123/"
    "physics_evaluation/best/test_all_grid_16_step_1/test_set_ad_metrics.json"
)


# ============================================================
# FONT SIZES
# ============================================================

FONT_TITLE = 21
FONT_LABEL = 19
FONT_TICKS = 17
FONT_LEGEND = 17
FONT_TEXT = 16

# ============================================================
# LOAD METRICS
# ============================================================

def load_sample_metrics(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = data["samples"]

    pde_mse = np.array([sample["pde"]["mse"] for sample in samples], dtype=np.float64)
    bc_mse = np.array([sample["boundary"]["mse"] for sample in samples], dtype=np.float64)

    return pde_mse, bc_mse


pde_mse_1, bc_mse_1 = load_sample_metrics(original_metrics_path)
pde_mse_2, bc_mse_2 = load_sample_metrics(independent_metrics_path)

# Combined 110 test cases
pde_mse = np.concatenate([pde_mse_1, pde_mse_2])
bc_mse = np.concatenate([bc_mse_1, bc_mse_2])


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(name, values):
    print(f"\n{name}")
    print(f"  mean   = {np.mean(values):.6e}")
    print(f"  std    = {np.std(values):.6e}")
    print(f"  median = {np.median(values):.6e}")
    print(f"  min    = {np.min(values):.6e}")
    print(f"  max    = {np.max(values):.6e}")


print_summary("PDE residual MSE", pde_mse)
print_summary("Robin residual MSE", bc_mse)

# ============================================================
# PLOT
# ============================================================

# fig, ax = plt.subplots(figsize=(8.2, 6.2))
fig, ax = plt.subplots(figsize=(9.5, 6.8))

data = [pde_mse, bc_mse]
positions = [1, 2]

# Colors
box_colors = ["#4C78A8", "#8E6BBE"]      # blue, soft purple
edge_colors = ["#2F5D8A", "#6F4FA3"]     # darker matching edges

# Boxplot
bp = ax.boxplot(
    data,
    positions=positions,
    widths=0.34,                 # narrower boxes
    whis=(0, 100),               # whiskers = min/max
    showfliers=False,
    patch_artist=True,
    medianprops=dict(
        color="#303030",
        linewidth=2.2
    ),
    boxprops=dict(
        linewidth=1.8
    ),
    whiskerprops=dict(
        linewidth=1.5,
        color="#444444"
    ),
    capprops=dict(
        linewidth=1.5,
        color="#444444"
    )
)

# Individual box styling
for i, patch in enumerate(bp["boxes"]):
    patch.set_facecolor(box_colors[i])
    patch.set_alpha(0.35)                # more transparent fill
    patch.set_edgecolor(edge_colors[i])

# Make whiskers/caps a bit cleaner
for whisker in bp["whiskers"]:
    whisker.set_color("#555555")

for cap in bp["caps"]:
    cap.set_color("#555555")

# Individual sample points with small horizontal jitter
rng = np.random.default_rng(42)

for pos, values, color in zip(positions, data, box_colors):
    jitter = rng.uniform(-0.07, 0.07, size=len(values))
    ax.scatter(
        np.full(len(values), pos) + jitter,
        values,
        alpha=0.35,
        s=28,
        color=color,
        edgecolors=color,
        linewidths=1.2,
        zorder=3
    )

# Mean markers in matching colors
means = [np.mean(pde_mse), np.mean(bc_mse)]

for pos, mean, color, edge in zip(positions, means, box_colors, edge_colors):
    ax.scatter(
        pos,
        mean,
        marker="D",
        s=90,
        facecolor=color,
        edgecolor=edge,
        linewidth=1.2,
        zorder=4
    )

# Optional: one legend entry for the mean
ax.scatter(
    [], [],
    marker="D",
    s=80,
    facecolor="#666666",
    edgecolor="#444444",
    linewidth=1.0,
    label="Povprečje"
)

# Labels and styling
ax.set_xticks(positions)
ax.set_xticklabels(
    ["Difuzijska enačba", "Robinov robni pogoj"],
    fontsize=FONT_TICKS
)

ax.set_yscale("log")
ax.set_ylabel("MSE", fontsize=FONT_LABEL)
ax.set_title(
    "Porazdelitev MSE fizikalnih ostankov po testnih primerih",
    fontsize=FONT_TITLE,
    pad=12
)

ax.tick_params(axis="y", labelsize=FONT_TICKS)

ax.grid(True, axis="y", alpha=0.22)
ax.set_axisbelow(True)

ax.legend(
    fontsize=FONT_LEGEND,
    loc="upper right",
    frameon=True
)

# Optional text with number of samples
ax.text(
    0.02, 0.02,
    f"Število testnih primerov: {len(pde_mse)}",
    transform=ax.transAxes,
    fontsize=FONT_TEXT,
    verticalalignment="bottom"
)

plt.tight_layout()

# Save
save_dir = Path("results")
save_dir.mkdir(exist_ok=True)

plt.savefig(
    save_dir / "steady_state_physics_mse_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.savefig(
    save_dir / "steady_state_physics_mse_distribution.pdf",
    bbox_inches="tight"
)

plt.show()