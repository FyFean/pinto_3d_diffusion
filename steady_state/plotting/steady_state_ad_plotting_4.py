
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

# ============================================================
# STEADY STATE — PHYSICAL ACCURACY VS. PREDICTION ACCURACY
# ============================================================
from matplotlib.ticker import FuncFormatter

import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import pearsonr, spearmanr

# Resolve paths relative to this script, even when launched from another folder.
project_dir = Path(__file__).resolve().parents[2]
run_dir = project_dir / Path(
    "saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697"
)

independent_dir = (
    run_dir
    / "independent_testsets"
    / "gaussians_100_seed_20261123"
)

physics_subpath = Path(
    "physics_evaluation/best/"
    "test_all_grid_16_step_1/test_set_ad_metrics.json"
)

# Original 10 samples
with open(run_dir / physics_subpath) as f:
    original_report = json.load(f)

# Additional 100 samples
with open(independent_dir / physics_subpath) as f:
    independent_report = json.load(f)

# Sort by test sample index
samples_original = sorted(
    original_report["samples"],
    key=lambda s: s["sample_index"]
)

samples_independent = sorted(
    independent_report["samples"],
    key=lambda s: s["sample_index"]
)

samples_all = samples_original + samples_independent

pde_mse = np.array([
    s["pde"]["mse"]
    for s in samples_all
])

bc_mse = np.array([
    s["boundary"]["mse"]
    for s in samples_all
])

print("Original test samples:", len(samples_original))
print("Independent test samples:", len(samples_independent))
print("Total:", len(samples_all))


# Discrete L2 norms of the saved numerical reference solutions.
# Expected shapes: (10,) and (100,). No conversion to percentages.

evaluation_dir = independent_dir / "evaluation"

# Choose the OUTPUT resolution:
output_grid_size = 16

if output_grid_size != 16:
    evaluation_dir = evaluation_dir / f"grid_{output_grid_size}"

with open(evaluation_dir / "combined_test_set_metrics.json") as f:
    report = json.load(f)


def load_reference_norm(group):
    samples = sorted(
        [s for s in report["samples"] if s["test_group"] == group],
        key=lambda s: s["test_sample_index"],
    )

    # Verify that each reference norm belongs to the same source as its PDE/BC metrics.
    physics_samples = samples_original if group == "original" else samples_independent
    expected = [(s["sample_index"], s["dataset_source_index"]) for s in physics_samples]
    actual = [(s["test_sample_index"], s["dataset_source_index"]) for s in samples]
    if actual != expected:
        raise ValueError(f"Source indices do not match between physics and reference reports: {group}")

    norms = []
    for sample in samples:
        folder = (independent_dir / "evaluation" / group
                  / f"test_sample_{sample['test_sample_index']}")
        if output_grid_size != 16:
            folder = folder / f"grid_{output_grid_size}"
        with np.load(folder / "volumes.npz") as volumes:
            reference = np.asarray(volumes["reference"], dtype=np.float64)
        if reference.shape != (output_grid_size,) * 3 or not np.all(np.isfinite(reference)):
            raise ValueError(f"Invalid numerical reference volume: {folder}")
        # Same discrete norm used in the denominator of relative L2 error.
        # No prediction values, volume weights, or percentage conversion.
        norms.append(float(np.linalg.norm(reference.ravel())))
    return np.asarray(norms)



# Reference norms, ordered by sample index within each group.
reference_norm_original = load_reference_norm("original")
reference_norm_independent = load_reference_norm("additional")

assert reference_norm_original.shape == (10,)
assert reference_norm_independent.shape == (100,)

# Original 10 first, then independent 100; keep norms in their original units.
reference_norm = np.concatenate([
    reference_norm_original,
    reference_norm_independent,
])

# ============================================================
# GAUSSIAN SOURCE PARAMETERS
# ============================================================

with np.load(run_dir / "dataset.npz") as data:
    source_params_original = data["source_params"].copy()

with np.load(independent_dir / "dataset.npz") as data:
    source_params_independent = data["source_params"].copy()


# Select the corresponding sources in the same order
# as the physical accuracy metrics

params_original = np.stack([
    source_params_original[s["dataset_source_index"]]
    for s in samples_original
])

params_independent = np.stack([
    source_params_independent[s["dataset_source_index"]]
    for s in samples_independent
])

source_params = np.concatenate([
    params_original,
    params_independent
], axis=0)


# Extract Gaussian parameters
source_centers = source_params[:, :3]
source_sigma = source_params[:, 3]
source_amplitude = source_params[:, 4]

assert len(source_sigma) == len(reference_norm)
assert len(source_sigma) == len(pde_mse)
assert len(source_sigma) == len(bc_mse)

print("Number of sources:", len(source_sigma))
print("Sigma range:", source_sigma.min(), source_sigma.max())
print("Amplitude range:", source_amplitude.min(), source_amplitude.max())


# ============================================================
# SOURCE WIDTH VS. MODEL ACCURACY
# ============================================================

from scipy.stats import pearsonr, spearmanr

FONT_TITLE = 21
FONT_LABEL = 16
FONT_TICKS = 17
FONT_LEGEND = 16

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 6),
    layout="constrained",
)
fig.get_layout_engine().set(
    w_pad=0.15,
    h_pad=0.15,
    wspace=0.06,
)

metrics_to_plot = [
    (
        reference_norm,
        "Velikost numerične rešitve",
        r"$\|u_{\mathrm{GT}}\|_2$",
        "tab:blue",
        False
    ),
    (
        pde_mse,
        "Difuzijska enačba",
        "MSE ostanka",
        "tab:blue",
        True
    ),
    (
        bc_mse,
        "Robinov robni pogoj",
        "MSE ostanka",
        "#8E6BBE",
        True
    )
]
for idx, (ax, (values, title, ylabel, color, log_scale)) in enumerate(zip(axes, metrics_to_plot)):


    mask = (
        np.isfinite(source_sigma)
        & np.isfinite(values)
    )

    if log_scale:
        mask &= values > 0

    x = source_sigma[mask]
    y = values[mask]

    # Correlations
    pearson = pearsonr(x, y)[0]
    # spearman = spearmanr(x, y)[0]

    print(title)
    print(f"  Pearson:  {pearson:.4f}")

    # Individual test samples
    ax.scatter(
        x,
        y,
        color=color,
        alpha=0.60,
        s=45,
        edgecolors="none"
    )

    # Linear regression
    x_fit = np.linspace(x.min(), x.max(), 200)

    coefficients = np.polyfit(x, y, 1)
    y_fit = np.polyval(coefficients, x_fit)

    ax.plot(
        x_fit,
        y_fit,
        color="dimgray",
        linestyle="--",
        linewidth=2
    )

    ax.set_yscale("linear")
    ax.set_ylim(bottom=0)

    ax.set_title(
        title,
        fontsize=FONT_TITLE,
        pad=15
    )

    ax.set_xlabel(
        r"Standardni odklon vira $\sigma$",
        fontsize=FONT_LABEL
    )

    ax.set_ylabel(
        ylabel,
        fontsize=FONT_LABEL
    )

    ax.text(
        0.97, 0.97,
        f"Pearson: {pearson:.3f}",
        transform=ax.transAxes,
        fontsize=FONT_LEGEND,
        ha="right",
        va="top",
        bbox=dict(
            boxstyle="square,pad=0.2",
            facecolor="white",
            edgecolor="lightgray",
            alpha=0.95
        )
    )

    ax.tick_params(axis="both", labelsize=FONT_TICKS)

    
    if idx in [1, 2]:
        # Include the exponent in every tick, rather than a small axis offset.
        def scientific_tick(value, position):
            if value == 0:
                return "0"
            coefficient, exponent = f"{value:.1e}".split("e")
            coefficient = coefficient.rstrip("0").rstrip(".")
            return rf"${coefficient}\!\cdot\!10^{{{int(exponent)}}}$"

        ax.yaxis.set_major_formatter(FuncFormatter(scientific_tick))
        ax.yaxis.get_offset_text().set_visible(False)
        
    ax.set_xlim(0.095, 0.255)
    # Height / width: each plotting area is wider than it is tall.
    ax.set_box_aspect(0.8)

    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)

# Save a complete figure even if the interactive window is smaller than it.
output_dir = project_dir / "results"
output_dir.mkdir(exist_ok=True)
# Save each norm with source identity and sigma for reproducible analysis.
import csv
with (output_dir / "steady_state_source_width_reference_norm.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["test_group", "test_sample_index", "dataset_source_index",
                     "sigma", "reference_l2_norm", "output_grid_size"])
    groups = ["original"] * len(samples_original) + ["additional"] * len(samples_independent)
    for group, sample, sigma, norm in zip(groups, samples_all, source_sigma, reference_norm):
        writer.writerow([group, sample["sample_index"], sample["dataset_source_index"],
                         float(sigma), float(norm), output_grid_size])

fig.savefig(output_dir / "steady_state_source_width_reference_norm.png",
            dpi=300, bbox_inches="tight", pad_inches=0.2)
fig.savefig(output_dir / "steady_state_source_width_reference_norm.pdf",
            bbox_inches="tight", pad_inches=0.2)
plt.show()
