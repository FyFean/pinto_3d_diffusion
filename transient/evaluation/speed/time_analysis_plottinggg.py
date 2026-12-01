
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FuncFormatter, NullLocator
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================
USE_LOG_Y = True          # True -> logaritemska y-os, False -> navadna
SAVE_FIG = True
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# ============================================================
# DATA — CHUNK SIZE COMPARISON AT t = 0.6
# ============================================================
chunk_sizes = np.array([128, 256, 512, 1024, 2048])

# CPU PINTO times at t = 0.6 (seconds)
pinto_cpu_chunk = np.array([32.0, 20.2, 14.5, 11.8, 11.37])

# GPU PINTO times at t = 0.6 (seconds)
pinto_gpu_chunk = np.array([4.88, 2.48, 1.33, 0.69, 0.44])

# ============================================================
# DATA — RUNTIME VS SPATIAL RESOLUTION AT t = 0.6
# ============================================================
grid_sizes = np.array([32, 64, 128])

# Numerical solver on CPU
numerical_cpu = np.array([0.392, 19.375, 342.903])

# PINTO on CPU
# 128³: 1290169.296 ms / 1000 = 1290.169296 s.
# Measured at t=0.6, IC grid 32³, chunk size 2048, one repeat.
# The reported zero std is from one repeat, not a variability estimate.
pinto_cpu_resolution = np.array([11.37, 91.60, 1290.169296])

# PINTO on GPU
pinto_gpu_resolution = np.array([0.458, 3.624, 28.515])

# ============================================================
# PLOT STYLE
# ============================================================

COLORS = {
    "numerical_cpu": "#3AC74D",  # Temno modro-siva
    "pinto_cpu": "#11BCFF",      # Umirjena oranžna
    "pinto_gpu": "#3626E8",      # Modro-turkizna
}



# ============================================================
# PLOT
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(19, 6.0))
# plt.style.use("seaborn-v0_8-whitegrid") 
# plt.style.use("dark_background") # Temna


# ------------------------------------------------------------
# LEFT: chunk size comparison
# ------------------------------------------------------------
ax = axes[0]


ax.plot(
    chunk_sizes,
    pinto_cpu_chunk,
    marker="o",
    linewidth=2,
    color=COLORS["pinto_cpu"],
    label="PINTO (CPE)"
)

ax.plot(
    chunk_sizes,
    pinto_gpu_chunk,
    marker="o",
    linewidth=2,
    color=COLORS["pinto_gpu"],
    label="PINTO (GPE)"
)

ax.tick_params(axis="both", labelsize=19)


if USE_LOG_Y:
    ax.set_yscale("log")

ax.set_title(r"Vpliv velikosti skupin pri $t=0{,}6$", fontsize=18)
ax.set_ylabel("Čas izvajanja (s)",  fontsize=18)
ax.grid(True, which="major", alpha=0.3)
if USE_LOG_Y:
    ax.grid(True, which="minor", axis="y", alpha=0.15)
ax.legend(fontsize=17)

# ------------------------------------------------------------
# RIGHT: runtime vs spatial resolution
# ------------------------------------------------------------
ax = axes[1]
ax.tick_params(axis="both", labelsize=19)


ax.plot(
    grid_sizes,
    numerical_cpu,
    marker="o",
    linewidth=2,
     color=COLORS["numerical_cpu"],
    label="Numerični reševalnik (CPE)"
)

ax.plot(
    grid_sizes,
    pinto_cpu_resolution,
    marker="o",
    linewidth=2,
     color=COLORS["pinto_cpu"],
    label="PINTO (CPE)"
)

ax.plot(
    grid_sizes,
    pinto_gpu_resolution,
    marker="o",
    linewidth=2,
     color=COLORS["pinto_gpu"],

    label="PINTO (GPE)"
)

ax.tick_params(axis="both", labelsize=16)


if USE_LOG_Y:
    ax.set_yscale("log")

# The two fastest measurements at 32³ are close even on a log scale.
# Offset their labels so both runtimes remain readable.
for runtime, color, offset in (
    (numerical_cpu[0], COLORS["numerical_cpu"], (12, -18)),
    (pinto_gpu_resolution[0], COLORS["pinto_gpu"], (0, 25)),
):
    ax.annotate(
        f"{runtime:.3f}".replace(".", ",") + " s", xy=(grid_sizes[0], runtime),
        xytext=offset, textcoords="offset points", fontsize=15,
        color=color, arrowprops=dict(arrowstyle="-", color=color),
    )
ax.margins(y=0.15)

ax.set_xticks(grid_sizes, [rf"${n}^3$" for n in grid_sizes])
ax.set_title(r"Primerjava časa izvajanja pri $t=0{,}6$", fontsize=18)
ax.set_ylabel("Čas izvajanja (s)", fontsize=18)
ax.grid(True, which="major", alpha=0.3)
if USE_LOG_Y:
    ax.grid(True, which="minor", axis="y", alpha=0.15)
ax.legend(fontsize=17)

# ------------------------------------------------------------
# FINAL LAYOUT
# ------------------------------------------------------------
axes[0].set_xlabel("Velikost skupine", fontsize=18)
# Equal spacing for successive doublings; all labels stay on the same line.
axes[0].set_xscale("log", base=2)
axes[0].set_xticks(chunk_sizes, [str(n) for n in chunk_sizes])
axes[0].xaxis.set_minor_locator(NullLocator())
axes[1].set_xlabel("Prostorska ločljivost", fontsize=18)

if USE_LOG_Y:
    for axis in axes:
        # Label 1, 2 and 5 in every decade (0.5, 1, 2, 5, 10, ...).
        # Plain numbers make runtimes easier to read than powers of ten.
        axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=30))
        axis.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))
        )
        axis.yaxis.set_minor_locator(NullLocator())
        axis.set_ylabel("Čas izvajanja (s; logaritemska os)", fontsize=18)

# fig.suptitle("Računska učinkovitost modela PINTO", fontsize=16)
fig.tight_layout(rect=[0, 0, 1, 0.95], w_pad=5)

if SAVE_FIG:
    suffix = "log" if USE_LOG_Y else "linear"
    png_path = OUTPUT_DIR / f"runtime_combined_{suffix}.png"
    pdf_path = OUTPUT_DIR / f"runtime_combined_{suffix}.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")



plt.show()
