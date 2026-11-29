
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

RESULTS_DIR = Path(
    "/Users/petrakuralt/Downloads/NEW_PINTO_GITHUB_CLEAN/"
    "saved_models/steady_state/run_11_20__01_21_53_808290/run_11_22__02_13_03_954697/"
    "evaluation/speed_benchmark"
)

df_chunks = pd.read_csv(RESULTS_DIR / "chunk_size_benchmark.csv")

# ============================================================
# HARDCODED RUNTIME RESULTS — WINDOWS CPU
# ============================================================

df_speed = pd.DataFrame({
    "Grid size": [16, 32, 64],
    "PINTO (s)": [0.1535, 1.2500, 9.9355],
    "Numerical (s)": [0.1092, 7.9730, 1047.6430],
    "Reused numerical (s)": [0.001775, 0.049740, 1.052608],
})

# ============================================================
# SETTINGS
# ============================================================

FONT_TITLE = 17
FONT_LABEL = 15
FONT_TICKS = 13
FONT_LEGEND = 12

plt.rcParams.update({
    "font.size": FONT_TICKS,
    "axes.titlesize": FONT_TITLE,
    "axes.labelsize": FONT_LABEL,
    "xtick.labelsize": FONT_TICKS,
    "ytick.labelsize": FONT_TICKS,
    "legend.fontsize": FONT_LEGEND,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(16, 5.5),
    gridspec_kw={"width_ratios": [1, 1]},
)

# ============================================================
# LEFT — CHUNK SIZE
# ============================================================

for grid_size, group in df_chunks.groupby("Grid size"):

    group = group.sort_values("Chunk size")

    ax1.plot(
        group["Chunk size"],
        group["PINTO (s)"],
        marker="o",
        markersize=6,
        linewidth=2,
        label=rf"${grid_size}^3$",
    )

ax1.set_title("Vpliv velikosti paketov")
ax1.set_xlabel("Velikost paketa")
ax1.set_ylabel("Čas napovedovanja (s) — logaritemska lestvica")

ax1.set_xscale("log", base=2)
ax1.set_yscale("log")

chunk_sizes = sorted(df_chunks["Chunk size"].unique())
ax1.set_xticks(chunk_sizes)
ax1.set_xticklabels([str(x) for x in chunk_sizes])

ax1.grid(alpha=0.2, which="major")
ax1.legend(title="Izhodna mreža", loc="upper right")

# ============================================================
# RIGHT — RUNTIME COMPARISON
# ============================================================

df_speed = df_speed.sort_values("Grid size")

x = np.arange(len(df_speed))

methods = [
    ("PINTO (s)", "PINTO", "tab:blue"),
    ("Numerical (s)", "Numerični reševalnik (LU)", "tab:orange"),
    (
        "Reused numerical (s)",
        "Numerični reševalnik (ponovna uporaba LU)",
        "tab:green",
    ),
]

for column, label, color in methods:

    ax2.plot(
        x,
        df_speed[column],
        marker="o",
        markersize=6,
        linewidth=2,
        color=color,
        label=label,
    )

ax2.set_title("Primerjava računskih časov")
ax2.set_xlabel("Izhodna prostorska ločljivost")
ax2.set_ylabel("Čas izvajanja (s) — logaritemska lestvica")

ax2.set_xticks(x)
ax2.set_xticklabels([
    rf"${int(n)}^3$"
    for n in df_speed["Grid size"]
])

ax2.set_yscale("log")
ax2.grid(alpha=0.2, which="major")
ax2.legend(loc="upper left")

# ============================================================
# EXPORT
# ============================================================

fig.tight_layout(w_pad=3)

fig.savefig(
    RESULTS_DIR / "combined_speed_analysis.png",
    dpi=600,
    bbox_inches="tight",
)

fig.savefig(
    RESULTS_DIR / "combined_speed_analysis.pdf",
    bbox_inches="tight",
)

plt.show()
