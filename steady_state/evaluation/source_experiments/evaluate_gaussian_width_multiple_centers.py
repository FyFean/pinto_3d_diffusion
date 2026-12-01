"""Repeat the six-width experiment at five fixed source centers."""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import json
import subprocess
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from steady_state.evaluation.source_experiments.evaluate_gaussian_width_sweep import DEFAULT_RUN, SIGMAS

# Each curve changes only sigma; amplitude stays 1 throughout.
CENTERS = [(0.5, 0.5, 0.5), (0.3, 0.5, 0.5), (0.3, 0.3, 0.5),
           (0.3, 0.3, 0.3), (0.7, 0.6, 0.4)]


def main():
    script = Path(__file__).with_name("evaluate_gaussian_width_sweep.py")
    root = DEFAULT_RUN / "evaluation/gaussian_width_sweep/grid_16"
    reports = []
    for center in CENTERS:
        subprocess.run([sys.executable, str(script), "--center", *map(str, center)], check=True)
        folder = root if center == CENTERS[0] else root / ("center_" + "_".join(f"{c:g}" for c in center))
        reports.append(json.loads((folder / "metrics.json").read_text()))
    output = root / "multiple_centers"
    output.mkdir(exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(reports, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    for ax, key, factor, ylabel in (
        (axes[0], "mean_squared_error", 1, "MSE napovedi"),
        (axes[1], "relative_l2_error", 100, r"Relativna napaka $L_2$ [%]"),
    ):
        values = []
        for center, report in zip(CENTERS, reports):
            y = [factor*s[key] for s in report["samples"]]
            values.append(y)
            ax.plot(SIGMAS, y, "o-", label=str(center), alpha=0.8)
        mean = np.mean(values, axis=0)
        ax.plot(SIGMAS, mean, "k--", linewidth=2.5, label="Povprečje 5 središč")
        print(key, "mean by sigma:", mean, flush=True)
        ax.set_xlabel(r"Širina vira $\sigma$", fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_xticks(SIGMAS)
        ax.tick_params(labelsize=13)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    axes[1].legend(title="Središče vira", fontsize=11)
    fig.suptitle("30 primerov: 5 središč × 6 širin, amplituda A = 1", fontsize=17)
    fig.savefig(output / "comparison.png", dpi=250, bbox_inches="tight")
    fig.savefig(output / "comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
