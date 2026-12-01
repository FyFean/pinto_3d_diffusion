"""Measure steady-state PINTO CPU inference at different output resolutions."""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("MPLBACKEND", "Agg")

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from steady_state.evaluation.accuracy.evaluate_steady_state import load_evaluation_model, load_test_source, predict_volume


BASE_DIR = Path(__file__).resolve().parents[3]
RUN_DIR = BASE_DIR / "saved_models" / "steady_state" / "run_11_20__01_21_53_808290" / "run_11_22__02_13_03_954697"
RESULTS_DIR = RUN_DIR / "evaluation" / "speed_benchmark"
GRID_SIZES = [16, 32, 64]
CHUNK_SIZE = 2048
N_REPEATS = 3
SAMPLE_INDEX = 0


def main():
    tf.config.set_visible_devices([], "GPU")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads((RUN_DIR / "config.json").read_text())
    config.update(dataset=str(RUN_DIR / "dataset.npz"),
                  splits=str(RUN_DIR / "splits.npz"))
    model = load_evaluation_model(RUN_DIR / "best.keras")
    coordinates, source_values, source_index = load_test_source(RUN_DIR, config, SAMPLE_INDEX)
    rows = []
    for grid_size in GRID_SIZES:
        axis = np.linspace(0, 1, grid_size, dtype=np.float32)
        xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="xy")
        query = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

        def predict():
            return predict_volume(model, coordinates, source_values, CHUNK_SIZE,
                                  query_coordinates=query)

        print(f"{grid_size}³: warm-up", flush=True)
        predict()
        durations = []
        for repeat in range(N_REPEATS):
            start = time.perf_counter()
            result = np.asarray(predict())
            durations.append(time.perf_counter() - start)
            if not np.isfinite(result).all():
                raise ValueError("PINTO produced non-finite predictions")
            print(f"  {repeat + 1}/{N_REPEATS}: {durations[-1]:.3f} s", flush=True)
        rows.append({"Grid size": grid_size, "Grid points": grid_size**3,
                     "Source index": source_index, "Chunk size": CHUNK_SIZE,
                     "Repeats": N_REPEATS, "PINTO median (s)": np.median(durations),
                     "PINTO std (s)": np.std(durations),
                     **{f"Repeat {i + 1} (s)": value for i, value in enumerate(durations)}})
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "steady_pinto_resolution.csv", index=False)

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots()
    ax.plot(df["Grid size"], df["PINTO median (s)"], "o-")
    ax.set_xticks(df["Grid size"], [f"{n}³" for n in df["Grid size"]])
    ax.set(xlabel="Prostorska ločljivost", ylabel="Čas izvajanja (s)", title="PINTO na CPU")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "steady_pinto_resolution.png", dpi=300)
    plt.close(fig)
    print(df.to_string(index=False), flush=True)
    print(f"Rezultati: {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
