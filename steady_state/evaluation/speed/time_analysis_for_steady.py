
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


# ============================================================
# STEADY-STATE DIFFUSION — CPU SPEED BENCHMARK
# ============================================================
#
# IMPORTANT:
# Set CUDA_VISIBLE_DEVICES before TensorFlow is imported.
# Run in a fresh Python process for a reliable CPU benchmark.
#
# ============================================================


import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")
print("Visible GPUs:", tf.config.get_visible_devices("GPU"))

import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy import sparse
from scipy.sparse.linalg import splu

from steady_state.evaluation.accuracy.evaluate_steady_state import (
    load_evaluation_model, load_test_source, reconstruct_source_volume,
    predict_volume,
)

from steady_state.evaluation.accuracy.numerical_steady_state_solver import build_3d_laplacian, numerical_steady_state_solver
from datasets import evaluate_gaussian_source_3d


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

RUN_DIR = (
    BASE_DIR
    / "saved_models/steady_state"
    / "run_11_20__01_21_53_808290"
    / "run_11_22__02_13_03_954697"
)

TESTSET_DIR = (
    RUN_DIR
    / "independent_testsets"
    / "gaussians_100_seed_20261123"
)

RESULTS_DIR = RUN_DIR / "evaluation" / "speed_benchmark"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT = "best"

# Additional independent test set, index 0
SAMPLE_INDEX = 0

# Start with 16 and 32.
# Enable 64 only after checking runtime and memory.
GRID_SIZES = [16, 32, 64]

CHUNK_SIZE = 128
CHUNK_SIZES = [64, 128, 256, 512, 1024, 2048]
N_REPEATS = 10
N_CHUNK_REPEATS = 10

# Compare the original solver and an amortized solver.
BENCHMARK_REUSED_FACTORIZATION = True
all_chunk_results = []

# ============================================================
# LOAD MODEL AND SOURCE
# ============================================================

config = json.loads(
    (RUN_DIR / "config.json").read_text()
)

test_config = dict(config)
test_config["dataset"] = str(TESTSET_DIR / "dataset.npz")
test_config["splits"] = str(TESTSET_DIR / "splits.npz")

# Optional focused rerun: no model loading, PINTO inference or fresh-solve timing.
import argparse

parser = argparse.ArgumentParser(description="Steady-state CPU speed benchmark")
parser.add_argument("--reused-lu-only", action="store_true",
                    help="Only time solves with one reused LU factorization")
parser.add_argument("--grid-size", type=int, default=64,
                    help="Output resolution for the LU-only benchmark")
parser.add_argument("--repeats", type=int, default=N_REPEATS,
                    help="Timed solves for the LU-only benchmark")
args = parser.parse_args()

def prepare_factorized_solver(grid_size):

    shape = (grid_size,) * 3
    n = grid_size ** 3

    start = time.perf_counter()

    negative_laplacian = build_3d_laplacian(
        shape,
        config["robin_beta"],
    )

    identity = sparse.eye(
        n,
        format="csr"
    )

    A = (
        config["diffusion"] * negative_laplacian
        + config["absorption"] * identity
    ).tocsc()

    # Factorize only once.
    lu = splu(A) # LU razcep se izvede samo enkrat, to je ta del ki naredi razcep

    setup_time = time.perf_counter() - start

    def solve(source):
        # lu.solve(b1) in lu.solve(b2) potem resita sistem samo s tem ko vstavljata source notri. 
        solution = lu.solve(
            np.asarray(source, dtype=np.float64).reshape(-1)
        )

        return solution.reshape(shape)

    return solve, setup_time


if args.reused_lu_only:
    if args.grid_size < 3 or args.repeats < 1:
        parser.error("Grid size must be >= 3 and repeats must be >= 1.")

    with np.load(TESTSET_DIR / "splits.npz") as splits:
        source_index = int(splits["idx_test"][SAMPLE_INDEX])
    with np.load(TESTSET_DIR / "dataset.npz") as dataset:
        source_params = dataset["source_params"][source_index].copy()

    axis = np.linspace(0, 1, args.grid_size, dtype=np.float32)
    xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="xy")
    query_coords = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    source = evaluate_gaussian_source_3d(query_coords, source_params).reshape(
        (args.grid_size,) * 3
    )

    print(f"Preparing LU factorization for {args.grid_size}³...", flush=True)
    solve, setup_time = prepare_factorized_solver(args.grid_size)
    print(f"Matrix assembly + factorization: {setup_time:.4f} s", flush=True)
    solution = solve(source)  # Untimed warm-up.

    # Check the discrete system without performing a second factorization.
    matrix = (
        config["diffusion"] * build_3d_laplacian(source.shape, config["robin_beta"])
        + config["absorption"] * sparse.eye(source.size, format="csr")
    )
    rhs = np.asarray(source, dtype=np.float64).reshape(-1)
    relative_residual = np.linalg.norm(matrix @ solution.ravel() - rhs) / np.linalg.norm(rhs)
    if not np.isfinite(relative_residual) or relative_residual > 1e-7:
        raise RuntimeError(f"LU solution residual is too large: {relative_residual}")
    del matrix

    durations = []
    for repeat in range(args.repeats):
        start = time.perf_counter()
        solution = solve(source)
        _ = np.asarray(solution)
        durations.append(time.perf_counter() - start)
        print(f"Repeat {repeat + 1}/{args.repeats}: {durations[-1]:.6f} s", flush=True)

    row = {
        "Grid size": args.grid_size,
        "Grid points": args.grid_size ** 3,
        "Source index": source_index,
        "Repeats": args.repeats,
        "Reused numerical (s)": float(np.median(durations)),
        "Reused std (s)": float(np.std(durations)),
        "Factorization setup (s)": setup_time,
        "Relative linear-system residual": float(relative_residual),
    }
    # Separate files preserve the previous full benchmark measurements.
    stem = RESULTS_DIR / f"reused_lu_grid_{args.grid_size}"
    pd.DataFrame([row]).to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".json").write_text(json.dumps({
        **row, "durations_seconds": durations,
        "diffusion": config["diffusion"], "absorption": config["absorption"],
        "robin_beta": config["robin_beta"], "source_params": source_params.tolist(),
    }, indent=2) + "\n")
    print(pd.DataFrame([row]).to_string(index=False))
    print(f"Saved: {stem}.csv and {stem}.json")
    raise SystemExit(0)

model = load_evaluation_model(
    RUN_DIR / f"{CHECKPOINT}.keras"
)

coordinates, source_values, source_index = load_test_source(
    RUN_DIR,
    test_config,
    SAMPLE_INDEX,
)

source_input, input_shape = reconstruct_source_volume(
    coordinates,
    source_values,
)

dataset_path = Path(test_config["dataset"])

with np.load(dataset_path) as dataset:
    source_params = dataset["source_params"][source_index].copy()

print("Input grid:", input_shape)
print("Source index:", source_index)
print("Model checkpoint:", CHECKPOINT)


# ============================================================
# CREATE OUTPUT GRID
# ============================================================

def prepare_grid(grid_size):

    axis = np.linspace(
        0.0, 1.0, grid_size,
        dtype=np.float32
    )

    xx, yy, zz = np.meshgrid(
        axis, axis, axis,
        indexing="xy"
    )

    query_coords = np.stack(
        [xx, yy, zz],
        axis=-1
    ).reshape(-1, 3)

    # Same analytical Gaussian on the output grid.
    # PINTO still receives its original 16^3 source.

    source = evaluate_gaussian_source_3d(
        query_coords,
        source_params,
    ).reshape((grid_size,) * 3)

    return query_coords, source


# ============================================================
# CHUNK SIZE BENCHMARK
# ============================================================

def benchmark_chunk_sizes(query_coords, grid_size):

    chunk_results = []

    for chunk_size in CHUNK_SIZES:

        print(
            f"  Testing chunk_size={chunk_size}...",
            flush=True
        )

        # Warm-up for this particular chunk size
        _ = predict_pinto(
            query_coords,
            grid_size,
            chunk_size
        )

        median, std = measure_runtime(
            lambda: predict_pinto(
                query_coords,
                grid_size,
                chunk_size
            ),
            repeats=N_CHUNK_REPEATS,
        )

        chunk_results.append({
            "Grid size": grid_size,
            "Chunk size": chunk_size,
            "PINTO (s)": median,
            "PINTO std (s)": std,
        })

    chunk_df = pd.DataFrame(chunk_results)

    best_row = chunk_df.loc[
        chunk_df["PINTO (s)"].idxmin()
    ]

    best_chunk_size = int(best_row["Chunk size"])

    print(
        f"\n  Best chunk size for {grid_size}³: "
        f"{best_chunk_size}"
    )

    return best_chunk_size, chunk_df


# ============================================================
# PINTO PREDICTION
# ============================================================

def predict_pinto(query_coords, grid_size, chunk_size):

    prediction = predict_volume(
        model,
        coordinates,
        source_values,
        chunk_size,
        query_coordinates=query_coords,
    )

    prediction = np.asarray(prediction)

    return prediction.reshape((grid_size,) * 3)


# ============================================================
# ORIGINAL NUMERICAL SOLVER
# ============================================================

def predict_numerically(source):

    return numerical_steady_state_solver(
        source,
        D=config["diffusion"],
        delta_a=config["absorption"],
        robin_beta=config["robin_beta"],
    )


# ============================================================
# REUSABLE FACTORIZATION
# ============================================================



# ============================================================
# RUNTIME MEASUREMENT
# ============================================================

def measure_runtime(func, repeats=N_REPEATS):

    durations = []

    for _ in range(repeats):

        start = time.perf_counter()

        result = func()

        # Ensure result is materialized.
        _ = np.asarray(result)

        durations.append(
            time.perf_counter() - start
        )

    return (
        float(np.median(durations)),
        float(np.std(durations)),
    )


# ============================================================
# BENCHMARK
# ============================================================

results = []

for grid_size in GRID_SIZES:

    print(f"\n{'=' * 55}")
    print(f"GRID SIZE: {grid_size}^3")
    print(f"{'=' * 55}")

    query_coords, source = prepare_grid(grid_size)
    best_chunk_size, chunk_df = benchmark_chunk_sizes(
        query_coords,
        grid_size
    )

    all_chunk_results.append(chunk_df)


    # --------------------------------------------------------
    # WARM-UP
    # --------------------------------------------------------

    print("Warming up PINTO...")
    _ = predict_pinto(
        query_coords,
        grid_size,
        best_chunk_size
    )

    print("Warming up numerical solver...")
    _ = predict_numerically(source)

    # --------------------------------------------------------
    # CHECK CORRECTNESS
    # --------------------------------------------------------

    pinto_solution = predict_pinto(
    query_coords,
    grid_size,
    best_chunk_size
)

    numerical_solution = predict_numerically(source)

    rel_l2 = (
        np.linalg.norm(pinto_solution - numerical_solution)
        / np.linalg.norm(numerical_solution)
    )

    print(f"Relative L2: {rel_l2 * 100:.3f}%")

    # --------------------------------------------------------
    # ORIGINAL NUMERICAL SOLVER
    # --------------------------------------------------------

    numerical_median, numerical_std = measure_runtime(
        lambda: predict_numerically(source)
    )

    # --------------------------------------------------------
    # PINTO
    # --------------------------------------------------------

    pinto_median, pinto_std = measure_runtime(
        lambda: predict_pinto(
        query_coords,
        grid_size,
        best_chunk_size
    )
    )

    # --------------------------------------------------------
    # NUMERICAL SOLVER WITH REUSED FACTORIZATION
    # --------------------------------------------------------

    reused_median = np.nan
    reused_std = np.nan
    factorization_setup = np.nan

    if BENCHMARK_REUSED_FACTORIZATION:

        print("Preparing reusable factorization...")

        reused_solver, factorization_setup = (
            prepare_factorized_solver(grid_size)
        )

        # Check that the reused solver agrees with
        # the original numerical solver.
        reused_solution = reused_solver(source)

        if not np.allclose(
            reused_solution,
            numerical_solution,
            rtol=1e-7,
            atol=1e-9,
        ):
            raise RuntimeError(
                "Reused solver differs from original solver."
            )

        _ = reused_solver(source)

        reused_median, reused_std = measure_runtime(
            lambda: reused_solver(source)
        )

    # --------------------------------------------------------
    # STORE RESULTS
    # --------------------------------------------------------

    results.append({
        "Grid size": grid_size,
        "Grid points": grid_size ** 3,
        "Chunk size": best_chunk_size,

        "PINTO (s)": pinto_median,
        "PINTO std (s)": pinto_std,

        "Numerical (s)": numerical_median,
        "Numerical std (s)": numerical_std,

        "Reused numerical (s)": reused_median,
        "Reused std (s)": reused_std,

        "Factorization setup (s)": factorization_setup,

        "Speedup original": (
            numerical_median / pinto_median
        ),

        "Speedup reused": (
            reused_median / pinto_median
        ),

        "Relative L2 (%)": rel_l2 * 100,
    })



    print(
        f"PINTO:             {pinto_median:.4f} s"
    )
    print(
        f"Numerical:         {numerical_median:.4f} s"
    )
    print(
        f"Reused numerical:  {reused_median:.4f} s"
    )
    print(
        f"Speedup original:  "
        f"{numerical_median / pinto_median:.2f}x"
    )


# ============================================================
# SAVE CHUNK SIZE RESULTS
# ============================================================

df_chunks = pd.concat(
    all_chunk_results,
    ignore_index=True
)

df_chunks.to_csv(
    RESULTS_DIR / "chunk_size_benchmark.csv",
    index=False
)

# Plot chunk size performance
fig, ax = plt.subplots(figsize=(8, 5))

for grid_size, group in df_chunks.groupby("Grid size"):

    ax.plot(
        group["Chunk size"],
        group["PINTO (s)"],
        marker="o",
        linewidth=2,
        label=f"{grid_size}³",
    )

ax.set_xlabel("Chunk size", fontsize=14)
ax.set_ylabel("Čas napovedovanja (s)", fontsize=14)
ax.set_title(
    "Vpliv velikosti paketov na čas napovedovanja PINTO",
    fontsize=15,
)

ax.set_xscale("log", base=2)
ax.grid(alpha=0.25)
ax.legend(title="Izhodna mreža")

plt.tight_layout()

fig.savefig(
    RESULTS_DIR / "chunk_size_benchmark.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()


# ============================================================
# SAVE RESULTS
# ============================================================

df = pd.DataFrame(results)

print("\nBENCHMARK RESULTS")
print(df.to_string(index=False))

df.to_csv(
    RESULTS_DIR / "steady_state_cpu_benchmark.csv",
    index=False
)


# ============================================================
# PLOT RUNTIME COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

x = df["Grid size"]

ax.plot(
    x,
    df["PINTO (s)"],
    "o-",
    linewidth=2,
    markersize=7,
    label="PINTO (CPU)",
)

ax.plot(
    x,
    df["Numerical (s)"],
    "s-",
    linewidth=2,
    markersize=7,
    label="Numerical solver (CPU)",
)

if BENCHMARK_REUSED_FACTORIZATION:
    ax.plot(
        x,
        df["Reused numerical (s)"],
        "^-",
        linewidth=2,
        markersize=7,
        label="Numerical solver — reused LU (CPU)",
    )

ax.set_xlabel(
    "Prostorska ločljivost (N × N × N)",
    fontsize=14,
)

ax.set_ylabel(
    "Čas izvajanja (s)",
    fontsize=14,
)

ax.set_title(
    "Računska učinkovitost — stacionarna difuzija",
    fontsize=16,
)

ax.set_xticks(x)
ax.set_xticklabels([f"{n}³" for n in x])

# ax.set_yscale("log")
ax.grid(alpha=0.25)
ax.legend(fontsize=11)

plt.tight_layout()

fig.savefig(
    RESULTS_DIR / "steady_state_cpu_benchmark.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    RESULTS_DIR / "steady_state_cpu_benchmark.pdf",
    bbox_inches="tight",
)

plt.show()
