"""Evaluate steady-state PDE and Robin residuals across the test set."""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from datasets import evaluate_gaussian_source_3d
from steady_state.evaluation.accuracy.evaluate_steady_state import load_evaluation_model


FACE_NAMES = [
    "x_min", "x_max",
    "y_min", "y_max",
    "z_min", "z_max"
]


# ============================================================
# AUTOMATIC DIFFERENTIATION
# ============================================================

def derivatives(model, points, source_inputs, second_order=True):

    xyz = [
        tf.convert_to_tensor(points[None, :, i:i+1])
        for i in range(3)
    ]

    with tf.GradientTape(
        persistent=True,
        watch_accessed_variables=False
    ) as second:

        second.watch(xyz)

        with tf.GradientTape(
            persistent=True,
            watch_accessed_variables=False
        ) as first:

            first.watch(xyz)
            u = model(xyz + source_inputs, training=False)

        grad = [
            first.gradient(
                u, x,
                unconnected_gradients=tf.UnconnectedGradients.ZERO
            )
            for x in xyz
        ]

    del first

    lap = None

    if second_order:
        lap = sum(
            second.gradient(
                g, x,
                unconnected_gradients=tf.UnconnectedGradients.ZERO
            )
            for g, x in zip(grad, xyz)
        ).numpy().reshape(-1)

    del second

    return (
        u.numpy().reshape(-1),
        np.concatenate([g.numpy()[0] for g in grad], axis=1),
        lap
    )


# ============================================================
# RESIDUAL METRICS
# ============================================================

def metrics(residual):

    r = np.asarray(residual, dtype=np.float64)

    if not np.isfinite(r).all():
        raise ValueError("Non-finite residuals.")

    return {
        "count": int(r.size),
        "mse": float(np.mean(r**2)),
        "rmse": float(np.sqrt(np.mean(r**2))),
        "mean_absolute_residual": float(np.mean(np.abs(r))),
        "maximum_absolute_residual": float(np.max(np.abs(r)))
    }


def summarize_metrics(sample_metrics):
    """Statistics of individual sample metrics."""

    summary = {}

    for key in [
        "mse",
        "rmse",
        "mean_absolute_residual",
        "maximum_absolute_residual"
    ]:

        values = np.asarray(
            [m[key] for m in sample_metrics],
            dtype=np.float64
        )

        summary[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(np.median(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "q25": float(np.percentile(values, 25)),
            "q75": float(np.percentile(values, 75))
        }

    return summary


def pooled_metrics(sample_metrics):
    """Metrics over all residual points across all samples."""

    total_count = sum(m["count"] for m in sample_metrics)

    mse = sum(
        m["mse"] * m["count"]
        for m in sample_metrics
    ) / total_count

    mae = sum(
        m["mean_absolute_residual"] * m["count"]
        for m in sample_metrics
    ) / total_count

    return {
        "count": int(total_count),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mean_absolute_residual": float(mae),
        "maximum_absolute_residual": float(
            max(m["maximum_absolute_residual"]
                for m in sample_metrics)
        )
    }


# ============================================================
# DIAGNOSTIC QUERY GRID
# ============================================================

def make_diagnostic_grid(grid_size, step):

    axis = np.linspace(
        0, 1, grid_size, dtype=np.float32
    )[1:-1:step]

    interior = np.stack(
        np.meshgrid(axis, axis, axis, indexing="ij"),
        axis=-1
    ).reshape(-1, 3)

    faces = []
    normals = []

    for face in range(6):

        normal_axis, side = divmod(face, 2)

        points = np.zeros(
            (len(axis)**2, 3),
            dtype=np.float32
        )

        other = [
            i for i in range(3)
            if i != normal_axis
        ]

        points[:, other] = np.stack(
            np.meshgrid(axis, axis, indexing="ij"),
            axis=-1
        ).reshape(-1, 2)

        points[:, normal_axis] = side

        normal = np.zeros_like(points)
        normal[:, normal_axis] = 2 * side - 1

        faces.append(points)
        normals.append(normal)

    return (
        interior,
        np.concatenate(faces),
        np.concatenate(normals)
    )


# ============================================================
# EVALUATE INDIVIDUAL SAMPLE
# ============================================================

def evaluate_sample(
    model,
    coords,
    values,
    params,
    interior,
    boundary,
    normals,
    config,
    chunk_size
):

    source_inputs = [
        tf.convert_to_tensor(coords[None, :, i:i+1])
        for i in range(3)
    ]

    source_inputs.append(
        tf.convert_to_tensor(values[None])
    )

    pde_parts = []
    bc_parts = []

    # --------------------------------------------------------
    # PDE residual
    # --------------------------------------------------------

    for start in range(0, len(interior), chunk_size):

        chunk = interior[start:start + chunk_size]

        u, grad, lap = derivatives(
            model,
            chunk,
            source_inputs,
            second_order=True
        )

        source = evaluate_gaussian_source_3d(
            chunk, params
        ).reshape(-1)

        residual = (
            -config["diffusion"] * lap
            + config["absorption"] * u
            - source
        )

        pde_parts.append(residual)

    # --------------------------------------------------------
    # Robin boundary residual
    # --------------------------------------------------------

    for start in range(0, len(boundary), chunk_size):

        chunk = boundary[start:start + chunk_size]

        u, grad, _ = derivatives(
            model,
            chunk,
            source_inputs,
            second_order=False
        )

        normal_derivative = np.sum(
            grad * normals[start:start + len(chunk)],
            axis=1
        )

        residual = (
            u
            + config["robin_beta"] * normal_derivative
        )

        bc_parts.append(residual)

    return (
        np.concatenate(pde_parts),
        np.concatenate(bc_parts)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("run_dir", type=Path)

    parser.add_argument(
        "--idx", "--sample-index",
        dest="idx",
        type=int,
        default=None,
        help="Evaluate one sample. Default: entire selected split."
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test"
    )

    parser.add_argument(
        "--checkpoint",
        choices=["best", "last"],
        default="best"
    )

    parser.add_argument(
        "--grid-size",
        type=int,
        default=16,
        help="Diagnostic query grid, not source-input grid."
    )

    parser.add_argument(
        "--step",
        type=int,
        default=1
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--testset-dir",
        type=Path
    )
    parser.add_argument("--all-test", action="store_true",
                        help="Explicitly evaluate the whole test split (also the default).")
    parser.add_argument("--include-original-test", action="store_true",
                        help="Combine original tests with --testset-dir, retaining group summaries.")

    args = parser.parse_args()
    if args.all_test and (args.idx is not None or args.split != "test"):
        parser.error("--all-test requires --split test and no --idx.")
    if args.include_original_test and (args.testset_dir is None or args.idx is not None or args.split != "test"):
        parser.error("--include-original-test requires --testset-dir, --split test and no --idx.")

    if args.grid_size < 3 or min(args.step, args.chunk_size) < 1:
        parser.error("Invalid grid size, step or chunk size.")

    if args.idx is not None and args.idx < 0:
        parser.error("Sample index must be nonnegative.")

    # --------------------------------------------------------
    # Configuration and dataset
    # --------------------------------------------------------

    config = json.loads(
        (args.run_dir / "config.json").read_text()
    )

    dataset_path = Path(
        config.get("dataset") or args.run_dir / "dataset.npz"
    )

    splits_path = Path(
        config.get("splits") or args.run_dir / "splits.npz"
    )
    original_dataset_path = dataset_path
    original_splits_path = splits_path

    if args.testset_dir:

        dataset_path = args.testset_dir / "dataset.npz"
        splits_path = args.testset_dir / "splits.npz"

    with np.load(splits_path) as splits:

        ids = splits["idx_" + args.split]

    if args.idx is not None:

        if args.idx >= len(ids):
            raise ValueError("Sample index outside selected split.")

        sample_indices = [args.idx]

    else:

        sample_indices = list(range(len(ids)))

    if not sample_indices:
        raise ValueError("Selected split is empty.")

    with np.load(dataset_path) as data:

        all_coords = data["source_coords"]
        all_values = data["source_values"]
        all_params = data["source_params"]

    # Keep local dataset IDs and split indices separate from concatenated array
    # indices: source 0 in the new dataset is not source 0 in the original one.
    group_name = "additional" if args.testset_dir else "original"
    selections = [(group_name, i, int(ids[i]), int(ids[i])) for i in sample_indices]
    dataset_paths = {group_name: str(dataset_path.resolve())}
    if args.include_original_test:
        with np.load(original_splits_path) as splits:
            original_ids = splits["idx_test"]
            if np.intersect1d(original_ids, splits["idx_train"]).size or np.intersect1d(original_ids, splits["idx_val"]).size:
                raise ValueError("Original test examples overlap training or validation.")
        with np.load(original_dataset_path) as data:
            old_coords = data["source_coords"]
            old_values = data["source_values"]
            old_params = data["source_params"]
        if np.all(old_params[:, None, :] == all_params[None, :, :], axis=-1).any():
            raise ValueError("Additional sources overlap the original dataset.")
        offset = len(old_params)
        selections = [("original", i, int(source_id), int(source_id))
                      for i, source_id in enumerate(original_ids)] + [
                          (group, i, source_id, row + offset)
                          for group, i, source_id, row in selections]
        all_coords = np.concatenate([old_coords, all_coords])
        all_values = np.concatenate([old_values, all_values])
        all_params = np.concatenate([old_params, all_params])
        dataset_paths["original"] = str(original_dataset_path.resolve())

    # --------------------------------------------------------
    # Load model once
    # --------------------------------------------------------

    model = load_evaluation_model(
        args.run_dir / f"{args.checkpoint}.keras"
    )

    # --------------------------------------------------------
    # Prepare query points once
    # --------------------------------------------------------

    interior, boundary, normals = make_diagnostic_grid(
        args.grid_size,
        args.step
    )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    base = args.testset_dir or args.run_dir

    selection = (
        "all" if args.idx is None
        else str(args.idx)
    )
    if args.include_original_test:
        selection = "combined_all"

    output = (
        base
        / "physics_evaluation"
        / args.checkpoint
        / (
            f"{args.split}_{selection}"
            f"_grid_{args.grid_size}"
            f"_step_{args.step}"
        )
    )

    output.mkdir(parents=True, exist_ok=True)

    samples_dir = output / "samples"
    samples_dir.mkdir(exist_ok=True)

    # Store shared query coordinates only once.
    np.savez_compressed(
        output / "diagnostic_grid.npz",
        interior_coords=interior,
        boundary_coords=boundary,
        boundary_normals=normals
    )

    print("\n" + "=" * 65)
    print("STEADY-STATE PHYSICS EVALUATION")
    print("=" * 65)

    print(f"Number of samples: {len(selections)}")
    print(f"Query grid: {args.grid_size}^3")
    print(f"Interior points per sample: {len(interior)}")
    print(f"Boundary points per sample: {len(boundary)}")
    print(f"Chunk size: {args.chunk_size}")

    sample_reports = []

    # ========================================================
    # LOOP THROUGH ALL SELECTED SAMPLES
    # ========================================================

    for counter, (group, sample_idx, source_id, row) in enumerate(selections):

        print(
            f"\n[{counter + 1}/{len(selections)}] {group} "
            f"Sample index: {sample_idx}, "
            f"Dataset ID: {source_id}",
            flush=True
        )

        coords = all_coords[row]
        values = all_values[row]
        params = all_params[row]

        pde_residual, bc_residual = evaluate_sample(
            model=model,
            coords=coords,
            values=values,
            params=params,
            interior=interior,
            boundary=boundary,
            normals=normals,
            config=config,
            chunk_size=args.chunk_size
        )

        sample_report = {
            "test_group": group,
            "sample_index": int(sample_idx),
            "dataset_source_index": source_id,

            "pde": metrics(pde_residual),

            "boundary": metrics(bc_residual),

            "boundary_faces": {
                name: metrics(r)
                for name, r in zip(
                    FACE_NAMES,
                    np.split(bc_residual, 6)
                )
            }
        }

        sample_reports.append(sample_report)

        # ----------------------------------------------------
        # Save individual residual fields
        # ----------------------------------------------------

        sample_name = (
            f"{group}_sample_{sample_idx:03d}_id_{source_id}"
        )

        np.savez_compressed(
            samples_dir / f"{sample_name}_residuals.npz",
            pde_residual=pde_residual,
            bc_residual=bc_residual,
            source_params=params
        )

        (
            samples_dir / f"{sample_name}_metrics.json"
        ).write_text(
            json.dumps(sample_report, indent=2) + "\n"
        )

        print(
            f"  PDE MSE: "
            f"{sample_report['pde']['mse']:.6e}"
        )

        print(
            f"  BC  MSE: "
            f"{sample_report['boundary']['mse']:.6e}"
        )

    # ========================================================
    # AGGREGATE RESULTS
    # ========================================================

    pde_metrics = [
        sample["pde"]
        for sample in sample_reports
    ]

    bc_metrics = [
        sample["boundary"]
        for sample in sample_reports
    ]

    report = {

        "checkpoint": args.checkpoint,
        "dataset_path": str(dataset_path.resolve()),
        "dataset_paths": dataset_paths,
        "split": args.split,

        "number_of_samples": len(sample_reports),

        "dataset_source_indices": [
            sample["dataset_source_index"]
            for sample in sample_reports
        ],

        "query_grid_size": args.grid_size,
        "step": args.step,

        "interior_points_per_sample": len(interior),
        "boundary_points_per_sample": len(boundary),

        "source_points": int(all_coords.shape[1]),

        "diffusion": config["diffusion"],
        "absorption": config["absorption"],
        "robin_beta": config["robin_beta"],

        "pde": {
            "pooled": pooled_metrics(pde_metrics),
            "statistics": summarize_metrics(pde_metrics)
        },

        "boundary": {
            "pooled": pooled_metrics(bc_metrics),
            "statistics": summarize_metrics(bc_metrics)
        },

        "boundary_faces": {
            face: {
                "pooled": pooled_metrics([
                    sample["boundary_faces"][face]
                    for sample in sample_reports
                ]),
                "statistics": summarize_metrics([
                    sample["boundary_faces"][face]
                    for sample in sample_reports
                ])
            }
            for face in FACE_NAMES
        },

        "samples": sample_reports,

        "note": (
            "Unweighted AD residuals. "
            "PDE evaluated in the interior. "
            "Robin condition evaluated on face interiors. "
            "Edges and corners excluded. "
            "Residual metrics are not solution error."
        )
    }

    # Pooled metrics weight every residual point equally; statistics summarize
    # per-source metrics. Retain both definitions for each dataset separately.
    report["group_summaries"] = {}
    for group in dataset_paths:
        subset = [sample for sample in sample_reports if sample["test_group"] == group]
        report["group_summaries"][group] = {
            "number_of_samples": len(subset),
            **{key: {"pooled": pooled_metrics([s[key] for s in subset]),
                     "statistics": summarize_metrics([s[key] for s in subset])}
               for key in ("pde", "boundary")},
            "boundary_faces": {
                face: {"pooled": pooled_metrics([s["boundary_faces"][face] for s in subset]),
                       "statistics": summarize_metrics([s["boundary_faces"][face] for s in subset])}
                for face in FACE_NAMES},
        }

    (
        output / "test_set_ad_metrics.json"
    ).write_text(
        json.dumps(report, indent=2) + "\n"
    )

    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("PHYSICS EVALUATION SUMMARY")
    print("=" * 65)

    for label, key in [
        ("PDE residual", "pde"),
        ("Robin residual", "boundary")
    ]:

        print(f"\n{label}")

        for metric_name, stats in report[key]["statistics"].items():

            print(
                f"  {metric_name:28s}: "
                f"{stats['mean']:.6e} "
                f"+/- {stats['std']:.6e}"
            )

    print("\nBoundary face MSE:")

    for face in FACE_NAMES:

        stats = report["boundary_faces"][face]["statistics"]["mse"]

        print(
            f"  {face:8s}: "
            f"{stats['mean']:.6e} "
            f"+/- {stats['std']:.6e}"
        )

    print(f"\nSaved to: {output}")
    for group, summary in report["group_summaries"].items():
        print(f"{group}: {summary['number_of_samples']} samples; "
              f"mean PDE MSE={summary['pde']['statistics']['mse']['mean']:.6e}; "
              f"mean BC MSE={summary['boundary']['statistics']['mse']['mean']:.6e}")


if __name__ == "__main__":
    main()
