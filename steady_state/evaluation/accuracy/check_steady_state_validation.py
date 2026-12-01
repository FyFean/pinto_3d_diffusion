"""Check a saved model on original and independent continuous validation points.

This measures physics residuals, not error against a numerical solution.
It never trains the model or changes its checkpoint.
"""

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

from model_3d import FourierEmbedding  # Register the saved custom layer.
from diffusion_3d import SteadyStateDiffusionPDE
from train_steps_3d import SteadyStatePINTOTrainer
from steady_state.training.train_diffusion_3d_steady_state import sample_continuous_points


def measure_losses(trainer, batch, chunk_size):
    """Use small chunks to keep spatial second derivatives affordable."""
    nq = int(batch["query_coords"].shape[1])
    nb = int(batch["bc_coords"].shape[1])
    # Split both sets into the same number of nonempty chunks. Their sizes can
    # differ, so accumulate each mean using its own number of points.
    chunks = max((nq + chunk_size - 1) // chunk_size,
                 (nb + chunk_size - 1) // chunk_size)
    chunks = min(chunks, nq, nb)
    residual_sum = boundary_sum = 0.0
    for queries, boundary in zip(np.array_split(np.arange(nq), chunks),
                                 np.array_split(np.arange(nb), chunks)):
        part = dict(batch)
        part["query_coords"] = tf.gather(batch["query_coords"], queries, axis=1)
        for key in ("bc_coords", "bc_normals"):
            part[key] = tf.gather(batch[key], boundary, axis=1)
        # Eager evaluation avoids tracing a separate graph for each chunk size.
        losses = trainer._losses(part, training=False)
        residual_sum += float(losses["loss_res"]) * len(queries)
        boundary_sum += float(losses["loss_bc"]) * len(boundary)
    residual = residual_sum / nq
    boundary = boundary_sum / nb
    total = trainer.pde.weight_res * residual + trainer.pde.weight_bc * boundary
    if not np.all(np.isfinite([residual, boundary, total])):
        raise ValueError("Non-finite validation losses.")
    return {"loss": float(total), "loss_res": residual, "loss_bc": boundary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--points", type=int, default=2048,
                        help="Independent interior AND boundary points per source")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261117)
    args = parser.parse_args()
    if args.points < 1 or args.chunk_size < 1:
        parser.error("Point count and chunk size must be positive.")

    config = json.loads((args.run_dir / "config.json").read_text())
    if config.get("point_sampling") != "continuous":
        raise ValueError("This check expects a continuous-sampling run.")
    dataset_path = Path(config.get("dataset") or args.run_dir / "dataset.npz")
    splits_path = Path(config.get("splits") or args.run_dir / "splits.npz")
    with np.load(dataset_path) as saved:
        dataset = {key: saved[key] for key in saved.files}
    with np.load(splits_path) as saved:
        validation_indices = saved["idx_val"]
    if len(validation_indices) == 0:
        raise ValueError("The validation split is empty.")
    with np.load(args.run_dir / "validation_points.npz") as saved:
        original_points = {key: saved[key] for key in saved.files}
    for values in original_points.values():
        if len(values) != len(validation_indices):
            raise ValueError("Monitoring points do not match the validation split.")

    model = tf.keras.models.load_model(args.run_dir / f"{args.checkpoint}.keras", compile=False)
    pde = SteadyStateDiffusionPDE(
        D=config["diffusion"], delta_a=config["absorption"],
        robin_beta=config["robin_beta"],
        weight_res=config["weight_res"], weight_bc=config["weight_bc"],
    )
    trainer = SteadyStatePINTOTrainer(model, optimizer=None, pde=pde)
    results = []
    for position, source_index in enumerate(validation_indices):
        example = {key: value[source_index:source_index + 1]
                   for key, value in dataset.items()}
        # A separate reproducible random stream per source; no training RNG.
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, int(source_index)]))
        independent = sample_continuous_points(example, rng, args.points, args.points)
        original = dict(example)
        original.pop("query_source_indices", None)
        for key in ("query_coords", "bc_coords", "bc_normals"):
            original[key] = original_points[key][position:position + 1]
        original = {key: tf.convert_to_tensor(value) for key, value in original.items()}
        row = {"source_index": int(source_index),
               "original": measure_losses(trainer, original, args.chunk_size),
               "independent": measure_losses(trainer, independent, args.chunk_size)}
        results.append(row)
        print(f"Source {source_index}: original={row['original']['loss']:.6g} "
              f"independent={row['independent']['loss']:.6g}", flush=True)

    # Equal weight per source, just like the training script's validation mean.
    averages = {group: {key: float(np.mean([row[group][key] for row in results]))
                        for key in ("loss", "loss_res", "loss_bc")}
                for group in ("original", "independent")}
    report = {"checkpoint_name": args.checkpoint,
              "checkpoint": json.loads((args.run_dir / f"{args.checkpoint}.json").read_text()),
              "seed": args.seed, "independent_points_per_source_per_set": args.points,
              "single_source_fit": config.get("single_source", False),
              "averages": averages, "sources": results}
    output = args.run_dir / "evaluation" / f"validation_check_seed_{args.seed}_points_{args.points}.json"
    if args.checkpoint == "last":
        output = output.parent / "last" / output.name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(averages, indent=2))
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
