import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from datasets import (evaluate_gaussian_source_3d, generate_small_dataset_3d_steady_state,
                      load_pinto_dataset, split_pinto_dataset)
from diffusion_3d import SteadyStateDiffusionPDE
from model_3d import build_pinto_model_3d_steady_state
from train_steps_3d import SteadyStatePINTOTrainer


def sample_points(example, rng, num_queries, num_boundary):

    """Sample ONE source example; keep coordinates and their paired data aligned.
     keep ALL source keys/values, subsample samo query coords and bc coords
     ter potem izberemo tudi corresponding query_source_indices and bc_normals"""
    batch = dict(example)
    # Grid mode: if the requested count covers the grid, keep every point.
    for coords_key, paired_key, count in (
        ("query_coords", "query_source_indices", num_queries),
        ("bc_coords", "bc_normals", num_boundary),
    ):
        total = example[coords_key].shape[1]
        if count >= total:
            continue
        indices = rng.choice(total, size=min(count, total), replace=False)
        batch[coords_key] = example[coords_key][:, indices]
        batch[paired_key] = example[paired_key][:, indices]

    return {key: tf.convert_to_tensor(value) for key, value in batch.items()}


def sample_continuous_points(example, rng, num_queries, num_boundary):
    """Move query/face positions while keeping the source keys and values fixed."""
    batch = dict(example)
    # Sample strictly inside the box, rather than choosing existing grid nodes.
    epsilon = np.finfo(np.float32).eps
    batch["query_coords"] = rng.uniform(
        epsilon, 1 - epsilon, size=(1, num_queries, 3),
    ).astype("float32")
    # There is no grid index for a continuous query. Its S is calculated from
    # source_params in the trainer; the source volume itself stays unchanged.
    batch.pop("query_source_indices")

    # Distribute samples over the six faces, with random positions on each face.
    # Each face has a unique outward normal. Edges/corners are not sampled here.
    face_ids = np.arange(num_boundary) % 6
    rng.shuffle(face_ids)
    boundary_coords = rng.uniform(epsilon, 1 - epsilon, size=(num_boundary, 3)).astype("float32")
    boundary_normals = np.zeros_like(boundary_coords)
    for point_index, face_id in enumerate(face_ids):
        axis = face_id // 2
        side = face_id % 2
        boundary_coords[point_index, axis] = side
        boundary_normals[point_index, axis] = -1 if side == 0 else 1
    batch["bc_coords"] = boundary_coords[None, ...]
    batch["bc_normals"] = boundary_normals[None, ...]
    return {key: tf.convert_to_tensor(value) for key, value in batch.items()}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    # Small starting configuration. Coefficients are illustrative parameters on
    # [0,1]^3; choose physical units/scaling before interpreting rendered results.
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--examples", type=int, default=20)
    parser.add_argument("--single-source", action="store_true",
                        help="Fit one Gaussian at changing continuous positions; fixed monitoring positions")
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--num-queries", type=int, default=128)
    parser.add_argument("--num-boundary", type=int, default=96)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--diffusion", type=float, default=0.1)
    parser.add_argument("--absorption", type=float, default=0.01)
    parser.add_argument("--robin-beta", type=float, default=None)
    parser.add_argument("--weight-res", type=float, default=1.0)
    parser.add_argument("--weight-bc", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("saved_models/steady_state"))
    args = parser.parse_args()
    for name in ("epochs", "examples", "num_queries", "num_boundary", "embed_dim", "num_heads", "patience"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.grid_size < 3:
        parser.error("--grid-size must be >= 3")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if (args.dataset is None) != (args.splits is None):
        parser.error("Supply both --dataset and --splits, or neither")
    if args.single_source:
        if args.dataset is not None:
            parser.error("--single-source currently generates its own Gaussian; omit --dataset/--splits")
        args.examples = 1
    elif args.dataset is None and args.examples < 10:
        parser.error("Use at least 10 examples for nonempty train/validation/test splits")
    return args


def main():

    # SELECT GPU 1 KER JE FREJ DRUGAC COMMENT THIS OUT
   
    gpus = tf.config.list_physical_devices("GPU")  # Select physical GPU 1 (the second GPU)
    if len(gpus) < 2:
        raise RuntimeError(f"Expected at least 2 GPUs, found {len(gpus)}")
    
    tf.config.set_visible_devices(gpus[1], "GPU")
    tf.config.experimental.set_memory_growth(gpus[1], True)

    print("\n **** Selected physical GPU:", gpus[1])
    print("\n")

    ################################


    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)
    train_rng = np.random.default_rng(args.seed)
    val_rng = np.random.default_rng(args.seed + 1)


    pde = SteadyStateDiffusionPDE(
        D=args.diffusion,
        delta_a=args.absorption,
        weight_res=args.weight_res,
        weight_bc=args.weight_bc,
        robin_beta=args.robin_beta,
    )

    ###### GENERATE OR LOAD DATASET ######

    #  a unique output directory protects previous experiments.
    run_dir = args.output_dir / datetime.now().strftime("run_%m_%d__%H_%M_%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    if args.dataset is None:
        # D here means grid DEPTH; pde.D above is the diffusion coefficient.
        data = generate_small_dataset_3d_steady_state(
            batch_size=args.examples,
            H=args.grid_size,
            W=args.grid_size,
            D=args.grid_size,
            seed=args.seed,
        )
        np.savez_compressed(run_dir / "dataset.npz", **data)

        if args.single_source:
            # DIAGNOSTIC ONLY: can the model fit ONE source at all? Monitoring
            # deliberately reuses that source, so this is not a generalization test.
            train_set = data
            val_set = data
            test_set = {key: value[:0] for key, value in data.items()}
            np.savez(
                run_dir / "splits.npz",
                idx_train=np.array([0]), idx_val=np.array([0]),
                idx_test=np.array([], dtype=np.int64),
            )
            print("Single-source fitting: new continuous training points; fixed independent monitoring points; same source.", flush=True)
        else:
            train_set, val_set, test_set = split_pinto_dataset(
                data,
                seed=args.seed,
                save_path=str(run_dir / "splits.npz"),
            )
    else:

        train_set, val_set, test_set = load_pinto_dataset(args.dataset, args.splits)

    # Check that every split contains examples, shape[0] je kok mamo examples
    for name, subset in (("train", train_set), ("validation", val_set), ("test", test_set)):
        if args.single_source and name == "test":
            continue
        if subset["query_coords"].shape[0] == 0:
            raise ValueError(f"The {name} split is empty.")

    # Collect the settings into a dictionary, vars(args) jih da v dicts
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    
    # adds the equation, boundary condition, and number of examples in each split.
    config.update(
        robin_beta=pde.robin_beta,
        equation="-D * lap(u) + delta_a * u = S",
        boundary="u + robin_beta * outward_normal_derivative(u) = 0",
        train_examples=len(train_set["query_coords"]),
        val_examples=len(val_set["query_coords"]),
        test_examples=len(test_set["query_coords"]),
        point_sampling="continuous" if args.single_source else "grid_subset",
    )
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    

    ##### BUILD MODEL AND TRAINER ######


    # Seed the query/key Fourier projections as well as the global initializers.
    model = build_pinto_model_3d_steady_state(
        args.embed_dim, args.num_heads, seed=args.seed,
    )
    
    trainer = SteadyStatePINTOTrainer(model, tf.keras.optimizers.Adam(args.learning_rate), pde)

    # Extract one source example, (20 examples, 4096, 1) -> (1, 4096, 1)
    def example(subset, index):
        return {key: value[index:index+1] for key, value in subset.items()}

    # Only single-source mode changes; multi-source training keeps grid sampling.
    point_sampler = sample_continuous_points if args.single_source else sample_points




    ##### VALIDATION SUBSAMPLING BEFORE TRAINING #####
    
    # za validation seveda uporabljamo iste subsampled queries v vsakmu epochu 
    validation_batches = [] # tu shranimo posamezne example, en example = en batch
    number_of_validation_examples = len(val_set["query_coords"])

    # gremo cez val examples in subsamplamo query coords in tudi boundary cords ter shranmo indicies ter normale samo od subsampled ones. 
    for source_index in range(number_of_validation_examples):
        source_example = example(val_set, source_index)  #izberemo 

        # Draw once from a separate RNG, then reuse these monitoring points.
        validation_batch = point_sampler(source_example, val_rng, args.num_queries, args.num_boundary)
        validation_batches.append(validation_batch)

    # validation_batches je list of dict, kjer je vsak dict en example z keys: query_coords, query_source_indices, bc_coords torej (1, num_queries, 3), mi pa zelimo met en dics z (num_validation_examples, num_queries, 3)
    # we put them v en dict containing numpy arrays za vsak source, torej mamo shape (num_validation_examples, num_queries, 3) za query itd..
    validation_points = {}
    fields_to_save = ["query_coords", "bc_coords", "bc_normals"]
    if not args.single_source:
        fields_to_save.append("query_source_indices")
    for field_name in fields_to_save:
        arrays_for_this_field = []

        for validation_batch in validation_batches:
            arrays_for_this_field.append(validation_batch[field_name].numpy())

        validation_points[field_name] = np.concatenate(arrays_for_this_field, axis=0)

    validation_points_path = run_dir / "validation_points.npz"
    np.savez_compressed(validation_points_path, **validation_points) # shranimo 

    if args.single_source:
        # Compare with u=0 on exactly the fixed continuous monitoring points.
        source_at_monitoring = evaluate_gaussian_source_3d(
            validation_points["query_coords"][0], data["source_params"][0],
        )
        zero_baseline = args.weight_res * float(np.mean(source_at_monitoring**2))
        (run_dir / "zero_baseline.json").write_text(json.dumps(
            {"loss": zero_baseline, "description": "u=0 at fixed continuous monitoring points"}, indent=2,
        ) + "\n")
        print(f"Zero-prediction loss baseline: {zero_baseline:.6g}", flush=True)



    ##### TRAINING LOOP #####

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    number_of_training_examples = len(train_set["query_coords"])
    best_model_path = run_dir / "best.keras" # where the best model will be saved.

    print(f"Outputs: {run_dir}", flush=True)

    
    for epoch in range(1, args.epochs + 1): # kolikokrat gremo cez cel training set

        training_metrics = []
        # vsak epoch ranomdly permutiramo traning examples, Visit every training source once, in a new random order each epoch.
        shuffled_source_indices = train_rng.permutation(number_of_training_examples)

        # gremo cez vse training examples, samplamo query points in passamo v train_step da izracunamo loss
        for source_index in shuffled_source_indices:

            source_example = example(train_set, source_index)

            training_batch = point_sampler(
                source_example,
                train_rng,
                args.num_queries,
                args.num_boundary,
            )
            batch_metrics = trainer.train_step(training_batch)
            training_metrics.append(batch_metrics)

        # Gremo cez val examples in izracunamo loss
        validation_metrics = []
        for validation_batch in validation_batches:

            batch_metrics = trainer.val_step(validation_batch)
            validation_metrics.append(batch_metrics) # dobimo za vsak example {"loss": 0.80, "loss_res": 0.60, "loss_bc": 0.20}

        # Loop through training and validation results in izracunamo avg loss za epoch_results
        epoch_results = {"epoch": epoch}
        for dataset_name, batch_results in (  #gremo cez train in val metrics
            ("train", training_metrics),
            ("val", validation_metrics),
        ):                     
            for loss_name in ("loss", "loss_res", "loss_bc"): # gremo cez vse losses
                loss_values = []
                for batch_metrics in batch_results:     # gremo cez vse examples in njihove specificne losses
                    loss_values.append(float(batch_metrics[loss_name].numpy()))

                mean_loss = float(np.mean(loss_values)) #izracunamo mean loss za epoch
                epoch_results[f"{dataset_name}_{loss_name}"] = mean_loss

        # This checks whether any recorded value iz epoch results is NaN or infinity.
        for metric_value in epoch_results.values():
            if not np.isfinite(metric_value):
                raise ValueError("Non-finite epoch metrics; stopping before saving a model.")

        history.append(epoch_results)
        history_path = run_dir / "history.json"
        history_path.write_text(json.dumps(history, indent=2) + "\n")

        ##### EARLY STOPPING AND BEST MODEL SAVING ######

        current_validation_loss = epoch_results["val_loss"]  #extract the current val loss in jo primerjaj z best val loss
        if current_validation_loss < best_validation_loss: #ce se je model izboljsal, ga shranimo in posodobimo best val loss ter resetiramo epochs_without_improvement
            
            best_validation_loss = current_validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            model.save(best_model_path)

            best_model_info = {"epoch": best_epoch,"val_loss": best_validation_loss}
            best_info_path = run_dir / "best.json"
            best_info_path.write_text(json.dumps(best_model_info, indent=2) + "\n")
        else:   # ce se val loss ni izboljsal pristejemo patience/early stopping counter
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch}: "
            f"train={epoch_results['train_loss']:.5g} "
            f"val={current_validation_loss:.5g} "
            f"PDE={epoch_results['val_loss_res']:.5g} "
            f"BC={epoch_results['val_loss_bc']:.5g} "
            f"best_epoch={best_epoch}",
            flush=True,
        )
        # ce epoch without improvement preseze patience prekinemo training loop -> early stopping
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping after {args.patience} epochs without improvement.", flush=True)
            break

    print(f"Best model: {best_model_path} (epoch {best_epoch})", flush=True)


if __name__ == "__main__":
    main()
