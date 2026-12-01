
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

# examples/train_diffusion.py
import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import time
import sys
sys.stdout.reconfigure(encoding="utf-8") # da lahko printamo emojis 
sys.stderr.reconfigure(encoding="utf-8")
from datetime import datetime

print("GPUs:", tf.config.list_physical_devices('GPU'))
if  tf.config.list_physical_devices('GPU'):
    print("** WE HAVE GPU!!!!!! **")


from datasets import generate_small_dataset, split_pinto_dataset, load_pinto_dataset
from model_3d import build_pinto_model_3d
from diffusion_3d import DiffusionPDE
from train_steps_3d import PINTOTrainer
from scripts.validation_sampling import make_validation_spatial_indices
from scripts.training_progress import TrainingProgress, validate_resume_checkpoint


# def make_fake_batch(batch_size=4, image_shape=(32, 32), times=(0.0, 0.01, 0.02)):
#     H, W = image_shape
#     # example: random Gaussian blobs as IC
#     ic_coords = make_ic_coords(image_shape)          # (H*W, 3)
#     query_coords = make_query_coords(image_shape, times)  # (T, H*W, 3)

#     ic_coords = np.repeat(ic_coords[None, ...], batch_size, axis=0)
#     query_coords = np.repeat(query_coords[None, ...], batch_size, axis=0)
#     ic_values = np.random.rand(batch_size, H*W, 1).astype("float32")

#     batch = {
#         "ic_coords": ic_coords.astype("float32"),
#         "query_coords": query_coords.reshape(batch_size, -1, 3).astype("float32"),
#         "ic_values": ic_values,
#     }
#     return batch


def debug_print_batch(batch_np, batch_tf, name="Batch Debug"):
    print("\n" + "="*40)
    print(f"{name}")
    print("="*40)

    for key in batch_np.keys():
        np_val = batch_np[key]
        tf_val = batch_tf[key]

        print(f"\n--- {key} ---")
        print(f"NumPy shape : {np_val.shape}, dtype={np_val.dtype}")
        print(f"Tensor shape: {tf_val.shape}, dtype={tf_val.dtype}")

        # Print min/max
        print(f"min={np_val.min():.5f}, max={np_val.max():.5f}")

        # Print a few values
        flat = np_val.reshape(-1)
        print("sample values:", flat[:10], "...")




def main():
    image_shape = (32, 32, 32)

    # makke model
    model = build_pinto_model_3d(embed_dim=32, num_heads=2)
    optimizer = tf.keras.optimizers.Adam(1e-3)
    # naternirani hyperparamters weightsi za 2d: w_res=1.838213  w_ic=1304.170288  w_bc=0.001453 | epoch time: 0.14
    # chat gpt suggestion za 3d weights based on neki ratios:         weight_res=3.5, weight_ic=2600.0, weight_bc=0.0006,

    pde = DiffusionPDE( 
        D=0.1,
        weight_res=3.5,
        weight_ic=3000.0,
        weight_bc=0.01,
        bc_eps=1e-3,
        bc_type="neumann",   # "neumann" or "dirichlet"
        dirichlet_value=0.0,
        Nt=60,               # number of time steps per trajectory
        causal=True, # IZKLJUCEN CAUSAL KER NIMAMO ALIGNANIH SUBSAMPLED COORDINAT  --> zdj mamo
        causal_eps=40.0,
        image_shape=image_shape
        )
    
    trainer = PINTOTrainer(model, optimizer, pde)

    dataset_name =  "saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples.npz"
    split_name = "saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_40_examples_splits.npz"


    train_set, val_set, test_set = load_pinto_dataset(dataset_name, split_name )
    
    ime_modela = "32x32x32_dataset_t_do_06_60_timesteps_40_examples_CASUAL_2"

    #sanity check shapes
    # for name, dataset in [("train", train_set), ("val", val_set)]:
    #     print("sanity check za shapes, morejo bit 4", name)
    #     print(dataset["query_coords"].shape)
    #     print(dataset["ic_coords"].shape)
    #     print(dataset["bc_coords"].shape)


    # SELECT ONLY ONE EXAMPLE FOR EACH!!
    # train_set = {k: v[:1] for k, v in train_set.items()}
    # val_set   = {k: v[:1] for k, v in val_set.items()}
    # test_set  = {k: v[:1] for k, v in test_set.items()}

    # PLOT SOME INITIAL CONDITIONS FROM TRAIN SET
    # H = W = D = 8
    # u_ic = train_set["ic_values"][0]   # (H*W*D, 1)
    # u_ic = u_ic.reshape(H, W, D)       # (H, W, D)

    # print("IC shape:", u_ic.shape)
    # print("IC min/max:", u_ic.min(), u_ic.max())

    # # ---- Choose which z slices to show ----
    # z_slices = list(range(D))  # show all slices

    # # ---- Shared color scale ----
    # vmin = u_ic.min()
    # vmax = u_ic.max()

    # # ---- Plot ----
    # fig, axes = plt.subplots(
    #     1, len(z_slices),
    #     figsize=(3 * len(z_slices), 3)
    # )

    # for j, z in enumerate(z_slices):
    #     im = axes[j].imshow(
    #         u_ic[:, :, z],
    #         cmap="viridis",
    #         vmin=vmin,
    #         vmax=vmax
    #     )
    #     axes[j].set_title(f"z = {z}")
    #     axes[j].axis("off")

    # # single shared colorbar
    # fig.colorbar(
    #     im,
    #     ax=axes.ravel().tolist(),
    #     shrink=0.8,
    #     label="IC value"
    # )

    # plt.suptitle("Initial Condition — z slices")
    # plt.tight_layout()
    # plt.show()


    # Convert entire batch dictionaries to TF tensors
    # val_set   = {k: tf.convert_to_tensor(v) for k, v in val_set.items()}
    # test_set  = {k: tf.convert_to_tensor(v) for k, v in test_set.items()}

    print("Train batch size:", train_set["ic_coords"].shape[0])
    print("Val batch size:", val_set["ic_coords"].shape[0])
    print("Test batch size:", test_set["ic_coords"].shape[0])

    # --- Prepare checkpoints ---
    run_id = f"{ime_modela}_{dataset_name}_{split_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ckpt_dir = os.path.join("checkpoints", "pinto", run_id)
    os.makedirs(ckpt_dir, exist_ok=True)

    progress = TrainingProgress()
    ckpt = tf.train.Checkpoint(model=model, optimizer=optimizer, progress=progress)
    ckpt_manager = tf.train.CheckpointManager(
        ckpt, directory=ckpt_dir, max_to_keep=5
    )
    # Keep the best model independently: periodic saves may prune only their
    # own history, never the checkpoint used for the final model export.
    best_ckpt_manager = tf.train.CheckpointManager(
        ckpt, directory=os.path.join(ckpt_dir, "best"), max_to_keep=1
    )

    print(f"Checkpoint directory: {ckpt_dir}", flush=True)



    
    epochs=3000
    patience=300
    min_delta=1e-5

    # To resume, set this to a new-format checkpoint prefix (without .index).
    # Epoch, best loss, patience counter, and best path restore automatically.
    # Keep the same dataset, validation definition, and loss settings.
    resume_checkpoint = None
    resume_start_epoch = 0

    if resume_checkpoint and not tf.io.gfile.exists(resume_checkpoint + ".index"):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_checkpoint}")

    if resume_checkpoint:
        validate_resume_checkpoint(resume_checkpoint)

    N_sample_xyz = 16  # training spatial points, resampled on every update

    # Fixed validation lattice: one point at the center of each spatial cell.
    # Two cells per axis gives 8 locations throughout the volume, independent
    # of training sampling. Increase to 3 (27 points) if memory permits.
    val_points_per_axis = 2
    val_spatial_idx = tf.constant(
        make_validation_spatial_indices(image_shape, val_points_per_axis),
        dtype=tf.int32,
    )
    N_val_sample_xyz = val_points_per_axis ** 3

    # -----------------------------
    # Run metadata / experiment info
    # -----------------------------
    Nx, Ny, Nz = image_shape
    n_train = train_set["ic_coords"].shape[0]
    n_val   = val_set["ic_coords"].shape[0]
    n_test  = test_set["ic_coords"].shape[0]

    print("\n" + "="*60)
    print("               PINTO 3D TRAINING METADATA")
    print("="*60)
    print(f"Model name           : {ime_modela}")
    print(f"Volume size (x,y,z)  : ({Nx}, {Ny}, {Nz})")
    print(f"Timesteps (Nt)       : {pde.Nt}")
    print(f"N_sample per volume  : {N_sample_xyz}")
    print(f"Validation spatial points: {N_val_sample_xyz} (fixed lattice)")
    print("-"*60)
    print(f"Train examples       : {n_train}")
    print(f"Validation examples  : {n_val}")
    print(f"Test examples        : {n_test}")
    print(f"Dataset name         : {dataset_name}")
    print(f"Split name           : {split_name}")
    print("-"*60)
    print(f"Boundary condition   : {pde.bc_type}")
    if pde.bc_type == "dirichlet":
        print(f"Dirichlet value      : {pde.dirichlet_value}")
    print(f"Boundary eps         : {pde.bc_eps}")
    print("-"*60)
    print(f"Causal               : {pde.causal}")
    print(f"Causal eps           : {pde.causal_eps}")
    print("Validation residual : ordinary MSE (no causal time weights)")
    print("-"*60)
    print(f"Loss weight - res    : {pde.weight_res}")
    print(f"Loss weight - ic     : {pde.weight_ic}")
    print(f"Loss weight - bc     : {pde.weight_bc}")
    print("-"*60)
    print(f"Epochs               : {epochs}")
    print(f"Patience             : {patience}")
    print(f"Min delta            : {min_delta}")
    print("="*60 + "\n")

    

    train_history = []
    val_history = []

    if resume_checkpoint:
        status = ckpt.restore(resume_checkpoint)
        status.assert_existing_objects_matched()

        print(f"✅ Checkpoint restored: {resume_checkpoint}")
        print(f"Optimizer iterations: {int(optimizer.iterations.numpy())}")

        resume_start_epoch = int(progress.epoch.numpy())
        progress.best_path()  # Fail early if the protected best files were moved/deleted.
        print(f"✅ Restored epoch: {resume_start_epoch}")
        print(f"Best validation loss: {float(progress.best_val.numpy()):.6e}")
        print(f"Patience used: {int(progress.epochs_no_improve.numpy())}/{patience}")
        print(f"Continuing training from epoch {resume_start_epoch + 1}")

    B_train = train_set["query_coords"].shape[0]

    print("\nStarting PINN training...\n")
    start_time = time.time()

    for epoch in range(resume_start_epoch + 1, epochs + 1):
        if int(progress.epochs_no_improve.numpy()) >= patience:
            print("Saved run already reached early stopping; exporting its best model.")
            break
        epoch_start = time.time()
        epoch_loss = []
        epoch_res_loss = []
        epoch_ic_loss = []
        epoch_bc_loss = []
        epoch_res_per_t = []
        epoch_causal_weights = []

        # TRAINING (batch size = 1 PDE, gremo cez vse IC-je)
        for b in range(B_train):

            # For each array in the dataset, extract the same PDE index.
            batch = {
                k: tf.convert_to_tensor(v[b:b+1]) # u cant do v[b] ker s tem dobis (5120, 4) in ne (1, 5120, 4)
                for k, v in train_set.items()
            }

            # SUBSAMPLING: SAMPLAMO SAMO CEZ VOLUMEN, NOT CEZ TIME STEPS
            query_coords = batch["query_coords"]   # (1, Nq, 4)
            T = pde.Nt
            H, W, Z = pde.H, pde.W, pde.Z
            Nxyz = H * W * Z 
            # sample spatial voxel indices torej samo range produces indices [0, 1, 2, 3, ..., 16*16*16] in shuffle permutates the indices to [182, 3201, 7, 1200, 55, ...] in pol vzames tok teh indexov kot je N_sample_xyz
            spatial_idx = tf.random.shuffle(tf.range(Nxyz))[:N_sample_xyz]
            
            # tf.print("Spatial indices (shuffled):", spatial_idx)
            # tf.print("Spatial indices (shuffled):", spatial_idx.shape)

            # build indices across all timesteps
            idx_list = []
            for t in range(T): # mores jih stackat po time blocksih po vrsti ce ne casual weighing ne dela
                idx_list.append(spatial_idx + t * Nxyz) # vzamemo random generated spatial_idx in ga premaknemo za timestep*16*16*16 torej loopamo cez timestepse in za vsak timestep vzamemo isti spatial_idx 

            idx = tf.concat(idx_list, axis=0)

            # gather those points
            batch["query_coords"] = tf.gather(query_coords, idx, axis=1)

            # print("selected indices", idx.numpy())
            # print("Subsampled query coords shape:", batch["query_coords"].shape)
            # tf.print("train_step query_coords shape:", tf.shape(batch["query_coords"]))
            # tf.print("train_step ic_coords shape:", tf.shape(batch["ic_coords"]))
            # tf.print("train_step ic_values shape:", tf.shape(batch["ic_values"]))
            # print("Subsampled query coords:", batch["query_coords"].numpy())


            metrics = trainer.train_step(batch)
            epoch_loss.append(float(metrics["loss"]))
            epoch_res_loss.append(float(metrics["loss_res"]))
            epoch_ic_loss.append(float(metrics["loss_ic"]))
            epoch_bc_loss.append(float(metrics["loss_bc"]))
            epoch_res_per_t.append(metrics["res_per_t"].numpy().mean(axis=0))
            epoch_causal_weights.append(metrics["causal_weights"].numpy().mean(axis=0))

        train_loss = sum(epoch_loss) / len(epoch_loss)
        train_res_loss = sum(epoch_res_loss) / len(epoch_res_loss)
        train_ic_loss = sum(epoch_ic_loss) / len(epoch_ic_loss)
        train_bc_loss = sum(epoch_bc_loss) / len(epoch_bc_loss)
        # Average actual runtime diagnostics over all examples, not just the last call.
        train_res_per_t = np.mean(epoch_res_per_t, axis=0)
        train_causal_weights = np.mean(epoch_causal_weights, axis=0)
        train_history.append(train_loss)



        # VALIDATION (batch size = 1 PDE, gremo cez vse IC-je selected za validation)
        B_val = val_set["query_coords"].shape[0]
        val_loss_list = []
        val_res_loss_list = []
        val_ic_loss_list = []
        val_bc_loss_list = []
        val_res_per_t_list = []

        for b in range(B_val):
            batch = {
                k: tf.convert_to_tensor(v[b:b+1])
                for k, v in val_set.items()
            }
            

            # SUBSAMPLING: SAMPLAMO SAMO CEZ VOLUMEN, NOT CEZ TIME STEPS
            query_coords = batch["query_coords"]   # (1, Nq, 4)
            T = pde.Nt
            H, W, Z = pde.H, pde.W, pde.Z
            Nxyz = H * W * Z
            # Reuse the same distributed locations nasih query tock za validation across EPOCHS, TOREJ ISTE SAMPLED POINTS EVENLY DISTRIBUTED CEZ VOLUMENE SAMO DA SO VEDNO DRUGI VOLUMNI.
            spatial_idx = val_spatial_idx
            # build indices across all timesteps
            idx_list = []
            for t in range(T):
                idx_list.append(spatial_idx + t * Nxyz) # vzamemo random generated spatial_idx in ga premaknemo za timestep*16*16*16 torej loopamo cez timestepse in za vsak timestep vzamemo isti spatial_idx 

            idx = tf.concat(idx_list, axis=0)

            # gather those points
            batch["query_coords"] = tf.gather(query_coords, idx, axis=1)

            # metrics = trainer.val_step(batch)
            metrics = trainer.val_step(batch, seed=tf.constant([42, b], dtype=tf.int32)) # -> drugacni indicies cez b, torej cez examples, npr: Example 0 gets IC indices [152, 87, 930, ...], Example 1 gets IC indices [418, 26, 741, ...]
            val_loss_list.append(float(metrics["loss"]))
            val_res_loss_list.append(float(metrics["loss_res"]))
            val_ic_loss_list.append(float(metrics["loss_ic"]))
            val_bc_loss_list.append(float(metrics["loss_bc"]))
            val_res_per_t_list.append(metrics["res_per_t"].numpy().mean(axis=0))

        val_loss = sum(val_loss_list) / len(val_loss_list)
        val_res_loss = sum(val_res_loss_list) / len(val_res_loss_list)
        val_ic_loss = sum(val_ic_loss_list) / len(val_ic_loss_list)
        val_bc_loss = sum(val_bc_loss_list) / len(val_bc_loss_list)
        val_history.append(val_loss)
        val_res_per_t = np.mean(val_res_per_t_list, axis=0)

        epoch_end = time.time()

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:4d} | time={epoch_end - epoch_start:.2f}s\n"
                f"  residual mode: train={'causal' if pde.causal else 'ordinary MSE'}, "
                f"val=ordinary MSE\n"
                f"  train total={train_loss:.4e} | raw: "
                f"res={train_res_loss:.4e}, ic={train_ic_loss:.4e}, bc={train_bc_loss:.4e}\n"
                f"  train weighted: "
                f"res={pde.weight_res * train_res_loss:.4e}, "
                f"ic={pde.weight_ic * train_ic_loss:.4e}, "
                f"bc={pde.weight_bc * train_bc_loss:.4e}\n"
                f"  val   total={val_loss:.4e} | raw: "
                f"res={val_res_loss:.4e}, ic={val_ic_loss:.4e}, bc={val_bc_loss:.4e}\n"
                f"  val   weighted: "
                f"res={pde.weight_res * val_res_loss:.4e}, "
                f"ic={pde.weight_ic * val_ic_loss:.4e}, "
                f"bc={pde.weight_bc * val_bc_loss:.4e}\n"
                f"  train ordinary residual MSE={train_res_per_t.mean():.4e}\n"
                f"  epoch-mean residual MSE [first, middle, last time]: "
                f"train={train_res_per_t[0]:.4e}, {train_res_per_t[pde.Nt//2]:.4e}, {train_res_per_t[-1]:.4e}; "
                f"val={val_res_per_t[0]:.4e}, {val_res_per_t[pde.Nt//2]:.4e}, {val_res_per_t[-1]:.4e}\n"
                f"  epoch-mean training time weights [first, middle, last]: "
                f"{train_causal_weights[0]:.4e}, {train_causal_weights[pde.Nt//2]:.4e}, {train_causal_weights[-1]:.4e}"
            )

        # =======================
        # EARLY STOPPING + CKPT
        # =======================
        progress.record_epoch(epoch, val_loss, min_delta, best_ckpt_manager)
        should_stop = int(progress.epochs_no_improve.numpy()) >= patience

        # Save only after the completed epoch's progress has been updated.
        if epoch % 50 == 0 or should_stop or epoch == epochs:
            ckpt_path = ckpt_manager.save(checkpoint_number=epoch)
            print(f"Saved recovery checkpoint: {ckpt_path}")

        if should_stop:
            print(f"\n🛑 Early stopping at epoch {epoch}")
            break
            
    print("\n✅ TRAINING COMPLETE YASS BITCH!\n")
   

    # Restore the checkpoint recorded when validation loss was lowest. This is
    # distinct from ``latest_checkpoint``, which may be a later periodic save.
    best_ckpt_path = progress.best_path()
    if best_ckpt_path:
        ckpt.restore(best_ckpt_path)
        print(f"Restored best checkpoint: {best_ckpt_path}")
    else:
        print("No best checkpoint was recorded; saving the final model weights.")

    total_time = time.time() - start_time
    print(f"\n Total training time: {total_time/60:.2f} minutes ({total_time:.1f} sec)")
    

    final_model_dir = os.path.join("saved_models", ime_modela + ".keras")
    os.makedirs("saved_models", exist_ok=True)
    model.save(final_model_dir)
    print(f"Model saved to: {final_model_dir}")





    # Convert numpy to TensorFlow tensors
    # batch_tf = {k: tf.convert_to_tensor(v) for k, v in batch_np.items()}

    # # --- One test training step ---
    # logs = trainer.train_step(batch_tf)
    # print({k: float(v) for k, v in logs.items()})




    # for step in range(1000):
    #     batch_np = make_fake_batch()
    #     batch_tf = {k: tf.convert_to_tensor(v) for k, v in batch_np.items()}
    #     logs = trainer.train_step(batch_tf)
    #     if step % 100 == 0:
    #         print(step, {k: float(v) for k, v in logs.items()})

if __name__ == "__main__":
    main()
