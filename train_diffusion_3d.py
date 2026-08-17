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
        weight_bc=0.0006,
        bc_eps=1e-3,
        bc_type="neumann",   # "neumann" or "dirichlet"
        dirichlet_value=0.0,
        Nt=60,               # number of time steps per trajectory
        causal=True, # IZKLJUCEN CAUSAL KER NIMAMO ALIGNANIH SUBSAMPLED COORDINAT  --> zdj mamo
        causal_eps=40.0,
        image_shape=image_shape
        )
    
    trainer = PINTOTrainer(model, optimizer, pde)

    dataset_name =  "saved_dataset/32x32x32_dataset_t_do_06_60_timesteps.npz"
    split_name = "saved_dataset/32x32x32_dataset_t_do_06_60_timesteps_splits.npz"


    train_set, val_set, test_set = load_pinto_dataset(dataset_name, split_name )
    
    ime_modela = "32x32x32_dataset_t_do_06_60_timesteps_sigmoid"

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

    ckpt = tf.train.Checkpoint(model=model, optimizer=optimizer)
    ckpt_manager = tf.train.CheckpointManager(
        ckpt, directory=ckpt_dir, max_to_keep=5
    )

    print(f"Checkpoint directory: {ckpt_dir}", flush=True)



    
    epochs=3000
    patience=300
    best_val = np.inf
    epochs_no_improve = 0
    min_delta=1e-5

    N_sample_xyz = 1  # number of interior query points to sample THE VOLUME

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
    best_ckpt_path = None

    B_train = train_set["query_coords"].shape[0]

    print("\n🔁 Starting PINN training...\n")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        epoch_loss = []

        # TRAINING (batch size = 1 PDE, gremo cez vse IC-je)
        for b in range(B_train):

            # For each array in the dataset, extract the same PDE index.
            batch = {
                k: tf.convert_to_tensor(v[b:b+1]) # u cant do v[b] ker s tem dobis (5120, 4) in ne (1, 5120, 4)
                for k, v in train_set.items()
            }

            # SUBSAMPLING: SAMPLAMO SIMPLE CEZ VSE X,Y,Z,T, NE SAMO CEZ VOXELS
            # query_coords = batch["query_coords"]  # (1, Nq, 4)
            # Nq = tf.shape(query_coords)[1]
            #  random indices for subsampling but keep only n_sample indices, range produces indices [0, 1, 2, 3, ..., 40959] in shuffle permutates the indices to [182, 39201, 7, 1200, 55, ...] for exmaple, then we just take N_sample of them
            # idx = tf.random.shuffle(tf.range(Nq))[:N_sample]
            # # subsample query points: Gather takes specific elements from a tensor using index positions.
            # batch["query_coords"] = tf.gather(
            #     query_coords, idx, axis=1
            # )
            


            # SUBSAMPLING: SAMPLAMO SAMO CEZ VOLUMEN, NOT CEZ TIME STEPS
            query_coords = batch["query_coords"]   # (1, Nq, 4)
            T = pde.Nt
            H, W, Z = pde.H, pde.W, pde.Z
            Nxyz = H * W * Z 
            # sample spatial voxel indices torej samo range produces indices [0, 1, 2, 3, ..., 16*16*16] in shuffle permutates the indices to [182, 3201, 7, 1200, 55, ...] 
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

        train_loss = sum(epoch_loss) / len(epoch_loss)
        train_history.append(train_loss)



        # VALIDATION (batch size = 1 PDE, gremo cez vse IC-je selected za validation)
        B_val = val_set["query_coords"].shape[0]
        val_loss_list = []

        for b in range(B_val):
            batch = {
                k: tf.convert_to_tensor(v[b:b+1])
                for k, v in val_set.items()
            }
            
            # subsampling for validation as well
            # query_coords = batch["query_coords"]
            # Nq = tf.shape(query_coords)[1]
            # idx = tf.random.shuffle(tf.range(Nq))[:N_sample]
            # batch["query_coords"] = tf.gather(
            #     query_coords, idx, axis=1
            # )

            # SUBSAMPLING: SAMPLAMO SAMO CEZ VOLUMEN, NOT CEZ TIME STEPS
            query_coords = batch["query_coords"]   # (1, Nq, 4)
            T = pde.Nt
            H, W, Z = pde.H, pde.W, pde.Z
            Nxyz = H * W * Z
            # sample spatial voxel indices torej samo range produces indices [0, 1, 2, 3, ..., 16*16*16], WE DONT SHUFFLE THEM LIKE IN TRAINING LOOP AMPAK OHRANJAMO ISTE INDEXE EVERY EPOCH
            spatial_idx = tf.range(Nxyz)[:N_sample_xyz]
            # build indices across all timesteps
            idx_list = []
            for t in range(T):
                idx_list.append(spatial_idx + t * Nxyz) # vzamemo random generated spatial_idx in ga premaknemo za timestep*16*16*16 torej loopamo cez timestepse in za vsak timestep vzamemo isti spatial_idx 

            idx = tf.concat(idx_list, axis=0)

            # gather those points
            batch["query_coords"] = tf.gather(query_coords, idx, axis=1)



            metrics = trainer.val_step(batch)
            val_loss_list.append(float(metrics["loss"]))

        val_loss = sum(val_loss_list) / len(val_loss_list)
        val_history.append(val_loss)

        epoch_end = time.time()

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:4d} | "
                f"train={train_loss:.4e} | "
                f"val={val_loss:.4e} | "
                f"time={epoch_end - epoch_start:.2f}s"
            )

        # save every 50th epoch ampak v ckpt_path, the best model is saved v best_ckpt_path v early stopping delu
        if epoch % 50 == 0:
            ckpt_path = ckpt_manager.save()
            print(f"Saved checkpoint: {ckpt_path}")

        # =======================
        # EARLY STOPPING + CKPT
        # =======================
        if val_loss < best_val - min_delta:
            best_val = val_loss
            epochs_no_improve = 0

            if ckpt_manager:
                best_ckpt_path = ckpt_manager.save()
                # print(f"💾 Saved checkpoint: {ckpt_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n🛑 Early stopping at epoch {epoch}")
                break
            
    print("\n✅ TRAINING COMPLETE YASS BITCH!\n")
   

    # restore the latest checkpoint torej checkpoint kjer smo imeli najmanjsi val loss, zato da ne savamo modela po patience iteracijah
    # restore best weights
    if ckpt_manager.latest_checkpoint:
        ckpt.restore(ckpt_manager.latest_checkpoint)
        print(f"✅ Restored best checkpoint: {ckpt_manager.latest_checkpoint}")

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
