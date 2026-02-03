# examples/train_diffusion.py
import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import time

print("GPUs:", tf.config.list_physical_devices('GPU'))
if  tf.config.list_physical_devices('GPU'):
    print("✨ WE HAVE GPU!!!!!!!✨")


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
    image_shape = (8, 8, 8)

    # makke model
    model = build_pinto_model_3d(embed_dim=64, num_heads=2)
    optimizer = tf.keras.optimizers.Adam(1e-3)
    # naternirani hyperparamters weightsi: w_res=1.838213  w_ic=1304.170288  w_bc=0.001453 | epoch time: 0.14


    pde = DiffusionPDE( D=0.1,
        weight_res=4.838,
        weight_ic=9304.0,
        weight_bc=0.014,
        bc_eps=1e-3,
        bc_type="neumann",   # "neumann" or "dirichlet"
        dirichlet_value=0.0,
        Nt=10,               # number of time steps per trajectory
        causal=True, # ZA ZACETEK MAMO BREZ CASUAL LOSS
        causal_eps=50.0,
        image_shape=image_shape
        )
    
    trainer = PINTOTrainer(model, optimizer, pde)


    train_set, val_set, test_set = load_pinto_dataset(
    "saved_dataset/full_dataset_3d.npz",
    "saved_dataset/pinto_split_indices_3d.npz"
    )

    #sanity check shapes
    for name, dataset in [("train", train_set), ("val", val_set)]:
        print("sanity check za shapes, morejo bit 4", name)
        print(dataset["query_coords"].shape)
        print(dataset["ic_coords"].shape)
        print(dataset["bc_coords"].shape)

    # PLOT SOME INITIAL CONDITIONS FROM TRAIN SET
    # ic_values = train_set["ic_values"]  # (B_train, H*W, 1)
    # H, W = 8, 8
    # fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    # for i in range(4):
    #     img = ic_values[i].reshape(H, W)
    #     axes[i].imshow(img, cmap="viridis")
    #     axes[i].set_title(f"Train IC {i}")
    #     axes[i].axis("off")
    # plt.tight_layout()
    # plt.show()

    # SELECT ONLY ONE EXAMPLE FOR EACH!!
    # train_set = {k: v[:1] for k, v in train_set.items()}
    # val_set   = {k: v[:1] for k, v in val_set.items()}
    # test_set  = {k: v[:1] for k, v in test_set.items()}



    # Convert entire batch dictionaries to TF tensors
    train_set = {k: tf.convert_to_tensor(v) for k, v in train_set.items()}
    val_set   = {k: tf.convert_to_tensor(v) for k, v in val_set.items()}
    test_set  = {k: tf.convert_to_tensor(v) for k, v in test_set.items()}

    print("Train batch size:", train_set["ic_coords"].shape[0])
    print("Val batch size:", val_set["ic_coords"].shape[0])
    print("Test batch size:", test_set["ic_coords"].shape[0])

    # --- Prepare checkpoints ---
    ckpt = tf.train.Checkpoint(model=model, optimizer=optimizer)
    ckpt_manager = tf.train.CheckpointManager(
        ckpt, directory="checkpoints/pinto", max_to_keep=5
    )

    
    epochs=2000
    patience=520
    best_val = np.inf
    epochs_no_improve = 0
    min_delta=1e-5

    


    train_history = []
    val_history = []

    print("\n🔁 Starting PINN training...\n")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # =======================
        #  TRAINING EPOCH
        # =======================
        train_metrics = trainer.train_step(train_set)
        train_loss = float(train_metrics["loss"])
        train_history.append(train_loss)

        # =======================
        #  VALIDATION EPOCH
        # =======================
        val_metrics = trainer.val_step(val_set)
        val_loss = float(val_metrics["loss"])
        val_history.append(val_loss)

        # Print occasional summaries
        epoch_end = time.time()
        epoch_time = epoch_end - epoch_start

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d} | "
                f"train={train_loss:.6f} | "
                f"val={val_loss:.6f} | "
                f"res={float(train_metrics['loss_res']):.4f}"
                f" epoch time: {epoch_time:.2f}"
            )

        # =======================
        # EARLY STOPPING + CKPT
        # =======================
        if val_loss < best_val - min_delta:
            best_val = val_loss
            epochs_no_improve = 0

            if ckpt_manager:
                ckpt_path = ckpt_manager.save()
                # print(f"💾 Saved checkpoint: {ckpt_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n🛑 Early stopping at epoch {epoch}")
                break
            
    print("\n✅ TRAINING COMPLETE YASS BITCH!\n")
    total_time = time.time() - start_time
    print(f"\n Total training time: {total_time/60:.2f} minutes ({total_time:.1f} sec)")
    
    ime_modela = "moja_rita_3d"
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
