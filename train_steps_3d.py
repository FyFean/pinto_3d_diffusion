import tensorflow as tf
from diffusion_3d import DiffusionPDE

class PINTOTrainer:
    def __init__(self, model, optimizer, pde: DiffusionPDE):
        self.model = model
        self.optimizer = optimizer
        self.pde = pde

    @tf.function
    def train_step(self, batch):

        query_coords = batch["query_coords"]  # (B, Nq, 4)
        ic_coords    = batch["ic_coords"]     # (B, Nic, 4)
        ic_values    = batch["ic_values"]     # (B, Nic, 1)
        bc_coords    = batch["bc_coords"]     # (B, Nb, 4)

        B  = tf.shape(query_coords)[0]
        Nq = tf.shape(query_coords)[1]
        Nic = tf.shape(ic_coords)[1]
        Nb = tf.shape(bc_coords)[1]


        N_BC_subsamples = 512   # try 128, 256, 512, 1024
        N_IC_subsamples = 1024

        # BOUNDARY COORDS SUBSAMPLING
        bc_idx = tf.random.shuffle(tf.range(Nb))[:N_BC_subsamples]
        bc_coords_sub = tf.gather(bc_coords, bc_idx, axis=1)

        # ``bc_coords`` ima trenutno samo koordinate ki imajo casovno koordinato t=0, tko je v datasetu generiran. Ker mamo neumn dataset
        # generation bomo kar tukaj adjustali da bc_times generira random casovne koordinate med min in max casovno koordinato torej iz intervala [t=0, t=T]
        # torej evaluatamo bc_coords_sub na random casovnih koordinatah, ker je to potrebno za Neumann BC, da se enforce throughout the trajectory. Isto na Val stepu
        #
        t_min = tf.reduce_min(query_coords[..., 3])
        t_max = tf.reduce_max(query_coords[..., 3])
        bc_times = tf.random.uniform(
            shape=(B, tf.shape(bc_coords_sub)[1], 1),
            minval=t_min,
            maxval=t_max,
            dtype=bc_coords_sub.dtype,
        )
        bc_coords_sub = tf.concat([bc_coords_sub[..., :3], bc_times], axis=-1)

        coords_all = tf.concat([query_coords, bc_coords_sub], axis=1)  # (B, Nq+Nb_subsampled, 4)
        
        # tf.print("query_coords shape:", tf.shape(query_coords))
        # tf.print("bc_coords full shape:", tf.shape(bc_coords))
        # tf.print("bc_coords subsampled shape:", tf.shape(bc_coords_sub))
        # tf.print("coords_all shape:", tf.shape(coords_all))
        # tf.print("concatinated coords_all shape:", tf.shape(coords_all))
        
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(coords_all)

            u_all = self.model([
                coords_all[..., 0:1],  # x
                coords_all[..., 1:2],  # y
                coords_all[..., 2:3],  # z
                coords_all[..., 3:4],  # t
                ic_coords[..., 0:1],   # x_ic
                ic_coords[..., 1:2],   # y_ic
                ic_coords[..., 2:3],   # z_ic
                ic_coords[..., 3:4],   # t_ic
                ic_values,
            ], training=True)

            # split into interior + boundary
            u_interior = u_all[:, :Nq, :]
            u_boundary = u_all[:, Nq:, :]

            # ---- first deriv: all points ----
            grads_all = tape.gradient(u_all, coords_all)
            u_x = grads_all[..., 0:1]
            u_y = grads_all[..., 1:2]
            u_z = grads_all[..., 2:3]
            u_t = grads_all[..., 3:4]

            # restrict to interior
            u_x_int = u_x[:, :Nq, :]
            u_y_int = u_y[:, :Nq, :]
            u_z_int = u_z[:, :Nq, :]
            u_t_int = u_t[:, :Nq, :]

            # ---- second deriv: only interior u interior wrt all the coords, then extract the appropriate partial derivative i.e. du_x/dx = u_xx derivative (we dont need u_xy, u_xt) and only interior pts ----
            u_xx = tape.gradient(u_x_int, coords_all)[..., 0:1][:, :Nq, :]
            u_yy = tape.gradient(u_y_int, coords_all)[..., 1:2][:, :Nq, :]
            u_zz = tape.gradient(u_z_int, coords_all)[..., 2:3][:, :Nq, :]

            # BC derivatives correspond to bc_coords_sub now, boundary-only derivatives (only if Neumann BC)
            if self.pde.bc_type == "neumann":
                u_bc_x = u_x[:, Nq:, :]
                u_bc_y = u_y[:, Nq:, :]
                u_bc_z = u_z[:, Nq:, :]
            else:
                u_bc_x = u_bc_y = u_bc_z = None

            ######  SUBSAMPLING OF IC FOR IC LOSS + IC REAL VALUES SUBSAMPLED KO RACUNAS MSE ######
            # [0, 1, 2, 3, ..., 16*16] in shuffle permutates the indices to [182, 3201, 7, 1200, 55, ...] 
            spatial_idx = tf.random.shuffle(tf.range(Nic))[:N_IC_subsamples]
            
            ic_coords_sub = tf.gather(ic_coords, spatial_idx, axis=1)
            ic_values_sub = tf.gather(ic_values, spatial_idx, axis=1) # za MSE racunanje 

            # another forward pass for intial conditions prediction because theyre not subsampled oziroma zdj bojo [query coords subsampled ic x,y,z,t=0,    ic coords x,y,z,t=0,    ic values]
            u_ic_pred = self.model([
                ic_coords_sub[..., 0:1], #x_ic
                ic_coords_sub[..., 1:2], #y_ic
                ic_coords_sub[..., 2:3], #z_ic
                ic_coords_sub[..., 3:4], #t_ic # TUKI ZDJ NI * 0 KER BI ZE MOGL BIT ANYWAY BAJE HOPEFULLY OH GOD
                ic_coords[..., 0:1],       # x_ic (full)
                ic_coords[..., 1:2],       # y_ic (full)
                ic_coords[..., 2:3],       # z_ic (full)
                ic_coords[..., 3:4],       # t_ic (full)
                ic_values                  # ic values (full)
            ], training=True)



            # tf.print("\n--- TRAIN STEP DEBUG ---")
            # tf.print("query_coords shape:", tf.shape(query_coords))
            # tf.print("coords all shape:", tf.shape(coords_all))
            # tf.print("ic_coords shape:", tf.shape(ic_coords))
            # tf.print("bc_coords shape:", tf.shape(bc_coords))
            # tf.print("Number of sampled query points:", tf.shape(query_coords)[1])
            # tf.print("subsampled prediction shape:", tf.shape(u_ic_pred))
            # tf.print("subsampled MSE GT shape:", tf.shape(ic_values_sub))



            # -------- physics/residual loss --------
            residual_metrics = self.pde.residual_diagnostics(
                u_t_int, u_xx, u_yy, u_zz
            )
            loss_res = residual_metrics["loss_res"]

            # -------- initial condition loss --------
            # loss_ic = self.pde.ic_loss(
            #     u_interior[:, :ic_coords.shape[1], :], ic_values
            # )
            # tf.print("u_ic_pred shape:", tf.shape(u_ic_pred))
            # tf.print("ic_values_sub shape:", tf.shape(ic_values_sub))

            loss_ic = self.pde.ic_loss(u_ic_pred, ic_values_sub)

            # -------- boundary condition loss --------
            loss_bc = self.pde.bc_loss(
                u_boundary, u_bc_x, u_bc_y, u_bc_z, bc_coords_sub
            )

            total_loss = ( 
                self.pde.weight_res * loss_res +
                self.pde.weight_ic  * loss_ic  +
                self.pde.weight_bc  * loss_bc
            )

            # -------- BACKWARD PASS --------
            grads = tape.gradient(total_loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
            del tape

            print("coords_all.shape[-1] mora biti 4:", coords_all.shape[-1])

            return {
                **residual_metrics,
                "loss": total_loss,
                "loss_res": loss_res,
                "loss_ic": loss_ic,
                "loss_bc": loss_bc,
            }




    @tf.function
    def val_step(self, batch, seed):
        """
        Validation step for 3D PINTO diffusion.
        - No weight updates
        - Gradients only w.r.t coordinates
        - Ordinary PDE residual across all times, regardless of training causality
        """

        query_coords = batch["query_coords"]  # (B, Nq, 4) -> torej vsakic iste koordinate ki pridejo iz funkcije  make_validation_spatial_indices(...)
        ic_coords    = batch["ic_coords"]     # (B, Nic, 4)
        ic_values    = batch["ic_values"]     # (B, Nic, 1)
        bc_coords    = batch["bc_coords"]     # (B, Nb, 4)

        B  = tf.shape(query_coords)[0]
        Nq = tf.shape(query_coords)[1]
        Nb = tf.shape(bc_coords)[1]

        N_BC_subsamples = 512   # try 128, 256, 512, 1024
        N_IC_subsamples = 1024

        # BOUNDARY COORDS SUBSAMPLING
        # bc_idx = tf.random.shuffle(tf.range(Nb))[:N_BC_subsamples] # --> RANDOM EVERY VAL STEP, NOT GOOD, WE WANT SAME SUBSAMPLED POINTS FOR EVERY VAL EPOCH, SO WE CAN COMPARE LOSS ACROSS EPOCHS
        
        # Fixed random BC indices for reproducible validation. -> BETTER, SELECTSAME SUBSAMPLED POINTS BASED ON THE SEED 
        bc_idx = tf.random.experimental.stateless_shuffle(
            tf.range(Nb),
            seed=seed + tf.constant([0, 1], dtype=tf.int32)
        )[:N_BC_subsamples] # btw, stateless shuffle always produces the same permutation when given the same seed.

        bc_coords_sub = tf.gather(bc_coords, bc_idx, axis=1)

        # Match training: enforce the Neumann condition at random times
        # throughout the trajectory.
        t_min = tf.reduce_min(query_coords[..., 3])
        t_max = tf.reduce_max(query_coords[..., 3])
        # bc_times = tf.random.uniform(
        #     shape=(B, tf.shape(bc_coords_sub)[1], 1),
        #     minval=t_min,
        #     maxval=t_max,
        #     dtype=bc_coords_sub.dtype,
        # )

        # Fixed random BC times for reproducible validation. Torej BC tudi gre cez random times, torej imamo koordinate in jih distrubuiramo cez ceu casovni interval. Vedno iste spet.
        bc_times = tf.random.stateless_uniform(
            shape=(B, tf.shape(bc_coords_sub)[1], 1),
            seed=seed + tf.constant([0, 2], dtype=tf.int32),
            minval=t_min,
            maxval=t_max,
            dtype=bc_coords_sub.dtype,
        )


        bc_coords_sub = tf.concat([bc_coords_sub[..., :3], bc_times], axis=-1)

        # -------- CONCAT interior subsampled + boundary subsampled --------
        coords_all = tf.concat([query_coords, bc_coords_sub], axis=1)  # (B, Nq+Nb_subsampled, 4)
        # coords_all = tf.concat([query_coords, bc_coords], axis=1)  # (B, Nq+Nb, 4)

        with tf.GradientTape(persistent=True) as tape:
            tape.watch(coords_all)

            # -------- ONE forward pass --------
            u_all = self.model([
                coords_all[..., 0:1],  # x
                coords_all[..., 1:2],  # y
                coords_all[..., 2:3],  # z
                coords_all[..., 3:4],  # t
                ic_coords[..., 0:1],
                ic_coords[..., 1:2],
                ic_coords[..., 2:3],
                ic_coords[..., 3:4],
                ic_values,
            ], training=False)

            # split outputs
            u_interior = u_all[:, :Nq, :]
            u_boundary = u_all[:, Nq:, :]

            # -------- first derivatives --------
            grads_all = tape.gradient(u_all, coords_all)

            u_x = grads_all[..., 0:1]
            u_y = grads_all[..., 1:2]
            u_z = grads_all[..., 2:3]
            u_t = grads_all[..., 3:4]

            # interior-only
            u_x_int = u_x[:, :Nq, :]
            u_y_int = u_y[:, :Nq, :]
            u_z_int = u_z[:, :Nq, :]
            u_t_int = u_t[:, :Nq, :]

            # -------- second derivatives --------
            u_xx = tape.gradient(u_x_int, coords_all)[..., 0:1][:, :Nq, :]
            u_yy = tape.gradient(u_y_int, coords_all)[..., 1:2][:, :Nq, :]
            u_zz = tape.gradient(u_z_int, coords_all)[..., 2:3][:, :Nq, :]

            # -------- boundary gradients --------
            if self.pde.bc_type == "neumann":
                u_bc_x = u_x[:, Nq:, :]
                u_bc_y = u_y[:, Nq:, :]
                u_bc_z = u_z[:, Nq:, :]
            else:
                u_bc_x = u_bc_y = u_bc_z = None

            
            ######  SUBSAMPLING OF IC FOR IC LOSS + IC REAL VALUES SUBSAMPLED KO RACUNAS MSE ######
            # another forward pass for intial conditions prediction [query coords (ic) x,y,z,t=0,    ic coords x,y,z,t=0,    ic values]
            N_ic = tf.shape(ic_coords)[1]
            # [0, 1, 2, 3, ..., 16*16] in shuffle permutates the indices to [182, 3201, 7, 1200, 55, ...] 
            # spatial_idx = tf.random.shuffle(tf.range(N_ic))[:N_IC_subsamples] # -> NOT GOOD, WE WANT SAME SUBSAMPLED POINTS FOR EVERY VAL EPOCH, SO WE CAN COMPARE LOSS ACROSS EPOCHS
            
            # Fixed random IC indices for reproducible validation. evo tole je bols
            spatial_idx = tf.random.experimental.stateless_shuffle(
                tf.range(N_ic),
                seed=seed + tf.constant([0, 3], dtype=tf.int32)
            )[:N_IC_subsamples]
            
            ic_coords_sub = tf.gather(ic_coords, spatial_idx, axis=1)
            ic_values_sub = tf.gather(ic_values, spatial_idx, axis=1) # za MSE racunanje 

            # another forward pass for intial conditions prediction because theyre not subsampled oziroma zdj bojo [query coords subsampled ic x,y,z,t=0,    ic coords x,y,z,t=0,    ic values]
            u_ic_pred = self.model([
                ic_coords_sub[..., 0:1], #x_ic
                ic_coords_sub[..., 1:2], #y_ic
                ic_coords_sub[..., 2:3], #z_ic
                ic_coords_sub[..., 3:4], #t_ic # TUKI ZDJ NI * 0 KER BI ZE MOGL BIT ANYWAY BAJE HOPEFULLY OH GOD
                ic_coords[..., 0:1],       # x_ic (full)
                ic_coords[..., 1:2],       # y_ic (full)
                ic_coords[..., 2:3],       # z_ic (full)
                ic_coords[..., 3:4],       # t_ic (full)
                ic_values                  # ic values (full)
            ], training=False)

            
            # tf.print("\n--- TRAIN STEP DEBUG ---")
            # tf.print("query_coords shape:", tf.shape(query_coords))
            # tf.print("coords all shape:", tf.shape(coords_all))
            # tf.print("u_all shape:", tf.shape(u_all))
            # tf.print("ic_coords shape:", tf.shape(ic_coords))
            # tf.print("bc_coords shape:", tf.shape(bc_coords))
            # tf.print("Number of sampled query points:", tf.shape(query_coords)[1])
            # tf.print("subsampled prediction shape:", tf.shape(u_ic_pred))
            # tf.print("subsampled MSE GT shape:", tf.shape(ic_values_sub))


            
            # u_ic_pred = self.model([
            #     ic_coords[..., 0:1],
            #     ic_coords[..., 1:2],
            #     ic_coords[..., 2:3],
            #     ic_coords[..., 0:1] * 0.0,   # t = 0
            #     ic_coords[..., 0:1],
            #     ic_coords[..., 1:2],
            #     ic_coords[..., 2:3],
            #     ic_coords[..., 0:1] * 0.0,
            #     ic_values
            # ], training=True)
            
           # Pri validaciji uporabimo navadn (ne causual weighing) PDE residual, saj želimo oceniti napako skozi vse časovne korake, ne pa dajati prednosti začetnim.
            # To ne vpliva na early stopping, saj primerjamo validacijske izgube med epohami, ne pa validacijske s trenirno.
            residual_metrics = self.pde.residual_diagnostics(
                u_t_int, u_xx, u_yy, u_zz, causal=False
            )
            loss_res = residual_metrics["loss_res"]

            # loss_ic = self.pde.ic_loss(
            #     u_interior[:, :ic_coords.shape[1], :],
            #     ic_values
            # )

            loss_ic = self.pde.ic_loss(u_ic_pred, ic_values_sub)


            loss_bc = self.pde.bc_loss(
                u_boundary, u_bc_x, u_bc_y, u_bc_z, bc_coords_sub
            )

            total_loss = (
                self.pde.weight_res * loss_res +
                self.pde.weight_ic  * loss_ic +
                self.pde.weight_bc  * loss_bc
            )

        del tape

        return {
            **residual_metrics,
            "loss": total_loss,
            "loss_res": loss_res,
            "loss_ic": loss_ic,
            "loss_bc": loss_bc,
        }
