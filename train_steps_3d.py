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


        # tf.print("\n--- TRAIN STEP DEBUG ---")
        # tf.print("query_coords shape:", tf.shape(query_coords))
        # tf.print("ic_coords shape:", tf.shape(ic_coords))
        # tf.print("bc_coords shape:", tf.shape(bc_coords))
        # tf.print("Number of sampled query points:", tf.shape(query_coords)[1])





        B  = tf.shape(query_coords)[0]
        Nq = tf.shape(query_coords)[1]
        Nb = tf.shape(bc_coords)[1]

        # tf.print("\n--- Train Step Diagnostics ---")
        # tf.print("Batch size (B):", B)
        # tf.print("Number of query points (Nq):", Nq)
        # tf.print("Number of boundary points (Nb):", Nb)

        coords_all = tf.concat([query_coords, bc_coords], axis=1)  # (B, Nq+Nb, 4)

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

            # boundary-only derivatives (only if Neumann BC)
            if self.pde.bc_type == "neumann":
                u_bc_x = u_x[:, Nq:, :]
                u_bc_y = u_y[:, Nq:, :]
                u_bc_z = u_z[:, Nq:, :]
            else:
                u_bc_x = u_bc_y = u_bc_z = None


            # another forward pass for intial conditions prediction [query coords (ic) x,y,z,t=0,    ic coords x,y,z,t=0,    ic values]
            u_ic_pred = self.model([
                ic_coords[..., 0:1],
                ic_coords[..., 1:2],
                ic_coords[..., 2:3],
                ic_coords[..., 0:1] * 0.0,   # t = 0
                ic_coords[..., 0:1],
                ic_coords[..., 1:2],
                ic_coords[..., 2:3],
                ic_coords[..., 0:1] * 0.0,
                ic_values
            ], training=True)

            # -------- physics/residual loss --------
            if self.pde.causal:
                loss_res = self.pde.causal_residual_loss(
                    u_t_int, u_xx, u_yy, u_zz
                )
            else:
                loss_res = self.pde.residual_loss(
                    u_t_int, u_xx, u_yy, u_zz, self.pde.D
                )

            # -------- initial condition loss --------
            # loss_ic = self.pde.ic_loss(
            #     u_interior[:, :ic_coords.shape[1], :], ic_values
            # )

            loss_ic = self.pde.ic_loss(u_ic_pred, ic_values)

            # -------- boundary condition loss --------
            loss_bc = self.pde.bc_loss(
                u_boundary, u_bc_x, u_bc_y, u_bc_z, bc_coords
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
                "loss": total_loss,
                "loss_res": loss_res,
                "loss_ic": loss_ic,
                "loss_bc": loss_bc,
            }




    @tf.function
    def val_step(self, batch):
        """
        Validation step for 3D PINTO diffusion.
        - No weight updates
        - Gradients only w.r.t coordinates
        """

        query_coords = batch["query_coords"]  # (B, Nq, 4)
        ic_coords    = batch["ic_coords"]     # (B, Nic, 4)
        ic_values    = batch["ic_values"]     # (B, Nic, 1)
        bc_coords    = batch["bc_coords"]     # (B, Nb, 4)

        B  = tf.shape(query_coords)[0]
        Nq = tf.shape(query_coords)[1]
        Nb = tf.shape(bc_coords)[1]

        # -------- CONCAT interior + boundary --------
        coords_all = tf.concat([query_coords, bc_coords], axis=1)  # (B, Nq+Nb, 4)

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

            # another forward pass for intial conditions prediction [query coords (ic) x,y,z,t=0,    ic coords x,y,z,t=0,    ic values]
            u_ic_pred = self.model([
                ic_coords[..., 0:1],
                ic_coords[..., 1:2],
                ic_coords[..., 2:3],
                ic_coords[..., 0:1] * 0.0,   # t = 0
                ic_coords[..., 0:1],
                ic_coords[..., 1:2],
                ic_coords[..., 2:3],
                ic_coords[..., 0:1] * 0.0,
                ic_values
            ], training=True)
            
            # -------- losses -------- 
            if self.pde.causal:
                loss_res = self.pde.causal_residual_loss(
                    u_t_int, u_xx, u_yy, u_zz
                )
            else:
                loss_res = self.pde.residual_loss(
                    u_t_int, u_xx, u_yy, u_zz, self.pde.D
                )

            # loss_ic = self.pde.ic_loss(
            #     u_interior[:, :ic_coords.shape[1], :],
            #     ic_values
            # )

            loss_ic = self.pde.ic_loss(u_ic_pred, ic_values)


            loss_bc = self.pde.bc_loss(
                u_boundary, u_bc_x, u_bc_y, u_bc_z, bc_coords
            )

            total_loss = (
                self.pde.weight_res * loss_res +
                self.pde.weight_ic  * loss_ic +
                self.pde.weight_bc  * loss_bc
            )

        del tape

        return {
            "loss": total_loss,
            "loss_res": loss_res,
            "loss_ic": loss_ic,
            "loss_bc": loss_bc,
        }
