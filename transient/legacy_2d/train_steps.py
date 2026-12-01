
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import tensorflow as tf
from transient.legacy_2d.diffusion_2d import DiffusionPDE

class PINTOTrainer:
    def __init__(self, model, optimizer, pde: DiffusionPDE):
        self.model = model
        self.optimizer = optimizer
        self.pde = pde

    @tf.function
    def train_step(self, batch):
        '''
        batch = {
            "query_coords": (B, Nq, 3),  # interior domain
            "ic_coords": (B, Nic, 3),
            "ic_values": (B, Nic, 1),
            "bc_coords": (B, Nb, 3),     # boundary domain
        }
        '''

        query_coords = batch["query_coords"]   # (B, Nq, 3)
        ic_coords    = batch["ic_coords"]      # (B, Nic, 3)
        ic_values    = batch["ic_values"]      # (B, Nic, 1)
        bc_coords    = batch["bc_coords"]      # (B, Nb, 3)

        B = tf.shape(query_coords)[0]
        Nq = tf.shape(query_coords)[1]
        Nb = tf.shape(bc_coords)[1]

        # -------- CONCAT ALL COORDS boundary and interior to make one forward pass --------
        coords_all = tf.concat([query_coords, bc_coords], axis=1)  # (B, Nq+Nb, 3)

        with tf.GradientTape(persistent=True) as tape:
            tape.watch(coords_all)

            # ONE forward pass for both interior + boundary
            u_all = self.model([
                coords_all[..., 0:1],
                coords_all[..., 1:2],
                coords_all[..., 2:3],
                ic_coords[..., 0:1],
                ic_coords[..., 1:2],
                ic_coords[..., 2:3],
                ic_values,
            ], training=True)  # (B, Nq+Nb, 1)

            # split into interior + boundary
            u_interior = u_all[:, :Nq, :]
            u_boundary = u_all[:, Nq:, :]

            # ---- first deriv: all points ----
            grads_all = tape.gradient(u_all, coords_all)
            u_x = grads_all[..., 0:1]
            u_y = grads_all[..., 1:2]
            u_t = grads_all[..., 2:3]

            # restrict to interior
            u_x_int = u_x[:, :Nq, :]
            u_y_int = u_y[:, :Nq, :]
            u_t_int = u_t[:, :Nq, :]

            # ---- second deriv: only interior u interior wrt all the coords, then extract the appropriate partial derivative i.e. du_x/dx = u_xx derivative (we dont need u_xy, u_xt) and only interior pts ----
            u_xx = tape.gradient(u_x_int, coords_all)[..., 0:1][:, :Nq, :]
            u_yy = tape.gradient(u_y_int, coords_all)[..., 1:2][:, :Nq, :]

            # boundary-only derivatives (only if Neumann BC)
            if self.pde.bc_type == "neumann":
                u_bc_x = u_x[:, Nq:, :]
                u_bc_y = u_y[:, Nq:, :]
            else:
                u_bc_x, u_bc_y = None, None

           
            # -------- physics/residual loss --------
            if self.pde.causal:
                loss_res = self.pde.causal_residual_loss(u_t_int, u_xx, u_yy)
            else:
                loss_res = self.pde.residual_loss(u_t_int, u_xx, u_yy, self.pde.D)

            # -------- initial condition loss --------
            loss_ic   = self.pde.ic_loss(u_interior[:, :ic_coords.shape[1], :], ic_values) # the first Nic of u_interior coords correspond to t=0 IC grid.
            
            # -------- boundary condition loss --------
            loss_bc   = self.pde.bc_loss(u_boundary, u_bc_x, u_bc_y, bc_coords)

            total_loss = (
                self.pde.weight_res  * loss_res  +
                self.pde.weight_ic   * loss_ic   +
                self.pde.weight_bc   * loss_bc
            )

            # -------- BACKWARD PASS --------
            grads = tape.gradient(total_loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
            del tape

            return {
                "loss": total_loss,
                "loss_res": loss_res,
                "loss_ic": loss_ic,
                "loss_bc": loss_bc
            }
        


        
    @tf.function
    def val_step(self, batch):
        """
        Same as train_step, but:
        - NO weight updates
        - NO gradient of total_loss w.r.t model weights
        - ONLY compute derivatives w.r.t coordinates for PDE residual
        """

        query_coords = batch["query_coords"]   # (B, Nq, 3)
        ic_coords    = batch["ic_coords"]      # (B, Nic, 3)
        ic_values    = batch["ic_values"]      # (B, Nic, 1)
        bc_coords    = batch["bc_coords"]      # (B, Nb, 3)

        B = tf.shape(query_coords)[0]
        Nq = tf.shape(query_coords)[1]
        Nb = tf.shape(bc_coords)[1]

        # -------- CONCAT interior + boundary --------
        coords_all = tf.concat([query_coords, bc_coords], axis=1)  # (B, Nq+Nb, 3)

        # We still need gradients wrt coords for PDE residual, so use a gradient tape
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(coords_all)

            # -------- ONE forward pass --------
            u_all = self.model([
                coords_all[..., 0:1],
                coords_all[..., 1:2],
                coords_all[..., 2:3],
                ic_coords[..., 0:1],
                ic_coords[..., 1:2],
                ic_coords[..., 2:3],
                ic_values,
            ], training=False)   # 🔥 IMPORTANT: training=False

            # split outputs
            u_interior = u_all[:, :Nq, :]
            u_boundary = u_all[:, Nq:, :]

            # -------- derivatives wrt (x,y,t) --------
            grads_all = tape.gradient(u_all, coords_all)
            u_x = grads_all[..., 0:1]
            u_y = grads_all[..., 1:2]
            u_t = grads_all[..., 2:3]

            # interior-only
            u_x_int = u_x[:, :Nq, :]
            u_y_int = u_y[:, :Nq, :]
            u_t_int = u_t[:, :Nq, :]

            # second derivatives for PDE residual
            u_xx = tape.gradient(u_x_int, coords_all)[..., 0:1][:, :Nq, :]
            u_yy = tape.gradient(u_y_int, coords_all)[..., 1:2][:, :Nq, :]

            # neumann gradient terms (boundary only)
            if self.pde.bc_type == "neumann":
                u_bc_x = u_x[:, Nq:, :]
                u_bc_y = u_y[:, Nq:, :]
            else:
                u_bc_x, u_bc_y = None, None

            # -------- physics losses --------
            if self.pde.causal:
                loss_res = self.pde.causal_residual_loss(u_t_int, u_xx, u_yy)
            else:
                loss_res = self.pde.residual_loss(u_t_int, u_xx, u_yy, self.pde.D)

            loss_ic = self.pde.ic_loss(u_interior[:, :ic_coords.shape[1], :], ic_values) # the first Nic of u_interior coords correspond to t=0 IC grid.
            loss_bc = self.pde.bc_loss(u_boundary, u_bc_x, u_bc_y, bc_coords)

            total_loss = (
                self.pde.weight_res * loss_res +
                self.pde.weight_ic  * loss_ic  +
                self.pde.weight_bc  * loss_bc
            )

        # We do NOT apply gradients here.
        del tape

        return {
            "loss": total_loss,
            "loss_res": loss_res,
            "loss_ic": loss_ic,
            "loss_bc": loss_bc,
        }

