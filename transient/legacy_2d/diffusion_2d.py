
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import tensorflow as tf

class DiffusionPDE:
    """
    2D diffusion equation:
        ∂u/∂t = D (u_xx + u_yy)
    with physics-informed losses:
        - PDE residual loss
        - initial condition loss
        - boundary condition loss (Dirichlet / Neumann)
        - optional mass conservation loss
    """
    def __init__(
        self,
        D=0.1,
        weight_res=1.0,
        weight_ic=1.0,
        weight_bc=0.1,
        # weight_mass=10.0,
        bc_eps=1e-6,
        bc_type="dirichlet",   # "neumann" or "dirichlet"
        dirichlet_value=0.0,
        Nt=10,          # number of time steps per trajectory
        causal=False,
        causal_eps=40.0,
        image_shape=(32, 32),
    ):
        self.D = D
        self.weight_res = weight_res
        self.weight_ic  = weight_ic
        self.weight_bc  = weight_bc
        # self.weight_mass = weight_mass
        self.bc_eps = bc_eps
        self.bc_type = bc_type.lower()
        self.dirichlet_value = float(dirichlet_value)
        self.causal = causal          # enable / disable causal residual
        self.Nt = Nt                  # number of time slices
        self.causal_eps = causal_eps  # epsilon parameter for weights
        self.H, self.W = image_shape


    @staticmethod
    def residual_loss(u_t, u_xx, u_yy, D):
        """Standard residual: mean squared PDE residual over all interior points."""
        return tf.reduce_mean(tf.square(u_t - D * (u_xx + u_yy)))
    
    def causal_residual_loss(self, u_t, u_xx, u_yy):
        """ 
        Causal-weighted residual loss. Used to weight the residual loss more heavily at earlier times.
        Assumes interior points are ordered as Nt blocks in time, each of size Nxy:
            N_total = Nt * Nxy
        u_t, u_xx, u_yy: (B, N_total, 1) for interior points.
        """

        residual = u_t - self.D * (u_xx + u_yy)  # (B, N_total, 1)
        residual_sq = tf.square(residual)

        B = tf.shape(residual_sq)[0]
        N_total = tf.shape(residual_sq)[1]
        Nxy = N_total // self.Nt
                
        tf.print("\n--- Causal Residual Diagnostics ---")
        tf.print("Spatial points per time step (Nxy):", Nxy)
        tf.print("Total interior points (N_total):", N_total)
        tf.print("Batch size (B):", B)
        tf.print("Total residual evaluation points:", B * N_total)
        


        # reshape to (B, Nt, Nxy)
        residual_sq = tf.reshape(residual_sq, [B, self.Nt, Nxy])

        # mean over space → (B, Nt)
        res_per_t = tf.reduce_mean(residual_sq, axis=2)

        # cumulative sum over time dimension
        cumsum = tf.cumsum(res_per_t, axis=1, exclusive=True)

        # causal weights
        weights = tf.exp(-self.causal_eps * cumsum)

        # final weighted loss: average over batch and time
        return tf.reduce_mean(weights * res_per_t)


    
    @staticmethod
    def ic_loss(u_pred_ic, u_ic_true):

        tf.print("\n--- IC Loss Diagnostics ---")
        tf.print("u_pred_ic shape:", tf.shape(u_pred_ic))
        tf.print("u_ic_true shape:", tf.shape(u_ic_true))
        num_points = tf.size(u_pred_ic)
        tf.print("Number of IC points used:", num_points)



        return tf.reduce_mean(tf.square(u_pred_ic - u_ic_true))

    def bc_loss(self, u_bc, u_bc_x, u_bc_y, bc_coords):
        """
        u_bc      : (B, Nb, 1) predicted boundary values
        u_bc_x    : (B, Nb, 1) du/dx on boundary (None if Dirichlet)
        u_bc_y    : (B, Nb, 1) du/dy on boundary (None if Dirichlet)
        bc_coords : (B, Nb, 3) boundary points (x, y, t)
        """

        x = bc_coords[..., 0]
        y = bc_coords[..., 1]

        left   = tf.abs(x - 0.0) < self.bc_eps
        right  = tf.abs(x - 1.0) < self.bc_eps
        bottom = tf.abs(y - 0.0) < self.bc_eps
        top    = tf.abs(y - 1.0) < self.bc_eps

        # Expand masks to (B, Nb, 1) so broadcasting works
        left   = tf.expand_dims(left,   -1)
        right  = tf.expand_dims(right,  -1)
        bottom = tf.expand_dims(bottom, -1)
        top    = tf.expand_dims(top,    -1)

        boundary_mask = left | right | bottom | top  # (B, Nb, 1)


        # -----------------------
        # PRINT DIAGNOSTICS
        # -----------------------
        B  = tf.shape(bc_coords)[0]
        Nb = tf.shape(bc_coords)[1]
        tf.print("\n--- BC Loss Diagnostics ---")
        tf.print("Batch size (B):", B)
        tf.print("Total boundary candidates (Nb):", Nb)
        # Count how many actually satisfy mask
        num_bc_used = tf.reduce_sum(tf.cast(boundary_mask, tf.int32))
        tf.print("Boundary points used after masking:", num_bc_used)
        tf.print("Total BC evaluation points:", B * Nb)
        tf.print("-----------------------------------\n")


        # --- DIRICHLET ---
        if self.bc_type == "dirichlet":
            u_b = tf.boolean_mask(u_bc, boundary_mask)
            target = tf.cast(self.dirichlet_value, u_b.dtype)
            return tf.reduce_mean(tf.square(u_b - target))

        # --- NEUMANN (zero-flux) ---
        nx = -1.0 * tf.cast(left, tf.float32) + 1.0 * tf.cast(right, tf.float32)
        ny = -1.0 * tf.cast(bottom, tf.float32) + 1.0 * tf.cast(top,   tf.float32)

        normal_flux = u_bc_x * nx + u_bc_y * ny  # (B, Nb, 1)

        flux_b = tf.boolean_mask(normal_flux, boundary_mask)
        return tf.reduce_mean(tf.square(flux_b))






    

    
    