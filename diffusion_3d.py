import tensorflow as tf

import numpy as np

class DiffusionPDE:
    """
    3D diffusion equation:
        ∂u/∂t = D (u_xx + u_yy + u_zz)

    Physics-informed losses:
        - PDE residual loss
        - initial condition loss
        - boundary condition loss (Dirichlet / Neumann)
        - optional causal weighting
    """

    def __init__(
        self,
        D=0.1,
        weight_res=1.0,
        weight_ic=1.0,
        weight_bc=0.1,
        bc_eps=1e-6,
        bc_type="dirichlet",
        dirichlet_value=0.0,
        Nt=10,
        causal=False,
        causal_eps=40.0,
        image_shape=(32, 32, 32), # 3d shape
    ):
        self.D = D
        self.weight_res = weight_res
        self.weight_ic  = weight_ic
        self.weight_bc  = weight_bc

        self.bc_eps = bc_eps
        self.bc_type = bc_type.lower()
        self.dirichlet_value = float(dirichlet_value)

        self.causal = causal
        self.Nt = Nt
        self.causal_eps = causal_eps

        self.H, self.W, self.Z = image_shape  # spatial grid



    # -------------------------------------------------
    # Standard residual loss
    # -------------------------------------------------
    @staticmethod
    def residual_loss(u_t, u_xx, u_yy, u_zz, D):
        """
        Mean-squared PDE residual over interior points.
        """
        return tf.reduce_mean(
            tf.square(u_t - D * (u_xx + u_yy + u_zz))
        )

    # -------------------------------------------------
    # Causal residual loss
    # -------------------------------------------------
    def causal_residual_loss(self, u_t, u_xx, u_yy, u_zz):
        """Scalar causal loss; use residual_diagnostics for runtime metrics."""
        return self.residual_diagnostics(
            u_t, u_xx, u_yy, u_zz, causal=True
        )["loss_res"]

    def residual_diagnostics(self, u_t, u_xx, u_yy, u_zz, causal=None):
        """
        Causal-weighted residual loss. Weight for timestep i = exp(−ε · (sum of residuals at all timesteps before i))

        Assumes Nt time blocks with equal numbers of sampled spatial points.
        Returns tensors explicitly so diagnostics work inside tf.function.

        u_t, u_xx, u_yy, u_zz: (B, N_total, 1)
        """

        residual = u_t - self.D * (u_xx + u_yy + u_zz) 
        residual_sq = tf.square(residual)

        B = tf.shape(residual_sq)[0]
        N_total = tf.shape(residual_sq)[1]
        Nxyz = N_total // self.Nt
        

        # (B, Nt, Nxyz)
        residual_sq = tf.reshape(residual_sq, [B, self.Nt, Nxyz]) # ker mamo prej (B, N_total, 1) shape, zdaj reshapamo v (B, N_time_steps, N_spatial_points)

        
        # tf.print("\n--- Causal Residual Diagnostics ---")
        # tf.print("Spatial points per time step (Nxyz):", Nxyz)
        # tf.print("Total interior points (N_total):", N_total)
        # tf.print("Batch size (B):", B)
        # tf.print("Total residual evaluation points:", B * N_total)
        # tf.print("Residual shape after reshape!!!!!!!", tf.shape(residual_sq))

       

        # mean over spatial points (axis=2) gives (B, Nt), u get average squared residual per time step
        res_per_t = tf.reduce_mean(residual_sq, axis=2)  # (B, Nt)

        # causal weighting, izracunaj cumsum of squared residuals up to each time step (brez current one) 
        cumsum = tf.cumsum(res_per_t, axis=1, exclusive=True)
        #if earlier time steps already have large error, then later time steps get smaller weight (casual weighing)
        # weights = tf.exp(-self.causal_eps * cumsum) #tukaj lahko TF optimizira tudi casual weights ne dejasnke predikcije, kar je pa narobe torej moremo dati stop_gradient na casual weights
        if causal is None:
            causal = self.causal
        weights = (
            tf.stop_gradient(tf.exp(-self.causal_eps * cumsum))
            if causal else tf.ones_like(res_per_t)
        )
        return {
            "loss_res": tf.reduce_mean(weights * res_per_t),
            "loss_res_unweighted": tf.stop_gradient(tf.reduce_mean(res_per_t)),
            "res_per_t": tf.stop_gradient(res_per_t),
            "causal_weights": weights,
        }


    
    @staticmethod
    def ic_loss(u_pred_ic, u_ic_true):
        # tf.print("\n--- IC Loss Diagnostics ---")
        # tf.print("u_pred_ic shape:", tf.shape(u_pred_ic))
        # tf.print("u_ic_true shape:", tf.shape(u_ic_true))
        # num_points = tf.size(u_pred_ic)
        # tf.print("Number of IC points used:", num_points)

        return tf.reduce_mean(tf.square(u_pred_ic - u_ic_true))



    def bc_loss(self, u_bc, u_bc_x, u_bc_y, u_bc_z, bc_coords):
        """
        Boundary condition loss for 3D diffusion.

        Parameters
        ----------
        u_bc   : (B, Nb, 1) predicted values at boundary
        u_bc_x : (B, Nb, 1) du/dx at boundary (None if Dirichlet)
        u_bc_y : (B, Nb, 1) du/dy at boundary (None if Dirichlet)
        u_bc_z : (B, Nb, 1) du/dz at boundary (None if Dirichlet)
        bc_coords : (B, Nb, 4) boundary coordinates (x, y, z, t) shape je [1 296 4]  if u print with tf.print("*** bc_loss: bc_coords shape:", tf.shape(bc_coords))
        """

        x = bc_coords[..., 0]
        y = bc_coords[..., 1]
        z = bc_coords[..., 2]

        # --- Face masks ---
        left   = tf.abs(x - 0.0) < self.bc_eps
        right  = tf.abs(x - 1.0) < self.bc_eps
        front  = tf.abs(y - 0.0) < self.bc_eps
        back   = tf.abs(y - 1.0) < self.bc_eps
        bottom = tf.abs(z - 0.0) < self.bc_eps
        top    = tf.abs(z - 1.0) < self.bc_eps

        # Expand to (B, Nb, 1)
        left   = tf.expand_dims(left,   -1)
        right  = tf.expand_dims(right,  -1)
        front  = tf.expand_dims(front,  -1)
        back   = tf.expand_dims(back,   -1)
        bottom = tf.expand_dims(bottom, -1)
        top    = tf.expand_dims(top,    -1)

        boundary_mask = (
            left | right | front | back | bottom | top
        )  # (B, Nb, 1)


        
         # -----------------------
        # PRINT DIAGNOSTICS
        # -----------------------
        # B  = tf.shape(bc_coords)[0]
        # Nb = tf.shape(bc_coords)[1]
        # tf.print("\n--- BC Loss Diagnostics ---")
        # tf.print("Batch size (B):", B)
        # tf.print("Total boundary candidates (Nb):", Nb)
        # # Count how many actually satisfy mask
        # num_bc_used = tf.reduce_sum(tf.cast(boundary_mask, tf.int32))
        # tf.print("Boundary points used after masking:", num_bc_used)
        # tf.print("Total BC evaluation points:", B * Nb)
        # tf.print("-----------------------------------\n")

        

        # -----------------------
        # Dirichlet BC
        # -----------------------
        if self.bc_type == "dirichlet":
            u_b = tf.boolean_mask(u_bc, boundary_mask)
            target = tf.cast(self.dirichlet_value, u_b.dtype)
            return tf.reduce_mean(tf.square(u_b - target))

        # -----------------------
        # Neumann BC (zero flux)
        # -----------------------
        

        # Za vsako prostorsko smer določimo masko točk, ki ležijo
        # na eni od obeh pripadajočih sten kocke.
        # Primer: mask_x vsebuje točke na stenah x=0 in x=1.
        mask_x = left | right
        mask_y = front | back
        mask_z = bottom | top

        # Na vsaki steni želimo, da je odvod v smeri normale enak 0.
        # Na stenah x=0 in x=1 zato preverjamo du/dx = 0,
        # na stenah y=0 in y=1 preverjamo du/dy = 0,
        # na stenah z=0 in z=1 pa du/dz = 0.
        #
        # Za vsako smer izberemo ustrezne odvode in jih kvadriramo.
        # Tako kaznujemo odstopanja od ničelnega normalnega odvoda.
        loss_x = tf.reduce_sum(
            tf.square(tf.boolean_mask(u_bc_x, mask_x))
        )
        loss_y = tf.reduce_sum(
            tf.square(tf.boolean_mask(u_bc_y, mask_y))
        )
        loss_z = tf.reduce_sum(
            tf.square(tf.boolean_mask(u_bc_z, mask_z))
        )

        # Zakaj računamo izgube za posamezne smeri ločeno?
        #
        # Točka na presečišču dveh sten (npr. x=0, y=0)
        # mora izpolnjevati OBA pogoja:
        #   du/dx = 0 in du/dy = 0.
        #
        # Če bi odvoda najprej sešteli in nato kvadrirali,
        # bi se lahko med seboj izničila, čeprav nobeden ni 0.
        #
        # Z ločenim kvadriranjem se temu izognemo.
        # Točke na robovih prispevajo dva pogoja,
        # točke v vogalih kocke pa tri.

        # Preštejemo vse preverjene pogoje.
        # Točka na eni steni prispeva 1,
        # točka na presečišču dveh sten 2,
        # točka v vogalu pa 3.
        count = (
            tf.reduce_sum(tf.cast(mask_x, tf.float32)) +
            tf.reduce_sum(tf.cast(mask_y, tf.float32)) +
            tf.reduce_sum(tf.cast(mask_z, tf.float32))
        )

        # Skupna BC izguba je povprečje kvadratov vseh
        # preverjenih normalnih odvodov.
        #
        # tf.maximum prepreči deljenje z 0, če v izbranem
        # vzorcu slučajno ne bi bilo nobene robne točke.
        return (loss_x + loss_y + loss_z) / tf.maximum(count, 1.0)



        #### prejsna implementacija
        # nx = -1.0 * tf.cast(left, tf.float32) + 1.0 * tf.cast(right, tf.float32)
        # ny = -1.0 * tf.cast(front, tf.float32) + 1.0 * tf.cast(back,  tf.float32)
        # nz = -1.0 * tf.cast(bottom, tf.float32) + 1.0 * tf.cast(top,   tf.float32)

        # # normal derivative du/dn
        # normal_flux = (
        #     u_bc_x * nx +
        #     u_bc_y * ny +
        #     u_bc_z * nz
        # )  # (B, Nb, 1)

        # flux_b = tf.boolean_mask(normal_flux, boundary_mask)
        # return tf.reduce_mean(tf.square(flux_b))






    

    
    
