
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from scipy.ndimage import laplace


###### NUMERICAL DIFFUSION SOLVER (FOR BASELINE COMPARISON) ######

def diffuse_step(u, dt, D=0.1, bc_mode="nearest", cval=0.0):
    """
    One explicit diffusion step:
        u(t + dt) = u(t) + dt * D * Laplacian(u)

    Assumes a uniform 3D grid on [0, 1]^3.
    """

    # Grid spacing: 32 points on [0, 1] -> dx = 1/31.
    dx = 1.0 / (u.shape[0] - 1)

    # SciPy assumes unit spacing, tako da morees deliti z dx^2.
    lap = laplace(u, mode=bc_mode, cval=cval) / dx**2

    return u + dt * D * lap


def numerical_diffusion_solver(
    ic_img,
    times,
    dt_sub,
    D=0.1,
    bc_mode="nearest",
    cval=0.0,
):
    """
    Solve du/dt = D * Laplacian(u) using explicit Euler steps.
    Return the solution at the requested times.
    """

    times = np.asarray(times, dtype=float)
    u = ic_img.astype(np.float32).copy()

    # Explicit Euler stability condition for 3D diffusion hell the fuck yes:
    # dt <= dx^2 / (6 * D), torej D <= dx^2 / (6 * dt).
    dx = 1.0 / (u.shape[0] - 1)
    D_max = dx**2 / (6 * dt_sub)

    if D > D_max:
        raise ValueError(
            f"Unstable diffusion parameters: D={D} > D_max={D_max:.6f}. "
            f"Decrease D or dt_sub."
        )

    frames = []
    t_curr = 0.0

    for t_target in times:
        while t_curr < t_target - 1e-12:
            dt = min(dt_sub, t_target - t_curr)

            u = diffuse_step(
                u, dt, D=D, bc_mode=bc_mode, cval=cval
            )
            t_curr += dt

        frames.append(u.copy())

    return np.stack(frames, axis=0)  # (T, H, W, Z)
