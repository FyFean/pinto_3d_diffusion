###### NUMERICAL DIFFUSION SOLVER (FOR BASELINE COMPARISON) #########
from scipy.ndimage import laplace

def diffuse_step(u, dt, D=0.1, bc_mode="nearest", cval=0.0):
    """
    One explicit diffusion step:
        u_{t+dt} = u_t + dt * D * Laplacian(u)
    """
    lap = laplace(u, mode=bc_mode, cval=cval)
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
    Solve diffusion equation du/dt = D ∇²u
    using small substeps and return frames at requested times.
    """

    times = np.asarray(times, dtype=float)
    u = ic_img.astype(np.float32).copy()

    frames = []
    t_curr = 0.0
    save_idx = 0
    t_next = times[0]

    while t_curr < times[-1] - 1e-12:
        u = diffuse_step(u, dt_sub, D=D, bc_mode=bc_mode, cval=cval)
        t_curr += dt_sub

        if t_curr + 1e-12 >= t_next:
            frames.append(u.copy())
            save_idx += 1
            if save_idx < len(times):
                t_next = times[save_idx]
            else:
                break

    return np.stack(frames, axis=0)  # (T, H, W)


