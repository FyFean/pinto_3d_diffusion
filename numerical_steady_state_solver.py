"""Independent finite-difference reference for steady-state diffusion on [0,1]^3."""

import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import MatrixRankWarning, spsolve


def _negative_second_derivative(number_of_points, robin_beta):
    """Build the 1D -d²/dx² matrix, including Robin escape at both endpoints."""
    spacing = 1.0 / (number_of_points - 1)
    operator = sparse.diags(
        [-np.ones(number_of_points - 1),
         2 * np.ones(number_of_points),
         -np.ones(number_of_points - 1)],
        offsets=[-1, 0, 1], format="lil",
    ) / spacing**2

    # Interior: -u'' ~ (2*u_i - u_(i-1) - u_(i+1)) / h².
    # Boundary: eliminate an outside (ghost) sample using u + beta*du/dn=0.
    # At the left endpoint the outward normal points LEFT, so du/dn=-du/dx.
    # Both endpoints give -u'' ~ 2*(u_boundary-u_inside)/h²
    #                              + 2*u_boundary/(beta*h).
    # Equivalently, these are half-width boundary control volumes with an
    # escaping flux D*u/beta. Each meeting face contributes at edges/corners.
    boundary_diagonal = 2 / spacing**2 + 2 / (robin_beta * spacing)
    operator[0, 0] = boundary_diagonal
    operator[0, 1] = -2 / spacing**2
    operator[-1, -1] = boundary_diagonal
    operator[-1, -2] = -2 / spacing**2
    return operator.tocsr()


def numerical_steady_state_solver(source_volume, D, delta_a, robin_beta=None):
    """Solve -D*lap(u) + delta_a*u = S with u + beta*du/dn = 0.

    Parameters
    ----------
    source_volume : array, shape (H, W, Z)
        Source strengths on an endpoint-inclusive regular grid on [0,1]^3.
        Matches the dataset's volume ordering: axis 0=y, axis 1=x, axis 2=z.
        Non-cubic grids are supported; each axis has its own spacing.
    D, delta_a : positive float
        Fixed diffusion and absorption coefficients, in the same coordinate
        convention as the neural PDE. D means diffusion, not grid depth.
    robin_beta : positive float, optional
        Same escape coefficient as SteadyStateDiffusionPDE; defaults to 2*D.
        Pass the recorded training coefficient explicitly when comparing models.

    Returns
    -------
    ndarray, shape (H, W, Z), float64
        Solution including boundary nodes. No time stepping or IC is involved.

    Boundary rows use the PDE with Robin ghost samples eliminated; boundary
    source samples participate in these rows. This converges to the continuous
    Robin problem, rather than imposing u=0 or reflecting boundaries.
    """
    source = np.asarray(source_volume, dtype=np.float64)
    if source.ndim != 3 or any(size < 3 for size in source.shape):
        raise ValueError("source_volume must have shape (H, W, Z), each dimension >= 3.")
    if not np.isfinite(source).all():
        raise ValueError("source_volume must contain only finite values.")
    D, delta_a = float(D), float(delta_a)
    beta = 2 * D if robin_beta is None else float(robin_beta)
    for name, value in (("D", D), ("delta_a", delta_a), ("robin_beta", beta)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")

    # Kronecker products apply each 1D operator along its corresponding axis.
    # C-order flattening agrees with source_volume.reshape(-1) in the dataset.
    H, W, Z = source.shape
    identity_y, identity_x, identity_z = [sparse.eye(n, format="csr") for n in source.shape]
    operator_y, operator_x, operator_z = [
        _negative_second_derivative(n, beta) for n in source.shape
    ]
    negative_laplacian = (
        sparse.kron(sparse.kron(operator_y, identity_x), identity_z)
        + sparse.kron(sparse.kron(identity_y, operator_x), identity_z)
        + sparse.kron(sparse.kron(identity_y, identity_x), operator_z)
    )
    matrix = (D * negative_laplacian + delta_a * sparse.eye(H * W * Z)).tocsc()

    # Solve all grid values together: A*u=S. Sparse storage avoids a dense N²
    # matrix, although direct factorization can still be costly on large grids.
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        solution = spsolve(matrix, source.reshape(-1))
    if not np.isfinite(solution).all():
        raise RuntimeError("The steady-state solve produced non-finite values.")
    return solution.reshape(source.shape)
