
"""Numerical reference solver for 3D steady-state diffusion.

Solve:
    -D * laplacian(u) + delta_a * u = source

On the cube [0, 1]^3, with Robin boundary conditions:
    u + robin_beta * du/dn = 0

The source and solution arrays have shape (H, W, Z),
corresponding to the (y, x, z) axes.
"""

import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import MatrixRankWarning, spsolve


def build_1d_laplacian(grid_size, beta):
    """Create the 1D matrix approximating -d²u/dx².

    Uses central finite differences in the interior and
    Robin boundary conditions at both endpoints.
    """

    h = 1.0 / (grid_size - 1)

    # Interior point:
    # -u''(i) = (-u(i-1) + 2*u(i) - u(i+1)) / h²

    main_diagonal = np.full(grid_size, 2.0 / h**2)
    neighbor_diagonal = np.full(grid_size - 1, -1.0 / h**2)

    operator = sparse.diags(
        diagonals=[
            neighbor_diagonal,
            main_diagonal,
            neighbor_diagonal,
        ],
        offsets=[-1, 0, 1],
        format="lil",
    )

    # Robin BC: u + beta * du/dn = 0
    #
    # At a boundary, eliminate the imaginary outside
    # point ("ghost point") using the Robin condition:
    #
    # -u''(boundary) =
    #     (2/h² + 2/(beta*h)) * u(boundary)
    #     - (2/h²) * u(inside)

    boundary_center = 2.0 / h**2 + 2.0 / (beta * h)
    boundary_neighbor = -2.0 / h**2

    # Left endpoint
    operator[0, 0] = boundary_center
    operator[0, 1] = boundary_neighbor

    # Right endpoint
    operator[-1, -1] = boundary_center
    operator[-1, -2] = boundary_neighbor

    return operator.tocsr()


def build_3d_laplacian(shape, beta):
    """Create the 3D negative Laplacian from three 1D operators."""

    height, width, depth = shape

    # One negative second-derivative matrix per axis.
    lap_y = build_1d_laplacian(height, beta)
    lap_x = build_1d_laplacian(width, beta)
    lap_z = build_1d_laplacian(depth, beta)

    # Identity matrices leave the other axes unchanged.
    identity_y = sparse.eye(height, format="csr")
    identity_x = sparse.eye(width, format="csr")
    identity_z = sparse.eye(depth, format="csr")

    # Kronecker products extend a 1D operator to 3D.
    # Array ordering is (y, x, z), flattened in C order.

    derivative_y = sparse.kron(
        sparse.kron(lap_y, identity_x),
        identity_z,
    )

    derivative_x = sparse.kron(
        sparse.kron(identity_y, lap_x),
        identity_z,
    )

    derivative_z = sparse.kron(
        sparse.kron(identity_y, identity_x),
        lap_z,
    )

    # -laplacian(u) = -u_yy - u_xx - u_zz
    return (derivative_y + derivative_x + derivative_z).tocsr()


def numerical_steady_state_solver(source_volume, D, delta_a, robin_beta=None):
    """Compute the steady-state diffusion solution.

    Parameters
    ----------
    source_volume : ndarray, shape (H, W, Z)
        Known source values on the regular grid [0,1]^3.
    D : float
        Diffusion coefficient.
    delta_a : float
        Absorption coefficient.
    robin_beta : float or None
        Robin boundary coefficient; defaults to 2*D.

    Returns
    -------
    ndarray, shape (H, W, Z)
        Numerical steady-state solution, including boundaries.
    """

    # STEP 1: Validate inputs

    source = np.asarray(source_volume, dtype=np.float64)

    if source.ndim != 3 or any(n < 3 for n in source.shape):
        raise ValueError(
            "source_volume must be 3D with at least 3 points per axis."
        )

    if not np.isfinite(source).all():
        raise ValueError("Source contains invalid values.")

    D = float(D)
    delta_a = float(delta_a)
    beta = 2.0 * D if robin_beta is None else float(robin_beta)

    for name, value in (
        ("D", D),
        ("delta_a", delta_a),
        ("robin_beta", beta),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")

    # STEP 2: Build the discrete negative Laplacian

    negative_laplacian = build_3d_laplacian(source.shape, beta)

    # STEP 3: Add diffusion and absorption
    #
    # PDE: -D * laplacian(u) + delta_a * u = source
    #
    # Matrix form:
    # (D * L + delta_a * I) * u = source

    number_of_points = source.size

    identity = sparse.eye(number_of_points, format="csr")

    system_matrix = (
        D * negative_laplacian + delta_a * identity
    ).tocsc()

    # STEP 4: Convert source volume into a vector

    source_vector = source.reshape(-1)

    # STEP 5: Solve the linear system A*u = S

    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        solution_vector = spsolve(system_matrix, source_vector)

    if not np.isfinite(solution_vector).all():
        raise RuntimeError("Numerical solver produced invalid values.")

    # STEP 6: Convert the result back into a 3D volume

    solution_volume = solution_vector.reshape(source.shape)

    return solution_volume
