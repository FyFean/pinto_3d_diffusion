"""Deterministic spatial sampling for volume validation."""
import numpy as np


def make_validation_spatial_indices(image_shape, points_per_axis=2):
    """Generate fixed, evenly distributed flattened validation indices.

    Divide a volume into a regular grid of cells and select one voxel near
    each cell center. No random sampling is used.

    Args:
        image_shape: (H, W, Z) dimensions of the spatial volume.
        points_per_axis: Number of points per axis. Total points = this ** 3.

    Returns:
        A one-dimensional int32 NumPy array in C-order spatial flattening.

    Example:
        For (32, 32, 32) and points_per_axis=2, each axis uses [8, 23],
        producing 8 points: (8, 8, 8), (8, 8, 23), ..., (23, 23, 23).
    """
    if len(image_shape) != 3 or any(size < 3 for size in image_shape):
        raise ValueError("image_shape must contain three dimensions of at least 3")

    if not isinstance(points_per_axis, (int, np.integer)) or not (
        1 <= points_per_axis <= min(image_shape) - 2
    ):
        raise ValueError("Invalid points_per_axis for the given volume size")

    # Select positions near the center of each cell along each array axis.
    axes = []
    for size in image_shape:
        cell_centers = (
            (np.arange(points_per_axis) + 0.5)
            * (size - 1)
            / points_per_axis
        )

        # Round to voxel indices and exclude boundary voxels.
        positions = np.clip(
            np.rint(cell_centers),
            1,
            size - 2,
        ).astype(np.int32)
        axes.append(positions)

    # Form every combination of the selected array-axis positions.
    grid = np.meshgrid(*axes, indexing="ij")

    # C-order flattening: index = h * W * Z + w * Z + z.
    flat_indices = np.ravel_multi_index(
        tuple(axis.ravel() for axis in grid),
        dims=image_shape,
    )
    return flat_indices.astype(np.int32)
