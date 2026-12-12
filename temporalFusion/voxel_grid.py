import numpy as np
from alignment import transform_points
from functools import lru_cache

# SurroundOcc grid parameters
VOXEL_SIZE = 0.5
GRID_MIN = np.array([-50.0, -50.0, -5.0])
GRID_MAX = np.array([50.0, 50.0, 3.0])
GRID_SHAPE = (200, 200, 16)
EMPTY_LABEL = 0
NUM_CLASSES = 17

# Convert coordinates to voxel indices
def coordinates_to_indices(points):
    indices = np.floor((points - GRID_MIN) / VOXEL_SIZE)
    return indices.astype(int)

# Convert voxel indices to their center coordinates
def indices_to_coordinates(indices):
    return (indices + 0.5) * VOXEL_SIZE + GRID_MIN

# Check if voxels are within the grid boundaries
def valid_voxels(indices):
    return np.all((indices >= 0) & (indices < GRID_SHAPE), axis=1)

# Convert sparse SurroundOcc predictions into a dense grid
# Adapted from gt_to_voxel() in SurroundOCC
def prediction_to_grid(prediction):
    grid = np.zeros(GRID_SHAPE, dtype=np.uint8)
    points = prediction[:, :3]
    labels = prediction[:, 3].astype(int)

    indices = coordinates_to_indices(points)
    valid = valid_voxels(indices)
    indices = indices[valid]
    labels = labels[valid]

    if np.any((labels < 0) | (labels >= NUM_CLASSES)):
        raise ValueError("Invalid semantic labels")

    grid[tuple(indices.T)] = labels
    return grid

# Convert dense grid back to SurroundOcc's prediction format
def grid_to_prediction(grid):
    indices = np.argwhere(grid != EMPTY_LABEL)
    labels = grid[tuple(indices.T)]
    points = indices_to_coordinates(indices)
    return np.column_stack((points, labels))


# Calculate and cache the center coordinates of all voxels
@lru_cache(maxsize=1)
def get_voxel_centers():
    return indices_to_coordinates(np.indices(GRID_SHAPE).reshape(3, -1).T)

# Calculate previous grid indices using explicit voxel coordinates
def get_warp_indices_original(T_prev_to_curr):
    curr_points = get_voxel_centers()
    T_curr_to_prev = np.linalg.inv(T_prev_to_curr)
    R = T_curr_to_prev[:3, :3]
    t = T_curr_to_prev[:3, 3]

    prev_points = np.einsum("ij,nj->ni", R, curr_points) + t
    prev_indices = coordinates_to_indices(prev_points)
    valid = valid_voxels(prev_indices)
    valid_mask = valid.reshape(GRID_SHAPE)

    x, y, z = prev_indices[valid].T
    return x, y, z, valid_mask

# Optimized index calculation using broadcasting
def get_warp_indices(T_prev_to_curr):
    T = np.linalg.inv(T_prev_to_curr)
    R = T[:3, :3]
    t = T[:3, 3]

    origin = GRID_MIN + 0.5 * VOXEL_SIZE
    offset = (R @ origin + t - GRID_MIN) / VOXEL_SIZE

    x, y, z = np.ogrid[:GRID_SHAPE[0], :GRID_SHAPE[1], :GRID_SHAPE[2]]
    indices = []

    for axis in range(3):
        coords = R[axis, 0] * x + R[axis, 1] * y + R[axis, 2] * z + offset[axis]
        floored = np.floor(coords)

        # Use original calculation to avoid rounding errors
        fraction = coords - floored
        if np.any((fraction < 1e-9) | (fraction > 1 - 1e-9)):
            return get_warp_indices_original(T_prev_to_curr)

        indices.append(floored.astype(np.intp))

    x, y, z = indices
    valid = ((x >= 0) & (x < GRID_SHAPE[0]) &
             (y >= 0) & (y < GRID_SHAPE[1]) &
             (z >= 0) & (z < GRID_SHAPE[2]))

    return x[valid], y[valid], z[valid], valid

# Align previous occupancy grid with the current frame
def warp_grid(previous_grid, T_prev_to_curr):
    x, y, z, valid_mask = get_warp_indices(T_prev_to_curr)
    alignedGrid = np.zeros(GRID_SHAPE, dtype=previous_grid.dtype)
    alignedGrid[valid_mask] = previous_grid[x, y, z]
    return alignedGrid, valid_mask