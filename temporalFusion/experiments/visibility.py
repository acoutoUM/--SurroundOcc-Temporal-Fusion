import json
from pathlib import Path
import numpy as np
from voxel_grid import GRID_MIN, GRID_MAX

CAMERAS = ("FRONT", "FRONT_RIGHT", "FRONT_LEFT", "BACK", "BACK_LEFT", "BACK_RIGHT")
OUTSIDE, UNBLOCKED, BLOCKED = 0, 1, 2

def read_cameras(path):
    with path.open() as f:
        metadata = json.load(f)
    matrices = np.asarray(metadata["lidar2img"], dtype=np.float64)
    # Use original image dimensions not padded inputs
    shapes = np.asarray(metadata["ori_shape"], dtype=int)
    if matrices.shape != (6, 4, 4) or not np.isfinite(matrices).all():
        raise ValueError(f"Invalid camera matrices: {path}")
    if shapes.ndim != 2 or shapes.shape[0] != 6 or shapes.shape[1] < 2:
        raise ValueError(f"Invalid image dimensions: {path}")
    if np.any(shapes[:, :2] <= 0):
        raise ValueError(f"Invalid image dimensions: {path}")
    if not np.allclose(metadata["pc_range"], np.r_[GRID_MIN, GRID_MAX]):
        raise ValueError(f"Unexpected occupancy grid range: {path}")
    if "filename" in metadata:
        names = tuple(Path(name).parent.name for name in metadata["filename"])
        if names != tuple("CAM_" + name for name in CAMERAS):
            raise ValueError(f"Unexpected camera order: {names}")
    return matrices, shapes[:, :2]

def project_voxels(points, matrix, shape, pixel_bin):
    """Return indices, pixel bins and optical depths for in-image centers."""
    height, width = shape
    projected = np.einsum("ij,nj->ni", matrix[:3, :3], points) + matrix[:3, 3]
    depth = projected[:, 2]
    indices = np.flatnonzero(depth > 1e-6)
    uv = projected[indices,:2] / depth[indices,None]
    inside = (uv[:,0] >= 0) & (uv[:,0] < width) & (uv[:,1] >= 0) & (uv[:,1] < height)
    indices = indices[inside]
    bins = np.floor(uv[inside] / pixel_bin).astype(np.intp)
    cols = (width + pixel_bin - 1) // pixel_bin
    rows = (height + pixel_bin - 1) // pixel_bin
    pixels = bins[:,1]*cols + bins[:,0]
    return indices, pixels, depth[indices], rows * cols

# Classify voxels across all camera views
def estimate_visibility(points, occupied, matrices, shapes, pixel_bin=8, depth_margin=1.0):
    """Estimate visibility from predicted geometry, not measured occlusion.

    A voxel is unblocked if at least one camera sees it within the depth margin.
    """
    if pixel_bin < 1 or depth_margin < 0:
        raise ValueError("Invalid pixel bin or depth margin")
    occupied = np.asarray(occupied, dtype=bool).ravel()
    if len(occupied) != len(points):
        raise ValueError("Occupancy and voxel centers do not match")
    covered = np.zeros(len(points), dtype=np.uint8)
    unblocked = np.zeros_like(covered)
    cameraStats = []

    for matrix, shape in zip(matrices, shapes):
        indices, pixels, depths, size = project_voxels(points, matrix, shape, pixel_bin)
        # Nearest predicted occupied voxel in each image bin
        nearest = np.full(size, np.inf)
        blockers = occupied[indices]
        np.minimum.at(nearest, pixels[blockers], depths[blockers])
        clear = depths <= nearest[pixels] + depth_margin
        covered[indices] += 1
        unblocked[indices[clear]] += 1
        cameraStats.append((len(indices), int(np.count_nonzero(clear))))

    state = np.full(len(points), OUTSIDE, dtype=np.uint8)
    state[covered > 0] = BLOCKED
    state[unblocked > 0] = UNBLOCKED
    assert np.all(unblocked <= covered)
    return state, covered, unblocked, cameraStats
