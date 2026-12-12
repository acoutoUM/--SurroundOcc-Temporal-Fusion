import numpy as np
from voxel_grid import GRID_SHAPE, NUM_CLASSES, get_warp_indices

# Convert logits to probabilities
def logits_to_probabilities(logits):
    logits = logits.astype(np.float32)
    logits -= np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(logits)
    probabilities = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    return probabilities

# Align the probabilities
def warp_probability_grid(previous_grid, T_prev_to_curr, source_labels=None):
    x, y, z, valid_mask = get_warp_indices(T_prev_to_curr)
    source = (x * GRID_SHAPE[1] + y) * GRID_SHAPE[2] + z

    indices = np.zeros(valid_mask.size, dtype=np.intp)
    indices[valid_mask.ravel()] = source

    flat = previous_grid.reshape(-1, NUM_CLASSES)
    aligned = np.take(flat, indices, axis=0, mode="clip")
    aligned[~valid_mask.ravel()] = 0
    aligned = aligned.reshape(GRID_SHAPE + (NUM_CLASSES,))
    aligned = aligned.astype(np.float32, copy=False)

    if source_labels is None:
        return aligned, valid_mask
    if source_labels.shape != GRID_SHAPE:
        raise ValueError("Invalid source label shape")

    alignedLabels = np.zeros(valid_mask.size, dtype=np.uint8)
    alignedLabels[valid_mask.ravel()] = np.take(source_labels.ravel(), source)
    return aligned, valid_mask, alignedLabels.reshape(GRID_SHAPE)

# Fuse probabilities across frames using temporal weights
def probability_fusion(current_grid, aligned_grids, valid_masks, alpha=0.8):
    fused_grid = current_grid.copy()
    totalWeights = np.ones(current_grid.shape[:-1], dtype=np.float32)
    temp = None

    for i, (grid, valid) in enumerate(zip(aligned_grids, valid_masks)):
        weight = alpha ** (len(aligned_grids) - i)
        voxel_weight = valid * weight

        dtype = np.result_type(grid.dtype, voxel_weight.dtype)
        if temp is None or temp.dtype != dtype:
            temp = np.empty(fused_grid.shape, dtype=dtype)

        np.multiply(grid, voxel_weight[..., None], out=temp)
        np.add(fused_grid, temp, out=fused_grid)
        totalWeights += voxel_weight

    fused_grid /= totalWeights[..., None]
    return fused_grid

# Fuse probabilities using temporal weights based on semantic groups
def semantic_weighted_probability_fusion(current_grid, aligned_grids, valid_masks,
        dynamic_alpha=0.4, movable_alpha=1.0, ground_alpha=0.6, structure_alpha=0.9):

    class_weights = np.array([ground_alpha, movable_alpha, dynamic_alpha,
        dynamic_alpha, dynamic_alpha, dynamic_alpha, dynamic_alpha,
        dynamic_alpha, movable_alpha, dynamic_alpha, dynamic_alpha,
        ground_alpha, ground_alpha, ground_alpha, ground_alpha,
        structure_alpha, structure_alpha], dtype=np.float32)

    reference_grid = np.argmax(current_grid, axis=-1)
    for grid, valid in zip(reversed(aligned_grids), reversed(valid_masks)):
        labels = np.argmax(grid, axis=-1)
        fillMask = (reference_grid == 0) & (labels > 0) & valid
        reference_grid[fillMask] = labels[fillMask]

    alphaGrid = class_weights[reference_grid]
    return probability_fusion(current_grid, aligned_grids, valid_masks, alpha=alphaGrid)

# Class-specific weights selected using the two development scenes
CLASS_WEIGHTS = np.array([.8, .8, 0, .4, .5, .5, .6, .5, .8,
    .5, .8, .8, .8, .8, .8, 1, 1], dtype=np.float32)

# Fuse probabilities using individually assigned weights for each semantic class
def class_weighted_probability_fusion(current, history, masks,
        current_labels, history_labels):
    reference = current_labels.copy()

    for labels, valid in zip(reversed(history_labels), reversed(masks)):
        fill = (reference == 0) & (labels > 0) & valid
        reference[fill] = labels[fill]

    return probability_fusion(current, history, masks, alpha=CLASS_WEIGHTS[reference])