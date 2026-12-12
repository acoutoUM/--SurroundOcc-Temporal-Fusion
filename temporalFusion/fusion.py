import numpy as np

# Fill empty voxels with most recent occupied prediction
def union_fusion(current_grid, aligned_grids, valid_masks):
    fused_grid = current_grid.copy()
    for grid, valid in zip(reversed(aligned_grids), reversed(valid_masks)):
        fillMask = (fused_grid == 0) & (grid > 0) & valid
        fused_grid[fillMask] = grid[fillMask]
    return fused_grid

# Select the most frequent semantic class
def majority_fusion(current_grid, aligned_grids, valid_masks):
    grids = aligned_grids + [current_grid]
    masks = valid_masks + [np.ones_like(current_grid, dtype=bool)]
    occupied_votes = np.zeros_like(current_grid, dtype=np.int32)
    total_votes = np.zeros_like(current_grid, dtype=np.int32)

    for grid, valid in zip(grids, masks):
        occupied_votes += (grid > 0) & valid
        total_votes += valid

    empty_votes = total_votes - occupied_votes
    occupied = occupied_votes > empty_votes
    ties = occupied_votes == empty_votes
    occupied[ties] = current_grid[ties] > 0

    fused_grid = np.zeros_like(current_grid)
    bestVotes = np.zeros_like(current_grid, dtype=np.int32)

    for grid, valid in zip(grids, masks):
        classVotes = np.zeros_like(current_grid, dtype=np.int32)
        for other_grid, other_valid in zip(grids, masks):
            classVotes += (grid == other_grid) & other_valid

        update_mask = occupied & valid & (grid > 0) & (classVotes >= bestVotes)
        fused_grid[update_mask] = grid[update_mask]
        bestVotes[update_mask] = classVotes[update_mask]
    return fused_grid

# Exploratory function, apply majority fusion only to static classes
def static_majority_fusion(current_grid, aligned_grids, valid_masks):
    static_classes = [11, 12, 13, 14, 15, 16]
    filtered_masks = []

    for grid, valid in zip(aligned_grids, valid_masks):
        static_or_empty = np.isin(grid, static_classes) | (grid == 0)
        filtered_masks.append(valid & static_or_empty)

    fused_grid = majority_fusion(current_grid, aligned_grids, filtered_masks)
    dynamicMask = (current_grid > 0) & ~np.isin(current_grid, static_classes)
    fused_grid[dynamicMask] = current_grid[dynamicMask]
    return fused_grid

# Majority weighted fusion, weighted by recency of prediction
def weighted_fusion(current_grid, aligned_grids, valid_masks, alpha=0.8):
    grids = aligned_grids + [current_grid]
    masks = valid_masks + [np.ones_like(current_grid, dtype=bool)]
    weights = [alpha ** (len(grids) - 1 - i) for i in range(len(grids))]

    occupied_votes = np.zeros_like(current_grid, dtype=np.float32)
    total_votes = np.zeros_like(current_grid, dtype=np.float32)
    for grid, valid, weight in zip(grids, masks, weights):
        occupied_votes += ((grid > 0) & valid) * weight
        total_votes += valid * weight

    empty_votes = total_votes - occupied_votes
    occupied = occupied_votes > empty_votes
    ties = np.isclose(occupied_votes, empty_votes)
    occupied[ties] = current_grid[ties] > 0

    fused_grid = np.zeros_like(current_grid)
    bestVotes = np.zeros_like(current_grid, dtype=np.float32)

    for grid, valid in zip(grids, masks):
        classVotes = np.zeros_like(current_grid, dtype=np.float32)
        for other_grid, other_valid, weight in zip(grids, masks, weights):
            classVotes += ((grid == other_grid) & other_valid) * weight

        update_mask = occupied & valid & (grid > 0) & ((classVotes > bestVotes) | np.isclose(classVotes, bestVotes))
        fused_grid[update_mask] = grid[update_mask]
        bestVotes[update_mask] = classVotes[update_mask]
    return fused_grid

# Adjust temporal weights based on semantic class of each voxel
def semantic_weighted_fusion(current_grid, aligned_grids, valid_masks,
                             dynamic_alpha=0.4, movable_alpha=0.8,
                             ground_alpha=0.8, structure_alpha=0.9):
    class_weights = np.array([ground_alpha, movable_alpha, dynamic_alpha,
        dynamic_alpha, dynamic_alpha, dynamic_alpha, dynamic_alpha,
        dynamic_alpha, movable_alpha, dynamic_alpha, dynamic_alpha,
        ground_alpha, ground_alpha, ground_alpha, ground_alpha,
        structure_alpha, structure_alpha], dtype=np.float32)

    reference_grid = current_grid.copy()
    for grid, valid in zip(reversed(aligned_grids), reversed(valid_masks)):
        fillMask = (reference_grid == 0) & (grid > 0) & valid
        reference_grid[fillMask] = grid[fillMask]

    alphaGrid = class_weights[reference_grid.astype(np.int32)]
    fused_grid = weighted_fusion(current_grid, aligned_grids, valid_masks, alpha=alphaGrid)
    return fused_grid
