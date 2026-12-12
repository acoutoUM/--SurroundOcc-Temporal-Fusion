import numpy as np
import matplotlib.pyplot as plt
from visualize import CLASS_NAMES
from voxel_grid import prediction_to_grid, GRID_SHAPE, NUM_CLASSES

# Adapted from evaluation_semantic in projects/mmdet3d_plugin/datasets/evaluation_metrics.py
# Count intersection, ground truth and predicted voxels for each class
def get_counts(prediction, ground_truth):
    if prediction.ndim == 2:
        prediction = prediction_to_grid(prediction)
    if prediction.shape != GRID_SHAPE or ground_truth.shape != GRID_SHAPE:
        raise ValueError("Invalid evaluation grid shape")

    valid = ground_truth != 255
    pred = prediction[valid]
    gt = ground_truth[valid]
    counts = np.zeros((NUM_CLASSES, 3), dtype=np.int64)

    for c in range(NUM_CLASSES):
        if c == 0:
            predMask = pred != 0
            gtMask = gt != 0
        else:
            predMask = pred == c
            gtMask = gt == c

        counts[c, 0] = np.count_nonzero(predMask & gtMask)
        counts[c, 1] = np.count_nonzero(gtMask)
        counts[c, 2] = np.count_nonzero(predMask)
    return counts

# Calculate IoU and mIoU, adapted from nuscenes_occupancy_dataset.py
def calculate_metrics(counts):
    intersection = counts[:, 0]
    union = counts[:, 1] + counts[:, 2] - intersection
    ious = np.full(NUM_CLASSES, np.nan)
    valid = union > 0
    ious[valid] = intersection[valid] / union[valid]

    return {"IoU": ious[0], "mIoU": np.nanmean(ious[1:]),
        "class_iou": ious[1:], "counts": counts}

# Evaluate a single prediction
def evaluate_prediction(prediction, ground_truth):
    counts = get_counts(prediction, ground_truth)
    return calculate_metrics(counts)

# Evaluate all frames in a scene by accumulating counts
def evaluate_scene(predictions, ground_truths):
    if len(predictions) != len(ground_truths) or len(predictions) == 0:
        raise ValueError("Expected matching nonempty frame lists")
    counts = np.zeros((NUM_CLASSES, 3), dtype=np.int64)
    for prediction, ground_truth in zip(predictions, ground_truths):
        counts += get_counts(prediction, ground_truth)
    return calculate_metrics(counts)


# Compare and plot the original and fused results
def compare_results(original, fused):
    print(f"{'Metric':<22} {'Original':>10} {'Fused':>10} {'Change':>10}")
    for metric in ["IoU", "mIoU"]:
        before = original[metric] * 100
        after = fused[metric] * 100
        print(f"{metric:<22} {before:10.2f} {after:10.2f} {after-before:+10.2f}")

    for c in range(1, NUM_CLASSES):
        before = original["class_iou"][c-1] * 100
        after = fused["class_iou"][c-1] * 100
        print(f"{CLASS_NAMES[c]:<22} {before:10.2f} {after:10.2f} {after-before:+10.2f}")

    metrics = ["IoU", "mIoU"]
    before = [original[m] * 100 for m in metrics]
    after = [fused[m] * 100 for m in metrics]
    x = np.arange(len(metrics))
    width = 0.35
    # Plotting a few evaluation figures
    plt.figure(figsize=(7, 5))
    plt.bar(x - width/2, before, width, label="Original")
    plt.bar(x + width/2, after, width, label="Fused")
    plt.xticks(x, metrics)
    plt.ylabel("IoU (%)")
    plt.title("Overall Performance")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    before = original["class_iou"] * 100
    after = fused["class_iou"] * 100
    x = np.arange(NUM_CLASSES - 1)
    
    plt.figure(figsize=(14, 6))
    plt.bar(x - width/2, before, width, label="Original")
    plt.bar(x + width/2, after, width, label="Fused")
    plt.xticks(x, CLASS_NAMES[1:], rotation=45, ha="right")
    plt.ylabel("IoU (%)")
    plt.title("Per-Class Semantic Performance")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    change = after - before
    colors = ["green" if value >= 0 else "red" for value in change]
    plt.figure(figsize=(14, 6))
    plt.bar(x, change, color=colors)
    plt.axhline(0, color="black")
    plt.xticks(x, CLASS_NAMES[1:], rotation=45, ha="right")
    plt.ylabel("Change in IoU (percentage points)")
    plt.title("Effect of Temporal Fusion by Semantic Class")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()