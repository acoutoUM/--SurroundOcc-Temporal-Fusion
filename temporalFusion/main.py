import time
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from probability import logits_to_probabilities, warp_probability_grid, probability_fusion, semantic_weighted_probability_fusion, class_weighted_probability_fusion
from fusion import union_fusion, majority_fusion, static_majority_fusion, weighted_fusion, semantic_weighted_fusion
from load_data import load_nuscenes, load_scene, load_logits
from alignment import lidar_to_global, relative_transform
from voxel_grid import prediction_to_grid, warp_grid, NUM_CLASSES
from evaluate import evaluate_scene, get_counts, calculate_metrics
from visualize import compare_alignment, compare_predictions, CLASS_NAMES

GROUP_WEIGHTS = dict(dynamic_alpha=0.5, movable_alpha=0.8, ground_alpha=0.8, structure_alpha=1.0)
VOTING_METHODS = {"union": union_fusion, "majority": majority_fusion,
    "static-majority": static_majority_fusion, "weighted": weighted_fusion,
    "semantic-weighted": semantic_weighted_fusion}
PROBABILITY_METHODS = ("uniform-probability", "class-weighted", "group-weighted")
METHODS = tuple(VOTING_METHODS) + PROBABILITY_METHODS

# Original scene pipeline for quick visualization and testing
def run_scene(frames, num_history=2, show=True, probability_dir=None, alpha=0.8):
    if not 1 <= num_history < len(frames):
        print("ERROR: Not enough frames or invalid history")
        return

    fusion_name = ("Probability semantic fusion" if probability_dir is not None
                   else "Semantic weighted fusion")

    grids = []
    transforms = []
    probability_grids = {}
    for frame in frames:
        grids.append(prediction_to_grid(frame["prediction"]))
        transforms.append(lidar_to_global(frame["calibrated_sensor"], frame["ego_pose"]))

    alignment_times = []
    fused_predictions = []
    fusion_times = []

    for i in range(num_history, len(frames)):
        current_grid = grids[i]

        if probability_dir is not None:
            probability_grids.pop(i - num_history - 1, None)

            for j in range(i - num_history, i + 1):
                if j not in probability_grids:
                    path = Path(probability_dir) / frames[j]["lidar_filename"] / "logits.npy"
                    logits = load_logits(path)
                    probability_grids[j] = logits_to_probabilities(logits)

        aligned_grids = []
        valid_masks = []
        start_time = time.perf_counter()

        for j in range(i - num_history, i):
            T = relative_transform(transforms[j], transforms[i])
            if probability_dir is not None:
                aligned_grid, valid_mask = warp_probability_grid(probability_grids[j],T)
            else:
                aligned_grid, valid_mask = warp_grid(grids[j], T)
            aligned_grids.append(aligned_grid)
            valid_masks.append(valid_mask)

        alignment_times.append(time.perf_counter() - start_time)

        start_time = time.perf_counter()

        if probability_dir is not None:
            fused_probabilities = semantic_weighted_probability_fusion(probability_grids[i], aligned_grids, valid_masks)
            fused_grid = np.argmax(fused_probabilities, axis=-1).astype(np.uint8)
        else:
            fused_grid = semantic_weighted_fusion(current_grid, aligned_grids, valid_masks,
                dynamic_alpha=0.4, movable_alpha=1.0, ground_alpha=0.6, structure_alpha=0.9)
        fusion_times.append(time.perf_counter() - start_time)
        fused_predictions.append(fused_grid)

        print("Processed frame", i + 1, "of", len(frames))

    baseline_predictions = grids[num_history:]
    ground_truths = [frame.get("ground_truth") for frame in frames[num_history:]]
    results = None

    if all(gt is not None for gt in ground_truths):
        results = evaluate_scene(baseline_predictions, ground_truths)
        print("\nOriginal SurroundOcc results (%)")
        print("IoU:", round(results["IoU"] * 100, 2))
        print("mIoU:", round(results["mIoU"] * 100, 2))
        for name, iou in zip(CLASS_NAMES[1:], results["class_iou"]):
            print(name, ":", round(iou * 100, 2))
    else:
        print("Ground truth unavailable; skipping evaluation")

    print("Average alignment time per frame (ms):", round(np.mean(alignment_times)*1000,2))

    if results is not None:
        fused_results = evaluate_scene(fused_predictions, ground_truths)

        print("\n" + fusion_name + " results (%)")
        print("IoU:", round(fused_results["IoU"] * 100, 2))
        print("mIoU:", round(fused_results["mIoU"] * 100, 2))
        for name, iou in zip(CLASS_NAMES[1:], fused_results["class_iou"]):
            print(name, ":", round(iou * 100, 2))

        print("\nImprovement (percentage points)")
        print("IoU:", round((fused_results["IoU"] - results["IoU"])*100,2))
        print("mIoU:", round((fused_results["mIoU"] - results["mIoU"])*100,2))

    print("Average fusion time per frame (ms):", round(np.mean(fusion_times)*1000,2))

    if show:
        aligned_previous = aligned_grids[-1]
        if probability_dir is not None:
            aligned_previous = np.argmax(aligned_previous, axis=-1)

        compare_alignment(grids[-2], aligned_previous, current_grid)
        if ground_truths[-1] is not None:
            compare_predictions(
                [current_grid, fused_grid, ground_truths[-1]],
                ["Original SurroundOcc", fusion_name, "Ground truth"])
        else:
            compare_predictions(
                [current_grid, fused_grid],
                ["Original SurroundOcc", fusion_name])
        plt.show()

    return results

# Run temporal fusion on a scene and accumulate evaluation counts
def run_final_scene(frames, prediction_dir, num_history=15, target_start=None,
        save_dir=None, method="group-weighted", alpha=0.8):
    start = num_history if target_start is None else target_start
    if not 1 <= num_history <= start < len(frames):
        raise ValueError("Need a positive history and enough frames for evaluation")
    if method not in METHODS:
        raise ValueError("Unknown fusion method: " + method)
    names = [f["lidar_filename"] for f in frames]
    if len(set(names)) != len(names) or np.any(np.diff([f["timestamp"] for f in frames]) <= 0):
        raise ValueError("Expected unique chronological frames from one scene")
    if len({f["scene_token"] for f in frames}) != 1:
        raise ValueError("Cannot fuse across scene boundaries")
    has_gt = all(f.get("ground_truth") is not None for f in frames[start:])
    if not has_gt and any(f.get("ground_truth") is not None for f in frames[start:]):
        raise ValueError("Incomplete ground truth")

    useProbability = method in PROBABILITY_METHODS
    if useProbability:
        paths = [Path(prediction_dir) / name / "logits.npy" for name in names]
        for path in paths[start-num_history:]:
            if not path.is_file():
                raise FileNotFoundError(path)
    else:
        grids = [prediction_to_grid(f["prediction"]) for f in frames]
    poses = [lidar_to_global(f["calibrated_sensor"], f["ego_pose"]) for f in frames]
    counts = np.zeros((2,NUM_CLASSES,3), dtype=np.int64)
    changes = np.zeros(4, dtype=np.int64)
    timing = np.zeros(4, dtype=np.float64)
    probability_cache, label_cache = {}, {}
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    for i in range(start,len(frames)):
        t = time.perf_counter()
        if useProbability:
            probability_cache.pop(i-num_history-1,None)
            label_cache.pop(i-num_history-1,None)
            for j in range(i-num_history,i+1):
                if j not in probability_cache:
                    probability_cache[j] = logits_to_probabilities(load_logits(paths[j]))
                    if method == "class-weighted":
                        label_cache[j] = np.argmax(probability_cache[j],axis=-1).astype(np.uint8)
        timing[0] += time.perf_counter()-t

        t = time.perf_counter()
        history, masks, labels = [], [], []
        for j in range(i-num_history,i):
            T = relative_transform(poses[j],poses[i])
            if method == "class-weighted":
                aligned, valid, alignedLabels = warp_probability_grid(probability_cache[j], T, source_labels=label_cache[j])
                labels.append(alignedLabels)
            elif useProbability:
                aligned, valid = warp_probability_grid(probability_cache[j],T)
            else:
                aligned, valid = warp_grid(grids[j],T)
            history.append(aligned)
            masks.append(valid)
        timing[1] += time.perf_counter()-t

        t = time.perf_counter()
        if method == "group-weighted":
            fused = semantic_weighted_probability_fusion(probability_cache[i], history, masks, **GROUP_WEIGHTS)
        elif method == "class-weighted":
            fused = class_weighted_probability_fusion(probability_cache[i], history, masks, label_cache[i], labels)
        elif method == "uniform-probability":
            fused = probability_fusion(probability_cache[i], history, masks, alpha=1.0)
        elif method == "weighted":
            fused = weighted_fusion(grids[i],history,masks,alpha=alpha)
        elif method == "semantic-weighted":
            fused = semantic_weighted_fusion(grids[i],history,masks,
                dynamic_alpha=0.4, movable_alpha=1.0, ground_alpha=0.6, structure_alpha=0.9)
        else:
            fused = VOTING_METHODS[method](grids[i],history,masks)
        timing[2] += time.perf_counter()-t
        t = time.perf_counter()
        prediction = np.argmax(fused,axis=-1).astype(np.uint8) if useProbability else fused
        timing[3] += time.perf_counter()-t
        del fused, history, masks, labels, aligned, valid
        if method == "class-weighted":
            del alignedLabels

        if has_gt:
            original = prediction_to_grid(frames[i]["prediction"])
            gt = frames[i]["ground_truth"]
            counts[0] += get_counts(original,gt)
            counts[1] += get_counts(prediction,gt)
            valid_gt = gt != 255
            added = (original == 0) & (prediction != 0) & valid_gt
            removed = (original != 0) & (prediction == 0) & valid_gt
            changes += [np.count_nonzero(added & (gt != 0)), np.count_nonzero(removed & (gt != 0)),
                        np.count_nonzero(added & (gt == 0)), np.count_nonzero(removed & (gt == 0))]
        if save_dir is not None:
            np.save(save_dir / (names[i] + ".npy"), prediction)
        print(f"Processed {i-start+1}/{len(frames)-start} target frames", flush=True)

    if has_gt:
        assert np.array_equal(counts[0,:,1],counts[1,:,1])
        assert counts[1,0,0]-counts[0,0,0] == changes[0]-changes[1]
        assert ((counts[1,0,2]-counts[1,0,0]) - (counts[0,0,2]-counts[0,0,0])) == changes[2]-changes[3]
    return {"counts": counts if has_gt else None, "changes": changes,
            "targets": len(frames)-start, "timing": timing}

# Runs selected scenes and exports scene and overall results
def final_main():
    parser = argparse.ArgumentParser(description="SurroundOcc temporal fusion")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--scenes", nargs="+", default=["scene-0103", "scene-0916"])
    parser.add_argument("--data-root", type=Path, default=Path("data_logits"))
    parser.add_argument("--method", choices=METHODS, default="group-weighted")
    parser.add_argument("--history", type=int, default=15)
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--target-start", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--no-gt", action="store_true")
    args = parser.parse_args()
    if len(set(args.scenes)) != len(args.scenes):
        parser.error("Duplicate scene names")
    if args.output is None:
        args.output = Path("logs/results") / f"{args.method}_H{args.history}_start{args.target_start}"

    def ratio(n, d):
        return 100*n/d if d else float("nan")

    def save_results(scene, result):
        counts, changes = result["counts"], result["changes"]
        n = result["targets"]
        times = result["timing"] * 1000 / n
        rows = []
        for i, method in enumerate(["Original SurroundOcc", args.method]):
            if counts is None and i == 0:
                continue
            row = {"scene": scene, "method": method, "history": args.history if i else 0,
                   "target_frames": n}
            if counts is not None:
                metrics = calculate_metrics(counts[i])
                class_iou = metrics["class_iou"]
                gt_present = counts[0,1:,1] > 0
                tp, gt, pred = counts[i,0]
                row.update(IoU=metrics["IoU"]*100,
                           mIoU=np.nanmean(class_iou)*100,
                           mIoU_GT_present=np.mean(class_iou[gt_present])*100 if gt_present.any() else np.nan,
                           precision=ratio(tp,pred), recall=ratio(tp,gt),
                           TP=int(tp), FP=int(pred-tp), FN=int(gt-tp))
                for name, value in zip(CLASS_NAMES[1:], class_iou):
                    row["IoU_"+name] = value*100
                for name, value in zip(["recovered_TP", "lost_TP", "added_FP", "removed_FP"], changes):
                    row[name] = int(value) if i else 0
            for name, value in zip(["load_softmax_cache_ms", "alignment_ms", "fusion_ms", "decision_ms"], times):
                row[name] = value if i else 0.0
            rows.append(row)
            print(scene, method, {k: round(row[k], 3) for k in ("IoU", "mIoU", "mIoU_GT_present", "precision", "recall") if k in row})
        with (args.output / (scene+".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if counts is not None:
            np.save(args.output / (scene+"_counts.npy"), counts)
        return rows

    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for scene in args.scenes:
        root = args.data_root / scene
        nusc = load_nuscenes(root / "nuscenes", args.version)
        frames = load_scene(nusc, scene, root / "predictions",
                            None if args.no_gt else root / "ground_truth",
                            start=0, num_frames=None)
        result = run_final_scene(frames, root / "predictions", args.history,
                                 args.target_start,
                                 args.output / "predictions" / scene if args.save_predictions else None,
                                 method=args.method, alpha=args.alpha)
        results.append(result)
        save_results(scene, result)
    combined = {k: sum(r[k] for r in results) for k in ("targets", "changes", "timing")}
    combined["counts"] = None if args.no_gt else sum(r["counts"] for r in results)
    save_results("combined", combined)
    print("Saved:", args.output)

if __name__ == "__main__":
    final_main()
