import argparse
import csv
import os
import resource
import time
from pathlib import Path
import numpy as np
from validation import load_infos, load_frames, metrics_row
from alignment import lidar_to_global, relative_transform
from voxel_grid import GRID_SHAPE, NUM_CLASSES, prediction_to_grid, warp_grid, get_voxel_centers
from load_data import load_logits
from evaluate import get_counts
from fusion import majority_fusion, semantic_weighted_fusion
from probability import logits_to_probabilities, warp_probability_grid, probability_fusion, class_weighted_probability_fusion
from experiments.visibility import read_cameras, estimate_visibility, OUTSIDE, UNBLOCKED, BLOCKED

HISTORY = 15
START = 20
METHODS = ["SurroundOcc", "Hard majority", "Hard semantic weighted",
    "Uniform probability", "Uniform decay probability",
    "Group weighted probability", "Class weighted argmax"]
REGIONS = ["near_0_20m", "medium_20_40m", "far_40m_plus", "outside", "unblocked", "blocked"]
GROUP_METHOD = METHODS.index("Group weighted probability")

# Dynamic=.5, movable=.8, ground/empty=.8, structure=1
GROUP_WEIGHTS = np.array([.8,.8,.5,.5,.5,.5,.5,.5,.8,
    .5,.5,.8,.8,.8,.8,1.,1.], dtype=np.float32)

def argmax(grid):
    return np.argmax(grid, axis=-1).astype(np.uint8)

# Use the latest occupied label if the current voxel is empty
def reference_classes(current, history, masks):
    reference = current.copy()
    for labels,valid in zip(reversed(history),reversed(masks)):
        fill = (reference == 0) & (labels > 0) & valid
        reference[fill] = labels[fill]
    return reference


def run_scene(root, scene):
    infos = load_infos(root,scene)
    pred_dir = root / "exports_validation" / scene
    frames = load_frames(infos,pred_dir)
    targets = len(frames)-START
    assert targets > 0
    poses = [lidar_to_global(f["calibrated_sensor"],f["ego_pose"]) for f in frames]
    hard_grids = [prediction_to_grid(f["prediction"]) for f in frames]
    points = get_voxel_centers()
    distance = np.linalg.norm(points[:,:2],axis=1).reshape(GRID_SHAPE)
    distance_masks = [distance < 20, (distance >= 20) & (distance < 40), distance >= 40]

    frame_counts = np.zeros((targets,len(METHODS),NUM_CLASSES,3),dtype=np.int64)
    region_counts = np.zeros((2,len(REGIONS),NUM_CLASSES,3),dtype=np.int64)
    method_times = np.zeros(len(METHODS))
    load_time = alignment_time = hard_alignment_time = visibility_time = class_fusion_time = 0.0
    probabilities, labels = {}, {}
    start_time = time.perf_counter()

    for i in range(START,len(frames)):
        target = i-START
        frame = frames[i]
        gt = frame["ground_truth"]
        original = hard_grids[i]

        # Only keep probabilities in the active history window
        t = time.perf_counter()
        probabilities.pop(i-HISTORY-1,None)
        labels.pop(i-HISTORY-1,None)
        for j in range(i-HISTORY,i+1):
            if j not in probabilities:
                path = pred_dir / frames[j]["lidar_filename"] / "logits.npy"
                probabilities[j] = logits_to_probabilities(load_logits(path))
                labels[j] = argmax(probabilities[j])
        load_time += time.perf_counter()-t
        current = probabilities[i]
        history, masks, history_labels, transforms = [], [], [], []

        # Share alignment between all probability methods
        t = time.perf_counter()
        for j in range(i-HISTORY,i):
            T = relative_transform(poses[j],poses[i])
            aligned,valid,aligned_labels = warp_probability_grid(probabilities[j],T,source_labels=labels[j])
            history.append(aligned)
            masks.append(valid)
            history_labels.append(aligned_labels)
            transforms.append(T)
        reference = reference_classes(labels[i],history_labels,masks)
        alignment_time += time.perf_counter()-t

        # Hard-label methods should use the original exported predictions
        t = time.perf_counter()
        hard_history = []
        for j,T,valid in zip(range(i-HISTORY,i),transforms,masks):
            if np.array_equal(hard_grids[j],labels[j]):
                hard_history.append(history_labels[j-(i-HISTORY)])
            else:
                aligned,hard_valid = warp_grid(hard_grids[j],T)
                np.testing.assert_array_equal(hard_valid,valid)
                hard_history.append(aligned)
        hard_alignment_time += time.perf_counter()-t

        def evaluate(method,function):
            t = time.perf_counter()
            prediction = function()
            method_times[method] += time.perf_counter()-t
            frame_counts[target,method] = get_counts(prediction,gt)
            return prediction

        frame_counts[target,0] = get_counts(original,gt)
        evaluate(1,lambda: majority_fusion(original,hard_history,masks))
        evaluate(2,lambda: semantic_weighted_fusion(original,hard_history,masks,
            dynamic_alpha=.4,movable_alpha=1.,ground_alpha=.6,structure_alpha=.9))
        evaluate(3,lambda: argmax(probability_fusion(current,history,masks,alpha=1.)))
        evaluate(4,lambda: argmax(probability_fusion(current,history,masks,alpha=.8)))
        groupPrediction = evaluate(GROUP_METHOD,lambda: argmax(
            probability_fusion(current,history,masks,alpha=GROUP_WEIGHTS[reference])))

        t = time.perf_counter()
        fused = class_weighted_probability_fusion(current,history,masks,labels[i],history_labels)
        class_fusion_time += time.perf_counter()-t
        evaluate(6,lambda: argmax(fused))
        del fused

        # Estimate blocked regions from the baseline only, then use the same masks for both predictions
        t = time.perf_counter()
        matrices,shapes = read_cameras(pred_dir / frame["lidar_filename"] / "metadata.json")
        state,_,_,_ = estimate_visibility(points,original != 0,matrices,shapes,8,1.)
        state = state.reshape(GRID_SHAPE)
        visibility_time += time.perf_counter()-t
        region_masks = distance_masks + [state == OUTSIDE,state == UNBLOCKED,state == BLOCKED]
        for r,mask in enumerate(region_masks):
            region_gt = np.where(mask,gt,255)
            region_counts[0,r] += get_counts(original,region_gt)
            region_counts[1,r] += get_counts(groupPrediction,region_gt)

        del history,masks,history_labels,hard_history,aligned
        print("Processed %d/%d targets" % (target+1,targets),flush=True)

    counts = frame_counts.sum(axis=0)
    for c in counts:
        np.testing.assert_array_equal(c[:,1],counts[0,:,1])

    # Both region partitions must reconstruct the full counts independently
    for r,method in enumerate([0,GROUP_METHOD]):
        np.testing.assert_array_equal(region_counts[r,:3].sum(axis=0),counts[method])
        np.testing.assert_array_equal(region_counts[r,3:].sum(axis=0),counts[method])

    production_path = root / "validation_results/direct_group_weighted/H15_start20" / (scene+".npz")
    if production_path.exists():
        with np.load(production_path) as saved:
            np.testing.assert_array_equal(counts[[0,GROUP_METHOD]],saved["counts"])
        print("Exact group-weighted H15 regression passed",flush=True)

    return {"counts": counts, "frame_counts": frame_counts,
        "region_counts": region_counts, "targets": targets,
        "method_times": method_times, "load_time": load_time,
        "alignment_time": alignment_time, "hard_alignment_time": hard_alignment_time,
        "visibility_time": visibility_time, "class_fusion_time": class_fusion_time,
        "wall_time": time.perf_counter()-start_time,
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def save_results(root, scene, result):
    output = root / "validation_results" / "ablation_H15_start20"
    output.mkdir(parents=True,exist_ok=True)
    dest = output / (scene+".npz")
    # Do not overwrite the original eleven-method experiment by accident
    if dest.exists():
        with np.load(dest,allow_pickle=False) as saved:
            if saved["methods"].tolist() != METHODS:
                raise FileExistsError(f"Archive the original ablation results before replacing {dest}")
    targets = result["targets"]
    rows = []
    for i,(method,counts) in enumerate(zip(METHODS,result["counts"])):
        row = metrics_row(scene,0 if i == 0 else HISTORY,counts,targets)
        row["method"] = method
        row["method_ms"] = 1000*result["method_times"][i]/targets
        if i == 6:
            row["method_ms"] += 1000*result["class_fusion_time"]/targets
        rows.append(row)
        print(method,"IoU:",round(row["IoU"],3),"mIoU:",round(row["mIoU"],3),
            "GT mIoU:",round(row["mIoU_GT_present"],3),flush=True)

    with (output / (scene+".csv")).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    region_rows = []
    for k,method in enumerate([METHODS[0],METHODS[GROUP_METHOD]]):
        for r,region in enumerate(REGIONS):
            row = metrics_row(scene,0 if k == 0 else HISTORY,result["region_counts"][k,r],targets)
            row["method"] = method
            row["region"] = region
            region_rows.append(row)
    with (output / (scene+"_regions.csv")).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(region_rows[0]))
        writer.writeheader()
        writer.writerows(region_rows)

    tmp = output / (scene+".tmp.npz")
    np.savez(tmp,methods=np.array(METHODS),regions=np.array(REGIONS),
        history=HISTORY,target_start=START,**result)
    tmp.replace(dest)
    print("Peak memory MB:",result["peak_memory_mb"])
    print("Wall time seconds:",result["wall_time"])
    print("Saved:",dest)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene")
    args = parser.parse_args()
    assert args.scene not in ("scene-0103","scene-0916")
    root = Path(os.environ["PROJECT_SCRATCH"])
    result = run_scene(root,args.scene)
    save_results(root,args.scene,result)
