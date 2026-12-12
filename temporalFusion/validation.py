"""Evaluate validation scenes using temporal fusion."""

import argparse
import csv
import json
import os
import pickle
from pathlib import Path
import numpy as np
from load_data import load_prediction, load_ground_truth
from main import run_final_scene
from evaluate import calculate_metrics
from voxel_grid import GRID_SHAPE, NUM_CLASSES
from visualize import CLASS_NAMES

def load_infos(root, scene):
    path = root / "data/validation_pkls" / (scene + ".pkl")
    with path.open("rb") as f:
        infos = pickle.load(f)["infos"]

    infos.sort(key=lambda info: info["timestamp"])
    assert infos
    assert len({i["scene_token"] for i in infos}) == 1
    assert len({i["token"] for i in infos}) == len(infos)
    return infos

def lidar_timestamp(name):
    return int(name.rsplit("__",1)[1].split(".")[0])


# Check metadata against the original nuScenes records
def verify_metadata(infos, metadata, scene):
    def records(table,tokens):
        with (metadata / (table + ".json")).open() as f:
            result = {r["token"]: r for r in json.load(f) if r["token"] in tokens}
        assert set(result) == tokens
        return result

    scenes = records("scene",{i["scene_token"] for i in infos})
    assert next(iter(scenes.values()))["name"] == scene

    samples = records("sample_data",{i["lidar_token"] for i in infos})
    poses = records("ego_pose",{r["ego_pose_token"] for r in samples.values()})
    sensors = records("calibrated_sensor",{r["calibrated_sensor_token"] for r in samples.values()})

    for info in infos:
        r = samples[info["lidar_token"]]
        name = Path(info["lidar_path"]).name
        assert r["sample_token"] == info["token"]
        assert r["is_key_frame"]
        assert Path(r["filename"]).name == name
        assert r["timestamp"] == lidar_timestamp(name)

        for prefix,record in [("ego2global", poses[r["ego_pose_token"]]),
                              ("lidar2ego", sensors[r["calibrated_sensor_token"]])]:
            for key in ("rotation","translation"):
                np.testing.assert_allclose(info[prefix+"_"+key],record[key],rtol=0,atol=1e-8)

    print("Independent metadata verification passed:",len(infos),"frames",flush=True)

def load_frames(infos, prediction_dir):
    frames = []
    for info in infos:
        name = Path(info["lidar_path"]).name
        folder = prediction_dir / name

        logits = np.load(folder / "logits.npy",mmap_mode="r",allow_pickle=False)
        assert logits.shape == GRID_SHAPE + (NUM_CLASSES,)
        assert logits.dtype == np.float16
        del logits

        frame = {
            "sample_token": info["token"],
            "scene_token": info["scene_token"],
            "timestamp": lidar_timestamp(name),
            "lidar_filename": name,
            "ego_pose": {
                "rotation": info["ego2global_rotation"],
                "translation": info["ego2global_translation"]
            },
            "calibrated_sensor": {
                "rotation": info["lidar2ego_rotation"],
                "translation": info["lidar2ego_translation"]
            },
            "prediction": load_prediction(folder / "pred.npy"),
            "ground_truth": load_ground_truth(info["occ_path"])
        }
        frames.append(frame)

    assert np.all(np.diff([f["timestamp"] for f in frames]) > 0)
    return frames


# Calculate scene metrics from accumulated counts
def metrics_row(scene, history, counts, targets):
    metrics = calculate_metrics(counts)
    tp,gt,pred = counts[0]
    ious = metrics["class_iou"]
    present = counts[1:,1] > 0

    row = {
        "scene": scene,
        "history": history,
        "target_frames": targets,
        "IoU": 100*metrics["IoU"],
        "mIoU": 100*np.nanmean(ious),
        "mIoU_GT_present": 100*np.mean(ious[present]) if present.any() else np.nan,
        "precision": 100*tp/pred if pred else np.nan,
        "recall": 100*tp/gt if gt else np.nan,
        "TP": int(tp),
        "FP": int(pred-tp),
        "FN": int(gt-tp)
    }
    for name,value in zip(CLASS_NAMES[1:],ious):
        row["IoU_" + name] = 100*value
    return row

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene")
    parser.add_argument("--root",type=Path,default=Path(os.environ.get("PROJECT_SCRATCH",".")))
    parser.add_argument("--history",type=int,nargs="+",default=[15])
    parser.add_argument("--target-start",type=int,default=20)
    parser.add_argument("--verify-metadata",type=Path)
    parser.add_argument("--save-predictions",action="store_true")
    args = parser.parse_args()

    # Exclude the two development scenes
    assert args.scene not in ("scene-0103","scene-0916")
    assert len(set(args.history)) == len(args.history)
    assert all(0 < h <= args.target_start for h in args.history)

    infos = load_infos(args.root,args.scene)
    assert len(infos) > args.target_start
    if args.verify_metadata:
        verify_metadata(infos,args.verify_metadata,args.scene)

    pred_dir = args.root / "exports_validation" / args.scene
    frames = load_frames(infos,pred_dir)
    numTargets = len(frames)-args.target_start
    print("Loaded",len(frames),"frames;",numTargets,"targets",flush=True)

    for history in args.history:
        output = args.root / "validation_results" / "direct_group_weighted" / ("H%d_start%d" % (history,args.target_start))
        output.mkdir(parents=True,exist_ok=True)
        save_dir = None
        if args.save_predictions:
            save_dir = output / "predictions" / args.scene

        result = run_final_scene(frames,pred_dir,num_history=history,
                                 target_start=args.target_start,
                                 save_dir=save_dir,method="group-weighted")
        counts = result["counts"]
        assert counts.shape == (2,NUM_CLASSES,3)
        assert result["targets"] == numTargets

        rows = [metrics_row(args.scene,h,c,numTargets) for h,c in zip([0,history],counts)]
        for row in rows:
            print({k: row[k] for k in ("scene","history","IoU","mIoU",
                    "mIoU_GT_present","precision","recall")},flush=True)

        with (output / (args.scene+".csv")).open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        # Store counts so results can be pooled across scenes
        tmp = output / (args.scene+".tmp.npz")
        np.savez(tmp,counts=counts,changes=result["changes"],
                 targets=result["targets"],timing=result["timing"],
                 history=history,target_start=args.target_start)
        tmp.replace(output / (args.scene+".npz"))
        print("Saved:",output / (args.scene+".npz"),flush=True)

if __name__ == "__main__":
    main()