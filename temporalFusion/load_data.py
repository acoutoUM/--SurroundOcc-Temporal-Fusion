from pathlib import Path
import numpy as np
from nuscenes.nuscenes import NuScenes
from voxel_grid import GRID_SHAPE, NUM_CLASSES, valid_voxels

# Adapted from generate_occupancy_nuscenes.py
def load_nuscenes(dataroot, version="v1.0-trainval"):
    return NuScenes(version=version, dataroot=str(dataroot), verbose=True)

# Load full resolution logits
def load_logits(path):
    logits = np.load(path)
    if logits.shape != GRID_SHAPE + (NUM_CLASSES,):
        raise ValueError("Invalid logits shape")
    return logits

# Get sample tokens in chronological order
def get_scene_samples(nusc, scene_name):
    tokens = []
    for scene in nusc.scene:
        if scene["name"] == scene_name:
            token = scene["first_sample_token"]
            while token:
                tokens.append(token)
                token = nusc.get("sample", token)["next"]
            return tokens
    print("ERROR: Scene not found ", scene_name)
    return []


# Get LiDAR pose and calibration, adapted from generate_occupancy_nuscenes.py
def get_frame_metadata(nusc, sample_token):
    my_sample = nusc.get("sample", sample_token)
    sensor = "LIDAR_TOP"
    lidar_data = nusc.get('sample_data', my_sample['data'][sensor])
    lidar_ego_pose = nusc.get('ego_pose', lidar_data['ego_pose_token'])
    lidar_calibrated_sensor = nusc.get('calibrated_sensor', lidar_data['calibrated_sensor_token'])

    return {
        "sample_token": sample_token,
        "scene_token": my_sample["scene_token"],
        "timestamp": lidar_data["timestamp"],
        "ego_pose": lidar_ego_pose,
        "calibrated_sensor": lidar_calibrated_sensor,
        "lidar_filename": Path(lidar_data["filename"]).name
    }

# Load predictions and ground truth stored as Nx4 arrays
def load_prediction(path):
    prediction = np.load(path)
    if prediction.ndim != 2 or prediction.shape[1] != 4:
        print("ERROR: Invalid Prediction shape")
        return []
    return prediction

# Convert ground truth into a dense grid
def load_ground_truth(gt_path):
    occ = load_prediction(gt_path)
    if isinstance(occ, list):
        return []

    occ = occ.astype(np.float32)
    # Label conversion from datasets/pipelines/loading.py
    occ[occ[:, 3] == 0, 3] = 255

    if not np.isfinite(occ).all() or not (occ == np.floor(occ)).all():
        print("Error: Invalid ground truth values")
        return []

    indices = occ[:, :3].astype(int)
    labels = occ[:, 3].astype(int)
    if not valid_voxels(indices).all():
        print("Error: Invalid ground truth indices")
        return []
    if not (((labels > 0) & (labels < NUM_CLASSES)) | (labels == 255)).all():
        print("Error: Invalid ground truth labels")
        return []

    # Adapted from SurroundOcc's gt_to_voxel()
    grid = np.zeros(GRID_SHAPE, dtype=np.uint8)
    x, y, z = indices.T
    grid[x, y, z] = labels
    return grid


# Load prediction, metadata and optional ground truth for a frame
def load_frame(nusc, sample_token, prediction_dir, gt_dir=None):
    frame = get_frame_metadata(nusc, sample_token)
    lidar_filename = frame["lidar_filename"]

    gtFilename = lidar_filename + ".npy"
    predPath = Path(prediction_dir) / lidar_filename / "pred.npy"
    frame["prediction"] = load_prediction(predPath)
    if gt_dir is not None:
        frame["ground_truth"] = load_ground_truth(Path(gt_dir) / gtFilename)

    return frame

# Load consecutive frames from a scene
def load_scene(nusc, scene_name, prediction_dir, gt_dir=None,
               start=0, num_frames=None):
    tokens = get_scene_samples(nusc, scene_name)
    tokens = tokens[start:]
    if num_frames is not None:
        tokens = tokens[:num_frames]

    frames = []
    for token in tokens:
        frames.append(load_frame(nusc, token, prediction_dir, gt_dir))
    return frames