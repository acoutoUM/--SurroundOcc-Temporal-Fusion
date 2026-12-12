# Temporal Fusion for SurroundOcc

Our project extends SurroundOcc by incorporating predictions from previous frames to improve 3D semantic occupancy prediction. Previous frames are transformed into the current LiDAR coordinate frame using nuScenes ego poses and sensor calibration.

We experimented with several hard-label and probability-based fusion methods. Our final method uses class-group-dependent temporal weights on the probability grids before taking the argmax. No additional model training is required.

## Setup

From the SurroundOcc repository root:

```bash
pip install -r temporalFusion/requirements.txt
```

For running the original model, follow the installation instructions in the SurroundOcc README.

## Data

The temporal fusion pipeline uses exported SurroundOcc predictions and nuScenes metadata.

Each frame contains:

- `pred.npy`: predicted voxel coordinates and semantic labels
- `logits.npy`: 200 x 200 x 16 x 17 prediction logits
- `metadata.json`: camera information used for occlusion analysis

The occupancy grid uses 0.5 m voxels. Class 0 represents empty space and 255 represents ignored ground-truth voxels.

The dataset, model weights and exported predictions are not included.

### Running a scene

The development data is organized as follows:

```text
data_logits/<scene>/
    nuscenes/
    predictions/<lidar_filename>/
        pred.npy
        logits.npy
    ground_truth/<lidar_filename>.npy
```

```bash
python temporalFusion/main.py \
    --data-root temporalFusion/data_logits \
    --scenes scene-0103 \
    --method group-weighted \
    --history 15 \
    --target-start 20
```

Use `--save-predictions` to save the fused predictions and `--no-gt` to run without ground truth.

## Fusion methods

- Union
- Majority voting
- Static majority voting
- Temporally weighted voting
- Semantic-weighted voting
- Uniform probability fusion
- Class-weighted probability fusion
- Group-weighted probability fusion

For group-weighted fusion, historical predictions are weighted by alpha raised to the age of the frame.

| Group | Alpha |
|---|---:|
| Potentially dynamic | 0.5 |
| Movable | 0.8 |
| Ground and empty | 0.8 |
| Static structures | 1.0 |

The current frame has a weight of 1. Invalid voxels after alignment are excluded from fusion.

## Validation

We evaluated 148 nuScenes validation scenes containing 2,978 target frames. The two scenes used during development were excluded. Evaluation starts at frame index 20 so that all history lengths are compared on the same frames.

The validation scripts expect the following directory structure:

```text
$PROJECT_SCRATCH/
    data/validation_pkls/<scene>.pkl
    exports_validation/<scene>/<lidar_filename>/
        pred.npy
        logits.npy
        metadata.json
```

The pickle files contain the frame metadata, transformations and paths to the ground-truth occupancy files. These paths need to be updated depending on where the data is stored.

The inference and export jobs used to generate these files are not included.

### Method comparison

```bash
export PROJECT_SCRATCH=/path/to/validation_data

for scene in $(cat validation_scenes_full.txt); do
    python temporalFusion/validation_ablation.py "$scene" || exit 1
done
```

### History length and regional analysis

```bash
for scene in $(cat validation_scenes_full.txt); do
    python temporalFusion/group_validation.py "$scene" || exit 1
done
```

We tested history lengths of 1, 2, 4, 8, 10, 15 and 20 frames. We also evaluated performance at different distances and in estimated occluded regions.

Occlusion is estimated by projecting voxel centers into the six cameras and checking for closer occupied voxels within 8-pixel bins, using a 1 m depth margin. This is an approximation based on the original SurroundOcc predictions, not ground-truth occlusion.

### Aggregate results

```bash
python temporalFusion/group_validation.py --aggregate
```

The aggregated metrics, per-scene results and plots are saved in `validation_results/group_start20/aggregate/`.

## Results

| Method | IoU (%) | mIoU (%) |
|---|---:|---:|
| SurroundOcc | 31.24 | 20.20 |
| Group-weighted fusion (H15) | 33.95 | 21.76 |

Occupancy IoU improved in 141 out of 148 scenes.

These results are from our original validation experiments. The final method was selected based on validation performance, and the cleaned version of the code has not been rerun on the full dataset.

## Files

| File | Description |
|---|---|
| `alignment.py` | Coordinate transformations and alignment |
| `voxel_grid.py` | Voxel grid operations |
| `fusion.py` | Hard-label fusion |
| `probability.py` | Probability-based fusion |
| `load_data.py` | Data loading |
| `main.py` | Main fusion pipeline |
| `evaluate.py` | Evaluation metrics |
| `visualize.py` | Visualization |
| `validation*.py` | Validation experiments |
| `group_validation.py` | History and regional analysis |
| `aggregate_validation.py` | Aggregation and statistics |
| `experiments/visibility.py` | Occlusion estimation |

## References

This project builds on [SurroundOcc](https://github.com/weiyithu/SurroundOcc) and uses the nuScenes dataset. See the original SurroundOcc repository for its paper, installation instructions and license.