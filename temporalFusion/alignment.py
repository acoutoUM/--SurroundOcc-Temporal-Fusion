import numpy as np
from pyquaternion import Quaternion
from nuscenes.utils.geometry_utils import transform_matrix

# The nuScenes calibrated_sensor records contain the translation
# and rotation of the LiDAR relative to the vehicle (T_ego_lidar).
# The ego_pose records contain the translation and rotation of
# the vehicle relative to the global frame (T_global_ego).
#
# Multiplying these transformation matrices gives the
# transformation from the LiDAR frame to the global frame:
#
# T_global_lidar = T_global_ego @ T_ego_lidar
#
# Taking the inverse of a transformation matrix reverses
# the direction of the transformation:
#
# T_ba = inv(T_ab)
#
# Combining these properties gives the transformation needed
# to align the previous 3D occupancy prediction with the
# current prediction's LiDAR coordinate frame:
#
# T_prev_to_curr = inv(T_global_curr) @ T_global_prev

# Convert pose to a transformation matrix
def pose_to_transform (pose):
    translation = np.array(pose["translation"])
    rotation = Quaternion(pose["rotation"])

    T = transform_matrix(translation, rotation)
    return T

# Get the Lidar to Ego to Global and combine
def lidar_to_global(calibratedSensor, egoPose):

    T_ego_lidar = pose_to_transform(calibratedSensor)
    T_global_ego = pose_to_transform(egoPose)

    T_global_lidar = T_global_ego @ T_ego_lidar

    return T_global_lidar

#Calculate the transformation from the previous LiDAR frame to the current LiDAR frame
def relative_transform(T_prev, T_curr):
    T_prev_to_curr = np.linalg.inv(T_curr) @ T_prev

    return T_prev_to_curr

# Transform points using transformation matrix
def transform_points(points, T):
    R = T[:3, :3]
    t = T[:3, 3]

    return points @ R.T + t

# Transform voxel coordinates while preserving semantic class
def transform_prediction(prediction, T):
    aligned = prediction.astype(float)
    aligned[:, :3] = transform_points(prediction[:, :3], T)

    return aligned

# Align previous occupancy prediction and current LiDAR frame
def align_prediction(prediction, prevCalib, prevPose,
                     currCalib, currPose):
    T_prev = lidar_to_global(prevCalib, prevPose)
    T_curr = lidar_to_global(currCalib, currPose)

    T_relative = relative_transform(T_prev, T_curr)
    aligned = transform_prediction(prediction, T_relative)

    return aligned