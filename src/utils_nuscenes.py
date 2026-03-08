import os
import numpy as np
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion

"""
This utility file handles nuScenes coordinate transforms. 

make_transform converts quaternion+translation into a 4×4 homogeneous matrix. 
inv_transform computes the rigid inverse efficiently using RT and -RT t.
lidar_sample_tokens_in_scene returns samples in time order and their LiDAR tokens. 
The most important function is get_ego_and_calib: it reads calibrated_sensor and ego_pose records 
and returns the two transforms sensor→ego and ego→global, 
so any sensor point can be mapped to global using
"""

def make_transform(rotation_q, translation_xyz):
    """
    rotation_q: (w, x, y, z) or Quaternion
    translation_xyz: (3,)
    Returns 4x4 homogeneous transform.
    """
    if not isinstance(rotation_q, Quaternion):
        rotation_q = Quaternion(rotation_q)
    T = transform_matrix(translation_xyz, rotation_q, inverse=False)
    return T

def inv_transform(T):
    """Fast inverse of a rigid 4x4 transform."""
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti

def lidar_sample_tokens_in_scene(nusc, scene):
    """
    Returns (sample_tokens, lidar_sd_tokens) in time order for the given scene.
    """
    sample_tokens = []
    lidar_sd_tokens = []
    tok = scene["first_sample_token"]
    while tok:
        sample = nusc.get("sample", tok)
        sample_tokens.append(tok)
        lidar_sd_tokens.append(sample["data"]["LIDAR_TOP"])
        tok = sample["next"]
    return sample_tokens, lidar_sd_tokens

def get_ego_and_calib(nusc, sample_data_token):
    """
    For a given sample_data token (lidar or camera), return:
    - T_ego_sensor: sensor -> ego (calibrated_sensor)
    - T_global_ego: ego -> global (ego_pose)
    """
    sd = nusc.get("sample_data", sample_data_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    ep = nusc.get("ego_pose", sd["ego_pose_token"])

    # sensor -> ego
    T_ego_sensor = make_transform(cs["rotation"], cs["translation"])
    # ego -> global
    T_global_ego = make_transform(ep["rotation"], ep["translation"])
    return T_ego_sensor, T_global_ego, sd

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path
