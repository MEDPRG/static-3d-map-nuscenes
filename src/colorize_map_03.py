import os
import argparse
import numpy as np
import open3d as o3d
import cv2 as cv
from tqdm import tqdm

from nuscenes.nuscenes import NuScenes

from utils_nuscenes import (
    lidar_sample_tokens_in_scene,
    get_ego_and_calib,
    inv_transform,
    ensure_dir,
)

"""
Take my final static point cloud and assign RGB color by projecting 3D points into camera images using calibration.

static global LiDAR point cloud and assigns RGB colors using nuScenes camera images. 
For each time frame, I transform global points into the ego frame, then into each camera frame using extrinsics, 
keep only points in front of the camera, and project them to pixels using the intrinsic matrix. 
If the projected pixel lies inside the image, I sample the pixel color and assign it to the corresponding 3D point. 
I repeat across the 6 cameras and multiple frames, processing only points not yet colored for speed, 
and assign gray to any remaining points.
"""
CAM_NAMES = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
]

def project_points(K, pts_cam):
    """
    pts_cam: (N,3) in camera frame.
    Returns (u,v,z)
    """
    x = pts_cam[:, 0]
    y = pts_cam[:, 1]
    z = pts_cam[:, 2]
    eps = 1e-6
    z_safe = np.maximum(z, eps)
    u = (K[0, 0] * (x / z_safe)) + K[0, 2]
    v = (K[1, 1] * (y / z_safe)) + K[1, 2]
    return u, v, z

def colorize_static_map(nusc, scene, xyz_global, max_frames=None):
    # Build sample list
    sample_tokens, _ = lidar_sample_tokens_in_scene(nusc, scene)
    if max_frames is not None:
        sample_tokens = sample_tokens[:max_frames]

    # Prepare output color array
    colors = np.full((xyz_global.shape[0], 3), -1, dtype=np.int32)  # -1 means uncolored

    # For speed, use a simple strategy:
    # For each frame, try to color points that are still uncolored.
    uncolored_idx = np.where(colors[:, 0] < 0)[0]

    for t, sample_tok in enumerate(tqdm(sample_tokens, desc="Colorizing frames")):
        if uncolored_idx.size == 0:
            break

        sample = nusc.get("sample", sample_tok)

        # Get ego pose at this time (we use lidar sample_data ego pose as reference)
        lidar_sd_tok = sample["data"]["LIDAR_TOP"]
        _, T_global_ego, _ = get_ego_and_calib(nusc, lidar_sd_tok)
        T_ego_global = inv_transform(T_global_ego)

        # Transform remaining points to ego(t)
        pts_g = xyz_global[uncolored_idx]
        pts_g_h = np.c_[pts_g, np.ones((pts_g.shape[0], 1))]
        pts_ego = (T_ego_global @ pts_g_h.T).T[:, :3]

        # Try each camera for this frame
        colored_this_frame = np.zeros((pts_ego.shape[0],), dtype=bool)

        for cam_name in CAM_NAMES:
            cam_sd_tok = sample["data"][cam_name]
            T_ego_cam, _, cam_sd = get_ego_and_calib(nusc, cam_sd_tok)  # cam -> ego
            T_cam_ego = inv_transform(T_ego_cam)

            # ego -> cam
            pts_ego_h = np.c_[pts_ego, np.ones((pts_ego.shape[0], 1))]
            pts_cam = (T_cam_ego @ pts_ego_h.T).T[:, :3]

            # keep points in front of camera
            in_front = pts_cam[:, 2] > 0.5  # 0.5m
            if not np.any(in_front):
                continue

            K = np.array(nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])["camera_intrinsic"], dtype=np.float64)
            img_path = os.path.join(nusc.dataroot, cam_sd["filename"])
            img = cv.imread(img_path, cv.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]

            u, v, z = project_points(K, pts_cam)
            u = u.astype(np.int32)
            v = v.astype(np.int32)

            inside = in_front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if not np.any(inside):
                continue

            # Only assign colors where not already colored (by earlier camera in same frame)
            assign = inside & (~colored_this_frame)
            if not np.any(assign):
                continue

            bgr = img[v[assign], u[assign], :]  # (M,3) BGR
            rgb = bgr[:, ::-1]  # RGB

            # write back to global color array
            global_assign_idx = uncolored_idx[assign]
            colors[global_assign_idx] = rgb.astype(np.int32)
            colored_this_frame[assign] = True

        # update uncolored list
        uncolored_idx = np.where(colors[:, 0] < 0)[0]

    # fallback: set remaining uncolored points to gray
    missing = np.where(colors[:, 0] < 0)[0]
    if missing.size > 0:
        colors[missing] = np.array([128, 128, 128], dtype=np.int32)

    return colors.astype(np.uint8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--scene_name", default=None)
    ap.add_argument("--scene_token", default=None)
    ap.add_argument("--in_pcd", required=True, help="static global pcd from step 2")
    ap.add_argument("--out_pcd", required=True)
    ap.add_argument("--max_frames", type=int, default=None)
    args = ap.parse_args()

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)

    # pick scene
    if args.scene_token is None:
        if args.scene_name is None:
            scene = nusc.scene[0]
        else:
            scene = next(s for s in nusc.scene if s["name"] == args.scene_name)
    else:
        scene = nusc.get("scene", args.scene_token)

    pcd = o3d.io.read_point_cloud(args.in_pcd)
    xyz_global = np.asarray(pcd.points).astype(np.float32)

    colors = colorize_static_map(nusc, scene, xyz_global, max_frames=args.max_frames)

    pcd_col = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz_global))
    pcd_col.colors = o3d.utility.Vector3dVector(colors.astype(np.float32) / 255.0)

    o3d.io.write_point_cloud(args.out_pcd, pcd_col, write_ascii=False)
    print("\nSaved colored map:", args.out_pcd)

if __name__ == "__main__":
    main()
