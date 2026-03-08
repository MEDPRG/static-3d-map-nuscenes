import os
import argparse
import numpy as np
import open3d as o3d
from tqdm import tqdm

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud

from utils_nuscenes import lidar_sample_tokens_in_scene, get_ego_and_calib, ensure_dir

"""
Goal: transform every LiDAR frame into a common coordinate system (usually “global/world”) 
and stack them together along the trajectory.
So instead of “one scan at a time”, i will get one big cloud representing everything the car saw.

For each frame, I load the point cloud in the LiDAR coordinate system, 
filter points by range to remove near-ego noise and reduce computation, 
then apply the calibration and ego pose transforms. The math is 
Pglobal=Tglobal_ego Tego_lidar Plidar using homogeneous coordinates. I store all transformed points and also store
a frame index per point. 
Finally, I save the aggregated point cloud as a PCD file, 
and save frame IDs separately as a NumPy file because PCD doesn’t standardize custom per-point fields.
"""

def aggregate_scene_lidar_to_global(nusc, scene_name=None, scene_token=None,
                                   max_frames=None, min_range=1.0, max_range=80.0):
    # pick scene
    if scene_token is None:
        if scene_name is None:
            scene = nusc.scene[0]
        else:
            scene = next(s for s in nusc.scene if s["name"] == scene_name)
    else:
        scene = nusc.get("scene", scene_token)

    sample_tokens, lidar_sd_tokens = lidar_sample_tokens_in_scene(nusc, scene)

    if max_frames is not None:
        sample_tokens = sample_tokens[:max_frames]
        lidar_sd_tokens = lidar_sd_tokens[:max_frames]

    all_xyz = []
    all_frame = []

    for frame_idx, sd_tok in enumerate(tqdm(lidar_sd_tokens, desc="Aggregating LiDAR")):
        # load lidar points in sensor frame
        sd = nusc.get("sample_data", sd_tok)
        lidar_path = os.path.join(nusc.dataroot, sd["filename"])
        pc = LidarPointCloud.from_file(lidar_path)
        pts = pc.points[:3, :].T  # (N,3)

        # range gating (helps speed + removes near-ego artifacts)
        r = np.linalg.norm(pts[:, :2], axis=1)
        keep = (r >= min_range) & (r <= max_range)
        pts = pts[keep]

        # transforms
        T_ego_lidar, T_global_ego, _ = get_ego_and_calib(nusc, sd_tok)

        # p_global = T_global_ego * T_ego_lidar * p_lidar
        pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)  # (N,4)
        pts_ego = (T_ego_lidar @ pts_h.T).T
        pts_global = (T_global_ego @ pts_ego.T).T[:, :3]

        all_xyz.append(pts_global.astype(np.float32))
        all_frame.append(np.full((pts_global.shape[0],), frame_idx, dtype=np.int32))

    xyz = np.concatenate(all_xyz, axis=0)
    frame_id = np.concatenate(all_frame, axis=0)

    return scene, xyz, frame_id

def save_pcd_with_frame_ids(out_pcd, xyz, frame_id, voxel_down=None):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))

    if voxel_down is not None and voxel_down > 0:
        pcd = pcd.voxel_down_sample(voxel_size=voxel_down)

    o3d.io.write_point_cloud(out_pcd, pcd, write_ascii=False)

    # Save frame_id separately (Open3D PCD doesn't standardize custom fields nicely)
    np.save(out_pcd.replace(".pcd", "_frame_id.npy"), frame_id)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True, help="nuScenes dataroot folder")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--scene_name", default=None)
    ap.add_argument("--scene_token", default=None)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--min_range", type=float, default=1.0)
    ap.add_argument("--max_range", type=float, default=80.0)
    ap.add_argument("--voxel_down", type=float, default=0.0, help="optional downsample for saving")
    ap.add_argument("--out_dir", default="../outputs")
    args = ap.parse_args()

    ensure_dir(args.out_dir)
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)

    scene, xyz, frame_id = aggregate_scene_lidar_to_global(
        nusc,
        scene_name=args.scene_name,
        scene_token=args.scene_token,
        max_frames=args.max_frames,
        min_range=args.min_range,
        max_range=args.max_range
    )

    out_pcd = os.path.join(args.out_dir, f"{scene['name']}_agg_global.pcd")
    save_pcd_with_frame_ids(out_pcd, xyz, frame_id, voxel_down=(args.voxel_down if args.voxel_down > 0 else None))

    print("\nSaved:")
    print(" -", out_pcd)
    print(" -", out_pcd.replace(".pcd", "_frame_id.npy"))
    print("Total points (pre-save downsample):", xyz.shape[0])

if __name__ == "__main__":
    main()
