import os
import argparse
import numpy as np
import open3d as o3d
from tqdm import tqdm

"""
from that aggregated map, remove points that belong to dynamic objects.

I voxelize points into a 3D grid, group points by voxel using a hashed key, 
and for each voxel I count how many unique frames it appears in. 
Static structures persist across many frames, while dynamic objects appear only briefly. 
I keep voxels that exceed thresholds for unique frames, persistence ratio, and point count, 
then save the remaining points as a static point cloud.
"""
def voxel_key(points, voxel_size):
    """
    Map each point to integer voxel coordinates.
    """
    return np.floor(points / voxel_size).astype(np.int32)

def filter_by_voxel_persistence(xyz, frame_id, voxel_size=0.3,
                               min_unique_frames=4, min_persistence=0.05,
                               min_points_per_voxel=10):
    """
    Returns mask_keep over points.
    """
    assert xyz.shape[0] == frame_id.shape[0]
    total_frames = int(frame_id.max()) + 1

    vk = voxel_key(xyz, voxel_size)
    # hash voxel coords to 1D keys for grouping
    # (use large primes; good enough for typical coordinate ranges)
    key = (vk[:, 0].astype(np.int64) * 73856093) ^ (vk[:, 1].astype(np.int64) * 19349663) ^ (vk[:, 2].astype(np.int64) * 83492791)

    # sort by voxel key
    order = np.argsort(key)
    key_s = key[order]
    frame_s = frame_id[order]

    # find group boundaries
    boundaries = np.where(np.diff(key_s) != 0)[0] + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, key_s.shape[0]]

    keep_voxel = np.zeros((starts.shape[0],), dtype=bool)

    for i, (s, e) in enumerate(tqdm(list(zip(starts, ends)), desc="Voxel persistence")):
        frames = frame_s[s:e]
        unique_frames = np.unique(frames).shape[0]
        persistence = unique_frames / max(total_frames, 1)
        count = e - s

        keep_voxel[i] = (
            (unique_frames >= min_unique_frames) and
            (persistence >= min_persistence) and
            (count >= min_points_per_voxel)
        )

    # expand voxel decisions back to points
    keep_mask_sorted = np.zeros_like(key_s, dtype=bool)
    for i, (s, e) in enumerate(zip(starts, ends)):
        if keep_voxel[i]:
            keep_mask_sorted[s:e] = True

    keep_mask = np.zeros_like(keep_mask_sorted)
    keep_mask[order] = keep_mask_sorted
    return keep_mask

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_pcd", required=True)
    ap.add_argument("--frame_id_npy", required=True)
    ap.add_argument("--voxel_size", type=float, default=0.3)
    ap.add_argument("--min_unique_frames", type=int, default=4)
    ap.add_argument("--min_persistence", type=float, default=0.05)
    ap.add_argument("--min_points_per_voxel", type=int, default=10)
    ap.add_argument("--out_pcd", required=True)
    args = ap.parse_args()

    pcd = o3d.io.read_point_cloud(args.in_pcd)
    xyz = np.asarray(pcd.points).astype(np.float32)
    frame_id = np.load(args.frame_id_npy).astype(np.int32)

    # If you downsampled before saving aggregated cloud, frame_id size may mismatch.
    # Best practice: do NOT downsample in 01_aggregate_map OR regenerate frame_id for downsampled cloud.
    if xyz.shape[0] != frame_id.shape[0]:
        raise ValueError(
            f"Mismatch: points={xyz.shape[0]} vs frame_id={frame_id.shape[0]}. "
            "Tip: run 01_aggregate_map.py with --voxel_down 0."
        )

    keep = filter_by_voxel_persistence(
        xyz, frame_id,
        voxel_size=args.voxel_size,
        min_unique_frames=args.min_unique_frames,
        min_persistence=args.min_persistence,
        min_points_per_voxel=args.min_points_per_voxel
    )

    xyz_static = xyz[keep]
    pcd_static = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz_static))
    o3d.io.write_point_cloud(args.out_pcd, pcd_static, write_ascii=False)

    print("\nSaved:", args.out_pcd)
    print("Kept points:", xyz_static.shape[0], "/", xyz.shape[0])

if __name__ == "__main__":
    main()
