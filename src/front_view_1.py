import os
from pathlib import Path
import numpy as np
import open3d as o3d
import imageio
from PIL import Image, ImageDraw, ImageFont

from nuscenes.nuscenes import NuScenes


# ============================================================
# CONFIG (EDIT THESE ONLY)
# ============================================================
VERSION = "v1.0-mini"

# IMPORTANT: dataroot must be the folder that contains:
#   samples/, sweeps/, maps/, and the metadata folder v1.0-mini/
DATAROOT = r"C:\Users\Mohammed El Amine\OneDrive - Eotvos Lorand Tudomanyegyetem Informatikai Kar\Desktop\Data_Moving_Filtring\data\v1.0-mini"

# Choose Boston scene. From your list:
# 1 scene-0103 | location: boston-seaport
SCENE_INDEX = 6
SCENE_NAME  = "scene-0916"

# Output video path
ROOT = Path(__file__).resolve().parents[1]     # project root
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

OUT_VIDEO = str(OUT_DIR / f"vid_{SCENE_NAME}_front_follow_tripanel.mp4")

# Video settings
FPS = 10
WIDTH  = 640
HEIGHT = 360

# Camera behavior (front-follow)
CAM_HEIGHT = 1.8         # IMPORTANT: > 0 to avoid being inside the cloud/ground
LOOKAHEAD_DIST = 15.0    # how far to look in front of the car
ZOOM = 0.08              # IMPORTANT: never 0.0 (causes blank frames)
UP = [0.0, 0.0, 1.0]     # Z-up (nuScenes global is z-up)

# Smoothness
INTERPOLATE_TRAJ = True
SPEED_FACTOR = 2.0       # 2.0 means more frames (slower camera movement)
LOOKAT_Z_OFFSET = 0.5    # lift lookat slightly above ground

# ============================================================
# Helpers
# ============================================================
def pick_cloud_file(stem: str) -> str:
    """
    Return existing cloud file path for stem from outputs, trying .ply then .pcd
    """
    ply = OUT_DIR / f"{stem}.ply"
    pcd = OUT_DIR / f"{stem}.pcd"
    if ply.exists():
        return str(ply)
    if pcd.exists():
        return str(pcd)
    raise FileNotFoundError(f"Missing both:\n  {ply}\n  {pcd}")

def interpolate_positions(pos: np.ndarray, target_len: int) -> np.ndarray:
    if len(pos) <= 1 or target_len <= len(pos):
        return pos
    t_src = np.linspace(0.0, 1.0, len(pos))
    t_dst = np.linspace(0.0, 1.0, target_len)
    out = np.zeros((target_len, 3), dtype=float)
    for k in range(3):
        out[:, k] = np.interp(t_dst, t_src, pos[:, k])
    return out

def get_ego_positions_from_lidar(nusc: NuScenes, scene_index: int) -> np.ndarray:
    """
    Ego positions (x,y,z) for each sample using LIDAR_TOP timing.
    """
    scene = nusc.scene[scene_index]
    token = scene["first_sample_token"]
    positions = []

    while token:
        sample = nusc.get("sample", token)
        lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        ego = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
        positions.append(np.array(ego["translation"], dtype=float))
        token = sample["next"]

    return np.array(positions)

def make_visualizer(pcd: o3d.geometry.PointCloud, width: int, height: int):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)
    vis.add_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()

    ctr = vis.get_view_control()
    ctr.set_up(UP)
    ctr.set_zoom(ZOOM)

    # IMPORTANT: fit view once (prevents blank frames)
    vis.reset_view_point(True)
    vis.poll_events()
    vis.update_renderer()

    return vis, ctr

def capture_frame(vis: o3d.visualization.Visualizer) -> np.ndarray:
    img = vis.capture_screen_float_buffer(False)
    return (np.asarray(img) * 255).astype(np.uint8)

def put_label(img: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except:
        font = ImageFont.load_default()

    pad = 6
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.rectangle([0, 0, tw + 2 * pad, th + 2 * pad], fill=(0, 0, 0))
    draw.text((pad, pad), text, fill=(255, 255, 255), font=font)
    return np.array(pil)

def safe_normalize(v: np.ndarray, eps=1e-9) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < eps:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return v / n


# ============================================================
# MAIN
# ============================================================
def main():
    # Locate point clouds (works for .ply or .pcd)
    f1 = pick_cloud_file(f"{SCENE_NAME}_agg_global")
    f2 = pick_cloud_file(f"{SCENE_NAME}_static")
    f3 = pick_cloud_file(f"{SCENE_NAME}_static_colored")

    print("[INFO] Using clouds:")
    print("  Task1:", f1)
    print("  Task2:", f2)
    print("  Task3:", f3)

    pcd1 = o3d.io.read_point_cloud(f1)
    pcd2 = o3d.io.read_point_cloud(f2)
    pcd3 = o3d.io.read_point_cloud(f3)

    n1 = np.asarray(pcd1.points).shape[0]
    n2 = np.asarray(pcd2.points).shape[0]
    n3 = np.asarray(pcd3.points).shape[0]
    print(f"[INFO] Points: task1={n1}, task2={n2}, task3={n3}")
    if min(n1, n2, n3) == 0:
        raise RuntimeError("One of the point clouds has 0 points. Check your outputs folder / filenames.")

    # Load nuScenes + ego trajectory
    nusc = NuScenes(version=VERSION, dataroot=DATAROOT, verbose=False)
    ego = get_ego_positions_from_lidar(nusc, SCENE_INDEX)

    base_len = len(ego)
    target_len = int(base_len * SPEED_FACTOR)

    traj = interpolate_positions(ego, target_len) if INTERPOLATE_TRAJ else ego
    NUM_FRAMES = len(traj)

    print(f"[INFO] Ego samples: {base_len} | Video frames: {NUM_FRAMES} | FPS: {FPS}")

    # Create visualizers
    vis1, ctr1 = make_visualizer(pcd1, WIDTH, HEIGHT)
    vis2, ctr2 = make_visualizer(pcd2, WIDTH, HEIGHT)
    vis3, ctr3 = make_visualizer(pcd3, WIDTH, HEIGHT)

    # Video writer (requires imageio[ffmpeg])
    writer = imageio.get_writer(OUT_VIDEO, fps=FPS, format="ffmpeg")

    print("[INFO] Rendering front-follow tripanel video ...")

    for i in range(NUM_FRAMES):
        p = traj[i].copy()
        p[2] = CAM_HEIGHT

        # estimate forward direction from trajectory tangent
        if i < NUM_FRAMES - 1:
            d = traj[i + 1] - traj[i]
        else:
            d = traj[i] - traj[i - 1]
        d[2] = 0.0
        forward = safe_normalize(d)

        lookat = traj[i] + LOOKAHEAD_DIST * forward
        lookat[2] += LOOKAT_Z_OFFSET

        eye = p
        # IMPORTANT: Open3D expects "front" to be the direction from lookat toward camera (eye-lookat)
        front = safe_normalize(eye - lookat)

        for ctr in (ctr1, ctr2, ctr3):
            ctr.set_lookat(lookat.tolist())
            ctr.set_front(front.tolist())
            ctr.set_up(UP)
            ctr.set_zoom(ZOOM)

        vis1.poll_events(); vis1.update_renderer()
        vis2.poll_events(); vis2.update_renderer()
        vis3.poll_events(); vis3.update_renderer()

        f1 = put_label(capture_frame(vis1), "Task 1: Aggregated")
        f2 = put_label(capture_frame(vis2), "Task 2: Static Filtered")
        f3 = put_label(capture_frame(vis3), "Task 3: Colored Static")

        stitched = np.concatenate([f1, f2, f3], axis=1)
        writer.append_data(stitched)

        if i % max(1, NUM_FRAMES // 10) == 0:
            print(f"[INFO] Frame {i}/{NUM_FRAMES}")

    writer.close()

    vis1.destroy_window()
    vis2.destroy_window()
    vis3.destroy_window()

    print(f"[DONE] Saved video: {OUT_VIDEO}")


if __name__ == "__main__":
    main()
