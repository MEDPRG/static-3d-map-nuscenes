import os
import imageio
import numpy as np
import open3d as o3d
from pathlib import Path
from nuscenes.nuscenes import NuScenes
from PIL import Image, ImageDraw, ImageFont



# -----------------------------
# CONFIG
# -----------------------------
VERSION = "v1.0-mini"
DATAROOT = r"C:\Users\Mohammed El Amine\OneDrive - Eotvos Lorand Tudomanyegyetem Informatikai Kar\Desktop\Data_Moving_Filtring\data\v1.0-mini"

SCENE_INDEX = 6              # index 1 -> scene-0103 (boston-seaport)
SCENE_NAME  = "scene-0916"

ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs"

def pick_cloud(stem):
    ply = OUT / f"{stem}.ply"
    pcd = OUT / f"{stem}.pcd"
    if ply.exists(): return str(ply)
    if pcd.exists(): return str(pcd)
    raise FileNotFoundError(f"Missing both {ply} and {pcd}")

PLY_TASK1 = pick_cloud(f"{SCENE_NAME}_agg_global")
PLY_TASK2 = pick_cloud(f"{SCENE_NAME}_static")
PLY_TASK3 = pick_cloud(f"{SCENE_NAME}_static_colored")

OUT_VIDEO = str(OUT / f"vid_{SCENE_NAME}_follow_topdown.mp4")


# Video settings
FPS = 5

# Each panel resolution (final video width will be 3x this)
# For a clean standard widescreen output: 3 * 640 = 1920 width
WIDTH = 680
HEIGHT = 400

# Camera behavior
# Zoom: larger => closer. For top-down, smaller zoom shows larger area.
ZOOM = 0.09 #0.01

# Looking slightly above ground helps (many points are on ground plane)
LOOKAT_Z_OFFSET = 1.5

# Top-down camera configuration
# front = looking direction, up = vertical direction on the screen
TOPDOWN_FRONT = [0.0, 0.0, -1.0]
TOPDOWN_UP = [0.0, 1.0, 0.0]

# Trajectory sampling
# If True: interpolate ego positions to get smoother video than keyframes only.
INTERPOLATE_TRAJ = True

# Controls how fast the camera moves along the trajectory:
# - 1.0 = one video frame per ego sample (no slow-down)
# - 2.0 = slower (more frames between samples)
# - 0.5 = faster (skips samples)
SPEED_FACTOR = 2.0  # recommended 1.5 to 3.0 for nice tracking


# -----------------------------
# Ego trajectory from nuScenes
# -----------------------------
def get_ego_positions(nusc: NuScenes, scene_index: int):
    """
    Returns ego positions (x,y,z) for each sample in the scene using LIDAR_TOP timing.
    """
    scene = nusc.scene[scene_index]
    sample_token = scene["first_sample_token"]
    positions = []

    while sample_token != "":
        sample = nusc.get("sample", sample_token)
        sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        ego = nusc.get("ego_pose", sd["ego_pose_token"])
        positions.append(np.array(ego["translation"], dtype=float))
        sample_token = sample["next"]

    return np.array(positions)  # shape (T, 3)


def interpolate_positions(pos: np.ndarray, target_len: int) -> np.ndarray:
    """
    Linear interpolation of trajectory positions to a target number of frames.
    """
    if len(pos) <= 1 or target_len <= len(pos):
        return pos

    t_src = np.linspace(0.0, 1.0, len(pos))
    t_dst = np.linspace(0.0, 1.0, target_len)

    out = np.zeros((target_len, 3), dtype=float)
    for k in range(3):
        out[:, k] = np.interp(t_dst, t_src, pos[:, k])
    return out


# -----------------------------
# UTIL: create a headless visualizer for a point cloud
# -----------------------------
def make_visualizer(pcd: o3d.geometry.PointCloud, width: int, height: int):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)

    vis.add_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()

    ctr = vis.get_view_control()

    # Set a stable top-down view (front/up fixed); only lookat moves along trajectory
    ctr.set_up(TOPDOWN_UP)
    ctr.set_front(TOPDOWN_FRONT)
    ctr.set_zoom(ZOOM)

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


# -----------------------------
# MAIN
# -----------------------------
def main():
    # Load point clouds
    pcd1 = o3d.io.read_point_cloud(PLY_TASK1)
    pcd2 = o3d.io.read_point_cloud(PLY_TASK2)
    pcd3 = o3d.io.read_point_cloud(PLY_TASK3)

    # Load nuScenes and ego trajectory
    nusc = NuScenes(version=VERSION, dataroot=DATAROOT, verbose=False)
    ego_positions = get_ego_positions(nusc, SCENE_INDEX)  # (T, 3)

    # Decide how many video frames to render
    base_len = len(ego_positions)
    target_len = int(base_len * SPEED_FACTOR)
    if INTERPOLATE_TRAJ:
        traj = interpolate_positions(ego_positions, target_len)
    else:
        # If no interpolation: repeat positions to slow down
        reps = int(np.ceil(SPEED_FACTOR))
        traj = np.repeat(ego_positions, reps, axis=0)

    NUM_FRAMES = len(traj)
    print(f"[INFO] Ego samples: {base_len} | Video frames: {NUM_FRAMES} | FPS: {FPS}")

    # Create three headless visualizers
    vis1, ctr1 = make_visualizer(pcd1, WIDTH, HEIGHT)
    vis2, ctr2 = make_visualizer(pcd2, WIDTH, HEIGHT)
    vis3, ctr3 = make_visualizer(pcd3, WIDTH, HEIGHT)

    # Writer (ffmpeg)
    writer = imageio.get_writer(OUT_VIDEO, fps=FPS, format="ffmpeg")

    print("[INFO] Rendering side-by-side top-down follow trajectory...")
    for i in range(NUM_FRAMES):
        look = traj[i].copy()
        look[2] += LOOKAT_Z_OFFSET

        # Move lookat to follow car trajectory (same for all panels)
        ctr1.set_lookat(look.tolist())
        ctr2.set_lookat(look.tolist())
        ctr3.set_lookat(look.tolist())

        vis1.poll_events(); vis1.update_renderer()
        vis2.poll_events(); vis2.update_renderer()
        vis3.poll_events(); vis3.update_renderer()

        # Capture frames
        f1 = capture_frame(vis1)
        f2 = capture_frame(vis2)
        f3 = capture_frame(vis3)

        # Labels
        f1 = put_label(f1, "Task 1: Aggregated")
        f2 = put_label(f2, "Task 2: Static Filtered")
        f3 = put_label(f3, "Task 3: Colored Static")

        # Stitch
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
