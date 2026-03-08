import os
from pathlib import Path
import numpy as np
import open3d as o3d
import imageio
from PIL import Image, ImageDraw, ImageFont

from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion


# -----------------------------
# CONFIG (EDIT THESE IF NEEDED)
# -----------------------------
VERSION = "v1.0-mini"

# IMPORTANT: this must be the folder that contains:
#   samples/, sweeps/, maps/, and the metadata folder v1.0-mini/
DATAROOT = r"C:\Users\Mohammed El Amine\OneDrive - Eotvos Lorand Tudomanyegyetem Informatikai Kar\Desktop\Data_Moving_Filtring\data\v1.0-mini"

# From your printed list:
# 1 scene-0103 | location: boston-seaport
SCENE_INDEX = 6
SCENE_NAME  = "scene-0916"

# Project paths
ROOT = Path(__file__).resolve().parents[1]     # project root
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# Video output
OUT_VIDEO = str(OUT_DIR / f"vid_{SCENE_NAME}_cam_front_tripanel.mp4")

# Video settings
FPS = 8
WIDTH = 960          # each panel width (final width = 3*WIDTH)
HEIGHT = 540         # each panel height

# Smoothness: render more frames than samples (slow down)
SPEED_FACTOR = 2.0   # 2.0 = smoother/slower

# View tuning on top of true CAM_FRONT pose (in CAMERA frame)
CAM_LIFT_M = 1.0        # raise camera (meters)
CAM_BACK_M = 1.0        # move camera backward (meters)
PITCH_DOWN_DEG = 8.0    # pitch down to see more road

# If you ever get blank frames, slightly increase this:
# (it helps Open3D keep geometry visible)
EXTRA_ZOOM_SAFETY = 1.0


# -----------------------------
# Helpers
# -----------------------------
def rot_x(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s,  c]], dtype=float)


def apply_camera_rig_offset(T_WC: np.ndarray,
                            lift_m: float,
                            back_m: float,
                            pitch_down_deg: float) -> np.ndarray:
    """
    Apply a virtual rig transform in the CAMERA coordinate frame.

    nuScenes camera coordinates (OpenCV-like):
      x right, y down, z forward

    So:
      - lifting up  => negative y
      - moving back => negative z
      - pitch down  => rotation about x axis (positive angle)
    """
    T_cam = np.eye(4, dtype=float)
    T_cam[:3, :3] = rot_x(pitch_down_deg)
    T_cam[:3, 3] = np.array([0.0, -lift_m, -back_m], dtype=float)
    return T_WC @ T_cam


def resample_nearest(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Nearest-neighbor resampling for per-sample parameters."""
    if len(arr) <= 1 or target_len <= len(arr):
        return arr
    idx = np.linspace(0, len(arr) - 1, target_len)
    idx = np.round(idx).astype(int)
    return arr[idx]


def pick_cloud(stem: str) -> str:
    """
    In outputs/, pick existing cloud for stem: try .ply then .pcd.
    """
    ply = OUT_DIR / f"{stem}.ply"
    pcd = OUT_DIR / f"{stem}.pcd"
    if ply.exists():
        return str(ply)
    if pcd.exists():
        return str(pcd)
    raise FileNotFoundError(f"Missing both:\n  {ply}\n  {pcd}")


def get_camfront_params_per_sample(nusc: NuScenes, scene_index: int):
    """
    For each sample in the scene, collect:
      - K (3x3 intrinsics)
      - T_WC (camera->world pose)
      - orig image width/height (for intrinsics scaling)
    """
    scene = nusc.scene[scene_index]
    sample_token = scene["first_sample_token"]

    Ks = []
    T_WCs = []
    orig_sizes = []

    while sample_token:
        sample = nusc.get("sample", sample_token)

        cam_token = sample["data"]["CAM_FRONT"]
        sd = nusc.get("sample_data", cam_token)
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        ego = nusc.get("ego_pose", sd["ego_pose_token"])

        # Intrinsics
        K = np.array(cs["camera_intrinsic"], dtype=float)

        # Camera -> Ego
        R_CE = Quaternion(cs["rotation"]).rotation_matrix
        t_CE = np.array(cs["translation"], dtype=float)

        # Ego -> World
        R_EW = Quaternion(ego["rotation"]).rotation_matrix
        t_EW = np.array(ego["translation"], dtype=float)

        # Camera -> World
        R_CW = R_EW @ R_CE
        t_CW = R_EW @ t_CE + t_EW

        T_WC = np.eye(4, dtype=float)
        T_WC[:3, :3] = R_CW
        T_WC[:3, 3] = t_CW

        # Image size for scaling intrinsics to render resolution
        img_path = os.path.join(nusc.dataroot, sd["filename"])
        with Image.open(img_path) as im:
            orig_w, orig_h = im.size

        Ks.append(K)
        T_WCs.append(T_WC)
        orig_sizes.append((orig_w, orig_h))

        sample_token = sample["next"]

    return (np.array(Ks, dtype=float),
            np.array(T_WCs, dtype=float),
            np.array(orig_sizes, dtype=int))


def set_open3d_camera(ctr,
                      K: np.ndarray,
                      T_CW: np.ndarray,
                      render_w: int,
                      render_h: int,
                      orig_w: int,
                      orig_h: int):
    """
    Open3D pinhole parameters:
      - intrinsic must match render resolution
      - extrinsic is world->camera
    """
    sx = render_w / float(orig_w)
    sy = render_h / float(orig_h)

    fx = K[0, 0] * sx
    fy = K[1, 1] * sy
    cx = K[0, 2] * sx
    cy = K[1, 2] * sy

    intrinsic = o3d.camera.PinholeCameraIntrinsic(render_w, render_h, fx, fy, cx, cy)

    params = o3d.camera.PinholeCameraParameters()
    params.intrinsic = intrinsic
    params.extrinsic = T_CW

    ctr.convert_from_pinhole_camera_parameters(params, allow_arbitrary=True)


def make_visualizer(pcd: o3d.geometry.PointCloud, width: int, height: int):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)
    vis.add_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()

    # IMPORTANT: fit view once to prevent blank frames in headless mode
    vis.reset_view_point(True)
    vis.poll_events()
    vis.update_renderer()

    return vis, vis.get_view_control()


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
    # Use your pipeline naming in outputs/
    cloud1 = pick_cloud(f"{SCENE_NAME}_agg_global")
    cloud2 = pick_cloud(f"{SCENE_NAME}_static")
    cloud3 = pick_cloud(f"{SCENE_NAME}_static_colored")

    print("[INFO] Clouds:")
    print("  Task1:", cloud1)
    print("  Task2:", cloud2)
    print("  Task3:", cloud3)

    # Load point clouds
    pcd1 = o3d.io.read_point_cloud(cloud1)
    pcd2 = o3d.io.read_point_cloud(cloud2)
    pcd3 = o3d.io.read_point_cloud(cloud3)

    n1 = np.asarray(pcd1.points).shape[0]
    n2 = np.asarray(pcd2.points).shape[0]
    n3 = np.asarray(pcd3.points).shape[0]
    print(f"[INFO] Points: task1={n1}, task2={n2}, task3={n3}")
    if min(n1, n2, n3) == 0:
        raise RuntimeError("One of the point clouds is empty. Check outputs filenames and generation steps.")

    # Load nuScenes
    nusc = NuScenes(version=VERSION, dataroot=DATAROOT, verbose=False)

    # Collect per-sample CAM_FRONT camera parameters
    Ks, T_WCs, orig_sizes = get_camfront_params_per_sample(nusc, SCENE_INDEX)

    base_len = len(Ks)
    target_len = int(base_len * SPEED_FACTOR)

    # Resample camera params to the same number of frames
    Ks_s = resample_nearest(Ks, target_len)
    T_WCs_s = resample_nearest(T_WCs, target_len)
    sizes_s = resample_nearest(orig_sizes, target_len)

    NUM_FRAMES = target_len
    print(f"[INFO] CAM_FRONT samples: {base_len} | Video frames: {NUM_FRAMES} | FPS: {FPS}")

    # Create three headless visualizers
    vis1, ctr1 = make_visualizer(pcd1, WIDTH, HEIGHT)
    vis2, ctr2 = make_visualizer(pcd2, WIDTH, HEIGHT)
    vis3, ctr3 = make_visualizer(pcd3, WIDTH, HEIGHT)

    # Writer (requires pip install imageio[ffmpeg])
    writer = imageio.get_writer(OUT_VIDEO, fps=FPS, format="ffmpeg")

    print("[INFO] Rendering CAM_FRONT side-by-side ...")
    for i in range(NUM_FRAMES):
        K = Ks_s[i]
        T_WC = T_WCs_s[i]
        orig_w, orig_h = int(sizes_s[i][0]), int(sizes_s[i][1])

        # Apply virtual rig offsets (lift/back/pitch)
        T_WC_mod = apply_camera_rig_offset(
            T_WC,
            lift_m=CAM_LIFT_M,
            back_m=CAM_BACK_M,
            pitch_down_deg=PITCH_DOWN_DEG
        )

        # Open3D needs world->camera
        T_CW_mod = np.linalg.inv(T_WC_mod)

        # Apply same camera to all panels
        set_open3d_camera(ctr1, K, T_CW_mod, WIDTH, HEIGHT, orig_w, orig_h)
        set_open3d_camera(ctr2, K, T_CW_mod, WIDTH, HEIGHT, orig_w, orig_h)
        set_open3d_camera(ctr3, K, T_CW_mod, WIDTH, HEIGHT, orig_w, orig_h)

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
