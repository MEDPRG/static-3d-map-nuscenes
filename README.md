# 🛰️ Annotation-Free Static 3D Map Reconstruction on nuScenes

**LiDAR Aggregation · Moving Object Filtering · Multi-View
Colorization**\
MSc Autonomous Systems -- ELTE University

------------------------------------------------------------------------

## 📌 Overview

This project implements a complete, annotation-free perception pipeline
for building static, colored 3D maps from autonomous driving data using
the nuScenes dataset.

The pipeline:

1.  Aggregates LiDAR scans into a global coordinate frame using
    GNSS--INS ego poses\
2.  Removes moving objects using temporal voxel persistence\
3.  Colorizes static 3D points using multi-view camera projection

No semantic labels, no manual annotations, and no scene-specific tuning.

------------------------------------------------------------------------

# 🏗️ Pipeline Overview

Raw LiDAR + GNSS--INS + Cameras\
↓\
\[Task 1\] Global LiDAR Aggregation\
↓\
\[Task 2\] Temporal Voxel Filtering\
↓\
\[Task 3\] Multi-View Colorization\
↓\
Static Colored 3D Map (.pcd / .ply)

------------------------------------------------------------------------

# 🔹 Task 1 -- LiDAR Aggregation

Transforms all LiDAR frames into a single global coordinate frame using
homogeneous rigid-body transformations:

p_W = T(W←E) · T(E←L) · p_L

Features: - Range filtering (1m -- 80m) - Frame index tracking per
point - Optional voxel downsampling - Global point cloud output

Output: - scene_xxxx_agg_global.pcd - scene_xxxx_agg_global_frame_id.npy

------------------------------------------------------------------------

# 🔹 Task 2 -- Moving Object Filtering

Removes dynamic objects without semantic labels.

### Temporal Voxel Persistence

Static structures persist across many frames, while moving objects
appear briefly.

A voxel is kept if: - Unique frames ≥ 4\
- Persistence ratio ≥ 0.05\
- Points per voxel ≥ 10

Output: - scene_xxxx_static.pcd

------------------------------------------------------------------------

# 🔹 Task 3 -- Multi-View Colorization

Projects static global points into synchronized camera images using
intrinsic and extrinsic calibration.

Projection chain:

p_C = T(C←E) · T(E←W) · p_W

Perspective projection:

u = fx \* (x/z) + cx\
v = fy \* (y/z) + cy

Conditions: - z \> 0\
- Pixel inside image bounds

Supports all 6 nuScenes cameras.

Output: - scene_xxxx_static_colored.pcd

------------------------------------------------------------------------

# ⚙️ Requirements

-   Python 3.9+
-   Open3D
-   NumPy
-   OpenCV
-   imageio
-   pyquaternion
-   nuscenes-devkit

Install:

pip install open3d numpy opencv-python imageio pyquaternion
nuscenes-devkit

------------------------------------------------------------------------

# 🚀 Example Usage

## 1️⃣ Aggregate

python aggregate_map_01.py --dataroot /path/to/nuscenes --scene_name
scene-0916

## 2️⃣ Filter

python filter_dynamic_02.py --in_pcd scene_agg_global.pcd --frame_id_npy
scene_frame_id.npy --out_pcd scene_static.pcd

## 3️⃣ Colorize

python colorize_map_03.py --dataroot /path/to/nuscenes --in_pcd
scene_static.pcd --out_pcd scene_static_colored.pcd

------------------------------------------------------------------------

# 🔬 Research Value

Demonstrates:

-   Rigid body transformations & homogeneous coordinates\
-   Multi-frame LiDAR fusion\
-   Temporal consistency modeling\
-   Camera--LiDAR geometric projection\
-   Practical autonomous driving perception pipeline

Suitable for robotics perception research and autonomous driving
applications.
