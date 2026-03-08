import sys
import open3d as o3d

pcd = o3d.io.read_point_cloud(sys.argv[1])
out = sys.argv[1].replace(".pcd", ".ply")
o3d.io.write_point_cloud(out, pcd)
print("Saved:", out)
