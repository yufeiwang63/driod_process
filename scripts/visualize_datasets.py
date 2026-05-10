import numpy as np
import open3d as o3d

data_path = "/data/robogen/droid_process/DROID_data/Mon_Oct_16_16:27:42_2023/npz_steps/000200.npz"
data = np.load(data_path, allow_pickle=True)
pointcloud = data['point_cloud'][:][0].astype(np.float32)
gripper_pcd = data['gripper_pcd'][:][0].astype(np.float32)
goal_gripper_pcd = data['goal_gripper_pcd'][:][0].astype(np.float32)
keys = list(data.files)
print(f"Keys in data ({len(keys)} total):")
for k in keys:
    print(f"  {k}")

action = data['action'][:][0].astype(np.float32)
state = data['state'][:][0].astype(np.float32)

if 'rgb_values' in data.files:
    rgb_values = data['rgb_values'][:][0].astype(np.float32)
    print(rgb_values.shape)
    print(rgb_values.dtype)
else:
    rgb_values = None
    print("rgb_values: not in file")

obj_pcd_np = data['point_cloud'].reshape(-1, 3)
gripper_pcd_np = data['gripper_pcd'].reshape(-1, 3)
goal_gripper_pcd_np = data['goal_gripper_pcd'].reshape(-1, 3)

### plot them together with different colors
obj_pcd = o3d.geometry.PointCloud()
obj_pcd.points = o3d.utility.Vector3dVector(obj_pcd_np)

gripper_pcd = o3d.geometry.PointCloud()
gripper_pcd.points = o3d.utility.Vector3dVector(gripper_pcd_np)

goal_gripper_pcd = o3d.geometry.PointCloud()
goal_gripper_pcd.points = o3d.utility.Vector3dVector(goal_gripper_pcd_np)

obj_pcd.paint_uniform_color([0.0, 0.0, 1.0])
if rgb_values is not None:
    obj_pcd.colors = o3d.utility.Vector3dVector(rgb_values)

### set to different colors
gripper_pcd.paint_uniform_color([1.0, 0.0, 0.0])
goal_gripper_pcd.paint_uniform_color([0.0, 1.0, 0.0])

o3d.visualization.draw_geometries([obj_pcd, gripper_pcd, goal_gripper_pcd])