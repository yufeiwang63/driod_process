#!/usr/bin/env python3
"""
Visualize point clouds produced by droid_trajectory_foundation_pcd.py (PLY under frames/).

Optional: overlay the robot end-effector path from the episode trajectory.h5
(observation/robot_state/cartesian_position[:, :3] in base frame) for alignment checks
with frames_base point clouds.

Positions read from HDF5 are at the **hand / gripper root**. By default they are shifted along local +z by a
**fixed** distance (meters) matching the Robotiq Arg85 URDF midpoint between inner finger link origins at
joint zero — ``p_base += R_hand_base @ [0, 0, z]``. Disable with ``--no_robotiq_tip_offset`` or set z with
``--eef_tip_z_hand``.

A cyan sphere at the robot base origin (0,0,0) is always drawn in every view mode.

By default, points outside an axis-aligned box (base frame for ``frames_base``) are dropped:
x∈[-0.2, 1], y∈[-1, 1], z∈[-0.05, 1]. Use ``--no_crop`` or ``--crop_min`` / ``--crop_max`` to change.

The viewer background is white in all modes.

Examples:
  # Interactive viewer: N / P / Space = next / previous (frame index also printed if the window title cannot be updated)
  python visualize_droid_pcds.py --dir .../pcds

  # One frame by index
  python visualize_droid_pcds.py --dir .../pcds --index 120

  # Merge all frames (voxel-downsampled) for a coarse overview
  python visualize_droid_pcds.py --dir .../pcds --merge --voxel_size 0.02

  # With EEF trajectory (auto-finds .../trajectory.h5 walking up from --dir)
  python visualize_droid_pcds.py --dir .../recordings/pcds/29431508/frames_base --with_eef

  # Four gripper-template spheres + merge gripper corner tracks (needs trajectory.h5)
  python visualize_droid_pcds.py --dir .../frames_base --with_gripper_corners
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

from scipy.spatial.transform import Rotation as R

# Hand-root -> fingertip-center proxy along robotiq_85_base_link +z (meters). Computed once from
# robotiq_arg85_description.URDF: midpoint of left/right inner_finger link origins at finger_joint=0.
ROBOTIQ_ARG85_FINGERTIP_CENTER_Z_HAND_M = 0.11498470361798314

DEFAULT_CROP_MIN = (-0.2, -1.0, -0.05)
DEFAULT_CROP_MAX = (1.0, 1.0, 1.0)
VIEWER_BACKGROUND = np.asarray([1.0, 1.0, 1.0])

# Distinct on white background (gripper corner markers + merge-mode polylines)
GRIPPER_CORNER_COLORS = (
    (0.82, 0.12, 0.18),
    (0.12, 0.55, 0.22),
    (0.18, 0.28, 0.82),
    (0.72, 0.38, 0.82),
)


def apply_hand_root_to_fingertip_z_offset(
    cartesian_full: np.ndarray, tip_z_hand: float
) -> np.ndarray:
    """Shift positions from hand root to fingertip-center proxy along local +z."""
    out = cartesian_full.copy()
    # dz = np.array([0.0, 0.0, float(tip_z_hand)], dtype=np.float64)
    for i in range(len(out)):
        # pass
        Rm = euler_xyz_to_matrix_robomimic_xyz(out[i, 3:6])
        out[i, :3] = out[i, :3] + tip_z_hand * Rm[:, 2] # +z direction of the gripper
    #     # out[i, :3] = cartesian_full[i, :3] + Rm @ dz
        # out[i, :3] = out[i, :3] + tip_z_hand * Rm[:, 2] # +z direction of the gripper
    return out


def euler_xyz_to_matrix_robomimic_xyz(euler_xyz: np.ndarray) -> np.ndarray:
    """
    Same rotation as robomimic ``euler_angles_to_matrix(..., convention='XYZ')``
    (PyTorch3D composition R = R_x @ R_y @ R_z). Matches ``convert_droid.py`` comment
    that cartesian_position[:, 3:6] is Euler angles (radians) in that convention.
    """
    x, y, z = float(euler_xyz[0]), float(euler_xyz[1]), float(euler_xyz[2])
    cx, sx = np.cos(x), np.sin(x)
    cy, sy = np.cos(y), np.sin(y)
    cz, sz = np.cos(z), np.sin(z)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rx @ ry @ rz


def get_4_points_from_gripper_pos_orient(
    gripper_pos: np.ndarray,
    euler_xyz: np.ndarray,
    cur_joint_angle: float,
) -> np.ndarray:
    """
    gripper_pos: (3,) base-frame translation (same as cartesian_position[:3]).
    euler_xyz: (3,) Euler angles (rad), cartesian_position[3:6]; convention matches robomimic XYZ.
    cur_joint_angle: gripper_position / 0.85 / 2 (finger interpolation).
    Returns (4, 3) points in base frame.
    """
    original_gripper_pcd = np.array(
        [
            [0.5648266, 0.05482348, 0.34434554],
            [0.5642125, 0.02702148, 0.2877661],
            [0.53906703, 0.01263776, 0.38347825],
            [0.54250515, -0.00441092, 0.32957944],
        ],
        dtype=np.float64,
    )
    original_gripper_orn = np.array(
        [0.21120763, 0.75430543, -0.61925177, -0.05423936], dtype=np.float64
    )

    gripper_pcd_right_finger_closed = np.array([0.55415434, 0.02126799, 0.32605097])
    gripper_pcd_left_finger_closed = np.array([0.54912525, 0.01839125, 0.3451934])
    gripper_pcd_closed_finger_angle = 2.6652539383870777e-05

    denom = 0.04 - gripper_pcd_closed_finger_angle
    scale = (cur_joint_angle - gripper_pcd_closed_finger_angle) / denom
    original_gripper_pcd[1] = gripper_pcd_right_finger_closed + (
        original_gripper_pcd[1] - gripper_pcd_right_finger_closed
    ) * scale
    original_gripper_pcd[2] = gripper_pcd_left_finger_closed + (
        original_gripper_pcd[2] - gripper_pcd_left_finger_closed
    ) * scale

    gripper_R = euler_xyz_to_matrix_robomimic_xyz(np.asarray(euler_xyz, dtype=np.float64))
    goal_R = R.from_matrix(gripper_R)
    original_R = R.from_quat(original_gripper_orn)
    rotation_transfer = goal_R * original_R.inv()
    original_pcd = original_gripper_pcd - original_gripper_pcd[3]
    rotated_pcd = rotation_transfer.apply(original_pcd)
    gripper_pcd = rotated_pcd + np.asarray(gripper_pos, dtype=np.float64).reshape(3)
    return gripper_pcd


def make_gripper_corner_spheres(
    points_4x3: np.ndarray,
    radius: float = 0.014,
) -> o3d.geometry.TriangleMesh:
    """Four sphere markers (distinct colors) at gripper template corners."""
    combined: o3d.geometry.TriangleMesh | None = None
    for i in range(4):
        m = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        m.translate(points_4x3[i].astype(np.float64))
        m.paint_uniform_color(list(GRIPPER_CORNER_COLORS[i]))
        combined = m if combined is None else combined + m
    assert combined is not None
    return combined


def discover_ply_files(root: Path, prefer_frames_base: bool = False) -> list[Path]:
    root = root.resolve()
    order = ("frames_base", "frames") if prefer_frames_base else ("frames", "frames_base")
    for sub in order:
        d = root / sub
        if d.is_dir():
            files = sorted(d.glob("*.ply"))
            if files:
                return files
    files = sorted(root.glob("*.ply"))
    if files:
        return files
    files = sorted(root.rglob("*.ply"))
    return files


def resolve_trajectory_h5_path(pcd_root: Path, explicit: Path | None) -> Path | None:
    """Find trajectory.h5: explicit path, or walk up from pcd_root until trajectory.h5 appears."""
    if explicit is not None:
        e = explicit.resolve()
        return e if e.is_file() else None
    cur = pcd_root.resolve()
    for _ in range(16):
        cand = cur / "trajectory.h5"
        if cand.is_file():
            return cand
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def load_cartesian_full_and_gripper(
    trajectory_h5: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """cartesian_position (T,6); gripper_position (T,) raw from HDF5."""
    try:
        import h5py
    except ImportError as ex:
        raise ImportError("Install h5py: pip install h5py") from ex
    with h5py.File(trajectory_h5, "r") as f:
        cart = np.asarray(
            f["observation"]["robot_state"]["cartesian_position"][()], dtype=np.float64
        )
        gp = np.asarray(
            f["observation"]["robot_state"]["gripper_position"][()], dtype=np.float64
        ).reshape(-1)
    return cart, gp


def make_eef_line_set(
    xyz: np.ndarray, color: tuple[float, float, float] = (1.0, 0.55, 0.1)
) -> o3d.geometry.LineSet | None:
    """Polyline through EEF positions (same units as PLY, typically meters)."""
    if len(xyz) < 2:
        return None
    n = len(xyz)
    lines = [[i, i + 1] for i in range(n - 1)]
    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(xyz),
        lines=o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32)),
    )
    cols = np.tile(np.asarray(color, dtype=np.float64), (len(lines), 1))
    ls.colors = o3d.utility.Vector3dVector(cols)
    return ls


def make_eef_marker_sphere(
    center: np.ndarray, radius: float = 0.014, color: tuple[float, float, float] = (1.0, 0.0, 0.0)
) -> o3d.geometry.TriangleMesh:
    sph = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sph.paint_uniform_color(list(color))
    sph.translate(center.astype(np.float64))
    return sph


def make_origin_sphere(
    radius: float = 0.04,
    color: tuple[float, float, float] = (0.15, 0.92, 0.98),
) -> o3d.geometry.TriangleMesh:
    """Robot-base origin marker at (0, 0, 0); cyan so it stands out from EEF path / markers."""
    sph = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sph.paint_uniform_color(list(color))
    return sph


def load_pcd(path: Path) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise ValueError(f"Empty or unreadable point cloud: {path}")
    return pcd


def crop_pcd_aabb(
    pcd: o3d.geometry.PointCloud,
    min_bound: tuple[float, float, float],
    max_bound: tuple[float, float, float],
) -> o3d.geometry.PointCloud:
    bbox = o3d.geometry.AxisAlignedBoundingBox(
        min_bound=np.asarray(min_bound, dtype=np.float64),
        max_bound=np.asarray(max_bound, dtype=np.float64),
    )
    return pcd.crop(bbox)


def load_pcd_cropped(
    path: Path,
    crop: bool,
    min_bound: tuple[float, float, float],
    max_bound: tuple[float, float, float],
) -> o3d.geometry.PointCloud:
    pcd = load_pcd(path)
    if crop:
        pcd = crop_pcd_aabb(pcd, min_bound, max_bound)
        if len(pcd.points) == 0:
            logging.warning("After AABB crop, no points left for %s", path.name)
    return pcd


def visualize_sequence(
    ply_paths: list[Path],
    start_index: int,
    eef_xyz: np.ndarray | None = None,
    *,
    crop: bool = True,
    crop_min: tuple[float, float, float] = DEFAULT_CROP_MIN,
    crop_max: tuple[float, float, float] = DEFAULT_CROP_MAX,
    point_size: float = 1.0,
    cartesian_full: np.ndarray | None = None,
    gripper_finger_joint: np.ndarray | None = None,
    gripper_sphere_radius: float = 0.014,
) -> None:
    idx = max(0, min(start_index, len(ply_paths) - 1))

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="DROID PCD viewer (N=next, P=prev, Q=quit)", width=1280, height=720)

    pcd = load_pcd_cropped(ply_paths[idx], crop, crop_min, crop_max)
    vis.add_geometry(pcd)

    origin_sphere = make_origin_sphere()
    vis.add_geometry(origin_sphere)

    eef_lines: o3d.geometry.LineSet | None = None
    if eef_xyz is not None and len(eef_xyz) >= 2:
        eef_lines = make_eef_line_set(eef_xyz)
        if eef_lines is not None:
            vis.add_geometry(eef_lines)

    eef_marker: o3d.geometry.TriangleMesh | None = None
    if eef_xyz is not None and len(eef_xyz) > 0:

        def _eef_idx_for_frame(i: int) -> int:
            return min(i, len(eef_xyz) - 1)

        m = make_eef_marker_sphere(eef_xyz[_eef_idx_for_frame(idx)])
        eef_marker = m
        vis.add_geometry(eef_marker)

    grip_corners_mesh: o3d.geometry.TriangleMesh | None = None
    if (
        cartesian_full is not None
        and gripper_finger_joint is not None
        and len(cartesian_full) > 0
    ):

        def _traj_i(i: int) -> int:
            return min(
                i,
                len(cartesian_full) - 1,
                len(gripper_finger_joint) - 1,
            )

        ti0 = _traj_i(idx)
        pts0 = get_4_points_from_gripper_pos_orient(
            cartesian_full[ti0, :3],
            cartesian_full[ti0, 3:6],
            float(gripper_finger_joint[ti0]),
        )
        grip_corners_mesh = make_gripper_corner_spheres(pts0, gripper_sphere_radius)
        vis.add_geometry(grip_corners_mesh)

    def _update_frame_label() -> None:
        label = f"DROID PCD [{idx + 1}/{len(ply_paths)}] {ply_paths[idx].name}"
        setter = getattr(vis, "set_window_title", None)
        if callable(setter):
            setter(label)
        else:
            # CUDA / some Open3D builds omit set_window_title on VisualizerWithKeyCallback
            print(label, flush=True)

    _update_frame_label()

    def next_frame(vis_):
        nonlocal idx, pcd, eef_marker, grip_corners_mesh
        if idx >= len(ply_paths) - 1:
            return False
        vis_.remove_geometry(pcd, reset_bounding_box=False)
        idx += 1
        pcd = load_pcd_cropped(ply_paths[idx], crop, crop_min, crop_max)
        vis_.add_geometry(pcd, reset_bounding_box=False)
        if eef_marker is not None and eef_xyz is not None:
            vis_.remove_geometry(eef_marker, reset_bounding_box=False)
            eef_marker = make_eef_marker_sphere(eef_xyz[min(idx, len(eef_xyz) - 1)])
            vis_.add_geometry(eef_marker, reset_bounding_box=False)
        if grip_corners_mesh is not None and cartesian_full is not None and gripper_finger_joint is not None:
            vis_.remove_geometry(grip_corners_mesh, reset_bounding_box=False)
            ti = min(
                idx,
                len(cartesian_full) - 1,
                len(gripper_finger_joint) - 1,
            )
            pts = get_4_points_from_gripper_pos_orient(
                cartesian_full[ti, :3],
                cartesian_full[ti, 3:6],
                float(gripper_finger_joint[ti]),
            )
            grip_corners_mesh = make_gripper_corner_spheres(pts, gripper_sphere_radius)
            vis_.add_geometry(grip_corners_mesh, reset_bounding_box=False)
        vis_.update_renderer()
        _update_frame_label()
        return False

    def prev_frame(vis_):
        nonlocal idx, pcd, eef_marker, grip_corners_mesh
        if idx <= 0:
            return False
        vis_.remove_geometry(pcd, reset_bounding_box=False)
        idx -= 1
        pcd = load_pcd_cropped(ply_paths[idx], crop, crop_min, crop_max)
        vis_.add_geometry(pcd, reset_bounding_box=False)
        if eef_marker is not None and eef_xyz is not None:
            vis_.remove_geometry(eef_marker, reset_bounding_box=False)
            eef_marker = make_eef_marker_sphere(eef_xyz[min(idx, len(eef_xyz) - 1)])
            vis_.add_geometry(eef_marker, reset_bounding_box=False)
        if grip_corners_mesh is not None and cartesian_full is not None and gripper_finger_joint is not None:
            vis_.remove_geometry(grip_corners_mesh, reset_bounding_box=False)
            ti = min(
                idx,
                len(cartesian_full) - 1,
                len(gripper_finger_joint) - 1,
            )
            pts = get_4_points_from_gripper_pos_orient(
                cartesian_full[ti, :3],
                cartesian_full[ti, 3:6],
                float(gripper_finger_joint[ti]),
            )
            grip_corners_mesh = make_gripper_corner_spheres(pts, gripper_sphere_radius)
            vis_.add_geometry(grip_corners_mesh, reset_bounding_box=False)
        vis_.update_renderer()
        _update_frame_label()
        return False

    vis.register_key_callback(ord("N"), next_frame)
    vis.register_key_callback(ord("P"), prev_frame)
    vis.register_key_callback(ord(" "), next_frame)

    opt = vis.get_render_option()
    opt.point_size = point_size
    opt.background_color = VIEWER_BACKGROUND.copy()

    vis.run()
    vis.destroy_window()


def draw_geometries_white_bg(
    geometries: list,
    window_name: str = "",
    width: int = 1280,
    height: int = 720,
    point_size: float = 1.0,
) -> None:
    """Like ``draw_geometries`` but with white background (``draw_geometries`` has no bg hook)."""
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=width, height=height)
    for g in geometries:
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.background_color = VIEWER_BACKGROUND.copy()
    opt.point_size = point_size
    vis.run()
    vis.destroy_window()


def merge_point_clouds(
    ply_paths: list[Path],
    voxel_size: float,
    max_clouds: int,
    *,
    crop: bool = True,
    crop_min: tuple[float, float, float] = DEFAULT_CROP_MIN,
    crop_max: tuple[float, float, float] = DEFAULT_CROP_MAX,
) -> o3d.geometry.PointCloud:
    if max_clouds > 0:
        step = max(1, len(ply_paths) // max_clouds)
        ply_paths = ply_paths[::step]
    merged = o3d.geometry.PointCloud()
    for i, p in enumerate(ply_paths):
        part = load_pcd_cropped(p, crop, crop_min, crop_max)
        merged += part
        if voxel_size > 0 and len(merged.points) > 5_000_000:
            merged = merged.voxel_down_sample(voxel_size)
            print(f"  intermediate downsample after {i + 1} files, points={len(merged.points)}")
    if voxel_size > 0:
        merged = merged.voxel_down_sample(voxel_size)
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize DROID trajectory PLY point clouds.")
    parser.add_argument(
        "--dir",
        type=str,
        default="/data/robogen/droid_process/DROID_data/Mon_Oct_16_16:27:42_2023/recordings/pcds/29431508/frames_base",
        help="Directory containing frames/*.ply (or flat *.ply files).",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=-1,
        help="If >= 0, show only this frame index then exit.",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge (subsampled) clouds from all frames into one view.",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.02,
        help="Voxel size for --merge (meters); 0 disables downsampling after merge.",
    )
    parser.add_argument(
        "--merge_max_frames",
        type=int,
        default=200,
        help="Max number of frames to merge (uniformly subsampled); <=0 uses all.",
    )
    parser.add_argument("--point_size", type=float, default=1.0)
    parser.add_argument(
        "--trajectory_h5",
        type=str,
        default=None,
        help="Explicit path to trajectory.h5 (default: walk up from --dir to find it).",
    )
    parser.add_argument(
        "--with_eef",
        action="store_true",
        help="Overlay EEF path from trajectory.h5 (cartesian_position xyz in base frame).",
        default=True,
    )
    parser.add_argument(
        "--with_gripper_corners",
        action="store_true",
        help=(
            "Show 4 gripper template points (spheres) from trajectory.h5 using "
            "cartesian_position (xyz + Euler XYZ) and gripper_position/(0.85*2)."
        ),
        default=True,
    )
    parser.add_argument(
        "--gripper_sphere_radius",
        type=float,
        default=0.014,
        help="Radius of corner spheres for --with_gripper_corners.",
    )
    parser.add_argument(
        "--no_robotiq_tip_offset",
        action="store_true",
        help="Keep raw cartesian_position xyz (hand root); no shift along hand +z.",
    )
    parser.add_argument(
        "--eef_tip_z_hand",
        type=float,
        default=None,
        help=(
            "Offset along hand +z (meters); default is built-in Robotiq Arg85 constant "
            f"({ROBOTIQ_ARG85_FINGERTIP_CENTER_Z_HAND_M:.6f})."
        ),
    )
    parser.add_argument(
        "--no_crop",
        action="store_true",
        help="Do not crop points to an axis-aligned box (default crop is for base-frame scenes).",
    )
    parser.add_argument(
        "--crop_min",
        nargs=3,
        type=float,
        default=list(DEFAULT_CROP_MIN),
        metavar=("X", "Y", "Z"),
        help="AABB min corner (meters). Default: -0.2 -1 -0.05",
    )
    parser.add_argument(
        "--crop_max",
        nargs=3,
        type=float,
        default=list(DEFAULT_CROP_MAX),
        metavar=("X", "Y", "Z"),
        help="AABB max corner (meters). Default: 1 1 1",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    root = Path(args.dir)
    if not root.is_dir():
        print(f"Not a directory: {root}", file=sys.stderr)
        return 1

    ply_paths = discover_ply_files(
        root, prefer_frames_base=(args.with_eef or args.with_gripper_corners)
    )
    if not ply_paths:
        print(f"No .ply files found under {root} (expected frames/*.ply).", file=sys.stderr)
        return 1

    print(f"Found {len(ply_paths)} point clouds (first: {ply_paths[0].name})")

    eef_xyz: np.ndarray | None = None
    cartesian_full: np.ndarray | None = None
    gripper_finger_joint: np.ndarray | None = None
    traj_path: Path | None = None

    tip_z_hand: float | None = None
    if (args.with_eef or args.with_gripper_corners) and not args.no_robotiq_tip_offset:
        tip_z_hand = (
            float(args.eef_tip_z_hand)
            if args.eef_tip_z_hand is not None
            else ROBOTIQ_ARG85_FINGERTIP_CENTER_Z_HAND_M
        )
        logging.info("Fingertip +z offset (hand frame): %.6f m", tip_z_hand)

    if args.with_eef or args.with_gripper_corners:
        traj_path = resolve_trajectory_h5_path(
            root, Path(args.trajectory_h5) if args.trajectory_h5 else None
        )
        if traj_path is None:
            print(
                "Could not find trajectory.h5 (use --trajectory_h5). "
                "Expected an ancestor folder of --dir to contain trajectory.h5.",
                file=sys.stderr,
            )
            return 1
        cartesian_full, gp_raw = load_cartesian_full_and_gripper(traj_path)
        if tip_z_hand is not None:
            cartesian_full = apply_hand_root_to_fingertip_z_offset(
                cartesian_full, tip_z_hand
            )
        if args.with_eef:
            eef_xyz = cartesian_full[:, :3].copy()
            print(
                f"Loaded EEF positions from {traj_path} shape={eef_xyz.shape} "
                f"(PLY frames={len(ply_paths)})"
            )
            if len(eef_xyz) != len(ply_paths):
                print(
                    "Warning: trajectory length differs from number of PLY frames; "
                    "EEF index is clamped when stepping.",
                    file=sys.stderr,
                )
        if args.with_gripper_corners:
            gripper_finger_joint = 0.04 - (gp_raw / 0.85).astype(np.float64) * 0.04
            logging.info(
                "Gripper corners: cartesian shape=%s",
                cartesian_full.shape,
            )
            if len(cartesian_full) != len(ply_paths):
                print(
                    "Warning: trajectory length differs from number of PLY frames; "
                    "gripper indices are clamped when stepping.",
                    file=sys.stderr,
                )

    crop = not args.no_crop
    crop_min_t = (float(args.crop_min[0]), float(args.crop_min[1]), float(args.crop_min[2]))
    crop_max_t = (float(args.crop_max[0]), float(args.crop_max[1]), float(args.crop_max[2]))
    if crop:
        logging.info(
            "Cropping point clouds to AABB min=%s max=%s",
            crop_min_t,
            crop_max_t,
        )

    if args.merge:
        max_c = 0 if args.merge_max_frames <= 0 else args.merge_max_frames
        merged = merge_point_clouds(
            ply_paths,
            args.voxel_size,
            max_c,
            crop=crop,
            crop_min=crop_min_t,
            crop_max=crop_max_t,
        )
        print(f"Merged point count: {len(merged.points)}")
        merge_geoms: list = [merged]
        if eef_xyz is not None:
            ls = make_eef_line_set(eef_xyz)
            if ls is not None:
                merge_geoms.append(ls)
        merge_geoms.append(make_origin_sphere())
        if (
            args.with_gripper_corners
            and cartesian_full is not None
            and gripper_finger_joint is not None
        ):
            step_m = max(1, len(ply_paths) // max_c) if max_c > 0 else 1
            merge_indices = list(range(0, len(ply_paths), step_m))
            for ci in range(4):
                corner_track = []
                for ti in merge_indices:
                    ti = min(
                        ti,
                        len(cartesian_full) - 1,
                        len(gripper_finger_joint) - 1,
                    )
                    four = get_4_points_from_gripper_pos_orient(
                        cartesian_full[ti, :3],
                        cartesian_full[ti, 3:6],
                        float(gripper_finger_joint[ti]),
                    )
                    corner_track.append(four[ci])
                arr = np.asarray(corner_track, dtype=np.float64)
                ls_g = make_eef_line_set(arr, color=GRIPPER_CORNER_COLORS[ci])
                if ls_g is not None:
                    merge_geoms.append(ls_g)
        draw_geometries_white_bg(
            merge_geoms,
            window_name="Merged DROID PCDs"
            + (" + EEF" if eef_xyz is not None else "")
            + (" + gripper" if args.with_gripper_corners else ""),
            point_size=args.point_size,
        )
        return 0

    if args.index >= 0:
        if args.index >= len(ply_paths):
            print(f"index {args.index} out of range (0..{len(ply_paths) - 1})", file=sys.stderr)
            return 1
        pcd = load_pcd_cropped(ply_paths[args.index], crop, crop_min_t, crop_max_t)
        geoms_view = [pcd]
        if eef_xyz is not None:
            ls = make_eef_line_set(eef_xyz)
            if ls is not None:
                geoms_view.append(ls)
            ei = min(args.index, len(eef_xyz) - 1)
            geoms_view.append(make_eef_marker_sphere(eef_xyz[ei], radius=0.03))
        if (
            args.with_gripper_corners
            and cartesian_full is not None
            and gripper_finger_joint is not None
        ):
            ti = min(
                args.index,
                len(cartesian_full) - 1,
                len(gripper_finger_joint) - 1,
            )
            gc = get_4_points_from_gripper_pos_orient(
                cartesian_full[ti, :3],
                cartesian_full[ti, 3:6],
                float(gripper_finger_joint[ti]),
            )
            geoms_view.append(
                make_gripper_corner_spheres(gc, radius=args.gripper_sphere_radius)
            )
        geoms_view.append(make_origin_sphere())
        draw_geometries_white_bg(
            geoms_view,
            window_name=f"Frame {args.index}: {ply_paths[args.index].name}",
            point_size=args.point_size,
        )
        return 0

    visualize_sequence(
        ply_paths,
        0,
        eef_xyz=eef_xyz,
        crop=crop,
        crop_min=crop_min_t,
        crop_max=crop_max_t,
        point_size=args.point_size,
        cartesian_full=cartesian_full,
        gripper_finger_joint=gripper_finger_joint,
        gripper_sphere_radius=args.gripper_sphere_radius,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
