from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def rotation_transfer_matrix_to_6D(rotate_matrix):
    if type(rotate_matrix) == list or type(rotate_matrix) == tuple:
        rotate_matrix = np.array(rotate_matrix, dtype=np.float64).reshape(3, 3)
    rotate_matrix = rotate_matrix.reshape(3, 3)
    
    a1 = rotate_matrix[:, 0]
    a2 = rotate_matrix[:, 1]

    orient = np.array([a1, a2], dtype=np.float64).flatten()
    return orient


def euler_xyz_to_matrix_robomimic_xyz(euler_xyz: np.ndarray) -> np.ndarray:
    """
    Same rotation as robomimic euler_angles_to_matrix(..., convention='XYZ')
    using PyTorch3D composition: R = R_x @ R_y @ R_z.
    """
    x, y, z = float(euler_xyz[0]), float(euler_xyz[1]), float(euler_xyz[2])
    cx, sx = np.cos(x), np.sin(x)
    cy, sy = np.cos(y), np.sin(y)
    cz, sz = np.cos(z), np.sin(z)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rx @ ry @ rz


def apply_hand_root_to_fingertip_z_offset(
    cartesian_full_t6: np.ndarray, tip_z_hand: float
) -> np.ndarray:
    """
    Shift positions from hand root to fingertip-center proxy along local +z.
    cartesian_full_t6: (T,6) with [x,y,z, roll,pitch,yaw] where euler is robomimic XYZ.
    """
    out = np.asarray(cartesian_full_t6, dtype=np.float64).copy()
    for i in range(len(out)):
        Rm = euler_xyz_to_matrix_robomimic_xyz(out[i, 3:6])
        out[i, :3] = out[i, :3] + float(tip_z_hand) * Rm[:, 2]
    return out


def gripper_raw_to_width_m(gp_raw: np.ndarray) -> np.ndarray:
    """
    Convert DROID raw gripper_position (0..0.85-ish) to width in meters (0..0.04).
    Matches logic used in visualize_droid_pcds.py.
    """
    gp_raw = np.asarray(gp_raw, dtype=np.float64)
    return 0.04 - (gp_raw / 0.85).astype(np.float64) * 0.04


def get_4_points_from_gripper_pos_orient(
    gripper_pos: np.ndarray,
    euler_xyz: np.ndarray,
    cur_joint_angle: float,
) -> np.ndarray:
    """
    Compute 4-point gripper point cloud in base frame.

    Ported from scripts/visualize_droid_pcds.py (no open3d dependency).
    """
    try:
        from scipy.spatial.transform import Rotation as R
    except ImportError as ex:
        raise ImportError("Missing dependency: scipy (needed for gripper_pcd)") from ex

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
    scale = (float(cur_joint_angle) - gripper_pcd_closed_finger_angle) / denom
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


def _read_ply_xyz(ply_path: str) -> np.ndarray:
    """
    Read a .ply point cloud and return Nx3 xyz float64.
    Prefers open3d if available; falls back to plyfile if installed.
    """
    try:
        import open3d as o3d  # type: ignore

        pcd = o3d.io.read_point_cloud(ply_path)
        return np.asarray(pcd.points, dtype=np.float64)
    except Exception:
        pass

    try:
        from plyfile import PlyData  # type: ignore
    except ImportError as ex:
        raise ImportError(
            "Need either open3d or plyfile to read .ply point clouds"
        ) from ex

    ply = PlyData.read(ply_path)
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64, copy=False)
    return xyz


def _sorted_ply_files(frames_base_dir: str) -> List[str]:
    import os
    import glob

    d = os.path.abspath(frames_base_dir)
    files = sorted(glob.glob(os.path.join(d, "*.ply")))
    return files


def _load_trajectory_cartesian_and_gripper(traj_h5_path: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        import h5py  # type: ignore
    except ImportError as ex:
        raise ImportError("Missing dependency: h5py") from ex

    with h5py.File(traj_h5_path, "r") as f:
        cart = np.asarray(
            f["observation"]["robot_state"]["cartesian_position"][()], dtype=np.float64
        )
        gp_raw = np.asarray(
            f["observation"]["robot_state"]["gripper_position"][()], dtype=np.float64
        ).reshape(-1)
    return cart, gp_raw


def crop_and_sample_point_cloud(
    xyz: np.ndarray,
    *,
    crop_min: Tuple[float, float, float] = (-0.2, -1.0, -0.05),
    crop_max: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    num_points: int = 4500,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Crop point cloud to an axis-aligned box, then sample to exactly num_points.

    Sampling is "fastest": uniform random sampling. If not enough points after
    cropping, samples with replacement to pad to num_points.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected Nx3 point cloud, got shape={pts.shape}")

    mn = np.asarray(crop_min, dtype=np.float64).reshape(1, 3)
    mx = np.asarray(crop_max, dtype=np.float64).reshape(1, 3)
    m = np.all((pts >= mn) & (pts <= mx), axis=1)
    pts = pts[m]

    if rng is None:
        rng = np.random.default_rng()

    n = int(num_points)
    if pts.shape[0] == 0:
        return np.zeros((n, 3), dtype=np.float64)

    if pts.shape[0] >= n:
        idx = rng.choice(pts.shape[0], size=n, replace=False)
    else:
        idx = rng.choice(pts.shape[0], size=n, replace=True)
    return pts[idx]


def find_gripper_keyframes(
    gripper_width_m: np.ndarray,
    *,
    smooth_window: int = 7,
    mad_mult: float = 6.0,
    min_threshold: float = 2e-4,
    min_separation: int = 5,
) -> np.ndarray:
    """
    Find keyframes when the gripper starts opening or closing.

    Strategy:
    - smooth width to reduce jitter (moving average)
    - compute discrete derivative dw[t] = w[t+1] - w[t]
    - threshold dw using a robust scale estimate (MAD) + a floor threshold
    - keyframes are rising edges of |dw|>thr (converted to absolute indices)
    - always include last index (handled by caller)

    Returns sorted unique indices in [0, T-1] (may be empty).
    """
    w = np.asarray(gripper_width_m, dtype=np.float64).reshape(-1)
    T = int(w.shape[0])
    if T <= 1:
        return np.zeros((0,), dtype=np.int64)

    win = int(smooth_window)
    if win < 1:
        win = 1
    if win % 2 == 0:
        win += 1

    if win == 1:
        w_s = w
    else:
        pad = win // 2
        w_pad = np.pad(w, (pad, pad), mode="edge")
        kern = np.ones((win,), dtype=np.float64) / float(win)
        w_s = np.convolve(w_pad, kern, mode="valid")

    dw = np.diff(w_s)  # length T-1
    med = np.median(dw)
    mad = np.median(np.abs(dw - med))
    robust_sigma = 1.4826 * mad  # ~std for Gaussian
    thr = max(float(min_threshold), float(mad_mult) * robust_sigma)

    active = np.abs(dw) > thr
    if not np.any(active):
        return np.zeros((0,), dtype=np.int64)

    # Rising edges in active region. dw[i] is between i and i+1, so map to i+1.
    starts = np.flatnonzero(active & np.concatenate(([True], ~active[:-1])))
    keyframes = (starts + 1).astype(np.int64)

    # Debounce / enforce minimum separation.
    if min_separation > 1 and keyframes.size > 1:
        filtered = [int(keyframes[0])]
        for k in keyframes[1:]:
            if int(k) - filtered[-1] >= int(min_separation):
                filtered.append(int(k))
        keyframes = np.asarray(filtered, dtype=np.int64)

    keyframes = np.unique(np.clip(keyframes, 0, T - 1))
    return keyframes


def convert_episode(
    traj_h5_path: str,
    frames_base_dir: str,
    out_dir: str,
    *,
    eef_tip_z_hand: float,
) -> None:
    import os

    os.makedirs(out_dir, exist_ok=True)

    cart_full, gp_raw = _load_trajectory_cartesian_and_gripper(traj_h5_path)
    if cart_full.ndim != 2 or cart_full.shape[1] < 6:
        raise ValueError(f"Unexpected cartesian_position shape: {cart_full.shape}")

    T = int(cart_full.shape[0])
    ply_files = _sorted_ply_files(frames_base_dir)

    # Apply hand-root -> fingertip-center offset to positions.
    cart_full_tip = apply_hand_root_to_fingertip_z_offset(cart_full[:, :6], eef_tip_z_hand)

    # Precompute rotations in matrix form for action deltas.
    R_base = np.empty((T, 3, 3), dtype=np.float64)
    for t in range(T):
        R_base[t] = euler_xyz_to_matrix_robomimic_xyz(cart_full_tip[t, 3:6])

    grip_w = gripper_raw_to_width_m(gp_raw)

    # Build state: [pos(3), rot6d(6), gripper_width(1)]
    state = np.empty((T, 10), dtype=np.float64)
    for t in range(T):
        pos = cart_full_tip[t, :3].astype(np.float64, copy=False)
        rot6d = rotation_transfer_matrix_to_6D(R_base[t])
        state[t, 0:3] = pos
        state[t, 3:9] = rot6d
        state[t, 9] = float(grip_w[t])

    # Build action deltas (local-frame delta rotation via right-multiplication).
    action = np.zeros((T, 10), dtype=np.float64)
    for t in range(T - 1):
        dp = state[t + 1, 0:3] - state[t, 0:3]
        dR = R_base[t].T @ R_base[t + 1]  # R_{t+1} = R_t @ dR
        dR6 = rotation_transfer_matrix_to_6D(dR)
        dg = state[t + 1, 9] - state[t, 9]
        action[t, 0:3] = dp
        action[t, 3:9] = dR6
        action[t, 9] = dg

    # Compute gripper PCDs for all steps, then map each t to the next keyframe's PCD.
    gripper_pcd_all = np.empty((T, 4, 3), dtype=np.float64)
    for t in range(T):
        gripper_pcd_all[t] = get_4_points_from_gripper_pos_orient(
            gripper_pos=state[t, 0:3],
            euler_xyz=cart_full_tip[t, 3:6],
            cur_joint_angle=float(state[t, 9]),  # already in 0..0.04
        )

    keyframes = find_gripper_keyframes(state[:, 9])
    keyframes = np.unique(np.concatenate([keyframes, np.asarray([T - 1], dtype=np.int64)]))
    keyframes.sort()

    goal_gripper_pcd_all = np.empty((T, 4, 3), dtype=np.float64)
    for t in range(T):
        k = int(np.searchsorted(keyframes, t, side="left"))
        goal_idx = int(keyframes[min(k, len(keyframes) - 1)])
        goal_gripper_pcd_all[t] = gripper_pcd_all[goal_idx]

    for t in range(T):
        ply_idx = min(t, len(ply_files) - 1) if len(ply_files) > 0 else None
        if ply_idx is None:
            raise FileNotFoundError(f"No .ply files found in frames_base_dir={frames_base_dir}")
        ply_path = ply_files[ply_idx]
        pc_xyz = _read_ply_xyz(ply_path)
        pc_xyz = crop_and_sample_point_cloud(pc_xyz)

        out_path = os.path.join(out_dir, f"{t:06d}.npz")
        np.savez_compressed(
            out_path,
            state=state[t][None, :],
            action=action[t][None, :],
            point_cloud=pc_xyz[None, :],
            gripper_pcd=gripper_pcd_all[t][None, :],
            goal_gripper_pcd=goal_gripper_pcd_all[t][None, :],
            # ply_path=np.asarray(ply_path),
            # t=np.asarray(t, dtype=np.int32),
        )


def _infer_paths_from_episode_dir(episode_dir: str) -> tuple[str, str]:
    import os

    traj_h5 = os.path.join(episode_dir, "trajectory.h5")
    if not os.path.isfile(traj_h5):
        raise FileNotFoundError(f"Could not find trajectory.h5 at {traj_h5}")

    # DROID data layout: recordings/pcds/<cam_id>/frames_base
    pcd_root = os.path.join(episode_dir, "recordings", "pcds")
    if not os.path.isdir(pcd_root):
        raise FileNotFoundError(f"Could not find recordings/pcds at {pcd_root}")

    cam_ids = sorted([d for d in os.listdir(pcd_root) if os.path.isdir(os.path.join(pcd_root, d))])
    if not cam_ids:
        raise FileNotFoundError(f"No camera id folders under {pcd_root}")

    # Use first cam_id by default (caller can override with --frames_base_dir).
    frames_base = os.path.join(pcd_root, cam_ids[0], "frames_base")
    if not os.path.isdir(frames_base):
        raise FileNotFoundError(f"Could not find frames_base at {frames_base}")

    return traj_h5, frames_base


def main() -> None:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Convert a DROID episode into per-timestep .npz files.")
    parser.add_argument(
        "--episode_dir",
        type=str,
        default=None,
        help="Episode folder containing trajectory.h5 and recordings/pcds/*/frames_base",
    )
    parser.add_argument("--traj_h5", type=str, default=None, help="Path to trajectory.h5")
    parser.add_argument("--frames_base_dir", type=str, default=None, help="Path to frames_base directory")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory for per-step npz files (default: <episode_dir>/npz_steps)",
    )
    parser.add_argument(
        "--eef_tip_z_hand",
        type=float,
        default=0.11498470361798314,
        help="Meters to shift from hand-root to fingertip-center along local +z",
    )
    args = parser.parse_args()

    if args.episode_dir is not None:
        traj_h5, frames_base = _infer_paths_from_episode_dir(args.episode_dir)
        if args.traj_h5 is None:
            args.traj_h5 = traj_h5
        if args.frames_base_dir is None:
            args.frames_base_dir = frames_base
        if args.out_dir is None:
            args.out_dir = os.path.join(args.episode_dir, "npz_steps")

    if args.traj_h5 is None or args.frames_base_dir is None:
        raise SystemExit("Provide either --episode_dir or both --traj_h5 and --frames_base_dir")
    if args.out_dir is None:
        args.out_dir = os.path.join(os.path.dirname(os.path.abspath(args.traj_h5)), "npz_steps")

    convert_episode(
        traj_h5_path=args.traj_h5,
        frames_base_dir=args.frames_base_dir,
        out_dir=args.out_dir,
        eef_tip_z_hand=float(args.eef_tip_z_hand),
    )


if __name__ == "__main__":
    main()
