#!/usr/bin/env python3
"""
For a DROID episode: read ZED calibration from an .svo, read stereo from *-stereo.mp4,
run FoundationStereo, and save per-frame point clouds as PLY.

By default PLYs are written in the robot base (world) frame only under ``frames_base/``, using
KarlP/droid-style extrinsics in cam2base_extrinsics.json (6-vector: xyz translation + xyz euler).
Use ``--save_camera_frame`` to also save camera-frame clouds under ``frames/``.

Depends on: ZED SDK (pyzed), FoundationStereo deps (torch, omegaconf, open3d), scipy.

Example:
  conda activate foundation_stereo
  python droid_trajectory_foundation_pcd.py \\
    --svo /data/robogen/droid_process/DROID_data/.../23404442.svo \\
    --stereo_mp4 /data/robogen/droid_process/DROID_data/.../23404442-stereo.mp4 \\
    --ckpt_dir /path/to/model_best_bp2.pth

  # With base frame (uses metadata uuid + camera serial from filename):
  python droid_trajectory_foundation_pcd.py ... \\
    --cam2base_json /data/robogen/droid_process/DROID_data/cam2base_extrinsics.json

  # Many episodes, one model load (tab- or space-separated stereo path, optional SVO path):
  python droid_trajectory_foundation_pcd.py \\
    --episodes_file /path/to/episodes.tsv \\
    --continue_on_error

  # PLY output defaults to .../recordings/pcds/<camera_serial>/frames_base/ only.
  # Add --save_camera_frame for .../frames/ (camera frame) as well.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch

# FoundationStereo repo root (sibling of this script's parent `droid_process`)
_SCRIPTS_DIR = Path(__file__).resolve().parent
_DROID_PROCESS_ROOT = _SCRIPTS_DIR.parent
_FS_ROOT = _DROID_PROCESS_ROOT / "FoundationStereo"
if not _FS_ROOT.is_dir():
    raise RuntimeError(f"Expected FoundationStereo at {_FS_ROOT}")
sys.path.insert(0, str(_FS_ROOT))

from omegaconf import OmegaConf  # noqa: E402
from core.foundation_stereo import FoundationStereo  # noqa: E402
from core.utils.utils import InputPadder  # noqa: E402
from Utils import depth2xyzmap, set_seed, toOpen3dCloud  # noqa: E402

_EPISODE_META_SKIP_KEYS = frozenset(
    {"relative_path", "source", "metric_type", "quality_metric"}
)

_TIMING_EMA_ALPHA = 0.15


def _fmt_duration(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.2f}h"
    if seconds >= 60:
        return f"{seconds / 60:.1f}m"
    return f"{seconds:.1f}s"


def extrinsics_vec6_to_T_cam_to_base(extrinsics: list | np.ndarray) -> np.ndarray:
    """Build 4x4 T_cam_to_base from [tx, ty, tz, rx, ry, rz] with rx,ry,rz = euler xyz radians."""
    from scipy.spatial.transform import Rotation as R

    v = np.asarray(extrinsics, dtype=np.float64).reshape(6)
    pos = v[0:3]
    rot_mat = R.from_euler("xyz", v[3:6]).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot_mat
    T[:3, 3] = pos
    return T


def find_episode_metadata_json(stereo_mp4: Path) -> Path | None:
    """.../<episode>/recordings/MP4/*.mp4 -> .../<episode>/metadata*.json"""
    resolved = stereo_mp4.resolve()
    episode_dir = resolved.parent.parent.parent
    matches = sorted(episode_dir.glob("metadata*.json"))
    return matches[0] if matches else None


def load_episode_uuid(metadata_path: Path) -> str:
    with open(metadata_path, "r") as f:
        meta = json.load(f)
    if "uuid" not in meta:
        raise KeyError(f"No 'uuid' in {metadata_path}")
    return str(meta["uuid"])


def camera_serial_from_paths(stereo_mp4: str, svo_path: str | None) -> str:
    stem = Path(stereo_mp4).stem
    if stem.endswith("-stereo"):
        stem = stem[: -len("-stereo")]
    if stem.isdigit():
        return stem
    if svo_path:
        s_stem = Path(svo_path).stem
        if s_stem.isdigit():
            return s_stem
    raise ValueError(
        f"Could not infer ZED serial from stereo stem '{Path(stereo_mp4).stem}'. "
        "Pass --camera_serial explicitly."
    )


def load_cam_to_base_matrix(
    cam2base_json: Path,
    episode_key: str,
    camera_serial: str,
) -> np.ndarray:
    with open(cam2base_json, "r") as f:
        full = json.load(f)
    if episode_key not in full:
        raise KeyError(
            f"Episode key {episode_key!r} not found in {cam2base_json}. "
            "Check uuid in episode metadata.json."
        )
    ep = full[episode_key]
    key = str(camera_serial)
    if key not in ep:
        cam_keys = [
            k
            for k in ep
            if k not in _EPISODE_META_SKIP_KEYS and isinstance(ep[k], list)
        ]
        raise KeyError(
            f"Camera serial {key!r} not under episode {episode_key!r}. "
            f"Available camera keys: {cam_keys}"
        )
    vec = ep[key]
    if not isinstance(vec, list) or len(vec) != 6:
        raise ValueError(f"Bad extrinsics for serial {key}: {vec!r}")
    return extrinsics_vec6_to_T_cam_to_base(vec)


def read_stereo_mp4(video_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load stereo video; return left, right as (N,H,W,3) RGB uint8."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")
    left_list, right_list = [], []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        w = frame.shape[1]
        half = w // 2
        left_list.append(frame[:, :half].copy())
        right_list.append(frame[:, half:].copy())
    cap.release()
    if not left_list:
        raise IOError(f"No frames read from {video_path}")
    return np.stack(left_list), np.stack(right_list)


def load_zed_calibration_from_svo(svo_path: str) -> dict:
    """Intrinsics + baseline + resolution the calibration refers to (meters)."""
    try:
        import pyzed.sl as sl
    except ImportError as e:
        raise ImportError(
            "pyzed is required to read calibration from SVO. "
            "Use e.g. `conda activate foundation_stereo`."
        ) from e

    svo_path = os.path.abspath(svo_path)
    if not os.path.isfile(svo_path):
        raise FileNotFoundError(svo_path)

    init = sl.InitParameters()
    init.set_from_svo_file(svo_path)
    init.svo_real_time_mode = False
    init.coordinate_units = sl.UNIT.METER

    cam = sl.Camera()
    err = cam.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"ZED open failed for {svo_path}: {err}")

    try:
        info = cam.get_camera_information()
        cfg = info.camera_configuration
        calib = cfg.calibration_parameters
        left = calib.left_cam
        K = np.array(
            [[left.fx, 0.0, left.cx], [0.0, left.fy, left.cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        baseline = float(calib.get_camera_baseline())
        res = cfg.resolution
        calib_w = int(res.width)
        calib_h = int(res.height)
        out = {
            "K": K,
            "baseline": baseline,
            "calib_size": (calib_w, calib_h),
            "serial_number": getattr(info, "serial_number", None),
            "camera_model": str(getattr(info, "camera_model", "")),
        }
        return out
    finally:
        cam.close()


def intrinsics_for_image_size(
    K: np.ndarray, calib_size: tuple[int, int], image_wh: tuple[int, int]
) -> np.ndarray:
    """Scale K from calibration resolution to actual left-image (width, height)."""
    cw, ch = calib_size
    iw, ih = image_wh
    if (cw, ch) == (iw, ih):
        return K.copy()
    sx = iw / float(cw)
    sy = ih / float(ch)
    K2 = K.copy()
    K2[0, 0] *= sx
    K2[0, 2] *= sx
    K2[1, 1] *= sy
    K2[1, 2] *= sy
    return K2


def resize_stereo_pair(
    left: np.ndarray, right: np.ndarray, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Resize (N,H,W,3) stacks with the same scale (fx,fy)."""
    if scale >= 1.0 - 1e-6:
        return left, right
    out_l, out_r = [], []
    for i in range(left.shape[0]):
        out_l.append(
            cv2.resize(left[i], (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        )
        out_r.append(
            cv2.resize(right[i], (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        )
    return np.stack(out_l), np.stack(out_r)


def disparity_batch(
    left: np.ndarray,
    right: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    valid_iters: int,
    use_hiera: bool,
) -> np.ndarray:
    """left/right: (N,H,W,3) float/uint8 RGB -> disp (N,H,W) float32."""
    n, h, w, _ = left.shape
    parts = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bl = torch.from_numpy(left[start:end]).permute(0, 3, 1, 2).float().to(device)
        br = torch.from_numpy(right[start:end]).permute(0, 3, 1, 2).float().to(device)
        padder = InputPadder(bl.shape, divis_by=32, force_square=False)
        img0, img1 = padder.pad(bl, br)
        with torch.cuda.amp.autocast(True):
            with torch.no_grad():
                if use_hiera:
                    disp = model.run_hierachical(
                        img0, img1, iters=valid_iters, test_mode=True, small_ratio=0.5
                    )
                else:
                    disp = model.forward(img0, img1, iters=valid_iters, test_mode=True)
        disp = padder.unpad(disp.float()).squeeze(1).cpu().numpy().astype(np.float32)
        parts.append(disp)
    return np.concatenate(parts, axis=0)


def disp_to_xyz_map(
    disp: np.ndarray,
    K_model: np.ndarray,
    baseline: float,
    remove_invisible: bool,
    zmin: float,
) -> np.ndarray:
    d = disp.copy()
    if remove_invisible:
        _yy, xx = np.meshgrid(
            np.arange(d.shape[0]), np.arange(d.shape[1]), indexing="ij"
        )
        us_right = xx - d
        d[us_right < 0] = np.inf
    depth = K_model[0, 0] * baseline / d
    return depth2xyzmap(depth, K_model, zmin=zmin)


def output_dir_from_stereo_mp4(stereo_mp4: str) -> Path:
    """Map .../recordings/MP4/<id>-stereo.mp4 -> .../recordings/pcds/<id>/ (resolved)."""
    mp4_path = Path(stereo_mp4).resolve()
    mp4_parent = mp4_path.parent
    if mp4_parent.name == "MP4":
        pcds_root = mp4_parent.with_name("pcds")
    else:
        pcds_root = mp4_parent / "pcds"
    stem = mp4_path.stem
    episode_id = stem.removesuffix("-stereo") if stem.endswith("-stereo") else stem
    return pcds_root / episode_id


def svo_path_inferred_from_stereo(stereo_mp4: str) -> Path:
    """.../recordings/MP4/<serial>-stereo.mp4 -> .../recordings/SVO/<serial>.svo"""
    p = Path(stereo_mp4).resolve()
    stem = p.stem
    serial = stem.removesuffix("-stereo") if stem.endswith("-stereo") else stem
    return (p.parent.parent / "SVO" / f"{serial}.svo").resolve()


def parse_episodes_file(path: Path) -> list[tuple[str, str]]:
    """Lines: stereo_path [tab|space svo_path]. Blank lines and # comments skipped."""
    pairs: list[tuple[str, str]] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            parts = line.split("\t", 1)
        else:
            parts = line.split(None, 1)
        stereo = parts[0].strip()
        if not stereo:
            continue
        if len(parts) >= 2 and parts[1].strip():
            svo = parts[1].strip()
        else:
            svo = str(svo_path_inferred_from_stereo(stereo))
        pairs.append((stereo, svo))
    return pairs


def run_episode(
    stereo_mp4: str,
    svo: str,
    args: argparse.Namespace,
    model: torch.nn.Module,
    device: torch.device,
) -> int:
    """
    Load video + SVO calib, run disparity, write PLYs. Returns 0 on success, 1 on skip/fail.
    """
    save_camera_ply = args.skip_base_transform or args.save_camera_frame

    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
    else:
        out_dir = output_dir_from_stereo_mp4(stereo_mp4)
    frames_dir = out_dir / "frames"
    frames_base_dir = out_dir / "frames_base"
    logging.info("Output directory: %s", out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_camera_ply:
        frames_dir.mkdir(parents=True, exist_ok=True)

    T_cam_to_base: np.ndarray | None = None
    episode_key_used: str | None = None
    serial_used: str | None = None
    if not args.skip_base_transform:
        cam2base_path = Path(args.cam2base_json)
        if not cam2base_path.is_file():
            logging.error(
                "cam2base file not found at %s (required for base/world frame export; "
                "use --skip_base_transform for camera-frame only).",
                cam2base_path,
            )
            return 1
        episode_key_used = args.episode_key
        if episode_key_used is None:
            md_path = (
                Path(args.metadata_json).resolve()
                if args.metadata_json
                else find_episode_metadata_json(Path(stereo_mp4))
            )
            if md_path is None or not md_path.is_file():
                logging.error(
                    "Could not find episode metadata.json (use --metadata_json or --episode_key) "
                    "for %s",
                    stereo_mp4,
                )
                return 1
            episode_key_used = load_episode_uuid(md_path)
            logging.info("Episode key from %s: %s", md_path, episode_key_used)
        else:
            logging.info("Episode key from --episode_key: %s", episode_key_used)

        serial_used = args.camera_serial or camera_serial_from_paths(stereo_mp4, svo)
        logging.info("Camera serial for cam2base lookup: %s", serial_used)
        try:
            T_cam_to_base = load_cam_to_base_matrix(
                cam2base_path, episode_key_used, serial_used
            )
        except (KeyError, ValueError) as ex:
            logging.error("cam2base lookup failed: %s", ex)
            return 1
        frames_base_dir.mkdir(parents=True, exist_ok=True)
        logging.info("Will save robot-base-frame PLYs under %s", frames_base_dir)

    try:
        calib = load_zed_calibration_from_svo(svo)
    except Exception as ex:
        logging.error("SVO calibration failed for %s: %s", svo, ex)
        return 1

    if (
        T_cam_to_base is not None
        and calib.get("serial_number") is not None
        and serial_used is not None
        and str(calib["serial_number"]) != str(serial_used)
    ):
        logging.warning(
            "SVO serial %s does not match cam2base serial %s — verify SVO matches this stereo camera.",
            calib["serial_number"],
            serial_used,
        )
    K_svo = calib["K"]
    baseline = calib["baseline"]
    calib_size = calib["calib_size"]

    try:
        left, right = read_stereo_mp4(stereo_mp4)
    except OSError as ex:
        logging.error("Could not read stereo video %s: %s", stereo_mp4, ex)
        return 1

    if left.shape[0] != right.shape[0]:
        logging.error("Left/right frame count mismatch for %s", stereo_mp4)
        return 1
    n_total = left.shape[0]
    if args.max_frames > 0:
        n_use = min(args.max_frames, n_total)
        left, right = left[:n_use], right[:n_use]
    else:
        n_use = n_total

    ih, iw = left.shape[1], left.shape[2]
    K_vid = intrinsics_for_image_size(K_svo, calib_size, (iw, ih))
    if (iw, ih) != calib_size:
        logging.warning(
            "Video resolution %s differs from SVO calibration %s; intrinsics were scaled.",
            (iw, ih),
            calib_size,
        )

    left_s, right_s = resize_stereo_pair(left, right, args.image_scale)
    K_model = K_vid.copy()
    K_model[:2, :] *= float(args.image_scale)

    meta_save = {
        "svo": os.path.abspath(svo),
        "stereo_mp4": os.path.abspath(stereo_mp4),
        "baseline_m": baseline,
        "K_video_resolution": K_vid.tolist(),
        "K_model_resolution": K_model.tolist(),
        "calib_size_wh": list(calib_size),
        "video_size_wh": [iw, ih],
        "image_scale": args.image_scale,
        "num_frames": n_use,
        "serial_number": calib["serial_number"],
        "camera_model": calib["camera_model"],
        "cam2base_json": os.path.abspath(args.cam2base_json),
        "episode_key": episode_key_used,
        "camera_serial_cam2base": serial_used,
        "T_cam_to_base": T_cam_to_base.tolist() if T_cam_to_base is not None else None,
    }
    with open(out_dir / "calibration.json", "w") as f:
        json.dump(meta_save, f, indent=2)

    logging.info(
        "Running FoundationStereo on %d frames (batch=%d, scale=%s)...",
        n_use,
        args.batch_size,
        args.image_scale,
    )
    disp = disparity_batch(
        left_s.astype(np.float32),
        right_s.astype(np.float32),
        model,
        device,
        args.batch_size,
        args.valid_iters,
        bool(args.hiera),
    )

    for i in range(n_use):
        xyz = disp_to_xyz_map(
            disp[i],
            K_model.copy(),
            baseline,
            remove_invisible=bool(args.remove_invisible),
            zmin=args.z_min,
        )
        rgb = left_s[i]
        if rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        pcd = toOpen3dCloud(xyz.reshape(-1, 3), rgb.reshape(-1, 3))
        pts = np.asarray(pcd.points)
        keep = (
            np.isfinite(pts).all(axis=1)
            & (pts[:, 2] > args.z_min)
            & (pts[:, 2] <= args.z_far)
        )
        idx = np.where(keep)[0]
        pcd = pcd.select_by_index(idx)
        if save_camera_ply:
            o3d.io.write_point_cloud(str(frames_dir / f"{i:06d}.ply"), pcd)

        if T_cam_to_base is not None:
            pcd_base = o3d.geometry.PointCloud()
            pcd_base.points = o3d.utility.Vector3dVector(np.asarray(pcd.points))
            pcd_base.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors))
            pcd_base.transform(T_cam_to_base)
            o3d.io.write_point_cloud(str(frames_base_dir / f"{i:06d}.ply"), pcd_base)

    if save_camera_ply:
        logging.info("Wrote %d camera-frame point clouds to %s", n_use, frames_dir)
    if T_cam_to_base is not None:
        logging.info("Wrote %d base-frame point clouds to %s", n_use, frames_base_dir)
    return 0


def load_foundation_model(ckpt_dir: str, valid_iters: int, device: str):
    ckpt_dir = os.path.abspath(ckpt_dir)
    cfg_path = Path(ckpt_dir).parent / "cfg.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing cfg.yaml next to checkpoint: {cfg_path}")
    cfg = OmegaConf.load(str(cfg_path))
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"
    cfg["valid_iters"] = valid_iters
    args = OmegaConf.create(cfg)
    model = FoundationStereo(args)
    ckpt = torch.load(ckpt_dir, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DROID stereo MP4 + ZED SVO calibration → per-frame PLY (FoundationStereo)."
    )
    parser.add_argument(
        "--svo",
        default=str(
            _DROID_PROCESS_ROOT
            / "DROID_data/Mon_Aug__7_13:07:49_2023/recordings/SVO/23404442.svo"
        ),
        help="Path to the .svo for this camera (calibration only).",
    )
    parser.add_argument(
        "--stereo_mp4",
        default=str(
            _DROID_PROCESS_ROOT
            / "DROID_data/Mon_Aug__7_13:07:49_2023/recordings/MP4/23404442-stereo.mp4"
        ),
        help="Concatenated left|right stereo video.",
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        help="FoundationStereo checkpoint .pth (cfg.yaml must sit beside it).",
        default=str(
            _FS_ROOT
            / "pretrained_models/model_best_bp2.pth"
        ),
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help=(
            "Output directory (creates frames_base/ and calibration.json by default). "
            "Default: derived from --stereo_mp4 as .../recordings/pcds/<episode_id>/."
        ),
    )
    parser.add_argument(
        "--image_scale",
        type=float,
        default=0.25,
        help="Resize factor for stereo before inference (matches droid_inference default).",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--max_frames",
        type=int,
        default=-1,
        help="If >0, only process this many frames (debug).",
    )
    parser.add_argument(
        "--z_far",
        type=float,
        default=10.0,
        help="Drop points with camera-frame Z beyond this (meters).",
    )
    parser.add_argument(
        "--z_min",
        type=float,
        default=0.05,
        help="Minimum depth (meters); passed through depth2xyzmap.",
    )
    parser.add_argument(
        "--remove_invisible",
        type=int,
        default=1,
        help="Mask disparity where right match would leave the image (same as run_demo).",
    )
    parser.add_argument("--hiera", type=int, default=0, help="Use hierarchical inference.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--cam2base_json",
        type=str,
        default=str(_DROID_PROCESS_ROOT / "DROID_data/cam2base_extrinsics.json"),
        help="cam2base_extrinsics.json (HuggingFace KarlP/droid format).",
    )
    parser.add_argument(
        "--metadata_json",
        type=str,
        default=None,
        help="Episode metadata.json (uses field 'uuid'). Default: discover next to stereo MP4.",
    )
    parser.add_argument(
        "--episode_key",
        type=str,
        default=None,
        help="Explicit episode key in cam2base JSON (overrides metadata uuid).",
    )
    parser.add_argument(
        "--camera_serial",
        type=str,
        default=None,
        help="ZED serial string matching cam2base JSON (default: inferred from mp4/svo stem).",
    )
    parser.add_argument(
        "--save_camera_frame",
        action="store_true",
        help="Also save camera-frame PLY under frames/ (default: base/world frame only in frames_base/).",
    )
    parser.add_argument(
        "--skip_base_transform",
        action="store_true",
        help="Only save camera-frame PLY under frames/ (no frames_base/); ignores cam2base.",
    )
    parser.add_argument(
        "--episodes_file",
        type=str,
        default=None,
        help=(
            "Process many (stereo, SVO) pairs in one run: one stereo path per line, "
            "optional tab or space then SVO path; SVO defaults from recordings layout. "
            "FoundationStereo is loaded once."
        ),
    )
    parser.add_argument(
        "--continue_on_error",
        action="store_true",
        help="After a failed episode, continue with the rest (only applies with multiple episodes).",
    )
    parser.add_argument(
        "--empty_cuda_cache",
        action="store_true",
        help="Call torch.cuda.empty_cache() after each episode (multi-episode runs).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    set_seed(args.seed)
    torch.set_grad_enabled(False)

    if args.skip_base_transform and args.save_camera_frame:
        logging.warning(
            "--skip_base_transform implies camera-frame only; --save_camera_frame is redundant."
        )

    if args.episodes_file:
        ep_path = Path(args.episodes_file).resolve()
        if not ep_path.is_file():
            logging.error("episodes_file not found: %s", ep_path)
            return 1
        episodes = parse_episodes_file(ep_path)
        if not episodes:
            logging.error("No episodes in %s", ep_path)
            return 1
        if len(episodes) > 1 and args.out_dir:
            logging.warning(
                "--out_dir is ignored when processing multiple episodes (using path per stereo)."
            )
    else:
        episodes = [(args.stereo_mp4, args.svo)]

    device = torch.device(args.device)
    t_load0 = time.perf_counter()
    logging.info("Loading FoundationStereo once from %s ...", args.ckpt_dir)
    try:
        model = load_foundation_model(args.ckpt_dir, args.valid_iters, args.device)
    except Exception as ex:
        logging.error("Failed to load model: %s", ex)
        return 1
    logging.info(
        "Model load wall time: %s (%.2fs)",
        _fmt_duration(time.perf_counter() - t_load0),
        time.perf_counter() - t_load0,
    )

    failed = 0
    n_ep = len(episodes)
    total_ep_wall = 0.0
    ema_ep: float | None = None

    for ei, (stereo_mp4, svo) in enumerate(episodes):
        logging.info("=== Episode %d / %d ===", ei + 1, n_ep)
        ep_args = args
        if len(episodes) > 1:
            ep_args = argparse.Namespace(**vars(args))
            ep_args.out_dir = None
        t0 = time.perf_counter()
        try:
            code = run_episode(stereo_mp4, svo, ep_args, model, device)
        except Exception as ex:
            logging.exception("Unexpected error processing %s: %s", stereo_mp4, ex)
            code = 1
        elapsed = time.perf_counter() - t0
        total_ep_wall += elapsed
        done = ei + 1
        cum_avg = total_ep_wall / done
        if ema_ep is None:
            ema_ep = elapsed
        else:
            ema_ep = _TIMING_EMA_ALPHA * elapsed + (1.0 - _TIMING_EMA_ALPHA) * ema_ep
        remaining = n_ep - done
        eta_cum = cum_avg * remaining
        eta_ema = ema_ep * remaining
        logging.info(
            "Trajectory timing: this=%.2fs (%s) | cumulative_avg=%.2fs/ep | EMA(α=%s)=%.2fs/ep | "
            "remaining_episodes=%d | ETA_rest(cum_avg)=%s | ETA_rest(ema)=%s",
            elapsed,
            _fmt_duration(elapsed),
            cum_avg,
            _TIMING_EMA_ALPHA,
            ema_ep,
            remaining,
            _fmt_duration(eta_cum) if remaining else "0s",
            _fmt_duration(eta_ema) if remaining else "0s",
        )
        if code != 0:
            failed += 1
            if not args.continue_on_error:
                return 1
        if (
            args.empty_cuda_cache
            and len(episodes) > 1
            and ei + 1 < len(episodes)
            and torch.cuda.is_available()
        ):
            torch.cuda.empty_cache()

    if n_ep > 1:
        logging.info(
            "All %d episode(s) wall time (excl. model load): %s (avg %.2fs/ep)",
            n_ep,
            _fmt_duration(total_ep_wall),
            total_ep_wall / n_ep,
        )

    if failed:
        logging.error("Finished with %d failed episode(s).", failed)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
