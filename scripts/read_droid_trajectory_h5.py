#!/usr/bin/env python3
"""
Inspect a DROID raw episode trajectory.h5 (HDF5): structure, metadata, samples, plots.

Requires: h5py (pip install h5py). Optional plotting: matplotlib.

Example:
  python read_droid_trajectory_h5.py \\
    /data/robogen/droid_process/DROID_data/Mon_Aug__7_13:07:49_2023/trajectory.h5

  python read_droid_trajectory_h5.py trajectory.h5 --plot --plot-out /tmp/traj.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


def _fmt_attr_val(val: Any) -> str:
    import numpy as np

    if isinstance(val, np.ndarray):
        if val.dtype == object:
            lines = "\n    ".join(str(x) for x in val.ravel().tolist())
            return f"array(object), shape={val.shape}:\n    {lines}"
        return f"array({val.dtype}), shape={val.shape}, sample={np.array2string(val.flat[:8], precision=4)}..."
    if isinstance(val, (bytes, bytearray)):
        return repr(val[:200])
    return repr(val)


def print_attrs(obj, title: str = "Attributes") -> None:
    keys = list(obj.attrs.keys())
    if not keys:
        return
    print(f"\n=== {title} ===")
    for k in sorted(keys):
        print(f"  {k}: {_fmt_attr_val(obj.attrs[k])}")


def walk_tree(group: Any, prefix: str = "") -> None:
    import h5py

    for key in sorted(group.keys()):
        path = f"{prefix}/{key}" if prefix else key
        obj = group[key]
        if isinstance(obj, h5py.Dataset):
            print(f"D {path}  shape={obj.shape} dtype={obj.dtype}")
        elif isinstance(obj, h5py.Group):
            if obj.attrs:
                print_attrs(obj, f"group {path}")
            walk_tree(obj, path)


def print_numeric_summary(f) -> None:
    import h5py
    import numpy as np

    def visit(name: str, obj: Any) -> None:
        if not isinstance(obj, h5py.Dataset):
            return
        x = obj[()]
        if x.dtype.kind not in "fiub":
            return
        if x.size == 0:
            return
        xf = x.astype(np.float64) if x.dtype.kind in "fiu" else x.astype(float)
        print(
            f"  {name}: shape={x.shape} min={np.nanmin(xf):.6g} max={np.nanmax(xf):.6g} mean={np.nanmean(xf):.6g}"
        )

    print("\n=== Numeric dataset summary (min / max / mean) ===")
    f.visititems(visit)


def dump_dataset(f, path: str, head: int) -> None:
    import numpy as np

    if path not in f:
        raise KeyError(f"No dataset or group at path: {path}")
    ds = f[path]
    import h5py

    if isinstance(ds, h5py.Group):
        print(f"{path} is a group; use --tree or choose a dataset path.")
        return
    arr = ds[()]
    print(f"\n=== {path} shape={arr.shape} dtype={arr.dtype} ===")
    sl = arr[:head] if arr.ndim >= 1 else arr
    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    print(np.array2string(sl))


def plot_trajectory(f, out_path: Path | None, show: bool) -> None:
    import numpy as np

    try:
        import matplotlib

        if show:
            matplotlib.use("TkAgg")
        else:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise RuntimeError("Plotting needs matplotlib: pip install matplotlib") from e

    t = np.arange(f["action"]["joint_position"].shape[0])
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    q_obs = f["observation"]["robot_state"]["joint_positions"][()]
    axes[0].plot(t, q_obs, linewidth=0.8)
    axes[0].set_ylabel("joint pos (obs)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend([f"q{i}" for i in range(q_obs.shape[1])], loc="upper right", fontsize=7, ncol=2)

    cart_obs = f["observation"]["robot_state"]["cartesian_position"][()]
    axes[1].plot(t, cart_obs[:, :3], linewidth=0.9)
    axes[1].set_ylabel("cartesian obs (xyz m)")
    axes[1].grid(True, alpha=0.3)

    g_obs = f["observation"]["robot_state"]["gripper_position"][()]
    g_cmd = f["action"]["gripper_position"][()]
    axes[2].plot(t, g_obs, label="gripper obs", linewidth=1.0)
    axes[2].plot(t, g_cmd, label="gripper cmd", linewidth=1.0, alpha=0.7)
    axes[2].set_ylabel("gripper")
    axes[2].set_xlabel("timestep")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    title_bits = []
    if "current_task" in f.attrs:
        title_bits.append(str(f.attrs["current_task"]))
    if "robot_serial_number" in f.attrs:
        title_bits.append(str(f.attrs["robot_serial_number"]))
    fig.suptitle(" | ".join(title_bits)[:200])
    fig.tight_layout()

    if out_path is not None:
        fig.savefig(out_path, dpi=150)
        print(f"\nSaved plot to {out_path}")

    if show:
        try:
            plt.show()
        except Exception as ex:
            print(f"(Could not open interactive plot window: {ex})")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read and display DROID trajectory.h5 (HDF5 episode trajectory)."
    )
    parser.add_argument(
        "trajectory_h5",
        nargs="?",
        default="/data/robogen/droid_process/DROID_data/Mon_Oct_16_16:27:42_2023/trajectory.h5",
        type=str,
        help="Path to trajectory.h5",
    )
    parser.add_argument(
        "--no-tree",
        action="store_true",
        help="Skip printing the full group/dataset tree.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip numeric min/max/mean summary for datasets.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Print first --head rows of this dataset (e.g. action/joint_position).",
    )
    parser.add_argument("--head", type=int, default=8, help="Rows for --dataset preview.")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a simple multi-panel plot (joints, Cartesian xyz, gripper).",
    )
    parser.add_argument(
        "--plot-out",
        type=str,
        default=None,
        help="PNG path for --plot (default: trajectory_h5 with .png suffix).",
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Try to open an interactive window after saving (needs display).",
    )
    args = parser.parse_args()

    path = Path(args.trajectory_h5)
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return 1

    try:
        import h5py
    except ImportError:
        print("Install h5py: pip install h5py", file=sys.stderr)
        return 1

    with h5py.File(path, "r") as f:
        print(f"File: {path.resolve()}")
        print_attrs(f, "Root metadata")

        if not args.no_tree:
            print("\n=== HDF5 tree ===")
            walk_tree(f)

        if not args.no_summary:
            print_numeric_summary(f)

        if args.dataset:
            dump_dataset(f, args.dataset, args.head)

        if args.plot:
            out = args.plot_out
            if out is None:
                out = str(path.with_suffix(".png"))
            plot_trajectory(f, Path(out), args.show_plot)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
