#!/usr/bin/env python3
"""
Read stereo baseline (and optional calibration details) from a ZED .svo file.

Requires the ZED SDK Python bindings (pyzed), e.g. after:
  conda activate foundation_stereo
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Print ZED stereo baseline embedded in a recorded .svo file."
    )
    parser.add_argument(
        "svo_path",
        nargs="?",
        default=(
            "/data/robogen/droid_process/DRIOD_data/"
            "Mon_Aug__7_13:07:49_2023/recordings/SVO/23404442.svo"
        ),
        help="Path to the .svo recording",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.svo_path):
        print(f"Error: file not found: {args.svo_path}", file=sys.stderr)
        return 1

    try:
        import pyzed.sl as sl
    except ImportError:
        print(
            "Error: `pyzed` is not importable. Use an environment with the ZED SDK "
            "Python API installed, e.g.\n  conda activate foundation_stereo",
            file=sys.stderr,
        )
        return 1

    init = sl.InitParameters()
    init.set_from_svo_file(os.path.abspath(args.svo_path))
    init.svo_real_time_mode = False
    init.coordinate_units = sl.UNIT.METER

    cam = sl.Camera()
    err = cam.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"Failed to open SVO: {err}", file=sys.stderr)
        return 1

    try:
        info = cam.get_camera_information()
        calib = info.camera_configuration.calibration_parameters

        baseline_m = calib.get_camera_baseline()

        print(f"SVO path:     {os.path.abspath(args.svo_path)}")
        if getattr(info, "serial_number", None) is not None:
            print(f"Serial:       {info.serial_number}")
        if getattr(info, "camera_model", None) is not None:
            print(f"Camera model: {info.camera_model}")

        print(f"Baseline:     {baseline_m:.8f} m  ({baseline_m * 1000:.6f} mm)")

        st = getattr(calib, "stereo_transform", None)
        if st is not None and hasattr(st, "m"):
            m = st.m
            print(
                "Stereo translation from stereo_transform.m[:3, 3] (meters): "
                f"[{m[0, 3]:.8f}, {m[1, 3]:.8f}, {m[2, 3]:.8f}]"
            )
    finally:
        cam.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
