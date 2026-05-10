#!/usr/bin/env python3
"""
Run droid_trajectory_foundation_pcd.py on every *-stereo.mp4 under DROID_data.

Stereo paths are collected with rglob, sorted lexicographically, then sliced with
--start / --end (half-open) for parallel workers.

For each stereo file, the matching SVO is assumed at:
  .../recordings/SVO/<serial>.svo
where <serial> is the stereo stem without the ``-stereo`` suffix.

By default runs **one** ``droid_trajectory_foundation_pcd.py`` process with
``--episodes_file`` so FoundationStereo loads **once** for the whole slice. Use
``--no-reuse-model`` for one subprocess per episode (legacy).

Extra arguments after ``--`` are forwarded to droid_trajectory_foundation_pcd.py, e.g.::

  python batch_droid_trajectory_foundation_pcd.py --start 0 --end 10 -- \\
    --device cuda:0 --batch_size 4 --continue_on_error --empty_cuda_cache

Examples::

  # List count only
  python batch_droid_trajectory_foundation_pcd.py --list-only

  # First 100 episodes (worker 0)
  python batch_droid_trajectory_foundation_pcd.py --start 0 --end 100

  # Skip when frames_base already has PLYs
  python batch_droid_trajectory_foundation_pcd.py --skip-existing --start 0 --end 100
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


_SCRIPTS_DIR = Path(__file__).resolve().parent
_DROID_PROCESS_ROOT = _SCRIPTS_DIR.parent
_DEFAULT_DROID_DATA = _DROID_PROCESS_ROOT / "DROID_data"
_FOUNDATION_SCRIPT = _SCRIPTS_DIR / "droid_trajectory_foundation_pcd.py"


def discover_stereo_videos(droid_data: Path) -> list[Path]:
    paths = sorted(droid_data.rglob("*-stereo.mp4"))
    return [p.resolve() for p in paths if p.is_file()]


def svo_path_for_stereo(stereo: Path) -> Path:
    stem = stereo.stem
    serial = stem.removesuffix("-stereo") if stem.endswith("-stereo") else stem
    return (stereo.parent.parent / "SVO" / f"{serial}.svo").resolve()


def expected_pcd_out_dir(stereo: Path) -> Path:
    """Match droid_trajectory_foundation_pcd.output_dir_from_stereo_mp4."""
    mp4_path = stereo.resolve()
    parent = mp4_path.parent
    if parent.name == "MP4":
        pcds_root = parent.with_name("pcds")
    else:
        pcds_root = parent / "pcds"
    stem = mp4_path.stem
    episode_id = stem.removesuffix("-stereo") if stem.endswith("-stereo") else stem
    return pcds_root / episode_id


def frames_base_has_ply(out_dir: Path) -> bool:
    fb = out_dir / "frames_base"
    if not fb.is_dir():
        return False
    return any(fb.glob("*.ply"))


def main() -> int:
    p = argparse.ArgumentParser(
        description="Batch-run droid_trajectory_foundation_pcd on all *-stereo.mp4 under DROID_data."
    )
    p.add_argument(
        "--droid-data",
        type=Path,
        default=_DEFAULT_DROID_DATA,
        help=f"Root DROID_data directory (default: {_DEFAULT_DROID_DATA})",
    )
    p.add_argument(
        "--foundation-script",
        type=Path,
        default=_FOUNDATION_SCRIPT,
        help="Path to droid_trajectory_foundation_pcd.py",
    )
    p.add_argument("--start", type=int, default=0, help="First index (inclusive).")
    p.add_argument(
        "--end",
        type=int,
        default=None,
        help="End index (exclusive). Default: len(stereo list).",
    )
    p.add_argument(
        "--list-only",
        action="store_true",
        help="Print sorted stereo paths and counts, then exit.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print subprocess commands without running.",
    )
    p.set_defaults(reuse_model=True)
    p.add_argument(
        "--no-reuse-model",
        dest="reuse_model",
        action="store_false",
        help="One subprocess per episode (reloads FoundationStereo every time).",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip stereo if frames_base/*.ply already exists for default out_dir.",
    )
    p.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Exit on first foundation script failure (default: continue).",
    )
    args, forwarded = p.parse_known_args()

    droid_data = args.droid_data.resolve()
    if not droid_data.is_dir():
        print(f"Not a directory: {droid_data}", file=sys.stderr)
        return 1

    script = args.foundation_script.resolve()
    if not script.is_file():
        print(f"Missing script: {script}", file=sys.stderr)
        return 1

    stereos = discover_stereo_videos(droid_data)
    n = len(stereos)
    start = max(0, args.start)
    end = n if args.end is None else args.end
    end = min(end, n)

    print(f"Found {n} *-stereo.mp4 under {droid_data}", file=sys.stderr)
    if args.list_only:
        for path in stereos:
            print(path)
        return 0

    if start >= n:
        print(f"--start {start} >= count {n}; nothing to do.", file=sys.stderr)
        return 0
    if end <= start:
        print(f"Empty slice [{start}, {end}).", file=sys.stderr)
        return 0

    selected = stereos[start:end]
    print(
        f"Processing indices [{start}, {end}) → {len(selected)} files",
        file=sys.stderr,
    )

    to_run: list[tuple[int, Path, Path]] = []
    skipped = 0
    for i, stereo in enumerate(selected):
        global_idx = start + i
        svo = svo_path_for_stereo(stereo)
        if not svo.is_file():
            print(
                f"[{i + 1}/{len(selected)}] (idx {global_idx}) skip (missing SVO): {stereo}\n  expected {svo}",
                file=sys.stderr,
            )
            skipped += 1
            continue

        out_dir = expected_pcd_out_dir(stereo)
        if args.skip_existing and frames_base_has_ply(out_dir):
            print(
                f"[{i + 1}/{len(selected)}] (idx {global_idx}) skip-existing: {stereo}",
                file=sys.stderr,
            )
            skipped += 1
            continue

        to_run.append((global_idx, stereo, svo))

    if not to_run:
        print(f"Nothing to run (skipped={skipped}).", file=sys.stderr)
        return 0

    if args.reuse_model:
        extra = list(forwarded)
        if not args.stop_on_error and "--continue_on_error" not in extra:
            extra.insert(0, "--continue_on_error")

        if args.dry_run:
            print(
                f"Dry-run: single process, model loaded once, {len(to_run)} episode(s):",
                file=sys.stderr,
            )
            for _, stereo, svo in to_run:
                print(f"  {stereo}\t{svo}", file=sys.stderr)
            print(f"  extra: {' '.join(extra)}", file=sys.stderr)
            return 0

        tpath: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix="_episodes.tsv",
                delete=False,
                encoding="utf-8",
            ) as f:
                tpath = f.name
                for global_idx, stereo, svo in to_run:
                    f.write(f"{stereo}\t{svo}\n")

            cmd = [
                sys.executable,
                str(script),
                "--episodes_file",
                tpath,
                *extra,
            ]
            print(
                f"Single run with {len(to_run)} episode(s), model loaded once: {' '.join(cmd)}",
                file=sys.stderr,
            )
            r = subprocess.run(cmd, cwd=str(_DROID_PROCESS_ROOT))
            return r.returncode or 0
        finally:
            if tpath:
                try:
                    os.unlink(tpath)
                except OSError:
                    pass

    ok = 0
    failed = 0
    for j, (global_idx, stereo, svo) in enumerate(to_run):
        cmd = [
            sys.executable,
            str(script),
            "--stereo_mp4",
            str(stereo),
            "--svo",
            str(svo),
            *forwarded,
        ]
        print(
            f"[{j + 1}/{len(to_run)}] (idx {global_idx}) {' '.join(cmd)}",
            file=sys.stderr,
        )
        if args.dry_run:
            ok += 1
            continue

        r = subprocess.run(cmd, cwd=str(_DROID_PROCESS_ROOT))
        if r.returncode != 0:
            print(
                f"[{j + 1}/{len(to_run)}] (idx {global_idx}) failed (exit {r.returncode}): {stereo}",
                file=sys.stderr,
            )
            failed += 1
            if args.stop_on_error:
                return r.returncode or 1
        else:
            ok += 1

    print(f"Done: ok={ok} skipped={skipped} failed={failed}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
