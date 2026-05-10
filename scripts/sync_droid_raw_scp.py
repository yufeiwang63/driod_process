#!/usr/bin/env python3
"""
Sync a minimal subset of each DROID episode from a remote tree via rsync.

For every top-level entry in cam2base_extrinsics.json, pulls only:

  - trajectory.h5  (HDF5; not ``.j5``)
  - metadata*.json (episode metadata beside trajectory)
  - recordings/MP4/<camera_serial>-stereo.mp4
  - recordings/SVO/<camera_serial>.svo

``camera_serial`` values are every numeric string key on each item whose value is
an extrinsics list (e.g. ``\"24400334\"``). If there are several, all matching
stereo/SVO pairs are rsynced (your current JSON has at most one per episode).

Remote layout defaults to ``<remote-root>/<relative_path>/``.

Episodes whose ``relative_path`` contains a ``failure`` path segment (e.g.
``AUTOLab/failure/...``) are never synced.

Episodes that already have all required files locally are skipped by default; use
``--force`` to re-sync them.

If rsync fails for one episode, that episode is skipped and the run continues.

Parallel runs: disjoint ``--start`` / ``--end`` slices over **episode rows**
(sorted by episode id string), half-open like Python: ``start <= i < end``.

Examples::

  python sync_droid_raw_scp.py --ssh yufeiw2@autobot --start 0 --end 9000
  python sync_droid_raw_scp.py --ssh yufeiw2@autobot --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

META_KEYS = frozenset({"relative_path", "source", "metric_type", "quality_metric"})


def relative_path_is_failure(relative_path: str) -> bool:
    """True if ``failure`` is a path segment (e.g. Lab/failure/2023-...)."""
    return "failure" in relative_path.split("/")


def extract_camera_serials(entry: dict) -> list[str]:
    serials = [
        k
        for k, v in entry.items()
        if k not in META_KEYS
        and isinstance(k, str)
        and k.isdigit()
        and isinstance(v, list)
    ]
    serials.sort()
    return serials


def iter_episodes(cam2base_json: Path) -> list[tuple[str, str, list[str]]]:
    """Sorted list of (episode_id, relative_path, camera_serials)."""
    with cam2base_json.open() as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level JSON object in {cam2base_json}")
    rows: list[tuple[str, str, list[str]]] = []
    skipped_bad_entry = 0
    skipped_no_path = 0
    skipped_no_serial = 0
    skipped_failure_path = 0
    for ep_id in sorted(data.keys()):
        entry = data[ep_id]
        if not isinstance(entry, dict):
            skipped_bad_entry += 1
            continue
        rp = entry.get("relative_path")
        if not isinstance(rp, str) or not rp.strip():
            skipped_no_path += 1
            continue
        rp = rp.strip().strip("/")
        if relative_path_is_failure(rp):
            skipped_failure_path += 1
            continue
        serials = extract_camera_serials(entry)
        if not serials:
            skipped_no_serial += 1
            print(f"skip {ep_id!r}: no numeric camera serial keys", file=sys.stderr)
            continue
        rows.append((ep_id, rp, serials))
    total_skip = skipped_bad_entry + skipped_no_path + skipped_no_serial
    if total_skip:
        print(
            f"Skipped {total_skip} JSON rows "
            f"(not dict: {skipped_bad_entry}, no relative_path: {skipped_no_path}, "
            f"bad serial keys: {skipped_no_serial})",
            file=sys.stderr,
        )
    if skipped_failure_path:
        print(
            f"Skipped {skipped_failure_path} rows with 'failure' in relative_path.",
            file=sys.stderr,
        )
    return rows


def all_present(local_root: Path, rel: str, serials: list[str]) -> bool:
    """skip-existing: trajectory, ≥1 metadata JSON, every stereo+svo pair."""
    ep = local_root / rel
    traj = ep / "trajectory.h5"
    meta = list(ep.glob("metadata*.json"))
    if not (traj.is_file() and meta):
        return False
    for serial in serials:
        stereo = ep / "recordings" / "MP4" / f"{serial}-stereo.mp4"
        svo = ep / "recordings" / "SVO" / f"{serial}.svo"
        if not stereo.is_file() or not svo.is_file():
            return False
    return True


def rsync_pull(
    ssh: str,
    remote_root: str,
    rel: str,
    remote_suffix: str,
    dest: Path,
    *,
    dry_run: bool,
    extra_rsync: list[str],
) -> int:
    """rsync one source spec (may contain shell globs on remote). Returns exit code (0 if dry-run)."""
    remote_root = remote_root.rstrip("/")
    remote_src = f"{ssh}:{remote_root}/{rel}/{remote_suffix}"
    cmd = ["rsync", "-avz", "-e", "ssh", *extra_rsync, remote_src, str(dest)]
    print(" ", " ".join(cmd), file=sys.stderr)
    if dry_run:
        return 0
    r = subprocess.run(cmd, check=False)
    return r.returncode if r.returncode is not None else 1


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    default_json = repo_root / "DROID_data/cam2base_extrinsics.json"
    default_local = repo_root / "DROID_data"

    p = argparse.ArgumentParser(
        description="rsync selected DROID episode files from cam2base_extrinsics.json."
    )
    p.add_argument(
        "--cam2base-json",
        type=Path,
        default=default_json,
        help=f"Path to cam2base_extrinsics.json (default: {default_json})",
    )
    p.add_argument(
        "--ssh",
        type=str,
        default="autobot",
        help="SSH rsync host (user@host or ssh-config Host alias).",
    )
    p.add_argument(
        "--remote-root",
        type=str,
        default="/project_data/held/sskrishn/DROID/droid_raw/1.0.1",
        help="Remote directory containing relative_path episode folders.",
    )
    p.add_argument(
        "--local-root",
        type=Path,
        default=default_local,
        help=f"Local root (default: {default_local})",
    )
    p.add_argument(
        "--start",
        type=int,
        default=0,
        help="First episode index (inclusive), after sorting episode ids.",
    )
    p.add_argument(
        "--end",
        type=int,
        default=None,
        help="End index (exclusive). Default: len(episodes).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print rsync commands only.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-sync even when trajectory, metadata*.json, and all stereo/svo pairs already exist locally.",
    )
    p.add_argument(
        "--rsync-extra",
        type=str,
        default="",
        help="Extra rsync args as one string (e.g. '--partial --inplace'). Split on whitespace.",
    )
    args = p.parse_args()

    extra_rsync = [x for x in args.rsync_extra.split() if x]

    cam2base_json = args.cam2base_json.resolve()
    if not cam2base_json.is_file():
        print(f"Missing JSON file: {cam2base_json}", file=sys.stderr)
        return 1

    episodes = iter_episodes(cam2base_json)
    n = len(episodes)
    start = max(0, args.start)
    end = n if args.end is None else args.end
    if start > n:
        print(f"--start {start} beyond length {n}; nothing to do.", file=sys.stderr)
        return 0
    end = min(end, n)
    if end <= start:
        print(
            f"Empty slice: start={start} end={end} (total episodes={n}).",
            file=sys.stderr,
        )
        return 0

    local_root = args.local_root.resolve()
    selected = episodes[start:end]

    print(f"Total episode rows (non-failure, with relative_path + ≥1 serial): {n}", file=sys.stderr)
    print(f"This run: indices [{start}, {end}) → {len(selected)} episodes", file=sys.stderr)

    n_ok = 0
    n_skip_existing = 0
    n_failed = 0
    rsync_missing = False

    for i, (ep_id, rel, serials) in enumerate(selected):
        idx = start + i
        ep_local = local_root / rel

        if not args.force and all_present(local_root, rel, serials):
            n_skip_existing += 1
            print(
                f"[{i + 1}/{len(selected)}] (global {idx + 1}/{n}) skip exists {rel}",
                file=sys.stderr,
            )
            continue

        print(
            f"[{i + 1}/{len(selected)}] (global {idx + 1}/{n}) {ep_id} → {rel} serials={serials}",
            file=sys.stderr,
        )

        ep_local.mkdir(parents=True, exist_ok=True)
        episode_failed = False

        try:
            rc = rsync_pull(
                args.ssh,
                args.remote_root,
                rel,
                "trajectory.h5",
                ep_local,
                dry_run=args.dry_run,
                extra_rsync=extra_rsync,
            )
        except FileNotFoundError:
            print("rsync or ssh not found.", file=sys.stderr)
            rsync_missing = True
            break
        if not args.dry_run and rc != 0:
            print(
                f"  skip episode: trajectory.h5 rsync exit {rc} for {rel!r}",
                file=sys.stderr,
            )
            n_failed += 1
            continue

        # Glob expanded by remote shell; OK if no metadata (warn only).
        rc = rsync_pull(
            args.ssh,
            args.remote_root,
            rel,
            "metadata*.json",
            ep_local,
            dry_run=args.dry_run,
            extra_rsync=extra_rsync,
        )
        if not args.dry_run and rc != 0:
            print(
                f"  warning: metadata rsync exit {rc} for {rel!r} (continuing)",
                file=sys.stderr,
            )

        mp4_dir = ep_local / "recordings" / "MP4"
        svo_dir = ep_local / "recordings" / "SVO"
        mp4_dir.mkdir(parents=True, exist_ok=True)
        svo_dir.mkdir(parents=True, exist_ok=True)

        for serial in serials:
            try:
                rc = rsync_pull(
                    args.ssh,
                    args.remote_root,
                    rel,
                    f"recordings/MP4/{serial}-stereo.mp4",
                    mp4_dir,
                    dry_run=args.dry_run,
                    extra_rsync=extra_rsync,
                )
            except FileNotFoundError:
                print("rsync or ssh not found.", file=sys.stderr)
                rsync_missing = True
                episode_failed = True
                break
            if not args.dry_run and rc != 0:
                print(
                    f"  skip episode: stereo rsync exit {rc} for {rel!r} serial={serial}",
                    file=sys.stderr,
                )
                episode_failed = True
                break
            try:
                rc = rsync_pull(
                    args.ssh,
                    args.remote_root,
                    rel,
                    f"recordings/SVO/{serial}.svo",
                    svo_dir,
                    dry_run=args.dry_run,
                    extra_rsync=extra_rsync,
                )
            except FileNotFoundError:
                print("rsync or ssh not found.", file=sys.stderr)
                rsync_missing = True
                episode_failed = True
                break
            if not args.dry_run and rc != 0:
                print(
                    f"  skip episode: SVO rsync exit {rc} for {rel!r} serial={serial}",
                    file=sys.stderr,
                )
                episode_failed = True
                break

        if rsync_missing:
            break
        if episode_failed:
            n_failed += 1
            continue

        n_ok += 1

    print(
        f"Done: ok={n_ok} skip_existing={n_skip_existing} failed={n_failed}",
        file=sys.stderr,
    )
    if rsync_missing:
        return 1
    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
