"""CLI for backfilling and validating V3 ``scene_bundle.json`` + ``frames_index.json`` (M3.1)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

from d2m.bundle import (
    BundleEngine,
    build_and_write_bundle,
    load_and_validate_bundle,
)


def _auto_discover_poses(run_dir: Path) -> Path | None:
    """Look for a matching ``poses.json`` in sibling/cache pose directories."""
    local_poses = run_dir / "poses.json"
    if local_poses.is_file():
        return local_poses

    cache_root = Path(os.environ.get("D2M_CACHE_DIR", r"C:\d2m_cache"))
    poses_root = cache_root / "poses"
    if not poses_root.is_dir():
        return None

    name = run_dir.name
    candidates = [poses_root / name / "poses.json"]
    # Common prefix stripping (e.g. m2_5_0006_120s -> m2_1_0006_120s or 0006_120s)
    for pdir in sorted(poses_root.iterdir()):
        if pdir.is_dir() and (pdir.name in name or name in pdir.name):
            candidates.append(pdir / "poses.json")

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def cmd_backfill(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        print(f"[d2m-bundle] ERROR: run_dir does not exist: {run_dir}")
        return 2

    bundle_path = run_dir / "scene_bundle.json"
    if bundle_path.is_file() and not args.force:
        print(f"[d2m-bundle] scene_bundle.json already exists in {run_dir} (use --force to overwrite).")
        return 0

    poses_path: Path | None = Path(args.poses).resolve() if args.poses else _auto_discover_poses(run_dir)
    manifest_path: Path | None = Path(args.manifest).resolve() if args.manifest else None
    engine: BundleEngine = args.engine

    bundle, frames_idx = build_and_write_bundle(
        run_dir,
        engine=engine,
        pose_manifest=poses_path,
        manifest_path=manifest_path,
        scene_id=args.scene_id,
    )
    frame_count = frames_idx.frame_count if frames_idx is not None else 0
    has_rig = bool(frames_idx is not None and frames_idx.rig_extrinsics is not None)
    print(
        f"[d2m-bundle] Backfilled {run_dir.name}: engine={bundle.engine}, "
        f"frames={frame_count}, rig_extrinsics={has_rig}, "
        f"splat={bundle.splat_path}, skybox={bundle.skybox_path}"
    )
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve()
    res = load_and_validate_bundle(run_dir)
    for w in res.warnings:
        print(f"[d2m-bundle] WARN: {w}")
    for e in res.errors:
        print(f"[d2m-bundle] ERROR: {e}")
    if not res.valid:
        return 1
    assert res.bundle is not None
    fcount = res.frames_index.frame_count if res.frames_index is not None else 0
    has_rig = bool(res.frames_index is not None and res.frames_index.rig_extrinsics is not None)
    print(
        f"[d2m-bundle] VALID: {res.bundle.scene_id} (engine={res.bundle.engine}, "
        f"frames={fcount}, rig_extrinsics={has_rig}, skybox={res.bundle.skybox_path is not None})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="d2m-bundle",
        description="Backfill and validate V3 scene_bundle.json + frames_index.json contracts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bf = sub.add_parser("backfill", help="Generate scene_bundle.json and frames_index.json for a run.")
    p_bf.add_argument("run_dir", help="Target run output directory containing splat.ply / path.json.")
    p_bf.add_argument("--poses", default=None, help="Optional path to M3 poses.json.")
    p_bf.add_argument("--manifest", default=None, help="Optional path to M1 manifest.json.")
    p_bf.add_argument(
        "--engine",
        default="d2m_v2",
        choices=["d2m_v1", "d2m_v2", "devenav"],
        help="Engine identifier written into scene_bundle.json.",
    )
    p_bf.add_argument("--scene-id", default=None, help="Optional override for scene_id.")
    p_bf.add_argument("--force", action="store_true", help="Overwrite existing scene_bundle.json.")
    p_bf.set_defaults(func=cmd_backfill)

    p_val = sub.add_parser("validate", help="Validate scene_bundle.json and frames_index.json.")
    p_val.add_argument("run_dir", help="Run directory containing scene_bundle.json.")
    p_val.set_defaults(func=cmd_validate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
