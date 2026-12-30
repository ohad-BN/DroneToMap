"""CLI for building 3D voxel collision grids from splat.ply + path.json (M3.3)."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from d2m.bundle import load_and_validate_bundle, write_scene_bundle
from d2m.collision.voxel_grid import (
    build_collision_grid,
    encode_collision_grid,
    load_ply_collision_points,
)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(raw)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def cmd_build(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    run_dir = Path(args.run_dir).resolve()
    ply_path = Path(args.ply).resolve() if args.ply else (run_dir / "splat.ply")
    path_json = Path(args.path).resolve() if args.path else (run_dir / "path.json")

    if not ply_path.is_file():
        print(f"[d2m-collision] ERROR: Missing splat.ply: {ply_path}")
        return 2
    if not path_json.is_file():
        print(f"[d2m-collision] ERROR: Missing path.json: {path_json}")
        return 2

    path_data = json.loads(path_json.read_text(encoding="utf-8"))
    frames = path_data.get("frames", [])
    if not frames:
        print(f"[d2m-collision] ERROR: No frames in {path_json}")
        return 2
    path_xyz = np.asarray([f["pos"] for f in frames], dtype=np.float64)

    xyz, opacity, scale_max = load_ply_collision_points(ply_path)
    grid, origin, stats = build_collision_grid(
        xyz,
        opacity,
        scale_max,
        path_xyz,
        voxel_m=float(args.voxel),
        min_opacity=float(args.min_opacity),
        max_scale_m=float(args.max_scale),
        min_group=int(args.min_group),
        grow_steps=int(args.grow_steps),
        tube_radius_m=float(args.tube_radius),
        margin_m=float(args.margin),
    )
    compressed, meta = encode_collision_grid(grid, origin, float(stats["voxel_m"]), stats=stats)

    _atomic_write_bytes(run_dir / "collision_grid.bin", compressed)
    _atomic_write_json(run_dir / "collision_meta.json", meta)

    # Update scene_bundle.json if present
    if (run_dir / "scene_bundle.json").is_file():
        res = load_and_validate_bundle(run_dir)
        if res.bundle is not None:
            updated = res.bundle.model_copy(
                update={
                    "collision_meta_json": "collision_meta.json",
                    "collision_grid_bin": "collision_grid.bin",
                }
            )
            write_scene_bundle(updated, run_dir / "scene_bundle.json")

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(
        f"[d2m-collision] Built {run_dir.name} in {elapsed_s}s: "
        f"dims={stats['dims']}, solid={stats['solid_voxels']}, "
        f"bin={len(compressed) / 1024:.1f} KB, "
        f"path_blocked={stats['path_blocked_pct']}%, ray_hit={stats['ray_hit_pct']}%"
    )
    return 0


def cmd_hologram(args: argparse.Namespace) -> int:
    from d2m.collision.hologram_points import HOLOGRAM_POINTS_FILE, write_hologram_points

    t0 = time.perf_counter()
    run_dir = Path(args.run_dir).resolve()
    ply_path = Path(args.ply).resolve() if args.ply else (run_dir / "splat.ply")
    if not ply_path.is_file():
        print(f"[d2m-collision] ERROR: Missing splat.ply: {ply_path}")
        return 2
    out_path = write_hologram_points(
        ply_path,
        run_dir / HOLOGRAM_POINTS_FILE,
        min_opacity=float(args.min_opacity),
        voxel_m=float(args.voxel),
        max_points=int(args.max_points),
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[d2m-collision] Wrote {out_path.name} ({size_kb:.1f} KB) in {time.perf_counter() - t0:.2f}s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="d2m-collision",
        description="Build voxel occupancy collision grids from splat.ply + path.json.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_build = sub.add_parser("build", help="Build collision_grid.bin + collision_meta.json.")
    p_build.add_argument("run_dir", help="Run output directory containing splat.ply & path.json.")
    p_build.add_argument("--ply", default=None, help="Optional override path to splat.ply.")
    p_build.add_argument("--path", default=None, help="Optional override path to path.json.")
    p_build.add_argument("--voxel", type=float, default=0.20, help="Base voxel size in meters (default: 0.20).")
    p_build.add_argument("--min-opacity", type=float, default=0.50, help="Min Gaussian opacity (0..1).")
    p_build.add_argument("--max-scale", type=float, default=1.0, help="Max Gaussian scale [m].")
    p_build.add_argument("--min-group", type=int, default=50, help="Min connected voxels to keep.")
    p_build.add_argument("--grow-steps", type=int, default=1, help="Dilation steps (default: 1).")
    p_build.add_argument("--tube-radius", type=float, default=0.55, help="Free tube radius around path [m].")
    p_build.add_argument("--margin", type=float, default=15.0, help="Bounding margin around path [m].")
    p_build.set_defaults(func=cmd_build)

    p_holo = sub.add_parser("hologram", help="Extract compact D2MP RGB point cloud for 3D Hologram Overview.")
    p_holo.add_argument("run_dir", help="Run output directory containing splat.ply.")
    p_holo.add_argument("--ply", default=None, help="Optional override path to splat.ply.")
    p_holo.add_argument("--voxel", type=float, default=0.12, help="Downsample voxel size in meters (default: 0.12).")
    p_holo.add_argument("--min-opacity", type=float, default=0.35, help="Min Gaussian opacity (0..1).")
    p_holo.add_argument("--max-points", type=int, default=120_000, help="Max points cap (default: 120000).")
    p_holo.set_defaults(func=cmd_hologram)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
