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

    esdf_arr: np.ndarray | None = None
    wrote_tsdf = False
    if args.mode == "tsdf":
        from d2m.collision.tsdf_esdf import (
            ESDF_GRID_FILE,
            ESDF_META_FILE,
            TSDF_MESH_FILE,
            TsdfConfig,
            build_tsdf_from_ply_gpu,
            encode_esdf_grid,
            encode_tsdf_mesh,
        )

        tsdf_cfg = TsdfConfig(
            voxel_m=float(args.voxel),
            max_spread_m=max(float(args.max_spread), 0.10) if args.max_spread == 0.08 else float(args.max_spread),
            max_incidence_deg=max(float(args.max_incidence_deg), 72.0)
            if args.max_incidence_deg == 68.0
            else float(args.max_incidence_deg),
            tube_radius_m=min(float(args.tube_radius), 0.45),
            margin_m=float(args.margin),
        )
        res_tsdf = build_tsdf_from_ply_gpu(
            ply_path,
            path_xyz,
            config=tsdf_cfg,
            cpu_only=bool(args.cpu_only),
        )
        grid = res_tsdf["grid"]
        origin = res_tsdf["origin"]
        stats = res_tsdf["stats"]
        esdf_arr = res_tsdf["esdf"]
        mesh_pos, mesh_nrm, mesh_idx = res_tsdf["mesh"]

        esdf_bytes, esdf_meta = encode_esdf_grid(
            esdf_arr,
            origin,
            float(stats["voxel_m"]),
            esdf_min_m=tsdf_cfg.esdf_min_m,
            esdf_max_m=tsdf_cfg.esdf_max_m,
            stats=stats,
        )
        mesh_bytes = encode_tsdf_mesh(mesh_pos, mesh_nrm, mesh_idx)
        _atomic_write_bytes(run_dir / ESDF_GRID_FILE, esdf_bytes)
        _atomic_write_json(run_dir / ESDF_META_FILE, esdf_meta)
        _atomic_write_bytes(run_dir / TSDF_MESH_FILE, mesh_bytes)
        stats["esdf_size_kb"] = round(len(esdf_bytes) / 1024.0, 1)
        stats["tsdf_mesh_size_kb"] = round(len(mesh_bytes) / 1024.0, 1)
        wrote_tsdf = True
    elif args.mode == "consensus":
        from d2m.collision.depth_consensus import ConsensusConfig, build_consensus_collision_grid

        cfg = ConsensusConfig(
            voxel_m=float(args.voxel),
            max_spread_m=float(args.max_spread),
            max_incidence_deg=float(args.max_incidence_deg),
            min_views=int(args.min_views),
            min_group=int(args.min_group),
            tube_radius_m=float(args.tube_radius),
            margin_m=float(args.margin),
        )
        grid, origin, stats = build_consensus_collision_grid(
            ply_path,
            path_xyz,
            config=cfg,
            cpu_only=bool(args.cpu_only),
        )
    else:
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
        stats["mode"] = "legacy"

    wrote_hitboxes = False
    if args.extract_objects:
        from d2m.collision.hitboxes import write_hitboxes
        from d2m.collision.object_extractor import (
            extract_object_obbs,
            merge_with_existing_hitboxes,
        )

        boxes, obj_summary = extract_object_obbs(
            grid,
            origin,
            float(stats["voxel_m"]),
            path_xyz=path_xyz,
            esdf=esdf_arr,
        )
        stats.update(obj_summary)
        if args.semantic_ai and boxes:
            from d2m.collision.semantic_labeler import label_obbs_with_owlv2

            boxes, sem_summary = label_obbs_with_owlv2(run_dir, boxes)
            stats.update(sem_summary)
        hitboxes_path = run_dir / "hitboxes.json"
        merged = merge_with_existing_hitboxes(boxes, hitboxes_path)
        write_hitboxes(merged, hitboxes_path)
        wrote_hitboxes = True

    compressed, meta = encode_collision_grid(grid, origin, float(stats["voxel_m"]), stats=stats)

    _atomic_write_bytes(run_dir / "collision_grid.bin", compressed)
    _atomic_write_json(run_dir / "collision_meta.json", meta)

    # Update scene_bundle.json if present
    if (run_dir / "scene_bundle.json").is_file():
        res = load_and_validate_bundle(run_dir)
        if res.bundle is not None:
            updates: dict[str, str] = {
                "collision_meta_json": "collision_meta.json",
                "collision_grid_bin": "collision_grid.bin",
            }
            if wrote_hitboxes:
                updates["hitboxes_json"] = "hitboxes.json"
            updated = res.bundle.model_copy(update=updates)
            write_scene_bundle(updated, run_dir / "scene_bundle.json")

    elapsed_s = round(time.perf_counter() - t0, 2)
    extra = ""
    if "discarded_noise_pct" in stats:
        extra += f", discarded={stats['discarded_noise_pct']}%"
    if wrote_tsdf:
        extra += (
            f", esdf={stats.get('esdf_size_kb', 0)}KB"
            f", mesh={stats.get('tsdf_mesh_tris', 0)}tris ({stats.get('tsdf_mesh_size_kb', 0)}KB)"
        )
    if "objects_extracted" in stats:
        extra += f", planes={stats.get('planes_found', 0)}, objects={stats['objects_extracted']}"
    if "peak_vram_mb" in stats:
        extra += f", vram={stats['peak_vram_mb']}MB"
    print(
        f"[d2m-collision] Built {run_dir.name} ({stats.get('mode', args.mode)}) in {elapsed_s}s: "
        f"dims={stats['dims']}, solid={stats['solid_voxels']}, "
        f"bin={len(compressed) / 1024:.1f} KB, "
        f"path_blocked={stats['path_blocked_pct']}%, ray_hit={stats['ray_hit_pct']}%{extra}"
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


def cmd_tactical_map(args: argparse.Namespace) -> int:
    from d2m.collision.tactical_map import (
        TACTICAL_MAP_FILE,
        build_tactical_map,
        render_tactical_preview_png,
        write_tactical_map,
    )

    t0 = time.perf_counter()
    run_dir = Path(args.run_dir).resolve()
    payload = build_tactical_map(
        run_dir,
        semantic_ai=bool(args.semantic_ai),
        cpu_only=bool(args.cpu_only),
    )
    out_path = write_tactical_map(payload, run_dir / TACTICAL_MAP_FILE)
    if args.preview:
        for i in range(len(payload["floors"])):
            render_tactical_preview_png(payload, i, Path(args.preview) / f"{run_dir.name}_f{i + 1}.png")
    floors_n = len(payload["floors"])
    f0_stats = payload["floors"][0]["stats"] if floors_n else {}
    print(
        f"[d2m-collision] Wrote {out_path.name} ({out_path.stat().st_size / 1024.0:.1f} KB) "
        f"in {time.perf_counter() - t0:.2f}s: floors={floors_n}, ai={payload['semantic_ai']}, "
        f"f1_walls={f0_stats.get('wall_polys', 0)}, doors={f0_stats.get('doors', 0)}, "
        f"poles={f0_stats.get('poles', 0)}, trees={f0_stats.get('trees', 0)}, cars={f0_stats.get('cars', 0)}"
    )
    return 0


def cmd_diorama(args: argparse.Namespace) -> int:
    from d2m.collision.diorama_splat import write_diorama_artifacts

    t0 = time.perf_counter()
    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else run_dir
    src_path = Path(args.source).resolve() if args.source else None
    splat_out, meta_out, meta = write_diorama_artifacts(
        run_dir,
        out_dir,
        source_path=src_path,
        min_opacity=float(args.min_opacity),
        max_scale_m=float(args.max_scale) if args.max_scale is not None else None,
        margin_xy_m=float(args.margin_xy),
        max_splats=int(args.max_splats),
        keep_sky=bool(args.keep_sky),
    )
    c = meta["counts"]
    mb = splat_out.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[d2m-collision] Wrote {splat_out.name} ({mb:.2f} MB) + {meta_out.name} "
        f"in {time.perf_counter() - t0:.2f}s: src={meta['source_file']}, "
        f"kept={c['kept']}/{c['raw']} (bounds={c['dropped_bounds']}, opa={c['dropped_opacity']}, "
        f"scale={c['dropped_scale']}, sky={c['dropped_sky_color']}, iso={c['dropped_isolated']}, cap={c['dropped_cap']})"
    )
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
    p_build.add_argument(
        "--mode",
        choices=["tsdf", "consensus", "legacy"],
        default="tsdf",
        help="Occupancy/physics mode: TSDF+ESDF+Surface Nets (default), depth consensus, or legacy raw PLY.",
    )
    p_build.add_argument(
        "--extract-objects",
        action="store_true",
        help="Separate structural planes via RANSAC and export object OBBs to hitboxes.json.",
    )
    p_build.add_argument(
        "--semantic-ai",
        action="store_true",
        help="Optionally label extracted OBBs using local open-source OWLv2 (requires --extract-objects).",
    )
    p_build.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force pure-CPU Statistical Outlier Removal fallback (no CUDA/gsplat).",
    )
    p_build.add_argument(
        "--max-spread",
        type=float,
        default=0.08,
        help="Max Gaussian depth spread [m] before discarding noisy pixels (default: 0.08).",
    )
    p_build.add_argument(
        "--max-incidence-deg",
        type=float,
        default=68.0,
        help="Max surface grazing incidence angle [deg] before discarding (default: 68.0).",
    )
    p_build.add_argument(
        "--min-views",
        type=int,
        default=3,
        help="Min distinct camera stops agreeing on a solid voxel (default: 3).",
    )
    p_build.set_defaults(func=cmd_build)

    p_holo = sub.add_parser("hologram", help="Extract compact D2MP RGB point cloud for 3D Hologram Overview.")
    p_holo.add_argument("run_dir", help="Run output directory containing splat.ply.")
    p_holo.add_argument("--ply", default=None, help="Optional override path to splat.ply.")
    p_holo.add_argument("--voxel", type=float, default=0.12, help="Downsample voxel size in meters (default: 0.12).")
    p_holo.add_argument("--min-opacity", type=float, default=0.35, help="Min Gaussian opacity (0..1).")
    p_holo.add_argument("--max-points", type=int, default=120_000, help="Max points cap (default: 120000).")
    p_holo.set_defaults(func=cmd_hologram)

    p_tac = sub.add_parser("tactical-map", help="Build semantic multi-floor tactical_map.json (M4.9).")
    p_tac.add_argument("run_dir", help="Run output directory containing collision_grid.bin & collision_meta.json.")
    p_tac.add_argument("--semantic-ai", action="store_true", help="Run optional local OWLv2 keep/suppress pass.")
    p_tac.add_argument("--cpu-only", action="store_true", help="Run OWLv2 on CPU even if CUDA is available.")
    p_tac.add_argument("--preview", default=None, help="Optional folder to emit preview PNGs per floor.")
    p_tac.set_defaults(func=cmd_tactical_map)

    p_dio = sub.add_parser("diorama", help="Build sky/cloud-stripped diorama.splat + diorama_meta.json (M4.10).")
    p_dio.add_argument("run_dir", help="Run output directory containing scene.splat or splat.ply.")
    p_dio.add_argument("--out-dir", default=None, help="Optional output directory (defaults to run_dir).")
    p_dio.add_argument("--source", default=None, help="Optional override path to .splat or .ply.")
    p_dio.add_argument("--min-opacity", type=float, default=0.14, help="Min splat opacity 0..1 (default: 0.14).")
    p_dio.add_argument("--max-scale", type=float, default=None, help="Max splat scale [m] (default: 0.55 indoor / 0.75 outdoor).")
    p_dio.add_argument("--margin-xy", type=float, default=6.0, help="Horizontal pad around path [m] (default: 6.0).")
    p_dio.add_argument("--max-splats", type=int, default=450_000, help="Max splats cap (default: 450000).")
    p_dio.add_argument("--keep-sky", action="store_true", help="Disable overhead sky-color and cloud-sheet stripping.")
    p_dio.set_defaults(func=cmd_diorama)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
