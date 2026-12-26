"""Standalone CLI: ``d2m-train`` — Temporal Dual-Fisheye 3DGS Trainer & Exporter (M4.P5)."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from d2m.bench.schema import (
    BenchmarkRecord,
    QualityMetrics,
    StageTimes,
    TrajectoryMetrics,
    save_benchmark,
)
from d2m.depth.model import load_depth_manifest
from d2m.gs.cubemap import StreamingCubemapDataset
from d2m.gs.dataset import StreamingFisheyeDataset
from d2m.gs.eval import evaluate_heldout
from d2m.gs.export import export_path_json, export_ply, export_splat
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig
from d2m.osv.schema import load_manifest
from d2m.pose.schema import load_pose_manifest


def cmd_run(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).resolve()
    depth_path = Path(args.depth).resolve()
    poses_path = Path(args.poses).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    m1 = load_manifest(manifest_path)
    dm = load_depth_manifest(depth_path)
    pm = load_pose_manifest(poses_path)

    print(
        f"[M4] Loading dataset: {len(pm.poses)} keyframes, "
        f"iters={args.iters} (stage1={args.stage1_iters}), "
        f"max_gaussians={args.max_gaussians}, sh_degree={args.sh_degree}",
        flush=True,
    )
    dataset: StreamingCubemapDataset | StreamingFisheyeDataset
    if args.camera_mode == "cubemap":
        dataset = StreamingCubemapDataset(
            manifest_path,
            depth_path,
            poses_path,
            work_res=int(args.work_res) if args.work_res is not None else 960,
            max_cache_items=int(args.cache_items),
            max_train_kfs=int(args.max_train_kfs) if args.max_train_kfs is not None else None,
        )
    else:
        dataset = StreamingFisheyeDataset(
            manifest_path,
            depth_path,
            poses_path,
            work_res=args.work_res,
            valid_frac=args.valid_frac,
            max_cache_items=int(args.cache_items),
        )
    eff_init_mode = args.init_mode if args.init_mode is not None else (
        "landmarks" if args.camera_mode == "cubemap" else "hybrid"
    )
    print(
        f"[M4] Split: {len(dataset.train_views)} train views / {len(dataset.eval_views)} held-out views | "
        f"mode={args.camera_mode} | init={eff_init_mode} | res={dataset.width}x{dataset.height} | "
        f"depth_scale={dataset.depth_scale:.4f} | scene_scale={dataset.scene_scale_m:.2f} m | "
        f"r_scene={getattr(dataset, 'camera_radius_m', dataset.scene_scale_m):.2f} m | "
        f"aa={args.rasterize_mode} | absgrad={args.absgrad} | sel_adam={args.selective_adam}",
        flush=True,
    )

    cfg = TrainConfig(
        total_iters=int(args.iters),
        stage1_iters=int(args.stage1_iters),
        sh_degree=int(args.sh_degree),
        sh_ramp_every=int(args.sh_ramp_every),
        max_gaussians=int(args.max_gaussians),
        lambda_scale_reg=float(args.lambda_scale_reg),
        refine_start_iter=int(args.refine_start_iter),
        refine_stop_iter=int(args.refine_stop_iter) if args.refine_stop_iter is not None else None,
        reset_every=int(args.reset_every),
        grow_grad2d=float(args.grow_grad2d),
        lambda_depth=float(args.lambda_depth),
        lambda_normal=float(args.lambda_normal),
        lambda_aniso=float(args.lambda_aniso),
        visdom_min_views=int(args.visdom_min_views),
        pose_refine_lr=float(args.pose_refine_lr),
        with_ut=bool(args.with_ut) if args.camera_mode == "fisheye" else False,
        init_mode=eff_init_mode,
        sky_shell_points=int(args.sky_shell_points),
        absgrad=bool(args.absgrad),
        revised_opacity=bool(args.revised_opacity),
        pause_refine_after_reset=int(args.pause_refine_after_reset),
        refine_scale2d_stop_iter=int(args.refine_scale2d_stop_iter) if args.refine_scale2d_stop_iter is not None else None,
        rasterize_mode=str(args.rasterize_mode),
        use_selective_adam=bool(args.selective_adam),
        consistent_scene_scale=(args.camera_mode == "cubemap"),
        vram_limit_mb=float(args.vram_limit_mb),
        seed=int(args.seed),
    )
    trainer = TemporalFisheyeGSTrainer(cfg, device=args.device)
    train_res = trainer.train(dataset)
    print(
        f"[M4] Trained in {train_res.train_time_s:.2f}s | "
        f"GS: {train_res.initial_gaussians} -> +{train_res.temporal_seeded_gaussians} seeded -> {train_res.final_gaussians} final | "
        f"opacity_resets={train_res.opacity_resets_fired} | "
        f"loss: {train_res.train_loss_start:.4f} -> {train_res.train_loss_end:.4f} | "
        f"train_psnr={train_res.train_psnr_end:.2f} dB | peak_vram={train_res.peak_vram_mb:.1f} MB",
        flush=True,
    )

    comp_path = out_dir / "eval_comparison.jpg"
    eval_summary = evaluate_heldout(
        train_res.model,
        dataset,
        out_comparison_path=comp_path,
        active_sh_degree=int(args.sh_degree),
        with_ut=bool(args.with_ut) if args.camera_mode == "fisheye" else False,
        rasterize_mode=str(args.rasterize_mode),
        device=args.device,
    )
    print(
        f"[M4] Held-out eval ({eval_summary.num_views} views): "
        f"mean_PSNR={eval_summary.mean_psnr_db:.2f} dB "
        f"(min={eval_summary.min_psnr_db:.2f}, max={eval_summary.max_psnr_db:.2f}) | "
        f"mean_SSIM={eval_summary.mean_ssim:.4f}",
        flush=True,
    )

    t_exp = time.perf_counter()
    ply_meta = export_ply(train_res.model, out_dir / "splat.ply", min_opacity=float(args.min_opacity))
    splat_meta = export_splat(train_res.model, out_dir / "scene.splat", min_opacity=float(args.min_opacity))
    path_meta = export_path_json(pm, out_dir / "path.json")
    export_s = round(time.perf_counter() - t_exp, 3)

    export_size_mb = round((int(ply_meta["size_bytes"]) + int(splat_meta["size_bytes"])) / (1024 ** 2), 3)
    depth_s = float(dm.depth_s)
    pose_s = float(pm.stats.elapsed_s)
    opt_s = float(train_res.train_time_s)
    total_s = round(depth_s + pose_s + opt_s + export_s, 3)
    peak_vram_mb = max(float(train_res.peak_vram_mb), float(dm.peak_vram_mb), float(pm.stats.peak_vram_mb))

    dataset_name = m1.source_files[0].file_name if m1.source_files else manifest_path.parent.name
    bench = BenchmarkRecord(
        run_id=out_dir.name,
        dataset=dataset_name,
        frame_count=len(pm.poses),
        slice_start_s=m1.slice_start_s,
        slice_end_s=m1.slice_end_s,
        stage_times=StageTimes(
            depth_s=depth_s,
            pose_s=pose_s,
            opt_s=opt_s,
            export_s=export_s,
            total_s=total_s,
        ),
        quality=QualityMetrics(
            psnr_onpath_db=eval_summary.mean_psnr_db,
            ssim_onpath=eval_summary.mean_ssim,
        ),
        trajectory=TrajectoryMetrics(
            path_closure_horiz_m=pm.stats.path_closure_horiz_m,
            path_closure_vert_m=pm.stats.path_closure_vert_m,
            rot_consistency_deg=pm.stats.rot_consistency_deg,
            reproj_error_px=pm.stats.mean_reproj_px,
        ),
        gaussian_count=int(ply_meta["num_gaussians"]),
        export_size_mb=export_size_mb,
        peak_vram_mb=round(peak_vram_mb, 2),
        notes=(
            f"M4 dual-fisheye gsplat native: iters={train_res.total_iters}, "
            f"opacity_resets={train_res.opacity_resets_fired}, "
            f"res={dataset.width}x{dataset.height}"
        ),
    )
    bench_path = save_benchmark(bench, out_dir / "train_benchmark.json")

    summary_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": out_dir.name,
        "dataset": dataset_name,
        "work_res": dataset.width,
        "depth_scale": round(dataset.depth_scale, 5),
        "scene_scale_m": round(dataset.scene_scale_m, 4),
        "train": {
            "total_iters": train_res.total_iters,
            "stage1_iters": train_res.stage1_iters,
            "stage2_iters": train_res.stage2_iters,
            "initial_gaussians": train_res.initial_gaussians,
            "temporal_seeded_gaussians": train_res.temporal_seeded_gaussians,
            "final_gaussians": train_res.final_gaussians,
            "opacity_resets_fired": train_res.opacity_resets_fired,
            "train_loss_start": train_res.train_loss_start,
            "train_loss_end": train_res.train_loss_end,
            "train_psnr_end": train_res.train_psnr_end,
            "train_time_s": train_res.train_time_s,
            "peak_vram_mb": train_res.peak_vram_mb,
        },
        "eval_summary": asdict(eval_summary),
        "exports": {
            "ply": ply_meta,
            "splat": splat_meta,
            "path_json": {
                "path": str(out_dir / "path.json"),
                "frame_count": path_meta["frame_count"],
                "duration_s": path_meta["duration_s"],
                "total_length_m": path_meta["total_length_m"],
            },
            "export_s": export_s,
            "benchmark_json": str(bench_path),
        },
    }
    summary_path = out_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, allow_nan=False), encoding="utf-8")

    print("\n=== M4 Training Summary ===")
    print(f"  Output Dir     : {out_dir}")
    print(f"  splat.ply      : {ply_meta['num_gaussians']} GS ({ply_meta['size_bytes'] / (1024**2):.2f} MB)")
    print(f"  scene.splat    : {splat_meta['num_gaussians']} GS ({splat_meta['size_bytes'] / (1024**2):.2f} MB)")
    print(f"  path.json      : {path_meta['frame_count']} frames, {path_meta['total_length_m']:.2f} m")
    print(f"  Comparison JPG : {comp_path}")
    print(f"  Benchmark JSON : {bench_path}")
    print(f"  Summary JSON   : {summary_path}")
    print(f"  Export Time    : {export_s:.2f}s | Pipeline Total (M2+M3+M4): {total_s:.2f}s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="d2m-train",
        description="DroneToMap native dual-fisheye temporal 3DGS trainer & exporter",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Train a dual-fisheye 3DGS model and export .ply/.splat/path.json")
    p_run.add_argument("manifest", help="Path to M1 manifest.json")
    p_run.add_argument("--depth", required=True, help="Path to M2 depth_manifest.json")
    p_run.add_argument("--poses", required=True, help="Path to M3 poses.json")
    p_run.add_argument("--out", required=True, help="Output run directory")
    p_run.add_argument("--iters", type=int, default=9000, help="Total training iterations (default: 9000)")
    p_run.add_argument("--stage1-iters", type=int, default=1000, help="Stage 1 temporal growth iters (default: 1000)")
    p_run.add_argument("--camera-mode", choices=["cubemap", "fisheye"], default="cubemap", help="Training camera model (default: cubemap)")
    p_run.add_argument("--init-mode", choices=["landmarks", "hybrid"], default=None, help="Gaussian init mode (default: landmarks for cubemap, hybrid for fisheye)")
    p_run.add_argument("--max-train-kfs", type=int, default=None, help="Optional cap on evenly spaced training keyframes (eval untouched)")
    p_run.add_argument("--sky-shell-points", type=int, default=2000, help="Fibonacci sky shell points for landmark init (default: 2000)")
    p_run.add_argument("--sh-ramp-every", type=int, default=1000, help="Iterations per SH degree ramp (default: 1000)")
    p_run.add_argument("--refine-start-iter", type=int, default=500, help="Stage-2 densification start iter (default: 500)")
    p_run.add_argument("--refine-stop-iter", type=int, default=None, help="Optional Stage-2 densification stop iter")
    p_run.add_argument("--pause-refine-after-reset", type=int, default=500, help="Pause densification after opacity reset (default: 500)")
    p_run.add_argument("--refine-scale2d-stop-iter", type=int, default=0, help="Stop 2D-radius splitting iter (0 disables like splatfacto)")
    p_run.add_argument("--grow-grad2d", type=float, default=0.0008, help="Densification gradient threshold (default: 0.0008 for absgrad)")
    p_run.add_argument("--absgrad", action=argparse.BooleanOptionalAction, default=True, help="Enable AbsGS absgrad densification (default: True)")
    p_run.add_argument("--revised-opacity", action=argparse.BooleanOptionalAction, default=True, help="Enable revised opacity splitting heuristic (default: True)")
    p_run.add_argument("--rasterize-mode", choices=["antialiased", "classic"], default="antialiased", help="Mip-Splatting antialiased rasterization (default: antialiased)")
    p_run.add_argument("--selective-adam", action=argparse.BooleanOptionalAction, default=True, help="Use gsplat SelectiveAdam on CUDA (default: True)")
    p_run.add_argument("--lambda-scale-reg", type=float, default=0.0, help="Optional >0.25m scale penalty weight (default: 0.0)")
    p_run.add_argument("--work-res", type=int, default=None, help="Optional override working resolution")
    p_run.add_argument("--valid-frac", type=float, default=0.975, help="Active fisheye circle radius fraction (default: 0.975)")
    p_run.add_argument("--with-ut", action=argparse.BooleanOptionalAction, default=False, help="Enable 3DGUT eval3d fisheye + radial distortion; requires --pose-refine-lr 0 (default: False)")
    p_run.add_argument("--pose-refine-lr", type=float, default=0.0, help="Live per-view SE(3) pose refinement LR (0 disables, default: 0.0)")
    p_run.add_argument("--lambda-depth", type=float, default=0.0, help="Tier-1 depth prior weight (default: 0.0)")
    p_run.add_argument("--lambda-normal", type=float, default=0.0, help="Tier-1 normal smoothness weight (default: 0.0)")
    p_run.add_argument("--lambda-aniso", type=float, default=0.002, help="Tier-1 anisotropy scale reg weight (default: 0.002)")
    p_run.add_argument("--visdom-min-views", type=int, default=2, help="VisDom min distinct views for floater pruning (default: 2)")
    p_run.add_argument("--cache-items", type=int, default=384, help="Max CPU LRU cached images (default: 384)")
    p_run.add_argument("--max-gaussians", type=int, default=300_000, help="Maximum Gaussian cap (default: 300000)")
    p_run.add_argument("--sh-degree", type=int, default=3, help="Maximum SH degree (default: 3)")
    p_run.add_argument("--reset-every", type=int, default=3000, help="Opacity reset interval in Stage 2 (default: 3000)")
    p_run.add_argument("--min-opacity", type=float, default=0.02, help="Min opacity for export filtering (default: 0.02)")
    p_run.add_argument("--vram-limit-mb", type=float, default=7200.0, help="Hard CUDA VRAM ceiling in MiB (default: 7200)")
    p_run.add_argument("--device", default="cuda:0", help="Compute device (default: cuda:0)")
    p_run.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    p_run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
