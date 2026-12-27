"""Standalone CLI: ``d2m-train`` — Temporal Dual-Fisheye 3DGS Trainer & Exporter (M4.P5)."""
from __future__ import annotations

import argparse
import inspect
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from d2m.bench.schema import (
    BenchmarkRecord,
    QualityMetrics,
    StageTimes,
    TrajectoryMetrics,
    save_benchmark,
)
from d2m.blindspots.visdom import (
    apply_visdom_mask_to_model,
    load_ply_to_gaussian_model,
    prune_by_render_weight,
)
from d2m.depth.model import load_depth_manifest
from d2m.gs.cubemap import StreamingCubemapDataset
from d2m.gs.dataset import StreamingFisheyeDataset
from d2m.gs.eval import evaluate_heldout
from d2m.gs.export import export_path_json, export_ply, export_splat
from d2m.gs.single_lens_crops import StreamingSingleLensCropDataset
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig
from d2m.osv.schema import load_manifest
from d2m.pose.schema import load_pose_manifest


def _check_gsplat_opacity_reset_patch() -> bool:
    """Verify gsplat 1.5.3 opacity-reset precedence bug ('0 & step > 0') is patched."""
    try:
        from gsplat.strategy.default import DefaultStrategy

        src = inspect.getsource(DefaultStrategy.step_post_backward)
        if "0 & step > 0" in src:
            print(
                "[WARN] gsplat opacity-reset precedence bug detected ('0 & step > 0'). "
                "Re-apply d2m opacity-reset patch!",
                flush=True,
            )
            return False
        return True
    except Exception:
        return True


def cmd_run(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).resolve()
    depth_path: Path | None = (
        Path(args.depth).resolve()
        if args.depth is not None and Path(args.depth).is_file()
        else None
    )
    poses_path = Path(args.poses).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    _check_gsplat_opacity_reset_patch()
    m1 = load_manifest(manifest_path)
    dm = load_depth_manifest(depth_path) if depth_path is not None else None
    pm = load_pose_manifest(poses_path)

    print(
        f"[M4] Loading dataset: {len(pm.poses)} keyframes, "
        f"iters={args.iters} (stage1={args.stage1_iters}), "
        f"max_gaussians={args.max_gaussians}, sh_degree={args.sh_degree}",
        flush=True,
    )
    dataset: StreamingSingleLensCropDataset | StreamingCubemapDataset | StreamingFisheyeDataset
    is_pinhole_mode = args.camera_mode in ("cubemap", "single_lens")
    if args.camera_mode == "single_lens":
        dataset = StreamingSingleLensCropDataset(
            manifest_path,
            depth_path,
            poses_path,
            work_res=int(args.work_res) if args.work_res is not None else 1024,
            fov_deg=float(args.crop_fov_deg),
            tilt_deg=float(args.crop_tilt_deg),
            max_cache_items=int(args.cache_items),
            max_train_kfs=int(args.max_train_kfs) if args.max_train_kfs is not None else None,
            use_drone_mask=bool(args.drone_mask),
            drone_mask_path=args.drone_mask_path,
            mask_out_dir=out_dir,
        )
    elif args.camera_mode == "cubemap":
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
        "landmarks" if is_pinhole_mode else "hybrid"
    )
    print(
        f"[M4] Split: {len(dataset.train_views)} train views / {len(dataset.eval_views)} held-out views | "
        f"mode={args.camera_mode} | init={eff_init_mode} | res={dataset.width}x{dataset.height} | "
        f"depth={'on' if depth_path is not None else 'skipped'} | "
        f"depth_scale={dataset.depth_scale:.4f} | scene_scale={dataset.scene_scale_m:.2f} m | "
        f"r_scene={getattr(dataset, 'camera_radius_m', dataset.scene_scale_m):.2f} m | "
        f"aa={args.rasterize_mode} | absgrad={args.absgrad} | sel_adam={args.selective_adam}",
        flush=True,
    )
    if isinstance(dataset, (StreamingCubemapDataset, StreamingSingleLensCropDataset)) and bool(args.preload_cache):
        pre = dataset.preload_train_views()
        print(f"[M4] Preload: {pre}", flush=True)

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
        pose_refine_lr=(
            float(args.pose_refine_lr)
            if args.pose_refine_lr is not None
            else (1e-4 if args.camera_mode == "single_lens" else 0.0)
        ),
        with_ut=bool(args.with_ut) if args.camera_mode == "fisheye" else False,
        init_mode=eff_init_mode,
        sky_shell_points=int(args.sky_shell_points),
        absgrad=bool(args.absgrad),
        revised_opacity=bool(args.revised_opacity),
        pause_refine_after_reset=int(args.pause_refine_after_reset),
        refine_scale2d_stop_iter=int(args.refine_scale2d_stop_iter) if args.refine_scale2d_stop_iter is not None else None,
        rasterize_mode=str(args.rasterize_mode),
        use_selective_adam=bool(args.selective_adam),
        consistent_scene_scale=is_pinhole_mode,
        exposure_comp=bool(args.exposure_comp),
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

    do_rw_prune = (
        bool(args.prune_render_weight)
        if args.prune_render_weight is not None
        else is_pinhole_mode
    )
    prune_report: dict[str, Any] | None = None
    model_out = train_res.model
    if do_rw_prune:
        keep_mask, prune_report = prune_by_render_weight(
            model_out,
            dataset,
            min_views=int(args.prune_min_views),
            min_opacity=float(args.prune_min_opacity),
            max_anisotropy=float(args.prune_max_anisotropy),
            rasterize_mode=str(args.rasterize_mode),
            device=args.device,
        )
        model_out = apply_visdom_mask_to_model(model_out, keep_mask)
        print(f"[Q4 Prune] {prune_report}", flush=True)
        if int(args.post_prune_polish) > 0:
            pol_res = trainer.polish_model(
                model_out,
                dataset,
                iters=int(args.post_prune_polish),
                lambda_aniso=max(float(args.lambda_aniso), 0.003),
            )
            model_out = pol_res.model
            with torch.no_grad():
                opa = model_out.activated_opacities()
                sc = model_out.activated_scales()
                aniso = sc.max(dim=-1).values / torch.clamp(sc.min(dim=-1).values, min=1e-6)
                keep2 = (opa >= float(args.prune_min_opacity)) & (aniso <= float(args.prune_max_anisotropy))
                if int(keep2.sum().item()) > 100:
                    model_out = apply_visdom_mask_to_model(model_out, keep2)
            train_res.train_time_s = round(train_res.train_time_s + pol_res.train_time_s, 3)
            train_res.final_gaussians = model_out.num_gaussians
            train_res.peak_vram_mb = max(train_res.peak_vram_mb, pol_res.peak_vram_mb)
        train_res.model = model_out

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
    depth_s = float(dm.depth_s) if dm is not None else 0.0
    dm_vram_mb = float(dm.peak_vram_mb) if dm is not None else 0.0
    pose_s = float(pm.stats.elapsed_s)
    opt_s = float(train_res.train_time_s)
    total_s = round(depth_s + pose_s + opt_s + export_s, 3)
    peak_vram_mb = max(float(train_res.peak_vram_mb), dm_vram_mb, float(pm.stats.peak_vram_mb))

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


def cmd_prune(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    ply_path = Path(args.ply).resolve()
    manifest_path = Path(args.manifest).resolve()
    depth_path: Path | None = (
        Path(args.depth).resolve()
        if args.depth is not None and Path(args.depth).is_file()
        else None
    )
    poses_path = Path(args.poses).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    m1 = load_manifest(manifest_path)
    dm = load_depth_manifest(depth_path) if depth_path is not None else None
    pm = load_pose_manifest(poses_path)

    dataset: StreamingSingleLensCropDataset | StreamingCubemapDataset | StreamingFisheyeDataset
    if args.camera_mode == "single_lens":
        dataset = StreamingSingleLensCropDataset(
            manifest_path,
            depth_path,
            poses_path,
            work_res=int(args.work_res),
            fov_deg=float(args.crop_fov_deg),
            tilt_deg=float(args.crop_tilt_deg),
            max_cache_items=int(args.cache_items),
            max_train_kfs=int(args.max_train_kfs) if args.max_train_kfs is not None else None,
            use_drone_mask=bool(args.drone_mask),
            drone_mask_path=args.drone_mask_path,
            mask_out_dir=out_dir,
        )
    elif args.camera_mode == "cubemap":
        dataset = StreamingCubemapDataset(
            manifest_path,
            depth_path,
            poses_path,
            work_res=int(args.work_res),
            max_cache_items=int(args.cache_items),
            max_train_kfs=int(args.max_train_kfs) if args.max_train_kfs is not None else None,
        )
    else:
        dataset = StreamingFisheyeDataset(
            manifest_path,
            depth_path,
            poses_path,
            work_res=int(args.work_res),
            max_cache_items=int(args.cache_items),
        )

    model = load_ply_to_gaussian_model(ply_path, device=args.device)
    print(f"[Q4] Loaded {model.num_gaussians} GS from {ply_path}", flush=True)
    keep_mask, report = prune_by_render_weight(
        model,
        dataset,
        min_views=int(args.min_views),
        min_opacity=float(args.min_opacity),
        max_anisotropy=float(args.max_anisotropy),
        downscale=int(args.downscale),
        rasterize_mode=str(args.rasterize_mode),
        device=args.device,
    )
    model = apply_visdom_mask_to_model(model, keep_mask)
    print(
        f"[Q4] Pruned {report['total_before']} -> {report['kept']} GS "
        f"(low_sup={report['pruned_low_support']}, low_opa={report['pruned_low_opacity']}, "
        f"aniso={report['pruned_high_aniso']}) in {report['elapsed_s']:.2f}s",
        flush=True,
    )

    polish_s = 0.0
    peak_vram = 0.0
    if int(args.post_polish_iters) > 0:
        cfg = TrainConfig(
            total_iters=int(args.post_polish_iters),
            stage1_iters=0,
            sh_degree=model.sh_degree,
            lambda_scale_reg=0.0,
            lambda_aniso=float(args.lambda_aniso),
            rasterize_mode=str(args.rasterize_mode),
            use_selective_adam=True,
            consistent_scene_scale=(args.camera_mode in ("cubemap", "single_lens")),
            seed=int(args.seed),
        )
        trainer = TemporalFisheyeGSTrainer(cfg, device=args.device)
        pol_res = trainer.polish_model(
            model,
            dataset,
            iters=int(args.post_polish_iters),
            lambda_aniso=float(args.lambda_aniso),
        )
        model = pol_res.model
        polish_s = pol_res.train_time_s
        peak_vram = pol_res.peak_vram_mb
        # Re-enforce opacity/anisotropy ceiling after polish
        with torch.no_grad():
            opa = model.activated_opacities()
            sc = model.activated_scales()
            aniso = sc.max(dim=-1).values / torch.clamp(sc.min(dim=-1).values, min=1e-6)
            keep2 = (opa >= float(args.min_opacity)) & (aniso <= float(args.max_anisotropy))
            if int(keep2.sum().item()) > 100:
                dropped_post = int((~keep2).sum().item())
                model = apply_visdom_mask_to_model(model, keep2)
                report["pruned_post_polish"] = dropped_post
                report["kept_after_polish"] = model.num_gaussians

    comp_path = out_dir / "eval_comparison.jpg"
    eval_summary = evaluate_heldout(
        model,
        dataset,
        out_comparison_path=comp_path,
        active_sh_degree=model.sh_degree,
        with_ut=False,
        rasterize_mode=str(args.rasterize_mode),
        device=args.device,
    )
    print(
        f"[Q4] Held-out eval ({eval_summary.num_views} views): "
        f"mean_PSNR={eval_summary.mean_psnr_db:.2f} dB "
        f"(min={eval_summary.min_psnr_db:.2f}, max={eval_summary.max_psnr_db:.2f}) | "
        f"mean_SSIM={eval_summary.mean_ssim:.4f}",
        flush=True,
    )

    ply_meta = export_ply(model, out_dir / "splat.ply", min_opacity=float(args.min_opacity))
    splat_meta = export_splat(model, out_dir / "scene.splat", min_opacity=float(args.min_opacity))
    path_meta = export_path_json(pm, out_dir / "path.json")
    export_size_mb = round((int(ply_meta["size_bytes"]) + int(splat_meta["size_bytes"])) / (1024 ** 2), 3)
    total_s = round(time.perf_counter() - t0, 3)

    dataset_name = m1.source_files[0].file_name if m1.source_files else manifest_path.parent.name
    bench = BenchmarkRecord(
        run_id=out_dir.name,
        dataset=dataset_name,
        frame_count=len(pm.poses),
        slice_start_s=m1.slice_start_s,
        slice_end_s=m1.slice_end_s,
        stage_times=StageTimes(
            depth_s=float(dm.depth_s) if dm is not None else 0.0,
            pose_s=float(pm.stats.elapsed_s),
            opt_s=round(float(report["elapsed_s"]) + polish_s, 3),
            export_s=0.0,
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
        peak_vram_mb=round(peak_vram, 2),
        notes=f"Q4 render-weight prune + {args.post_polish_iters}-iter polish from {ply_path.parent.name}",
    )
    save_benchmark(bench, out_dir / "train_benchmark.json")
    report_payload = {
        "source_ply": str(ply_path),
        "prune_report": report,
        "eval_summary": asdict(eval_summary),
        "exported_gaussians": int(ply_meta["num_gaussians"]),
        "polish_s": polish_s,
        "total_s": total_s,
        "peak_vram_mb": round(peak_vram, 2),
        "path_frames": path_meta["frame_count"],
    }
    (out_dir / "prune_report.json").write_text(json.dumps(report_payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[Q4] Done in {total_s:.2f}s -> {out_dir}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="d2m-train",
        description="DroneToMap native dual-fisheye temporal 3DGS trainer & exporter",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Train a dual-fisheye 3DGS model and export .ply/.splat/path.json")
    p_run.add_argument("manifest", help="Path to M1 manifest.json")
    p_run.add_argument("--depth", default=None, help="Optional path to M2 depth_manifest.json")
    p_run.add_argument("--poses", required=True, help="Path to M3 poses.json")
    p_run.add_argument("--out", required=True, help="Output run directory")
    p_run.add_argument("--iters", type=int, default=9000, help="Total training iterations (default: 9000)")
    p_run.add_argument("--stage1-iters", type=int, default=1000, help="Stage 1 temporal growth iters (default: 1000)")
    p_run.add_argument("--camera-mode", choices=["cubemap", "single_lens", "fisheye"], default="cubemap", help="Training camera model (default: cubemap)")
    p_run.add_argument("--crop-fov-deg", type=float, default=90.0, help="Pin90 crop FOV in degrees for single_lens mode (default: 90.0)")
    p_run.add_argument("--crop-tilt-deg", type=float, default=52.0, help="Ring crop tilt from optical axis in degrees (default: 52.0)")
    p_run.add_argument("--drone-mask", action=argparse.BooleanOptionalAction, default=True, help="Auto-mask static drone fuselage/prop guards in single_lens mode (default: True)")
    p_run.add_argument("--drone-mask-path", default=None, help="Optional precomputed drone_mask.npz path")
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
    p_run.add_argument("--pose-refine-lr", type=float, default=None, help="Live per-view/lens SE(3) pose refinement LR (default: 1e-4 for single_lens, 0.0 otherwise)")
    p_run.add_argument("--lambda-depth", type=float, default=0.0, help="Tier-1 depth prior weight (default: 0.0)")
    p_run.add_argument("--lambda-normal", type=float, default=0.0, help="Tier-1 normal smoothness weight (default: 0.0)")
    p_run.add_argument("--lambda-aniso", type=float, default=0.003, help="Tier-1 anisotropy scale reg weight (default: 0.003)")
    p_run.add_argument("--visdom-min-views", type=int, default=0, help="VisDom min distinct views for in-loop pruning (default: 0; superseded by render-weight prune)")
    p_run.add_argument("--cache-items", type=int, default=1536, help="Max CPU LRU cached images (default: 1536)")
    p_run.add_argument("--preload-cache", action=argparse.BooleanOptionalAction, default=True, help="Parallel-preload cubemap train views into RAM within RAM budget (default: True)")
    p_run.add_argument("--max-gaussians", type=int, default=500_000, help="Maximum Gaussian cap (default: 500000)")
    p_run.add_argument("--sh-degree", type=int, default=3, help="Maximum SH degree (default: 3)")
    p_run.add_argument("--reset-every", type=int, default=3000, help="Opacity reset interval in Stage 2 (default: 3000)")
    p_run.add_argument("--min-opacity", type=float, default=0.02, help="Min opacity for export filtering (default: 0.02)")
    p_run.add_argument("--vram-limit-mb", type=float, default=7200.0, help="Hard CUDA VRAM ceiling in MiB (default: 7200)")
    p_run.add_argument("--exposure-comp", action=argparse.BooleanOptionalAction, default=False, help="Enable per-keyframe affine exposure compensation (default: False)")
    p_run.add_argument("--prune-render-weight", action=argparse.BooleanOptionalAction, default=None, help="Run exact blending-weight floater pruning after train (default: True for cubemap)")
    p_run.add_argument("--prune-min-views", type=int, default=2, help="Min supporting train views for weight pruning (default: 2)")
    p_run.add_argument("--prune-min-opacity", type=float, default=0.05, help="Min opacity for haze pruning (default: 0.05)")
    p_run.add_argument("--prune-max-anisotropy", type=float, default=25.0, help="Max scale anisotropy ratio for needle pruning (default: 25.0)")
    p_run.add_argument("--post-prune-polish", type=int, default=1500, help="Post-prune polish iters (default: 1500)")
    p_run.add_argument("--device", default="cuda:0", help="Compute device (default: cuda:0)")
    p_run.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    p_run.set_defaults(func=cmd_run)

    p_prune = sub.add_parser("prune", help="Prune an existing splat.ply by exact blending-weight support, haze & anisotropy")
    p_prune.add_argument("--ply", required=True, help="Input splat.ply path")
    p_prune.add_argument("--manifest", required=True, help="Path to M1 manifest.json")
    p_prune.add_argument("--depth", default=None, help="Optional path to M2 depth_manifest.json")
    p_prune.add_argument("--poses", required=True, help="Path to M3 poses.json")
    p_prune.add_argument("--out", required=True, help="Output directory")
    p_prune.add_argument("--camera-mode", choices=["cubemap", "single_lens", "fisheye"], default="cubemap")
    p_prune.add_argument("--crop-fov-deg", type=float, default=90.0)
    p_prune.add_argument("--crop-tilt-deg", type=float, default=52.0)
    p_prune.add_argument("--drone-mask", action=argparse.BooleanOptionalAction, default=True)
    p_prune.add_argument("--drone-mask-path", default=None)
    p_prune.add_argument("--work-res", type=int, default=960)
    p_prune.add_argument("--max-train-kfs", type=int, default=55)
    p_prune.add_argument("--min-views", type=int, default=2)
    p_prune.add_argument("--min-opacity", type=float, default=0.05)
    p_prune.add_argument("--max-anisotropy", type=float, default=25.0)
    p_prune.add_argument("--downscale", type=int, default=2)
    p_prune.add_argument("--post-polish-iters", type=int, default=1500)
    p_prune.add_argument("--lambda-aniso", type=float, default=0.003)
    p_prune.add_argument("--rasterize-mode", choices=["antialiased", "classic"], default="antialiased")
    p_prune.add_argument("--cache-items", type=int, default=450)
    p_prune.add_argument("--device", default="cuda:0")
    p_prune.add_argument("--seed", type=int, default=42)
    p_prune.set_defaults(func=cmd_prune)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
