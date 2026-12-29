"""Standalone CLI: ``d2m-train`` — Temporal Dual-Fisheye 3DGS Trainer & Exporter (M4.P5)."""
from __future__ import annotations

import argparse
import inspect
import json
import shutil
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
from d2m.gs.chunked import (
    ChunkedSingleLensTrainer,
    _merge_skybox_states,
    load_chunk_bundles,
    merge_chunk_models,
)
from d2m.gs.cubemap import StreamingCubemapDataset
from d2m.gs.dataset import StreamingFisheyeDataset
from d2m.gs.eval import evaluate_heldout
from d2m.gs.export import export_path_json, export_ply, export_scene_bundle_artifacts, export_splat
from d2m.gs.native_engine import NATIVE_ITERS, NATIVE_MAX_SPLATS, NATIVE_POLISH_ITERS
from d2m.gs.native_engine import recipe as native_recipe
from d2m.gs.native_engine import train_native
from d2m.gs.pose_refine import apply_saved_pose_state, save_pose_state, summarize_pose_state
from d2m.gs.single_lens_crops import StreamingSingleLensCropDataset
from d2m.gs.skybox import DirectionalSkybox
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


def resolve_run_defaults(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve mode-dependent ``d2m-train run`` defaults (splatfacto parity for ``single_lens``)."""
    is_sl = args.camera_mode == "single_lens"
    is_native = getattr(args, "engine", "python") == "native"
    is_mcmc = str(getattr(args, "strategy", "default")).lower() == "mcmc"
    eff_iters = int(args.iters) if args.iters is not None else (NATIVE_ITERS if is_native else 20_000 if is_sl else 9_000)
    eff_refine_stop = (
        int(args.refine_stop_iter)
        if args.refine_stop_iter is not None
        else (int(0.65 * eff_iters) if (is_sl and eff_iters >= 15_000) else None)
    )
    default_prune_opa = 0.005 if (is_sl and is_mcmc) else (0.015 if is_sl else 0.05)
    default_prune_px = 0.1 if (is_sl and is_mcmc) else (0.2 if is_sl else 0.5)
    return {
        "iters": eff_iters,
        "max_gaussians": int(args.max_gaussians) if args.max_gaussians is not None else (NATIVE_MAX_SPLATS if is_native else 900_000 if is_sl else 500_000),
        "grow_grad2d": float(args.grow_grad2d) if args.grow_grad2d is not None else (0.00075 if is_sl else 0.0008),
        "refine_every": int(args.refine_every) if getattr(args, "refine_every", None) is not None else (150 if is_sl else 100),
        "reset_every": int(args.reset_every) if getattr(args, "reset_every", None) is not None else 3_000,
        "lambda_aniso": float(args.lambda_aniso) if args.lambda_aniso is not None else (0.0005 if is_sl else 0.003),
        "exposure_comp": bool(args.exposure_comp) if args.exposure_comp is not None else is_sl,
        "prune_min_opacity": float(args.prune_min_opacity) if args.prune_min_opacity is not None else default_prune_opa,
        "prune_max_anisotropy": float(args.prune_max_anisotropy) if args.prune_max_anisotropy is not None else (40.0 if is_sl else 25.0),
        "prune_min_px": float(args.prune_min_px) if getattr(args, "prune_min_px", None) is not None else default_prune_px,
        "min_opacity": float(args.min_opacity) if args.min_opacity is not None else (0.005 if (is_sl and is_mcmc) else (0.01 if is_sl else 0.02)),
        "cache_items": int(args.cache_items) if args.cache_items is not None else (2048 if is_sl else 1536),
        "refine_stop_iter": eff_refine_stop,
    }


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

    eff = resolve_run_defaults(args)
    eff_iters = int(eff["iters"])
    eff_max_gs = int(eff["max_gaussians"])
    eff_grow_grad2d = float(eff["grow_grad2d"])
    eff_refine_every = int(eff["refine_every"])
    eff_reset_every = int(eff["reset_every"])
    eff_lambda_aniso = float(eff["lambda_aniso"])
    eff_exposure_comp = bool(eff["exposure_comp"])
    eff_prune_min_opa = float(eff["prune_min_opacity"])
    eff_prune_max_aniso = float(eff["prune_max_anisotropy"])
    eff_prune_min_px = float(eff["prune_min_px"])
    eff_min_opa = float(eff["min_opacity"])
    eff_cache_items = int(eff["cache_items"])
    eff_refine_stop = eff["refine_stop_iter"]

    _check_gsplat_opacity_reset_patch()
    m1 = load_manifest(manifest_path)
    dm = load_depth_manifest(depth_path) if depth_path is not None else None
    pm = load_pose_manifest(poses_path)

    print(
        f"[M4] Loading dataset: {len(pm.poses)} keyframes, "
        f"iters={eff_iters} (stage1={args.stage1_iters}), "
        f"max_gaussians={eff_max_gs}, sh_degree={args.sh_degree}, "
        f"exposure_comp={eff_exposure_comp}",
        flush=True,
    )
    use_native = args.engine == "native"
    if args.post_prune_polish is None:
        args.post_prune_polish = NATIVE_POLISH_ITERS if use_native else 1500
    if args.importance_sampling is None:
        args.importance_sampling = use_native
    if use_native and (args.camera_mode != "single_lens" or bool(args.chunked) or args.init_mode == "hybrid"):
        raise ValueError("--engine native needs --camera-mode single_lens, landmark initialisation and no --chunked.")
    nvme_cache_dir = args.nvme_cache_dir
    own_crop_cache = use_native and nvme_cache_dir is None
    if own_crop_cache:
        nvme_cache_dir = str(out_dir / "crop_cache")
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
            max_cache_items=eff_cache_items,
            max_train_kfs=int(args.max_train_kfs) if args.max_train_kfs is not None else None,
            use_drone_mask=bool(args.drone_mask),
            drone_mask_path=args.drone_mask_path,
            mask_out_dir=out_dir,
            nvme_cache_dir=nvme_cache_dir,
        )
    elif args.camera_mode == "cubemap":
        dataset = StreamingCubemapDataset(
            manifest_path,
            depth_path,
            poses_path,
            work_res=int(args.work_res) if args.work_res is not None else 960,
            max_cache_items=eff_cache_items,
            max_train_kfs=int(args.max_train_kfs) if args.max_train_kfs is not None else None,
        )
    else:
        dataset = StreamingFisheyeDataset(
            manifest_path,
            depth_path,
            poses_path,
            work_res=args.work_res,
            valid_frac=args.valid_frac,
            max_cache_items=eff_cache_items,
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
        f"aa={args.rasterize_mode} | absgrad={args.absgrad} | sel_adam={args.selective_adam} | "
        f"grow={eff_grow_grad2d} | aniso={eff_lambda_aniso} | exp_comp={eff_exposure_comp}",
        flush=True,
    )
    preload_info: dict[str, Any] | None = None
    if use_native and isinstance(dataset, StreamingSingleLensCropDataset):
        t_crops = time.perf_counter()
        preload_info = {"mode": "native", "preloaded": dataset.write_train_crops(), "elapsed_s": round(time.perf_counter() - t_crops, 3)}
        print(f"[M4] Preload: {preload_info}", flush=True)
    elif isinstance(dataset, (StreamingCubemapDataset, StreamingSingleLensCropDataset)) and bool(args.preload_cache):
        preload_info = dataset.preload_train_views()
        print(f"[M4] Preload: {preload_info}", flush=True)

    eff_app_mode = getattr(args, "appearance_mode", None)
    if eff_app_mode is None:
        eff_app_mode = "affine" if eff_exposure_comp else "none"
    eff_skybox = bool(getattr(args, "skybox", False))
    eff_sky_shell = int(args.sky_shell_points)
    if eff_skybox and getattr(args, "sky_shell_points", None) == 2000:
        eff_sky_shell = 0

    cfg = TrainConfig(
        total_iters=eff_iters,
        stage1_iters=int(args.stage1_iters),
        sh_degree=int(args.sh_degree),
        sh_ramp_every=int(args.sh_ramp_every),
        max_gaussians=eff_max_gs,
        lambda_scale_reg=float(args.lambda_scale_reg),
        refine_start_iter=int(args.refine_start_iter),
        refine_stop_iter=eff_refine_stop,
        refine_every=eff_refine_every,
        reset_every=eff_reset_every,
        grow_grad2d=eff_grow_grad2d,
        lambda_depth=float(args.lambda_depth),
        lambda_normal=float(args.lambda_normal),
        lambda_aniso=eff_lambda_aniso,
        visdom_min_views=int(args.visdom_min_views),
        pose_refine_lr=(
            float(args.pose_refine_lr)
            if args.pose_refine_lr is not None
            else (5e-5 if args.camera_mode == "single_lens" else 0.0)
        ),
        persist_pose_refine=bool(args.persist_pose_refine),
        with_ut=bool(args.with_ut) if args.camera_mode == "fisheye" else False,
        init_mode=eff_init_mode,
        sky_shell_points=eff_sky_shell,
        absgrad=bool(args.absgrad),
        revised_opacity=bool(args.revised_opacity),
        pause_refine_after_reset=int(args.pause_refine_after_reset),
        refine_scale2d_stop_iter=int(args.refine_scale2d_stop_iter) if args.refine_scale2d_stop_iter is not None else None,
        rasterize_mode=str(args.rasterize_mode),
        use_selective_adam=bool(args.selective_adam),
        consistent_scene_scale=is_pinhole_mode,
        exposure_comp=eff_exposure_comp,
        exp_anchor_weight=float(getattr(args, "exp_anchor_weight", 0.05)),
        exp_offdiag_weight=float(getattr(args, "exp_offdiag_weight", 1.0)),
        appearance_mode=str(eff_app_mode),
        bilagrid_shape=str(getattr(args, "bilagrid_shape", "auto")),
        bilagrid_lr=float(getattr(args, "bilagrid_lr", 2e-3)),
        bilagrid_tv_weight=float(getattr(args, "bilagrid_tv_weight", 10.0)),
        bilagrid_anchor_weight=float(getattr(args, "bilagrid_anchor_weight", 0.05)),
        skybox=eff_skybox,
        skybox_res=int(getattr(args, "skybox_res", 64)),
        skybox_lr=float(getattr(args, "skybox_lr", 1e-2)),
        skybox_tv_weight=float(getattr(args, "skybox_tv_weight", 0.05)),
        importance_sampling=bool(getattr(args, "importance_sampling", False)),
        sky_weight=float(getattr(args, "sky_weight", 0.25)),
        strategy=str(getattr(args, "strategy", "default")),
        mcmc_noise_lr=float(getattr(args, "mcmc_noise_lr", 5e5)),
        mcmc_opacity_reg=float(getattr(args, "mcmc_opacity_reg", 0.01)),
        mcmc_scale_reg=float(getattr(args, "mcmc_scale_reg", 0.01)),
        rate_boost=float(getattr(args, "rate_boost", 1.0)),
        rate_boost_steps=int(getattr(args, "rate_boost_steps", 0)),
        schedule_scale=float(getattr(args, "schedule_scale", 1.0)),
        vram_limit_mb=float(args.vram_limit_mb),
        seed=int(args.seed),
    )
    do_rw_prune = (
        bool(args.prune_render_weight)
        if args.prune_render_weight is not None
        else is_pinhole_mode
    )
    chunking_meta: dict[str, Any] | None = None
    prune_report: dict[str, Any] | None = None
    if use_native and isinstance(dataset, StreamingSingleLensCropDataset):
        settings = native_recipe(eff_iters, eff_max_gs, int(args.post_prune_polish) if do_rw_prune else 0)
        for item in args.native_setting:
            name, sep, value = item.partition("=")
            if not sep:
                raise ValueError(f"--native-setting expects name=value, got {item!r}")
            settings[name] = value
        try:
            train_res = train_native(
                dataset, out_dir, settings, sky_shell_points=eff_sky_shell,
                importance_sampling=bool(args.importance_sampling), sky_weight=float(args.sky_weight),
                seed=int(args.seed), device=args.device,
            )
        finally:
            if own_crop_cache:
                shutil.rmtree(out_dir / "crop_cache", ignore_errors=True)
        dataset.set_pose_refinement(train_res.pose_state)
        print(
            f"[M4] Native engine trained in {train_res.train_time_s:.2f}s | GS: {train_res.initial_gaussians} -> "
            f"{train_res.final_gaussians} | peak_vram={train_res.peak_vram_mb:.1f} MB",
            flush=True,
        )
    elif bool(getattr(args, "chunked", False)) and args.camera_mode == "single_lens":
        chunk_trainer = ChunkedSingleLensTrainer(
            cfg,
            chunk_length_m=float(getattr(args, "chunk_length_m", 22.0)),
            overlap_kfs=int(getattr(args, "chunk_overlap_kfs", 4)),
            chunk_max_gaussians=int(getattr(args, "chunk_max_gaussians", 1_100_000)),
            chunk_iters=int(getattr(args, "chunk_iters", 7_500)),
            max_total_gaussians=eff_max_gs,
            post_polish_iters=int(args.post_prune_polish),
            prune_render_weight=do_rw_prune,
            prune_min_views=int(args.prune_min_views),
            prune_min_px=eff_prune_min_px,
            prune_min_opacity=eff_prune_min_opa,
            prune_max_anisotropy=eff_prune_max_aniso,
            merge_mode=str(getattr(args, "merge_mode", "neighbor_dedup")),  # type: ignore[arg-type]
            voxel_dedup_m=float(getattr(args, "voxel_dedup_m", 0.08)),
            allow_chunk_pose_refine=bool(getattr(args, "chunk_pose_refine", False)),
            auto_polish_iters=bool(getattr(args, "auto_polish_iters", True)),
            save_chunks_dir=getattr(args, "save_chunks_dir", None),
            device=args.device,
        )
        c_out = chunk_trainer.train(dataset)
        train_res = c_out.train_result
        chunking_meta = {
            "enabled": True,
            "num_chunks": c_out.num_chunks,
            "chunk_length_m": float(getattr(args, "chunk_length_m", 22.0)),
            "overlap_kfs": int(getattr(args, "chunk_overlap_kfs", 4)),
            "chunk_max_gaussians": int(getattr(args, "chunk_max_gaussians", 1_100_000)),
            "chunk_iters": int(getattr(args, "chunk_iters", 7_500)),
            "importance_sampling": bool(getattr(args, "importance_sampling", False)),
            "sky_weight": float(getattr(args, "sky_weight", 0.25)),
            "chunks": c_out.chunks,
            "merge_stats": c_out.merge_stats,
        }
        print(
            f"[M4 Ultra+] Done in {train_res.train_time_s:.2f}s | "
            f"chunks={c_out.num_chunks} | final_GS={train_res.final_gaussians:,} | "
            f"peak_vram={train_res.peak_vram_mb:.1f} MB",
            flush=True,
        )
    else:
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

        if train_res.pose_state is not None and isinstance(dataset, StreamingSingleLensCropDataset):
            dataset.set_pose_refinement(train_res.pose_state)
        model_out = train_res.model
        if do_rw_prune:
            keep_mask, prune_report = prune_by_render_weight(
                model_out,
                dataset,
                min_views=int(args.prune_min_views),
                min_px=eff_prune_min_px,
                min_opacity=eff_prune_min_opa,
                max_anisotropy=eff_prune_max_aniso,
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
                    lambda_aniso=eff_lambda_aniso,
                    exposure_state=train_res.exposure_state,
                    skybox_state=train_res.skybox_state,
                    bilagrid_state=train_res.bilagrid_state,
                )
                model_out = pol_res.model
                with torch.no_grad():
                    opa = model_out.activated_opacities()
                    sc = model_out.activated_scales()
                    aniso = sc.max(dim=-1).values / torch.clamp(sc.min(dim=-1).values, min=1e-6)
                    keep2 = (opa >= eff_prune_min_opa) & (aniso <= eff_prune_max_aniso)
                    if int(keep2.sum().item()) > 100:
                        model_out = apply_visdom_mask_to_model(model_out, keep2)
                train_res.train_time_s = round(train_res.train_time_s + pol_res.train_time_s, 3)
                train_res.final_gaussians = model_out.num_gaussians
                train_res.peak_vram_mb = max(train_res.peak_vram_mb, pol_res.peak_vram_mb)
            train_res.model = model_out

    eval_skybox = (
        DirectionalSkybox.from_state(train_res.skybox_state, device=args.device)
        if train_res.skybox_state is not None
        else None
    )
    comp_path = out_dir / "eval_comparison.jpg"
    eval_summary = evaluate_heldout(
        train_res.model,
        dataset,
        out_comparison_path=comp_path,
        active_sh_degree=int(args.sh_degree),
        with_ut=bool(args.with_ut) if args.camera_mode == "fisheye" else False,
        rasterize_mode=str(args.rasterize_mode),
        skybox=eval_skybox,
        device=args.device,
    )
    exp_eval_txt = (
        f" | exp_matched_PSNR={eval_summary.mean_psnr_exp_matched_db:.2f} dB"
        f" exp_matched_SSIM={eval_summary.mean_ssim_exp_matched:.4f}"
        if (eval_summary.mean_psnr_exp_matched_db is not None and eval_summary.mean_ssim_exp_matched is not None)
        else ""
    )
    print(
        f"[M4] Held-out eval ({eval_summary.num_views} views): "
        f"mean_PSNR={eval_summary.mean_psnr_db:.2f} dB "
        f"(min={eval_summary.min_psnr_db:.2f}, max={eval_summary.max_psnr_db:.2f}) | "
        f"mean_SSIM={eval_summary.mean_ssim:.4f}{exp_eval_txt}",
        flush=True,
    )

    t_exp = time.perf_counter()
    ply_meta = export_ply(train_res.model, out_dir / "splat.ply", min_opacity=eff_min_opa)
    save_pose_state(out_dir, train_res.pose_state, dataset.cameras)
    splat_meta = export_splat(train_res.model, out_dir / "scene.splat", min_opacity=eff_min_opa)
    path_meta = export_path_json(pm, out_dir / "path.json")
    skybox_meta: dict[str, Any] | None = None
    if eval_skybox is not None:
        sb_npz = eval_skybox.save_npz(out_dir / "skybox.npz")
        sb_png = out_dir / "skybox_equirect.png"
        eval_skybox.export_equirect_image(sb_png)
        skybox_meta = {
            "enabled": True,
            "res": int(eval_skybox.res),
            "npz": str(sb_npz),
            "equirect_png": str(sb_png),
        }
    export_scene_bundle_artifacts(
        out_dir,
        pm,
        engine="devenav" if use_native else "d2m_v2" if str(args.strategy) == "mcmc" or bool(args.skybox) else "d2m_v1",
        manifest_path=manifest_path,
    )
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
        "engine": str(args.engine),
        "camera_mode": str(args.camera_mode),
        "rasterize_mode": str(args.rasterize_mode),
        "work_res": dataset.width,
        "depth_scale": round(dataset.depth_scale, 5),
        "scene_scale_m": round(dataset.scene_scale_m, 4),
        "preload": preload_info,
        "sampson_median_px": pm.stats.sampson_median_px,
        "sampson_p90_px": pm.stats.sampson_p90_px,
        "cross_lens_overlap_px": pm.stats.cross_lens_overlap_px,
        "exp_matched_psnr_db": eval_summary.mean_psnr_exp_matched_db,
        "exp_matched_ssim": eval_summary.mean_ssim_exp_matched,
        "exposure_anchor": {
            "enabled": bool(eff_exposure_comp),
            "exp_anchor_weight": float(cfg.exp_anchor_weight),
            "exp_offdiag_weight": float(cfg.exp_offdiag_weight),
        },
        "pose_refinement": summarize_pose_state(train_res.pose_state),
        "appearance": {
            "mode": str(eff_app_mode),
            "bilagrid_shape": (
                tuple(train_res.bilagrid_state["grid_shape"])
                if train_res.bilagrid_state is not None
                else None
            ),
            "bilagrid_tv_weight": float(cfg.bilagrid_tv_weight),
            "bilagrid_anchor_weight": float(cfg.bilagrid_anchor_weight),
        },
        "skybox": skybox_meta,
        "chunking": chunking_meta,
        "train": {
            "total_iters": train_res.total_iters,
            "stage1_iters": train_res.stage1_iters,
            "stage2_iters": train_res.stage2_iters,
            "strategy": train_res.strategy,
            "mcmc_relocated_total": train_res.mcmc_relocated_total,
            "mcmc_added_total": train_res.mcmc_added_total,
            "rate_boost": train_res.rate_boost,
            "schedule_scale": train_res.schedule_scale,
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
            nvme_cache_dir=args.nvme_cache_dir,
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

    pose_state = apply_saved_pose_state(dataset, ply_path.parent) if args.refined_poses else None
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
    save_pose_state(out_dir, pose_state, dataset.cameras)
    splat_meta = export_splat(model, out_dir / "scene.splat", min_opacity=float(args.min_opacity))
    path_meta = export_path_json(pm, out_dir / "path.json")
    export_scene_bundle_artifacts(
        out_dir,
        pm,
        engine="d2m_v2",
        manifest_path=manifest_path,
    )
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
        "rasterize_mode": str(args.rasterize_mode),
        "pose_refinement": summarize_pose_state(pose_state),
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


def cmd_merge_chunks(args: argparse.Namespace) -> int:
    """Fast CPU offline re-merge of saved chunk bundles (M2.3.P1.2)."""
    t0 = time.perf_counter()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    models, chunks, _exps, sky_states, _bgs = load_chunk_bundles(args.chunks_dir)
    merged, stats = merge_chunk_models(
        models,
        chunks,
        max_total_gaussians=int(args.max_gaussians),
        merge_mode=str(args.merge_mode),  # type: ignore[arg-type]
        voxel_dedup_m=float(args.voxel_dedup_m),
    )
    ply_meta = export_ply(merged, out_dir / "splat.ply", min_opacity=float(args.min_opacity))
    splat_meta = export_splat(merged, out_dir / "scene.splat", min_opacity=float(args.min_opacity))
    merged_sky = _merge_skybox_states(sky_states)
    if merged_sky is not None:
        sb = DirectionalSkybox.from_state(merged_sky, device="cpu")
        sb.save_npz(out_dir / "skybox.npz")
        sb.export_equirect_image(out_dir / "skybox_equirect.png")
    elapsed = round(time.perf_counter() - t0, 3)
    report = {
        "chunks_dir": str(Path(args.chunks_dir).resolve()),
        "merge_stats": stats,
        "ply": ply_meta,
        "splat": splat_meta,
        "elapsed_s": elapsed,
    }
    (out_dir / "merge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[M2.3 merge-chunks] Done in {elapsed:.2f}s | final_GS={merged.num_gaussians:,} -> {out_dir}", flush=True)
    return 0


def cmd_reliability(args: argparse.Namespace) -> int:
    from d2m.gs import reliability

    started = time.perf_counter()
    try:
        dataset = reliability.open_dataset(args.run_dir, args.poses, args.drone_mask_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[reliability] ERROR: {exc}", flush=True)
        return 2
    result = reliability.build(args.run_dir, dataset, device=args.device)
    print(f"[reliability] {result} in {time.perf_counter() - started:.1f}s", flush=True)
    return 0


def cmd_defog(args: argparse.Namespace) -> int:
    from d2m.gs import defog, reliability

    started = time.perf_counter()
    try:
        dataset = reliability.open_dataset(args.run_dir, args.poses, args.drone_mask_path)
        result = defog.clean(args.run_dir, dataset, device=args.device)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[defog] ERROR: {exc}", flush=True)
        return 2
    print(f"[defog] {result} in {time.perf_counter() - started:.1f}s", flush=True)
    return 0


def cmd_floor_plan(args: argparse.Namespace) -> int:
    from d2m.gs import floor_plan

    try:
        print(f"[floor-plan] {floor_plan.build(args.run_dir, device=args.device)}", flush=True)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[floor-plan] ERROR: {exc}", flush=True)
        return 2
    return 0


def cmd_reflight(args: argparse.Namespace) -> int:
    from d2m.gs import reflight

    try:
        result = reflight.build(args.run_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[reflight] ERROR: {exc}", flush=True)
        return 2
    print(f"[reflight] {len(result['places'])} places to fly again", flush=True)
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
    p_run.add_argument("--iters", type=int, default=None, help="Total training iterations (default: 23500 for --engine native, else 20000 for single_lens, 9000 otherwise)")
    p_run.add_argument("--stage1-iters", type=int, default=1000, help="Stage 1 temporal growth iters (default: 1000)")
    p_run.add_argument("--camera-mode", choices=["cubemap", "single_lens", "fisheye"], default="cubemap", help="Training camera model (default: cubemap)")
    p_run.add_argument("--crop-fov-deg", type=float, default=90.0, help="Pin90 crop FOV in degrees for single_lens mode (default: 90.0)")
    p_run.add_argument("--crop-tilt-deg", type=float, default=52.0, help="Ring crop tilt from optical axis in degrees (default: 52.0)")
    p_run.add_argument("--engine", choices=["python", "native"], default="python", help="Training engine: python (gsplat) or native (C++/CUDA, built by native/build.ps1; single_lens only)")
    p_run.add_argument("--native-setting", action="append", default=[], metavar="NAME=VALUE", help="Override a field of TrainConfig in native/src/train/trainer.h; repeatable")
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
    p_run.add_argument("--refine-every", type=int, default=None, help="Densification interval (default: 150 for single_lens, 100 otherwise)")
    p_run.add_argument("--grow-grad2d", type=float, default=None, help="Densification gradient threshold (default: 0.00075 for single_lens, 0.0008 otherwise)")
    p_run.add_argument("--absgrad", action=argparse.BooleanOptionalAction, default=True, help="Enable AbsGS absgrad densification (default: True)")
    p_run.add_argument("--revised-opacity", action=argparse.BooleanOptionalAction, default=True, help="Enable revised opacity splitting heuristic (default: True)")
    p_run.add_argument("--rasterize-mode", choices=["antialiased", "classic"], default="antialiased", help="Mip-Splatting antialiased rasterization (default: antialiased)")
    p_run.add_argument("--selective-adam", action=argparse.BooleanOptionalAction, default=True, help="Use gsplat SelectiveAdam on CUDA (default: True)")
    p_run.add_argument("--lambda-scale-reg", type=float, default=0.0, help="Optional >0.25m scale penalty weight (default: 0.0)")
    p_run.add_argument("--work-res", type=int, default=None, help="Optional override working resolution")
    p_run.add_argument("--valid-frac", type=float, default=0.975, help="Active fisheye circle radius fraction (default: 0.975)")
    p_run.add_argument("--with-ut", action=argparse.BooleanOptionalAction, default=False, help="Enable 3DGUT eval3d fisheye + radial distortion; requires --pose-refine-lr 0 (default: False)")
    p_run.add_argument("--pose-refine-lr", type=float, default=None, help="Live per-view/lens SE(3) pose refinement LR (default: 5e-5 for single_lens, 0.0 otherwise)")
    p_run.add_argument("--persist-pose-refine", action=argparse.BooleanOptionalAction, default=True, help="Keep refined single_lens poses for prune/polish/eval; held-out views use interpolated corrections (default: True)")
    p_run.add_argument("--lambda-depth", type=float, default=0.0, help="Tier-1 depth prior weight (default: 0.0)")
    p_run.add_argument("--lambda-normal", type=float, default=0.0, help="Tier-1 normal smoothness weight (default: 0.0)")
    p_run.add_argument("--lambda-aniso", type=float, default=None, help="Tier-1 anisotropy scale reg weight (default: 0.0005 for single_lens, 0.003 otherwise)")
    p_run.add_argument("--visdom-min-views", type=int, default=0, help="VisDom min distinct views for in-loop pruning (default: 0; superseded by render-weight prune)")
    p_run.add_argument("--cache-items", type=int, default=None, help="Max CPU LRU cached images (default: 2048 for single_lens, 1536 otherwise)")
    p_run.add_argument("--nvme-cache-dir", default=None, help="Optional NVMe directory for single_lens crop ring-buffer fallback when RAM is constrained")
    p_run.add_argument("--preload-cache", action=argparse.BooleanOptionalAction, default=True, help="Parallel-preload cubemap train views into RAM within RAM budget (default: True)")
    p_run.add_argument("--max-gaussians", type=int, default=None, help="Maximum Gaussian cap (default: 900000 for single_lens, 500000 otherwise)")
    p_run.add_argument("--sh-degree", type=int, default=3, help="Maximum SH degree (default: 3)")
    p_run.add_argument("--reset-every", type=int, default=None, help="Opacity reset interval in Stage 2 (default: 3000)")
    p_run.add_argument("--min-opacity", type=float, default=None, help="Min opacity for export filtering (default: 0.01 for single_lens, 0.02 otherwise)")
    p_run.add_argument("--vram-limit-mb", type=float, default=7200.0, help="Hard CUDA VRAM ceiling in MiB (default: 7200)")
    p_run.add_argument("--exposure-comp", action=argparse.BooleanOptionalAction, default=None, help="Enable per-(kf, lens) affine exposure compensation (default: True for single_lens, False otherwise)")
    p_run.add_argument("--exp-anchor-weight", type=float, default=0.05, help="Canonical zero-mean exposure anchor loss weight (default: 0.05)")
    p_run.add_argument("--exp-offdiag-weight", type=float, default=1.0, help="Off-diagonal exposure matrix penalty weight (default: 1.0)")
    p_run.add_argument("--appearance-mode", choices=["none", "affine", "bilagrid"], default=None, help="Per-view appearance model: none, affine, or bilagrid (default: derived from --exposure-comp)")
    p_run.add_argument("--bilagrid-shape", default="auto", help="Bilateral grid shape WxHxD or 'auto' (default: auto)")
    p_run.add_argument("--bilagrid-lr", type=float, default=2e-3, help="Bilateral grid Adam LR (default: 2e-3)")
    p_run.add_argument("--bilagrid-tv-weight", type=float, default=10.0, help="Bilateral grid TV smoothness loss weight (default: 10.0)")
    p_run.add_argument("--bilagrid-anchor-weight", type=float, default=0.05, help="Bilateral grid global identity anchor weight (default: 0.05)")
    p_run.add_argument("--skybox", action=argparse.BooleanOptionalAction, default=False, help="Enable differentiable 6-face ENU cubemap skybox (default: False)")
    p_run.add_argument("--skybox-res", type=int, default=64, help="Cubemap face resolution for skybox (default: 64)")
    p_run.add_argument("--skybox-lr", type=float, default=1e-2, help="Skybox Adam LR (default: 1e-2)")
    p_run.add_argument("--skybox-tv-weight", type=float, default=0.05, help="Skybox TV + seam smoothness weight (default: 0.05)")
    p_run.add_argument("--chunked", action=argparse.BooleanOptionalAction, default=False, help="Enable overlapping spatial chunk training + Voronoi merge for Ultra+ (default: False)")
    p_run.add_argument("--chunk-length-m", type=float, default=22.0, help="Target arc length per spatial chunk in meters (default: 22.0)")
    p_run.add_argument("--chunk-overlap-kfs", type=int, default=4, help="Symmetric overlap keyframes added to each chunk (default: 4)")
    p_run.add_argument("--chunk-max-gaussians", type=int, default=1_100_000, help="Per-chunk Gaussian cap before Voronoi merge (default: 1100000)")
    p_run.add_argument("--chunk-iters", type=int, default=7_500, help="Training iterations per spatial chunk (default: 7500)")
    p_run.add_argument("--merge-mode", choices=["neighbor_dedup", "voronoi_global"], default="neighbor_dedup", help="Chunk merge strategy: loop-safe neighbor_dedup or legacy voronoi_global (default: neighbor_dedup)")
    p_run.add_argument("--voxel-dedup-m", type=float, default=0.08, help="Voxel size [m] for non-adjacent loop dedup (default: 0.08)")
    p_run.add_argument("--save-chunks-dir", default=None, help="Optional dir to persist chunk bundles + manifest for fast offline re-merge")
    p_run.add_argument("--auto-polish-iters", action=argparse.BooleanOptionalAction, default=True, help="Scale chunked post-merge polish to view count [post_polish_iters, 8000] (default: True)")
    p_run.add_argument("--chunk-pose-refine", action=argparse.BooleanOptionalAction, default=False, help="Allow per-chunk SE(3) pose refinement (default: False locks global Rig-BA frame)")
    p_run.add_argument("--importance-sampling", action=argparse.BooleanOptionalAction, default=None, help="Downweight sky crops and prioritize textured detail views (default: on for --engine native)")
    p_run.add_argument("--sky-weight", type=float, default=0.25, help="Relative sampling weight for top_up sky crop (default: 0.25)")
    p_run.add_argument("--strategy", choices=["default", "mcmc"], default="default", help="Densification strategy: default or mcmc (V2 fast relocation, default: default)")
    p_run.add_argument("--mcmc-noise-lr", type=float, default=5e5, help="MCMC position noise LR (auto-scaled by scene radius, default: 5e5)")
    p_run.add_argument("--mcmc-opacity-reg", type=float, default=0.01, help="MCMC opacity regularization weight (default: 0.01)")
    p_run.add_argument("--mcmc-scale-reg", type=float, default=0.01, help="MCMC scale regularization weight (default: 0.01)")
    p_run.add_argument("--rate-boost", type=float, default=1.0, help="Fast-schedule LR boost (b on scales/quats/sh, b^2 on opacities, default: 1.0)")
    p_run.add_argument("--rate-boost-steps", type=int, default=0, help="Hold steps for rate boost before linear cooldown to 1.0 (default: 0)")
    p_run.add_argument("--schedule-scale", type=float, default=1.0, help="Scale refine_start/refine_every/sh_ramp proportionally (default: 1.0)")
    p_run.add_argument("--prune-render-weight", action=argparse.BooleanOptionalAction, default=None, help="Run exact blending-weight floater pruning after train (default: True for cubemap/single_lens)")
    p_run.add_argument("--prune-min-views", type=int, default=2, help="Min supporting train views for weight pruning (default: 2)")
    p_run.add_argument("--prune-min-px", type=float, default=None, help="Min full-res pixel support threshold for weight pruning (default: 0.2 for single_lens, 0.5 otherwise)")
    p_run.add_argument("--prune-min-opacity", type=float, default=None, help="Min opacity for haze pruning (default: 0.015 for single_lens, 0.05 otherwise)")
    p_run.add_argument("--prune-max-anisotropy", type=float, default=None, help="Max scale anisotropy ratio for needle pruning (default: 40.0 for single_lens, 25.0 otherwise)")
    p_run.add_argument("--post-prune-polish", type=int, default=None, help="Post-prune polish iters (default: 3000 for --engine native, else 1500)")
    p_run.add_argument("--device", default="cuda:0", help="Compute device (default: cuda:0)")
    p_run.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    p_run.set_defaults(func=cmd_run)

    p_prune = sub.add_parser("prune", help="Prune an existing splat.ply by exact blending-weight support, haze & anisotropy")
    p_prune.add_argument("--ply", required=True, help="Input splat.ply path")
    p_prune.add_argument("--manifest", required=True, help="Path to M1 manifest.json")
    p_prune.add_argument("--depth", default=None, help="Optional path to M2 depth_manifest.json")
    p_prune.add_argument("--poses", required=True, help="Path to M3 poses.json")
    p_prune.add_argument("--out", required=True, help="Output directory")
    p_prune.add_argument("--refined-poses", action=argparse.BooleanOptionalAction, default=True, help="Use pose_refinement.npz found next to --ply (default: True)")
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
    p_prune.add_argument("--nvme-cache-dir", default=None, help="Optional NVMe directory for single_lens crop ring-buffer fallback")
    p_prune.add_argument("--device", default="cuda:0")
    p_prune.add_argument("--seed", type=int, default=42)
    p_prune.set_defaults(func=cmd_prune)

    p_merge = sub.add_parser("merge-chunks", help="Fast CPU offline re-merge of saved chunk bundles (M2.3)")
    p_merge.add_argument("chunks_dir", help="Directory containing chunks_manifest.json and chunk_XX.pt")
    p_merge.add_argument("--out", required=True, help="Output directory for merged splat.ply / scene.splat / merge_report.json")
    p_merge.add_argument("--merge-mode", choices=["neighbor_dedup", "voronoi_global"], default="neighbor_dedup")
    p_merge.add_argument("--voxel-dedup-m", type=float, default=0.08)
    p_merge.add_argument("--max-gaussians", type=int, default=2_200_000)
    p_merge.add_argument("--min-opacity", type=float, default=0.005)
    p_merge.set_defaults(func=cmd_merge_chunks)

    p_rel = sub.add_parser("reliability", help="Compare a trained model with its photos and write reliability.npz for the viewer")
    p_rel.add_argument("run_dir", help="Folder of a finished run (splat.ply, train_summary.json, frames_index.json)")
    p_rel.add_argument("--poses", default=None, help="poses.json the run was trained with (default: poses/<extracted folder name>)")
    p_rel.add_argument("--drone-mask-path", default=None, help="drone_mask.npz (default: next to poses.json)")
    p_rel.add_argument("--device", default="cuda:0")
    p_rel.set_defaults(func=cmd_reliability)

    p_fog = sub.add_parser("defog", help="Remove the faint splats that hang in front of the surfaces of a finished model")
    p_fog.add_argument("run_dir", help="Folder of a finished run (splat.ply, train_summary.json, frames_index.json)")
    p_fog.add_argument("--poses", default=None, help="poses.json the run was trained with (default: poses/<extracted folder name>)")
    p_fog.add_argument("--drone-mask-path", default=None, help="drone_mask.npz (default: next to poses.json)")
    p_fog.add_argument("--device", default="cuda:0")
    p_fog.set_defaults(func=cmd_defog)

    p_again = sub.add_parser("reflight", help="Suggest where to fly again; needs the reliability map and the collision grid")
    p_again.add_argument("run_dir", help="Folder of a finished run")
    p_again.set_defaults(func=cmd_reflight)

    p_plan = sub.add_parser("floor-plan", help="Draw an indoor model from above, without its ceiling, to floor_plan.png")
    p_plan.add_argument("run_dir", help="Folder of a finished run (splat.ply, path.json)")
    p_plan.add_argument("--device", default="cuda:0")
    p_plan.set_defaults(func=cmd_floor_plan)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
