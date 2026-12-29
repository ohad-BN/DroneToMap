"""Standalone CLI: ``d2m-blindspots`` — Two-Tier Blindspot Audit, Refinement & A/B Benchmark (M5/M10)."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from d2m.bench.schema import (
    BenchmarkRecord,
    QualityMetrics,
    StageTimes,
    TrajectoryMetrics,
    save_benchmark,
)
from d2m.blindspots.probes import (
    detect_blindspots,
    evaluate_offpath_distance_bins,
    generate_offpath_probes,
)
from d2m.blindspots.repair import run_decoupled_tier2_repair
from d2m.blindspots.visdom import (
    compute_gaussian_visibility,
    load_ply_to_gaussian_model,
    prune_visdom_floaters,
)
from d2m.depth.model import load_depth_manifest
from d2m.gs.cubemap import StreamingCubemapDataset
from d2m.gs.dataset import StreamingFisheyeDataset
from d2m.gs.eval import evaluate_heldout
from d2m.gs.export import export_path_json, export_ply, export_scene_bundle_artifacts, export_splat
from d2m.gs.init_points import GaussianModel
from d2m.gs.pose_refine import POSE_REFINEMENT_FILE, apply_saved_pose_state, save_pose_state, summarize_pose_state
from d2m.gs.single_lens_crops import StreamingSingleLensCropDataset
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig
from d2m.osv.schema import load_manifest
from d2m.pose.schema import load_pose_manifest
from d2m.vram import release_cuda_cache


def _build_dataset(
    manifest_path: Path,
    depth_path: Path | None,
    poses_path: Path,
    *,
    camera_mode: str,
    work_res: int | None,
    drone_mask_path: str | None = None,
    max_train_kfs: int | None = None,
    out_dir: Path | None = None,
) -> StreamingSingleLensCropDataset | StreamingCubemapDataset | StreamingFisheyeDataset:
    if camera_mode == "single_lens":
        return StreamingSingleLensCropDataset(
            manifest_path,
            depth_path,
            poses_path,
            work_res=int(work_res) if work_res is not None else 1024,
            max_train_kfs=max_train_kfs,
            drone_mask_path=drone_mask_path,
            mask_out_dir=out_dir,
        )
    if camera_mode == "cubemap":
        return StreamingCubemapDataset(
            manifest_path,
            depth_path,
            poses_path,
            work_res=int(work_res) if work_res is not None else 960,
            max_train_kfs=max_train_kfs,
        )
    return StreamingFisheyeDataset(manifest_path, depth_path, poses_path, work_res=work_res)


def _resolve_rasterize_mode(requested: str | None, run_dir: Path | None) -> str:
    """Use the mode the model was trained with; scoring or tuning it in another mode is misleading."""
    if requested is not None:
        return str(requested)
    for name in ("m5_ab_report.json", "prune_report.json", "train_summary.json"):
        path = run_dir / name if run_dir is not None else None
        if path is not None and path.is_file():
            mode = json.loads(path.read_text(encoding="utf-8")).get("rasterize_mode")
            if mode is not None:
                return str(mode)
    return "antialiased"  # d2m-train default; older runs did not record the mode


def _probe_camera_and_mask(dataset: Any) -> tuple[str, np.ndarray]:
    cam_model = str(getattr(dataset, "camera_model", "fisheye"))
    if cam_model == "pinhole":
        return "pinhole", np.ones((int(dataset.height), int(dataset.width)), dtype=bool)
    return "fisheye", np.asarray(dataset.mask_np, dtype=bool)


def _clone_model_to_cpu(model: GaussianModel) -> dict[str, torch.Tensor]:
    return {
        "means": model.means.detach().cpu().clone(),
        "quats": model.quats.detach().cpu().clone(),
        "scales": model.scales.detach().cpu().clone(),
        "opacities": model.opacities.detach().cpu().clone(),
        "sh0": model.sh0.detach().cpu().clone(),
        "shN": model.shN.detach().cpu().clone(),
    }


def _restore_model_from_cpu(state: dict[str, torch.Tensor], *, sh_degree: int, device: str) -> GaussianModel:
    dev = torch.device(device)
    return GaussianModel(
        means=state["means"].to(dev),
        quats=state["quats"].to(dev),
        scales_log=state["scales"].to(dev),
        opacities_logit=state["opacities"].to(dev),
        sh0=state["sh0"].to(dev),
        shN=state["shN"].to(dev),
        sh_degree=sh_degree,
    )


def evaluate_non_degrading_guard(
    base_metrics: dict[str, Any],
    repaired_metrics: dict[str, Any],
    *,
    max_psnr_drop_db: float = 0.05,
    max_hole_increase: float = 0.002,
) -> tuple[bool, str]:
    """Return ``(keep_repair, reason)`` ensuring M5 never degrades a sharper base model."""
    psnr_base = float(base_metrics["onpath_psnr_db"])
    psnr_after = float(repaired_metrics["onpath_psnr_db"])
    hole_base = float(base_metrics["blindspots"]["mean_hole_fraction"])
    hole_after = float(repaired_metrics["blindspots"]["mean_hole_fraction"])
    if psnr_after < psnr_base - float(max_psnr_drop_db):
        return False, f"psnr_regressed ({psnr_after:.3f} < {psnr_base:.3f} - {max_psnr_drop_db:.3f})"
    if hole_after > hole_base + float(max_hole_increase):
        return False, f"holes_increased ({hole_after:.5f} > {hole_base:.5f} + {max_hole_increase:.5f})"
    return True, "accepted_repair"


def _path_centers_tensor(dataset: Any, device: str) -> torch.Tensor:
    w2c = dataset.cameras.w2c_bot[dataset.train_kf_positions]
    centers = -np.einsum("nji,nj->ni", w2c[:, :3, :3], w2c[:, :3, 3]).astype(np.float32)
    return torch.from_numpy(centers).to(device=torch.device(device), dtype=torch.float32)


def _visdom_audit(
    model: Any,
    dataset: Any,
    *,
    min_views: int,
    device: str,
) -> dict[str, Any]:
    path_c = _path_centers_tensor(dataset, device)
    vis = compute_gaussian_visibility(model.means, dataset.cameras, dataset.train_views, device=device)
    _keep, report = prune_visdom_floaters(
        model.means,
        model.activated_opacities().detach(),
        vis,
        min_views=int(min_views),
        path_centers=path_c,
    )
    return asdict(report)


def _eval_arm(
    arm_name: str,
    model: Any,
    dataset: Any,
    probes: list[Any],
    *,
    sh_degree: int,
    min_views: int,
    rasterize_mode: str,
    device: str,
    eval_comp_path: Path | None = None,
    probe_grid_path: Path | None = None,
) -> dict[str, Any]:
    probe_cam, probe_mask = _probe_camera_and_mask(dataset)
    eval_sum = evaluate_heldout(
        model,
        dataset,
        out_comparison_path=eval_comp_path,
        active_sh_degree=sh_degree,
        rasterize_mode=rasterize_mode,
        device=device,
    )
    vis_audit: dict[str, Any]
    if probe_cam == "fisheye":
        vis_audit = _visdom_audit(model, dataset, min_views=min_views, device=device)
    else:
        vis_audit = {
            "total_gaussians": int(model.num_gaussians),
            "kept": int(model.num_gaussians),
            "pruned_low_vis": 0,
            "pruned_sky_floater": 0,
            "skipped_reason": "pinhole_mode",
        }
    bs_report = detect_blindspots(
        model,
        probes,
        dataset.width,
        dataset.height,
        probe_mask,
        active_sh_degree=sh_degree,
        out_grid_path=probe_grid_path,
        camera_model=probe_cam,
        rasterize_mode=rasterize_mode,
        device=device,
    )
    dist_bins = evaluate_offpath_distance_bins(
        model,
        dataset,
        device=device,
        active_sh_degree=sh_degree,
        camera_model=probe_cam,
        rasterize_mode=rasterize_mode,
    )
    print(
        f"[M5 {arm_name}] GS={model.num_gaussians} | "
        f"on-path PSNR={eval_sum.mean_psnr_db:.2f} dB SSIM={eval_sum.mean_ssim:.4f} | "
        f"exp_PSNR={eval_sum.mean_psnr_exp_matched_db} | "
        f"off-path 1.5m PSNR={dist_bins['psnr_offpath_1_4m_db']} | "
        f"hole={bs_report['mean_hole_fraction']*100:.2f}% | "
        f"low_vis={vis_audit['pruned_low_vis']}",
        flush=True,
    )
    return {
        "gaussian_count": int(model.num_gaussians),
        "onpath_psnr_db": eval_sum.mean_psnr_db,
        "onpath_ssim": eval_sum.mean_ssim,
        "onpath_psnr_exp_matched_db": eval_sum.mean_psnr_exp_matched_db,
        "onpath_ssim_exp_matched": eval_sum.mean_ssim_exp_matched,
        "onpath_min_psnr_db": eval_sum.min_psnr_db,
        "onpath_max_psnr_db": eval_sum.max_psnr_db,
        "psnr_offpath_1_4m_db": dist_bins["psnr_offpath_1_4m_db"],
        "distance_bins": dist_bins,
        "blindspots": bs_report,
        "visdom_audit": vis_audit,
        "eval_summary": asdict(eval_sum),
    }


def _copy_or_export_base_artifacts(
    base_dir: Path,
    base_model: GaussianModel,
    pm: Any,
    out_dir: Path,
    min_opacity: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    src_ply = base_dir / "splat.ply"
    src_splat = base_dir / "scene.splat"
    src_path = base_dir / "path.json"
    dst_ply = out_dir / "splat.ply"
    dst_splat = out_dir / "scene.splat"
    dst_path = out_dir / "path.json"

    if src_ply.is_file():
        shutil.copy2(src_ply, dst_ply)
        ply_meta: dict[str, Any] = {
            "path": str(dst_ply),
            "num_gaussians": int(base_model.num_gaussians),
            "size_bytes": int(dst_ply.stat().st_size),
            "copied_from_base": True,
        }
    else:
        ply_meta = export_ply(base_model, dst_ply, min_opacity=min_opacity)

    if src_splat.is_file():
        shutil.copy2(src_splat, dst_splat)
        splat_meta: dict[str, Any] = {
            "path": str(dst_splat),
            "num_gaussians": int(base_model.num_gaussians),
            "size_bytes": int(dst_splat.stat().st_size),
            "copied_from_base": True,
        }
    else:
        splat_meta = export_splat(base_model, dst_splat, min_opacity=min_opacity)

    if src_path.is_file():
        shutil.copy2(src_path, dst_path)
        p_raw = json.loads(dst_path.read_text(encoding="utf-8"))
        path_meta: dict[str, Any] = {
            "path": str(dst_path),
            "frame_count": int(p_raw.get("frame_count", len(pm.poses))),
            "copied_from_base": True,
        }
    else:
        path_meta = export_path_json(pm, dst_path)

    # The copied model only matches its own refined poses, so they travel together.
    src_poses = base_dir / POSE_REFINEMENT_FILE
    if src_poses.is_file():
        shutil.copy2(src_poses, out_dir / POSE_REFINEMENT_FILE)
    else:
        (out_dir / POSE_REFINEMENT_FILE).unlink(missing_ok=True)

    return ply_meta, splat_meta, path_meta


def cmd_scan(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    depth_path = Path(args.depth).resolve() if (args.depth and Path(args.depth).is_file()) else None
    dataset = _build_dataset(
        Path(args.manifest).resolve(),
        depth_path,
        Path(args.poses).resolve(),
        camera_mode=str(args.camera_mode),
        work_res=args.work_res,
        drone_mask_path=args.drone_mask_path,
        out_dir=out_dir,
    )
    pose_state = apply_saved_pose_state(dataset, Path(args.ply).resolve().parent) if args.refined_poses else None
    raster_mode = _resolve_rasterize_mode(args.rasterize_mode, Path(args.ply).resolve().parent)
    probe_cam, _probe_mask = _probe_camera_and_mask(dataset)
    model = load_ply_to_gaussian_model(args.ply, device=args.device)
    probes = generate_offpath_probes(
        dataset.cameras,
        offsets_m=(0.75, 1.5, 2.5, 4.0),
        max_probes=int(args.max_probes),
        camera_model=probe_cam,
        width=int(dataset.width),
        height=int(dataset.height),
        fov_deg=90.0,
    )
    res = _eval_arm(
        "scan",
        model,
        dataset,
        probes,
        sh_degree=model.sh_degree,
        min_views=int(args.min_views),
        rasterize_mode=raster_mode,
        device=args.device,
        probe_grid_path=out_dir / "offpath_probes.jpg",
    )
    res["rasterize_mode"] = raster_mode
    res["pose_refinement"] = summarize_pose_state(pose_state)
    metrics_path = out_dir / "offpath_metrics.json"
    metrics_path.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[M5 scan] Wrote {metrics_path} and {out_dir / 'offpath_probes.jpg'}", flush=True)
    return 0


def cmd_refine(args: argparse.Namespace) -> int:
    t_total0 = time.perf_counter()
    manifest_path = Path(args.manifest).resolve()
    depth_path = Path(args.depth).resolve() if (args.depth and Path(args.depth).is_file()) else None
    poses_path = Path(args.poses).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cam_mode = str(args.camera_mode)
    fine_tune_only = (
        bool(args.fine_tune_only)
        if args.fine_tune_only is not None
        else bool(args.base_run and cam_mode in ("single_lens", "cubemap"))
    )

    m1 = load_manifest(manifest_path)
    dm = load_depth_manifest(depth_path) if depth_path is not None else None
    pm = load_pose_manifest(poses_path)
    dataset = _build_dataset(
        manifest_path,
        depth_path,
        poses_path,
        camera_mode=cam_mode,
        work_res=args.work_res,
        drone_mask_path=args.drone_mask_path,
        max_train_kfs=int(args.max_train_kfs) if args.max_train_kfs is not None else None,
        out_dir=out_dir,
    )
    probe_cam, _probe_mask = _probe_camera_and_mask(dataset)
    probes = generate_offpath_probes(
        dataset.cameras,
        offsets_m=(0.75, 1.5, 2.5, 4.0),
        max_probes=int(args.max_probes),
        camera_model=probe_cam,
        width=int(dataset.width),
        height=int(dataset.height),
        fov_deg=90.0,
    )

    dataset_name = m1.source_files[0].file_name if m1.source_files else manifest_path.parent.name
    base_dir = Path(args.base_run).resolve() if args.base_run else None
    base_ply = (base_dir / "splat.ply") if base_dir is not None else None
    pose_state = apply_saved_pose_state(dataset, base_dir) if (base_dir is not None and args.refined_poses) else None

    raster_mode = _resolve_rasterize_mode(args.rasterize_mode, base_dir)

    # --- Fast Non-Degrading Fine-Tune-Only Path (M10 default for single_lens/cubemap + --base-run) ---
    if fine_tune_only:
        if base_dir is None or base_ply is None or not base_ply.is_file():
            raise FileNotFoundError(
                f"--fine-tune-only requires --base-run containing splat.ply (got {args.base_run!r})"
            )
        print(
            f"[M5 v2] Fine-tune-only mode ({cam_mode}): auditing {base_ply} "
            f"(hole_trigger={float(args.hole_trigger)*100:.2f}%)",
            flush=True,
        )
        base_model = load_ply_to_gaussian_model(base_ply, device=args.device)
        base_metrics = _eval_arm(
            "m4_base",
            base_model,
            dataset,
            probes,
            sh_degree=base_model.sh_degree,
            min_views=int(args.min_views),
            rasterize_mode=raster_mode,
            device=args.device,
            probe_grid_path=out_dir / "base_offpath_probes.jpg",
        )
        base_hole = float(base_metrics["blindspots"]["mean_hole_fraction"])
        hole_trigger = float(args.hole_trigger)
        decision = "kept_base"
        guard_reason = "repair_disabled"
        tier2_metrics: dict[str, Any] | None = None
        tier2_elapsed_s = 0.0
        peak_vram_mb = max(
            float(dm.peak_vram_mb) if dm is not None else 0.0,
            float(pm.stats.peak_vram_mb),
        )
        final_metrics = base_metrics
        final_model = base_model
        used_base_copy = True

        if base_hole < hole_trigger:
            decision = "skipped_low_holes"
            guard_reason = f"hole_fraction {base_hole:.5f} < trigger {hole_trigger:.5f}"
            print(f"[M5 v2] Fast-skip: {guard_reason} — preserving base artifacts untouched.", flush=True)
        elif args.repair_blindspots:
            base_cpu_state = _clone_model_to_cpu(base_model)
            base_sh_deg = base_model.sh_degree
            t2_res = run_decoupled_tier2_repair(
                base_model,
                dataset,
                probes,
                backend=args.repair_backend,
                active_sh_degree=base_sh_deg,
                max_repair_views=int(args.max_repair_views),
                retrain_iters=int(args.retrain_iters),
                repair_loss_weight=float(args.repair_loss_weight),
                rasterize_mode=raster_mode,
                max_gaussians=max(int(args.max_gaussians), base_model.num_gaussians + 10_000),
                vram_limit_mb=float(args.vram_limit_mb),
                out_grid_path=out_dir / "tier2_repair_grid.jpg",
                device=args.device,
                seed=int(args.seed),
            )
            tier2_elapsed_s = float(t2_res.elapsed_s)
            peak_vram_mb = max(peak_vram_mb, float(t2_res.peak_vram_mb))
            tier2_metrics = _eval_arm(
                "tier2_finetune",
                t2_res.model,
                dataset,
                probes,
                sh_degree=base_sh_deg,
                min_views=int(args.min_views),
                rasterize_mode=raster_mode,
                device=args.device,
                eval_comp_path=out_dir / "eval_comparison.jpg",
                probe_grid_path=out_dir / "offpath_probes.jpg",
            )
            tier2_metrics["repair_meta"] = {
                "backend_used": t2_res.backend_used,
                "views_repaired": t2_res.views_repaired,
                "seeded_hole_gaussians": t2_res.seeded_hole_gaussians,
                "retrain_iters": t2_res.retrain_iters,
                "mean_hole_before": t2_res.mean_hole_before,
                "mean_hole_after": t2_res.mean_hole_after,
                "mean_alpha_before": t2_res.mean_alpha_before,
                "mean_alpha_after": t2_res.mean_alpha_after,
                "stage_a_vram_mb": t2_res.stage_a_vram_mb,
                "stage_b_vram_mb": t2_res.stage_b_vram_mb,
                "stage_c_vram_mb": t2_res.stage_c_vram_mb,
                "peak_vram_mb": t2_res.peak_vram_mb,
                "elapsed_s": t2_res.elapsed_s,
                "grid_path": t2_res.grid_path,
            }
            keep_repair, guard_reason = evaluate_non_degrading_guard(base_metrics, tier2_metrics)
            if keep_repair:
                decision = "accepted_repair"
                final_model = t2_res.model
                final_metrics = tier2_metrics
                used_base_copy = False
                print(f"[M5 v2] ACCEPTED repair ({guard_reason}).", flush=True)
            else:
                decision = "kept_base"
                del t2_res
                release_cuda_cache()
                final_model = _restore_model_from_cpu(base_cpu_state, sh_degree=base_sh_deg, device=args.device)
                final_metrics = base_metrics
                used_base_copy = True
                print(f"[M5 v2] REVERTED to base model ({guard_reason}).", flush=True)

        t_exp = time.perf_counter()
        if used_base_copy:
            ply_meta, splat_meta, path_meta = _copy_or_export_base_artifacts(
                base_dir, final_model, pm, out_dir, float(args.min_opacity)
            )
        else:
            ply_meta = export_ply(final_model, out_dir / "splat.ply", min_opacity=float(args.min_opacity))
            save_pose_state(out_dir, pose_state, dataset.cameras)
            splat_meta = export_splat(final_model, out_dir / "scene.splat", min_opacity=float(args.min_opacity))
            path_meta = export_path_json(pm, out_dir / "path.json")
        export_scene_bundle_artifacts(out_dir, pm, engine="d2m_v1", manifest_path=Path(args.manifest).resolve())
        export_s = round(time.perf_counter() - t_exp, 3)
        export_size_mb = round((int(ply_meta["size_bytes"]) + int(splat_meta["size_bytes"])) / (1024 ** 2), 3)

        deltas: dict[str, Any] = {}
        if tier2_metrics is not None:
            deltas["tier2_vs_m4_base"] = {
                "d_onpath_psnr_db": round(tier2_metrics["onpath_psnr_db"] - base_metrics["onpath_psnr_db"], 4),
                "d_onpath_ssim": round(tier2_metrics["onpath_ssim"] - base_metrics["onpath_ssim"], 5),
                "d_hole_fraction": round(
                    tier2_metrics["blindspots"]["mean_hole_fraction"] - base_hole,
                    5,
                ),
            }

        (out_dir / "offpath_metrics.json").write_text(
            json.dumps(final_metrics, indent=2, allow_nan=False), encoding="utf-8"
        )
        ab_report = {
            "schema_version": "2.0",
            "run_id": out_dir.name,
            "dataset": dataset_name,
            "camera_mode": cam_mode,
            "rasterize_mode": raster_mode,
            "fine_tune_only": True,
            "hole_trigger": hole_trigger,
            "decision": decision,
            "guard_reason": guard_reason,
            "pose_refinement": summarize_pose_state(pose_state),
            "m4_base": base_metrics,
            "tier1": None,
            "tier1_tier2": tier2_metrics,
            "deltas": deltas,
            "exports": {
                "ply": ply_meta,
                "splat": splat_meta,
                "path_json": path_meta["frame_count"],
                "export_s": export_s,
            },
        }
        ab_path = out_dir / "m5_ab_report.json"
        ab_path.write_text(json.dumps(ab_report, indent=2, allow_nan=False), encoding="utf-8")

        elapsed_total = round(time.perf_counter() - t_total0, 3)
        bench = BenchmarkRecord(
            run_id=out_dir.name,
            dataset=dataset_name,
            frame_count=len(pm.poses),
            slice_start_s=m1.slice_start_s,
            slice_end_s=m1.slice_end_s,
            stage_times=StageTimes(
                depth_s=float(dm.depth_s) if dm is not None else 0.0,
                pose_s=float(pm.stats.elapsed_s),
                opt_s=0.0,
                blindspots_s=elapsed_total,
                export_s=export_s,
                total_s=elapsed_total,
            ),
            quality=QualityMetrics(
                psnr_onpath_db=final_metrics["onpath_psnr_db"],
                ssim_onpath=final_metrics["onpath_ssim"],
                psnr_offpath_1_4m_db=final_metrics["psnr_offpath_1_4m_db"],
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
            notes=f"M5 v2 fine-tune-only ({cam_mode}): decision={decision} ({guard_reason})",
        )
        bench_path = save_benchmark(bench, out_dir / "m5_benchmark.json")
        print(
            f"[M5 v2] Done in {elapsed_total:.2f}s | decision={decision} | "
            f"PSNR={final_metrics['onpath_psnr_db']:.2f} dB | "
            f"hole={final_metrics['blindspots']['mean_hole_fraction']*100:.2f}% | "
            f"peak_vram={peak_vram_mb:.1f} MB | {ab_path}, {bench_path}",
            flush=True,
        )
        return 0

    # --- Legacy Full-Retrain Path (fisheye / explicit --no-fine-tune-only) ---
    base_metrics_leg: dict[str, Any] | None = None
    if base_ply is not None and base_ply.exists():
        print(f"[M5] Arm A (m4_base): auditing {base_ply} ...", flush=True)
        base_model = load_ply_to_gaussian_model(base_ply, device=args.device)
        base_metrics_leg = _eval_arm(
            "m4_base",
            base_model,
            dataset,
            probes,
            sh_degree=base_model.sh_degree,
            min_views=int(args.min_views),
            rasterize_mode=raster_mode,
            device=args.device,
            probe_grid_path=out_dir / "base_offpath_probes.jpg",
        )
        del base_model
        release_cuda_cache()

    print(
        f"[M5] Arm B (tier1): iters={args.iters} max_gs={args.max_gaussians} "
        f"min_views={args.min_views} lambda_d={args.lambda_depth} "
        f"lambda_n={args.lambda_normal} lambda_a={args.lambda_aniso}",
        flush=True,
    )
    cfg = TrainConfig(
        total_iters=int(args.iters),
        stage1_iters=int(args.stage1_iters),
        sh_degree=int(args.sh_degree),
        max_gaussians=int(args.max_gaussians),
        reset_every=int(args.reset_every),
        lambda_depth=float(args.lambda_depth),
        lambda_normal=float(args.lambda_normal),
        lambda_aniso=float(args.lambda_aniso),
        visdom_min_views=int(args.min_views),
        rasterize_mode=raster_mode,
        vram_limit_mb=float(args.vram_limit_mb),
        seed=int(args.seed),
    )
    t_b0 = time.perf_counter()
    train_res = TemporalFisheyeGSTrainer(cfg, device=args.device).train(dataset)
    model = train_res.model
    tier1_metrics = _eval_arm(
        "tier1",
        model,
        dataset,
        probes,
        sh_degree=int(args.sh_degree),
        min_views=int(args.min_views),
        rasterize_mode=raster_mode,
        device=args.device,
        eval_comp_path=None if args.repair_blindspots else (out_dir / "eval_comparison.jpg"),
        probe_grid_path=None if args.repair_blindspots else (out_dir / "offpath_probes.jpg"),
    )
    tier1_metrics["train_time_s"] = train_res.train_time_s
    tier1_metrics["peak_vram_mb"] = train_res.peak_vram_mb
    tier1_metrics["opacity_resets_fired"] = train_res.opacity_resets_fired
    tier1_metrics["visdom_pruned_count"] = train_res.visdom_pruned_count
    tier1_elapsed_s = round(time.perf_counter() - t_b0, 3)

    tier2_metrics_leg: dict[str, Any] | None = None
    tier2_elapsed_leg = 0.0
    final_metrics_leg = tier1_metrics
    peak_vram_leg = max(
        float(train_res.peak_vram_mb),
        float(dm.peak_vram_mb) if dm is not None else 0.0,
        float(pm.stats.peak_vram_mb),
    )

    if args.repair_blindspots:
        print(
            f"[M5] Arm C (tier1_tier2): backend={args.repair_backend} "
            f"max_repair_views={args.max_repair_views} retrain_iters={args.retrain_iters}",
            flush=True,
        )
        t2_res = run_decoupled_tier2_repair(
            model,
            dataset,
            probes,
            backend=args.repair_backend,
            active_sh_degree=int(args.sh_degree),
            max_repair_views=int(args.max_repair_views),
            retrain_iters=int(args.retrain_iters),
            repair_loss_weight=float(args.repair_loss_weight),
            rasterize_mode=raster_mode,
            max_gaussians=int(args.max_gaussians) + 10_000,
            vram_limit_mb=float(args.vram_limit_mb),
            out_grid_path=out_dir / "tier2_repair_grid.jpg",
            device=args.device,
            seed=int(args.seed),
        )
        model = t2_res.model
        tier2_elapsed_leg = float(t2_res.elapsed_s)
        peak_vram_leg = max(peak_vram_leg, float(t2_res.peak_vram_mb))
        tier2_metrics_leg = _eval_arm(
            "tier1_tier2",
            model,
            dataset,
            probes,
            sh_degree=int(args.sh_degree),
            min_views=int(args.min_views),
            rasterize_mode=raster_mode,
            device=args.device,
            eval_comp_path=out_dir / "eval_comparison.jpg",
            probe_grid_path=out_dir / "offpath_probes.jpg",
        )
        tier2_metrics_leg["repair_meta"] = {
            "backend_used": t2_res.backend_used,
            "views_repaired": t2_res.views_repaired,
            "seeded_hole_gaussians": t2_res.seeded_hole_gaussians,
            "retrain_iters": t2_res.retrain_iters,
            "mean_hole_before": t2_res.mean_hole_before,
            "mean_hole_after": t2_res.mean_hole_after,
            "mean_alpha_before": t2_res.mean_alpha_before,
            "mean_alpha_after": t2_res.mean_alpha_after,
            "stage_a_vram_mb": t2_res.stage_a_vram_mb,
            "stage_b_vram_mb": t2_res.stage_b_vram_mb,
            "stage_c_vram_mb": t2_res.stage_c_vram_mb,
            "peak_vram_mb": t2_res.peak_vram_mb,
            "elapsed_s": t2_res.elapsed_s,
            "grid_path": t2_res.grid_path,
        }
        final_metrics_leg = tier2_metrics_leg

    t_exp = time.perf_counter()
    ply_meta = export_ply(model, out_dir / "splat.ply", min_opacity=float(args.min_opacity))
    save_pose_state(out_dir, pose_state, dataset.cameras)
    splat_meta = export_splat(model, out_dir / "scene.splat", min_opacity=float(args.min_opacity))
    path_meta = export_path_json(pm, out_dir / "path.json")
    export_scene_bundle_artifacts(out_dir, pm, engine="d2m_v1", manifest_path=Path(args.manifest).resolve())
    export_s = round(time.perf_counter() - t_exp, 3)
    export_size_mb = round((int(ply_meta["size_bytes"]) + int(splat_meta["size_bytes"])) / (1024 ** 2), 3)

    deltas_leg: dict[str, Any] = {}
    if base_metrics_leg is not None:
        deltas_leg["tier1_vs_m4_base"] = {
            "d_onpath_psnr_db": round(tier1_metrics["onpath_psnr_db"] - base_metrics_leg["onpath_psnr_db"], 4),
            "d_onpath_ssim": round(tier1_metrics["onpath_ssim"] - base_metrics_leg["onpath_ssim"], 5),
            "d_hole_fraction": round(
                tier1_metrics["blindspots"]["mean_hole_fraction"] - base_metrics_leg["blindspots"]["mean_hole_fraction"],
                5,
            ),
            "d_low_vis_floaters": int(
                tier1_metrics["visdom_audit"]["pruned_low_vis"] - base_metrics_leg["visdom_audit"]["pruned_low_vis"]
            ),
        }
    if tier2_metrics_leg is not None:
        deltas_leg["tier1_tier2_vs_tier1"] = {
            "d_onpath_psnr_db": round(tier2_metrics_leg["onpath_psnr_db"] - tier1_metrics["onpath_psnr_db"], 4),
            "d_onpath_ssim": round(tier2_metrics_leg["onpath_ssim"] - tier1_metrics["onpath_ssim"], 5),
            "d_hole_fraction": round(
                tier2_metrics_leg["blindspots"]["mean_hole_fraction"]
                - tier1_metrics["blindspots"]["mean_hole_fraction"],
                5,
            ),
        }
        if base_metrics_leg is not None:
            deltas_leg["tier1_tier2_vs_m4_base"] = {
                "d_onpath_psnr_db": round(
                    tier2_metrics_leg["onpath_psnr_db"] - base_metrics_leg["onpath_psnr_db"], 4
                ),
                "d_onpath_ssim": round(tier2_metrics_leg["onpath_ssim"] - base_metrics_leg["onpath_ssim"], 5),
                "d_hole_fraction": round(
                    tier2_metrics_leg["blindspots"]["mean_hole_fraction"]
                    - base_metrics_leg["blindspots"]["mean_hole_fraction"],
                    5,
                ),
            }

    (out_dir / "offpath_metrics.json").write_text(
        json.dumps(final_metrics_leg, indent=2, allow_nan=False), encoding="utf-8"
    )
    ab_report_leg = {
        "schema_version": "2.0",
        "run_id": out_dir.name,
        "dataset": dataset_name,
        "camera_mode": cam_mode,
        "rasterize_mode": raster_mode,
        "fine_tune_only": False,
        "decision": "accepted_repair" if tier2_metrics_leg else "retrained_tier1",
        "pose_refinement": summarize_pose_state(pose_state),
        "tier1_config": {
            "iters": int(args.iters),
            "max_gaussians": int(args.max_gaussians),
            "min_views": int(args.min_views),
            "lambda_depth": float(args.lambda_depth),
            "lambda_normal": float(args.lambda_normal),
            "lambda_aniso": float(args.lambda_aniso),
        },
        "m4_base": base_metrics_leg,
        "tier1": tier1_metrics,
        "tier1_tier2": tier2_metrics_leg,
        "deltas": deltas_leg,
        "exports": {"ply": ply_meta, "splat": splat_meta, "path_json": path_meta["frame_count"], "export_s": export_s},
    }
    ab_path = out_dir / "m5_ab_report.json"
    ab_path.write_text(json.dumps(ab_report_leg, indent=2, allow_nan=False), encoding="utf-8")

    blindspots_s = round(tier2_elapsed_leg + max(0.0, tier1_elapsed_s - float(train_res.train_time_s)), 3)
    depth_s = float(dm.depth_s) if dm is not None else 0.0
    pose_s = float(pm.stats.elapsed_s)
    opt_s = float(train_res.train_time_s)
    total_s = round(depth_s + pose_s + opt_s + blindspots_s + export_s, 3)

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
            blindspots_s=blindspots_s,
            export_s=export_s,
            total_s=total_s,
        ),
        quality=QualityMetrics(
            psnr_onpath_db=final_metrics_leg["onpath_psnr_db"],
            ssim_onpath=final_metrics_leg["onpath_ssim"],
            psnr_offpath_1_4m_db=final_metrics_leg["psnr_offpath_1_4m_db"],
        ),
        trajectory=TrajectoryMetrics(
            path_closure_horiz_m=pm.stats.path_closure_horiz_m,
            path_closure_vert_m=pm.stats.path_closure_vert_m,
            rot_consistency_deg=pm.stats.rot_consistency_deg,
            reproj_error_px=pm.stats.mean_reproj_px,
        ),
        gaussian_count=int(ply_meta["num_gaussians"]),
        export_size_mb=export_size_mb,
        peak_vram_mb=round(peak_vram_leg, 2),
        notes=(
            f"M5 Tier1+{'Tier2('+tier2_metrics_leg['repair_meta']['backend_used']+')' if tier2_metrics_leg else 'noTier2'}: "
            f"visdom_pruned={train_res.visdom_pruned_count}, iters={args.iters}"
        ),
    )
    bench_path = save_benchmark(bench, out_dir / "m5_benchmark.json")
    print(f"  Peak VRAM           : {peak_vram_leg:.2f} MB | Export: {ply_meta['num_gaussians']} GS ({export_size_mb:.2f} MB)", flush=True)
    print(f"  Outputs             : {ab_path}, {bench_path}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="d2m-blindspots",
        description="DroneToMap M5/M10 two-tier blindspot detection, VisDom pruning & non-degrading repair CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Audit an existing splat.ply for VisDom floaters and off-path blindspots")
    p_scan.add_argument("manifest")
    p_scan.add_argument("--depth", default=None, help="Optional M2 depth_manifest.json")
    p_scan.add_argument("--poses", required=True)
    p_scan.add_argument("--ply", required=True)
    p_scan.add_argument("--out", required=True)
    p_scan.add_argument("--rasterize-mode", choices=["antialiased", "classic"], default=None, help="Rendering mode of the audited model (default: the mode recorded by its training run, else antialiased)")
    p_scan.add_argument("--refined-poses", action=argparse.BooleanOptionalAction, default=True, help="Use pose_refinement.npz found next to --ply (default: True)")
    p_scan.add_argument("--camera-mode", choices=["single_lens", "cubemap", "fisheye"], default="single_lens")
    p_scan.add_argument("--drone-mask-path", default=None)
    p_scan.add_argument("--work-res", type=int, default=None)
    p_scan.add_argument("--max-probes", type=int, default=24)
    p_scan.add_argument("--min-views", type=int, default=2)
    p_scan.add_argument("--device", default="cuda:0")
    p_scan.set_defaults(func=cmd_scan)

    p_ref = sub.add_parser("refine", help="Non-degrading fine-tune repair (single_lens) or legacy Tier-1/2 retrain")
    p_ref.add_argument("manifest")
    p_ref.add_argument("--depth", default=None, help="Optional M2 depth_manifest.json (not needed for single_lens)")
    p_ref.add_argument("--poses", required=True)
    p_ref.add_argument("--out", required=True)
    p_ref.add_argument("--base-run", default=None, help="M4 run directory containing splat.ply")
    p_ref.add_argument("--rasterize-mode", choices=["antialiased", "classic"], default=None, help="Rendering mode of the audited model (default: the mode recorded by its training run, else antialiased)")
    p_ref.add_argument("--refined-poses", action=argparse.BooleanOptionalAction, default=True, help="Use pose_refinement.npz found in --base-run (default: True)")
    p_ref.add_argument("--camera-mode", choices=["single_lens", "cubemap", "fisheye"], default="single_lens")
    p_ref.add_argument("--drone-mask-path", default=None)
    p_ref.add_argument("--max-train-kfs", type=int, default=None)
    p_ref.add_argument("--hole-trigger", type=float, default=0.015, help="Fast-skip repair when mean_hole_fraction < trigger (default: 0.015)")
    p_ref.add_argument(
        "--fine-tune-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Never retrain from scratch (default: True when --base-run is given and camera_mode != fisheye)",
    )
    p_ref.add_argument("--iters", type=int, default=9000)
    p_ref.add_argument("--stage1-iters", type=int, default=1000)
    p_ref.add_argument("--work-res", type=int, default=None)
    p_ref.add_argument("--max-gaussians", type=int, default=450_000)
    p_ref.add_argument("--sh-degree", type=int, default=3)
    p_ref.add_argument("--reset-every", type=int, default=2500)
    p_ref.add_argument("--min-views", type=int, default=2)
    p_ref.add_argument("--lambda-depth", type=float, default=0.015)
    p_ref.add_argument("--lambda-normal", type=float, default=0.008)
    p_ref.add_argument("--lambda-aniso", type=float, default=0.002)
    p_ref.add_argument("--max-probes", type=int, default=24)
    p_ref.add_argument("--repair-blindspots", action="store_true")
    p_ref.add_argument("--repair-backend", default="auto", choices=["auto", "telea_depth", "difix"])
    p_ref.add_argument("--retrain-iters", type=int, default=400)
    p_ref.add_argument("--max-repair-views", type=int, default=6)
    p_ref.add_argument("--repair-loss-weight", type=float, default=0.12)
    p_ref.add_argument("--min-opacity", type=float, default=0.02)
    p_ref.add_argument("--vram-limit-mb", type=float, default=7200.0)
    p_ref.add_argument("--device", default="cuda:0")
    p_ref.add_argument("--seed", type=int, default=42)
    p_ref.set_defaults(func=cmd_refine)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
