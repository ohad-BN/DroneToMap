"""Automated 100-frame fly-through A/B benchmark & foveated comparison grid (M6.P4)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np
import torch

from d2m.bench.schema import (
    BenchmarkRecord,
    RenderMetrics,
    load_benchmark,
    save_benchmark,
)
from d2m.foveated.camera import CameraMode, TrajectoryPlayer, build_foveal_blend_mask
from d2m.foveated.renderer import FoveatedConfig, FoveatedMode, FoveatedRenderer
from d2m.foveated.scene import GPUSceneBuffer
from d2m.gs.rasterizer import psnr_metric
from d2m.vram import VRAMTracker


def _to_u8_rgb(rgb_t: torch.Tensor) -> np.ndarray:
    arr = rgb_t.detach().cpu().float().clamp(0.0, 1.0).numpy()
    return np.round(arr * 255.0).astype(np.uint8)


def _save_ab_grid(
    panels_full: list[tuple[str, np.ndarray]],
    panels_zoom: list[tuple[str, np.ndarray]],
    out_path: Path,
    *,
    panel_w: int = 640,
    panel_h: int = 360,
    header_h: int = 28,
) -> Path:
    def _build_row(items: list[tuple[str, np.ndarray]], color: tuple[int, int, int]) -> np.ndarray:
        imgs = [cv2.resize(img, (panel_w, panel_h), interpolation=cv2.INTER_AREA) for _, img in items]
        strip = np.concatenate(imgs, axis=1)
        header = np.full((header_h, panel_w * len(items), 3), 24, dtype=np.uint8)
        for idx, (label, _) in enumerate(items):
            cv2.putText(
                header,
                label,
                (idx * panel_w + 10, header_h - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                1,
                cv2.LINE_AA,
            )
        return np.concatenate([header, strip], axis=0)

    top_row = _build_row(panels_full, (240, 240, 240))
    bot_row = _build_row(panels_zoom, (48, 194, 242))  # RGB safety yellow
    grid_rgb = np.concatenate([top_row, bot_row], axis=0)
    grid_bgr = cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), grid_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise IOError(f"Failed to write foveated A/B comparison grid to {out_path}")
    return out_path


def _find_base_benchmark(scene_path: Path, explicit: Path | str | None) -> Path | None:
    if explicit is not None:
        p = Path(explicit).resolve()
        return p if p.exists() else None
    for name in ("m5_benchmark.json", "train_benchmark.json"):
        cand = scene_path.parent / name
        if cand.exists():
            return cand
    return None


def run_flythrough_benchmark(
    scene_path: Path | str,
    path_json: Path | str,
    out_dir: Path | str,
    *,
    resolutions: tuple[tuple[int, int], ...] = ((1280, 720), (1920, 1080)),
    num_frames: int = 100,
    camera_mode: CameraMode = "fpv",
    fov_deg: float = 70.0,
    device: str = "cuda:0",
    base_benchmark_json: Path | str | None = None,
) -> dict[str, Any]:
    """Run automated fly-through timing & foveal/peripheral PSNR A/B benchmark."""
    s_path = Path(scene_path).resolve()
    p_path = Path(path_json).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device)
    dev_idx = dev.index if (dev.type == "cuda" and dev.index is not None) else 0
    player = TrajectoryPlayer.from_path_json(p_path)
    n_f = max(5, int(num_frames))
    ts = np.linspace(player.t_start, player.t_end, n_f)
    poses = [player.pose_at(float(t), mode=camera_mode) for t in ts]

    results_by_res: dict[str, dict[str, Any]] = {}
    modes: tuple[FoveatedMode, ...] = ("off", "balanced", "aggressive")

    with VRAMTracker(limit_mb=3500.0, device=dev_idx, enforce=(dev.type == "cuda"), label="m6_flythrough_bench") as tr:
        scene = (
            GPUSceneBuffer.from_splat(s_path, device=dev)
            if s_path.suffix.lower() == ".splat"
            else GPUSceneBuffer.from_ply(s_path, device=dev)
        )
        skybox_obj = None
        sb_cand = s_path.parent / "skybox.npz"
        if sb_cand.is_file():
            from d2m.gs.skybox import DirectionalSkybox

            skybox_obj = DirectionalSkybox.from_npz(sb_cand, device=dev)
        renderer = FoveatedRenderer(scene, mode="off", skybox=skybox_obj)
        n_gs = scene.num_gaussians

        try:
            for (w, h) in resolutions:
                res_key = f"{w}x{h}"
                res_stats: dict[str, Any] = {}
                # 1. Timed fly-through passes (pure GPU event timing).
                for mode in modes:
                    renderer.set_mode(mode)
                    # Warmup
                    for i in range(min(10, len(poses))):
                        renderer.render(poses[i].viewmat, w, h, fov_deg=fov_deg)
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)

                    times_ms: list[float] = []
                    for pose in poses:
                        _img, info = renderer.render(pose.viewmat, w, h, fov_deg=fov_deg, measure_gpu_ms=True)
                        times_ms.append(float(info["gpu_ms"] or 0.0))

                    arr = np.asarray(times_ms, dtype=np.float64)
                    med_ms = float(np.median(arr))
                    p95_ms = float(np.percentile(arr, 95))
                    p99_ms = float(np.percentile(arr, 99))
                    res_stats[mode] = {
                        "frame_time_ms_median": round(med_ms, 3),
                        "frame_time_ms_p95": round(p95_ms, 3),
                        "frame_time_ms_p99": round(p99_ms, 3),
                        "fps_median": round(1000.0 / max(med_ms, 1e-4), 2),
                        "fps_p1": round(1000.0 / max(p99_ms, 1e-4), 2),
                        "speedup_vs_off": 1.0,
                        "foveal_psnr_db": None,
                        "periph_psnr_db": None,
                    }

                off_med = float(res_stats["off"]["frame_time_ms_median"])
                for mode in ("balanced", "aggressive"):
                    m_med = max(float(res_stats[mode]["frame_time_ms_median"]), 1e-4)
                    res_stats[mode]["speedup_vs_off"] = round(off_med / m_med, 3)

                # 2. Quality check on 10 evenly spaced frames: foveal core & periphery PSNR vs OFF.
                q_idx = np.linspace(0, len(poses) - 1, min(10, len(poses)), dtype=int)
                for mode in ("balanced", "aggressive"):
                    cfg = FoveatedConfig.for_mode(mode)
                    blend, (x0, y0, wf, hf) = build_foveal_blend_mask(
                        h, w,
                        gaze_xy=(0.5, 0.5),
                        fovea_frac=cfg.fovea_frac,
                        feather_frac=cfg.feather_frac,
                        tile_align=16,
                        device=dev,
                    )
                    core_mask = blend[..., 0] >= 0.99
                    periph_mask = torch.ones((h, w), dtype=torch.bool, device=dev)
                    periph_mask[y0 : y0 + hf, x0 : x0 + wf] = False

                    fov_psnrs: list[float] = []
                    per_psnrs: list[float] = []
                    for i in q_idx:
                        renderer.set_mode("off")
                        ref_rgb, _ = renderer.render(poses[i].viewmat, w, h, fov_deg=fov_deg)
                        renderer.set_mode(mode)
                        cand_rgb, _ = renderer.render(poses[i].viewmat, w, h, fov_deg=fov_deg)
                        fov_psnrs.append(
                            psnr_metric(
                                cand_rgb[y0 : y0 + hf, x0 : x0 + wf],
                                ref_rgb[y0 : y0 + hf, x0 : x0 + wf],
                                mask=core_mask,
                            )
                        )
                        if bool(periph_mask.any()):
                            per_psnrs.append(psnr_metric(cand_rgb, ref_rgb, mask=periph_mask))

                    res_stats[mode]["foveal_psnr_db"] = round(float(np.mean(fov_psnrs)), 3)
                    res_stats[mode]["periph_psnr_db"] = round(float(np.mean(per_psnrs)), 3) if per_psnrs else None

                results_by_res[res_key] = res_stats

            # 3. Visual A/B comparison grid at highest resolution & mid-trajectory pose.
            w_hi, h_hi = max(resolutions, key=lambda pair: pair[0] * pair[1])
            mid_pose = poses[len(poses) // 2]
            hi_key = f"{w_hi}x{h_hi}"
            hi_stats = results_by_res[hi_key]

            panels_full: list[tuple[str, np.ndarray]] = []
            panels_zoom: list[tuple[str, np.ndarray]] = []
            zw = max(64, int(w_hi * 0.28))
            zh = max(64, int(h_hi * 0.28))
            zx0 = (w_hi - zw) // 2
            zy0 = (h_hi - zh) // 2

            for mode in modes:
                renderer.set_mode(mode)
                rgb_clean, _ = renderer.render(mid_pose.viewmat, w_hi, h_hi, fov_deg=fov_deg, show_debug_ring=False)
                rgb_vis = (
                    renderer.render(mid_pose.viewmat, w_hi, h_hi, fov_deg=fov_deg, show_debug_ring=True)[0]
                    if mode != "off"
                    else rgb_clean
                )
                ms = hi_stats[mode]
                fps = ms["fps_median"]
                sp = ms["speedup_vs_off"]
                fp = ms["foveal_psnr_db"]
                label = (
                    f"{mode.upper()} {w_hi}x{h_hi} | {fps:.0f} FPS ({ms['frame_time_ms_median']:.2f} ms)"
                    if mode == "off"
                    else f"{mode.upper()} | {fps:.0f} FPS ({sp:.2f}x) | fov={fp:.1f} dB"
                )
                panels_full.append((label, _to_u8_rgb(rgb_vis)))
                zoom_crop = _to_u8_rgb(rgb_clean[zy0 : zy0 + zh, zx0 : zx0 + zw])
                panels_zoom.append((f"{mode.upper()} FOVEAL CENTER ZOOM", zoom_crop))

            grid_path = _save_ab_grid(panels_full, panels_zoom, out / "foveated_ab_comparison.jpg")
        finally:
            scene.release()

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "scene_path": str(s_path),
        "path_json": str(p_path),
        "gaussian_count": n_gs,
        "camera_mode": camera_mode,
        "num_frames": len(poses),
        "fov_deg": float(fov_deg),
        "peak_vram_mb": round(float(tr.peak_allocated_mb), 2),
        "resolutions": results_by_res,
        "comparison_image_path": str(grid_path),
    }
    report_path = out / "m6_render_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    # Build canonical m6_benchmark.json inheriting prior stage metrics when available.
    hi_bal = results_by_res[hi_key]["balanced"]
    base_p = _find_base_benchmark(s_path, base_benchmark_json)
    if base_p is not None:
        base_rec = load_benchmark(base_p)
        bench = base_rec.model_copy(
            update={
                "run_id": out.name,
                "render": RenderMetrics(
                    fps_median=hi_bal["fps_median"],
                    fps_p1=hi_bal["fps_p1"],
                    frame_time_ms_median=hi_bal["frame_time_ms_median"],
                    foveated_enabled=True,
                    foveal_psnr_db=hi_bal["foveal_psnr_db"],
                ),
                "peak_vram_mb": max(float(base_rec.peak_vram_mb), round(float(tr.peak_allocated_mb), 2)),
                "notes": (
                    f"{base_rec.notes} | M6 foveated {hi_key} balanced: "
                    f"{hi_bal['fps_median']:.1f} FPS ({hi_bal['speedup_vs_off']:.2f}x), "
                    f"foveal={hi_bal['foveal_psnr_db']:.2f} dB, render_vram={tr.peak_allocated_mb:.1f} MB"
                ).strip(" |"),
            }
        )
    else:
        bench = BenchmarkRecord(
            run_id=out.name,
            dataset=s_path.parent.name,
            frame_count=player.frame_count,
            gaussian_count=n_gs,
            render=RenderMetrics(
                fps_median=hi_bal["fps_median"],
                fps_p1=hi_bal["fps_p1"],
                frame_time_ms_median=hi_bal["frame_time_ms_median"],
                foveated_enabled=True,
                foveal_psnr_db=hi_bal["foveal_psnr_db"],
            ),
            peak_vram_mb=round(float(tr.peak_allocated_mb), 2),
            notes=f"M6 foveated {hi_key} balanced: {hi_bal['fps_median']:.1f} FPS ({hi_bal['speedup_vs_off']:.2f}x)",
        )
    bench_path = save_benchmark(bench, out / "m6_benchmark.json")
    report["benchmark_json"] = str(bench_path)
    return report
