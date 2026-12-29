"""Held-out dual-fisheye evaluator and best/median/worst comparison grid (M4.P4.1)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np
import torch

from d2m.gs.dataset import StreamingFisheyeDataset
from d2m.gs.init_points import GaussianModel
from d2m.gs.rasterizer import psnr_metric, render_fisheye, ssim_score


@dataclass
class EvalViewResult:
    kf_pos: int
    frame_idx: int
    lens_id: int
    psnr_db: float
    ssim: float
    psnr_exp_matched_db: float | None = None
    ssim_exp_matched: float | None = None


@dataclass
class EvalSummary:
    num_views: int
    mean_psnr_db: float
    mean_ssim: float
    min_psnr_db: float
    max_psnr_db: float
    per_view: list[EvalViewResult]
    comparison_image_path: str | None = None
    mean_psnr_exp_matched_db: float | None = None
    mean_ssim_exp_matched: float | None = None


def _fit_channel_affine(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """Fit per-channel closed-form 1D affine exposure match ``a * pred + b ~= gt`` on valid pixels."""
    use_mask = mask is not None and int(mask.sum().item()) >= 16
    p_flat = pred[mask].float() if use_mask else pred.reshape(-1, 3).float()
    g_flat = gt[mask].float() if use_mask else gt.reshape(-1, 3).float()
    p_mean = p_flat.mean(dim=0)
    g_mean = g_flat.mean(dim=0)
    dp = p_flat - p_mean
    dg = g_flat - g_mean
    var_p = (dp * dp).mean(dim=0)
    cov_pg = (dp * dg).mean(dim=0)
    a = torch.clamp(cov_pg / (var_p + 1e-6), min=0.5, max=2.0)
    b = torch.clamp(g_mean - a * p_mean, min=-0.35, max=0.35)
    return (pred.float() * a + b).clamp(0.0, 1.0)


def _to_u8_rgb(img: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(img, torch.Tensor):
        arr = img.detach().cpu().float().clamp(0.0, 1.0).numpy()
        return np.round(arr * 255.0).astype(np.uint8)
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.round(np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
    return arr


def build_eval_comparison_grid(
    panels: list[tuple[str, np.ndarray, np.ndarray]],
    out_path: Path | str,
    *,
    header_h: int = 28,
    jpeg_quality: int = 92,
    left_tag: str = "REAL",
    right_tag: str = "RENDERED",
) -> Path:
    """Stack ``(label, gt_rgb_u8, pred_rgb_u8)`` side-by-side rows into a comparison JPEG."""
    if not panels:
        raise ValueError("Cannot build eval comparison grid from empty panels list.")

    rows: list[np.ndarray] = []
    target_h = int(panels[0][1].shape[0])
    target_w = int(panels[0][1].shape[1])

    for label, gt_raw, pred_raw in panels:
        gt = _to_u8_rgb(gt_raw)
        pred = _to_u8_rgb(pred_raw)
        if gt.shape[:2] != (target_h, target_w):
            gt = cv2.resize(gt, (target_w, target_h), interpolation=cv2.INTER_AREA)
        if pred.shape[:2] != (target_h, target_w):
            pred = cv2.resize(pred, (target_w, target_h), interpolation=cv2.INTER_AREA)

        pair = np.concatenate([gt, pred], axis=1)
        header = np.full((header_h, target_w * 2, 3), 24, dtype=np.uint8)
        cv2.putText(
            header,
            f"{label}  |  {left_tag}",
            (10, header_h - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            header,
            right_tag,
            (target_w + 10, header_h - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (120, 230, 140),
            1,
            cv2.LINE_AA,
        )
        rows.append(np.concatenate([header, pair], axis=0))

    grid_rgb = np.concatenate(rows, axis=0)
    grid_bgr = cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out), grid_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise IOError(f"Failed to write comparison grid JPEG to {out}")
    return out


def evaluate_heldout(
    model: GaussianModel,
    dataset: Any,
    *,
    out_comparison_path: Path | str | None = None,
    active_sh_degree: int | None = None,
    with_ut: bool = False,
    rasterize_mode: str = "classic",
    skybox: Any | None = None,
    device: str | torch.device = "cuda:0",
) -> EvalSummary:
    """Evaluate all held-out views strictly inside the active fisheye circle mask."""
    eval_views = list(dataset.eval_views)
    if not eval_views:
        raise ValueError("Dataset contains zero held-out eval views.")

    dev = torch.device(device)
    sh_deg = model.sh_degree if active_sh_degree is None else min(int(active_sh_degree), model.sh_degree)

    results: list[EvalViewResult] = []
    # Keep tiny CPU snapshots only if we need to write the best/median/worst grid.
    rendered_pairs: list[tuple[np.ndarray, np.ndarray]] = []

    with torch.no_grad():
        means = model.means.to(dev)
        quats = model.activated_quats().to(dev)
        scales = model.activated_scales().to(dev)
        opacities = model.activated_opacities().to(dev)
        colors = model.colors_sh(active_sh_degree=sh_deg).to(dev)

        is_streaming = isinstance(dataset, StreamingFisheyeDataset)
        for kf_pos, lens_id in eval_views:
            sample = (
                dataset.get_view(kf_pos, lens_id, device=dev, need_depth=False)
                if is_streaming
                else dataset.get_view(kf_pos, lens_id, device=dev)
            )
            h, w = int(sample.rgb.shape[0]), int(sample.rgb.shape[1])
            cam_model = str(getattr(sample, "camera_model", "fisheye"))
            pred_rgb, pred_alpha, _depth, _meta = render_fisheye(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmat=sample.viewmat,
                K=sample.K,
                width=w,
                height=h,
                sh_degree=sh_deg,
                radial_coeffs=sample.radial,
                with_ut=with_ut if cam_model == "fisheye" else False,
                camera_model=cam_model,
                render_mode="RGB",
                rasterize_mode=rasterize_mode,
            )
            if skybox is not None:
                sky_rgb = skybox.sample_view(
                    sample.viewmat,
                    sample.K,
                    w,
                    h,
                    camera_model=cam_model,
                    radial_coeffs=sample.radial,
                )
                pred_rgb = pred_rgb + (1.0 - pred_alpha).unsqueeze(-1) * sky_rgb
            pred_clamped = pred_rgb.clamp(0.0, 1.0)
            gt_clamped = sample.rgb.clamp(0.0, 1.0)
            psnr_v = psnr_metric(pred_clamped, sample.rgb, mask=sample.mask)
            ssim_v = float(ssim_score(pred_clamped, gt_clamped, mask=sample.mask).item())
            pred_matched = _fit_channel_affine(pred_clamped, gt_clamped, sample.mask)
            psnr_m = psnr_metric(pred_matched, gt_clamped, mask=sample.mask)
            ssim_m = float(ssim_score(pred_matched, gt_clamped, mask=sample.mask).item())
            results.append(
                EvalViewResult(
                    kf_pos=int(kf_pos),
                    frame_idx=int(sample.frame_idx),
                    lens_id=int(lens_id),
                    psnr_db=round(psnr_v, 4),
                    ssim=round(ssim_v, 5),
                    psnr_exp_matched_db=round(psnr_m, 4),
                    ssim_exp_matched=round(ssim_m, 5),
                )
            )
            if out_comparison_path is not None:
                rendered_pairs.append((_to_u8_rgb(sample.rgb), _to_u8_rgb(pred_clamped)))

    psnrs = [r.psnr_db for r in results]
    ssims = [r.ssim for r in results]
    psnrs_m = [r.psnr_exp_matched_db for r in results if r.psnr_exp_matched_db is not None]
    ssims_m = [r.ssim_exp_matched for r in results if r.ssim_exp_matched is not None]
    mean_psnr_db = float(sum(psnrs) / len(psnrs))
    mean_ssim = float(sum(ssims) / len(ssims))
    mean_psnr_m = float(sum(psnrs_m) / len(psnrs_m)) if psnrs_m else None
    mean_ssim_m = float(sum(ssims_m) / len(ssims_m)) if ssims_m else None
    show_exp_tag = mean_psnr_m is not None and (mean_psnr_m - mean_psnr_db) > 0.3
    comp_path_str: str | None = None

    if out_comparison_path is not None:
        order = sorted(range(len(results)), key=lambda idx: results[idx].psnr_db)
        worst_idx = order[0]
        med_idx = order[len(order) // 2]
        best_idx = order[-1]

        chosen: list[tuple[str, int]] = []
        seen: set[int] = set()
        for tag, idx in (("BEST", best_idx), ("MEDIAN", med_idx), ("WORST", worst_idx)):
            if idx not in seen:
                seen.add(idx)
                chosen.append((tag, idx))

        ds_cam_model = str(getattr(dataset, "camera_model", "fisheye"))
        custom_names = getattr(dataset, "view_names", None)
        face_names = ("h0", "h90", "h180", "h270", "up", "down")
        panels: list[tuple[str, np.ndarray, np.ndarray]] = []
        for tag, idx in chosen:
            r = results[idx]
            if custom_names is not None and 0 <= r.lens_id < len(custom_names):
                lens_name = str(custom_names[r.lens_id])
            elif ds_cam_model == "pinhole":
                lens_name = face_names[r.lens_id] if 0 <= r.lens_id < len(face_names) else f"f{r.lens_id}"
            else:
                lens_name = "front" if r.lens_id == 0 else "rear"
            exp_txt = (
                f" expPSNR={r.psnr_exp_matched_db:.2f}dB"
                if (show_exp_tag and r.psnr_exp_matched_db is not None)
                else ""
            )
            label = f"{tag} kf={r.frame_idx} ({lens_name}) PSNR={r.psnr_db:.2f}dB{exp_txt} SSIM={r.ssim:.3f}"
            gt_u8, pred_u8 = rendered_pairs[idx]
            panels.append((label, gt_u8, pred_u8))

        written = build_eval_comparison_grid(panels, out_comparison_path)
        comp_path_str = str(written)

    return EvalSummary(
        num_views=len(results),
        mean_psnr_db=round(mean_psnr_db, 4),
        mean_ssim=round(mean_ssim, 5),
        min_psnr_db=round(float(min(psnrs)), 4),
        max_psnr_db=round(float(max(psnrs)), 4),
        per_view=results,
        comparison_image_path=comp_path_str,
        mean_psnr_exp_matched_db=round(mean_psnr_m, 4) if mean_psnr_m is not None else None,
        mean_ssim_exp_matched=round(mean_ssim_m, 5) if mean_ssim_m is not None else None,
    )
