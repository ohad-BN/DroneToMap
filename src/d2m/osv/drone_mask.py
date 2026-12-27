"""Automatic per-lens static drone-body & bezel mask generator (M9.P2.1)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np

from d2m.osv.schema import load_manifest


def resize_mask(mask_bool: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a boolean validity mask using nearest-neighbor interpolation."""
    if mask_bool.shape == (height, width):
        return np.ascontiguousarray(mask_bool, dtype=bool)
    resized = cv2.resize(
        mask_bool.astype(np.uint8),
        (int(width), int(height)),
        interpolation=cv2.INTER_NEAREST,
    )
    return np.ascontiguousarray(resized > 0, dtype=bool)


def load_drone_masks(npz_path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(mask_top, mask_bot)`` boolean validity masks from ``drone_mask.npz``."""
    data = np.load(Path(npz_path))
    mask_top = np.ascontiguousarray(data["mask_top"].astype(bool))
    mask_bot = np.ascontiguousarray(data["mask_bot"].astype(bool))
    return mask_top, mask_bot


def _build_single_lens_mask(
    frames_rgb: list[np.ndarray],
    *,
    probe_res: int,
    rim_start_frac: float,
    bezel_frac: float,
    std_thresh: float | None,
    rel_std_frac: float,
    dilate_frac: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    arr = np.stack(frames_rgb, axis=0)  # [N, H, W, 3] float32 in [0, 255]
    std = arr.std(axis=0).mean(axis=-1)
    med = np.median(arr, axis=0)

    yy, xx = np.mgrid[0:probe_res, 0:probe_res].astype(np.float32)
    c = (probe_res - 1) * 0.5
    r = np.hypot(xx - c, yy - c) / (probe_res * 0.5)

    int_vals = std[r < 0.65]
    int_med = float(np.median(int_vals)) if int_vals.size > 0 else 40.0
    eff_thresh = (
        float(std_thresh)
        if std_thresh is not None
        else float(np.clip(rel_std_frac * int_med, 14.0, 28.0))
    )

    cand = (r > float(bezel_frac)) | ((r > float(rim_start_frac)) & (std < eff_thresh))
    k_sz = max(3, int(round(probe_res * float(dilate_frac))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    cand_u8 = cv2.morphologyEx((cand.astype(np.uint8) * 255), cv2.MORPH_CLOSE, kernel)
    cand_u8 = cv2.dilate(cand_u8, kernel, iterations=1)

    # Keep only connected components touching the outer rim (avoids interior sky holes).
    n_lab, labels = cv2.connectedComponents(cand_u8)
    rim_touch = r > 0.90
    bad_mask = np.zeros_like(cand, dtype=bool)
    for lab in range(1, n_lab):
        comp = labels == lab
        if np.any(comp & rim_touch):
            bad_mask |= comp

    valid_mask = ~bad_mask
    fallback_bezel_only = False
    if float(valid_mask.mean()) < 0.50:
        bad_mask = r > float(bezel_frac)
        valid_mask = ~bad_mask
        fallback_bezel_only = True

    in_circle = r <= float(bezel_frac)
    body_masked_frac = float((bad_mask & in_circle).sum() / max(int(in_circle.sum()), 1))
    stats = {
        "frames_sampled": len(frames_rgb),
        "interior_std_median": round(int_med, 2),
        "eff_std_thresh": round(eff_thresh, 2),
        "total_masked_frac": round(float(bad_mask.mean()), 4),
        "interior_body_masked_frac": round(body_masked_frac, 4),
        "fallback_bezel_only": fallback_bezel_only,
    }
    return np.ascontiguousarray(valid_mask, dtype=bool), np.stack([med, np.repeat(std[..., None], 3, axis=-1)], axis=0), stats


def _save_mask_overlay(
    med_rgb: np.ndarray,
    std_map: np.ndarray,
    sample_rgb: np.ndarray,
    valid_mask: np.ndarray,
    out_path: Path,
) -> Path:
    med_bgr = cv2.cvtColor(np.clip(med_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    std_u8 = np.clip(std_map * 4.0, 0, 255).astype(np.uint8)
    std_col = cv2.applyColorMap(std_u8, cv2.COLORMAP_INFERNO)

    ov = np.clip(sample_rgb, 0, 255).astype(np.uint8).copy()
    bad = ~valid_mask
    ov[bad] = (0.35 * ov[bad].astype(np.float32) + 0.65 * np.array([255.0, 40.0, 40.0])).astype(np.uint8)
    ov_bgr = cv2.cvtColor(ov, cv2.COLOR_RGB2BGR)

    panel = np.hstack([med_bgr, std_col, ov_bgr])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), panel)
    return out_path


def compute_static_drone_masks(
    manifest_json: Path | str,
    out_dir: Path | str | None = None,
    *,
    sample_count: int = 28,
    probe_res: int = 512,
    rim_start_frac: float = 0.72,
    bezel_frac: float = 0.97,
    std_thresh: float | None = None,
    rel_std_frac: float = 0.45,
    dilate_frac: float = 0.025,
    save_overlays: bool = True,
) -> dict[str, Any]:
    """Estimate static per-lens drone-body & bezel validity masks from temporal variance.

    Returns ``mask_top`` / ``mask_bot`` boolean arrays where ``True`` = valid scene pixel
    and ``False`` = masked drone fuselage, prop guard, or outer fisheye bezel.
    """
    m_path = Path(manifest_json).resolve()
    m = load_manifest(m_path)
    root = m_path.parent
    usable = [kf for kf in m.keyframes if kf.front_path and kf.rear_path]
    if not usable:
        raise ValueError(f"No keyframes with both front_path and rear_path in {m_path}")

    n_pick = min(max(2, int(sample_count)), len(usable))
    sel_idx = np.linspace(0, len(usable) - 1, n_pick, dtype=int)
    chosen = [usable[int(i)] for i in sel_idx]

    frames_top: list[np.ndarray] = []
    frames_bot: list[np.ndarray] = []
    for kf in chosen:
        assert kf.front_path is not None and kf.rear_path is not None
        p_t = root / kf.front_path
        p_b = root / kf.rear_path
        im_t = cv2.imread(str(p_t), cv2.IMREAD_COLOR)
        im_b = cv2.imread(str(p_b), cv2.IMREAD_COLOR)
        if im_t is None or im_b is None:
            continue
        im_t = cv2.resize(im_t, (probe_res, probe_res), interpolation=cv2.INTER_AREA)
        im_b = cv2.resize(im_b, (probe_res, probe_res), interpolation=cv2.INTER_AREA)
        frames_top.append(cv2.cvtColor(im_t, cv2.COLOR_BGR2RGB).astype(np.float32))
        frames_bot.append(cv2.cvtColor(im_b, cv2.COLOR_BGR2RGB).astype(np.float32))

    if len(frames_top) < 2:
        raise RuntimeError(f"Could not read >=2 dual-fisheye frames from {m_path}")

    mask_top, diag_top, stats_top = _build_single_lens_mask(
        frames_top,
        probe_res=probe_res,
        rim_start_frac=rim_start_frac,
        bezel_frac=bezel_frac,
        std_thresh=std_thresh,
        rel_std_frac=rel_std_frac,
        dilate_frac=dilate_frac,
    )
    mask_bot, diag_bot, stats_bot = _build_single_lens_mask(
        frames_bot,
        probe_res=probe_res,
        rim_start_frac=rim_start_frac,
        bezel_frac=bezel_frac,
        std_thresh=std_thresh,
        rel_std_frac=rel_std_frac,
        dilate_frac=dilate_frac,
    )

    npz_path: str | None = None
    ov_top_path: str | None = None
    ov_bot_path: str | None = None
    if out_dir is not None:
        od = Path(out_dir).resolve()
        od.mkdir(parents=True, exist_ok=True)
        npz = od / "drone_mask.npz"
        np.savez_compressed(
            npz,
            mask_top=mask_top,
            mask_bot=mask_bot,
            probe_res=np.int32(probe_res),
        )
        npz_path = str(npz)
        if save_overlays:
            mid = len(frames_top) // 2
            ov_t = _save_mask_overlay(
                diag_top[0], diag_top[1, ..., 0], frames_top[mid], mask_top, od / "drone_mask_top.png"
            )
            ov_b = _save_mask_overlay(
                diag_bot[0], diag_bot[1, ..., 0], frames_bot[mid], mask_bot, od / "drone_mask_bot.png"
            )
            ov_top_path = str(ov_t)
            ov_bot_path = str(ov_b)

    return {
        "mask_top": mask_top,
        "mask_bot": mask_bot,
        "probe_res": int(probe_res),
        "stats": {"top": stats_top, "bot": stats_bot},
        "npz_path": npz_path,
        "overlay_top_path": ov_top_path,
        "overlay_bot_path": ov_bot_path,
    }
