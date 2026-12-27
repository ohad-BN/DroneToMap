"""Metric scale alignment helpers for relative monocular depth maps (M2.P3.1)."""
from __future__ import annotations

import numpy as np


def rel_to_metric_depth(
    depth_rel: np.ndarray,
    *,
    target_median_m: float = 5.0,
    scale: float | None = None,
    shift: float = 0.0,
    min_m: float = 0.2,
    max_m: float = 80.0,
) -> tuple[np.ndarray, float]:
    """Convert positive relative depth ``d_rel`` into bounded metric depth ``d_m``.

    Rejects non-finite values by clamping to ``[min_m, max_m]``.
    If *scale* is omitted, anchors the valid median depth to *target_median_m*
    (never relying on drifting indoor telemetry height!).
    """
    d = np.asarray(depth_rel, dtype=np.float32)
    valid = np.isfinite(d) & (d > 1e-4)
    if not np.any(valid):
        return np.full(d.shape, min_m, dtype=np.float32), 1.0

    if scale is None:
        med = float(np.median(d[valid]))
        scale_val = float(target_median_m / max(med, 1e-4))
    else:
        if scale <= 0.0:
            raise ValueError(f"scale must be positive, got {scale}")
        scale_val = float(scale)

    d_clean = np.where(valid, d, float(np.median(d[valid])))
    d_m = np.clip(scale_val * d_clean + float(shift), min_m, max_m).astype(np.float32)
    return d_m, scale_val


def align_scale_to_pair_median(
    depth_rel_0: np.ndarray,
    depth_rel_1: np.ndarray,
    *,
    anchor_median_m: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Normalize a consecutive pair to a shared metric anchor scale."""
    d0, s0 = rel_to_metric_depth(depth_rel_0, target_median_m=anchor_median_m)
    med0 = float(np.median(depth_rel_0[np.isfinite(depth_rel_0) & (depth_rel_0 > 1e-4)]))
    med1 = float(np.median(depth_rel_1[np.isfinite(depth_rel_1) & (depth_rel_1 > 1e-4)]))
    ratio = med0 / max(med1, 1e-4)
    d1, _ = rel_to_metric_depth(depth_rel_1, scale=s0 * ratio)
    return d0, d1, s0
