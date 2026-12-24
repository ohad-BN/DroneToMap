"""Gyro Veto motion-blur rejection & adaptive baseline/angle keyframe selector (M1.P3)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from d2m.osv.coords import normalize_quaternions


def _quat_angle_deg(q1_wxyz: tuple[float, ...] | list[float], q2_wxyz: tuple[float, ...] | list[float]) -> float:
    """Return shortest-arc rotation angle in degrees between two (w, x, y, z) quaternions."""
    a, _ = normalize_quaternions(np.asarray([q1_wxyz], dtype=np.float64))
    b, _ = normalize_quaternions(np.asarray([q2_wxyz], dtype=np.float64))
    dot = float(np.clip(abs(np.dot(a[0], b[0])), 0.0, 1.0))
    return math.degrees(2.0 * math.acos(dot))


def score_gyro_veto(
    rows: list[dict[str, Any]],
    *,
    gyro_thresh_deg_s: float = 120.0,
    max_veto_fraction: float = 0.5,
) -> dict[str, Any]:
    """Flag motion-blurred frames using per-frame ``omega_p95_deg_s``.

    Mutates each row in-place setting ``vetoed`` and ``veto_reason``.
    Never silently drops 100% of frames: returns an explicit warning if veto rate
    exceeds *max_veto_fraction*.
    """
    vetoed_count = 0
    for r in rows:
        omega_p95 = float(r.get("omega_p95_deg_s") or 0.0)
        if omega_p95 > gyro_thresh_deg_s:
            r["vetoed"] = True
            r["veto_reason"] = "gyro_blur"
            vetoed_count += 1
        else:
            r["vetoed"] = False
            r["veto_reason"] = None

    total = len(rows)
    veto_pct = (100.0 * vetoed_count / total) if total > 0 else 0.0
    warning = ""
    if total > 0 and (vetoed_count / total) > max_veto_fraction:
        warning = (
            f"Gyro Veto flagged {vetoed_count}/{total} frames ({veto_pct:.1f}%) above "
            f"{gyro_thresh_deg_s:.1f} deg/s. Consider raising --gyro-thresh."
        )
    if total > 0 and vetoed_count == total:
        # Safety fallback: keep the least blurry frame rather than returning an empty set
        best = min(rows, key=lambda r: float(r.get("omega_p95_deg_s") or 0.0))
        best["vetoed"] = False
        best["veto_reason"] = None
        vetoed_count -= 1
        veto_pct = 100.0 * vetoed_count / total
        warning = (
            f"All {total} frames exceeded {gyro_thresh_deg_s:.1f} deg/s; "
            "kept the lowest-angular-velocity frame as safety fallback."
        )

    return {
        "total_frames": total,
        "gyro_thresh_deg_s": float(gyro_thresh_deg_s),
        "vetoed_count": vetoed_count,
        "veto_pct": round(veto_pct, 2),
        "warning": warning,
    }


def _row_pos(row: dict[str, Any]) -> np.ndarray | None:
    if row.get("east_m") is None or row.get("north_m") is None or row.get("up_m") is None:
        return None
    return np.array([float(row["east_m"]), float(row["north_m"]), float(row["up_m"])], dtype=np.float64)


def _row_quat(row: dict[str, Any]) -> tuple[float, float, float, float] | None:
    vals = [row.get(f"att_{c}") for c in ("w", "x", "y", "z")]
    if any(v is None for v in vals):
        return None
    return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))


def select_keyframes(
    rows: list[dict[str, Any]],
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    min_baseline_m: float = 0.5,
    min_angle_deg: float = 15.0,
    max_gap_s: float = 2.0,
) -> dict[str, Any]:
    """Select keyframes inside ``[start_s, end_s]`` by displacement, rotation, or max time gap.

    Mutates ``keyframe_selected`` in-place on all rows.
    """
    for r in rows:
        r["keyframe_selected"] = False

    candidates = [
        r for r in rows
        if (start_s is None or float(r["t_s"]) >= start_s)
        and (end_s is None or float(r["t_s"]) <= end_s)
    ]

    selected: list[dict[str, Any]] = []
    last_row: dict[str, Any] | None = None
    last_pos: np.ndarray | None = None
    last_quat: tuple[float, float, float, float] | None = None
    triggers = {"initial": 0, "baseline": 0, "angle": 0, "max_gap": 0}

    for r in candidates:
        if r.get("vetoed"):
            continue
        pos = _row_pos(r)
        quat = _row_quat(r)

        if last_row is None:
            r["keyframe_selected"] = True
            selected.append(r)
            last_row, last_pos, last_quat = r, pos, quat
            triggers["initial"] += 1
            continue

        dt_s = float(r["t_s"]) - float(last_row["t_s"])
        disp_m = float(np.linalg.norm(pos - last_pos)) if (pos is not None and last_pos is not None) else 0.0
        angle_deg = _quat_angle_deg(quat, last_quat) if (quat is not None and last_quat is not None) else 0.0

        reason: str | None = None
        if disp_m >= min_baseline_m:
            reason = "baseline"
        elif angle_deg >= min_angle_deg:
            reason = "angle"
        elif dt_s >= max_gap_s:
            reason = "max_gap"

        if reason is not None:
            r["keyframe_selected"] = True
            selected.append(r)
            last_row, last_pos, last_quat = r, pos, quat
            triggers[reason] += 1

    span_s = 0.0
    if len(candidates) >= 2:
        span_s = max(0.0, float(candidates[-1]["t_s"]) - float(candidates[0]["t_s"]))
    eff_fps = (len(selected) / span_s) if span_s > 0.0 else 0.0
    vetoed_in_window = sum(1 for r in candidates if r.get("vetoed"))

    return {
        "window_raw_frames": len(candidates),
        "window_vetoed_count": vetoed_in_window,
        "window_veto_pct": round((100.0 * vetoed_in_window / len(candidates)), 2) if candidates else 0.0,
        "selected_keyframes": len(selected),
        "selected_frame_indices": [int(r["frame"]) for r in selected],
        "window_span_s": round(span_s, 3),
        "effective_fps": round(eff_fps, 3),
        "triggers": triggers,
    }
