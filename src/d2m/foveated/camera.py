"""Eccentricity math, smoothstep foveal blend mask & SE(3)+SLERP TrajectoryPlayer (M6.P1.1)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

CameraMode = Literal["fpv", "chase", "overview"]

_BLEND_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, tuple[int, int, int, int]]] = {}


@dataclass
class CameraPose:
    viewmat: np.ndarray     # [4, 4] float32 world-to-camera (+X right, +Y down, +Z forward)
    pos: np.ndarray         # [3] float32 camera world position
    quat_wxyz: np.ndarray   # [4] float32 unit quaternion
    t_s: float


def look_at_w2c(
    eye: np.ndarray | tuple[float, float, float],
    target: np.ndarray | tuple[float, float, float],
    world_up: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Build a right-handed OpenCV world-to-camera ``[4, 4]`` matrix (``det(R) == +1``)."""
    e = np.asarray(eye, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    up = np.asarray(world_up, dtype=np.float64)

    fwd = tgt - e
    n_fwd = float(np.linalg.norm(fwd))
    if n_fwd < 1e-8:
        fwd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        fwd = fwd / n_fwd

    right = np.cross(fwd, up)
    n_right = float(np.linalg.norm(right))
    if n_right < 1e-6:
        # Degenerate vertical look vector -> pick an orthogonal fallback up vector.
        alt_up = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(fwd[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, alt_up)
        right = right / max(float(np.linalg.norm(right)), 1e-8)
    else:
        right = right / n_right

    # OpenCV camera axes: +X right, +Y down, +Z forward (right-handed: right x down == fwd).
    down = np.cross(fwd, right)
    down = down / max(float(np.linalg.norm(down)), 1e-8)

    R_cw = np.stack([right, down, fwd], axis=0)
    t_cw = -(R_cw @ e)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R_cw.astype(np.float32)
    w2c[:3, 3] = t_cw.astype(np.float32)
    return w2c


def compute_eccentricity_rad(dirs_a: torch.Tensor, dirs_b: torch.Tensor) -> torch.Tensor:
    """Numerically stable angle ``theta in [0, pi]`` between 3D direction vectors.

    Uses ``atan2(||a x b||, a . b)`` so gradients & values stay NaN-free at ``0`` and ``pi``.
    """
    a = dirs_a / torch.clamp(torch.linalg.norm(dirs_a, dim=-1, keepdim=True), min=1e-12)
    b = dirs_b / torch.clamp(torch.linalg.norm(dirs_b, dim=-1, keepdim=True), min=1e-12)
    cross_norm = torch.linalg.norm(torch.cross(a, b, dim=-1), dim=-1)
    dot = torch.sum(a * b, dim=-1)
    return torch.atan2(cross_norm, dot)


def build_foveal_blend_mask(
    height: int,
    width: int,
    *,
    gaze_xy: tuple[float, float] = (0.5, 0.5),
    fovea_frac: float = 0.38,
    feather_frac: float = 0.32,
    tile_align: int = 16,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """Build a cached tile-aligned elliptical smoothstep foveal blend mask.

    Returns ``(blend [hf, wf, 1], (x0, y0, wf, hf))`` where ``blend == 1.0`` inside the foveal
    core and smoothly fades to ``0.0`` at the outer crop boundary.
    """
    h = int(height)
    w = int(width)
    align = max(1, int(tile_align))
    gx = min(max(float(gaze_xy[0]), 0.0), 1.0)
    gy = min(max(float(gaze_xy[1]), 0.0), 1.0)
    ff = min(max(float(fovea_frac), 0.1), 1.0)
    fe = min(max(float(feather_frac), 0.05), 0.9)
    dev = torch.device(device)

    key = (h, w, round(gx, 3), round(gy, 3), round(ff, 3), round(fe, 3), align, str(dev))
    cached = _BLEND_CACHE.get(key)
    if cached is not None:
        return cached

    wf_raw = max(align, int(round(w * ff)))
    hf_raw = max(align, int(round(h * ff)))
    wf = min(w - (w % align) if w >= align else w, ((wf_raw + align - 1) // align) * align)
    hf = min(h - (h % align) if h >= align else h, ((hf_raw + align - 1) // align) * align)

    cx = gx * w
    cy = gy * h
    x0 = int(round(cx - wf * 0.5))
    y0 = int(round(cy - hf * 0.5))
    x0 = (x0 // align) * align
    y0 = (y0 // align) * align
    x0 = max(0, min(x0, max(0, w - wf)))
    y0 = max(0, min(y0, max(0, h - hf)))

    yy = torch.linspace(-1.0, 1.0, hf, device=dev, dtype=torch.float32)
    xx = torch.linspace(-1.0, 1.0, wf, device=dev, dtype=torch.float32)
    gy_g, gx_g = torch.meshgrid(yy, xx, indexing="ij")
    rr = torch.sqrt(gx_g * gx_g + gy_g * gy_g)
    t = torch.clamp((1.0 - rr) / fe, 0.0, 1.0)
    mask = (t * t * (3.0 - 2.0 * t)).unsqueeze(-1).contiguous()

    result = (mask, (x0, y0, wf, hf))
    if len(_BLEND_CACHE) > 64:
        _BLEND_CACHE.clear()
    _BLEND_CACHE[key] = result
    return result


def slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc SLERP between two ``(w, x, y, z)`` quaternions."""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    u = min(max(float(alpha), 0.0), 1.0)

    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = min(max(dot, -1.0), 1.0)

    if dot > 0.9995:
        out = (1.0 - u) * a + u * b
        return (out / max(float(np.linalg.norm(out)), 1e-12)).astype(np.float32)

    theta_0 = math.acos(dot)
    sin_t0 = math.sin(theta_0)
    s0 = math.sin((1.0 - u) * theta_0) / sin_t0
    s1 = math.sin(u * theta_0) / sin_t0
    out = s0 * a + s1 * b
    return (out / max(float(np.linalg.norm(out)), 1e-12)).astype(np.float32)


def _quat_forward_dir(q_wxyz: np.ndarray) -> np.ndarray:
    """Extract horizontal forward direction from ENU drone attitude quaternion ``(w, x, y, z)``."""
    w, x, y, z = [float(v) for v in q_wxyz]
    # Body +X column of R_enu_from_body.
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w * z)
    fz = 2.0 * (x * z - w * y)
    vec = np.array([fx, fy, fz], dtype=np.float64)
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


class TrajectoryPlayer:
    """Interpolated SE(3)+SLERP flight-path player supporting forward/reverse/variable speed."""

    def __init__(
        self,
        frames: list[dict[str, Any]],
        *,
        enu_origin_m: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
    ) -> None:
        if not frames:
            raise ValueError("TrajectoryPlayer requires at least 1 frame.")
        self.enu_origin_m = tuple(float(v) for v in enu_origin_m)
        sorted_frames = sorted(frames, key=lambda f: float(f["t_s"]))
        self.times = np.array([float(f["t_s"]) for f in sorted_frames], dtype=np.float64)
        self.positions = np.array([f["pos"] for f in sorted_frames], dtype=np.float64)
        self.quats = np.array([f["quat_wxyz"] for f in sorted_frames], dtype=np.float64)
        # Normalize stored quaternions.
        q_norms = np.maximum(np.linalg.norm(self.quats, axis=1, keepdims=True), 1e-12)
        self.quats /= q_norms

        self._center = self.positions.mean(axis=0)
        span = self.positions.max(axis=0) - self.positions.min(axis=0)
        self._extent = max(float(np.linalg.norm(span)), 8.0)

        if len(self.positions) >= 2:
            self.total_length_m = float(np.linalg.norm(np.diff(self.positions, axis=0), axis=1).sum())
        else:
            self.total_length_m = 0.0

    @classmethod
    def from_path_json(cls, path_json: Path | str) -> "TrajectoryPlayer":
        data = json.loads(Path(path_json).read_text(encoding="utf-8"))
        return cls(data["frames"], enu_origin_m=data.get("enu_origin_m", (0.0, 0.0, 0.0)))

    @property
    def frame_count(self) -> int:
        return int(len(self.times))

    @property
    def t_start(self) -> float:
        return float(self.times[0])

    @property
    def t_end(self) -> float:
        return float(self.times[-1])

    @property
    def duration_s(self) -> float:
        return float(self.t_end - self.t_start)

    def step_time(
        self,
        current_t_s: float,
        dt_s: float,
        *,
        speed: float = 1.0,
        reverse: bool = False,
        loop: bool = True,
    ) -> float:
        """Advance playback timestamp forward or backward at variable speed."""
        if self.duration_s <= 1e-9:
            return self.t_start
        direction = -1.0 if reverse else 1.0
        nxt = float(current_t_s) + direction * float(speed) * float(dt_s)
        if loop:
            return self.t_start + ((nxt - self.t_start) % self.duration_s)
        return min(max(nxt, self.t_start), self.t_end)

    def _interp_pos_quat(self, t_s: float) -> tuple[np.ndarray, np.ndarray]:
        t = min(max(float(t_s), self.t_start), self.t_end)
        if len(self.times) == 1:
            return self.positions[0].copy(), self.quats[0].astype(np.float32)

        idx = int(np.searchsorted(self.times, t, side="right")) - 1
        idx = max(0, min(idx, len(self.times) - 2))
        t0, t1 = float(self.times[idx]), float(self.times[idx + 1])
        alpha = 0.0 if (t1 - t0) < 1e-9 else (t - t0) / (t1 - t0)
        pos = (1.0 - alpha) * self.positions[idx] + alpha * self.positions[idx + 1]
        quat = slerp_wxyz(self.quats[idx], self.quats[idx + 1], alpha)
        return pos, quat

    def _tangent_dir(self, t_s: float) -> np.ndarray:
        if len(self.positions) < 2:
            return np.array([0.0, 1.0, 0.0], dtype=np.float64)
        dt = min(0.25, max(0.05, self.duration_s * 0.02))
        t0 = max(self.t_start, float(t_s) - dt)
        t1 = min(self.t_end, float(t_s) + dt)
        p0, _ = self._interp_pos_quat(t0)
        p1, _ = self._interp_pos_quat(t1)
        d = p1 - p0
        n = float(np.linalg.norm(d))
        if n > 1e-4:
            return d / n
        _, q = self._interp_pos_quat(t_s)
        return _quat_forward_dir(q)

    def pose_at(
        self,
        t_s: float,
        *,
        mode: CameraMode = "fpv",
        chase_back_m: float = 3.5,
        chase_up_m: float = 1.6,
    ) -> CameraPose:
        """Return interpolated ``CameraPose`` at *t_s* for ``fpv``, ``chase``, or ``overview``."""
        t_clamped = min(max(float(t_s), self.t_start), self.t_end)
        pos, quat = self._interp_pos_quat(t_clamped)
        fwd = self._tangent_dir(t_clamped)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        if mode == "fpv":
            eye = pos
            target = pos + fwd * 5.0
        elif mode == "chase":
            eye = pos - fwd * float(chase_back_m) + world_up * float(chase_up_m)
            target = pos + fwd * 4.0
        elif mode == "overview":
            right = np.cross(fwd, world_up)
            nr = float(np.linalg.norm(right))
            right = right / nr if nr > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            eye = self._center + right * (0.45 * self._extent) + world_up * (0.55 * self._extent)
            target = self._center
        else:
            raise ValueError(f"Unknown camera mode: {mode!r} (expected fpv|chase|overview)")

        vm = look_at_w2c(eye, target, world_up=world_up)
        return CameraPose(
            viewmat=vm,
            pos=eye.astype(np.float32),
            quat_wxyz=quat,
            t_s=t_clamped,
        )
