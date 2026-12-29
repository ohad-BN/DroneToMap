"""Virtual flight course schema, atomic I/O & DJI-inspired skill-drill presets (M3.4)."""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

CoursePreset = Literal["path_gates", "hover_box", "slalom", "custom"]
CourseAssetType = Literal["yellow_ring", "start_arch", "finish_arch", "boost_ring", "pylon"]


def _finite_vec3(values: list[float], label: str) -> list[float]:
    if len(values) != 3:
        raise ValueError(f"{label} must have length 3, got {len(values)}.")
    out: list[float] = []
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{label} contains non-finite value: {v!r}")
        out.append(fv)
    return out


class CourseGate(BaseModel):
    """Single 3D checkpoint ring / hover zone in ENU meters."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1, max_length=64)
    label: str = Field(..., min_length=1, max_length=64)
    pos: list[float]
    normal: list[float]
    radius_m: float = Field(default=1.4, gt=0.2, le=20.0)
    asset_type: CourseAssetType = "yellow_ring"
    color: str = "#facc15"

    @field_validator("pos")
    @classmethod
    def _check_pos(cls, v: list[float]) -> list[float]:
        return _finite_vec3(v, "pos")

    @field_validator("normal")
    @classmethod
    def _check_normal(cls, v: list[float]) -> list[float]:
        n = _finite_vec3(v, "normal")
        mag = math.sqrt(sum(c * c for c in n))
        if mag < 1e-6:
            raise ValueError("normal vector must be non-zero.")
        return [c / mag for c in n]


class GhostSample(BaseModel):
    """Single virtual rival / personal-best ghost drone pose sample."""

    model_config = ConfigDict(frozen=True)

    t_s: float = Field(..., ge=0.0)
    pos: list[float]
    quat_wxyz: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])


class CourseFile(BaseModel):
    """Canonical ``course.json`` payload."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    coordinate_frame: Literal["ENU_right_handed_meters"] = "ENU_right_handed_meters"
    id: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=120)
    preset: CoursePreset = "path_gates"
    hover_dwell_s: float = Field(default=3.0, ge=0.5, le=30.0)
    best_time_s: float | None = Field(default=None, gt=0.0)
    gates: list[CourseGate] = Field(default_factory=list)
    ghost_samples: list[GhostSample] = Field(default_factory=list)


def _tangent(pts: np.ndarray, idx: int) -> list[float]:
    if len(pts) <= 1:
        return [0.0, 1.0, 0.0]
    i0 = max(0, idx - 1)
    i1 = min(len(pts) - 1, idx + 1)
    d = pts[i1] - pts[i0]
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return [0.0, 1.0, 0.0]
    return [float(d[0] / n), float(d[1] / n), float(d[2] / n)]


def generate_course_preset(
    path_data: dict[str, Any],
    *,
    preset: CoursePreset = "path_gates",
    max_gates: int = 10,
) -> CourseFile:
    """Generate a guaranteed-safe virtual course from ``path.json``."""
    frames = path_data.get("frames", [])
    if not frames:
        return CourseFile(
            id=f"course_{preset}",
            title=f"Course ({preset})",
            preset=preset,
            gates=[],
        )

    pts = np.asarray([f["pos"] for f in frames], dtype=np.float64)
    if preset == "hover_box":
        p0 = pts[0]
        tang = _tangent(pts, 0)
        return CourseFile(
            id="hover_box_1",
            title="Skill Drill: Precision Hover Box",
            preset="hover_box",
            hover_dwell_s=3.0,
            gates=[
                CourseGate(
                    id="hover_1",
                    label="HOVER 3s",
                    pos=[float(p0[0] + tang[0] * 2.5), float(p0[1] + tang[1] * 2.5), float(p0[2])],
                    normal=tang,
                    radius_m=1.2,
                )
            ],
        )

    n_pts = len(pts)
    n_gates = min(max(2, max_gates), n_pts)
    indices = np.unique(np.linspace(1, n_pts - 1, n_gates, dtype=int))
    gates: list[CourseGate] = []
    for k, idx in enumerate(indices):
        p = pts[int(idx)].copy()
        tang = _tangent(pts, int(idx))
        if preset == "slalom":
            # Gentle alternating lateral offset (+/- 0.7 m) perpendicular to tangent
            perp = np.array([-tang[1], tang[0], 0.0], dtype=np.float64)
            pn = float(np.linalg.norm(perp))
            if pn > 1e-6:
                perp /= pn
                p += perp * (0.7 if k % 2 == 0 else -0.7)
        gates.append(
            CourseGate(
                id=f"gate_{k + 1}",
                label="FINISH" if k == len(indices) - 1 else f"G{k + 1}",
                pos=[float(p[0]), float(p[1]), float(p[2])],
                normal=tang,
                radius_m=1.35 if preset == "slalom" else 1.5,
            )
        )

    title = (
        "Skill Drill: Precision Slalom"
        if preset == "slalom"
        else "Virtual Flight Course (Path Gates)"
    )
    return CourseFile(
        id=f"course_{preset}",
        title=title,
        preset=preset,
        gates=gates,
    )


def load_course(path: Path | str) -> CourseFile:
    return CourseFile.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def write_course(payload: CourseFile, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload.model_dump(), indent=2, ensure_ascii=False, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(raw)
        os.replace(tmp_path, p)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return p
