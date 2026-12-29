"""Explicit AABB/OBB building & obstacle hitboxes schema and atomic I/O (M3.3)."""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

HitboxType = Literal["aabb", "obb"]
HitboxKind = Literal["building", "obstacle", "nofly"]


def _finite_vec(values: list[float], n: int, label: str, *, positive: bool = False) -> list[float]:
    if len(values) != n:
        raise ValueError(f"{label} must have length {n}, got {len(values)}.")
    out: list[float] = []
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{label} contains non-finite value: {v!r}")
        if positive and fv <= 0.0:
            raise ValueError(f"{label} entries must be > 0, got {fv!r}")
        out.append(fv)
    return out


class HitboxItem(BaseModel):
    """Single explicit AABB or OBB collision box in ENU meters."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1, max_length=64)
    label: str = Field(default="Obstacle", min_length=1, max_length=120)
    type: HitboxType = "aabb"
    kind: HitboxKind = "building"
    center: list[float]
    size: list[float]
    quat_wxyz: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])

    @field_validator("center")
    @classmethod
    def _check_center(cls, v: list[float]) -> list[float]:
        return _finite_vec(v, 3, "center")

    @field_validator("size")
    @classmethod
    def _check_size(cls, v: list[float]) -> list[float]:
        return _finite_vec(v, 3, "size", positive=True)

    @field_validator("quat_wxyz")
    @classmethod
    def _check_quat(cls, v: list[float]) -> list[float]:
        q = _finite_vec(v, 4, "quat_wxyz")
        norm = math.sqrt(sum(c * c for c in q))
        if abs(norm - 1.0) > 1e-4:
            raise ValueError(f"quat_wxyz must be unit-normalized, got norm={norm:.6f}")
        return q


class HitboxesFile(BaseModel):
    """Canonical ``hitboxes.json`` payload."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    coordinate_frame: Literal["ENU_right_handed_meters"] = "ENU_right_handed_meters"
    boxes: list[HitboxItem] = Field(default_factory=list)


def load_hitboxes(path: Path | str) -> HitboxesFile:
    p = Path(path)
    return HitboxesFile.model_validate(json.loads(p.read_text(encoding="utf-8")))


def write_hitboxes(payload: HitboxesFile, path: Path | str) -> Path:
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
