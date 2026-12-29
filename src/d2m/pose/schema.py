"""Frozen Pydantic v2 schema for poses.json / PoseRigManifest (M3.P1.2)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from d2m.osv.schema import FactoryLensParams


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Expected finite float, got {value!r}")
    return float(value)


def _non_neg_finite(value: float) -> float:
    v = _finite(value)
    if v < 0.0:
        raise ValueError(f"Expected non-negative finite float, got {v!r}")
    return v


FiniteFloat = Annotated[float, AfterValidator(_finite)]
NonNegFloat = Annotated[float, AfterValidator(_non_neg_finite)]

Vec3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
Quat4 = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
Mat3 = tuple[Vec3, Vec3, Vec3]


class LensIntrinsics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lens_id: int = Field(ge=0)
    role: Literal["top_zenith", "bottom_nadir"]
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fov_valid_frac: FiniteFloat = Field(default=0.94, gt=0.0, le=1.0)
    f: FiniteFloat = Field(gt=0.0)
    cx: FiniteFloat
    cy: FiniteFloat
    k1: FiniteFloat = 0.0
    k2: FiniteFloat = 0.0
    k3: FiniteFloat = 0.0
    k4: FiniteFloat = 0.0
    # When set, the values above describe the *ideal* image of ``d2m.pose.factory_lens``, not raw pixels.
    factory: FactoryLensParams | None = None


class LensExtrinsic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lens_id: int = Field(ge=0)
    R_cam_from_body_3x3: Mat3
    t_cam_in_body_m: Vec3 = (0.0, 0.0, 0.0)


class PoseEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_idx: int = Field(ge=0)
    t_s: NonNegFloat
    local_pos_m: Vec3
    att_wxyz: Quat4
    reproj_error_px: NonNegFloat | None = None
    obs_count: int = Field(default=0, ge=0)


class LoopClosureEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_i: int = Field(ge=0)
    frame_j: int = Field(ge=0)
    inliers: int = Field(ge=0)
    rot_err_deg: NonNegFloat | None = None


class PoseSolveStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean_reproj_px: NonNegFloat | None = None
    p95_reproj_px: NonNegFloat | None = None
    rot_consistency_deg: NonNegFloat | None = None
    path_closure_horiz_m: NonNegFloat | None = None
    path_closure_vert_m: NonNegFloat | None = None
    landmark_count: int = Field(default=0, ge=0)
    track_count: int = Field(default=0, ge=0)
    loop_closures: int = Field(default=0, ge=0)
    elapsed_s: NonNegFloat = 0.0
    peak_vram_mb: NonNegFloat = 0.0
    warp_mae_before: NonNegFloat | None = None
    warp_mae_after: NonNegFloat | None = None
    sampson_median_px: NonNegFloat | None = None
    sampson_p90_px: NonNegFloat | None = None
    cross_lens_overlap_px: NonNegFloat | None = None
    cross_lens_matches: int = Field(default=0, ge=0)


class PoseRigManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    source_manifest: str
    enu_origin_m: Vec3
    top_lens: LensIntrinsics
    bottom_lens: LensIntrinsics
    top_extrinsic: LensExtrinsic
    bottom_extrinsic: LensExtrinsic
    poses: list[PoseEntry] = Field(default_factory=list)
    loop_edges: list[LoopClosureEdge] = Field(default_factory=list)
    stats: PoseSolveStats = Field(default_factory=PoseSolveStats)


def load_pose_manifest(path: Path | str) -> PoseRigManifest:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return PoseRigManifest.model_validate(raw)


def save_pose_manifest(manifest: PoseRigManifest, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest.model_dump(), indent=2, allow_nan=False)
    out.write_text(payload, encoding="utf-8")
    return out
