"""Frozen Pydantic v2 schema for osv-extract manifest.json (M1.P1.2)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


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


class SourceFileInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_name: str
    path: str
    size_bytes: int = Field(ge=0)
    duration_s: NonNegFloat
    fps_nominal: NonNegFloat
    frame_count: int = Field(ge=0)


class StreamMap(BaseModel):
    model_config = ConfigDict(extra="forbid")

    front_video_idx: int = Field(ge=0)
    rear_video_idx: int = Field(ge=0)
    cam_meta_idx: int = Field(ge=0)
    cam_meta_secondary_idx: int | None = None
    cam_camd_idx: int | None = None


class CoordinateFrameMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame: str = "ENU"
    handedness: str = "right"
    neu_to_enu_applied: bool = True
    notes: str = "east=pos_y, north=pos_x, up=-pos_z"


class HeightDriftNotice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_end_horiz_m: NonNegFloat | None = None
    start_end_vert_m: NonNegFloat | None = None
    max_abs_vert_vel_m_s: NonNegFloat | None = None
    likely_indoor_drift: bool = False
    warning: str = ""


class FactoryLensParams(BaseModel):
    """Factory fisheye model of one lens, in pixels of a ``width x height`` frame (pixel ``i`` centred at ``i``).

    ``theta_d = theta * (1 + k1*theta^2 + ... + k5*theta^10)``, then tangential ``p1, p2`` on the
    equidistant coordinates (OpenCV order), then ``fx, fy, cx, cy``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fx: FiniteFloat = Field(gt=0.0)
    fy: FiniteFloat = Field(gt=0.0)
    cx: FiniteFloat
    cy: FiniteFloat
    k: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
    p: tuple[FiniteFloat, FiniteFloat] = (0.0, 0.0)


class CameraCalibrationInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = "uncalibrated"
    has_factory_calibration: bool = False
    camd_packet_count: int = Field(default=0, ge=0)
    notes: str = ""
    top: FactoryLensParams | None = None
    bottom: FactoryLensParams | None = None


class KeyframeEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_idx: int = Field(ge=0)
    t_us: int = Field(ge=0)
    t_s: NonNegFloat
    front_path: str | None = None
    rear_path: str | None = None
    enu_pos_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat] | None = None
    att_wxyz: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] | None = None
    iso: int | None = Field(default=None, ge=0)
    omega_max_deg_s: NonNegFloat | None = None
    omega_mean_deg_s: NonNegFloat | None = None
    omega_p95_deg_s: NonNegFloat | None = None
    vetoed: bool = False
    veto_reason: str | None = None
    selected: bool = False


class OSVManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    source_files: list[SourceFileInfo]
    streams: StreamMap
    coords: CoordinateFrameMeta = Field(default_factory=CoordinateFrameMeta)
    height_drift: HeightDriftNotice = Field(default_factory=HeightDriftNotice)
    calibration: CameraCalibrationInfo = Field(default_factory=CameraCalibrationInfo)
    imu_est_rate_hz: NonNegFloat | None = None
    gps_present: bool = False
    slice_start_s: NonNegFloat | None = None
    slice_end_s: NonNegFloat | None = None
    raw_frame_count: int = Field(ge=0)
    vetoed_count: int = Field(default=0, ge=0)
    selected_count: int = Field(default=0, ge=0)
    keyframes: list[KeyframeEntry] = Field(default_factory=list)


def load_manifest(path: Path | str) -> OSVManifest:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return OSVManifest.model_validate(raw)


def save_manifest(manifest: OSVManifest, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest.model_dump(), indent=2, allow_nan=False)
    out.write_text(payload, encoding="utf-8")
    return out
