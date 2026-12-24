"""Pydantic v2 schema for canonical benchmark.json records (M0.P3.1)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _validate_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Expected finite float, got {value!r}")
    return float(value)


def _validate_non_negative_finite(value: float) -> float:
    v = _validate_finite(value)
    if v < 0.0:
        raise ValueError(f"Expected non-negative finite float, got {v!r}")
    return v


FiniteFloat = Annotated[float, AfterValidator(_validate_finite)]
NonNegFloat = Annotated[float, AfterValidator(_validate_non_negative_finite)]


class StageTimes(BaseModel):
    model_config = ConfigDict(extra="forbid")

    demux_s: NonNegFloat = 0.0
    depth_s: NonNegFloat = 0.0
    pose_s: NonNegFloat = 0.0
    opt_s: NonNegFloat = 0.0
    blindspots_s: NonNegFloat = 0.0
    export_s: NonNegFloat = 0.0
    total_s: NonNegFloat = 0.0


class QualityMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    psnr_onpath_db: FiniteFloat | None = None
    ssim_onpath: FiniteFloat | None = None
    lpips_onpath: NonNegFloat | None = None
    psnr_offpath_1_4m_db: FiniteFloat | None = None


class TrajectoryMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path_closure_horiz_m: NonNegFloat | None = None
    path_closure_vert_m: NonNegFloat | None = None
    rot_consistency_deg: NonNegFloat | None = None
    reproj_error_px: NonNegFloat | None = None


class RenderMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fps_median: NonNegFloat | None = None
    fps_p1: NonNegFloat | None = None
    frame_time_ms_median: NonNegFloat | None = None
    foveated_enabled: bool = False
    foveal_psnr_db: FiniteFloat | None = None


class BenchmarkRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0")
    run_id: str
    dataset: str
    frame_count: int = Field(ge=0)
    slice_start_s: NonNegFloat | None = None
    slice_end_s: NonNegFloat | None = None
    stage_times: StageTimes = Field(default_factory=StageTimes)
    quality: QualityMetrics = Field(default_factory=QualityMetrics)
    trajectory: TrajectoryMetrics = Field(default_factory=TrajectoryMetrics)
    render: RenderMetrics = Field(default_factory=RenderMetrics)
    gaussian_count: int | None = Field(default=None, ge=0)
    export_size_mb: NonNegFloat | None = None
    peak_vram_mb: NonNegFloat = 0.0
    notes: str = ""


def load_benchmark(path: Path | str) -> BenchmarkRecord:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return BenchmarkRecord.model_validate(raw)


def save_benchmark(record: BenchmarkRecord, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False enforces strict JSON hygiene for FastAPI/frontend consumers
    payload = json.dumps(record.model_dump(), indent=2, allow_nan=False)
    out.write_text(payload, encoding="utf-8")
    return out
