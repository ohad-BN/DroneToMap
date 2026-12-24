"""Unit tests for d2m.bench.schema and fixtures (M0.P3.1)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from d2m.bench.compare import E6_FIXTURE
from d2m.bench.schema import (
    BenchmarkRecord,
    QualityMetrics,
    StageTimes,
    load_benchmark,
    save_benchmark,
)


@pytest.mark.unit
def test_e6_reference_fixture_validates() -> None:
    rec = load_benchmark(E6_FIXTURE)
    assert rec.run_id == "legacy_e6_garage_reference"
    assert rec.frame_count == 160
    assert rec.quality.psnr_onpath_db == pytest.approx(27.56)
    assert rec.quality.ssim_onpath == pytest.approx(0.909)
    assert rec.quality.lpips_onpath == pytest.approx(0.274)
    assert rec.trajectory.path_closure_horiz_m == pytest.approx(0.13)


@pytest.mark.unit
def test_schema_rejects_nan_and_inf() -> None:
    with pytest.raises(ValidationError):
        QualityMetrics(psnr_onpath_db=math.nan)
    with pytest.raises(ValidationError):
        QualityMetrics(psnr_onpath_db=math.inf)
    with pytest.raises(ValidationError):
        StageTimes(total_s=-1.0)


@pytest.mark.unit
def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    rec = BenchmarkRecord(
        run_id="rt-test",
        dataset="slice_15s",
        frame_count=45,
        stage_times=StageTimes(demux_s=2.5, pose_s=12.0, total_s=30.0),
        quality=QualityMetrics(psnr_onpath_db=28.1, ssim_onpath=0.91, lpips_onpath=0.25),
        peak_vram_mb=4120.5,
    )
    out = save_benchmark(rec, tmp_path / "bench.json")
    loaded = load_benchmark(out)
    assert loaded == rec
