"""Unit tests for d2m.bench.compare (M0.P3.2)."""
from __future__ import annotations

import pytest

from d2m.bench.compare import E6_FIXTURE, compare_records, render_markdown
from d2m.bench.schema import (
    BenchmarkRecord,
    QualityMetrics,
    StageTimes,
    TrajectoryMetrics,
    load_benchmark,
)


@pytest.mark.unit
def test_compare_e6_against_itself_is_identity() -> None:
    e6 = load_benchmark(E6_FIXTURE)
    result = compare_records(e6, e6)
    assert result["speedups"]["total_x"] == pytest.approx(1.0)
    assert result["speedups"]["pose_x"] == pytest.approx(1.0)
    assert result["deltas"]["psnr_onpath_db"] == pytest.approx(0.0)
    assert result["deltas"]["ssim_onpath"] == pytest.approx(0.0)
    assert result["deltas"]["lpips_onpath"] == pytest.approx(0.0)
    assert result["vram"]["pass"] is True
    assert result["warnings"] == []


@pytest.mark.unit
def test_compare_flags_e10_e14_style_regressions_and_vram() -> None:
    e6 = load_benchmark(E6_FIXTURE)
    bad = BenchmarkRecord(
        run_id="mock-e10-like",
        dataset="garage",
        frame_count=160,
        stage_times=StageTimes(pose_s=1320.0, total_s=1320.0),
        quality=QualityMetrics(psnr_onpath_db=24.09),  # -3.47 dB (e14-like)
        trajectory=TrajectoryMetrics(path_closure_horiz_m=1.90),  # e10-like
        peak_vram_mb=7500.0,  # exceeds 7200 MB cap
    )
    result = compare_records(bad, e6)
    assert result["vram"]["pass"] is False
    joined = "\n".join(result["warnings"])
    assert "CRITICAL_VRAM" in joined
    assert "CRITICAL_QUALITY_REGRESSION" in joined
    assert "CRITICAL_DRIFT" in joined
    assert result["speedups"]["pose_x"] > 2.5


@pytest.mark.unit
def test_compare_does_not_expect_a_clip_cut_from_mid_flight_to_close_a_loop() -> None:
    clip = BenchmarkRecord(
        run_id="mid-flight", dataset="indoor", frame_count=100, slice_start_s=120.0, slice_end_s=240.0,
        stage_times=StageTimes(pose_s=30.0, total_s=30.0), quality=QualityMetrics(psnr_onpath_db=23.0),
        trajectory=TrajectoryMetrics(path_closure_horiz_m=25.0), peak_vram_mb=1500.0,
    )
    assert compare_records(clip, load_benchmark(E6_FIXTURE))["warnings"] == []


@pytest.mark.unit
def test_render_markdown_contains_expected_headers() -> None:
    e6 = load_benchmark(E6_FIXTURE)
    md = render_markdown(compare_records(e6, e6))
    assert "ΔPSNR (on-path)" in md
    assert "Peak VRAM" in md
    assert "PASS" in md
