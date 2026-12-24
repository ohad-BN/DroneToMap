"""Unit tests for d2m.osv.keyframing (Layer 1, M1.P3)."""
from __future__ import annotations

import math

import pytest

from d2m.osv.keyframing import score_gyro_veto, select_keyframes


def _make_row(frame: int, t_s: float, east: float = 0.0, yaw_deg: float = 0.0, omega_p95: float = 5.0) -> dict:
    rad = math.radians(yaw_deg)
    return {
        "frame": frame,
        "t_s": t_s,
        "east_m": east,
        "north_m": 0.0,
        "up_m": 1.0,
        "att_w": math.cos(rad / 2.0),
        "att_x": 0.0,
        "att_y": 0.0,
        "att_z": math.sin(rad / 2.0),
        "omega_p95_deg_s": omega_p95,
    }


@pytest.mark.unit
def test_gyro_veto_flags_blur_and_warns_above_fraction() -> None:
    rows = [_make_row(i, i * 0.1, omega_p95=200.0 if i < 6 else 10.0) for i in range(10)]
    stats = score_gyro_veto(rows, gyro_thresh_deg_s=120.0, max_veto_fraction=0.5)
    assert stats["vetoed_count"] == 6
    assert stats["veto_pct"] == pytest.approx(60.0)
    assert "raising --gyro-thresh" in stats["warning"]
    assert rows[0]["vetoed"] is True and rows[0]["veto_reason"] == "gyro_blur"
    assert rows[9]["vetoed"] is False


@pytest.mark.unit
def test_gyro_veto_safety_fallback_never_drops_all_frames() -> None:
    rows = [_make_row(0, 0.0, omega_p95=300.0), _make_row(1, 0.1, omega_p95=150.0), _make_row(2, 0.2, omega_p95=220.0)]
    stats = score_gyro_veto(rows, gyro_thresh_deg_s=100.0)
    assert stats["vetoed_count"] == 2
    assert rows[1]["vetoed"] is False
    assert "safety fallback" in stats["warning"]


@pytest.mark.unit
def test_select_keyframes_triggers_on_baseline_angle_and_gap() -> None:
    rows = [
        _make_row(1, 10.0, east=0.0, yaw_deg=0.0),     # initial
        _make_row(2, 10.5, east=0.1, yaw_deg=2.0),     # skipped
        _make_row(3, 11.0, east=0.6, yaw_deg=2.0),     # baseline trigger (0.6 >= 0.5)
        _make_row(4, 11.2, east=0.6, yaw_deg=25.0),    # angle trigger (23 >= 15)
        _make_row(5, 11.3, east=5.0, yaw_deg=90.0, omega_p95=250.0),  # vetoed!
        _make_row(6, 13.5, east=0.6, yaw_deg=25.0),    # max_gap trigger (2.3 >= 2.0)
        _make_row(7, 25.0, east=10.0, yaw_deg=0.0),    # outside end_s=20
    ]
    score_gyro_veto(rows, gyro_thresh_deg_s=120.0)
    res = select_keyframes(rows, start_s=10.0, end_s=20.0, min_baseline_m=0.5, min_angle_deg=15.0, max_gap_s=2.0)
    assert res["selected_frame_indices"] == [1, 3, 4, 6]
    assert res["triggers"] == {"initial": 1, "baseline": 1, "angle": 1, "max_gap": 1}
    assert res["window_vetoed_count"] == 1
