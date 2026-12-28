"""Unit tests for M3.4 virtual course schema and DJI-inspired skill-drill presets."""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from d2m.course import CourseGate, generate_course_preset


@pytest.mark.unit
def test_course_gate_normalizes_normal_and_rejects_zero() -> None:
    g = CourseGate(id="g1", label="G1", pos=[0, 0, 2], normal=[0, 3, 4], radius_m=1.5)
    assert math.isclose(math.sqrt(sum(c * c for c in g.normal)), 1.0, abs_tol=1e-6)
    with pytest.raises(ValidationError):
        CourseGate(id="g2", label="G2", pos=[0, 0, 2], normal=[0, 0, 0], radius_m=1.5)


@pytest.mark.unit
def test_generate_all_three_course_presets() -> None:
    path_data = {
        "frames": [
            {"frame_idx": i, "t_s": float(i), "pos": [0.0, float(i * 2.0), 2.0], "quat_wxyz": [1, 0, 0, 0]}
            for i in range(20)
        ]
    }
    pg = generate_course_preset(path_data, preset="path_gates", max_gates=6)
    assert len(pg.gates) == 6
    assert pg.gates[-1].label == "FINISH"

    hb = generate_course_preset(path_data, preset="hover_box")
    assert len(hb.gates) == 1
    assert hb.hover_dwell_s == pytest.approx(3.0)

    sl = generate_course_preset(path_data, preset="slalom", max_gates=6)
    assert len(sl.gates) == 6
    assert sl.gates[0].pos[0] != sl.gates[1].pos[0]
