"""Math & geometric invariant tests for M3.1 frames_index.json & path.json parity."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from d2m.bundle import build_and_write_bundle, load_and_validate_bundle


@pytest.mark.math
def test_frames_index_quats_normalized_and_match_path_json(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_math"
    run_dir.mkdir(parents=True)
    (run_dir / "splat.ply").write_bytes(b"ply\nend_header\n")

    path_frames = [
        {"frame_idx": 1, "t_s": 0.0, "pos": [0.0, 0.0, 1.2], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]},
        {"frame_idx": 2, "t_s": 0.33, "pos": [0.5, 0.2, 1.3], "quat_wxyz": [0.9238795, 0.0, 0.0, 0.3826834]},
        {"frame_idx": 3, "t_s": 0.66, "pos": [1.1, 0.4, 1.4], "quat_wxyz": [0.7071068, 0.0, 0.0, 0.7071068]},
    ]
    (run_dir / "path.json").write_text(
        json.dumps({"schema_version": "1.0", "enu_origin_m": [0.0, 0.0, 0.0], "frames": path_frames}),
        encoding="utf-8",
    )

    build_and_write_bundle(run_dir, engine="d2m_v2")
    res = load_and_validate_bundle(run_dir)
    assert res.valid and res.frames_index is not None

    prev_t = -1.0
    for f, pf in zip(res.frames_index.frames, path_frames):
        assert f.t_s >= prev_t
        prev_t = f.t_s
        qnorm = math.sqrt(sum(c * c for c in f.quat_wxyz))
        assert abs(qnorm - 1.0) < 1e-5
        for a, b in zip(f.pos, pf["pos"]):
            assert abs(a - b) < 1e-6
        for a, b in zip(f.quat_wxyz, pf["quat_wxyz"]):
            assert abs(a - b) < 1e-5
