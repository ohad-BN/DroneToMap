"""Unit tests for d2m.pose.schema (Layer 1, M3.P1.2)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from d2m.pose.schema import (
    LensExtrinsic,
    LensIntrinsics,
    LoopClosureEdge,
    PoseEntry,
    PoseRigManifest,
    PoseSolveStats,
    load_pose_manifest,
    save_pose_manifest,
)

EYE = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


@pytest.mark.unit
def test_pose_rig_manifest_roundtrip(tmp_path: Path) -> None:
    manifest = PoseRigManifest(
        source_manifest=r"C:\d2m_cache\extracted\m1_slice_30s\manifest.json",
        enu_origin_m=(5.533, 2.346, 636.642),
        top_lens=LensIntrinsics(lens_id=0, role="top_zenith", width=768, height=768, f=231.0, cx=383.5, cy=383.5),
        bottom_lens=LensIntrinsics(lens_id=1, role="bottom_nadir", width=768, height=768, f=231.0, cx=383.5, cy=383.5),
        top_extrinsic=LensExtrinsic(lens_id=0, R_cam_from_body_3x3=EYE),
        bottom_extrinsic=LensExtrinsic(lens_id=1, R_cam_from_body_3x3=EYE),
        poses=[PoseEntry(frame_idx=301, t_s=10.01, local_pos_m=(0.0, 0.0, 0.0), att_wxyz=(1.0, 0.0, 0.0, 0.0))],
        loop_edges=[LoopClosureEdge(frame_i=301, frame_j=900, inliers=55, rot_err_deg=0.1)],
        stats=PoseSolveStats(mean_reproj_px=0.62, rot_consistency_deg=0.11, landmark_count=1200),
    )
    out = save_pose_manifest(manifest, tmp_path / "poses.json")
    loaded = load_pose_manifest(out)
    assert loaded == manifest
    assert loaded.enu_origin_m[2] == pytest.approx(636.642)


@pytest.mark.unit
def test_pose_schema_rejects_nan_inf_and_negative_errors() -> None:
    with pytest.raises(ValidationError):
        LensIntrinsics(lens_id=0, role="top_zenith", width=768, height=768, f=math.nan, cx=383.5, cy=383.5)
    with pytest.raises(ValidationError):
        PoseEntry(frame_idx=0, t_s=0.0, local_pos_m=(0.0, math.inf, 0.0), att_wxyz=(1.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValidationError):
        PoseSolveStats(mean_reproj_px=-0.1)
