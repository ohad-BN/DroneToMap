"""Unit tests for d2m.osv.schema and protobuf_reader (M1.P1.2)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from d2m.osv.protobuf_reader import walk_protobuf
from d2m.osv.schema import (
    KeyframeEntry,
    OSVManifest,
    SourceFileInfo,
    StreamMap,
    load_manifest,
    save_manifest,
)


@pytest.mark.unit
def test_osv_manifest_roundtrip_and_defaults(tmp_path: Path) -> None:
    manifest = OSVManifest(
        source_files=[
            SourceFileInfo(
                file_name="DJI_0005.OSV",
                path=r"..\data\DJI_0005.OSV",
                size_bytes=123456,
                duration_s=30.0,
                fps_nominal=29.97,
                frame_count=899,
            )
        ],
        streams=StreamMap(front_video_idx=0, rear_video_idx=1, cam_meta_idx=2, cam_camd_idx=6),
        raw_frame_count=899,
        selected_count=1,
        keyframes=[
            KeyframeEntry(
                frame_idx=300,
                t_us=10_000_000,
                t_s=10.0,
                front_path="front/frame_000300.jpg",
                rear_path="rear/frame_000300.jpg",
                enu_pos_m=(1.0, 2.0, 1.5),
                att_wxyz=(1.0, 0.0, 0.0, 0.0),
                omega_p95_deg_s=12.3,
                selected=True,
            )
        ],
    )
    out = save_manifest(manifest, tmp_path / "manifest.json")
    loaded = load_manifest(out)
    assert loaded == manifest
    assert loaded.coords.frame == "ENU"
    assert loaded.coords.handedness == "right"


@pytest.mark.unit
def test_osv_manifest_rejects_nan_and_inf() -> None:
    with pytest.raises(ValidationError):
        KeyframeEntry(frame_idx=0, t_us=0, t_s=math.nan)
    with pytest.raises(ValidationError):
        KeyframeEntry(frame_idx=0, t_us=0, t_s=0.0, omega_max_deg_s=math.inf)


@pytest.mark.unit
def test_walk_protobuf_preserves_repeated_varints() -> None:
    # Field 1, wire type 0 (key=0x08), repeated 3 times: 10, 20, 30
    msg = bytes([0x08, 10, 0x08, 20, 0x08, 30])
    ok, entries = walk_protobuf(msg)
    assert ok is True
    assert entries == [(".1", 10), (".1", 20), (".1", 30)]
