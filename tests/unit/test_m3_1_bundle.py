"""Unit tests for M3.1 Scene Bundle Contract, frames_index.json & d2m-bundle CLI."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from d2m.bundle import (
    FrameEntry,
    SceneBundle,
    build_and_write_bundle,
    load_and_validate_bundle,
    validate_safe_rel_path,
)
from d2m.cli.bundle import main as bundle_cli_main


def _write_fake_run(run_dir: Path, *, with_skybox: bool = False) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "splat.ply").write_bytes(b"ply\nformat binary_little_endian 1.0\nend_header\n")
    if with_skybox:
        (run_dir / "skybox.npz").write_bytes(b"npz")
    path_payload = {
        "schema_version": "1.0",
        "enu_origin_m": [1.0, 2.0, 3.0],
        "frame_count": 2,
        "duration_s": 0.5,
        "total_length_m": 1.0,
        "frames": [
            {"frame_idx": 10, "t_s": 0.0, "pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]},
            {"frame_idx": 20, "t_s": 0.5, "pos": [1.0, 0.0, 0.0], "quat_wxyz": [0.70710678, 0.0, 0.0, 0.70710678]},
        ],
    }
    (run_dir / "path.json").write_text(json.dumps(path_payload), encoding="utf-8")


@pytest.mark.unit
def test_safe_rel_path_rejects_traversal_and_absolute() -> None:
    assert validate_safe_rel_path("front/frame_0001.jpg") == "front/frame_0001.jpg"
    assert validate_safe_rel_path(None) is None
    for bad in ("../secret.txt", "a/../b.json", "/etc/passwd", r"C:\secret\a.ply", "a\x00b.json"):
        with pytest.raises(ValueError):
            validate_safe_rel_path(bad)


@pytest.mark.unit
def test_frame_entry_rejects_non_unit_quat_and_nan() -> None:
    with pytest.raises(ValidationError):
        FrameEntry(
            frame_id="000001",
            frame_idx=1,
            t_s=0.1,
            pos=[0.0, 0.0, 0.0],
            quat_wxyz=[2.0, 0.0, 0.0, 0.0],
        )
    with pytest.raises(ValidationError):
        FrameEntry(
            frame_id="000001",
            frame_idx=1,
            t_s=0.1,
            pos=[float("nan"), 0.0, 0.0],
            quat_wxyz=[1.0, 0.0, 0.0, 0.0],
        )


@pytest.mark.unit
def test_build_and_validate_devenav_bundle_with_poses_and_manifest(tmp_path: Path) -> None:
    ext_dir = tmp_path / "extracted"
    ext_dir.mkdir(parents=True)
    manifest = {
        "keyframes": [
            {"frame_idx": 10, "front_path": "front/frame_000010.jpg", "rear_path": "rear/frame_000010.jpg"},
            {"frame_idx": 20, "front_path": "front/frame_000020.jpg", "rear_path": "rear/frame_000020.jpg"},
        ]
    }
    manifest_path = ext_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    poses = {
        "enu_origin_m": [10.0, 20.0, 30.0],
        "source_manifest": str(manifest_path),
        "top_lens": {"f": 278.0, "cx": 512.0, "cy": 512.0},
        "bottom_lens": {"f": 276.0, "cx": 512.0, "cy": 512.0},
        "top_extrinsic": {"R_cam_from_body_3x3": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
        "bottom_extrinsic": {"R_cam_from_body_3x3": [[-1, 0, 0], [0, 1, 0], [0, 0, -1]]},
        "poses": [
            {"frame_idx": 10, "t_s": 0.0, "local_pos_m": [0.0, 0.0, 0.0], "att_wxyz": [1.0, 0.0, 0.0, 0.0]},
            {"frame_idx": 20, "t_s": 0.5, "local_pos_m": [1.0, 0.0, 0.0], "att_wxyz": [0.0, 0.0, 0.0, 1.0]},
        ],
    }
    run_dir = tmp_path / "run_devenav"
    _write_fake_run(run_dir, with_skybox=True)

    bundle, f_idx = build_and_write_bundle(
        run_dir,
        engine="devenav",
        pose_manifest=poses,
        manifest_path=manifest_path,
    )
    assert isinstance(bundle, SceneBundle)
    assert bundle.engine == "devenav"
    assert bundle.skybox_path == "skybox.npz"
    assert f_idx is not None and f_idx.frame_count == 2
    assert f_idx.rig_extrinsics is not None
    assert f_idx.frames[0].rel_front == "front/frame_000010.jpg"

    res = load_and_validate_bundle(run_dir)
    assert res.valid is True
    assert res.errors == []


@pytest.mark.unit
def test_cli_backfill_and_validate_roundtrip(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_cli"
    _write_fake_run(run_dir)

    rc = bundle_cli_main(["backfill", str(run_dir), "--engine", "d2m_v1"])
    assert rc == 0
    assert (run_dir / "scene_bundle.json").is_file()
    assert (run_dir / "frames_index.json").is_file()

    rc_val = bundle_cli_main(["validate", str(run_dir)])
    assert rc_val == 0

    # Break referenced file and verify validate fails
    (run_dir / "splat.ply").unlink()
    assert bundle_cli_main(["validate", str(run_dir)]) == 1
