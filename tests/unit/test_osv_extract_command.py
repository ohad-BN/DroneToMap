"""``osv-extract``: from telemetry rows to a manifest and report, with ffmpeg replaced by a stub."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from d2m.cli import osv_extract
from d2m.osv.coords import detect_height_drift
from d2m.osv.report import generate_diagnostic_plots
from d2m.osv.schema import load_manifest

pytestmark = pytest.mark.unit

FRAMES = 30  # in each file
FPS = 10.0


def _row(frame: int) -> dict[str, Any]:
    """Flying east at 1 m/s; frames 11 and 12 turn too fast to be sharp."""
    t = (frame - 1) / FPS
    fast = frame in (11, 12)
    return {
        "frame": frame, "t_us": int(t * 1e6), "t_s": t, "iso": 100, "alt_abs": 50.0,
        "east_m": t, "north_m": 0.0, "up_m": 2.0, "vel_e": 1.0, "vel_n": 0.0, "vel_u": 0.0,
        "att_w": 1.0, "att_x": 0.0, "att_y": 0.0, "att_z": 0.0,
        "omega_max_deg_s": 300.0 if fast else 5.0, "omega_mean_deg_s": 5.0, "omega_p95_deg_s": 250.0 if fast else 5.0,
        "imu_samples": 4, "gps_present": False, "vetoed": False, "keyframe_selected": False,
    }


@pytest.fixture
def recordings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[list[Path], list[tuple[str, list[int]]]]:
    paths = [tmp_path / "a.OSV", tmp_path / "b.OSV"]
    for p in paths:
        p.write_bytes(b"video")
    monkeypatch.setenv("D2M_CACHE_DIR", str(tmp_path / "cache"))
    stream = {"index": 0, "r_frame_rate": "10/1", "nb_frames": str(FRAMES)}
    inventory = {
        "streams": [stream], "video_fisheye_indices": [0, 1], "cam_meta_indices": [2, 3], "cam_camd_indices": [],
        "size_bytes": 5, "size_mb": 0.0, "duration_s": FRAMES / FPS, "anomalies": [],
    }

    def telemetry(osv_paths: list[Path], work: Path, *, out_imu_npz: Path | None = None) -> dict[str, Any]:
        rows = [_row(i + 1) for i in range(FRAMES * len(osv_paths))]
        columns = ([r[k] for r in rows] for k in ("t_s", "east_m", "north_m", "up_m"))
        drift = detect_height_drift(*(np.array(c) for c in columns)).model_dump()
        return {
            "rows": rows, "frame_count": len(rows), "imu_est_rate_hz": 4000.0, "imu_total_samples": 4 * len(rows),
            "height_drift": drift,
        }

    demuxed: list[tuple[str, list[int]]] = []

    def demux(path: Path, frames: list[int], *args: Any, **kwargs: Any) -> dict[str, dict[int, str]]:
        demuxed.append((path.name, list(frames)))
        return {
            f"{side}_paths": {f: f"{side}/{path.stem}_{f}.jpg" for f in frames} for side in ("front", "rear")
        }

    monkeypatch.setattr(osv_extract, "probe_osv_file", lambda p: inventory)
    monkeypatch.setattr(osv_extract, "extract_telemetry_multi", telemetry)
    monkeypatch.setattr(osv_extract, "extract_dual_fisheye_keyframes", demux)
    monkeypatch.setattr(osv_extract, "read_factory_calibration", lambda path, stream: None)
    return paths, demuxed


def test_extract_writes_a_manifest_of_sharp_well_spaced_frames(recordings, tmp_path: Path, capsys) -> None:
    (path, _), demuxed = recordings
    out = tmp_path / "clip"
    assert osv_extract.main(["extract", str(path), "--out", str(out), "--start", "0.5", "--end", "2.5", "--no-plots"]) == 0
    manifest = load_manifest(out / "manifest.json")
    frames = [k.frame_idx for k in manifest.keyframes]
    assert demuxed == [("a.OSV", frames)]
    assert manifest.selected_count == len(frames) >= 4
    assert not {11, 12} & set(frames)
    assert all(0.5 <= k.t_s <= 2.5 for k in manifest.keyframes)
    east = [k.enu_pos_m[0] for k in manifest.keyframes]
    assert all(b - a >= 0.5 - 1e-9 for a, b in zip(east, east[1:]))
    assert manifest.keyframes[0].front_path == f"front/a_{frames[0]}.jpg"
    assert manifest.calibration.source == "uncalibrated"
    with open(out / "telemetry.csv", encoding="utf-8") as f:
        assert sum(r["keyframe_selected"] == "True" for r in csv.DictReader(f)) == len(frames)
    assert f"**`{len(frames)}`**" in (out / "inspection_report.md").read_text(encoding="utf-8")
    assert "extract complete" in capsys.readouterr().out


def test_extract_takes_each_frame_from_its_own_file(recordings, tmp_path: Path) -> None:
    paths, demuxed = recordings
    assert osv_extract.main(["extract", *map(str, paths), "--out", str(tmp_path / "clip"), "--no-plots"]) == 0
    assert [name for name, _ in demuxed] == ["a.OSV", "b.OSV"]
    assert all(1 <= f <= FRAMES for _, frames in demuxed for f in frames)
    for k in load_manifest(tmp_path / "clip" / "manifest.json").keyframes:
        file, local = ("a", k.frame_idx) if k.frame_idx <= FRAMES else ("b", k.frame_idx - FRAMES)
        assert k.rear_path == f"rear/{file}_{local}.jpg"


def test_extract_refuses_an_empty_window(recordings, tmp_path: Path) -> None:
    (path, _), _ = recordings
    with pytest.raises(RuntimeError, match="No keyframes"):
        osv_extract.main(["extract", str(path), "--out", str(tmp_path / "clip"), "--start", "100", "--end", "101"])


def test_inspect_reports_every_file(recordings, tmp_path: Path, capsys) -> None:
    paths, _ = recordings
    out = tmp_path / "inspect.json"
    assert osv_extract.main(["inspect", *map(str, paths), "--json-out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["file_count"] == 2
    assert report["files"][1]["fps_nominal"] == FPS
    assert "4000.0 Hz" in capsys.readouterr().out


def test_diagnostic_plots(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    saved = generate_diagnostic_plots([_row(i + 1) for i in range(20)], tmp_path)
    assert len(saved) == 3
    assert all((tmp_path / p).stat().st_size > 1000 for p in saved)
