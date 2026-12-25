"""Real .OSV dual-fisheye 3DGS training integration test (Layer 4, M4.P6)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2  # type: ignore
import pytest

from d2m.bench.schema import load_benchmark

RUN_DIR = Path(r"C:\d2m_cache\runs\m4_slice_30s")


@pytest.mark.integration
def test_m4_slice_30s_training_artifacts_valid() -> None:
    bench_path = RUN_DIR / "train_benchmark.json"
    summary_path = RUN_DIR / "train_summary.json"
    ply_path = RUN_DIR / "splat.ply"
    splat_path = RUN_DIR / "scene.splat"
    path_json = RUN_DIR / "path.json"
    comp_jpg = RUN_DIR / "eval_comparison.jpg"

    required = [bench_path, summary_path, ply_path, splat_path, path_json, comp_jpg]
    if not all(p.exists() for p in required):
        pytest.skip(f"Run d2m-train run to create {RUN_DIR} artifacts first.")

    bench = load_benchmark(bench_path)
    assert bench.frame_count == 104
    assert bench.quality.psnr_onpath_db is not None and bench.quality.psnr_onpath_db >= 20.0
    assert bench.quality.ssim_onpath is not None and bench.quality.ssim_onpath >= 0.65
    assert bench.peak_vram_mb < 5500.0
    assert bench.gaussian_count is not None and bench.gaussian_count > 0

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["train"]["opacity_resets_fired"] >= 1
    assert summary["train"]["train_loss_end"] < summary["train"]["train_loss_start"]
    assert summary["eval_summary"]["num_views"] == 20

    # Verify PLY header matches exported Gaussian count
    with ply_path.open("rb") as fh:
        head = fh.read(4096)
    end_idx = head.index(b"end_header\n")
    header_txt = head[:end_idx].decode("ascii")
    assert "format binary_little_endian 1.0" in header_txt
    assert f"element vertex {bench.gaussian_count}" in header_txt

    # Verify compact 32 B/Gaussian .splat size
    assert splat_path.stat().st_size == bench.gaussian_count * 32

    # Verify M8 trajectory path.json
    path_data = json.loads(path_json.read_text(encoding="utf-8"))
    assert path_data["frame_count"] == 104
    assert len(path_data["enu_origin_m"]) == 3
    assert path_data["total_length_m"] > 10.0
    ts = [f["t_s"] for f in path_data["frames"]]
    assert all(ts[i] < ts[i + 1] for i in range(len(ts) - 1))

    # Verify eval_comparison.jpg loads cleanly
    img = cv2.imread(str(comp_jpg), cv2.IMREAD_COLOR)
    assert img is not None and img.ndim == 3 and img.shape[0] > 0 and img.shape[1] > 0 and img.shape[2] == 3
