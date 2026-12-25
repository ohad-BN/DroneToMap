"""Real .OSV M5 two-tier blindspot refinement integration test (Layer 4, M5.P6)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2  # type: ignore
import pytest

from d2m.bench.schema import load_benchmark

RUN_DIR = Path(r"C:\d2m_cache\runs\m5_slice_30s")


@pytest.mark.integration
def test_m5_slice_30s_blindspot_artifacts_valid() -> None:
    bench_path = RUN_DIR / "m5_benchmark.json"
    ab_path = RUN_DIR / "m5_ab_report.json"
    ply_path = RUN_DIR / "splat.ply"
    splat_path = RUN_DIR / "scene.splat"
    path_json = RUN_DIR / "path.json"
    eval_jpg = RUN_DIR / "eval_comparison.jpg"
    probes_jpg = RUN_DIR / "offpath_probes.jpg"
    repair_jpg = RUN_DIR / "tier2_repair_grid.jpg"

    required = [bench_path, ab_path, ply_path, splat_path, path_json, eval_jpg, probes_jpg, repair_jpg]
    if not all(p.exists() for p in required):
        pytest.skip(f"Run d2m-blindspots refine to create {RUN_DIR} artifacts first.")

    bench = load_benchmark(bench_path)
    assert bench.frame_count == 104
    assert bench.quality.psnr_onpath_db is not None and bench.quality.psnr_onpath_db >= 22.0
    assert bench.quality.ssim_onpath is not None and bench.quality.ssim_onpath >= 0.65
    assert bench.peak_vram_mb < 5500.0
    assert bench.gaussian_count is not None and bench.gaussian_count > 0
    assert bench.stage_times.blindspots_s >= 0.0

    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    assert ab["m4_base"] is not None
    assert ab["tier1"] is not None
    assert ab["tier1_tier2"] is not None
    assert ab["tier1"]["visdom_audit"]["pruned_low_vis"] == 0
    assert ab["tier1_tier2"]["blindspots"]["mean_hole_fraction"] < ab["m4_base"]["blindspots"]["mean_hole_fraction"]
    assert abs(ab["deltas"]["tier1_vs_m4_base"]["d_onpath_psnr_db"]) < 0.25
    assert ab["tier1_tier2"]["repair_meta"]["views_repaired"] >= 1

    with ply_path.open("rb") as fh:
        head = fh.read(4096)
    end_idx = head.index(b"end_header\n")
    header_txt = head[:end_idx].decode("ascii")
    assert "format binary_little_endian 1.0" in header_txt
    assert f"element vertex {bench.gaussian_count}" in header_txt

    assert splat_path.stat().st_size == bench.gaussian_count * 32

    path_data = json.loads(path_json.read_text(encoding="utf-8"))
    assert path_data["frame_count"] == 104

    for img_path in (eval_jpg, probes_jpg, repair_jpg):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        assert img is not None and img.ndim == 3 and img.shape[0] > 0 and img.shape[1] > 0 and img.shape[2] == 3
