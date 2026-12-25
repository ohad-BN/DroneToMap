"""Real m5_slice_30s CUDA foveated renderer integration test (Layer 4, M6.P6)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2  # type: ignore
import pytest

from d2m.bench.schema import load_benchmark

RUN_DIR = Path(r"C:\d2m_cache\runs\m6_slice_30s")


@pytest.mark.integration
def test_m6_slice_30s_foveated_artifacts_valid() -> None:
    bench_path = RUN_DIR / "m6_benchmark.json"
    report_path = RUN_DIR / "m6_render_report.json"
    grid_path = RUN_DIR / "foveated_ab_comparison.jpg"

    if not all(p.exists() for p in (bench_path, report_path, grid_path)):
        pytest.skip(f"Run d2m-render bench to create {RUN_DIR} artifacts first.")

    bench = load_benchmark(bench_path)
    assert bench.render.foveated_enabled is True
    assert bench.render.fps_median is not None and bench.render.fps_median >= 60.0
    assert bench.render.fps_p1 is not None and bench.render.fps_p1 >= 60.0
    assert bench.render.foveal_psnr_db is not None and bench.render.foveal_psnr_db >= 38.0
    assert bench.peak_vram_mb < 3500.0

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["gaussian_count"] == 425510
    assert report["peak_vram_mb"] < 3500.0
    assert "1280x720" in report["resolutions"]
    assert "1920x1080" in report["resolutions"]

    hi = report["resolutions"]["1920x1080"]
    assert hi["balanced"]["foveal_psnr_db"] >= 38.0
    assert hi["balanced"]["fps_median"] >= 60.0
    assert hi["aggressive"]["speedup_vs_off"] >= 1.5

    img = cv2.imread(str(grid_path), cv2.IMREAD_COLOR)
    assert img is not None and img.ndim == 3 and img.shape[0] > 0 and img.shape[1] > 0 and img.shape[2] == 3
