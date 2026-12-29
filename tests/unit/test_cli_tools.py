"""Command-line tools that need no GPU, and the published API schema."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from d2m.cli import osv_extract, render_foveated, serve_api
from d2m.cli.train_gs import build_parser, cmd_run, resolve_run_defaults
from d2m.gs.native_engine import NATIVE_ITERS, NATIVE_MAX_SPLATS
from d2m.osv import inspect_tracks

pytestmark = pytest.mark.unit


def test_published_api_schema_is_current(tmp_path: Path) -> None:
    """docs/api/openapi.json is what the server serves. Refresh it with ``d2m-api openapi``."""
    out = tmp_path / "openapi.json"
    assert serve_api.main(["openapi", "--out", str(out)]) == 0
    published = Path(__file__).resolve().parents[2] / "docs" / "api" / "openapi.json"
    current, saved = (json.loads(p.read_text(encoding="utf-8")) for p in (out, published))
    assert set(current["paths"]) == set(saved["paths"])
    assert set(current["components"]["schemas"]) == set(saved["components"]["schemas"])


@pytest.mark.parametrize(
    ("main", "argv"),
    [
        (serve_api.main, ["serve", "--log-level", "loud"]),
        (render_foveated.main, ["bench"]),
        (osv_extract.main, ["extract", "flight.OSV"]),
        (osv_extract.main, []),
    ],
)
def test_wrong_usage_exits_with_code_2(main, argv: list[str], capsys) -> None:
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_resolution_argument() -> None:
    assert render_foveated._parse_res("1920X1080") == (1920, 1080)
    with pytest.raises(argparse.ArgumentTypeError):
        render_foveated._parse_res("1080p")


def test_render_benchmark_prints_every_mode(monkeypatch, capsys) -> None:
    mode = {"fps_median": 200.0, "fps_p1": 150.0, "frame_time_ms_median": 5.0, "speedup_vs_off": 1.0}
    report = {
        "gaussian_count": 1000, "peak_vram_mb": 512.0, "comparison_image_path": "a.jpg", "benchmark_json": "b.json",
        "resolutions": {"1920x1080": {
            "off": {**mode, "foveal_psnr_db": None, "periph_psnr_db": None},
            "balanced": {**mode, "foveal_psnr_db": 45.0, "periph_psnr_db": 33.0},
            "aggressive": {**mode, "foveal_psnr_db": 44.0, "periph_psnr_db": 30.0},
        }},
    }
    calls: list[tuple] = []
    monkeypatch.setattr(render_foveated, "run_flythrough_benchmark", lambda *a, **k: calls.append((a, k)) or report)
    assert render_foveated.main(["bench", "--ply", "s.ply", "--path", "p.json", "--out", "o", "--frames", "10"]) == 0
    assert calls[0][1]["num_frames"] == 10
    text = capsys.readouterr().out
    assert "1000 GS" in text and "45.00 dB" in text and "aggressive" in text


def test_track_inspector_compares_both_metadata_streams(tmp_path: Path, monkeypatch, capsys) -> None:
    packets = {2: [b"\x08\x01", b"\x08\x02"], 3: [b"\x08\x01", b"\x08\x07"], 6: [b"ftypisom"]}
    monkeypatch.setattr(
        inspect_tracks, "probe_osv_file",
        lambda path: {"cam_meta_indices": [2, 3], "cam_camd_indices": [6], "duration_s": 1.0},
    )
    monkeypatch.setattr(
        inspect_tracks, "_extract_raw_stream_packets", lambda path, idx, work, max_packets=None: packets[idx]
    )
    out = tmp_path / "report.json"
    assert inspect_tracks.main(["flight.OSV", "--out", str(out), "--work-dir", str(tmp_path)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["djmd_streams_identical_in_sample"] is False
    assert report["djmd_diff_packets_in_sample"] == 1
    assert report["djmd"]["2"]["valid_protobuf_packets"] == 2
    assert report["camd"]["6"]["packets"][0]["printable_head"] == "ftypisom"
    assert "flight.OSV" in capsys.readouterr().out


def _train_args(*extra: str) -> argparse.Namespace:
    return build_parser().parse_args(["run", "manifest.json", "--poses", "poses.json", "--out", "out", *extra])


def test_native_engine_defaults_and_overrides() -> None:
    native = resolve_run_defaults(_train_args("--engine", "native", "--camera-mode", "single_lens"))
    assert (native["iters"], native["max_gaussians"]) == (NATIVE_ITERS, NATIVE_MAX_SPLATS)
    chosen = resolve_run_defaults(_train_args("--engine", "native", "--iters", "500", "--max-gaussians", "9"))
    assert (chosen["iters"], chosen["max_gaussians"]) == (500, 9)
    assert _train_args().engine == "python"


def test_missing_input_is_an_error_not_an_empty_model(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        cmd_run(_train_args("--engine", "native", "--camera-mode", "single_lens"))
