"""Unit tests for d2m.osv.demux (Layer 1, M1.P4.1)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from d2m.osv.demux import (
    build_ffmpeg_extract_cmd,
    build_select_filter,
    filter_osv_inputs,
)


@pytest.mark.unit
def test_build_select_filter_converts_1based_to_0based_and_resizes() -> None:
    vf = build_select_filter([1, 10, 5, 10], resize=1920)
    assert vf == "select='eq(n\\,0)+eq(n\\,4)+eq(n\\,9)',scale=1920:1920:flags=lanczos"


@pytest.mark.unit
def test_build_select_filter_groups_long_lists_and_keeps_every_frame() -> None:
    frames = list(range(3, 3000, 7))
    vf = build_select_filter(frames)
    assert [int(n) + 1 for n in re.findall(r"eq\(n\\,(\d+)\)", vf)] == frames
    assert vf.count("(eq(") == -(-len(frames) // 32)


@pytest.mark.unit
def test_gpu_path_downloads_after_selection_and_stops_at_last_frame() -> None:
    vf = build_select_filter([1, 5], resize=1920, gpu_format="p010le")
    assert vf.index("select") < vf.index("hwdownload") < vf.index("scale")
    cmd = build_ffmpeg_extract_cmd(
        Path("a.OSV"), 0, Path("s.vf"), Path("o_%d.jpg"), hwaccel="cuda", frame_count=2
    )
    assert cmd[cmd.index("-hwaccel_output_format") + 1] == "cuda"
    assert cmd[cmd.index("-frames:v") + 1] == "2"


@pytest.mark.unit
def test_build_select_filter_rejects_empty() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        build_select_filter([])


@pytest.mark.unit
@pytest.mark.parametrize("legacy", [False, True])
def test_build_ffmpeg_extract_cmd_uses_filter_script_and_no_stitching(legacy: bool) -> None:
    cmd = build_ffmpeg_extract_cmd(
        Path(r"C:\data\flight.OSV"),
        stream_idx=1,
        filter_script_path=Path(r"C:\d2m_cache\tmp\s1.vf"),
        out_pattern=Path(r"C:\d2m_cache\tmp\seq_%06d.jpg"),
        image_format="jpg",
        legacy_options=legacy,
    )
    assert ("-filter_script:v" if legacy else "-/filter:v") in cmd
    assert ("-vsync" if legacy else "-fps_mode") in cmd
    assert "0:1" in cmd
    assert "-q:v" in cmd and "2" in cmd
    assert "v360" not in " ".join(cmd)


@pytest.mark.unit
def test_build_ffmpeg_extract_cmd_png_omits_qscale() -> None:
    cmd = build_ffmpeg_extract_cmd(
        Path("a.OSV"), 0, Path("s.vf"), Path("seq_%06d.png"), image_format="png"
    )
    assert "-q:v" not in cmd


@pytest.mark.unit
def test_filter_osv_inputs_skips_macos_sidecars(tmp_path: Path) -> None:
    real = tmp_path / "DJI_0005.OSV"
    junk = tmp_path / "._DJI_0005.OSV"
    real.write_bytes(b"ok")
    junk.write_bytes(b"junk")
    assert filter_osv_inputs([junk, real, real]) == [real]
