"""Unit & integration parity tests for M2.1.P1 hardware-accelerated .OSV extraction."""
from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from d2m.cli.osv_extract import build_parser
from d2m.osv.demux import (
    _extract_single_stream,
    build_ffmpeg_extract_cmd,
    probe_ffmpeg_cuda_hwaccel,
)


def test_build_ffmpeg_extract_cmd_cuda_flag_before_input(tmp_path: Path) -> None:
    osv = tmp_path / "clip.OSV"
    vf = tmp_path / "sel.vf"
    out = tmp_path / "seq_%06d.jpg"

    cmd_cpu = build_ffmpeg_extract_cmd(osv, 0, vf, out, hwaccel="none")
    assert "-hwaccel" not in cmd_cpu

    cmd_gpu = build_ffmpeg_extract_cmd(osv, 0, vf, out, hwaccel="cuda")
    assert "-hwaccel" in cmd_gpu
    hw_idx = cmd_gpu.index("-hwaccel")
    in_idx = cmd_gpu.index("-i")
    assert cmd_gpu[hw_idx + 1] == "cuda"
    assert hw_idx < in_idx

    with pytest.raises(ValueError, match="Unsupported hwaccel"):
        build_ffmpeg_extract_cmd(osv, 0, vf, out, hwaccel="invalid")


def test_extract_single_stream_falls_back_to_cpu_on_cuda_failure(tmp_path: Path) -> None:
    osv = tmp_path / "clip.OSV"
    osv.write_bytes(b"fake")
    out_dir = tmp_path / "front"
    work_dir = tmp_path / "work"
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        if "-hwaccel" in cmd:
            return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="cuda init error")
        # Simulate CPU retry writing the expected single frame
        out_pat = Path(cmd[-1])
        (out_pat.parent / "seq_000001.jpg").write_bytes(b"\xff\xd8\xff")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with patch("d2m.osv.demux.subprocess.run", side_effect=fake_run):
        paths = _extract_single_stream(
            osv, 0, [5], out_dir, work_dir, hwaccel="cuda"
        )

    # 10-bit download, 8-bit download, then CPU.
    assert len(calls) == 3
    assert "-hwaccel" in calls[0] and "-hwaccel" in calls[1]
    assert "-hwaccel" not in calls[2]
    assert paths == [out_dir / "frame_000005.jpg"]
    assert paths[0].is_file()


def test_osv_extract_cli_hwaccel_and_parallel_flags(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["extract", str(tmp_path / "a.OSV"), "--out", str(tmp_path / "out"), "--hwaccel", "cuda", "--no-parallel-streams"]
    )
    assert args.hwaccel == "cuda"
    assert args.parallel_streams is False


def test_probe_ffmpeg_cuda_hwaccel_runs_cleanly() -> None:
    res = probe_ffmpeg_cuda_hwaccel()
    assert isinstance(res, bool)
