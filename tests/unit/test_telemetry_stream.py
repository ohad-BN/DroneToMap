"""Flight telemetry of a whole recording: timing, angular velocity, axes and joining several files."""
from __future__ import annotations

import csv
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from d2m.osv import telemetry
from d2m.osv.telemetry import TELEMETRY_CSV_COLUMNS, decode_djmd_packet, extract_telemetry, extract_telemetry_multi

pytestmark = pytest.mark.unit

FRAME_US = 33_333
SAMPLES = 20
RATE_DEG_S = 90.0


def _varint(v: int) -> bytes:
    out = bytearray()
    while v > 0x7F:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    return bytes([*out, v])


def _message(field: int, body: bytes) -> bytes:
    return _varint(field << 3 | 2) + _varint(len(body)) + body


def _integer(field: int, v: int) -> bytes:
    return _varint(field << 3) + _varint(v)


def _floats(*values: float) -> bytes:
    return b"".join(_varint(i << 3 | 5) + struct.pack("<f", v) for i, v in enumerate(values, 1))


def _packet(frame: int, t0_us: int = 5_000_000) -> bytes:
    """One video frame: moving north at 3 m/s while turning about the vertical axis at RATE_DEG_S."""
    time = _message(1, _integer(1, frame) + _integer(2, t0_us + frame * FRAME_US))
    imu = b""
    for i in range(SAMPLES):
        half = math.radians(RATE_DEG_S) * (frame + i / SAMPLES) * FRAME_US * 1e-6 / 2
        imu += _message(1, _message(3, _floats(math.cos(half), 0.0, 0.0, math.sin(half))))
    seconds = frame * FRAME_US * 1e-6
    position = _message(2, _floats(3.0 * seconds, 0.0, -1.5))
    velocity = _message(3, _floats(3.0, 0.0, 0.0))
    attitude = _message(4, _floats(2.0, 0.0, 0.0, 0.0))
    state = _message(4, _message(14, position + velocity + attitude))
    return _message(3, time + _message(3, _message(2, imu)) + state)


@pytest.fixture
def recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Serves packets instead of running ffmpeg; one unreadable packet sits among the valid ones."""

    def install(packets: list[bytes]) -> Path:
        inventory: dict[str, Any] = {"cam_meta_indices": [2, 3], "duration_s": 10 * FRAME_US * 1e-6}
        monkeypatch.setattr(telemetry, "probe_osv_file", lambda path: inventory)
        monkeypatch.setattr(
            telemetry, "_extract_stream_bytes_and_sizes",
            lambda path, idx, work: (b"".join(packets), [len(p) for p in packets]),
        )
        return tmp_path / "flight.OSV"

    return install


def test_timing_rate_and_axes(recording, tmp_path: Path) -> None:
    path = recording([_packet(i) for i in range(5)] + [b"\xff\xff"] + [_packet(i) for i in range(5, 10)])
    tel = extract_telemetry(path, tmp_path, out_csv=tmp_path / "t.csv", out_imu_npz=tmp_path / "imu.npz")
    assert tel["frame_count"] == 10
    assert tel["imu_total_samples"] == 10 * SAMPLES
    assert tel["imu_est_rate_hz"] == pytest.approx(SAMPLES * 1e6 / FRAME_US, rel=0.01)
    last = tel["rows"][-1]
    assert last["t_s"] == pytest.approx(9 * FRAME_US * 1e-6)
    # DJI reports north, east, down-positive height; the project uses east, north, up.
    assert (last["east_m"], last["north_m"], last["up_m"]) == pytest.approx((0.0, 0.9, 1.5), abs=1e-3)
    assert (last["vel_e"], last["vel_n"]) == pytest.approx((0.0, 3.0))
    assert last["att_w"] == pytest.approx(1.0)  # normalised
    for row in tel["rows"]:
        assert row["omega_mean_deg_s"] == pytest.approx(RATE_DEG_S, rel=0.02)

    with open(tmp_path / "t.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == TELEMETRY_CSV_COLUMNS and len(rows) == 10
    with np.load(tmp_path / "imu.npz") as imu:
        assert imu["quats_wxyz"].shape == (200, 4)
        assert (np.diff(imu["t_us"]) > 0).all()


def test_joins_files_onto_one_timeline(recording, tmp_path: Path) -> None:
    path = recording([_packet(i) for i in range(10)])
    tel = extract_telemetry_multi([path, path], tmp_path, out_csv=tmp_path / "t.csv", out_imu_npz=tmp_path / "i.npz")
    times = [r["t_s"] for r in tel["rows"]]
    assert len(times) == 20 and times == sorted(times)
    assert times[10] == pytest.approx(10 * FRAME_US * 1e-6, abs=1e-5)  # the second file starts where the first ends
    assert (np.diff(tel["imu_t_us"]) > 0).all()
    assert (tmp_path / "t.csv").is_file() and (tmp_path / "i.npz").is_file()
    assert extract_telemetry_multi([path], tmp_path)["frame_count"] == 10


def test_unusable_recordings_are_reported(recording, tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="No valid per-frame telemetry"):
        extract_telemetry(recording([b"\xff\xff"]), tmp_path)
    monkeypatch.setattr(telemetry, "probe_osv_file", lambda path: {"cam_meta_indices": []})
    with pytest.raises(RuntimeError, match="No djmd"):
        extract_telemetry(tmp_path / "flight.OSV", tmp_path)


def test_packet_without_position_keeps_its_time() -> None:
    record = decode_djmd_packet(_message(3, _message(1, _integer(1, 7) + _integer(2, 99))))
    assert record is not None
    assert (record["frame"], record["t_us"], record["east_m"], record["att_w"]) == (7, 99, None, None)
    assert record["imu_quats_wxyz"].shape == (0, 4)
