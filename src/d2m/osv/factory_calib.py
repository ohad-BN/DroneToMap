"""Factory lens calibration (``PanoDewarpParams``) stored in the DJI Avata 360 ``.OSV`` metadata track.

Sample 0 of either ``djmd`` stream carries one entry per lens at ``2.5.4`` (master = video stream 0 = top)
and ``2.5.3`` (slave = video stream 1 = bottom). Field meanings follow the public notes of Spirula Studio.
"""
from __future__ import annotations

import math
import struct
import subprocess
from pathlib import Path

from d2m.osv.protobuf_reader import read_varint
from d2m.osv.schema import FactoryLensParams

_ENTRY_BY_ROLE = {"top": 4, "bottom": 3}
_K_FIELDS = (5, 6, 7, 8, 15)


def _fields(buf: bytes) -> dict[int, float | int | bytes]:
    """Split one protobuf message into its first value per field number (floats for 32-bit fields)."""
    out: dict[int, float | int | bytes] = {}
    i = 0
    while i < len(buf):
        key, i = read_varint(buf, i)
        num, wire = key >> 3, key & 7
        val: float | int | bytes
        if wire == 0:
            val, i = read_varint(buf, i)
        elif wire in (1, 5):
            n = 8 if wire == 1 else 4
            if i + n > len(buf):
                raise ValueError("Truncated protobuf field")
            val = struct.unpack("<d" if wire == 1 else "<f", buf[i : i + n])[0]
            i += n
        elif wire == 2:
            n, i = read_varint(buf, i)
            if i + n > len(buf):
                raise ValueError("Truncated protobuf field")
            val = buf[i : i + n]
            i += n
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        out.setdefault(num, val)
    return out


def _sub(msg: dict[int, float | int | bytes], num: int) -> dict[int, float | int | bytes]:
    val = msg.get(num)
    if not isinstance(val, bytes):
        raise ValueError(f"Missing protobuf message field {num}")
    return _fields(val)


def _parse_lens(entry: dict[int, float | int | bytes]) -> FactoryLensParams:
    def num(field: int, default: float | None = None) -> float:
        val = entry.get(field, default)
        if val is None or isinstance(val, bytes):
            raise ValueError(f"Missing lens field {field}")
        return float(val)

    if num(9, 0.0) != 0.0:
        raise ValueError("Unified-sphere lens (xi != 0) is not supported")
    p_raw = entry.get(20, b"\0" * 8)
    if not isinstance(p_raw, bytes) or len(p_raw) != 8:
        raise ValueError("Unexpected tangential coefficients")
    p1, p2 = struct.unpack("<2f", p_raw)
    lens = FactoryLensParams(
        width=int(num(10)), height=int(num(11)),
        fx=num(1), fy=num(2), cx=num(3), cy=num(4),
        k=tuple(num(f, 0.0) for f in _K_FIELDS),  # type: ignore[arg-type]
        p=(p1, p2),
    )
    # An unrelated message with the same field numbers must not pass as a lens.
    w, h = lens.width, lens.height
    theta = math.radians(95.0)
    edge = lens.fx * theta * (1.0 + sum(c * theta ** (2 * i + 2) for i, c in enumerate(lens.k)))
    if (
        abs(lens.fx / lens.fy - 1.0) > 0.02
        or abs(lens.cx - w / 2) > 0.05 * w
        or abs(lens.cy - h / 2) > 0.05 * h
        or not 0.4 * w < edge < 0.6 * w
    ):
        raise ValueError(f"Implausible lens parameters: {lens}")
    return lens


def parse_factory_calibration(first_djmd_packet: bytes) -> tuple[FactoryLensParams, FactoryLensParams] | None:
    """Return ``(top, bottom)`` lens parameters, or None if the packet does not hold a valid pair."""
    try:
        table = _sub(_sub(_fields(first_djmd_packet), 2), 5)
        return (
            _parse_lens(_sub(table, _ENTRY_BY_ROLE["top"])),
            _parse_lens(_sub(table, _ENTRY_BY_ROLE["bottom"])),
        )
    except (ValueError, IndexError, ZeroDivisionError):
        return None


def read_factory_calibration(
    osv_path: Path | str, meta_stream_idx: int, *, ffmpeg_bin: str = "ffmpeg"
) -> tuple[FactoryLensParams, FactoryLensParams] | None:
    """Read the factory calibration of both lenses from an ``.OSV`` file (None if unavailable)."""
    cmd = [
        ffmpeg_bin, "-v", "error", "-i", str(osv_path), "-map", f"0:{meta_stream_idx}",
        "-c", "copy", "-frames:d", "1", "-f", "data", "-",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_factory_calibration(proc.stdout) if proc.returncode == 0 else None
