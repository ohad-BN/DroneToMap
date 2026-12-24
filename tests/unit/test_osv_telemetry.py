"""Unit tests for d2m.osv.telemetry (Layer 1, M1.P2.1)."""
from __future__ import annotations

import struct

import numpy as np
import pytest

from d2m.osv.telemetry import decode_djmd_packet


def _enc_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _enc_msg(field_num: int, payload: bytes) -> bytes:
    return _enc_varint((field_num << 3) | 2) + _enc_varint(len(payload)) + payload


def _enc_var_field(field_num: int, val: int) -> bytes:
    return _enc_varint((field_num << 3) | 0) + _enc_varint(val)


def _enc_float(field_num: int, val: float) -> bytes:
    return _enc_varint((field_num << 3) | 5) + struct.pack("<f", val)


@pytest.mark.unit
def test_decode_djmd_packet_keeps_all_repeated_imu_quats() -> None:
    # Build minimal synthetic packet matching dvtm_AVATA360 field paths:
    # 3.1.1=frame, 3.1.2=t_us, 3.4.14.2.1-3=pos, 3.3.2.1.3.1-4 repeated 5 times
    f31 = _enc_msg(1, _enc_var_field(1, 42) + _enc_var_field(2, 1_400_000))
    f3414_2 = _enc_float(1, 10.0) + _enc_float(2, 2.0) + _enc_float(3, -3.5)
    f34 = _enc_msg(4, _enc_msg(14, _enc_msg(2, f3414_2)))

    imu_samples = b""
    for i in range(5):
        q = _enc_float(1, 1.0) + _enc_float(2, 0.0) + _enc_float(3, 0.0) + _enc_float(4, 0.01 * i)
        imu_samples += _enc_msg(1, _enc_msg(3, q))
    f33 = _enc_msg(3, _enc_msg(2, imu_samples))

    pkt = _enc_msg(3, f31 + f33 + f34)
    rec = decode_djmd_packet(pkt)
    assert rec is not None
    assert rec["frame"] == 42
    assert rec["t_us"] == 1_400_000
    assert (rec["east_m"], rec["north_m"], rec["up_m"]) == pytest.approx((2.0, 10.0, 3.5))
    assert rec["imu_quats_wxyz"].shape == (5, 4)
    assert np.isclose(rec["imu_quats_wxyz"][4, 3], 0.04, atol=1e-5)
