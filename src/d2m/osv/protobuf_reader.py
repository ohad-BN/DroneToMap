"""Schema-less protobuf wire walker for unencrypted DJI .OSV metadata tracks."""
from __future__ import annotations

import struct
from typing import Any


def read_varint(buf: bytes, idx: int) -> tuple[int, int]:
    """Decode an unsigned base-128 varint starting at *idx*."""
    result = 0
    shift = 0
    while True:
        byte = buf[idx]
        idx += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return result, idx
        if shift > 70:
            raise ValueError("Varint exceeds 70 bits")


def walk_protobuf(
    buf: bytes,
    *,
    depth: int = 0,
    max_depth: int = 8,
    path: str = "",
    out: list[tuple[str, Any]] | None = None,
) -> tuple[bool, list[tuple[str, Any]]]:
    """Recursively walk a protobuf message into ``(field_path, value)`` pairs.

    Preserves **all repeated field occurrences** (critical for ~134 IMU quats/frame).
    Returns ``(ok, entries)`` where ``ok=False`` indicates invalid wire framing.
    """
    entries: list[tuple[str, Any]] = out if out is not None else []
    idx = 0
    length = len(buf)
    try:
        while idx < length:
            key, idx = read_varint(buf, idx)
            field_num, wire_type = key >> 3, key & 0x7
            if field_num == 0:
                return False, entries
            field_path = f"{path}.{field_num}"

            if wire_type == 0:  # varint
                val, idx = read_varint(buf, idx)
                entries.append((field_path, val))
            elif wire_type == 1:  # 64-bit float/double
                if idx + 8 > length:
                    return False, entries
                val = struct.unpack("<d", buf[idx : idx + 8])[0]
                entries.append((field_path, val))
                idx += 8
            elif wire_type == 5:  # 32-bit float
                if idx + 4 > length:
                    return False, entries
                val = struct.unpack("<f", buf[idx : idx + 4])[0]
                entries.append((field_path, val))
                idx += 4
            elif wire_type == 2:  # length-delimited (nested message, string, bytes)
                size, idx = read_varint(buf, idx)
                end = idx + size
                if end > length:
                    return False, entries
                sub = buf[idx:end]
                idx = end
                if depth < max_depth and size > 0:
                    sub_entries: list[tuple[str, Any]] = []
                    ok, sub_entries = walk_protobuf(
                        sub, depth=depth + 1, max_depth=max_depth, path=field_path, out=sub_entries
                    )
                    if ok and sub_entries:
                        entries.extend(sub_entries)
                    else:
                        entries.append((field_path, sub))
                else:
                    entries.append((field_path, sub))
            else:
                return False, entries
        return True, entries
    except (IndexError, struct.error, ValueError):
        return False, entries
