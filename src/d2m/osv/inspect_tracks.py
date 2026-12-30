"""Read-only diagnostic inspector for .OSV djmd [2,3] and camd [6] tracks (M1.P1.1)."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from d2m.bench.probe_osv import probe_osv_file
from d2m.config import default_cache_dir
from d2m.osv.protobuf_reader import walk_protobuf


def _extract_raw_stream_packets(osv_path: Path, stream_idx: int, work_dir: Path, max_packets: int | None = None) -> list[bytes]:
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_bin = work_dir / f"stream_{stream_idx}.bin"
    try:
        cmd_ext = [
            "ffmpeg", "-v", "error", "-y", "-i", str(osv_path),
            "-map", f"0:{stream_idx}", "-c", "copy", "-f", "data", str(raw_bin),
        ]
        p_ext = subprocess.run(cmd_ext, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", timeout=120)
        if p_ext.returncode != 0 or not raw_bin.exists():
            raise RuntimeError(f"ffmpeg extract failed on stream {stream_idx}: {p_ext.stderr[-500:]}")

        cmd_sz = [
            "ffprobe", "-v", "error", "-select_streams", str(stream_idx),
            "-show_entries", "packet=size", "-of", "csv=p=0", str(osv_path),
        ]
        p_sz = subprocess.run(cmd_sz, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", timeout=60)
        if p_sz.returncode != 0:
            raise RuntimeError(f"ffprobe packet sizes failed on stream {stream_idx}: {p_sz.stderr[-500:]}")

        sizes = [int(x.split(",")[0]) for x in p_sz.stdout.split() if x.strip()]
        data = raw_bin.read_bytes()
        if sum(sizes) != len(data):
            raise RuntimeError(f"Stream {stream_idx}: packet sizes sum {sum(sizes)} != bytes {len(data)}")

        packets: list[bytes] = []
        offs = 0
        limit = len(sizes) if max_packets is None else min(len(sizes), max_packets)
        for sz in sizes[:limit]:
            packets.append(data[offs : offs + sz])
            offs += sz
        return packets
    finally:
        raw_bin.unlink(missing_ok=True)


def _summarize_djmd_packets(packets: list[bytes]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    imu_counts_per_pkt: list[int] = []
    sample_ok = 0
    for pkt in packets:
        ok, entries = walk_protobuf(pkt)
        if ok:
            sample_ok += 1
        c_imu = 0
        for path, _val in entries:
            counts[path] += 1
            if path == ".3.3.2.1.3.1":
                c_imu += 1
        imu_counts_per_pkt.append(c_imu)
    return {
        "packets_inspected": len(packets),
        "valid_protobuf_packets": sample_ok,
        "imu_field_3_3_2_1_3_1_per_packet": imu_counts_per_pkt[:10],
        "imu_field_3_3_2_1_3_1_max": max(imu_counts_per_pkt) if imu_counts_per_pkt else 0,
        "imu_field_3_3_2_1_3_1_min": min(imu_counts_per_pkt) if imu_counts_per_pkt else 0,
        "top_fields": dict(counts.most_common(40)),
        "sha256_first_5": [hashlib.sha256(p).hexdigest()[:16] for p in packets[:5]],
        "sizes_first_5": [len(p) for p in packets[:5]],
    }


def _summarize_camd_packets(packets: list[bytes]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for i, pkt in enumerate(packets):
        printable = "".join(chr(b) if 32 <= b < 127 else "." for b in pkt[:200])
        ok, entries = walk_protobuf(pkt)
        ascii_ratio = sum(1 for b in pkt if 32 <= b < 127 or b in (9, 10, 13)) / max(1, len(pkt))
        items.append(
            {
                "index": i,
                "size_bytes": len(pkt),
                "sha256_16": hashlib.sha256(pkt).hexdigest()[:16],
                "ascii_ratio": round(ascii_ratio, 3),
                "hex_head": pkt[:64].hex(),
                "printable_head": printable,
                "protobuf_valid": ok,
                "protobuf_field_count": len(entries),
                "protobuf_sample_fields": [
                    (p, (v.decode("utf-8", errors="replace")[:80] if isinstance(v, bytes) else v))
                    for p, v in entries[:25]
                ],
            }
        )
    return {"packet_count": len(packets), "packets": items}


def inspect_osv_tracks(osv_path: Path, work_dir: Path, *, sample_djmd: int = 30) -> dict[str, Any]:
    inv = probe_osv_file(osv_path)
    meta_indices = inv["cam_meta_indices"]
    camd_indices = inv["cam_camd_indices"]

    djmd_reports: dict[str, Any] = {}
    djmd_raw_samples: dict[int, list[bytes]] = {}
    for idx in meta_indices:
        pkts = _extract_raw_stream_packets(osv_path, idx, work_dir, max_packets=sample_djmd)
        djmd_raw_samples[idx] = pkts
        djmd_reports[str(idx)] = _summarize_djmd_packets(pkts)

    djmd_identical = False
    djmd_diff_count = 0
    if len(meta_indices) >= 2:
        a, b = djmd_raw_samples[meta_indices[0]], djmd_raw_samples[meta_indices[1]]
        n = min(len(a), len(b))
        djmd_diff_count = sum(1 for i in range(n) if a[i] != b[i])
        djmd_identical = (len(a) == len(b)) and (djmd_diff_count == 0)

    camd_reports: dict[str, Any] = {}
    for idx in camd_indices:
        pkts = _extract_raw_stream_packets(osv_path, idx, work_dir, max_packets=None)
        camd_reports[str(idx)] = _summarize_camd_packets(pkts)

    return {
        "file_name": osv_path.name,
        "duration_s": inv["duration_s"],
        "cam_meta_indices": meta_indices,
        "djmd_streams_identical_in_sample": djmd_identical,
        "djmd_diff_packets_in_sample": djmd_diff_count,
        "djmd": djmd_reports,
        "cam_camd_indices": camd_indices,
        "camd": camd_reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deep-dive inspector for OSV djmd & camd metadata tracks.")
    parser.add_argument("osv", type=Path, help="Path to .OSV file.")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON report path.")
    parser.add_argument("--work-dir", type=Path, default=default_cache_dir() / "tmp", help="Temp dir.")
    parser.add_argument("--sample", type=int, default=30, help="Number of djmd packets to inspect.")
    args = parser.parse_args(argv)

    report = inspect_osv_tracks(args.osv, args.work_dir, sample_djmd=args.sample)
    text = json.dumps(report, indent=2, default=str)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(f"File: {report['file_name']}")
    print(f"djmd indices: {report['cam_meta_indices']} | identical_in_sample={report['djmd_streams_identical_in_sample']} (diffs={report['djmd_diff_packets_in_sample']})")
    for idx, rep in report["djmd"].items():
        print(f"  djmd[{idx}]: valid_pb={rep['valid_protobuf_packets']}/{rep['packets_inspected']} | imu_3.3.2.1.3.1 per pkt: min={rep['imu_field_3_3_2_1_3_1_min']} max={rep['imu_field_3_3_2_1_3_1_max']} first10={rep['imu_field_3_3_2_1_3_1_per_packet']}")
    print(f"camd indices: {report['cam_camd_indices']}")
    for idx, rep in report["camd"].items():
        print(f"  camd[{idx}]: {rep['packet_count']} packets")
        for item in rep["packets"]:
            print(f"    pkt {item['index']}: {item['size_bytes']} B | ascii={item['ascii_ratio']} | pb_valid={item['protobuf_valid']} | fields={item['protobuf_field_count']} | head={item['printable_head'][:80]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
