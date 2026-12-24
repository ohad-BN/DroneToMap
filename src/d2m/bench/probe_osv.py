"""Automated ffprobe inventory tool for raw DJI .OSV files (M0.P4.1)."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


def parse_ffprobe_payload(file_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Classify streams from an ffprobe JSON payload into a canonical inventory entry."""
    fmt = payload.get("format") or {}
    streams = payload.get("streams") or []

    video_fisheye_indices: list[int] = []
    cam_meta_indices: list[int] = []
    cam_dbgi_indices: list[int] = []
    cam_camd_indices: list[int] = []
    thumbnail_indices: list[int] = []
    stream_summaries: list[dict[str, Any]] = []

    for s in streams:
        idx = int(s.get("index", -1))
        codec_type = str(s.get("codec_type", ""))
        codec_name = str(s.get("codec_name", ""))
        codec_tag = str(s.get("codec_tag_string", ""))
        tags = s.get("tags") or {}
        handler = str(tags.get("handler_name", ""))
        width = s.get("width")
        height = s.get("height")
        r_frame_rate = s.get("r_frame_rate")
        nb_frames_raw = s.get("nb_frames")
        nb_frames = int(nb_frames_raw) if isinstance(nb_frames_raw, str) and nb_frames_raw.isdigit() else (
            int(nb_frames_raw) if isinstance(nb_frames_raw, int) else None
        )

        if codec_type == "video" and codec_name == "hevc":
            video_fisheye_indices.append(idx)
        elif codec_type == "video" and codec_name == "mjpeg":
            thumbnail_indices.append(idx)
        elif codec_type == "data" and (codec_tag == "djmd" or handler == "CAM meta"):
            cam_meta_indices.append(idx)
        elif codec_type == "data" and (codec_tag == "dbgi" or handler == "CAM dbgi"):
            cam_dbgi_indices.append(idx)
        elif codec_type == "data" and (codec_tag == "camd" or handler == "CAM camd"):
            cam_camd_indices.append(idx)

        stream_summaries.append(
            {
                "index": idx,
                "codec_type": codec_type,
                "codec_name": codec_name,
                "codec_tag": codec_tag,
                "handler_name": handler,
                "width": width,
                "height": height,
                "r_frame_rate": r_frame_rate,
                "nb_frames": nb_frames,
            }
        )

    duration_raw = fmt.get("duration")
    size_raw = fmt.get("size")
    duration_s = float(duration_raw) if duration_raw is not None else None
    size_bytes = int(size_raw) if size_raw is not None else file_path.stat().st_size if file_path.exists() else 0

    anomalies: list[str] = []
    if len(video_fisheye_indices) != 2:
        anomalies.append(f"Expected 2 HEVC fisheye streams, found {len(video_fisheye_indices)}")
    if len(cam_meta_indices) < 1:
        anomalies.append("Missing djmd / CAM meta telemetry stream")
    if len(video_fisheye_indices) == 2:
        counts = [
            next((x["nb_frames"] for x in stream_summaries if x["index"] == i), None)
            for i in video_fisheye_indices
        ]
        if counts[0] is not None and counts[1] is not None and counts[0] != counts[1]:
            anomalies.append(f"Fisheye stream frame count mismatch: {counts}")

    return {
        "file_name": file_path.name,
        "path": str(file_path),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 ** 2), 2),
        "duration_s": round(duration_s, 4) if duration_s is not None else None,
        "format_name": fmt.get("format_name"),
        "stream_count": len(stream_summaries),
        "video_fisheye_indices": video_fisheye_indices,
        "cam_meta_indices": cam_meta_indices,
        "cam_dbgi_indices": cam_dbgi_indices,
        "cam_camd_indices": cam_camd_indices,
        "thumbnail_indices": thumbnail_indices,
        "streams": stream_summaries,
        "anomalies": anomalies,
    }


def probe_osv_file(file_path: Path, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on '{file_path}': {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    return parse_ffprobe_payload(file_path, payload)


def build_inventory(data_dir: Path, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    osv_files = sorted(data_dir.glob("*.OSV")) + [
        p for p in sorted(data_dir.glob("*.osv")) if p.suffix == ".osv"
    ]
    # Deduplicate on case-insensitive Windows filesystems
    seen: set[str] = set()
    unique_files: list[Path] = []
    for p in osv_files:
        # Ignore macOS AppleDouble sidecar files (e.g. ._DJI_0005_D.OSV)
        if p.name.startswith("._"):
            continue
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            unique_files.append(p)

    entries = [probe_osv_file(p, ffprobe_bin=ffprobe_bin) for p in unique_files]
    layouts = {
        (
            tuple(e["video_fisheye_indices"]),
            tuple(e["cam_meta_indices"]),
            tuple(e["cam_dbgi_indices"]),
            tuple(e["cam_camd_indices"]),
            tuple(e["thumbnail_indices"]),
        )
        for e in entries
    }
    return {
        "data_dir": str(data_dir.resolve()),
        "file_count": len(entries),
        "consistent_layout": len(layouts) <= 1,
        "files": entries,
    }


def render_inventory_markdown(inv: dict[str, Any]) -> str:
    lines = [
        f"### `.OSV` Inventory ({inv['file_count']} files | consistent_layout={inv['consistent_layout']})",
        "",
        "| File | Size (MB) | Duration (s) | Fisheye Streams | `djmd` (`CAM meta`) | `dbgi` | `camd` | Anomalies |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for f in inv["files"]:
        anom = "none" if not f["anomalies"] else "; ".join(f["anomalies"])
        lines.append(
            f"| `{f['file_name']}` | {f['size_mb']:.2f} | {f['duration_s']} | "
            f"{f['video_fisheye_indices']} | {f['cam_meta_indices']} | "
            f"{f['cam_dbgi_indices']} | {f['cam_camd_indices']} | {anom} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe all DJI .OSV files in a directory using ffprobe.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing raw .OSV files.")
    parser.add_argument("--out", type=Path, default=None, help="Output path for osv_inventory.json.")
    parser.add_argument("--ffprobe", default="ffprobe", help="Path to ffprobe executable.")
    args = parser.parse_args(argv)

    inv = build_inventory(args.data_dir, ffprobe_bin=args.ffprobe)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(inv, indent=2), encoding="utf-8")
    print(render_inventory_markdown(inv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
