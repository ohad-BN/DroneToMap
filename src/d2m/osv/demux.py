"""Direct raw dual-fisheye HEVC selective keyframe demuxer (M1.P4.1, zero stitching)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from d2m.config import check_free_disk_gb


def filter_osv_inputs(paths: list[Path | str]) -> list[Path]:
    """Validate and deduplicate input `.OSV` paths while skipping macOS `._*` sidecars."""
    seen: set[str] = set()
    clean: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.name.startswith("._"):
            continue
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            clean.append(p)
    if not clean:
        raise ValueError("No valid .OSV input files provided.")
    return clean


def build_select_filter(frame_indices_1based: list[int], *, resize: int | None = None) -> str:
    """Build an FFmpeg video filter string selecting exact 0-based frame indices.

    DJI telemetry field ``3.1.1`` is 1-based while FFmpeg ``n`` is 0-based, so ``n = frame_idx - 1``.
    """
    if not frame_indices_1based:
        raise ValueError("frame_indices_1based must be non-empty.")
    uniq = sorted({int(f) for f in frame_indices_1based if int(f) >= 1})
    if not uniq:
        raise ValueError("All frame indices must be >= 1.")
    expr = "+".join(f"eq(n\\,{f - 1})" for f in uniq)
    parts = [f"select='{expr}'"]
    if resize is not None:
        if resize <= 0:
            raise ValueError(f"resize must be positive, got {resize}")
        parts.append(f"scale={resize}:{resize}:flags=lanczos")
    return ",".join(parts)


def build_ffmpeg_extract_cmd(
    osv_path: Path,
    stream_idx: int,
    filter_script_path: Path,
    out_pattern: Path,
    *,
    image_format: str = "jpg",
    ffmpeg_bin: str = "ffmpeg",
    legacy_options: bool = False,
) -> list[str]:
    """Build argument-list FFmpeg command for exact selective raw fisheye extraction."""
    fmt = image_format.lower()
    if fmt not in ("jpg", "jpeg", "png"):
        raise ValueError(f"Unsupported image_format '{image_format}'. Expected 'jpg' or 'png'.")

    cmd = [
        ffmpeg_bin,
        "-v", "error",
        "-y",
        "-i", str(osv_path),
        "-map", f"0:{stream_idx}",
        *(
            ["-filter_script:v", str(filter_script_path), "-vsync", "0"]
            if legacy_options
            else ["-/filter:v", str(filter_script_path), "-fps_mode", "passthrough"]
        ),
    ]
    if fmt in ("jpg", "jpeg"):
        cmd.extend(["-q:v", "2"])
    cmd.append(str(out_pattern))
    return cmd


def _extract_single_stream(
    osv_path: Path,
    stream_idx: int,
    frame_indices_1based: list[int],
    out_dir: Path,
    work_dir: Path,
    *,
    image_format: str = "jpg",
    resize: int | None = None,
    ffmpeg_bin: str = "ffmpeg",
    timeout_s: int = 600,
) -> list[Path]:
    ext = "png" if image_format.lower() == "png" else "jpg"
    uniq = sorted({int(f) for f in frame_indices_1based if int(f) >= 1})
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    stage_dir = work_dir / f"demux_stage_s{stream_idx}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    filter_script = work_dir / f"select_s{stream_idx}.vf"
    filter_script.write_text(build_select_filter(uniq, resize=resize), encoding="utf-8")

    out_pattern = stage_dir / f"seq_%06d.{ext}"

    try:
        # ffmpeg 7 introduced "-/filter:v"; later releases dropped "-filter_script" and "-vsync".
        for legacy in (False, True):
            proc = subprocess.run(
                build_ffmpeg_extract_cmd(
                    osv_path,
                    stream_idx,
                    filter_script,
                    out_pattern,
                    image_format=ext,
                    ffmpeg_bin=ffmpeg_bin,
                    legacy_options=legacy,
                ),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            if proc.returncode == 0 or "Unrecognized option" not in proc.stderr:
                break
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg dual-fisheye extract failed on stream {stream_idx}: {proc.stderr[-600:]}")

        emitted = sorted(stage_dir.glob(f"seq_*.{ext}"))
        if len(emitted) != len(uniq):
            raise RuntimeError(
                f"Stream {stream_idx}: expected {len(uniq)} frames, ffmpeg emitted {len(emitted)}."
            )

        final_paths: list[Path] = []
        for src_file, frame_idx in zip(emitted, uniq):
            dst = out_dir / f"frame_{frame_idx:06d}.{ext}"
            shutil.move(str(src_file), str(dst))
            final_paths.append(dst)
        return final_paths
    finally:
        filter_script.unlink(missing_ok=True)
        shutil.rmtree(stage_dir, ignore_errors=True)


def extract_dual_fisheye_keyframes(
    osv_path: Path,
    frame_indices_1based: list[int],
    out_dir: Path,
    work_dir: Path,
    *,
    front_stream_idx: int = 0,
    rear_stream_idx: int = 1,
    image_format: str = "jpg",
    resize: int | None = None,
    min_free_gb: float = 5.0,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    """Extract matched raw front & rear fisheye keyframes directly from an `.OSV` file."""
    osv_path = Path(osv_path)
    out_dir = Path(out_dir)
    work_dir = Path(work_dir)

    disk = check_free_disk_gb(out_dir, min_gb=min_free_gb)
    if not disk["ok"]:
        raise RuntimeError(
            f"Insufficient disk space at '{out_dir}': {disk['free_gb']} GB free < {min_free_gb} GB required."
        )

    front_dir = out_dir / "front"
    rear_dir = out_dir / "rear"
    front_paths = _extract_single_stream(
        osv_path, front_stream_idx, frame_indices_1based, front_dir, work_dir,
        image_format=image_format, resize=resize, ffmpeg_bin=ffmpeg_bin,
    )
    rear_paths = _extract_single_stream(
        osv_path, rear_stream_idx, frame_indices_1based, rear_dir, work_dir,
        image_format=image_format, resize=resize, ffmpeg_bin=ffmpeg_bin,
    )
    if len(front_paths) != len(rear_paths):
        raise RuntimeError(f"Front/rear count mismatch: {len(front_paths)} vs {len(rear_paths)}")

    uniq = sorted({int(f) for f in frame_indices_1based if int(f) >= 1})
    return {
        "frame_indices": uniq,
        "count": len(uniq),
        "image_format": image_format.lower(),
        "resize": resize,
        "front_paths": {idx: f"front/{p.name}" for idx, p in zip(uniq, front_paths)},
        "rear_paths": {idx: f"rear/{p.name}" for idx, p in zip(uniq, rear_paths)},
    }
