"""Direct raw dual-fisheye HEVC selective keyframe demuxer (M1.P4.1 / M2.1.P1, zero stitching)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

from d2m.config import check_free_disk_gb


@lru_cache(maxsize=4)
def probe_ffmpeg_cuda_hwaccel(ffmpeg_bin: str = "ffmpeg") -> bool:
    """Return ``True`` when *ffmpeg_bin* advertises ``cuda`` hardware decoding."""
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-hwaccels"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if proc.returncode != 0:
            return False
        lines = {ln.strip().lower() for ln in proc.stdout.splitlines()}
        return "cuda" in lines
    except Exception:
        return False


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


def build_select_filter(
    frame_indices_1based: list[int], *, resize: int | None = None, gpu_format: str | None = None
) -> str:
    """Build an FFmpeg video filter string selecting exact 0-based frame indices.

    DJI telemetry field ``3.1.1`` is 1-based while FFmpeg ``n`` is 0-based, so ``n = frame_idx - 1``.
    With *gpu_format* (``p010le`` for 10-bit video, ``nv12`` for 8-bit), decoded frames stay in
    video memory and only the selected ones are downloaded.
    """
    if not frame_indices_1based:
        raise ValueError("frame_indices_1based must be non-empty.")
    uniq = sorted({int(f) for f in frame_indices_1based if int(f) >= 1})
    if not uniq:
        raise ValueError("All frame indices must be >= 1.")
    # Nested groups: ffmpeg 9 rejects a flat sum of a few hundred terms as too deep.
    terms = [f"eq(n\\,{f - 1})" for f in uniq]
    while len(terms) > 32:
        terms = ["(" + "+".join(terms[i : i + 32]) + ")" for i in range(0, len(terms), 32)]
    expr = "+".join(terms)
    parts = [f"select='{expr}'"]
    if gpu_format is not None:
        parts.append(f"hwdownload,format={gpu_format}")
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
    hwaccel: str = "none",
    legacy_options: bool = False,
    frame_count: int | None = None,
) -> list[str]:
    """Build argument-list FFmpeg command for exact selective raw fisheye extraction.

    *frame_count* stops decoding right after the last selected frame instead of at end of file.
    """
    fmt = image_format.lower()
    if fmt not in ("jpg", "jpeg", "png"):
        raise ValueError(f"Unsupported image_format '{image_format}'. Expected 'jpg' or 'png'.")
    hw = hwaccel.lower()
    if hw not in ("none", "cuda"):
        raise ValueError(f"Unsupported hwaccel '{hwaccel}'. Expected 'none' or 'cuda'.")

    cmd = [
        ffmpeg_bin,
        "-v", "error",
        "-y",
    ]
    if hw == "cuda":
        cmd.extend(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"])
    cmd.extend([
        "-i", str(osv_path),
        "-map", f"0:{stream_idx}",
        *(
            ["-filter_script:v", str(filter_script_path), "-vsync", "0"]
            if legacy_options
            else ["-/filter:v", str(filter_script_path), "-fps_mode", "passthrough"]
        ),
    ])
    if frame_count is not None:
        cmd.extend(["-frames:v", str(int(frame_count))])
    if fmt in ("jpg", "jpeg"):
        cmd.extend(["-q:v", "2"])
    cmd.append(str(out_pattern))
    return cmd


def _resolve_hwaccel(hwaccel: Literal["auto", "cuda", "none"], ffmpeg_bin: str) -> str:
    mode = str(hwaccel).lower()
    if mode == "none":
        return "none"
    if mode == "cuda":
        return "cuda"
    if mode == "auto":
        return "cuda" if probe_ffmpeg_cuda_hwaccel(ffmpeg_bin) else "none"
    raise ValueError(f"Unsupported hwaccel '{hwaccel}'. Expected 'auto', 'cuda', or 'none'.")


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
    hwaccel: Literal["auto", "cuda", "none"] = "auto",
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
    out_pattern = stage_dir / f"seq_%06d.{ext}"
    eff_hw = _resolve_hwaccel(hwaccel, ffmpeg_bin)

    def _run_once(mode: str, gpu_format: str | None = None) -> subprocess.CompletedProcess[str]:
        filter_script.write_text(
            build_select_filter(uniq, resize=resize, gpu_format=gpu_format), encoding="utf-8"
        )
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
                    hwaccel=mode,
                    legacy_options=legacy,
                    frame_count=len(uniq),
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
        return proc

    try:
        proc = _run_once(eff_hw, "p010le" if eff_hw == "cuda" else None)
        if proc.returncode != 0 and eff_hw == "cuda":
            proc = _run_once("cuda", "nv12")
        if proc.returncode != 0 and eff_hw == "cuda":
            print(
                f"[osv-extract] WARN: CUDA hwaccel failed on stream {stream_idx}; retrying on CPU.",
                flush=True,
            )
            shutil.rmtree(stage_dir, ignore_errors=True)
            stage_dir.mkdir(parents=True, exist_ok=True)
            proc = _run_once("none")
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
    hwaccel: Literal["auto", "cuda", "none"] = "auto",
    parallel_streams: bool = True,
) -> dict[str, Any]:
    """Extract matched raw front & rear fisheye keyframes directly from an `.OSV` file."""
    osv_path = Path(osv_path)
    out_dir = Path(out_dir)
    work_dir = Path(work_dir)

    disk = check_free_disk_gb(out_dir, min_gb=min_free_gb)
    if not disk["ok"]:
        raise RuntimeError(
            f"Insufficient free disk space at '{out_dir}': {disk['free_gb']} GB free < {min_free_gb} GB required."
        )

    front_dir = out_dir / "front"
    rear_dir = out_dir / "rear"
    if parallel_streams and front_stream_idx != rear_stream_idx:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_front = ex.submit(
                _extract_single_stream,
                osv_path, front_stream_idx, frame_indices_1based, front_dir, work_dir,
                image_format=image_format, resize=resize, ffmpeg_bin=ffmpeg_bin, hwaccel=hwaccel,
            )
            f_rear = ex.submit(
                _extract_single_stream,
                osv_path, rear_stream_idx, frame_indices_1based, rear_dir, work_dir,
                image_format=image_format, resize=resize, ffmpeg_bin=ffmpeg_bin, hwaccel=hwaccel,
            )
            front_paths = f_front.result()
            rear_paths = f_rear.result()
    else:
        front_paths = _extract_single_stream(
            osv_path, front_stream_idx, frame_indices_1based, front_dir, work_dir,
            image_format=image_format, resize=resize, ffmpeg_bin=ffmpeg_bin, hwaccel=hwaccel,
        )
        rear_paths = _extract_single_stream(
            osv_path, rear_stream_idx, frame_indices_1based, rear_dir, work_dir,
            image_format=image_format, resize=resize, ffmpeg_bin=ffmpeg_bin, hwaccel=hwaccel,
        )
    if len(front_paths) != len(rear_paths):
        raise RuntimeError(f"Front/rear count mismatch: {len(front_paths)} vs {len(rear_paths)}")

    uniq = sorted({int(f) for f in frame_indices_1based if int(f) >= 1})
    return {
        "frame_indices": uniq,
        "count": len(uniq),
        "image_format": image_format.lower(),
        "resize": resize,
        "hwaccel": _resolve_hwaccel(hwaccel, ffmpeg_bin),
        "parallel_streams": bool(parallel_streams),
        "front_paths": {idx: f"front/{p.name}" for idx, p in zip(uniq, front_paths)},
        "rear_paths": {idx: f"rear/{p.name}" for idx, p in zip(uniq, rear_paths)},
    }
