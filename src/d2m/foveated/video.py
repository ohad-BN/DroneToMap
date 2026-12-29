"""A video of a finished scene: one smooth flight along the recorded path, at an even speed."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from d2m.foveated.camera import look_at_w2c

VIDEO_FILE = "flythrough.mp4"
SPEED_MPS = 1.0
MAX_SECONDS = 90.0  # longer flights are shown faster
LOOK_AHEAD_M = 1.5
POSITION_SMOOTH_M = 0.3  # little, so that corners are not cut through walls
TURN_SMOOTH_S = 0.8
MAX_PITCH_RAD = np.radians(20.0)


def camera_views(positions: np.ndarray, fps: int, speed_mps: float | None = None) -> np.ndarray:
    """World-to-camera matrices ``[frames, 4, 4]`` along *positions*. Hovering takes no time in the video."""
    from scipy.ndimage import gaussian_filter1d

    points = np.asarray(positions, dtype=np.float64)
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    if along[-1] < 0.5:
        raise ValueError("The recorded flight is too short for a video.")

    step = 0.05
    even = np.arange(0.0, along[-1], step)
    track = np.stack([np.interp(even, along, points[:, i]) for i in range(3)], axis=1)
    track = gaussian_filter1d(track, POSITION_SMOOTH_M / step, axis=0, mode="nearest")

    speed = speed_mps or max(SPEED_MPS, along[-1] / MAX_SECONDS)
    at = np.arange(0.0, even[-1], speed / fps)

    def place(s: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(s, even, track[:, i]) for i in range(3)], axis=1)

    eye = place(at)
    ahead = np.minimum(at + LOOK_AHEAD_M, even[-1])
    aim = place(ahead) - place(np.maximum(ahead - LOOK_AHEAD_M, 0.0))
    turn = TURN_SMOOTH_S * fps
    yaw = gaussian_filter1d(np.unwrap(np.arctan2(aim[:, 0], aim[:, 1])), turn, mode="nearest")
    pitch = np.arctan2(aim[:, 2], np.maximum(np.linalg.norm(aim[:, :2], axis=1), 1e-6))
    pitch = np.clip(gaussian_filter1d(pitch, turn, mode="nearest"), -MAX_PITCH_RAD, MAX_PITCH_RAD)
    look = np.stack([np.cos(pitch) * np.sin(yaw), np.cos(pitch) * np.cos(yaw), np.sin(pitch)], axis=1)
    return np.stack([look_at_w2c(e, e + d) for e, d in zip(eye, look, strict=True)])


def encoder_command(ffmpeg: str, out: Path, width: int, height: int, fps: int) -> list[str]:
    return [
        ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(out),
    ]


def make_video(
    ply: Path | str, path_json: Path | str, out: Path | str, *, width: int = 1920, height: int = 1080, fps: int = 30,
    fov_deg: float = 80.0, speed_mps: float | None = None, device: str = "cuda:0",
) -> dict[str, Any]:
    """Render the flight to an MP4 file. Needs ffmpeg, as reading the recordings does."""
    from d2m.foveated.stream import FoveatedRenderSession

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg was not found on PATH.")
    target = Path(out)
    temporary = target.with_name(target.name + ".tmp")
    with FoveatedRenderSession.from_paths(ply, path_json, mode="off", device=device) as session:
        if session.trajectory is None:
            raise ValueError("The scene has no recorded flight.")
        views = camera_views(session.trajectory.positions, fps, speed_mps)
        encoder = subprocess.Popen(encoder_command(ffmpeg, temporary, width, height, fps), stdin=subprocess.PIPE)
        assert encoder.stdin is not None
        try:
            for view in views:
                image, _ = session.renderer.render(viewmat=view, width=width, height=height, fov_deg=fov_deg)
                encoder.stdin.write((image.clamp(0, 1) * 255).round().byte().cpu().numpy().tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {encoder.returncode}.")
        except BaseException:
            encoder.kill()
            encoder.wait()
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, target)
    return {"path": str(target), "frames": len(views), "seconds": round(len(views) / fps, 1), "size_mb": round(target.stat().st_size / 1e6, 1)}
