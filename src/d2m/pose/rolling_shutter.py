"""Rolling-shutter correction for the DJI Avata 360's fisheye lenses.

The sensor reads its rows one after another, so while the drone turns each row sees the scene from a slightly
different orientation: at 30 deg/s the first and last rows are 0.4 deg apart, about 2 px of a 1024 px frame.
Poses describe the moment the middle row is read, and rotation (which moves the image regardless of depth) is
undone everywhere else. Translation during the readout is ignored.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from d2m.pose.rig import project_kb, quat_wxyz_to_rotmat, so3_exp, so3_log, unproject_kb

# Time from the first row to the last. Found by re-solving two clips of flight 0006 with a range of values.
READOUT_S = 0.0155


def body_rates(telemetry_csv: Path | str, frame_indices: list[int]) -> np.ndarray | None:
    """Angular velocity [rad/s] of the body, in body axes, at each frame ``[N, 3]``.

    Central differences of the per-frame attitude. ``None`` when the telemetry has no attitudes.
    """
    path = Path(telemetry_csv)
    if not path.is_file():
        return None
    frames, times, quats = [], [], []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            q = [row.get(f"att_{c}") for c in "wxyz"]
            if all(q):
                frames.append(int(row["frame"]))
                times.append(float(row["t_s"]))
                quats.append([float(v) for v in q])  # type: ignore[arg-type]
    if len(frames) < 2:
        return None
    index = {frame: i for i, frame in enumerate(frames)}
    if any(f not in index for f in frame_indices):
        return None
    at = np.array([index[f] for f in frame_indices])
    lo, hi = np.maximum(at - 1, 0), np.minimum(at + 1, len(frames) - 1)
    rot = quat_wxyz_to_rotmat(torch.tensor(quats, dtype=torch.float64))
    turn = so3_log(rot[lo].transpose(-1, -2) @ rot[hi]).numpy()
    return turn / (np.array(times)[hi] - np.array(times)[lo])[:, None]


def to_mid_frame(
    uv: np.ndarray, rate_cam: np.ndarray, intr: dict[str, float], height: int, readout_s: float = READOUT_S
) -> np.ndarray:
    """Where points seen at ``uv [K, 2]`` would appear had every row been read together with the middle one."""
    if len(uv) == 0:
        return uv
    p = torch.from_numpy(np.asarray(uv, dtype=np.float64))
    k = [float(intr[n]) for n in ("f", "cx", "cy", "k1", "k2", "k3", "k4")]
    tau = (p[:, 1] - (height - 1) * 0.5) / height * readout_s
    turned = so3_exp(tau[:, None] * torch.from_numpy(np.asarray(rate_cam, dtype=np.float64))[None])
    rays = (turned @ unproject_kb(p, *k)[..., None])[..., 0]
    return project_kb(rays, *k)[0].numpy().astype(uv.dtype)


def source_offsets(
    dirs: np.ndarray, rate_cam: np.ndarray, intr: tuple[float, ...], height: int, readout_s: float = READOUT_S
) -> np.ndarray:
    """How far the pixel that saw direction ``dirs [..., 3]`` lies from where the mid-frame pose projects it."""
    d = torch.from_numpy(np.asarray(dirs, dtype=np.float64))
    rate = torch.from_numpy(np.asarray(rate_cam, dtype=np.float64))
    still = project_kb(d, *intr)[0]
    seen = still
    for _ in range(2):  # the row decides the time, and the time moves the row
        tau = (seen[..., 1] - (height - 1) * 0.5) / height * readout_s
        seen = project_kb((so3_exp(-tau[..., None] * rate) @ d[..., None])[..., 0], *intr)[0]
    return (seen - still).numpy().astype(np.float32)
