"""The surface behind a click, worked out on the processor. For computers whose scenes are drawn by the browser."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

NEAR_M = 0.1


@lru_cache(maxsize=1)
def _load(path: str, _changed: float) -> dict[str, np.ndarray]:
    """Positions, shapes and opacities of a model written by ``d2m.gs.export.export_ply``."""
    with open(path, "rb") as fh:
        head = b""
        while not head.endswith(b"end_header\n"):
            line = fh.readline()
            if not line:
                raise ValueError(f"{path} is not a PLY file.")
            head += line
    lines = [line.split() for line in head.decode("ascii").splitlines()]
    count = next(int(p[2]) for p in lines if p[:2] == ["element", "vertex"])
    names = [p[2] for p in lines if p[:2] == ["property", "float"]]
    rows = np.memmap(path, dtype="<f4", mode="r", offset=len(head), shape=(count, len(names)))

    def columns(*wanted: str) -> np.ndarray:
        return np.stack([np.asarray(rows[:, names.index(n)]) for n in wanted], axis=1)

    return {
        "means": columns("x", "y", "z"),
        "scales": np.exp(columns("scale_0", "scale_1", "scale_2")),
        "quats": columns("rot_0", "rot_1", "rot_2", "rot_3"),
        "opacity": 1.0 / (1.0 + np.exp(-columns("opacity")[:, 0])),
    }


def _rotations(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)).T
    return np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        axis=1,
    ).reshape(-1, 3, 3)


def pick(ply: Path | str, viewmat: np.ndarray, *, width: int, height: int, fov_deg: float, xy: tuple[float, float]) -> dict[str, Any] | None:
    """Same question and answer as ``FoveatedRenderSession.pick``: position, distance and depth spread, or None."""
    path = Path(ply)
    scene = _load(str(path), path.stat().st_mtime)
    w2c = np.asarray(viewmat, dtype=np.float64)
    f = width * 0.5 / math.tan(math.radians(fov_deg) * 0.5)
    ray = np.array([(xy[0] * width - width * 0.5) / f, (xy[1] * height - height * 0.5) / f, 1.0])
    cam = scene["means"] @ w2c[:3, :3].T.astype(np.float32) + w2c[:3, 3].astype(np.float32)
    # Distance from the ray at the splat's depth, against how far the splat can reach; the rest cannot matter.
    reach = 3.0 * scene["scales"].max(axis=1) * 1.5 + 2.0 * np.maximum(cam[:, 2], 0) / f
    off = np.maximum(np.abs(cam[:, 0] - ray[0] * cam[:, 2]), np.abs(cam[:, 1] - ray[1] * cam[:, 2]))
    near = np.flatnonzero((cam[:, 2] > NEAR_M) & (off < reach))
    if len(near) == 0:
        return None
    near = near[np.argsort(cam[near, 2])]
    c = cam[near].astype(np.float64)
    turned = w2c[:3, :3] @ _rotations(scene["quats"][near].astype(np.float64)) * scene["scales"][near][:, None, :]
    z = c[:, 2]
    jac = np.zeros((len(z), 2, 3))
    jac[:, 0, 0] = jac[:, 1, 1] = f / z
    # A splat far off to the side would be stretched across the picture, so its shape is taken near the click.
    # The renderer does the same for the 9-pixel window that the NVIDIA version draws.
    for axis in (0, 1):
        jac[:, axis, 2] = -f * np.clip(c[:, axis] / z, ray[axis] - 5.85 / f, ray[axis] + 5.85 / f) / z
    half = jac @ turned
    cov = half @ half.transpose(0, 2, 1)
    sharp = np.linalg.det(cov)
    cov[:, 0, 0] += 0.3  # the renderer's anti-aliasing: a splat is never thinner than a pixel, only fainter
    cov[:, 1, 1] += 0.3
    wide = np.linalg.det(cov)
    d = np.stack([(ray[0] - c[:, 0] / z) * f, (ray[1] - c[:, 1] / z) * f], axis=1)
    away = np.einsum("ni,nij,nj->n", d, np.linalg.inv(cov), d)
    alpha = np.where(away < 9.0, np.exp(-0.5 * away), 0.0) * scene["opacity"][near] * np.sqrt(np.maximum(sharp, 0) / wide)
    seen = alpha * np.concatenate([[1.0], np.cumprod(1.0 - alpha)[:-1]])
    covered = float(seen.sum())
    if covered < 0.5:
        return None
    depth, squared = float(seen @ z) / covered, float(seen @ z**2) / covered
    in_camera = ray * depth
    return {
        "point": (w2c[:3, :3].T @ (in_camera - w2c[:3, 3])).tolist(),
        "distance_m": float(np.linalg.norm(in_camera)),
        "spread_m": max(squared - depth * depth, 0.0) ** 0.5,
    }
