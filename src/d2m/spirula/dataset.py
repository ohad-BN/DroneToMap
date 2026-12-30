"""Writes our keyframes and solved cameras as a dataset Spirula reads (the Nerfstudio layout).

Every photo is redrawn once as an ideal fisheye: the maker's lens calibration and the rolling shutter are taken
out exactly as they are for our own engine, so that both start from equally good data.
"""
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np

from d2m.gs.dataset import StreamingFisheyeDataset
from d2m.gs.single_lens_crops import _lens_intrinsics_for_raw, _project_kb4_grid
from d2m.osv.drone_mask import compute_static_drone_masks, load_drone_masks, resize_mask
from d2m.pose.rolling_shutter import source_offsets

MAX_THETA_DEG = 95.0  # the same edge of the lens as in single_lens_crops
_COARSE = 65          # the rolling shutter moves pixels smoothly, so a coarse grid of it is enough
LENS_NAMES = ("front", "rear")


def fisheye_focal(size: int) -> float:
    """Focal length that puts MAX_THETA_DEG on the edge of a *size* x *size* equidistant fisheye."""
    return size * 0.5 / math.radians(MAX_THETA_DEG)


def fisheye_dirs(u: np.ndarray, v: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit rays ``[..., 3]`` and their angle from the axis, for pixel positions that count centres at + 0.5."""
    f = fisheye_focal(size)
    x, y = (u - size * 0.5) / f, (v - size * 0.5) / f
    theta = np.hypot(x, y)
    s = np.sinc(theta / np.pi)  # sin(theta) / theta
    return np.stack([x * s, y * s, np.cos(theta)], axis=-1), theta


def opengl_c2w(w2c: np.ndarray) -> np.ndarray:
    """Camera-to-world with y up and z backwards, as transforms.json has it."""
    c2w = np.linalg.inv(np.asarray(w2c, dtype=np.float64))
    c2w[:3, 1:3] *= -1.0
    return c2w


def write_points(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    rows = np.empty(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    colour = np.asarray(rgb, dtype=np.float32)
    rows["p"] = xyz
    rows["c"] = np.clip(np.round(colour * 255.0 if colour.size == 0 or colour.max() <= 1.0 else colour), 0, 255)
    names = "".join(f"property float {n}\n" for n in "xyz") + "".join(f"property uchar {n}\n" for n in ("red", "green", "blue"))
    path.write_bytes(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rows)}\n{names}end_header\n".encode() + rows.tobytes())


class _Lens:
    """Where each pixel of the ideal fisheye comes from in the recorded frame."""

    def __init__(self, ds: StreamingFisheyeDataset, lens: int, size: int, raw_hw: tuple[int, int], drone_mask: np.ndarray | None) -> None:
        cams = ds.cameras
        self.raw_h, raw_w = raw_hw
        self.intr = _lens_intrinsics_for_raw(cams, lens, raw_hw)
        self.rates = cams.rate_top if lens == 0 else cams.rate_bot
        self.readout_s = cams.readout_s
        grid = np.arange(size, dtype=np.float64) + 0.5
        dirs, theta = fisheye_dirs(*np.meshgrid(grid, grid), size)
        usable = theta <= math.radians(MAX_THETA_DEG)
        u, v, _ = _project_kb4_grid(dirs, *self.intr)
        factory = cams.factory_top if lens == 0 else cams.factory_bot
        if factory is not None:
            u, v = factory.ideal_to_raw(u, v, raw_w)
        self.maps = np.dstack([np.where(usable, u, -1e4), np.where(usable, v, -1e4)]).astype(np.float32)
        inside = usable & (u >= 0) & (u <= raw_w - 1) & (v >= 0) & (v <= self.raw_h - 1)
        if drone_mask is not None:
            ui, vi = (np.clip(np.rint(np.where(inside, a, 0)).astype(int), 0, n - 1) for a, n in ((u, raw_w), (v, self.raw_h)))
            inside &= resize_mask(drone_mask, raw_w, self.raw_h)[vi, ui]
        self.mask = inside
        self.coarse_dirs = fisheye_dirs(*np.meshgrid(*[np.linspace(0.5, size - 0.5, _COARSE)] * 2), size)[0]
        at = (np.arange(size, dtype=np.float32) * (_COARSE - 1) / (size - 1)).astype(np.float32)
        self.coarse_at = np.meshgrid(at, at)

    def redraw(self, image: np.ndarray, kf: int) -> np.ndarray:
        maps = self.maps
        if self.rates is not None:
            shift = source_offsets(self.coarse_dirs, self.rates[kf], self.intr, self.raw_h, self.readout_s)
            maps = maps + cv2.remap(shift, *self.coarse_at, cv2.INTER_LINEAR)
        return cv2.remap(image, maps, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def write_dataset(
    manifest: Path | str,
    poses: Path | str,
    out: Path | str,
    *,
    size: int,
    drone_mask_path: Path | str | None = None,
    holdout: bool = True,
) -> dict[str, Any]:
    """Write ``transforms.json``, photos, masks and starting points under *out*; returns what was written.

    With *holdout*, the same tenth of the moments that our engine keeps aside is named ``eval``, for scoring only.
    """
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    ds = StreamingFisheyeDataset(manifest, None, poses, work_res=768)
    if ds.sparse_xyz is None or ds.sparse_rgb is None or len(ds.sparse_xyz) == 0:
        raise ValueError("The pose solve found no landmarks to start from.")
    probe = cv2.imread(str(ds._rgb_paths[0][0]))
    if probe is None:
        raise FileNotFoundError(f"Cannot read {ds._rgb_paths[0][0]}")
    raw_hw = probe.shape[:2]
    if drone_mask_path is not None and Path(drone_mask_path).is_file():
        drone: tuple[np.ndarray | None, np.ndarray | None] = load_drone_masks(drone_mask_path)
    elif len(ds._rgb_paths) >= 2:
        found = compute_static_drone_masks(Path(manifest))
        drone = (found["mask_top"], found["mask_bot"])
    else:
        drone = (None, None)
    # Photos larger than the recording would only be slower.
    size = min(int(size), int(min(raw_hw)))
    lenses = [_Lens(ds, i, size, raw_hw, drone[i]) for i in (0, 1)]
    for name, lens in zip(LENS_NAMES, lenses):
        if not cv2.imwrite(str(out / f"mask_{name}.png"), lens.mask.astype(np.uint8) * 255):
            raise OSError(f"Cannot write to {out}")
    held = set(ds.eval_kf_positions) if holdout else set()

    def write(kf: int) -> list[dict[str, Any]]:
        frames = []
        for i, name in enumerate(LENS_NAMES):
            image = cv2.imread(str(ds._rgb_paths[kf][i]))
            if image is None:
                raise FileNotFoundError(f"Cannot read {ds._rgb_paths[kf][i]}")
            if image.shape[:2] != raw_hw:
                image = cv2.resize(image, raw_hw[::-1], interpolation=cv2.INTER_AREA)
            file = f"images/{'eval' if kf in held else 'train'}_{kf:05d}_{name}.jpg"
            if not cv2.imwrite(str(out / file), lenses[i].redraw(image, kf), [cv2.IMWRITE_JPEG_QUALITY, 97]):
                raise OSError(f"Cannot write {out / file}; is the disk full?")
            w2c = (ds.cameras.w2c_top if i == 0 else ds.cameras.w2c_bot)[kf]
            frames.append({"file_path": file, "mask_path": f"mask_{name}.png", "transform_matrix": opengl_c2w(w2c).tolist()})
        return frames

    # Each worker holds two full frames and their maps, so a few are enough.
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as pool:
        frames = [f for pair in pool.map(write, range(len(ds._rgb_paths))) for f in pair]
    write_points(out / "points.ply", ds.sparse_xyz, ds.sparse_rgb)
    f = fisheye_focal(size)
    (out / "transforms.json").write_text(
        json.dumps(
            {
                "camera_model": "OPENCV_FISHEYE", "w": size, "h": size, "fl_x": f, "fl_y": f, "cx": size / 2, "cy": size / 2,
                "k1": 0.0, "k2": 0.0, "k3": 0.0, "k4": 0.0, "ply_file_path": "points.ply", "frames": frames,
            }
        ),
        encoding="utf-8",
    )
    return {"photos": len(frames), "eval_photos": 2 * len(held), "size": size, "points": len(ds.sparse_xyz)}
