"""Unstitched 10-crop single-lens perspective dataset with static drone mask & RAM preload (M9.P2.2)."""
from __future__ import annotations

import math
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np
import torch

from d2m.gs.camera import FisheyeCameraSet
from d2m.gs.cubemap import _available_system_ram_bytes
from d2m.gs.dataset import FisheyeFrameSample, StreamingFisheyeDataset
from d2m.gs.pose_refine import build_refined_lens_w2c
from d2m.osv.drone_mask import compute_static_drone_masks, load_drone_masks, resize_mask
from d2m.pose.rig import scale_principal_point
from d2m.pose.rolling_shutter import source_offsets

CROP_NAMES: tuple[str, ...] = (
    "top_up",
    "top_h0",
    "top_h90",
    "top_h180",
    "top_h270",
    "bot_down",
    "bot_h0",
    "bot_h90",
    "bot_h180",
    "bot_h270",
)
CROP_LENS_IDS: tuple[int, ...] = (0, 0, 0, 0, 0, 1, 1, 1, 1, 1)


def build_single_lens_crop_rotations(tilt_deg: float = 52.0) -> np.ndarray:
    """Return ``[10, 3, 3]`` right-handed orthonormal rotations ``R_crop_from_lens``.

    * Crops ``0..4`` belong exclusively to ``top_lens`` (1 zenith + 4 tilted ``tilt_deg``).
    * Crops ``5..9`` belong exclusively to ``bottom_lens`` (1 nadir + 4 tilted ``tilt_deg``).
    """
    t = math.radians(float(tilt_deg))
    sin_t = math.sin(t)
    cos_t = math.cos(t)
    mats = np.empty((10, 3, 3), dtype=np.float64)

    # Polar views
    mats[0] = np.eye(3, dtype=np.float64)
    mats[5] = np.eye(3, dtype=np.float64)

    azimuths_deg = (0.0, 90.0, 180.0, 270.0)
    for lid, base_idx, down_hint in (
        (0, 1, np.array([0.0, 0.0, -1.0], dtype=np.float64)),
        (1, 6, np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    ):
        del lid
        for k, phi_d in enumerate(azimuths_deg):
            phi = math.radians(phi_d)
            z_c = np.array([sin_t * math.cos(phi), sin_t * math.sin(phi), cos_t], dtype=np.float64)
            z_c /= np.linalg.norm(z_c)
            x_c = np.cross(down_hint, z_c)
            x_c /= np.linalg.norm(x_c)
            y_c = np.cross(z_c, x_c)
            y_c /= np.linalg.norm(y_c)
            mats[base_idx + k] = np.stack([x_c, y_c, z_c], axis=0)

    return mats.astype(np.float32)


def _project_kb4_grid(
    dirs_lens: np.ndarray,
    f_kb: float,
    cx_kb: float,
    cy_kb: float,
    k1: float,
    k2: float,
    k3: float = 0.0,
    k4: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ``[H, W, 3]`` unit lens rays using 4-term Kannala-Brandt (OPENCV_FISHEYE)."""
    x = dirs_lens[..., 0]
    y = dirs_lens[..., 1]
    z = dirs_lens[..., 2]
    r_xy = np.sqrt(x * x + y * y)
    theta = np.arctan2(r_xy, z)
    t2 = theta * theta
    t4 = t2 * t2
    t6 = t4 * t2
    t8 = t4 * t4
    th_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8)
    scale = np.where(r_xy > 1e-8, th_d / np.maximum(r_xy, 1e-8), 1.0)
    u = (f_kb * x * scale + cx_kb).astype(np.float32)
    v = (f_kb * y * scale + cy_kb).astype(np.float32)
    return u, v, theta.astype(np.float32)


def _lens_intrinsics_for_raw(
    cameras: FisheyeCameraSet,
    lens_id: int,
    raw_hw: tuple[int, int],
) -> tuple[float, float, float, float, float, float, float]:
    """Extract scaled ``(f, cx, cy, k1, k2, k3, k4)`` for *lens_id* (supports future per-lens attrs)."""
    h0, w0 = raw_hw
    sx = float(w0) / float(cameras.width)
    sy = float(h0) / float(cameras.height)
    K_attr = "K_top" if lens_id == 0 else "K_bot"
    rad_attr = "radial_top" if lens_id == 0 else "radial_bot"
    K = getattr(cameras, K_attr, cameras.K)
    rad = getattr(cameras, rad_attr, cameras.radial_coeffs)
    rad_flat = np.asarray(rad, dtype=np.float64).ravel()
    k1 = float(rad_flat[0]) if rad_flat.size > 0 else 0.0
    k2 = float(rad_flat[1]) if rad_flat.size > 1 else 0.0
    k3 = float(rad_flat[2]) if rad_flat.size > 2 else 0.0
    k4 = float(rad_flat[3]) if rad_flat.size > 3 else 0.0
    cx = scale_principal_point(K[0, 2], sx)
    cy = scale_principal_point(K[1, 2], sy)
    return float(K[0, 0]) * sx, cx, cy, k1, k2, k3, k4


class StreamingSingleLensCropDataset:
    """Synthesizes 10 unstitched single-lens pinhole crops per keyframe (zero cross-lens blending)."""

    def __init__(
        self,
        manifest_json: Path | str,
        depth_manifest_json: Path | str | None = None,
        poses_json: Path | str | None = None,
        *,
        work_res: int = 1024,
        fov_deg: float = 90.0,
        tilt_deg: float = 52.0,
        max_theta_deg: float = 95.0,
        max_cache_items: int = 2048,
        max_train_kfs: int | None = None,
        use_drone_mask: bool = True,
        drone_mask_path: Path | str | None = None,
        mask_out_dir: Path | str | None = None,
        nvme_cache_dir: Path | str | None = None,
        holdout_mod: int = 10,
        holdout_rem: int = 5,
    ) -> None:
        if poses_json is None:
            raise ValueError("poses_json is required for StreamingSingleLensCropDataset.")
        self.manifest_path = Path(manifest_json).resolve()
        has_depth = depth_manifest_json is not None and Path(depth_manifest_json).is_file()
        self.depth_manifest_path: Path | None = (
            Path(depth_manifest_json).resolve() if has_depth and depth_manifest_json is not None else None
        )
        self.poses_path = Path(poses_json).resolve()

        self.fisheye_ds = StreamingFisheyeDataset(
            self.manifest_path,
            self.depth_manifest_path,
            self.poses_path,
            work_res=768,
            valid_frac=0.94,
            max_cache_items=32,
            holdout_mod=holdout_mod,
            holdout_rem=holdout_rem,
        )

        self.cameras: FisheyeCameraSet = self.fisheye_ds.cameras
        self.sparse_xyz: np.ndarray | None = self.fisheye_ds.sparse_xyz
        self.sparse_rgb: np.ndarray | None = self.fisheye_ds.sparse_rgb
        self.depth_scale: float = float(self.fisheye_ds.depth_scale)
        self.scene_scale_m: float = float(self.fisheye_ds.scene_scale_m)
        self.train_kf_positions: list[int] = list(self.fisheye_ds.train_kf_positions)
        if max_train_kfs is not None and 0 < int(max_train_kfs) < len(self.train_kf_positions):
            sel_idx = np.linspace(0, len(self.train_kf_positions) - 1, int(max_train_kfs), dtype=int)
            self.train_kf_positions = sorted({self.train_kf_positions[int(i)] for i in sel_idx})
        self.eval_kf_positions: list[int] = list(self.fisheye_ds.eval_kf_positions)

        r_bot = self.cameras.w2c_bot[:, :3, :3]
        t_bot = self.cameras.w2c_bot[:, :3, 3]
        centers = -np.einsum("nji,nj->ni", r_bot, t_bot)
        if len(centers) >= 2:
            centroid = centers.mean(axis=0)
            self.camera_radius_m = max(float(np.linalg.norm(centers - centroid, axis=1).max()) * 1.1, 1.0)
        else:
            self.camera_radius_m = max(float(self.scene_scale_m), 1.0)

        self._frame_indices: list[int] = list(self.fisheye_ds._frame_indices)
        self._rgb_paths: list[tuple[Path, Path]] = list(self.fisheye_ds._rgb_paths)

        self.camera_model: str = "pinhole"
        self.view_names: tuple[str, ...] = CROP_NAMES
        self.fov_deg: float = float(fov_deg)
        self.tilt_deg: float = float(tilt_deg)
        self.width: int = int(work_res)
        self.height: int = int(work_res)

        f_pin = (self.width * 0.5) / math.tan(math.radians(self.fov_deg * 0.5))
        cx_pin = (self.width - 1) * 0.5
        cy_pin = (self.height - 1) * 0.5
        self.K = np.array(
            [[f_pin, 0.0, cx_pin], [0.0, f_pin, cy_pin], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        self._radial_zero = np.zeros((1, 4), dtype=np.float32)
        self.mask_np = np.ones((self.height, self.width), dtype=bool)

        self.train_views: list[tuple[int, int]] = [
            (p, cid) for p in self.train_kf_positions for cid in range(10)
        ]
        self.eval_views: list[tuple[int, int]] = [
            (p, cid) for p in self.eval_kf_positions for cid in range(10)
        ]

        # Probe raw JPEG dimensions.
        probe = cv2.imread(str(self._rgb_paths[0][0]), cv2.IMREAD_COLOR)
        if probe is None:
            raise FileNotFoundError(f"Failed to read probe frame: {self._rgb_paths[0][0]}")
        h0, w0 = probe.shape[:2]
        self._raw_hw: tuple[int, int] = (int(h0), int(w0))

        # Static per-lens drone masks (True = valid scene pixel).
        self.drone_mask_stats: dict[str, Any] | None = None
        if drone_mask_path is not None and Path(drone_mask_path).is_file():
            m_top_raw, m_bot_raw = load_drone_masks(drone_mask_path)
        elif use_drone_mask and len(self._rgb_paths) >= 2:
            res = compute_static_drone_masks(self.manifest_path, out_dir=mask_out_dir)
            m_top_raw = res["mask_top"]
            m_bot_raw = res["mask_bot"]
            self.drone_mask_stats = res["stats"]
        else:
            yy_c, xx_c = np.mgrid[0:h0, 0:w0].astype(np.float32)
            rad_c = np.hypot(xx_c - (w0 - 1) * 0.5, yy_c - (h0 - 1) * 0.5) / (min(w0, h0) * 0.5)
            circle = rad_c <= 0.96
            m_top_raw = circle
            m_bot_raw = circle

        m_top_full = resize_mask(m_top_raw, w0, h0)
        m_bot_full = resize_mask(m_bot_raw, w0, h0)

        self._R_crops = build_single_lens_crop_rotations(self.tilt_deg)
        intr_top = _lens_intrinsics_for_raw(self.cameras, 0, self._raw_hw)
        intr_bot = _lens_intrinsics_for_raw(self.cameras, 1, self._raw_hw)
        max_th_rad = math.radians(float(max_theta_deg))

        yy, xx = np.mgrid[0 : self.height, 0 : self.width].astype(np.float32)
        dirs_crop = np.stack(
            [(xx - cx_pin) / f_pin, (yy - cy_pin) / f_pin, np.ones_like(xx)],
            axis=-1,
        )
        dirs_crop /= np.linalg.norm(dirs_crop, axis=-1, keepdims=True)

        # Rolling shutter: every keyframe shifts the maps by a smooth offset, computed on a coarse grid.
        self._rates = (self.cameras.rate_top, self.cameras.rate_bot)
        self._lens_intr = (intr_top, intr_bot)
        self._coarse = 33
        step = (self.width - 1) / (self._coarse - 1)
        self._coarse_at = (xx / step, yy / step)
        coarse = np.linspace(0, self.width - 1, self._coarse)
        cu, cv_ = np.meshgrid(coarse, coarse)
        self._coarse_dirs = np.stack([(cu - cx_pin) / f_pin, (cv_ - cy_pin) / f_pin, np.ones_like(cu)], axis=-1)

        self._maps: list[tuple[np.ndarray, np.ndarray | None]] = []
        self._crop_masks_np: list[np.ndarray] = []
        self._crop_all_valid: list[bool] = []
        for cid in range(10):
            lid = CROP_LENS_IDS[cid]
            dirs_lens = dirs_crop @ self._R_crops[cid]
            f_kb, cx_kb, cy_kb, k1, k2, k3, k4 = intr_top if lid == 0 else intr_bot
            u, v, theta = _project_kb4_grid(dirs_lens, f_kb, cx_kb, cy_kb, k1, k2, k3, k4)
            factory = self.cameras.factory_top if lid == 0 else self.cameras.factory_bot
            if factory is not None:
                # Rays past the usable circle are masked below; clamp them to keep the inversion defined.
                u_raw, v_raw = factory.ideal_to_raw(u, v, w0)
                usable = theta <= max_th_rad
                u = np.where(usable, u_raw, -1.0).astype(np.float32)
                v = np.where(usable, v_raw, -1.0).astype(np.float32)
            self._maps.append(cv2.convertMaps(u, v, cv2.CV_16SC2) if self._rates[lid] is None else (np.dstack([u, v]), None))

            lens_mask_full = m_top_full if lid == 0 else m_bot_full
            in_bounds = (u >= 0.0) & (u <= float(w0 - 1)) & (v >= 0.0) & (v <= float(h0 - 1)) & (theta <= max_th_rad)
            ui = np.clip(np.rint(u).astype(np.int32), 0, w0 - 1)
            vi = np.clip(np.rint(v).astype(np.int32), 0, h0 - 1)
            crop_mask = np.ascontiguousarray(in_bounds & lens_mask_full[vi, ui], dtype=bool)
            self._crop_masks_np.append(crop_mask)
            self._crop_all_valid.append(bool(crop_mask.all()))

        self.max_cache_items = max(10, int(max_cache_items))
        self._cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._nvme_cache_dir: Path | None = Path(nvme_cache_dir).resolve() if nvme_cache_dir is not None else None
        self._nvme_ready: set[tuple[int, int]] = set()
        self._w2c_crops: dict[tuple[int, int], np.ndarray] = {}
        self._refined_lens_w2c: dict[tuple[int, int], np.ndarray] = {}
        self._dev_static: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._dev_masks: dict[str, list[torch.Tensor]] = {}
        self._pinned_rgb_buf: torch.Tensor | None = None

    def use_half_pixel_centres(self) -> None:
        """Make ``K`` count pixel i as centred at i + 0.5, as gsplat and the native engine do.

        The crops are sampled with pixel i centred at i, so without this the renderer sees every crop half a
        pixel off. The Python trainer keeps the old ``K``, and its models must be evaluated the same way.
        """
        if self.K[0, 2] == (self.width - 1) * 0.5:
            self.K[:2, 2] += 0.5
            self._dev_static.clear()

    def set_pose_refinement(self, state: dict[str, Any] | None) -> None:
        """Serve refined lens poses from now on (keyframes missing from *state* get interpolated corrections)."""
        self._refined_lens_w2c = (
            build_refined_lens_w2c(self.cameras, state, interpolate_kfs=list(range(len(self.cameras.frame_idx))))
            if state is not None
            else {}
        )
        self._w2c_crops.clear()

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def _crop_maps(self, kf_pos: int, cid: int) -> tuple[np.ndarray, np.ndarray | None]:
        """``cv2.remap`` maps of a crop, as if all rows had been read together with the middle one."""
        lid = CROP_LENS_IDS[cid]
        rates = self._rates[lid]
        if rates is None:
            return self._maps[cid]
        offsets = source_offsets(
            self._coarse_dirs @ self._R_crops[cid], rates[kf_pos], self._lens_intr[lid], self._raw_hw[0], self.cameras.readout_s
        )
        return self._maps[cid][0] + cv2.remap(offsets, *self._coarse_at, cv2.INTER_LINEAR), None

    def _render_keyframe_crops(self, kf_pos: int) -> list[tuple[int, np.ndarray]]:
        """Thread-safe pure synthesis of 10 single-lens crops (zero cross-lens blending)."""
        front_path, rear_path = self._rgb_paths[kf_pos]
        bgr_t = cv2.imread(str(front_path), cv2.IMREAD_COLOR)
        if bgr_t is None:
            raise FileNotFoundError(f"Failed to read front RGB frame: {front_path}")
        bgr_b = cv2.imread(str(rear_path), cv2.IMREAD_COLOR)
        if bgr_b is None:
            raise FileNotFoundError(f"Failed to read rear RGB frame: {rear_path}")

        h0, w0 = self._raw_hw
        if bgr_t.shape[:2] != (h0, w0):
            bgr_t = cv2.resize(bgr_t, (w0, h0), interpolation=cv2.INTER_AREA)
        if bgr_b.shape[:2] != (h0, w0):
            bgr_b = cv2.resize(bgr_b, (w0, h0), interpolation=cv2.INTER_AREA)

        rgb_t = cv2.cvtColor(bgr_t, cv2.COLOR_BGR2RGB)
        rgb_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB)

        out: list[tuple[int, np.ndarray]] = []
        for cid in range(10):
            src = rgb_t if CROP_LENS_IDS[cid] == 0 else rgb_b
            m1, m2 = self._crop_maps(kf_pos, cid)
            crop_u8 = cv2.remap(
                src,
                m1,
                m2,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            out.append((cid, np.ascontiguousarray(crop_u8, dtype=np.uint8)))
        return out

    def _nvme_crop_path(self, kf_pos: int, crop_id: int) -> Path:
        assert self._nvme_cache_dir is not None
        return self._nvme_cache_dir / f"kf{kf_pos:04d}_c{crop_id}.npy"

    def _synthesize_keyframe_crops(self, kf_pos: int) -> None:
        for cid, crop_u8 in self._render_keyframe_crops(int(kf_pos)):
            key = (int(kf_pos), int(cid))
            self._cache[key] = crop_u8
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_cache_items:
                self._cache.popitem(last=False)

    def _load_crop_rgb(self, kf_pos: int, crop_id: int) -> np.ndarray:
        key = (int(kf_pos), int(crop_id))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        if self._nvme_cache_dir is not None and key in self._nvme_ready:
            p = self._nvme_crop_path(kf_pos, crop_id)
            if p.is_file():
                arr = np.ascontiguousarray(np.load(p), dtype=np.uint8)
                self._cache[key] = arr
                self._cache.move_to_end(key)
                while len(self._cache) > self.max_cache_items:
                    self._cache.popitem(last=False)
                return arr
        self._synthesize_keyframe_crops(int(kf_pos))
        return self._cache[key]

    def write_train_crops(self, max_workers: int | None = None) -> int:
        """Write every training crop to the NVMe cache directory; returns how many."""
        if self._nvme_cache_dir is None:
            raise ValueError("No nvme_cache_dir to write crops to.")
        self._nvme_cache_dir.mkdir(parents=True, exist_ok=True)

        def write(kf_pos: int) -> int:
            crops = self._render_keyframe_crops(kf_pos)
            for cid, crop_u8 in crops:
                np.save(self._nvme_crop_path(kf_pos, cid), crop_u8)
                self._nvme_ready.add((kf_pos, cid))
            return len(crops)

        kfs = [int(kf) for kf in self.train_kf_positions]
        workers = max(1, min(int(max_workers or min(8, os.cpu_count() or 4)), len(kfs)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return sum(ex.map(write, kfs))

    def preload_train_views(
        self,
        *,
        max_workers: int | None = None,
        max_ram_frac: float = 0.25,
    ) -> dict[str, Any]:
        """Preload training crops into RAM (auto-capped at *max_ram_frac*) or NVMe cache."""
        n_views = len(self.train_views)
        bytes_per_view = int(self.height) * int(self.width) * 3
        needed_bytes = n_views * bytes_per_view
        avail_ram = _available_system_ram_bytes()
        ram_ok = (n_views <= self.max_cache_items) and (
            avail_ram == 0 or needed_bytes <= int(avail_ram * float(max_ram_frac))
        )
        t0 = time.perf_counter()
        if ram_ok:
            kfs_to_load = [
                int(kf_pos)
                for kf_pos in self.train_kf_positions
                if not all((int(kf_pos), cid) in self._cache for cid in range(10))
            ]
            if kfs_to_load:
                workers = max(1, min(int(max_workers or min(8, os.cpu_count() or 4)), len(kfs_to_load)))
                if workers == 1:
                    results = [(kf, self._render_keyframe_crops(kf)) for kf in kfs_to_load]
                else:
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        rendered = list(ex.map(self._render_keyframe_crops, kfs_to_load))
                    results = list(zip(kfs_to_load, rendered))
                for kf_pos, crops in results:
                    for cid, crop_u8 in crops:
                        key = (int(kf_pos), int(cid))
                        self._cache[key] = crop_u8
                        self._cache.move_to_end(key)
                        while len(self._cache) > self.max_cache_items:
                            self._cache.popitem(last=False)
            return {
                "mode": "ram",
                "preloaded": len(self._cache),
                "kfs_synthesized": len(kfs_to_load),
                "ram_mb": round((len(self._cache) * bytes_per_view) / (1024 ** 2), 1),
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "skipped_reason": None,
            }

        if self._nvme_cache_dir is not None:
            total = self.write_train_crops(max_workers)
            return {
                "mode": "nvme_ring",
                "preloaded": total,
                "kfs_synthesized": len(self.train_kf_positions),
                "ram_mb": round((len(self._cache) * bytes_per_view) / (1024 ** 2), 1),
                "nvme_mb": round((total * bytes_per_view) / (1024 ** 2), 1),
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "skipped_reason": None,
            }

        reason = (
            f"train_views ({n_views}) > max_cache_items ({self.max_cache_items})"
            if n_views > self.max_cache_items
            else f"needed_bytes ({needed_bytes / (1024**2):.1f} MB) > {int(max_ram_frac * 100)}% of avail RAM"
        )
        return {
            "mode": "lazy",
            "preloaded": 0,
            "needed_mb": round(needed_bytes / (1024 ** 2), 1),
            "avail_ram_mb": round(avail_ram / (1024 ** 2), 1) if avail_ram > 0 else None,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "skipped_reason": reason,
        }

    @property
    def crop_masks(self) -> list[np.ndarray]:
        """Per crop, which pixels show the scene and not the drone."""
        return self._crop_masks_np

    def crop_w2c(self, kf_pos: int, crop_id: int, lens_w2c: np.ndarray | None = None) -> np.ndarray:
        """World-to-camera matrix of one crop, from the refined lens pose if there is one, or from *lens_w2c*."""
        wkey = (int(kf_pos), int(crop_id))
        cached = self._w2c_crops.get(wkey) if lens_w2c is None else None
        if cached is not None:
            return cached
        lid = CROP_LENS_IDS[wkey[1]]
        lens = lens_w2c if lens_w2c is not None else self._refined_lens_w2c.get((wkey[0], lid))
        if lens is None:
            lens = self.cameras.w2c_top[kf_pos] if lid == 0 else self.cameras.w2c_bot[kf_pos]
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = self._R_crops[wkey[1]] @ lens[:3, :3]
        w2c[:3, 3] = self._R_crops[wkey[1]] @ lens[:3, 3]
        if lens_w2c is None:
            self._w2c_crops[wkey] = w2c
        return w2c

    def get_view(
        self,
        kf_pos: int,
        crop_id: int,
        device: str | torch.device = "cuda:0",
        *,
        need_depth: bool = False,
        lens_w2c_override: np.ndarray | None = None,
    ) -> FisheyeFrameSample:
        """Return one unstitched single-lens pinhole crop with exact camera center & drone mask."""
        del need_depth
        cid = int(crop_id)
        if cid < 0 or cid >= 10:
            raise IndexError(f"Single-lens crop_id out of range [0, 9]: {cid}")
        dev = torch.device(device)
        rgb_u8 = self._load_crop_rgb(kf_pos, cid)

        if dev.type == "cuda":
            if (
                self._pinned_rgb_buf is None
                or tuple(self._pinned_rgb_buf.shape) != (self.height, self.width, 3)
            ):
                self._pinned_rgb_buf = torch.empty(
                    (self.height, self.width, 3), dtype=torch.uint8, pin_memory=True
                )
            self._pinned_rgb_buf.copy_(torch.from_numpy(rgb_u8))
            rgb_t = self._pinned_rgb_buf.to(device=dev, non_blocking=True).float().mul_(1.0 / 255.0)
        else:
            rgb_t = torch.from_numpy(rgb_u8).to(device=dev, dtype=torch.float32).mul_(1.0 / 255.0)

        w2c_crop = self.crop_w2c(kf_pos, cid, lens_w2c_override)

        dkey = str(dev)
        static = self._dev_static.get(dkey)
        if static is None:
            static = (
                torch.from_numpy(self.K).to(device=dev, dtype=torch.float32).unsqueeze(0),
                torch.from_numpy(self._radial_zero).to(device=dev, dtype=torch.float32),
                torch.empty((0, 0), device=dev, dtype=torch.float32),
            )
            self._dev_static[dkey] = static
            self._dev_masks[dkey] = [
                torch.from_numpy(m).to(device=dev, dtype=torch.bool) for m in self._crop_masks_np
            ]
        k_t, rad_t, empty_d = static
        mask_t = self._dev_masks[dkey][cid]

        return FisheyeFrameSample(
            kf_pos=int(kf_pos),
            frame_idx=int(self._frame_indices[kf_pos]),
            lens_id=cid,
            rgb=rgb_t,
            depth_m=empty_d,
            viewmat=torch.from_numpy(w2c_crop).to(device=dev, dtype=torch.float32).unsqueeze(0),
            K=k_t,
            radial=rad_t,
            mask=mask_t,
            camera_model="pinhole",
            all_valid_mask=self._crop_all_valid[cid],
        )

    def save_crop_grid(
        self,
        kf_pos: int,
        out_path: Path | str,
        *,
        show_mask: bool = True,
        tile_res: int = 384,
        jpeg_quality: int = 92,
    ) -> Path:
        """Render a 2x5 contact sheet (row 1: top lens 0..4, row 2: bottom lens 5..9)."""
        tiles: list[np.ndarray] = []
        for cid in range(10):
            rgb = self._load_crop_rgb(kf_pos, cid).copy()
            if show_mask and not self._crop_all_valid[cid]:
                bad = ~self._crop_masks_np[cid]
                rgb[bad] = (0.35 * rgb[bad].astype(np.float32) + 0.65 * np.array([255.0, 40.0, 40.0])).astype(np.uint8)
            tile = cv2.resize(rgb, (tile_res, tile_res), interpolation=cv2.INTER_AREA)
            masked_pct = (1.0 - float(self._crop_masks_np[cid].mean())) * 100.0
            cv2.putText(
                tile,
                f"{CROP_NAMES[cid]} (m={masked_pct:.1f}%)",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 240, 80),
                2,
                cv2.LINE_AA,
            )
            tiles.append(tile)
        row_top = np.concatenate(tiles[:5], axis=1)
        row_bot = np.concatenate(tiles[5:], axis=1)
        grid = np.concatenate([row_top, row_bot], axis=0)
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        return out
