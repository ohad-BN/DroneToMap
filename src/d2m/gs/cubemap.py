"""6-face virtual pinhole cubemap dataset synthesized from calibrated dual-fisheye frames."""
from __future__ import annotations

import ctypes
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
from d2m.gs.dataset import FisheyeFrameSample, StreamingFisheyeDataset
from d2m.pose.rig import scale_principal_point


def _available_system_ram_bytes() -> int:
    """Return available host RAM in bytes without extra dependencies (0 if unknown)."""
    try:
        if os.name == "nt":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullAvailPhys)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
    except (OSError, ValueError, AttributeError):
        pass
    return 0

# Orthonormal right-handed (det = +1) rotations relative to top_lens frame.
# Rows are [right, down, forward] in standard OpenCV pinhole camera convention.
FACE_NAMES: tuple[str, ...] = ("h0", "h90", "h180", "h270", "up", "down")

R_FACE_FROM_TOP: np.ndarray = np.array(
    [
        # Face 0 (horiz_0)
        [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
        # Face 1 (horiz_90)
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        # Face 2 (horiz_180)
        [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]],
        # Face 3 (horiz_270)
        [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]],
        # Face 4 (zenith_up)
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        # Face 5 (nadir_down)
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
    ],
    dtype=np.float32,
)


def _project_kb_grid(
    dirs_lens: np.ndarray,
    f_kb: float,
    cx_kb: float,
    cy_kb: float,
    k1: float,
    k2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ``[H, W, 3]`` unit rays in lens coordinates using Kannala-Brandt distortion."""
    x = dirs_lens[..., 0]
    y = dirs_lens[..., 1]
    z = dirs_lens[..., 2]
    r_xy = np.sqrt(x * x + y * y)
    theta = np.arctan2(r_xy, z)
    th2 = theta * theta
    th_d = theta * (1.0 + k1 * th2 + k2 * th2 * th2)
    scale = np.where(r_xy > 1e-8, th_d / np.maximum(r_xy, 1e-8), 1.0)
    u = (f_kb * x * scale + cx_kb).astype(np.float32)
    v = (f_kb * y * scale + cy_kb).astype(np.float32)
    return u, v, theta.astype(np.float32)


class StreamingCubemapDataset:
    """Synthesizes 6 distortion-free 96-deg pinhole faces per keyframe from dual-fisheye raw JPEGs.

    Eliminates the ``gsplat`` ``camera_model='fisheye'`` ``z_cam <= near_plane`` horizon culling
    bug where Avata 360's zenith/nadir lenses are both culled along the horizontal FPV equator.
    """

    def __init__(
        self,
        manifest_json: Path | str,
        depth_manifest_json: Path | str | None = None,
        poses_json: Path | str | None = None,
        *,
        work_res: int = 768,
        fov_deg: float = 96.0,
        max_cache_items: int = 1536,
        max_train_kfs: int | None = None,
        holdout_mod: int = 10,
        holdout_rem: int = 5,
    ) -> None:
        if poses_json is None:
            raise ValueError("poses_json is required for StreamingCubemapDataset.")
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
        # True camera bounding-sphere radius (splatfacto scene_scale convention).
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
        self.view_names: tuple[str, ...] = FACE_NAMES
        self.fov_deg: float = float(fov_deg)
        self.width: int = int(work_res)
        self.height: int = int(work_res)

        f_pin = (self.width * 0.5) / math.tan(math.radians(self.fov_deg * 0.5))
        cx_pin = (self.width - 1) * 0.5
        cy_pin = (self.height - 1) * 0.5
        self.K = np.array(
            [
                [f_pin, 0.0, cx_pin],
                [0.0, f_pin, cy_pin],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self._radial_zero = np.zeros((1, 4), dtype=np.float32)
        self.mask_np = np.ones((self.height, self.width), dtype=bool)

        self.train_views: list[tuple[int, int]] = [
            (p, face_id) for p in self.train_kf_positions for face_id in range(6)
        ]
        self.eval_views: list[tuple[int, int]] = [
            (p, face_id) for p in self.eval_kf_positions for face_id in range(6)
        ]

        # Inspect first frame to obtain raw JPEG resolution for exact Kannala-Brandt remap tables.
        first_front_path = self._rgb_paths[0][0]
        probe = cv2.imread(str(first_front_path), cv2.IMREAD_COLOR)
        if probe is None:
            raise FileNotFoundError(f"Failed to read probe frame: {first_front_path}")
        h0, w0 = probe.shape[:2]
        self._raw_hw: tuple[int, int] = (int(h0), int(w0))

        sx = float(w0) / float(self.cameras.width)
        sy = float(h0) / float(self.cameras.height)
        f_kb = float(self.cameras.K[0, 0]) * sx
        cx_kb = scale_principal_point(self.cameras.K[0, 2], sx)
        cy_kb = scale_principal_point(self.cameras.K[1, 2], sy)
        k1 = float(self.cameras.radial_coeffs[0])
        k2 = float(self.cameras.radial_coeffs[1])

        # Constant rig rotation from top_lens to bottom_lens coordinates.
        r_bot_from_top = (
            self.cameras.w2c_bot[0, :3, :3] @ self.cameras.w2c_top[0, :3, :3].T
        ).astype(np.float32)

        yy, xx = np.mgrid[0 : self.height, 0 : self.width].astype(np.float32)
        dirs_face = np.stack(
            [(xx - cx_pin) / f_pin, (yy - cy_pin) / f_pin, np.ones_like(xx)],
            axis=-1,
        )
        dirs_face /= np.linalg.norm(dirs_face, axis=-1, keepdims=True)

        self._maps_top: list[tuple[np.ndarray, np.ndarray]] = []
        self._maps_bot: list[tuple[np.ndarray, np.ndarray]] = []
        self._blend_w_top: list[np.ndarray] = []

        for face_id in range(6):
            r_f = R_FACE_FROM_TOP[face_id]
            # Column-vector transform: d_top = R_face_from_top^T @ d_face -> row form: d_face @ R_face_from_top
            dirs_top = dirs_face @ r_f
            dirs_bot = dirs_top @ r_bot_from_top.T

            u_t, v_t, th_t = _project_kb_grid(dirs_top, f_kb, cx_kb, cy_kb, k1, k2)
            u_b, v_b, th_b = _project_kb_grid(dirs_bot, f_kb, cx_kb, cy_kb, k1, k2)

            self._maps_top.append(cv2.convertMaps(u_t, v_t, cv2.CV_16SC2))
            self._maps_bot.append(cv2.convertMaps(u_b, v_b, cv2.CV_16SC2))

            if face_id == 4:
                w_top = np.ones((self.height, self.width, 1), dtype=np.float32)
            elif face_id == 5:
                w_top = np.zeros((self.height, self.width, 1), dtype=np.float32)
            else:
                diff_deg = np.degrees(th_b - th_t)
                w_top = np.clip((diff_deg + 4.0) / 8.0, 0.0, 1.0)[..., None].astype(np.float32)
            self._blend_w_top.append(w_top)

        self.max_cache_items = max(6, int(max_cache_items))
        self._cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._w2c_faces: dict[tuple[int, int], np.ndarray] = {}
        self._dev_static: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._pinned_rgb_buf: torch.Tensor | None = None

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def _render_keyframe_faces(self, kf_pos: int) -> list[tuple[int, np.ndarray]]:
        """Thread-safe pure synthesis of all 6 cubemap faces for *kf_pos* (no cache mutation)."""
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

        faces: list[tuple[int, np.ndarray]] = []
        for face_id in range(6):
            if face_id == 4:
                m1_t, m2_t = self._maps_top[face_id]
                face_u8 = cv2.remap(
                    rgb_t,
                    m1_t,
                    m2_t,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
            elif face_id == 5:
                m1_b, m2_b = self._maps_bot[face_id]
                face_u8 = cv2.remap(
                    rgb_b,
                    m1_b,
                    m2_b,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
            else:
                m1_t, m2_t = self._maps_top[face_id]
                m1_b, m2_b = self._maps_bot[face_id]
                samp_t = cv2.remap(
                    rgb_t,
                    m1_t,
                    m2_t,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                samp_b = cv2.remap(
                    rgb_b,
                    m1_b,
                    m2_b,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                w_top = self._blend_w_top[face_id]
                blended = samp_t.astype(np.float32) * w_top + samp_b.astype(np.float32) * (1.0 - w_top)
                face_u8 = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
            faces.append((face_id, np.ascontiguousarray(face_u8, dtype=np.uint8)))
        return faces

    def _synthesize_keyframe_faces(self, kf_pos: int) -> None:
        for face_id, face_u8 in self._render_keyframe_faces(int(kf_pos)):
            key = (int(kf_pos), int(face_id))
            self._cache[key] = face_u8
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_cache_items:
                self._cache.popitem(last=False)

    def preload_train_views(
        self,
        *,
        max_workers: int | None = None,
        max_ram_frac: float = 0.25,
    ) -> dict[str, Any]:
        """Parallel-preload all training cubemap faces into RAM if within cache & RAM budgets."""
        n_views = len(self.train_views)
        bytes_per_view = int(self.height) * int(self.width) * 3
        needed_bytes = n_views * bytes_per_view
        if n_views > self.max_cache_items:
            return {
                "preloaded": 0,
                "needed_mb": round(needed_bytes / (1024 ** 2), 1),
                "skipped_reason": f"train_views ({n_views}) > max_cache_items ({self.max_cache_items})",
            }
        avail_ram = _available_system_ram_bytes()
        if avail_ram > 0 and needed_bytes > int(avail_ram * float(max_ram_frac)):
            return {
                "preloaded": 0,
                "needed_mb": round(needed_bytes / (1024 ** 2), 1),
                "avail_ram_mb": round(avail_ram / (1024 ** 2), 1),
                "skipped_reason": f"needed_bytes exceeds {int(max_ram_frac * 100)}% of available RAM",
            }

        kfs_to_load = [
            int(kf_pos)
            for kf_pos in self.train_kf_positions
            if not all((int(kf_pos), fid) in self._cache for fid in range(6))
        ]
        t0 = time.perf_counter()
        if kfs_to_load:
            workers = max(1, min(int(max_workers or min(8, os.cpu_count() or 4)), len(kfs_to_load)))
            if workers == 1:
                results = [(kf, self._render_keyframe_faces(kf)) for kf in kfs_to_load]
            else:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    rendered = list(ex.map(self._render_keyframe_faces, kfs_to_load))
                results = list(zip(kfs_to_load, rendered))
            for kf_pos, faces in results:
                for face_id, face_u8 in faces:
                    key = (int(kf_pos), int(face_id))
                    self._cache[key] = face_u8
                    self._cache.move_to_end(key)
                    while len(self._cache) > self.max_cache_items:
                        self._cache.popitem(last=False)
        elapsed_s = round(time.perf_counter() - t0, 3)
        return {
            "preloaded": len(self._cache),
            "kfs_synthesized": len(kfs_to_load),
            "ram_mb": round((len(self._cache) * bytes_per_view) / (1024 ** 2), 1),
            "elapsed_s": elapsed_s,
            "skipped_reason": None,
        }

    def _load_face_rgb(self, kf_pos: int, face_id: int) -> np.ndarray:
        key = (int(kf_pos), int(face_id))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        self._synthesize_keyframe_faces(int(kf_pos))
        return self._cache[key]

    def get_fisheye_view(
        self,
        kf_pos: int,
        lens_id: int,
        device: str | torch.device = "cuda:0",
        *,
        need_depth: bool = True,
    ) -> FisheyeFrameSample:
        """Delegate raw dual-fisheye + depth loading for Stage 1 initialization & seeding."""
        return self.fisheye_ds.get_view(kf_pos, lens_id, device=device, need_depth=need_depth)

    def get_view(
        self,
        kf_pos: int,
        face_id: int,
        device: str | torch.device = "cuda:0",
        *,
        need_depth: bool = False,
    ) -> FisheyeFrameSample:
        """Return one distortion-free pinhole cubemap face on *device*."""
        del need_depth  # Cubemap views are photometric pinhole views without dense depth.
        dev = torch.device(device)
        fid = int(face_id)
        if fid < 0 or fid >= 6:
            raise IndexError(f"Cubemap face_id out of range [0, 5]: {fid}")

        rgb_u8 = self._load_face_rgb(kf_pos, fid)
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

        wkey = (int(kf_pos), fid)
        w2c_face = self._w2c_faces.get(wkey)
        if w2c_face is None:
            w2c_top = self.cameras.w2c_top[kf_pos]
            w2c_bot = self.cameras.w2c_bot[kf_pos]
            r_w2top = w2c_top[:3, :3]
            c_top = -(r_w2top.T @ w2c_top[:3, 3])
            r_w2bot = w2c_bot[:3, :3]
            c_bot = -(r_w2bot.T @ w2c_bot[:3, 3])

            if fid == 4:
                c_face = c_top
            elif fid == 5:
                c_face = c_bot
            else:
                c_face = 0.5 * (c_top + c_bot)

            r_w2face = R_FACE_FROM_TOP[fid] @ r_w2top
            t_w2face = -(r_w2face @ c_face)
            w2c_face = np.eye(4, dtype=np.float32)
            w2c_face[:3, :3] = r_w2face
            w2c_face[:3, 3] = t_w2face
            self._w2c_faces[wkey] = w2c_face

        dkey = str(dev)
        static = self._dev_static.get(dkey)
        if static is None:
            static = (
                torch.from_numpy(self.K).to(device=dev, dtype=torch.float32).unsqueeze(0),
                torch.from_numpy(self._radial_zero).to(device=dev, dtype=torch.float32),
                torch.from_numpy(self.mask_np).to(device=dev, dtype=torch.bool),
                torch.empty((0, 0), device=dev, dtype=torch.float32),
            )
            self._dev_static[dkey] = static
        k_t, rad_t, mask_t, empty_d = static

        return FisheyeFrameSample(
            kf_pos=int(kf_pos),
            frame_idx=int(self._frame_indices[kf_pos]),
            lens_id=fid,
            rgb=rgb_t,
            depth_m=empty_d,
            viewmat=torch.from_numpy(w2c_face).to(device=dev, dtype=torch.float32).unsqueeze(0),
            K=k_t,
            radial=rad_t,
            mask=mask_t,
            camera_model="pinhole",
            all_valid_mask=True,
        )
