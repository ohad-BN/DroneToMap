"""Bounded-RAM streaming dual-fisheye dataset with deterministic 10% eval split (M4.P3.1)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2  # type: ignore
import numpy as np
import torch

from d2m.depth.model import load_depth_manifest, load_depth_npz
from d2m.gs.camera import FisheyeCameraSet, load_fisheye_cameras
from d2m.osv.schema import load_manifest
from d2m.pose.rig import active_circle_mask, project_kb, scale_principal_point


@dataclass
class FisheyeFrameSample:
    """One dual-fisheye view transferred on demand to the target compute device."""

    kf_pos: int
    frame_idx: int
    lens_id: int              # 0 = front/top, 1 = rear/bottom
    rgb: torch.Tensor         # [H, W, 3] float32 in [0, 1]
    depth_m: torch.Tensor     # [H, W] float32 metric depth
    viewmat: torch.Tensor     # [1, 4, 4] float32 world-to-camera
    K: torch.Tensor           # [1, 3, 3] float32
    radial: torch.Tensor      # [1, 4] float32 (k1, k2, 0, 0)
    mask: torch.Tensor        # [H, W] bool active fisheye circle
    camera_model: str = "fisheye"
    all_valid_mask: bool = False


def _camera_centers_from_w2c(w2c: np.ndarray) -> np.ndarray:
    """Convert ``[N, 4, 4]`` world-to-camera matrices to ``[N, 3]`` world centers."""
    R = w2c[:, :3, :3]
    t = w2c[:, :3, 3]
    return -np.einsum("nji,nj->ni", R, t)


def _resolve_existing_path(raw_path: str, base_dir: Path, fallback_dir: Path | None = None) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    cand = base_dir / p
    if cand.exists():
        return cand
    if fallback_dir is not None:
        cand_fb = fallback_dir / p
        if cand_fb.exists():
            return cand_fb
    return cand


class StreamingFisheyeDataset:
    """Streaming dual-fisheye dataset with bounded CPU LRU cache (zero pinned VRAM)."""

    def __init__(
        self,
        manifest_json: Path | str,
        depth_manifest_json: Path | str | None = None,
        poses_json: Path | str | None = None,
        *,
        work_res: int | None = None,
        valid_frac: float | None = None,
        max_cache_items: int = 384,
        holdout_mod: int = 10,
        holdout_rem: int = 5,
        default_median_depth_m: float = 10.0,
        min_depth_m: float = 0.3,
        max_depth_m: float = 60.0,
    ) -> None:
        if poses_json is None:
            raise ValueError("poses_json is required for StreamingFisheyeDataset.")
        self.manifest_path = Path(manifest_json).resolve()
        self.poses_path = Path(poses_json).resolve()
        self.cameras: FisheyeCameraSet = load_fisheye_cameras(self.poses_path)

        has_depth = depth_manifest_json is not None and Path(depth_manifest_json).is_file()
        self.depth_manifest_path: Path | None = (
            Path(depth_manifest_json).resolve() if has_depth and depth_manifest_json is not None else None
        )
        self.depth_manifest = load_depth_manifest(self.depth_manifest_path) if self.depth_manifest_path is not None else None

        # Optional sibling M3 sparse landmarks for hybrid/landmark init and depth-scale anchoring.
        sparse_path = self.poses_path.parent / "sparse_points.npz"
        if sparse_path.exists():
            sp = np.load(sparse_path)
            self.sparse_xyz: np.ndarray | None = (
                sp["xyz"].astype(np.float32) if "xyz" in sp else None
            )
            self.sparse_rgb: np.ndarray | None = (
                sp["rgb"].astype(np.float32) if "rgb" in sp else None
            )
        else:
            self.sparse_xyz = None
            self.sparse_rgb = None

        # Target working resolution (default matches calibrated camera intrinsics).
        if work_res is None:
            self.width = int(self.cameras.width)
            self.height = int(self.cameras.height)
            self.K = self.cameras.K.copy()
        else:
            res = int(work_res)
            sx = res / float(self.cameras.width)
            sy = res / float(self.cameras.height)
            self.width = res
            self.height = res
            self.K = self.cameras.K.copy()
            self.K[0, 0] *= sx
            self.K[1, 1] *= sy
            self.K[0, 2] = scale_principal_point(self.K[0, 2], sx)
            self.K[1, 2] = scale_principal_point(self.K[1, 2], sy)

        eff_valid_frac = float(valid_frac) if valid_frac is not None else self.cameras.fov_valid_frac
        self.mask_np: np.ndarray = active_circle_mask(
            self.width,
            self.height,
            valid_frac=eff_valid_frac,
        )
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.max_cache_items = max(1, int(max_cache_items))
        self._cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._max_depth_cache_items = self.max_cache_items
        self._depth_cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()

        # Align entries to camera keyframe order by frame_idx (depth optional for landmark-init modes).
        self._rgb_paths: list[tuple[Path, Path]] = []
        self._depth_paths: list[tuple[Path, Path]] = []
        self._frame_indices: list[int] = []
        manifest_dir = self.manifest_path.parent

        if self.depth_manifest is not None and self.depth_manifest_path is not None:
            depth_by_idx = {int(e.frame_idx): e for e in self.depth_manifest.entries}
            depth_dir = self.depth_manifest_path.parent
            for raw_idx in self.cameras.frame_idx.tolist():
                fidx = int(raw_idx)
                if fidx not in depth_by_idx:
                    raise KeyError(
                        f"frame_idx={fidx} from poses.json missing in depth manifest {self.depth_manifest_path}"
                    )
                entry = depth_by_idx[fidx]
                front_rgb = _resolve_existing_path(entry.front_rgb_path, manifest_dir, depth_dir)
                rear_rgb = _resolve_existing_path(entry.rear_rgb_path, manifest_dir, depth_dir)
                front_d = _resolve_existing_path(entry.front_depth_path, depth_dir)
                rear_d = _resolve_existing_path(entry.rear_depth_path, depth_dir)
                self._rgb_paths.append((front_rgb, rear_rgb))
                self._depth_paths.append((front_d, rear_d))
                self._frame_indices.append(fidx)
        else:
            m1 = load_manifest(self.manifest_path)
            kf_by_idx = {int(k.frame_idx): k for k in m1.keyframes}
            for raw_idx in self.cameras.frame_idx.tolist():
                fidx = int(raw_idx)
                if fidx not in kf_by_idx:
                    raise KeyError(
                        f"frame_idx={fidx} from poses.json missing in M1 manifest {self.manifest_path}"
                    )
                kf = kf_by_idx[fidx]
                if not kf.front_path or not kf.rear_path:
                    raise FileNotFoundError(
                        f"Keyframe frame_idx={fidx} missing front_path/rear_path in {self.manifest_path}"
                    )
                front_rgb = _resolve_existing_path(kf.front_path, manifest_dir)
                rear_rgb = _resolve_existing_path(kf.rear_path, manifest_dir)
                self._rgb_paths.append((front_rgb, rear_rgb))
                self._frame_indices.append(fidx)

        n_kf = len(self._frame_indices)
        centers = _camera_centers_from_w2c(self.cameras.w2c_bot)
        if n_kf >= 2:
            span = float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0)))
            self.scene_scale_m = max(span, 1.0)
        else:
            self.scene_scale_m = 10.0

        # Deterministic 10% held-out eval split.
        self.eval_kf_positions: list[int] = [
            p for p in range(n_kf) if (p % holdout_mod) == holdout_rem
        ]
        self.train_kf_positions: list[int] = [
            p for p in range(n_kf) if (p % holdout_mod) != holdout_rem
        ]
        self.train_views: list[tuple[int, int]] = [
            (p, lens) for p in self.train_kf_positions for lens in (0, 1)
        ]
        self.eval_views: list[tuple[int, int]] = [
            (p, lens) for p in self.eval_kf_positions for lens in (0, 1)
        ]

        # Global metric depth scale anchoring relative Depth Anything V2 maps to M3 coordinates.
        self.depth_scale: float = (
            self._estimate_depth_scale(default_median_depth_m) if self._depth_paths else 1.0
        )

    def _estimate_depth_scale(self, default_median_depth_m: float) -> float:
        ratios: list[float] = []
        n_kf = len(self._frame_indices)
        sample_step = max(1, n_kf // 8)
        f = float(self.K[0, 0])
        cx = float(self.K[0, 2])
        cy = float(self.K[1, 2])
        k1 = float(self.cameras.radial_coeffs[0])
        k2 = float(self.cameras.radial_coeffs[1])

        if self.sparse_xyz is not None and len(self.sparse_xyz) > 0:
            pts_w = torch.from_numpy(self.sparse_xyz).double()
            fin = torch.isfinite(pts_w).all(dim=1)
            pts_w = pts_w[fin]
            if len(pts_w) > 0:
                for pos in range(0, n_kf, sample_step):
                    for lens_id in (0, 1):
                        d_path = self._depth_paths[pos][lens_id]
                        if not d_path.exists():
                            continue
                        w2c = self.cameras.w2c_top[pos] if lens_id == 0 else self.cameras.w2c_bot[pos]
                        R = torch.from_numpy(w2c[:3, :3]).double()
                        t = torch.from_numpy(w2c[:3, 3]).double()
                        pts_c = pts_w @ R.T + t
                        uv, radial_dist, valid = project_kb(pts_c, f, cx, cy, k1, k2)
                        valid = valid & (pts_c[:, 2] > 0.3) & (radial_dist > 0.3)
                        if not bool(valid.any()):
                            continue
                        u = torch.round(uv[:, 0]).long()
                        v = torch.round(uv[:, 1]).long()
                        in_b = valid & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
                        if not bool(in_b.any()):
                            continue
                        d_rel = load_depth_npz(d_path)
                        if d_rel.shape != (self.height, self.width):
                            d_rel = cv2.resize(d_rel, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
                        uu = u[in_b].numpy()
                        vv = v[in_b].numpy()
                        in_circle = self.mask_np[vv, uu]
                        if not bool(in_circle.any()):
                            continue
                        sampled_rel = d_rel[vv[in_circle], uu[in_circle]]
                        sampled_dist = radial_dist[in_b].numpy()[in_circle]
                        ok = np.isfinite(sampled_rel) & (sampled_rel > 1e-3) & np.isfinite(sampled_dist)
                        if ok.any():
                            ratios.extend((sampled_dist[ok] / sampled_rel[ok]).tolist())

        if len(ratios) >= 10:
            scale = float(np.median(np.asarray(ratios, dtype=np.float64)))
            return float(np.clip(scale, 0.2, 20.0))

        # Fallback: anchor median relative depth inside active mask to default_median_depth_m.
        medians: list[float] = []
        for pos in range(0, n_kf, sample_step):
            for lens_id in (0, 1):
                d_path = self._depth_paths[pos][lens_id]
                if not d_path.exists():
                    continue
                d_rel = load_depth_npz(d_path)
                if d_rel.shape != (self.height, self.width):
                    d_rel = cv2.resize(d_rel, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
                vals = d_rel[self.mask_np]
                vals = vals[np.isfinite(vals) & (vals > 1e-3)]
                if vals.size > 0:
                    medians.append(float(np.median(vals)))
        if medians:
            med = max(float(np.median(medians)), 1e-3)
            return float(np.clip(default_median_depth_m / med, 0.2, 20.0))
        return 1.0

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def _load_cpu_rgb(self, kf_pos: int, lens_id: int) -> np.ndarray:
        key = (int(kf_pos), int(lens_id))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        rgb_path = self._rgb_paths[kf_pos][lens_id]
        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read RGB frame: {rgb_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != self.width or rgb.shape[0] != self.height:
            rgb = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)

        self._cache[key] = rgb_u8
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_cache_items:
            self._cache.popitem(last=False)
        return rgb_u8

    def _load_cpu_depth(self, kf_pos: int, lens_id: int) -> np.ndarray:
        if not self._depth_paths:
            raise RuntimeError("Depth maps requested, but dataset has no depth_manifest_json.")
        key = (int(kf_pos), int(lens_id))
        if key in self._depth_cache:
            self._depth_cache.move_to_end(key)
            return self._depth_cache[key]

        depth_path = self._depth_paths[kf_pos][lens_id]
        depth_rel = load_depth_npz(depth_path)
        if depth_rel.shape[1] != self.width or depth_rel.shape[0] != self.height:
            depth_rel = cv2.resize(depth_rel, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        depth_m = np.nan_to_num(
            depth_rel * self.depth_scale,
            nan=self.max_depth_m,
            posinf=self.max_depth_m,
            neginf=self.min_depth_m,
        )
        depth_m = np.clip(depth_m, self.min_depth_m, self.max_depth_m).astype(np.float16)

        self._depth_cache[key] = depth_m
        self._depth_cache.move_to_end(key)
        while len(self._depth_cache) > self._max_depth_cache_items:
            self._depth_cache.popitem(last=False)
        return depth_m

    def get_view(
        self,
        kf_pos: int,
        lens_id: int,
        device: str | torch.device = "cuda:0",
        *,
        need_depth: bool = True,
    ) -> FisheyeFrameSample:
        """Load one view from CPU LRU cache and transfer only that view to *device*."""
        dev = torch.device(device)
        rgb_u8 = self._load_cpu_rgb(kf_pos, lens_id)
        rgb_t = torch.from_numpy(rgb_u8).to(device=dev, dtype=torch.float32).div_(255.0)
        if need_depth:
            depth_np = self._load_cpu_depth(kf_pos, lens_id)
            depth_t = torch.from_numpy(depth_np).to(device=dev, dtype=torch.float32)
        else:
            depth_t = torch.empty((0, 0), device=dev, dtype=torch.float32)
        w2c = self.cameras.w2c_top[kf_pos] if lens_id == 0 else self.cameras.w2c_bot[kf_pos]

        return FisheyeFrameSample(
            kf_pos=int(kf_pos),
            frame_idx=int(self._frame_indices[kf_pos]),
            lens_id=int(lens_id),
            rgb=rgb_t,
            depth_m=depth_t,
            viewmat=torch.from_numpy(w2c).to(device=dev, dtype=torch.float32).unsqueeze(0),
            K=torch.from_numpy(self.K).to(device=dev, dtype=torch.float32).unsqueeze(0),
            radial=torch.from_numpy(self.cameras.radial_coeffs).to(device=dev, dtype=torch.float32).unsqueeze(0),
            mask=torch.from_numpy(self.mask_np).to(device=dev, dtype=torch.bool),
        )
