"""Native gsplat dual-fisheye camera adapter loading M3 poses.json / cameras.npz (M4.P1.1)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from d2m.pose.rig import active_circle_mask
from d2m.pose.schema import load_pose_manifest


@dataclass
class FisheyeCameraSet:
    """Calibrated dual-fisheye camera arrays ready for gsplat ``camera_model='fisheye'``."""

    frame_idx: np.ndarray        # [N] int32
    w2c_top: np.ndarray          # [N, 4, 4] float32
    w2c_bot: np.ndarray          # [N, 4, 4] float32
    K: np.ndarray                # [3, 3] float32
    radial_coeffs: np.ndarray    # [4] float32 (k1, k2, 0, 0)
    width: int
    height: int
    fov_valid_frac: float
    enu_origin_m: np.ndarray     # [3] float64

    def get_viewmat(self, pos: int, lens_id: int, device: str | torch.device = "cuda:0") -> torch.Tensor:
        mat = self.w2c_top[pos] if lens_id == 0 else self.w2c_bot[pos]
        return torch.from_numpy(mat).to(device=device, dtype=torch.float32).unsqueeze(0)

    def get_K(self, device: str | torch.device = "cuda:0") -> torch.Tensor:
        return torch.from_numpy(self.K).to(device=device, dtype=torch.float32).unsqueeze(0)

    def get_radial(self, device: str | torch.device = "cuda:0") -> torch.Tensor:
        return torch.from_numpy(self.radial_coeffs).to(device=device, dtype=torch.float32).unsqueeze(0)

    def get_active_mask(self, device: str | torch.device = "cuda:0") -> torch.Tensor:
        mask_np = active_circle_mask(self.width, self.height, valid_frac=self.fov_valid_frac)
        return torch.from_numpy(mask_np).to(device=device, dtype=torch.bool)


def load_fisheye_cameras(poses_json: Path | str, *, cameras_npz: Path | str | None = None) -> FisheyeCameraSet:
    """Load M3 ``poses.json`` and sibling ``cameras.npz`` into a ``FisheyeCameraSet``."""
    p_path = Path(poses_json).resolve()
    c_path = Path(cameras_npz).resolve() if cameras_npz is not None else (p_path.parent / "cameras.npz")

    pm = load_pose_manifest(p_path)
    cam_data = np.load(c_path)
    intr = pm.bottom_lens  # shared Kannala-Brandt intrinsics from Stage B BA

    K = np.array(
        [
            [intr.f, 0.0, intr.cx],
            [0.0, intr.f, intr.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    radial = np.array([intr.k1, intr.k2, 0.0, 0.0], dtype=np.float32)

    return FisheyeCameraSet(
        frame_idx=cam_data["frame_idx"].astype(np.int32),
        w2c_top=cam_data["w2c_top"].astype(np.float32),
        w2c_bot=cam_data["w2c_bot"].astype(np.float32),
        K=K,
        radial_coeffs=radial,
        width=int(intr.width),
        height=int(intr.height),
        fov_valid_frac=float(intr.fov_valid_frac),
        enu_origin_m=cam_data["enu_origin_m"].astype(np.float64),
    )
