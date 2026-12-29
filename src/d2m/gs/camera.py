"""Native gsplat dual-fisheye camera adapter loading M3 poses.json / cameras.npz (M4.P1.1)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from d2m.pose.factory_lens import FactoryLens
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
    K_top: np.ndarray | None = None          # [3, 3] float32 independent top lens
    K_bot: np.ndarray | None = None          # [3, 3] float32 independent bottom lens
    radial_top: np.ndarray | None = None     # [4] float32 (k1, k2, k3, k4)
    radial_bot: np.ndarray | None = None     # [4] float32 (k1, k2, k3, k4)
    # Exact raw-pixel models; without them K_* / radial_* describe the raw frames directly.
    factory_top: FactoryLens | None = None
    factory_bot: FactoryLens | None = None
    # Poses are those of the middle row; set when the pose solve corrected for the rolling shutter.
    rate_top: np.ndarray | None = None       # [N, 3] rad/s in camera axes
    rate_bot: np.ndarray | None = None       # [N, 3]
    readout_s: float = 0.0

    def __post_init__(self) -> None:
        if self.K_top is None:
            self.K_top = self.K.copy()
        if self.K_bot is None:
            self.K_bot = self.K.copy()
        if self.radial_top is None:
            self.radial_top = self.radial_coeffs.copy()
        if self.radial_bot is None:
            self.radial_bot = self.radial_coeffs.copy()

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
    intr_top = pm.top_lens
    intr_bot = pm.bottom_lens

    K_top = np.array(
        [[intr_top.f, 0.0, intr_top.cx], [0.0, intr_top.f, intr_top.cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    radial_top = np.array([intr_top.k1, intr_top.k2, intr_top.k3, intr_top.k4], dtype=np.float32)

    K_bot = np.array(
        [[intr_bot.f, 0.0, intr_bot.cx], [0.0, intr_bot.f, intr_bot.cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    radial_bot = np.array([intr_bot.k1, intr_bot.k2, intr_bot.k3, intr_bot.k4], dtype=np.float32)

    rates: dict[str, np.ndarray | float] = {}
    if "rate_body" in cam_data:
        rate = cam_data["rate_body"]
        rates = {
            "rate_top": rate @ np.array(pm.top_extrinsic.R_cam_from_body_3x3).T,
            "rate_bot": rate @ np.array(pm.bottom_extrinsic.R_cam_from_body_3x3).T,
            "readout_s": float(cam_data["readout_s"]),
        }
    return FisheyeCameraSet(
        frame_idx=cam_data["frame_idx"].astype(np.int32),
        w2c_top=cam_data["w2c_top"].astype(np.float32),
        w2c_bot=cam_data["w2c_bot"].astype(np.float32),
        K=K_bot,
        radial_coeffs=radial_bot,
        width=int(intr_bot.width),
        height=int(intr_bot.height),
        fov_valid_frac=float(intr_bot.fov_valid_frac),
        enu_origin_m=cam_data["enu_origin_m"].astype(np.float64),
        K_top=K_top,
        K_bot=K_bot,
        radial_top=radial_top,
        radial_bot=radial_bot,
        factory_top=FactoryLens(intr_top.factory) if intr_top.factory is not None else None,
        factory_bot=FactoryLens(intr_bot.factory) if intr_bot.factory is not None else None,
        **rates,  # type: ignore[arg-type]
    )
