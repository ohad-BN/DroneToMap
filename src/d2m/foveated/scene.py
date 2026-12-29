"""Importance-sorted GPU Gaussian scene buffer for zero-alloc foveated dispatch (M6.P1.2)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from d2m.blindspots.visdom import load_ply_to_gaussian_model
from d2m.gs.init_points import rgb_to_sh0
from d2m.vram import release_cuda_cache


class GPUSceneBuffer:
    """Immutable, importance-sorted Gaussian buffers for high-FPS ``gsplat`` rendering.

    Gaussians are sorted once at load time in descending order of ``scale.prod() * opacity``
    so peripheral importance pruning is a **zero-allocation prefix slice ``[:k]``**.
    """

    def __init__(
        self,
        means: torch.Tensor,
        quats: torch.Tensor,
        scales: torch.Tensor,
        opacities: torch.Tensor,
        sh_full: torch.Tensor,
        *,
        sh_degree: int,
        source_path: str = "",
    ) -> None:
        with torch.no_grad():
            importance = scales.prod(dim=-1) * opacities
            order = torch.argsort(importance, descending=True)

            self.order = order  # row of the source file that each splat came from
            self.means = means[order].contiguous()
            self.quats = quats[order].contiguous()
            self.scales = scales[order].contiguous()
            self.opacities = opacities[order].contiguous()
            self.sh_full = sh_full[order].contiguous()
            self.sh0 = self.sh_full[:, :1, :].contiguous()
            self.importance = importance[order].contiguous()

        self.sh_degree = int(sh_degree)
        self.source_path = str(source_path)

    def recoloured(self, rgb: torch.Tensor) -> "GPUSceneBuffer":
        """The same splats (shared memory) with one plain colour each."""
        other = copy.copy(self)
        other.sh0 = other.sh_full = rgb_to_sh0(rgb).reshape(-1, 1, 3)
        other.sh_degree = 0
        return other

    @property
    def num_gaussians(self) -> int:
        return int(self.means.shape[0])

    @property
    def device(self) -> torch.device:
        return self.means.device

    @classmethod
    def from_ply(cls, ply_path: Path | str, *, device: str | torch.device = "cuda:0") -> "GPUSceneBuffer":
        """Load a binary little-endian 3DGS ``.ply`` file and sort once by importance."""
        p = Path(ply_path).resolve()
        model = load_ply_to_gaussian_model(p, device=device)
        with torch.no_grad():
            means = model.means.detach()
            quats = model.activated_quats().detach()
            scales = model.activated_scales().detach()
            opacities = model.activated_opacities().detach()
            sh_full = model.colors_sh(model.sh_degree).detach()
        return cls(means, quats, scales, opacities, sh_full, sh_degree=model.sh_degree, source_path=str(p))

    @classmethod
    def from_splat(cls, splat_path: Path | str, *, device: str | torch.device = "cuda:0") -> "GPUSceneBuffer":
        """Load a compact 32-byte/Gaussian ``.splat`` file (``SH0``) directly onto *device*."""
        p = Path(splat_path).resolve()
        raw = p.read_bytes()
        if len(raw) % 32 != 0:
            raise ValueError(f"Invalid .splat size ({len(raw)} bytes, not divisible by 32): {p}")
        n = len(raw) // 32
        if n == 0:
            raise ValueError(f"Empty .splat file: {p}")

        splat_dtype = np.dtype(
            [
                ("pos", "<f4", (3,)),
                ("scale", "<f4", (3,)),
                ("rgba", "u1", (4,)),
                ("rot", "u1", (4,)),
            ]
        )
        records = np.frombuffer(raw, dtype=splat_dtype)
        dev = torch.device(device)
        means = torch.from_numpy(records["pos"].copy()).to(device=dev, dtype=torch.float32)
        scales = torch.from_numpy(records["scale"].copy()).to(device=dev, dtype=torch.float32).clamp(min=1e-5)
        rgba = torch.from_numpy(records["rgba"].copy()).to(device=dev, dtype=torch.float32) / 255.0
        rgb = rgba[:, :3].clamp(0.0, 1.0)
        opacities = rgba[:, 3].clamp(1e-4, 1.0)
        quats = (torch.from_numpy(records["rot"].copy()).to(device=dev, dtype=torch.float32) - 128.0) / 128.0
        quats = quats / torch.clamp(torch.linalg.norm(quats, dim=-1, keepdim=True), min=1e-8)
        sh0 = rgb_to_sh0(rgb)
        return cls(means, quats, scales, opacities, sh0, sh_degree=0, source_path=str(p))

    def get_full(
        self,
        sh_degree: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return full scene tensors truncated to *sh_degree*."""
        if sh_degree is None or sh_degree >= self.sh_degree:
            return self.means, self.quats, self.scales, self.opacities, self.sh_full
        deg = max(0, int(sh_degree))
        k = (deg + 1) ** 2
        return self.means, self.quats, self.scales, self.opacities, self.sh_full[:, :k, :]

    def get_peripheral_slice(
        self,
        keep_frac: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return zero-allocation top-*keep_frac* importance-sorted SH0 slice."""
        frac = min(max(float(keep_frac), 0.05), 1.0)
        k = max(1, min(self.num_gaussians, int(round(self.num_gaussians * frac))))
        return self.means[:k], self.quats[:k], self.scales[:k], self.opacities[:k], self.sh0[:k]

    def release(self) -> None:
        """Drop tensor references and release cached CUDA blocks."""
        self.means = torch.empty((0, 3))
        self.quats = torch.empty((0, 4))
        self.scales = torch.empty((0, 3))
        self.opacities = torch.empty((0,))
        self.sh_full = torch.empty((0, 1, 3))
        self.sh0 = torch.empty((0, 1, 3))
        self.importance = torch.empty((0,))
        self.order = torch.empty((0,), dtype=torch.long)
        release_cuda_cache()
