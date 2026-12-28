"""Clean-room per-view 3D Bilateral Grid appearance model (M2.2.P2).

100% original PyTorch implementation inspired by Bilateral Guided Upsampling / PPISP
appearance modeling. Corrects spatially varying exposure, vignetting, and shadow-to-sky
contrast within each camera view while keeping global lighting anchored to identity.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_MAX_COORD_CACHE = 16


def parse_bilagrid_shape(spec: str | tuple[int, int, int]) -> tuple[int, int, int]:
    """Parse and validate ``(W, H, D)`` bilateral grid shape."""
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.lower().replace("*", "x").split("x") if p.strip()]
        if len(parts) != 3:
            raise ValueError(f"Invalid bilagrid shape {spec!r}; expected 'WxHxD' (e.g. '16x16x8').")
        w, h, d = int(parts[0]), int(parts[1]), int(parts[2])
    else:
        w, h, d = int(spec[0]), int(spec[1]), int(spec[2])
    if not (4 <= w <= 32 and 4 <= h <= 32 and 4 <= d <= 16):
        raise ValueError(
            f"Bilagrid shape ({w}, {h}, {d}) out of safe bounds (W,H in [4,32], D in [4,16])."
        )
    return (w, h, d)


def select_auto_bilagrid_shape(num_views: int, requested: str | tuple[int, int, int] = "auto") -> tuple[int, int, int]:
    """Select VRAM-safe grid shape automatically when ``requested == 'auto'``."""
    if isinstance(requested, str) and requested.strip().lower() == "auto":
        return (16, 16, 8) if int(num_views) <= 1000 else (8, 8, 6)
    return parse_bilagrid_shape(requested)


class BilateralGridAppearance(nn.Module):
    """Per-view 3D bilateral affine grid ``[N_keys, 12, D, H_g, W_g]`` initialized to identity."""

    def __init__(
        self,
        num_keys: int,
        shape: tuple[int, int, int] = (16, 16, 8),
    ) -> None:
        super().__init__()
        if int(num_keys) <= 0:
            raise ValueError("num_keys must be > 0.")
        w_g, h_g, d_g = parse_bilagrid_shape(shape)
        self.num_keys = int(num_keys)
        self.grid_shape: tuple[int, int, int] = (w_g, h_g, d_g)

        eye_12 = torch.zeros(12, dtype=torch.float32)
        eye_12[0] = 1.0  # R <- R
        eye_12[5] = 1.0  # G <- G
        eye_12[10] = 1.0  # B <- B
        self.register_buffer("_identity_12", eye_12.view(12, 1, 1, 1), persistent=False)

        init = eye_12.view(1, 12, 1, 1, 1).repeat(self.num_keys, 1, d_g, h_g, w_g).contiguous()
        self.grids = nn.Parameter(init)
        self._xy_cache: dict[tuple[int, int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_xy(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (int(height), int(width), str(device), dtype)
        cached = self._xy_cache.get(key)
        if cached is not None:
            return cached
        if len(self._xy_cache) >= _MAX_COORD_CACHE:
            self._xy_cache.pop(next(iter(self._xy_cache)))
        xs = torch.linspace(-1.0 + 1.0 / width, 1.0 - 1.0 / width, width, device=device, dtype=dtype)
        ys = torch.linspace(-1.0 + 1.0 / height, 1.0 - 1.0 / height, height, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self._xy_cache[key] = (gx, gy)
        return gx, gy

    def forward(self, rgb: torch.Tensor, key_idx: int) -> torch.Tensor:
        """Apply trilinearly sampled per-pixel ``3×4`` affine correction to ``rgb [H, W, 3]``."""
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        dev = self.grids.device
        dt = self.grids.dtype
        rgb_t = rgb.to(device=dev, dtype=dt)
        r = rgb_t[..., 0]
        g = rgb_t[..., 1]
        b = rgb_t[..., 2]

        # Detached luminance guidance keeps bilateral sampling stable and prevents collapse.
        lum = (0.299 * r + 0.587 * g + 0.114 * b).detach().clamp(0.0, 1.0)
        z = lum * 2.0 - 1.0
        gx, gy = self._get_xy(h, w, dev, dt)
        coords = torch.stack([gx, gy, z], dim=-1).view(1, 1, h, w, 3)

        grid_slice = self.grids[int(key_idx) : int(key_idx) + 1]  # [1, 12, D, H_g, W_g]
        sampled = F.grid_sample(
            grid_slice,
            coords,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # [1, 12, 1, H, W]
        c = sampled[0, :, 0, :, :]  # [12, H, W]

        out_r = c[0] * r + c[1] * g + c[2] * b + c[3]
        out_g = c[4] * r + c[5] * g + c[6] * b + c[7]
        out_b = c[8] * r + c[9] * g + c[10] * b + c[11]
        return torch.stack([out_r, out_g, out_b], dim=-1)

    def tv_loss(self, key_idx: int | None = None) -> torch.Tensor:
        """Quadratic spatial + luminance total variation loss (``O(1)`` when ``key_idx`` given)."""
        g = self.grids[int(key_idx) : int(key_idx) + 1] if key_idx is not None else self.grids
        dx = (g[:, :, :, :, 1:] - g[:, :, :, :, :-1]).pow(2).mean()
        dy = (g[:, :, :, 1:, :] - g[:, :, :, :-1, :]).pow(2).mean()
        dz = (g[:, :, 1:, :, :] - g[:, :, :-1, :, :]).pow(2).mean()
        return dx + dy + dz

    def identity_anchor_loss(
        self,
        key_idx: int | None = None,
        *,
        max_samples: int = 16,
    ) -> torch.Tensor:
        """Anchor mean affine transform toward identity ``3×4``.

        When *key_idx* is provided (training hot path), samples a small bounded subset
        (always including *key_idx*) instead of reducing all ``N_keys`` grids every step.
        """
        if key_idx is not None and self.num_keys > max_samples:
            dev = self.grids.device
            k = max(1, int(max_samples))
            rand_idx = torch.randint(0, self.num_keys, (k,), device=dev)
            rand_idx[0] = int(key_idx)
            mean_grid = self.grids.index_select(0, rand_idx).mean(dim=0)
        else:
            mean_grid = self.grids.mean(dim=0)  # [12, D, H_g, W_g]
        return (mean_grid - self._identity_12).pow(2).mean()

    def to_state(self, key_to_idx: dict[tuple[int, int], int] | None = None) -> dict[str, Any]:
        return {
            "num_keys": int(self.num_keys),
            "grid_shape": tuple(self.grid_shape),
            "grids": self.grids.detach().cpu().clone(),
            "key_to_idx": dict(key_to_idx) if key_to_idx is not None else {},
        }

    @classmethod
    def from_state(cls, state: dict[str, Any], device: str | torch.device = "cuda:0") -> "BilateralGridAppearance":
        shape_raw = state["grid_shape"]
        shape = (int(shape_raw[0]), int(shape_raw[1]), int(shape_raw[2]))
        obj = cls(num_keys=int(state["num_keys"]), shape=shape)
        with torch.no_grad():
            obj.grids.copy_(state["grids"].to(dtype=torch.float32))
        return obj.to(device)
