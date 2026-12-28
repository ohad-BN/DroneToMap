"""Dual-zone CUDA foveated ("tunnel vision") renderer built on gsplat 1.5.3 (M6.P2)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from d2m.foveated.camera import build_foveal_blend_mask
from d2m.foveated.scene import GPUSceneBuffer

FoveatedMode = Literal["off", "balanced", "aggressive"]
SAFETY_YELLOW_RGB = (242.0 / 255.0, 194.0 / 255.0, 48.0 / 255.0)


@dataclass
class FoveatedConfig:
    mode: FoveatedMode = "balanced"
    periph_scale: float = 0.40
    periph_keep_frac: float = 0.45
    periph_radius_clip: float = 1.0
    fovea_frac: float = 0.38
    feather_frac: float = 0.32
    guard_margin_px: int = 48
    fovea_sh_degree: int = 3
    rasterize_mode: Literal["classic", "antialiased"] = "antialiased"
    near_plane: float = 0.1
    far_plane: float = 1000.0

    @classmethod
    def for_mode(cls, mode: FoveatedMode) -> "FoveatedConfig":
        if mode == "off":
            return cls(
                mode="off",
                periph_scale=1.0,
                periph_keep_frac=1.0,
                periph_radius_clip=0.0,
                fovea_frac=1.0,
                feather_frac=0.05,
                guard_margin_px=0,
                fovea_sh_degree=3,
                rasterize_mode="antialiased",
            )
        if mode == "balanced":
            return cls(
                mode="balanced",
                periph_scale=0.40,
                periph_keep_frac=0.45,
                periph_radius_clip=1.0,
                fovea_frac=0.38,
                feather_frac=0.32,
                guard_margin_px=48,
                fovea_sh_degree=3,
                rasterize_mode="antialiased",
            )
        if mode == "aggressive":
            return cls(
                mode="aggressive",
                periph_scale=0.30,
                periph_keep_frac=0.30,
                periph_radius_clip=1.5,
                fovea_frac=0.28,
                feather_frac=0.28,
                guard_margin_px=32,
                fovea_sh_degree=2,
                rasterize_mode="antialiased",
            )
        raise ValueError(f"Unknown foveated mode: {mode!r} (expected off|balanced|aggressive)")


def pinhole_K(width: int, height: int, fov_deg: float, device: torch.device) -> torch.Tensor:
    """Build ``[1, 3, 3]`` pinhole intrinsics matrix from horizontal FOV in degrees."""
    fx = (float(width) * 0.5) / max(math.tan(math.radians(float(fov_deg)) * 0.5), 1e-6)
    cx = float(width) * 0.5
    cy = float(height) * 0.5
    return torch.tensor(
        [[[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
        device=device,
    )


class FoveatedRenderer:
    """Real-time eccentricity-based foveated renderer with zero-restart live mode toggle."""

    def __init__(
        self,
        scene: GPUSceneBuffer,
        *,
        mode: FoveatedMode = "balanced",
        config: FoveatedConfig | None = None,
        skybox: Any | None = None,
    ) -> None:
        self.scene = scene
        self.config = config if config is not None else FoveatedConfig.for_mode(mode)
        self.skybox = skybox
        self._ring_color_cache: dict[str, torch.Tensor] = {}

    @property
    def mode(self) -> FoveatedMode:
        return self.config.mode

    def set_mode(self, mode: FoveatedMode) -> None:
        """Switch foveated preset instantaneously without reallocating scene tensors."""
        self.config = FoveatedConfig.for_mode(mode)

    def _composite_sky(
        self,
        rgb: torch.Tensor,
        alpha: torch.Tensor,
        viewmat: torch.Tensor,
        K: torch.Tensor,
        width: int,
        height: int,
    ) -> torch.Tensor:
        if rgb.is_cuda and rgb.dtype == torch.float32:
            from d2m.cuda_ops import fused_sky_composite, load_cuda_ops

            if load_cuda_ops() is not None:
                rays_cam = self.skybox.compute_camera_rays_cam(
                    K, width, height, camera_model="pinhole", device=rgb.device
                )
                r_w2c = viewmat[0, :3, :3] if viewmat.ndim == 3 else viewmat[:3, :3]
                return fused_sky_composite(
                    rgb, alpha, rays_cam, r_w2c, self.skybox.faces_rgb, horizon_mask=True
                )
        sky_rgb = self.skybox.sample_view(viewmat, K, width, height, camera_model="pinhole", horizon_mask=True)
        return rgb + (1.0 - alpha).unsqueeze(-1) * sky_rgb

    def _get_ring_color(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        c = self._ring_color_cache.get(key)
        if c is None:
            c = torch.tensor(SAFETY_YELLOW_RGB, dtype=torch.float32, device=device)
            self._ring_color_cache[key] = c
        return c

    def render(
        self,
        viewmat: torch.Tensor | np.ndarray,
        width: int,
        height: int,
        *,
        fov_deg: float = 70.0,
        gaze_xy: tuple[float, float] = (0.5, 0.5),
        show_debug_ring: bool = False,
        background: torch.Tensor | None = None,
        measure_gpu_ms: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Render one frame returning ``(rgb [H, W, 3] in [0, 1], info_dict)``."""
        import gsplat  # type: ignore

        dev = self.scene.device
        w = int(width)
        h = int(height)
        cfg = self.config

        vm = (
            viewmat.to(device=dev, dtype=torch.float32)
            if isinstance(viewmat, torch.Tensor)
            else torch.from_numpy(np.asarray(viewmat)).to(device=dev, dtype=torch.float32)
        )
        if vm.ndim == 2:
            vm = vm.unsqueeze(0)

        bg = background
        if bg is not None and bg.ndim == 1:
            bg = bg.unsqueeze(0)

        use_events = bool(measure_gpu_ms and dev.type == "cuda")
        ev_start = torch.cuda.Event(enable_timing=True) if use_events else None
        ev_end = torch.cuda.Event(enable_timing=True) if use_events else None

        fx = (float(w) * 0.5) / max(math.tan(math.radians(float(fov_deg)) * 0.5), 1e-6)
        cx = float(w) * 0.5
        cy = float(h) * 0.5

        with torch.no_grad():
            if ev_start is not None:
                ev_start.record()

            if cfg.mode == "off":
                sh_deg = min(cfg.fovea_sh_degree, self.scene.sh_degree)
                m, q, sc, o, c = self.scene.get_full(sh_deg)
                K_full = torch.tensor([[[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]]], dtype=torch.float32, device=dev)
                renders, alpha_full, _meta = gsplat.rasterization(
                    means=m, quats=q, scales=sc, opacities=o, colors=c,
                    viewmats=vm, Ks=K_full, width=w, height=h,
                    near_plane=cfg.near_plane, far_plane=cfg.far_plane,
                    sh_degree=sh_deg, packed=True, backgrounds=bg,
                    camera_model="pinhole", radius_clip=0.0,
                    rasterize_mode=cfg.rasterize_mode,
                )
                out_rgb = renders[0, :, :, :3]
                if self.skybox is not None:
                    out_rgb = self._composite_sky(out_rgb, alpha_full[0, :, :, 0], vm, K_full, w, h)
                crop_box = (0, 0, w, h)
                periph_gs = self.scene.num_gaussians
            else:
                # 1. Downsampled peripheral SH0 pass using zero-allocation importance slice.
                wp = max(16, int(round(w * cfg.periph_scale)))
                hp = max(16, int(round(h * cfg.periph_scale)))
                sx_p = wp / float(w)
                sy_p = hp / float(h)
                Kp = torch.tensor(
                    [[[fx * sx_p, 0.0, cx * sx_p], [0.0, fx * sy_p, cy * sy_p], [0.0, 0.0, 1.0]]],
                    dtype=torch.float32,
                    device=dev,
                )
                mp, qp, sp, op, cp = self.scene.get_peripheral_slice(cfg.periph_keep_frac)
                periph_gs = int(mp.shape[0])
                rp, ap, _mp = gsplat.rasterization(
                    means=mp, quats=qp, scales=sp, opacities=op, colors=cp,
                    viewmats=vm, Ks=Kp, width=wp, height=hp,
                    near_plane=cfg.near_plane, far_plane=cfg.far_plane,
                    sh_degree=0, packed=True, backgrounds=bg,
                    camera_model="pinhole", radius_clip=cfg.periph_radius_clip,
                    rasterize_mode=cfg.rasterize_mode,
                )
                if self.skybox is not None:
                    rp_rgb = self._composite_sky(rp[0, :, :, :3], ap[0, :, :, 0], vm, Kp, wp, hp)
                    rp = rp_rgb.unsqueeze(0)
                canvas = F.interpolate(
                    rp.permute(0, 3, 1, 2), size=(h, w), mode="bilinear", align_corners=False
                )[0].permute(1, 2, 0)

                # 2. Full-resolution foveal pass padded by guard_margin_px to prevent crop-edge tail clipping.
                blend, (x0, y0, wf, hf) = build_foveal_blend_mask(
                    h, w,
                    gaze_xy=gaze_xy,
                    fovea_frac=cfg.fovea_frac,
                    feather_frac=cfg.feather_frac,
                    tile_align=16,
                    device=dev,
                )
                g = max(0, int(cfg.guard_margin_px))
                gx0 = max(0, x0 - g)
                gy0 = max(0, y0 - g)
                gx1 = min(w, x0 + wf + g)
                gy1 = min(h, y0 + hf + g)
                gw = gx1 - gx0
                gh = gy1 - gy0

                sh_deg = min(cfg.fovea_sh_degree, self.scene.sh_degree)
                mf, qf, sf, of, cf = self.scene.get_full(sh_deg)
                Kf_guard = torch.tensor(
                    [[[fx, 0.0, cx - float(gx0)], [0.0, fx, cy - float(gy0)], [0.0, 0.0, 1.0]]],
                    dtype=torch.float32,
                    device=dev,
                )
                rf_guard, af_guard, _mf = gsplat.rasterization(
                    means=mf, quats=qf, scales=sf, opacities=of, colors=cf,
                    viewmats=vm, Ks=Kf_guard, width=gw, height=gh,
                    near_plane=cfg.near_plane, far_plane=cfg.far_plane,
                    sh_degree=sh_deg, packed=True, backgrounds=bg,
                    camera_model="pinhole", radius_clip=0.0,
                    rasterize_mode=cfg.rasterize_mode,
                )
                inner_x = x0 - gx0
                inner_y = y0 - gy0
                rf = rf_guard[0, inner_y : inner_y + hf, inner_x : inner_x + wf, :3]
                if self.skybox is not None:
                    rf_full = self._composite_sky(
                        rf_guard[0, :, :, :3], af_guard[0, :, :, 0], vm, Kf_guard, gw, gh
                    )
                    rf = rf_full[inner_y : inner_y + hf, inner_x : inner_x + wf]

                # 3. Smoothstep feather composite onto upsampled periphery.
                region = canvas[y0 : y0 + hf, x0 : x0 + wf]
                blended = blend * rf + (1.0 - blend) * region
                if show_debug_ring:
                    ring_mask = (blend[..., 0] > 0.03) & (blend[..., 0] < 0.14)
                    if bool(ring_mask.any()):
                        rc = self._get_ring_color(dev)
                        blended = blended.clone()
                        blended[ring_mask] = 0.25 * blended[ring_mask] + 0.75 * rc
                canvas[y0 : y0 + hf, x0 : x0 + wf] = blended
                out_rgb = canvas
                crop_box = (x0, y0, wf, hf)

            out_rgb = out_rgb.clamp(0.0, 1.0)
            gpu_ms: float | None = None
            if ev_end is not None and ev_start is not None:
                ev_end.record()
                torch.cuda.synchronize(dev)
                gpu_ms = float(ev_start.elapsed_time(ev_end))

        return out_rgb, {
            "mode": cfg.mode,
            "width": w,
            "height": h,
            "crop_box": crop_box,
            "periph_gaussians": periph_gs,
            "full_gaussians": self.scene.num_gaussians,
            "gpu_ms": round(gpu_ms, 4) if gpu_ms is not None else None,
        }
