"""Clean-room differentiable 6-face ENU cubemap skybox for far-field 360° scenes (M2.2.P1).

100% original PyTorch implementation inspired by directional skybox environment modeling.
Zero GPLv3 code copied. Uses ENU world coordinates (+Z up) so zenith ``top_up`` crops have
isotropic resolution with zero polar pinching.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_MAX_RAY_CACHE = 24


def _logit_clamped(rgb: tuple[float, float, float]) -> torch.Tensor:
    t = torch.tensor(rgb, dtype=torch.float32).clamp(1e-3, 1.0 - 1e-3)
    return torch.log(t / (1.0 - t))


def estimate_sky_init_rgb(
    dataset: Any,
    *,
    max_samples: int = 16,
    fallback: tuple[float, float, float] = (0.62, 0.74, 0.90),
) -> tuple[float, float, float]:
    """Estimate initial sky RGB from upper-facing views (fast CPU sample, no GPU cost)."""
    train_views = list(getattr(dataset, "train_views", ()))
    if not train_views:
        return fallback
    view_names = tuple(getattr(dataset, "view_names", ()))
    if len(view_names) == 10 and "top_up" in view_names:
        up_id = view_names.index("top_up")
        candidates = [(kf, cid) for kf, cid in train_views if int(cid) == up_id]
        if not candidates:
            candidates = train_views
    else:
        candidates = train_views

    step = max(1, len(candidates) // max(1, int(max_samples)))
    chosen = candidates[::step][: max(1, int(max_samples))]
    means: list[np.ndarray] = []
    cache = getattr(dataset, "_cache", None)
    if cache is None and hasattr(dataset, "parent"):
        cache = getattr(dataset.parent, "_cache", None)

    for kf, cid in chosen:
        img_u8 = cache.get((int(kf), int(cid))) if cache is not None else None
        if isinstance(img_u8, np.ndarray) and img_u8.ndim == 3 and img_u8.shape[0] >= 8:
            # Take top 35% of frame where sky usually dominates.
            h_top = max(1, int(img_u8.shape[0] * 0.35))
            patch = img_u8[:h_top].astype(np.float32) / 255.0
            means.append(np.median(patch.reshape(-1, 3), axis=0))

    if not means:
        return fallback
    med = np.median(np.stack(means, axis=0), axis=0)
    return (
        float(np.clip(med[0], 0.05, 0.98)),
        float(np.clip(med[1], 0.05, 0.98)),
        float(np.clip(med[2], 0.05, 0.98)),
    )


def _build_edge_probe_pairs(res: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Build pairs of unit vectors straddling the 12 cube edges for seam smoothness loss."""
    s = max(4, int(res))
    t = torch.linspace(-1.0 + 1.0 / s, 1.0 - 1.0 / s, s, device=device, dtype=dtype)
    eps = 1e-3
    one = torch.ones_like(t)
    neg = -one
    p_hi = one + eps
    p_lo = one - eps
    n_hi = neg - eps
    n_lo = neg + eps

    side_a: list[torch.Tensor] = []
    side_b: list[torch.Tensor] = []

    def _add(va: torch.Tensor, vb: torch.Tensor) -> None:
        side_a.append(va)
        side_b.append(vb)

    # (+X/-X) vs (+Y/-Y)
    _add(torch.stack([p_hi, one, t], -1), torch.stack([p_lo, one, t], -1))
    _add(torch.stack([p_hi, neg, t], -1), torch.stack([p_lo, neg, t], -1))
    _add(torch.stack([n_hi, one, t], -1), torch.stack([n_lo, one, t], -1))
    _add(torch.stack([n_hi, neg, t], -1), torch.stack([n_lo, neg, t], -1))
    # (+X/-X) vs (+Z/-Z)
    _add(torch.stack([p_hi, t, one], -1), torch.stack([p_lo, t, one], -1))
    _add(torch.stack([p_hi, t, neg], -1), torch.stack([p_lo, t, neg], -1))
    _add(torch.stack([n_hi, t, one], -1), torch.stack([n_lo, t, one], -1))
    _add(torch.stack([n_hi, t, neg], -1), torch.stack([n_lo, t, neg], -1))
    # (+Y/-Y) vs (+Z/-Z)
    _add(torch.stack([t, p_hi, one], -1), torch.stack([t, p_lo, one], -1))
    _add(torch.stack([t, p_hi, neg], -1), torch.stack([t, p_lo, neg], -1))
    _add(torch.stack([t, n_hi, one], -1), torch.stack([t, n_lo, one], -1))
    _add(torch.stack([t, n_hi, neg], -1), torch.stack([t, n_lo, neg], -1))

    a = F.normalize(torch.cat(side_a, dim=0), dim=-1)
    b = F.normalize(torch.cat(side_b, dim=0), dim=-1)
    return a, b


class DirectionalSkybox(nn.Module):
    """Differentiable 6-face ENU cubemap skybox (``+X, -X, +Y, -Y, +Z, -Z``)."""

    def __init__(
        self,
        res: int = 64,
        *,
        init_rgb: tuple[float, float, float] = (0.62, 0.74, 0.90),
    ) -> None:
        super().__init__()
        self.res = max(8, int(res))
        init_logit = _logit_clamped(init_rgb).view(1, 3, 1, 1).repeat(6, 1, self.res, self.res)
        self.logits = nn.Parameter(init_logit.contiguous())
        self._ray_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._edge_pairs_cache: dict[tuple[str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def faces_rgb(self) -> torch.Tensor:
        return torch.sigmoid(self.logits)

    def sample_dirs(self, dirs_w: torch.Tensor) -> torch.Tensor:
        """Sample cubemap for world unit ray directions ``dirs_w`` of shape ``[..., 3]``.

        Fully branchless single ``F.grid_sample`` call over a replicate-padded 6-face atlas
        so zero GPU->CPU ``cudaStreamSynchronize()`` stalls occur during training or rendering.
        """
        orig_shape = dirs_w.shape[:-1]
        d = F.normalize(dirs_w.reshape(-1, 3), dim=-1, eps=1e-8)
        x, y, z = d[:, 0], d[:, 1], d[:, 2]
        ax, ay, az = x.abs(), y.abs(), z.abs()

        is_x = (ax >= ay) & (ax >= az)
        is_y = (~is_x) & (ay >= az)

        m_px = is_x & (x >= 0.0)
        m_nx = is_x & (x < 0.0)
        m_py = is_y & (y >= 0.0)
        m_ny = is_y & (y < 0.0)
        m_pz = (~is_x) & (~is_y) & (z >= 0.0)

        inv_x = 1.0 / ax.clamp(min=1e-8)
        inv_y = 1.0 / ay.clamp(min=1e-8)
        inv_z = 1.0 / az.clamp(min=1e-8)

        face_id = torch.where(
            m_px, 0,
            torch.where(
                m_nx, 1,
                torch.where(
                    m_py, 2,
                    torch.where(
                        m_ny, 3,
                        torch.where(m_pz, 4, 5),
                    ),
                ),
            ),
        ).to(dtype=d.dtype)

        u = torch.where(
            m_px, -y * inv_x,
            torch.where(
                m_nx, y * inv_x,
                torch.where(
                    m_py, x * inv_y,
                    torch.where(
                        m_ny, -x * inv_y,
                        x * inv_z,
                    ),
                ),
            ),
        )
        v = torch.where(
            is_x, -z * inv_x,
            torch.where(
                is_y, -z * inv_y,
                torch.where(m_pz, y * inv_z, -y * inv_z),
            ),
        )

        faces = self.faces_rgb  # [6, 3, S, S]
        s = self.res
        sp = s + 2
        # Pad each face by 1 px replicate border to isolate adjacent faces in the atlas.
        padded = F.pad(faces, (1, 1, 1, 1), mode="replicate")  # [6, 3, S+2, S+2]
        # Arrange horizontally as [1, 3, S+2, 6*(S+2)].
        atlas = padded.permute(1, 2, 0, 3).reshape(1, 3, sp, 6 * sp)

        # Map face-local [-1, 1] -> interior pixel center coords [1.5, S + 0.5] -> atlas [-1, 1].
        px_u = face_id * float(sp) + 1.0 + (u.clamp(-1.0, 1.0) * 0.5 + 0.5) * float(s)
        px_v = 1.0 + (v.clamp(-1.0, 1.0) * 0.5 + 0.5) * float(s)
        atlas_u = (px_u / float(6 * sp)) * 2.0 - 1.0
        atlas_v = (px_v / float(sp)) * 2.0 - 1.0

        grid = torch.stack([atlas_u, atlas_v], dim=-1).view(1, 1, -1, 2).to(dtype=atlas.dtype)
        sampled = F.grid_sample(
            atlas,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # [1, 3, 1, N]
        return sampled[0, :, 0, :].T.view(*orig_shape, 3)

    def compute_camera_rays_cam(
        self,
        K: torch.Tensor,
        width: int,
        height: int,
        *,
        camera_model: str = "pinhole",
        radial_coeffs: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Compute (and cache) unit ray directions ``[H, W, 3]`` in the camera frame."""
        k2d = K[0] if K.ndim == 3 else K
        fx = float(k2d[0, 0].item())
        fy = float(k2d[1, 1].item())
        cx = float(k2d[0, 2].item())
        cy = float(k2d[1, 2].item())
        rad_key: tuple[float, ...] = ()
        if camera_model == "fisheye" and radial_coeffs is not None:
            rad_flat = radial_coeffs.detach().reshape(-1).cpu().tolist()
            rad_key = tuple(round(float(v), 6) for v in rad_flat[:4])

        dev = device if device is not None else self.logits.device
        key = (
            int(width),
            int(height),
            round(fx, 4),
            round(fy, 4),
            round(cx, 4),
            round(cy, 4),
            str(camera_model),
            rad_key,
            str(dev),
        )
        cached = self._ray_cache.get(key)
        if cached is not None:
            return cached

        if len(self._ray_cache) >= _MAX_RAY_CACHE:
            self._ray_cache.pop(next(iter(self._ray_cache)))

        ys = torch.arange(height, device=dev, dtype=torch.float32) + 0.5
        xs = torch.arange(width, device=dev, dtype=torch.float32) + 0.5
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        xn = (gx - cx) / max(fx, 1e-6)
        yn = (gy - cy) / max(fy, 1e-6)

        if camera_model == "fisheye":
            r = torch.sqrt(xn * xn + yn * yn).clamp(min=1e-8)
            theta = r.clone()
            k1 = rad_key[0] if len(rad_key) > 0 else 0.0
            k2 = rad_key[1] if len(rad_key) > 1 else 0.0
            k3 = rad_key[2] if len(rad_key) > 2 else 0.0
            k4 = rad_key[3] if len(rad_key) > 3 else 0.0
            for _ in range(5):
                t2 = theta * theta
                t4 = t2 * t2
                t6 = t4 * t2
                t8 = t4 * t4
                f_val = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - r
                fp_val = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8
                theta = (theta - f_val / fp_val.clamp(min=1e-4)).clamp(0.0, math.pi)
            sin_t = torch.sin(theta)
            cos_t = torch.cos(theta)
            dirs = torch.stack([sin_t * (xn / r), sin_t * (yn / r), cos_t], dim=-1)
        else:
            dirs = torch.stack([xn, yn, torch.ones_like(xn)], dim=-1)

        dirs = F.normalize(dirs, dim=-1, eps=1e-8).contiguous()
        self._ray_cache[key] = dirs
        return dirs

    def sample_view(
        self,
        viewmat: torch.Tensor,
        K: torch.Tensor,
        width: int,
        height: int,
        *,
        camera_model: str = "pinhole",
        radial_coeffs: torch.Tensor | None = None,
        horizon_mask: bool = False,
        horizon_low_z: float = -0.08,
        horizon_high_z: float = 0.04,
    ) -> torch.Tensor:
        """Sample skybox RGB ``[H, W, 3]`` for one camera view (world-to-camera ``viewmat``).

        When *horizon_mask* is ``True``, smoothly fades skybox contribution to ``0`` below
        ``z <= horizon_low_z`` (ENU +Z up) so downward ground/sidewalk rays cannot leak into
        the lower hemisphere of the skybox during training.
        """
        rays_cam = self.compute_camera_rays_cam(
            K,
            width,
            height,
            camera_model=camera_model,
            radial_coeffs=radial_coeffs,
            device=self.logits.device,
        )
        # w2c rotation R -> c2w rotation R^T; row-vector multiply rays_cam @ R == (R^T @ d_c)
        R_w2c = viewmat[0, :3, :3] if viewmat.ndim == 3 else viewmat[:3, :3]
        dirs_w = torch.matmul(rays_cam, R_w2c.to(dtype=rays_cam.dtype, device=rays_cam.device))
        rgb = self.sample_dirs(dirs_w)
        if horizon_mask:
            span = max(float(horizon_high_z - horizon_low_z), 1e-4)
            t = ((dirs_w[..., 2] - float(horizon_low_z)) / span).clamp(0.0, 1.0)
            w = t * t * (3.0 - 2.0 * t)  # smoothstep
            rgb = rgb * w.unsqueeze(-1).to(dtype=rgb.dtype)
        return rgb

    def tv_loss(self, *, seam_weight: float = 0.5) -> torch.Tensor:
        """Smooth quadratic TV loss inside faces plus cross-edge seam locking."""
        faces = self.faces_rgb
        dx = (faces[:, :, :, 1:] - faces[:, :, :, :-1]).pow(2).mean()
        dy = (faces[:, :, 1:, :] - faces[:, :, :-1, :]).pow(2).mean()
        loss = dx + dy
        if seam_weight > 0.0:
            key = (str(self.logits.device), self.logits.dtype)
            pair = self._edge_pairs_cache.get(key)
            if pair is None:
                pair = _build_edge_probe_pairs(self.res, self.logits.device, self.logits.dtype)
                self._edge_pairs_cache[key] = pair
            va, vb = pair
            seam = (self.sample_dirs(va) - self.sample_dirs(vb)).pow(2).mean()
            loss = loss + float(seam_weight) * seam
        return loss

    def to_state(self) -> dict[str, Any]:
        """Serialize skybox parameters to CPU dict for polish/export."""
        return {
            "res": int(self.res),
            "logits": self.logits.detach().cpu().clone(),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any], device: str | torch.device = "cuda:0") -> "DirectionalSkybox":
        res = int(state["res"])
        obj = cls(res=res)
        with torch.no_grad():
            obj.logits.copy_(state["logits"].to(dtype=torch.float32))
        return obj.to(device)

    def save_npz(self, out_path: Path | str) -> Path:
        """Save skybox faces ``[6, 3, S, S]`` float32 in ``[0, 1]`` to ``.npz``."""
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faces_np = self.faces_rgb.detach().cpu().float().numpy()
        np.savez_compressed(str(path), faces=faces_np, res=np.int32(self.res))
        return path

    @classmethod
    def from_npz(cls, in_path: Path | str, device: str | torch.device = "cuda:0") -> "DirectionalSkybox":
        data = np.load(str(in_path))
        faces = torch.from_numpy(data["faces"].astype(np.float32)).clamp(1e-4, 1.0 - 1e-4)
        res = int(faces.shape[-1])
        obj = cls(res=res)
        with torch.no_grad():
            obj.logits.copy_(torch.log(faces / (1.0 - faces)))
        return obj.to(device)

    def export_equirect_image(self, out_path: Path | str | None = None, *, height: int = 256, width: int = 512) -> np.ndarray:
        """Render a 2:1 ENU equirectangular preview image (uint8 RGB)."""
        dev = self.logits.device
        with torch.no_grad():
            v = (torch.arange(height, device=dev, dtype=torch.float32) + 0.5) / float(height)
            u = (torch.arange(width, device=dev, dtype=torch.float32) + 0.5) / float(width)
            lat = (0.5 - v) * math.pi  # +pi/2 zenith (+Z) at top
            lon = (u - 0.5) * (2.0 * math.pi)
            glat, glon = torch.meshgrid(lat, lon, indexing="ij")
            cos_lat = torch.cos(glat)
            dirs = torch.stack(
                [cos_lat * torch.cos(glon), cos_lat * torch.sin(glon), torch.sin(glat)],
                dim=-1,
            )
            rgb = self.sample_dirs(dirs).clamp(0.0, 1.0).cpu().numpy()
        img_u8 = np.round(rgb * 255.0).astype(np.uint8)
        if out_path is not None:
            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out), bgr)
        return img_u8
