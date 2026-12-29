"""Native dual-fisheye gsplat 1.5.3 rasterizer wrapper & masked L1+SSIM losses (M4.P1.2)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

SH_C0 = 0.28209479177387814


def to_gsplat_K(K: torch.Tensor) -> torch.Tensor:
    """Convert repo intrinsics (pixel ``i`` centred at ``i``) to gsplat's (centred at ``i + 0.5``)."""
    out = K.clone()
    out[..., 0, 2] += 0.5
    out[..., 1, 2] += 0.5
    return out


def render_fisheye(
    means: torch.Tensor,          # [N, 3]
    quats: torch.Tensor,          # [N, 4] (w, x, y, z)
    scales: torch.Tensor,         # [N, 3] positive linear scales
    opacities: torch.Tensor,      # [N] in (0, 1)
    colors: torch.Tensor,         # [N, K, 3] SH coeffs or [N, 3] RGB
    viewmat: torch.Tensor,        # [1, 4, 4] world-to-camera
    K: torch.Tensor,              # [1, 3, 3]
    width: int,
    height: int,
    *,
    sh_degree: int | None = 0,
    radial_coeffs: torch.Tensor | None = None,
    with_ut: bool = False,
    camera_model: str = "fisheye",
    render_mode: str = "RGB+ED",
    absgrad: bool = False,
    rasterize_mode: str = "classic",
    background: torch.Tensor | None = None,
    near_plane: float = 0.1,
    far_plane: float = 1000.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    """Render one raw fisheye view using native ``gsplat.rasterization(camera_model='fisheye')``.

    Returns ``(rgb [H,W,3], alpha [H,W], expected_depth [H,W] | None, meta)``.
    *K* uses the repo convention (pixel ``i`` centred at ``i``), matching OpenCV remap grids.
    Note: ``packed=True`` is used with ``with_ut=False`` (verified fast path on gsplat 1.5.3
    supporting full gradients including ``viewmat`` for live SE(3) pose refinement). When
    ``with_ut=True`` (3DGUT), ``packed=False`` and ``with_eval3d=True`` are automatically
    enabled because gsplat 1.5.3 requires non-packed mode for UT and only backpropagates to
    ``means``/``quats``/``scales`` when ``with_eval3d=True`` (note: ``viewmat`` grads are
    not implemented for ``eval3d`` in gsplat 1.5.3).
    """
    import gsplat  # type: ignore

    eff_ut = bool(with_ut) if camera_model == "fisheye" else False
    eff_eval3d = eff_ut
    packed = not eff_ut
    eff_radial = radial_coeffs if eff_ut else None
    bg = background
    if bg is not None and bg.ndim == 1:
        bg = bg.unsqueeze(0)

    renders, alphas, meta = gsplat.rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat,
        Ks=to_gsplat_K(K),
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        sh_degree=sh_degree,
        packed=packed,
        render_mode=render_mode,
        absgrad=absgrad,
        rasterize_mode=rasterize_mode,
        backgrounds=bg,
        camera_model=camera_model,
        with_ut=eff_ut,
        with_eval3d=eff_eval3d,
        radial_coeffs=eff_radial,
    )
    rgb = renders[0, :, :, :3]
    alpha = alphas[0, :, :, 0]
    depth = renders[0, :, :, 3] if ("ED" in render_mode or "D" in render_mode) else None
    return rgb, alpha, depth, meta


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w2d = torch.outer(g, g)
    return w2d.expand(channels, 1, window_size, window_size).contiguous()


_SEP_KERNEL_CACHE: dict[tuple[int, float, int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_separable_gaussian_kernels(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (int(window_size), float(sigma), int(channels), str(device), dtype)
    cached = _SEP_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w_h = g.view(1, 1, 1, window_size).expand(channels, 1, 1, window_size).contiguous()
    w_v = g.view(1, 1, window_size, 1).expand(channels, 1, window_size, 1).contiguous()
    _SEP_KERNEL_CACHE[key] = (w_h, w_v)
    return w_h, w_v


def ssim_score(
    img1: torch.Tensor,   # [H, W, 3] in [0, 1]
    img2: torch.Tensor,   # [H, W, 3] in [0, 1]
    *,
    mask: torch.Tensor | None = None,
    window_size: int = 11,
) -> torch.Tensor:
    """Differentiable SSIM (uses clean-room CUDA ``fused_ssim`` when available, else separable 1D conv)."""
    if (
        img1.is_cuda
        and img2.is_cuda
        and img1.dtype == torch.float32
        and img2.dtype == torch.float32
        and int(window_size) == 11
    ):
        from d2m.cuda_ops import fused_ssim_map, load_cuda_ops

        if load_cuda_ops() is not None:
            s_map = fused_ssim_map(img1, img2)
            if mask is not None:
                m = mask.to(dtype=s_map.dtype).unsqueeze(-1)
                return (s_map * m).sum() / torch.clamp(m.sum() * 3.0, min=1.0)
            return s_map.mean()

    x = img1.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    y = img2.permute(2, 0, 1).unsqueeze(0)
    c = x.shape[1]
    w_h, w_v = _get_separable_gaussian_kernels(window_size, 1.5, c, x.device, x.dtype)
    pad = window_size // 2

    stacked = torch.cat([x, y, x * x, y * y, x * y], dim=0)  # [5, C, H, W]
    tmp = F.conv2d(stacked, w_h, padding=(0, pad), groups=c)
    blurred = F.conv2d(tmp, w_v, padding=(pad, 0), groups=c)
    mu1, mu2, xx_b, yy_b, xy_b = blurred[0:1], blurred[1:2], blurred[2:3], blurred[3:4], blurred[4:5]

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = xx_b - mu1_sq
    sigma2_sq = yy_b - mu2_sq
    sigma12 = xy_b - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + 1e-12
    )
    if mask is not None:
        m = mask.to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        return (ssim_map * m).sum() / torch.clamp(m.sum() * c, min=1.0)
    return ssim_map.mean()


def masked_photometric_loss(
    pred_rgb: torch.Tensor,   # [H, W, 3]
    gt_rgb: torch.Tensor,     # [H, W, 3]
    mask: torch.Tensor | None,  # [H, W] bool
    *,
    lambda_ssim: float = 0.2,
    all_valid: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(total_loss, l1_loss, ssim_val)`` inside active mask (or fast full-frame path)."""
    if all_valid or mask is None:
        l1 = torch.abs(pred_rgb - gt_rgb).mean()
        ssim_val = ssim_score(pred_rgb.clamp(0.0, 1.0), gt_rgb.clamp(0.0, 1.0), mask=None)
    else:
        m3 = mask.unsqueeze(-1).to(dtype=pred_rgb.dtype)
        diff = torch.abs(pred_rgb - gt_rgb) * m3
        l1 = diff.sum() / torch.clamp(m3.sum() * 3.0, min=1.0)
        ssim_val = ssim_score(pred_rgb.clamp(0.0, 1.0), gt_rgb.clamp(0.0, 1.0), mask=mask)
    total = (1.0 - lambda_ssim) * l1 + lambda_ssim * (1.0 - ssim_val)
    return total, l1, ssim_val


def psnr_metric(
    pred_rgb: torch.Tensor,
    gt_rgb: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> float:
    """Compute PSNR [dB] on ``[H, W, 3]`` tensors in ``[0, 1]``."""
    p = pred_rgb.detach().clamp(0.0, 1.0)
    g = gt_rgb.detach().clamp(0.0, 1.0)
    sq = (p - g) ** 2
    if mask is not None:
        m3 = mask.unsqueeze(-1).to(dtype=sq.dtype)
        mse = float((sq * m3).sum().item() / max(float(m3.sum().item() * 3.0), 1.0))
    else:
        mse = float(sq.mean().item())
    if mse <= 1e-10:
        return 100.0
    return float(-10.0 * torch.log10(torch.tensor(mse)).item())
