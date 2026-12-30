"""Lazy-compiled clean-room CUDA C++ hot-path extension (``M2.5``).

Provides 3 fused CUDA kernels with automatic PyTorch fallback when CUDA / MSVC / nvcc
is unavailable (e.g. CPU CI or laptops without Build Tools):
1. ``fused_sky_composite`` & ``fused_sky_bilagrid`` (forward + backward)
2. ``masked_adam_step`` (visibility-masked Adam compatible with ``MCMCStrategy``)
3. ``fused_ssim`` (forward + backward, 11x11 Gaussian window)

Builds into ``C:\\d2m_cache\\cuda_ext`` (or ``D2M_CACHE_DIR/cuda_ext``) to keep all
native build artifacts inside a pure-ASCII path on Windows.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import torch

from d2m.config import default_cache_dir

_EXT_MOD: Any | None = None
_LOAD_ATTEMPTED = False
HAS_D2M_CUDA_OPS = False


def _find_vcvars64() -> Path | None:
    """Locate MSVC ``vcvars64.bat`` on Windows when ``cl.exe`` is not already in PATH."""
    if os.name != "nt":
        return None
    roots = [
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
        Path(r"C:\Program Files\Microsoft Visual Studio"),
    ]
    for root in roots:
        if not root.is_dir():
            continue
        matches = sorted(root.rglob("vcvars64.bat"), reverse=True)
        if matches:
            return matches[0]
    return None


def _ensure_msvc_env() -> None:
    """Import MSVC x64 environment variables into ``os.environ`` once if needed."""
    if os.name != "nt":
        return
    from shutil import which

    if which("cl.exe") is not None:
        return
    vcvars = _find_vcvars64()
    if vcvars is None:
        return
    cmd = f'"{vcvars}" >nul && set'
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k:
                os.environ[k] = v


def _cache_build_dir() -> Path:
    base = default_cache_dir()
    out = base / "cuda_ext" / "d2m_cuda_ops"
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_cuda_ops(*, force_reload: bool = False) -> Any | None:
    """Lazily JIT-compile and return the ``d2m_cuda_ops`` extension module, or ``None``."""
    global _EXT_MOD, _LOAD_ATTEMPTED, HAS_D2M_CUDA_OPS
    if _LOAD_ATTEMPTED and not force_reload:
        return _EXT_MOD
    _LOAD_ATTEMPTED = True
    if not torch.cuda.is_available():
        HAS_D2M_CUDA_OPS = False
        return None
    if os.environ.get("D2M_DISABLE_CUDA_OPS", "0") == "1":
        HAS_D2M_CUDA_OPS = False
        return None

    try:
        from torch.utils.cpp_extension import load

        _ensure_msvc_env()
        pkg_dir = Path(__file__).resolve().parent
        # Copy sources into ASCII build dir if workspace path contains non-ASCII chars.
        build_dir = _cache_build_dir()
        src_dir = build_dir / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        sources: list[str] = []
        for fname in ("bindings.cpp", "kernels.cu"):
            dst = src_dir / fname
            content = (pkg_dir / fname).read_bytes()
            if (not dst.is_file()) or (dst.read_bytes() != content):
                dst.write_bytes(content)
            sources.append(str(dst))

        extra_cuda = ["-O3", "--use_fast_math"]
        if os.name == "nt":
            extra_cuda.append("-allow-unsupported-compiler")
        extra_cflags = ["/O2"] if os.name == "nt" else ["-O3"]

        _EXT_MOD = load(
            name="d2m_cuda_ops_ext",
            sources=sources,
            build_directory=str(build_dir),
            extra_cflags=extra_cflags,
            extra_cuda_cflags=extra_cuda,
            verbose=False,
        )
        HAS_D2M_CUDA_OPS = True
    except Exception:
        _EXT_MOD = None
        HAS_D2M_CUDA_OPS = False
    return _EXT_MOD


class _FusedSkyBilagridFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        pred_rgb: torch.Tensor,
        alpha: torch.Tensor,
        rays_cam: torch.Tensor,
        R_w2c: torch.Tensor,
        sky_faces: torch.Tensor,
        bilagrid: torch.Tensor | None,
        horizon_mask: bool,
        horizon_low_z: float,
        horizon_high_z: float,
    ) -> torch.Tensor:
        ext = load_cuda_ops()
        assert ext is not None
        use_bg = bilagrid is not None
        bg_t = bilagrid if use_bg else torch.empty((0,), device=pred_rgb.device, dtype=pred_rgb.dtype)
        out = ext.fused_sky_bilagrid_forward(
            pred_rgb.contiguous(),
            alpha.contiguous(),
            rays_cam.contiguous(),
            R_w2c.contiguous(),
            sky_faces.contiguous(),
            bg_t.contiguous(),
            bool(use_bg),
            bool(horizon_mask),
            float(horizon_low_z),
            float(horizon_high_z),
        )
        ctx.save_for_backward(pred_rgb, alpha, rays_cam, R_w2c, sky_faces, bg_t)
        ctx.use_bg = use_bg
        ctx.horizon_mask = bool(horizon_mask)
        ctx.horizon_low_z = float(horizon_low_z)
        ctx.horizon_high_z = float(horizon_high_z)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        ext = load_cuda_ops()
        assert ext is not None
        pred_rgb, alpha, rays_cam, R_w2c, sky_faces, bg_t = ctx.saved_tensors
        g_pred, g_alpha, g_sky, g_bg = ext.fused_sky_bilagrid_backward(
            grad_out.contiguous(),
            pred_rgb.contiguous(),
            alpha.contiguous(),
            rays_cam.contiguous(),
            R_w2c.contiguous(),
            sky_faces.contiguous(),
            bg_t.contiguous(),
            bool(ctx.use_bg),
            bool(ctx.horizon_mask),
            float(ctx.horizon_low_z),
            float(ctx.horizon_high_z),
        )
        return (
            g_pred,
            g_alpha,
            None,
            None,
            g_sky,
            g_bg if ctx.use_bg else None,
            None,
            None,
            None,
        )


def fused_sky_bilagrid(
    pred_rgb: torch.Tensor,
    alpha: torch.Tensor,
    rays_cam: torch.Tensor,
    R_w2c: torch.Tensor,
    sky_faces: torch.Tensor,
    bilagrid: torch.Tensor | None = None,
    *,
    horizon_mask: bool = True,
    horizon_low_z: float = -0.08,
    horizon_high_z: float = 0.04,
) -> torch.Tensor:
    """Fused skybox + alpha composite + optional 3D bilagrid forward/backward."""
    return _FusedSkyBilagridFn.apply(
        pred_rgb,
        alpha,
        rays_cam,
        R_w2c,
        sky_faces,
        bilagrid,
        horizon_mask,
        horizon_low_z,
        horizon_high_z,
    )


def fused_sky_composite(
    pred_rgb: torch.Tensor,
    alpha: torch.Tensor,
    rays_cam: torch.Tensor,
    R_w2c: torch.Tensor,
    sky_faces: torch.Tensor,
    *,
    horizon_mask: bool = True,
    horizon_low_z: float = -0.08,
    horizon_high_z: float = 0.04,
) -> torch.Tensor:
    """Inference-only fused skybox + alpha composite (no autograd graph)."""
    ext = load_cuda_ops()
    assert ext is not None
    empty = torch.empty((0,), device=pred_rgb.device, dtype=pred_rgb.dtype)
    return ext.fused_sky_bilagrid_forward(
        pred_rgb.contiguous(),
        alpha.contiguous(),
        rays_cam.contiguous(),
        R_w2c.contiguous(),
        sky_faces.contiguous(),
        empty,
        False,
        bool(horizon_mask),
        float(horizon_low_z),
        float(horizon_high_z),
    )


def masked_adam_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    vis_mask: torch.Tensor,
    *,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-15,
    step_t: int,
) -> None:
    """In-place visibility-masked Adam step compatible with ``MCMCStrategy`` state dicts."""
    ext = load_cuda_ops()
    assert ext is not None
    ext.masked_adam_step(
        param,
        grad.contiguous(),
        exp_avg,
        exp_avg_sq,
        vis_mask.contiguous(),
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        int(step_t),
    )


class _FusedSSIMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ext = load_cuda_ops()
        assert ext is not None
        ssim_map, dm1, dm2, ds1 = ext.fused_ssim_forward(img1.contiguous(), img2.contiguous())
        ctx.save_for_backward(img1, img2, dm1, dm2, ds1)
        return ssim_map

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:  # type: ignore[override]
        ext = load_cuda_ops()
        assert ext is not None
        img1, img2, dm1, dm2, ds1 = ctx.saved_tensors
        grad_img1 = ext.fused_ssim_backward(
            grad_out.contiguous(),
            img1.contiguous(),
            img2.contiguous(),
            dm1,
            dm2,
            ds1,
        )
        return grad_img1, None


def fused_ssim_map(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """Compute differentiable 11x11 Gaussian SSIM map on ``[H, W, 3]`` CUDA tensors."""
    return _FusedSSIMFn.apply(img1, img2)
