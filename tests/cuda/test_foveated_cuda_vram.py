"""L3 CUDA/VRAM tests for FoveatedRenderer guard-margin PSNR, debug ring & live toggle (M6.P2)."""
from __future__ import annotations

import math

import pytest
import torch

from d2m.foveated.camera import build_foveal_blend_mask, look_at_w2c
from d2m.foveated.renderer import FoveatedRenderer
from d2m.foveated.scene import GPUSceneBuffer
from d2m.gs.rasterizer import psnr_metric
from d2m.vram import VRAMTracker


def _make_synthetic_gpu_scene(n: int = 20_000, sh_degree: int = 3, device: str = "cuda:0") -> GPUSceneBuffer:
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(123)
    means = (torch.rand((n, 3), generator=gen, device=dev) - 0.5) * torch.tensor([16.0, 16.0, 8.0], device=dev)
    means[:, 1] += 10.0  # push cluster in front of camera looking along +Y
    quats = torch.randn((n, 4), generator=gen, device=dev)
    quats = quats / torch.clamp(torch.linalg.norm(quats, dim=-1, keepdim=True), min=1e-8)
    scales = torch.rand((n, 3), generator=gen, device=dev) * 0.18 + 0.04
    opacities = torch.rand((n,), generator=gen, device=dev) * 0.7 + 0.25
    k_sh = (sh_degree + 1) ** 2
    sh_full = torch.randn((n, k_sh, 3), generator=gen, device=dev) * 0.15
    sh_full[:, 0, :] = torch.rand((n, 3), generator=gen, device=dev) * 2.0 - 1.0
    return GPUSceneBuffer(means, quats, scales, opacities, sh_full, sh_degree=sh_degree, source_path="synthetic")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FoveatedRenderer tests")
def test_foveated_inner_core_psnr_ge_40db_and_debug_ring() -> None:
    scene = _make_synthetic_gpu_scene(n=20_000, sh_degree=3, device="cuda:0")
    renderer = FoveatedRenderer(scene, mode="off")
    vm = look_at_w2c((0.0, 0.0, 0.0), (0.0, 10.0, 0.0))

    rgb_off, info_off = renderer.render(vm, 1280, 720, fov_deg=70.0)
    renderer.set_mode("balanced")
    rgb_bal, info_bal = renderer.render(vm, 1280, 720, fov_deg=70.0)
    rgb_ring, _ = renderer.render(vm, 1280, 720, fov_deg=70.0, show_debug_ring=True)
    renderer.set_mode("aggressive")
    rgb_agg, _ = renderer.render(vm, 1280, 720, fov_deg=70.0)

    for img in (rgb_off, rgb_bal, rgb_ring, rgb_agg):
        assert img.shape == (720, 1280, 3)
        assert bool(torch.isfinite(img).all().item())
        assert float(img.min().item()) >= 0.0 and float(img.max().item()) <= 1.0

    assert info_off["mode"] == "off"
    assert info_bal["mode"] == "balanced"

    # Guard margin must preserve inner foveal core at >= 40.0 dB vs full SH3 render.
    blend, (x0, y0, wf, hf) = build_foveal_blend_mask(
        720, 1280, gaze_xy=(0.5, 0.5), fovea_frac=0.38, feather_frac=0.32, tile_align=16, device="cuda:0"
    )
    core = blend[..., 0] >= 0.99
    psnr_core = psnr_metric(rgb_bal[y0 : y0 + hf, x0 : x0 + wf], rgb_off[y0 : y0 + hf, x0 : x0 + wf], mask=core)
    assert psnr_core >= 40.0, f"Expected foveal inner-core PSNR >= 40 dB, got {psnr_core:.2f} dB"

    # Debug ring must modify outer ring pixels while keeping inner foveal core bit-identical.
    core_diff = float(
        (rgb_ring[y0 : y0 + hf, x0 : x0 + wf][core] - rgb_bal[y0 : y0 + hf, x0 : x0 + wf][core]).abs().max().item()
    )
    ring_band = (blend[..., 0] > 0.03) & (blend[..., 0] < 0.14)
    ring_diff = float(
        (rgb_ring[y0 : y0 + hf, x0 : x0 + wf][ring_band] - rgb_bal[y0 : y0 + hf, x0 : x0 + wf][ring_band]).abs().max().item()
    )
    assert core_diff < 1e-6
    assert ring_diff > 0.05
    scene.release()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for zero-restart toggle VRAM test")
def test_foveated_zero_restart_toggle_vram_flat() -> None:
    scene = _make_synthetic_gpu_scene(n=20_000, sh_degree=3, device="cuda:0")
    renderer = FoveatedRenderer(scene, mode="off")
    vm = look_at_w2c((0.0, 0.0, 0.0), (0.0, 10.0, 0.0))

    # Warm up CUDA allocator once before leak check.
    for mode in ("off", "balanced", "aggressive"):
        renderer.set_mode(mode)  # type: ignore[arg-type]
        renderer.render(vm, 1280, 720)
    torch.cuda.synchronize()

    with VRAMTracker(limit_mb=3500.0, enforce=True, label="foveated_toggle") as tr:
        modes = ("off", "balanced", "aggressive")
        for i in range(30):
            renderer.set_mode(modes[i % 3])  # type: ignore[arg-type]
            _img, info = renderer.render(vm, 1280, 720, measure_gpu_ms=(i % 10 == 0))
            if i % 10 == 0:
                assert info["gpu_ms"] is not None and math.isfinite(info["gpu_ms"]) and info["gpu_ms"] > 0.0

    assert tr.peak_allocated_mb < 3500.0
    assert abs(tr.delta_allocated_mb) < 50.0
    scene.release()
