"""Parity of the native loss with ``d2m.gs.rasterizer.masked_photometric_loss``.

The reference runs in float64: it is more accurate than either float32 version, and it never
takes the float32-only ``d2m.cuda_ops`` path, so the test cannot compare two custom kernels.
"""
from __future__ import annotations

import pytest
import torch

from d2m.gs.rasterizer import masked_photometric_loss


def _images(h: int, w: int, noise: float) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator("cuda").manual_seed(h * w)
    coarse = torch.rand(1, 3, 6, 7, device="cuda", generator=gen)
    target = torch.nn.functional.interpolate(coarse, (h, w), mode="bilinear")[0].permute(1, 2, 0).contiguous()
    # Values outside [0, 1] exercise the clamp in front of SSIM.
    return target + noise * torch.randn(h, w, 3, device="cuda", generator=gen), target


def _reference(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None, lam: float):
    p = pred.double().requires_grad_()
    out = masked_photometric_loss(p, target.double(), mask, lambda_ssim=lam)
    out[0].backward()
    return torch.stack([v.detach() for v in out]), p.grad


@pytest.mark.parametrize(("h", "w"), [(64, 80), (257, 131), (7, 5), (1024, 1024)])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("noise", [0.02, 0.4])
def test_matches_reference(native, h: int, w: int, masked: bool, noise: float) -> None:
    pred, target = _images(h, w, noise)
    mask = None
    if masked:
        mask = torch.zeros(h, w, dtype=torch.bool, device="cuda")
        mask[h // 5 :, : max(1, 3 * w // 4)] = True
    values, grad = native.photometric_loss(pred, target, mask)
    ref_values, ref_grad = _reference(pred, target, mask, 0.2)
    assert torch.allclose(values.double(), ref_values, rtol=0, atol=2e-6)
    rel = (grad.double() - ref_grad).norm() / ref_grad.norm()
    assert rel < 1e-4, f"relative gradient error {rel:.2e}"


@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_each_term_alone(native, lam: float) -> None:
    pred, target = _images(90, 70, 0.1)
    values, grad = native.photometric_loss(pred, target, lambda_ssim=lam)
    ref_values, ref_grad = _reference(pred, target, None, lam)
    assert torch.allclose(values.double(), ref_values, rtol=0, atol=2e-6)
    assert (grad.double() - ref_grad).norm() / ref_grad.norm() < 1e-4


def test_empty_mask_gives_no_gradient(native) -> None:
    pred, target = _images(40, 40, 0.1)
    values, grad = native.photometric_loss(pred, target, torch.zeros(40, 40, dtype=torch.bool, device="cuda"))
    assert torch.isfinite(values).all() and not grad.any()


def test_reports_errors(native) -> None:
    pred, target = _images(8, 8, 0.1)
    rc = native.lib.d2m_photometric_loss(pred.data_ptr(), target.data_ptr(), None, 0, 8, 8, 0.2, None, None, None)
    assert rc != 0 and b"null device pointer" in native.lib.d2m_last_error()
