"""ms per loss + gradient: PyTorch reference against the native kernel. Run directly."""
from __future__ import annotations

import os
import time

os.environ["D2M_DISABLE_CUDA_OPS"] = "1"  # before d2m loads: measure the plain PyTorch version

import torch
from conftest import DLL, Native

from d2m.gs.rasterizer import masked_photometric_loss


def _median_ms(fn, n: int = 60) -> float:
    times = []
    for i in range(n + 10):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= 10:
            times.append(1e3 * (time.perf_counter() - t))
    return sorted(times)[n // 2]


native = Native(DLL)
for size in (1024, 1536):
    target = torch.rand(size, size, 3, device="cuda")
    pred = (target + 0.05 * torch.randn_like(target)).requires_grad_()
    mask = torch.ones(size, size, dtype=torch.bool, device="cuda")
    scratch = native.scratch(size, size)

    def reference() -> None:
        pred.grad = None
        masked_photometric_loss(pred, target, mask)[0].backward()

    ref = _median_ms(reference)
    nat = _median_ms(lambda: native.photometric_loss(pred.detach(), target, mask, scratch=scratch))
    print(f"{size}x{size}: PyTorch {ref:.2f} ms | native {nat:.2f} ms | {ref / nat:.1f}x")
