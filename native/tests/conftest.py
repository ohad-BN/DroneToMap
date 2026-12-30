"""Loads the native library; the Python implementation in src/d2m is the reference."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import pytest
import torch

from d2m.gs.native_paths import engine_path

EXE = engine_path()
DLL = EXE.with_name("d2m_native.dll") if os.name == "nt" else EXE.parent.parent / "libd2m_native.so"


class Native:
    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        self.lib.d2m_last_error.restype = ctypes.c_char_p
        self.lib.d2m_photometric_loss_scratch_bytes.restype = ctypes.c_uint64
        self.lib.d2m_photometric_loss.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]

    def photometric_loss(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None,
        lambda_ssim: float = 0.2, scratch: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(values = [total, l1, ssim], gradient)``."""
        h, w = pred.shape[:2]
        if scratch is None:
            scratch = self.scratch(w, h)
        grad, values = torch.empty_like(pred), torch.empty(3, device=pred.device)
        m = None if mask is None else mask.to(torch.uint8).contiguous()
        rc = self.lib.d2m_photometric_loss(
            pred.data_ptr(), target.data_ptr(), None if m is None else m.data_ptr(),
            0 if m is None else int(m.sum()), w, h, lambda_ssim, scratch.data_ptr(), grad.data_ptr(), values.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(self.lib.d2m_last_error().decode())
        return values, grad

    def scratch(self, w: int, h: int) -> torch.Tensor:
        return torch.empty(self.lib.d2m_photometric_loss_scratch_bytes(w, h), dtype=torch.uint8, device="cuda")


@pytest.fixture(scope="session")
def native() -> Native:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if not DLL.is_file():
        pytest.skip(f"{DLL} not built; run native/build.ps1 or native/build.sh")
    return Native(DLL)
