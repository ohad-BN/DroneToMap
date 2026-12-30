"""CUDA VRAM telemetry, peak-memory tracking, and 8 GB budget enforcement."""
from __future__ import annotations

import gc
from types import TracebackType
from typing import Any

HARD_VRAM_LIMIT_MB = 7200.0
BYTES_PER_MB = 1024 ** 2


def _import_torch() -> Any | None:
    try:
        import torch  # type: ignore
    except ImportError:
        return None
    return torch


def _cuda_ready(torch_mod: Any | None) -> bool:
    # A hidden card (CUDA_VISIBLE_DEVICES="") can still count as available.
    return bool(torch_mod is not None and torch_mod.cuda.is_available() and torch_mod.cuda.device_count() > 0)


def server_draws() -> bool:
    """Whether this computer's server can draw scenes itself: needs an NVIDIA card and gsplat. Otherwise the browser does."""
    from importlib.util import find_spec

    return _cuda_ready(_import_torch()) and find_spec("gsplat") is not None


def vram_snapshot(device: int = 0) -> dict[str, Any]:
    """Return a CPU-safe snapshot of current CUDA VRAM usage in MiB."""
    torch_mod = _import_torch()
    if not _cuda_ready(torch_mod):
        return {
            "cuda_available": False,
            "device": device,
            "device_name": None,
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "total_mb": 0.0,
            "free_mb": 0.0,
        }

    props = torch_mod.cuda.get_device_properties(device)
    free_b, total_b = torch_mod.cuda.mem_get_info(device)
    return {
        "cuda_available": True,
        "device": device,
        "device_name": props.name,
        "allocated_mb": round(torch_mod.cuda.memory_allocated(device) / BYTES_PER_MB, 2),
        "reserved_mb": round(torch_mod.cuda.memory_reserved(device) / BYTES_PER_MB, 2),
        "total_mb": round(total_b / BYTES_PER_MB, 2),
        "free_mb": round(free_b / BYTES_PER_MB, 2),
    }


def release_cuda_cache() -> None:
    """Trigger Python garbage collection and release cached CUDA blocks if available."""
    gc.collect()
    torch_mod = _import_torch()
    if _cuda_ready(torch_mod):
        torch_mod.cuda.empty_cache()


class VRAMBudgetExceededError(RuntimeError):
    """Raised when peak CUDA VRAM exceeds the configured budget."""


class VRAMTracker:
    """Context manager measuring peak CUDA allocation against a hard MB ceiling.

    Safe to use on CPU-only machines (records zeros and reports ``cuda_available=False``).
    """

    def __init__(
        self,
        *,
        limit_mb: float | None = HARD_VRAM_LIMIT_MB,
        device: int = 0,
        enforce: bool = False,
        label: str = "",
    ) -> None:
        self.limit_mb = limit_mb
        self.device = device
        self.enforce = enforce
        self.label = label

        self.cuda_available: bool = False
        self.start_allocated_mb: float = 0.0
        self.end_allocated_mb: float = 0.0
        self.peak_allocated_mb: float = 0.0
        self.peak_reserved_mb: float = 0.0
        self.delta_allocated_mb: float = 0.0

    def __enter__(self) -> "VRAMTracker":
        torch_mod = _import_torch()
        self.cuda_available = _cuda_ready(torch_mod)
        if self.cuda_available:
            torch_mod.cuda.synchronize(self.device)
            torch_mod.cuda.reset_peak_memory_stats(self.device)
            self.start_allocated_mb = torch_mod.cuda.memory_allocated(self.device) / BYTES_PER_MB
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        torch_mod = _import_torch()
        if self.cuda_available and _cuda_ready(torch_mod):
            torch_mod.cuda.synchronize(self.device)
            self.end_allocated_mb = round(torch_mod.cuda.memory_allocated(self.device) / BYTES_PER_MB, 2)
            self.peak_allocated_mb = round(torch_mod.cuda.max_memory_allocated(self.device) / BYTES_PER_MB, 2)
            self.peak_reserved_mb = round(torch_mod.cuda.max_memory_reserved(self.device) / BYTES_PER_MB, 2)
            self.delta_allocated_mb = round(self.end_allocated_mb - self.start_allocated_mb, 2)
            self.start_allocated_mb = round(self.start_allocated_mb, 2)

        if exc_type is None and self.enforce and self.limit_mb is not None:
            self.assert_under_budget(self.limit_mb)

    def assert_under_budget(self, limit_mb: float | None = None) -> None:
        cap = self.limit_mb if limit_mb is None else limit_mb
        if cap is None:
            return
        if self.peak_allocated_mb > cap:
            prefix = f"[{self.label}] " if self.label else ""
            raise VRAMBudgetExceededError(
                f"{prefix}Peak CUDA VRAM {self.peak_allocated_mb:.2f} MB exceeded budget {cap:.2f} MB."
            )

    def to_dict(self) -> dict[str, Any]:
        under_budget = True if self.limit_mb is None else self.peak_allocated_mb <= self.limit_mb
        return {
            "label": self.label,
            "cuda_available": self.cuda_available,
            "device": self.device,
            "start_allocated_mb": self.start_allocated_mb,
            "end_allocated_mb": self.end_allocated_mb,
            "peak_allocated_mb": self.peak_allocated_mb,
            "peak_reserved_mb": self.peak_reserved_mb,
            "delta_allocated_mb": self.delta_allocated_mb,
            "limit_mb": self.limit_mb,
            "under_budget": under_budget,
        }
