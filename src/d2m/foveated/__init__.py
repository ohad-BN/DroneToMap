"""CUDA foveated ("tunnel vision") renderer, TrajectoryPlayer & streaming session (M6)."""
from __future__ import annotations

from d2m.foveated.benchmark import run_flythrough_benchmark
from d2m.foveated.camera import (
    CameraPose,
    TrajectoryPlayer,
    build_foveal_blend_mask,
    compute_eccentricity_rad,
    look_at_w2c,
    slerp_wxyz,
)
from d2m.foveated.renderer import FoveatedConfig, FoveatedMode, FoveatedRenderer, pinhole_K
from d2m.foveated.scene import GPUSceneBuffer
from d2m.foveated.stream import FoveatedRenderSession

__all__ = [
    "CameraPose",
    "FoveatedConfig",
    "FoveatedMode",
    "FoveatedRenderSession",
    "FoveatedRenderer",
    "GPUSceneBuffer",
    "TrajectoryPlayer",
    "build_foveal_blend_mask",
    "compute_eccentricity_rad",
    "look_at_w2c",
    "pinhole_K",
    "run_flythrough_benchmark",
    "slerp_wxyz",
]
