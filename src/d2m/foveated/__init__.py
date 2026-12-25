"""CUDA foveated ("tunnel vision") renderer, TrajectoryPlayer & streaming session (M6)."""
from __future__ import annotations

from d2m.foveated.camera import (
    CameraPose,
    TrajectoryPlayer,
    build_foveal_blend_mask,
    compute_eccentricity_rad,
    look_at_w2c,
    slerp_wxyz,
)
from d2m.foveated.scene import GPUSceneBuffer

__all__ = [
    "CameraPose",
    "GPUSceneBuffer",
    "TrajectoryPlayer",
    "build_foveal_blend_mask",
    "compute_eccentricity_rad",
    "look_at_w2c",
    "slerp_wxyz",
]
