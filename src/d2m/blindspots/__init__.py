"""Two-tier blindspot detection, VisDom pruning, regularization, and decoupled repair (M5)."""
from __future__ import annotations

from d2m.blindspots.regularizers import (
    anisotropy_scale_loss,
    depth_to_normals_fisheye,
    edge_aware_normal_smoothness_loss,
    masked_depth_loss,
)
from d2m.blindspots.visdom import (
    VisDomReport,
    apply_visdom_mask_to_model,
    compute_gaussian_visibility,
    load_ply_to_gaussian_model,
    prune_visdom_floaters,
)

__all__ = [
    "VisDomReport",
    "anisotropy_scale_loss",
    "apply_visdom_mask_to_model",
    "compute_gaussian_visibility",
    "depth_to_normals_fisheye",
    "edge_aware_normal_smoothness_loss",
    "load_ply_to_gaussian_model",
    "masked_depth_loss",
    "prune_visdom_floaters",
]
