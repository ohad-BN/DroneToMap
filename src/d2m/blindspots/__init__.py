"""Two-tier blindspot detection, VisDom pruning, regularization, and decoupled repair (M5)."""
from __future__ import annotations

from d2m.blindspots.visdom import (
    VisDomReport,
    apply_visdom_mask_to_model,
    compute_gaussian_visibility,
    load_ply_to_gaussian_model,
    prune_visdom_floaters,
)

__all__ = [
    "VisDomReport",
    "apply_visdom_mask_to_model",
    "compute_gaussian_visibility",
    "load_ply_to_gaussian_model",
    "prune_visdom_floaters",
]
