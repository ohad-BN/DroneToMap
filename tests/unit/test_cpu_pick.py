"""Clicking on a surface without an NVIDIA card."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from d2m.foveated.cpu_pick import pick


def wall(path, depth: float, opacity: float = 0.95) -> None:
    """A wall of flat splats facing the camera, 5 cm apart."""
    from d2m.gs.export import export_ply
    from d2m.gs.init_points import GaussianModel

    xs = torch.arange(-2, 2, 0.05)
    x, y = torch.meshgrid(xs, xs, indexing="ij")
    n = x.numel()
    model = GaussianModel(
        torch.stack([x.ravel(), y.ravel(), torch.full((n,), depth)], 1),
        torch.tensor([1.0, 0, 0, 0]).repeat(n, 1),
        torch.log(torch.tensor([0.05, 0.05, 0.005])).repeat(n, 1),
        torch.full((n,), float(np.log(opacity / (1 - opacity)))),
        torch.zeros(n, 1, 3),
        torch.zeros(n, 15, 3),
    )
    export_ply(model, path, min_opacity=0.0)


@pytest.mark.unit
def test_pick_finds_the_wall(tmp_path):
    wall(tmp_path / "wall.ply", 3.0)
    hit = pick(tmp_path / "wall.ply", np.eye(4), width=1280, height=720, fov_deg=70, xy=(0.6, 0.5))
    assert hit is not None
    x = 3.0 * (0.1 * 1280) / (640 / np.tan(np.radians(35)))
    np.testing.assert_allclose(hit["point"], [x, 0.0, 3.0], atol=0.02)
    assert hit["distance_m"] == pytest.approx(np.hypot(x, 3.0), abs=0.02)
    assert hit["spread_m"] < 0.02
    behind = np.diag([-1.0, 1.0, -1.0, 1.0])
    assert pick(tmp_path / "wall.ply", behind, width=1280, height=720, fov_deg=70, xy=(0.5, 0.5)) is None
