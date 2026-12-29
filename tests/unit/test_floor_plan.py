"""The floor plan, on a room whose size is known."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from d2m.foveated.scene import GPUSceneBuffer
from d2m.gs import floor_plan

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]
RED, GREEN, BLUE = (0.9, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.9)


def _sheet(origin, a, b, colour):
    """Flat splats every 5 cm over the rectangle spanned by a and b."""
    origin, a, b = (torch.tensor(v, dtype=torch.float32) for v in (origin, a, b))
    n, m = (int(v.norm() / 0.05) for v in (a, b))
    i, j = torch.meshgrid((torch.arange(n) + 0.5) / n, (torch.arange(m) + 0.5) / m, indexing="ij")
    points = origin + i.reshape(-1, 1) * a + j.reshape(-1, 1) * b
    thin = torch.where((a != 0) | (b != 0), 0.03, 0.002).expand(len(points), 3)
    return points, thin, torch.tensor(colour).expand(len(points), 3)


@pytest.fixture(scope="module")
def room() -> GPUSceneBuffer:
    """6 x 4 m, 3 m high, floor at z = -1; red floor, green walls, blue ceiling."""
    up, x, y = [0, 0, 3], [6, 0, 0], [0, 4, 0]
    sheets = [
        _sheet([0, 0, -1], x, y, RED), _sheet([0, 0, 2], x, y, BLUE), _sheet([0, 0, -1], x, up, GREEN),
        _sheet([0, 4, -1], x, up, GREEN), _sheet([0, 0, -1], y, up, GREEN), _sheet([6, 0, -1], y, up, GREEN),
    ]
    means, scales, rgb = (torch.cat(parts).cuda() for parts in zip(*sheets, strict=True))
    quats = torch.tensor([1.0, 0, 0, 0], device="cuda:0").expand(len(means), 4)
    return GPUSceneBuffer(means, quats, scales, torch.full((len(means),), 0.98, device="cuda:0"), ((rgb - 0.5) / 0.28209479)[:, None], sh_degree=0)


PATH = np.stack([np.linspace(1, 5, 20), np.full(20, 2.0), np.full(20, 0.5)], axis=1)


def test_plan_shows_the_floor_at_its_size_without_the_ceiling(room: GPUSceneBuffer) -> None:
    image, meta = floor_plan.draw(room, PATH)
    assert meta["floor_z"] == pytest.approx(-1.0, abs=0.06)
    assert meta["area_m2"] == pytest.approx(24.0, rel=0.12)

    def at(x: float, y: float) -> np.ndarray:
        column, row = (x - meta["origin"][0]) / meta["metres_per_px"], (meta["origin"][1] - y) / meta["metres_per_px"]
        return image[int(row), int(column)].astype(int)

    for x, y in ((1.0, 1.0), (3.0, 2.0), (5.0, 3.0)):
        assert at(x, y)[0] > 180 and at(x, y)[2] < 80  # red floor, not blue ceiling
    assert at(3.0, 0.0).max() < 120  # a wall is dark
    marked = floor_plan.annotate(image, meta, PATH)
    assert marked.shape[0] == image.shape[0] + 70


def test_a_scene_without_a_floor_is_refused(room: GPUSceneBuffer) -> None:
    with pytest.raises(ValueError, match="No floor"):
        floor_plan.draw(room, PATH + [100.0, 0.0, 0.0])
