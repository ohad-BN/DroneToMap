"""The reliability map: measuring a scene against its photos, storing the result and drawing it."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from d2m.foveated.scene import GPUSceneBuffer
from d2m.gs import reliability

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _wall(n: int = 40, device: str = "cpu") -> GPUSceneBuffer:
    """A checked wall 3 m in front of the camera, 4 m wide."""
    y, x = torch.meshgrid(torch.linspace(-2, 2, n), torch.linspace(-2, 2, n), indexing="ij")
    means = torch.stack([x, y, torch.full_like(x, 3.0)], dim=-1).reshape(-1, 3)
    count = len(means)
    shade = (((means[:, 0] * 2).floor() + (means[:, 1] * 2).floor()) % 2 * 0.6 + 0.2)[:, None].expand(-1, 3)
    quats = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(count, 4)
    # Sizes differ so that sorting by importance really reorders the splats.
    scales = torch.linspace(0.05, 0.07, count)[:, None].expand(-1, 3)
    parts = [t.contiguous().to(device) for t in (means, quats, scales, torch.full((count,), 0.95), (shade[:, None] - 0.5) / 0.28209479)]
    return GPUSceneBuffer(*parts, sh_degree=0)


def test_structure_error_is_zero_for_the_same_image_and_high_for_a_blurred_one() -> None:
    photo = torch.rand(64, 64, 1, generator=torch.Generator().manual_seed(0)).expand(-1, -1, 3)
    flat = torch.full_like(photo, 0.5)
    assert float(reliability.structure_error(photo, photo).max()) < 1e-3
    assert float(reliability.structure_error(flat, photo).mean()) > 0.8


def test_colours_go_from_green_to_red_and_mark_what_was_barely_filmed() -> None:
    rgb = torch.ones(3, 3)
    green, red, purple = reliability.colours(torch.tensor([0.0, 0.9, 0.0]), torch.tensor([9, 9, 1]), rgb)
    assert green.argmax() == 1 and red.argmax() == 0 and purple.argmax() == 2


def test_the_saved_map_follows_the_scene_order_and_is_ignored_for_another_scene(tmp_path: Path) -> None:
    scene = _wall(10)
    file_row = np.arange(100, dtype=np.uint8)
    np.savez_compressed(tmp_path / reliability.RELIABILITY_FILE, error=file_row, views=file_row)
    error, views = reliability.load(tmp_path, scene)
    assert torch.equal(views, scene.order.int())
    assert torch.allclose(error * 255, scene.order.float())
    assert reliability.load(tmp_path, _wall(11)) is None
    assert reliability.load(tmp_path / "missing", scene) is None


@pytest.mark.cuda
@CUDA
def test_measure_finds_the_half_that_differs_from_the_photos() -> None:
    import gsplat

    scene = _wall(device="cuda:0")
    K = torch.tensor([[100.0, 0, 64], [0, 100.0, 64], [0, 0, 1]], device="cuda:0")
    view = torch.eye(4, device="cuda:0")
    with torch.no_grad():
        photo = gsplat.rasterization(
            means=scene.means, quats=scene.quats, scales=scene.scales, opacities=scene.opacities, colors=scene.sh_full,
            viewmats=view[None], Ks=K[None], width=128, height=128, sh_degree=0, packed=True, rasterize_mode="antialiased",
        )[0][0].clamp(0, 1)
    photo[:, 64:] = torch.rand((128, 64, 1), device="cuda:0", generator=torch.Generator("cuda:0").manual_seed(1))
    dataset = SimpleNamespace(
        train_views=[(k, 0) for k in range(4)], _cache={}, _render_keyframe_crops=lambda kf: [(0, None)],
        get_view=lambda kf, crop, device: SimpleNamespace(rgb=photo, viewmat=view, K=K, mask=None),
    )
    error, views = reliability.measure(scene, dataset)
    left, right = scene.means[:, 0] < -0.4, scene.means[:, 0] > 0.4
    middle = scene.means.abs()[:, :2].amax(dim=1) < 1.6
    assert int(views[middle].min()) == 4
    # The brightness match is fitted to the whole image, so the untouched half is not exactly zero.
    assert float(error[left & middle].mean()) < 0.25 < 0.5 < float(error[right & middle].mean())
