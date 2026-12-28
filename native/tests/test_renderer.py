"""The native renderer against gsplat: image, coverage, and every gradient."""
from __future__ import annotations

import math

import pytest
import torch

from rendering import Renderer, camera, gsplat_render


def scene(n: int, seed: int, big: float = 0.0):
    g = torch.Generator().manual_seed(seed)
    geometry = torch.empty(n, 11)
    geometry[:, :3] = torch.randn(n, 3, generator=g) * torch.tensor([3.0, 3.0, 2.0]) + torch.tensor([0.0, 0.0, 4.0])
    geometry[:, 3:7] = torch.randn(n, 4, generator=g)
    geometry[:, 7:10] = torch.randn(n, 3, generator=g) * 0.9 + math.log(0.04)
    if big:
        geometry[: n // 50, 7:10] += big
    geometry[:, 10] = torch.randn(n, generator=g) * 2.0
    colour = torch.randn(n, 48, generator=g) * 0.25
    return geometry.cuda(), colour.cuda()


def view(width: int, height: int, seed: int = 0):
    a = 0.15 * (seed + 1)
    v = torch.eye(4)
    v[:3, :3] = torch.tensor([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    v[:3, 3] = torch.tensor([0.1, -0.2, 0.3])
    k = torch.tensor([[0.6 * width, 0, 0.5 * width + 1.3], [0, 0.55 * width, 0.5 * height - 0.7], [0, 0, 1.0]])
    return v.cuda(), k.cuda()


@pytest.fixture()
def renderer(native):
    r = Renderer(native)
    yield r
    r.close()


def relative_error(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-20))


@pytest.mark.parametrize("n,width,height,degree,big", [
    (1, 64, 64, 0, 0.0), (2000, 256, 256, 3, 0.0), (20000, 333, 217, 2, 1.5), (60000, 512, 512, 1, 0.0)])
def test_image_and_gradients_match_gsplat(renderer, n, width, height, degree, big) -> None:
    geometry, colour = scene(n, seed=n, big=big)
    if n == 1:
        geometry[0, :3] = torch.tensor([0.2, 0.1, 4.0])
        geometry[0, 7:] = torch.tensor([-1.5, -2.0, -2.5, 3.0])
    v, k = view(width, height)
    cam = camera(v, k, width, height)
    rgb, alpha = renderer.render(geometry, colour, cam, degree)

    g_ref, c_ref = geometry.clone().requires_grad_(), colour.clone().requires_grad_()
    rgb_ref, alpha_ref = gsplat_render(g_ref, c_ref, v, k, width, height, degree)
    # Splats at the same depth or exactly at a cutoff may differ, so compare averages and outliers apart.
    assert float((rgb - rgb_ref).abs().mean()) < 2e-4
    assert float(((rgb - rgb_ref).abs() > 0.01).float().mean()) < 1e-3
    assert float((alpha - alpha_ref).abs().mean()) < 2e-4

    weight, weight_a = torch.randn_like(rgb), torch.randn_like(alpha)
    ((rgb_ref * weight).sum() + (alpha_ref * weight_a).sum()).backward()
    dg, dc, _ = renderer.backward(geometry, colour, cam, degree, rgb, alpha, weight, weight_a)
    limits = {"mean": 0.01, "quaternion": 0.01, "scale": 0.01, "opacity": 0.01}
    for (name, limit), part in zip(limits.items(), (slice(0, 3), slice(3, 7), slice(7, 10), slice(10, 11))):
        assert relative_error(dg[:, part], g_ref.grad[:, part]) < limit, name
    assert relative_error(dc, c_ref.grad) < 0.01


def test_pose_gradient_matches_gsplat(renderer) -> None:
    geometry, colour = scene(20000, seed=5)
    v, k = view(320, 256)
    rgb, alpha = renderer.render(geometry, colour, camera(v, k, 320, 256), 0)
    weight = torch.randn_like(rgb)
    _, _, pose = renderer.backward(geometry, colour, camera(v, k, 320, 256), 0, rgb, alpha, weight)

    delta = torch.zeros(6, device="cuda", requires_grad=True)
    x, y, z = delta[:3]
    zero = torch.zeros((), device="cuda")
    twist = torch.stack([
        torch.stack([zero, -z, y, delta[3]]), torch.stack([z, zero, -x, delta[4]]),
        torch.stack([-y, x, zero, delta[5]]), torch.zeros(4, device="cuda")])
    image, _ = gsplat_render(geometry, colour, v + twist @ v, k, 320, 256, 0)
    (image * weight).sum().backward()
    assert relative_error(pose, delta.grad) < 0.01


def test_inactive_tiles_stay_black_and_leave_the_rest_alone(renderer) -> None:
    geometry, colour = scene(5000, seed=3)
    v, k = view(256, 256)
    cam = camera(v, k, 256, 256)
    full, _ = renderer.render(geometry, colour, cam, 3)
    before = renderer.stats().intersections
    active = torch.ones(16, 16, dtype=torch.uint8, device="cuda")
    active[:, 8:] = 0
    half, _ = renderer.render(geometry, colour, cam, 3, active)
    assert float(half[:, 128:].abs().max()) == 0.0
    assert torch.equal(half[:, :128], full[:, :128])
    assert renderer.stats().intersections < before


def test_nothing_in_view(renderer) -> None:
    geometry, colour = scene(100, seed=1)
    geometry[:, 2] = -50.0
    v, k = view(64, 64)
    cam = camera(v, k, 64, 64)
    rgb, alpha = renderer.render(geometry, colour, cam, 3)
    assert float(rgb.abs().max()) == 0.0 and float(alpha.abs().max()) == 0.0
    dg, dc, dp = renderer.backward(geometry, colour, cam, 3, rgb, alpha, torch.ones_like(rgb))
    assert float(dg.abs().max()) == 0.0 and float(dc.abs().max()) == 0.0 and float(dp.abs().max()) == 0.0
