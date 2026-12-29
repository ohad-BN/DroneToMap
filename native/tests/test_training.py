"""The native trainer against PyTorch's autograd and Adam, and on small synthetic scenes."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import DLL
from rendering import gsplat_render

from d2m.gs.rasterizer import masked_photometric_loss

EXE = DLL.with_name("d2m.exe")
SIZE = 128


def view_matrix(yaw: float, x: float = 0.0) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = [[c, 0, -s], [0, 1, 0], [s, 0, c]]
    m[0, 3] = x
    return m


def splats(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    geometry = torch.zeros(n, 11)
    direction = torch.nn.functional.normalize(torch.randn(n, 3, generator=g), dim=1)
    geometry[:, :3] = direction * (3 + 3 * torch.rand(n, 1, generator=g))
    geometry[:, 3:7] = torch.randn(n, 4, generator=g)
    geometry[:, 7:10] = -2.2 + 0.4 * torch.randn(n, 3, generator=g)
    geometry[:, 10] = torch.randn(n, generator=g)
    colour = 0.05 * torch.randn(n, 48, generator=g)
    colour[:, :3] = torch.randn(n, 3, generator=g)
    return geometry, colour


K = torch.tensor([[64.0, 0, 64], [0, 64, 64], [0, 0, 1]])


def write_scene(folder: Path, geometry, colour, poses, images, mask) -> Path:
    """The layout read by native/src/train/scene.cpp, with one crop that is the lens image itself."""
    i32, f32 = (lambda *v: np.array(v, "<i4").tobytes()), (lambda a: np.asarray(a, "<f4").tobytes())
    path = folder / "scene.bin"
    with open(path, "wb") as f:
        f.write(b"D2MSCN01" + i32(SIZE, SIZE) + f32([64, 64, 64, 64, 2.0]))
        f.write(i32(1) + f32(np.eye(3)) + mask.astype(np.uint8).tobytes())
        f.write(i32(len(poses)) + b"".join(f32(p[:3, :3]) + f32(p[:3, 3]) for p in poses))
        f.write(i32(len(poses)) + b"".join(i32(i, 0, i) + f32([1.0]) for i in range(len(poses))))
        f.write(i32(1) + f32([0, 0, 100]))
        f.write(i32(len(geometry)) + f32(geometry) + f32(colour))
        name = str(folder).replace("\\", "/").encode()
        f.write(i32(len(name)) + name)
    for i, image in enumerate(images):
        np.save(folder / f"kf{i:04d}_c0.npy", image)
    return path


def run(folder: Path, scene: Path, **settings) -> tuple[dict, str]:
    command = [str(EXE), "train", str(scene), str(folder / "model.bin")]
    for k, v in settings.items():
        command += [f"--{k}", str(v)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    with open(folder / "model.bin", "rb") as f:
        assert f.read(8) == b"D2MMDL01"
        n, lenses = np.fromfile(f, "<i4", 2)
        np.fromfile(f, "<f4", 2)
        out = {"geometry": np.fromfile(f, "<f4", n * 11).reshape(n, 11), "colour": np.fromfile(f, "<f4", n * 48).reshape(n, 48),
               "exposure": np.fromfile(f, "<f4", lenses * 12).reshape(-1, 12), "pose": np.fromfile(f, "<f4", lenses * 6).reshape(-1, 6)}
    return out, done.stdout


def render_images(geometry, colour, poses) -> list[np.ndarray]:
    out = []
    for p in poses:
        rgb, _ = gsplat_render(geometry.cuda(), colour.cuda(), torch.from_numpy(p).cuda(), K.cuda(), SIZE, SIZE, 3)
        out.append((rgb.clamp(0, 1) * 255).round().byte().cpu().numpy())
    return out


@pytest.fixture(autouse=True)
def built() -> None:
    if not EXE.is_file() or not torch.cuda.is_available():
        pytest.skip("native engine or CUDA missing")


def test_updates_match_torch(tmp_path):
    """Regularisers, Adam and the postponed colour updates of splats that leave the view."""
    geometry, colour = splats(1500, 0)
    truth = splats(1500, 1)
    poses = [view_matrix(0.0), view_matrix(1.2), view_matrix(np.pi)]
    images = render_images(*truth, poses)
    mask = np.ones((SIZE, SIZE), bool)
    mask[80:, 30:90] = False
    steps = 25
    reg = dict(opacity_reg=0.02, scale_reg=0.03, big_scale_reg=0.04, aniso_reg=0.01)
    scene = write_scene(tmp_path, geometry, colour, poses, images, mask)
    model, _ = run(tmp_path, scene, iters=steps, max_splats=1500, sh_ramp=5, noise=0, shuffle=0, lr_exposure=0, lr_pose=0, visible_only=0,
                   lambda_ssim=0.2, lr_opacity=0.05, **reg)

    params = {"mean": geometry[:, :3], "quat": geometry[:, 3:7], "scale": geometry[:, 7:10], "opacity": geometry[:, 10:],
              "sh0": colour[:, :3], "rest": colour[:, 3:]}
    params = {k: v.clone().cuda().requires_grad_() for k, v in params.items()}
    rates = {"mean": 3.2e-4, "quat": 1e-3, "scale": 5e-3, "opacity": 5e-2, "sh0": 2.5e-3, "rest": 1.25e-4}
    adam = torch.optim.Adam([{"params": [p], "lr": rates[k]} for k, p in params.items()], eps=1e-15)
    m = torch.from_numpy(mask).cuda()
    for i in range(steps):
        adam.param_groups[0]["lr"] = 3.2e-4 * 0.01 ** (i / (steps - 1))
        j = i % len(poses)
        target = torch.from_numpy(images[j]).cuda().float() / 255
        g = torch.cat([params[k] for k in ("mean", "quat", "scale", "opacity")], 1)
        rgb, _ = gsplat_render(g, torch.cat([params["sh0"], params["rest"]], 1), torch.from_numpy(poses[j]).cuda(), K.cuda(), SIZE, SIZE, min(3, i // 5))
        loss = masked_photometric_loss(torch.where(m[..., None], rgb, target), target, m, lambda_ssim=0.2)[0]
        s = params["scale"].exp()
        ratio = s.max(1).values / s.min(1).values.clamp_min(1e-6)
        loss = loss + reg["opacity_reg"] * params["opacity"].sigmoid().mean() + reg["scale_reg"] * s.mean()
        loss = loss + reg["big_scale_reg"] * (s - 0.25).relu().mean() + reg["aniso_reg"] * (ratio - 10).relu().mean()
        adam.zero_grad()
        loss.backward()
        adam.step()

    want = torch.cat([params[k] for k in ("mean", "quat", "scale", "opacity", "sh0", "rest")], 1).detach().cpu()
    start, got = torch.cat([geometry, colour], 1), torch.from_numpy(np.concatenate([model["geometry"], model["colour"]], 1))
    for name, a, b in [("mean", 0, 3), ("quat", 3, 7), ("scale", 7, 10), ("opacity", 10, 11), ("sh0", 11, 14), ("rest", 14, 59)]:
        moved, off = (want - start)[:, a:b].abs(), (got - want)[:, a:b].abs()
        assert moved.mean() > 0, name
        # Adam turns the sign of a gradient near zero into a full step, so a few entries may differ.
        assert off.mean() < 0.03 * moved.mean(), (name, off.mean() / moved.mean())


def test_learns_scene_exposure_and_grows(tmp_path):
    truth = splats(1500, 1)
    poses = [view_matrix(a, 0.3 * i) for i, a in enumerate(np.linspace(0, 2 * np.pi, 12, endpoint=False))]
    images = render_images(*truth, poses)
    images[3] = (images[3] * 0.7).astype(np.uint8)
    geometry, colour = truth[0][:700].clone(), torch.zeros(700, 48)
    scene = write_scene(tmp_path, geometry, colour, poses, images, np.ones((SIZE, SIZE), bool))
    model, log = run(tmp_path, scene, iters=1500, max_splats=1200, refine_start=100, refine_stop=1000, refine_every=50, growth=1.1,
                     sh_ramp=300, half_until=300, prune_at=1300, support_steps=400, pose_start=10**6, camera_clearance=0,
                     lr_exposure=1e-3)
    losses = [float(line.split("loss=")[1].split()[0]) for line in log.splitlines() if line.startswith("progress")]
    assert losses[-1] < 0.65 * losses[0]
    assert "splats=1200 " in log and 0 < len(model["geometry"]) <= 1200
    gain = model["exposure"][:, [0, 4, 8]].mean(1)
    assert gain[3] < np.delete(gain, 3).min() - 0.05


@pytest.mark.parametrize("split,score", [(0, 0), (1, 0), (1, 1), (0, 2), (1, 2)])
def test_growth_keeps_the_picture(tmp_path, split, score):
    """Every way of splitting must leave the model usable: the loss right after growing stays close."""
    truth = splats(1500, 1)
    poses = [view_matrix(a) for a in (0.0, 1.5, 3.0, 4.5)]
    scene = write_scene(tmp_path, *truth, poses, render_images(*truth, poses), np.ones((SIZE, SIZE), bool))
    common = dict(max_splats=3000, noise=0, opacity_reg=0, scale_reg=0, camera_clearance=0, sh_ramp=1, split=split, error_score=score)
    grown, log = run(tmp_path, scene, iters=500, refine_start=0, refine_stop=200, refine_every=20, growth=1.05, **common)
    assert len(grown["geometry"]) > 1.4 * 1500
    assert float(log.split("loss=")[-1].split()[0]) < 0.03


def test_the_polish_can_slow_down_to_a_stop(tmp_path):
    geometry, colour = splats(1500, 0)
    poses = [view_matrix(0.0), view_matrix(3.0)]
    scene = write_scene(tmp_path, geometry, colour, poses, render_images(*splats(1500, 1), poses), np.ones((SIZE, SIZE), bool))
    common = dict(max_splats=1500, noise=0, sh_ramp=1, prune_at=10, support_steps=5, prune_views=0, prune_aniso=1e9, min_opacity=0)
    moved = {}
    for decay in (1.0, 1e-3):
        long, _ = run(tmp_path, scene, iters=60, polish_lr_decay=decay, **common)
        moved[decay] = np.abs(long["colour"][:, :3] - colour.numpy()[:, :3]).mean()
    assert 0 < moved[1e-3] < 0.6 * moved[1.0]


def test_reports_bad_input(tmp_path):
    (tmp_path / "bad.bin").write_bytes(b"nonsense")
    for extra, message in [([], "not a scene file"), (["--nope", "1"], "unknown setting"), (["--iters", "3x"], "invalid value")]:
        done = subprocess.run([str(EXE), "train", str(tmp_path / "bad.bin"), str(tmp_path / "o"), *extra], capture_output=True, text=True)
        assert done.returncode == 1 and message in done.stderr
