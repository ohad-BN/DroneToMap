"""Remove the haze of a finished scene: faint splats that hang in the air in front of what the photos show.

A few thousand splats out of millions are nearly transparent and float between the camera and the surface. From the
flight path they are almost invisible; from the side they add up to a veil. Each splat is judged from many training
positions: how much of what it draws lies well in front of the surface of that pixel.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

FOG_FILE = "fog.ply"
MAX_FRONT_SHARE = 0.7
MAX_VIEWS = 300
SHRINK = 4  # haze is smooth, so a quarter of the training resolution is enough
# Edges of the distance layers in metres. "Well in front" is at least one whole layer between splat and surface.
LAYER_EDGES = (0.3, 0.5, 0.75, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 12.0)


def in_front(layers: torch.Tensor) -> torch.Tensor:
    """Which distance layers of each pixel ``[..., layers]`` lie well in front of the one that holds half its light."""
    passed = layers.cumsum(-1)
    surface = (passed < 0.5 * passed[..., -1:]).sum(-1, keepdim=True)
    return torch.arange(layers.shape[-1], device=layers.device) <= surface - 2


def find_fog(scene: Any, dataset: Any, *, max_views: int = MAX_VIEWS) -> torch.Tensor:
    """A mask of the splats of *scene* that mostly draw haze, judged from the training positions of *dataset*."""
    import gsplat

    n, dev = len(scene.means), scene.means.device
    h, w = dataset.height // SHRINK, dataset.width // SHRINK
    k = torch.as_tensor(dataset.K, dtype=torch.float32, device=dev).clone()
    k[:2] /= SHRINK
    masks = [
        torch.nn.functional.interpolate(torch.as_tensor(m, dtype=torch.float32, device=dev)[None, None], (h, w))[0, 0]
        for m in dataset.crop_masks
    ]
    edges = torch.tensor(LAYER_EDGES, device=dev)
    front, total = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    views = list(dataset.train_views)
    picked = np.unique(np.linspace(0, len(views) - 1, min(max_views, len(views))).round().astype(int)) if views else []
    for kf, crop in (views[i] for i in picked):
        w2c = torch.as_tensor(dataset.crop_w2c(kf, crop), dtype=torch.float32, device=dev)
        layer = torch.bucketize(scene.means @ w2c[2, :3] + w2c[2, 3], edges)
        colour = torch.nn.functional.one_hot(layer, len(LAYER_EDGES) + 1).float().requires_grad_(True)
        drawn = gsplat.rasterization(
            means=scene.means, quats=scene.quats, scales=scene.scales, opacities=scene.opacities, colors=colour,
            sh_degree=None, viewmats=w2c[None], Ks=k[None], width=w, height=h, near_plane=0.1, packed=True,
            rasterize_mode="antialiased",
        )[0][0]
        valid = masks[crop][..., None]
        # The gradient with respect to a splat's colour is how much of the picture is that splat.
        for target, into in ((in_front(drawn.detach()) * valid, front), (valid, total)):
            grad, = torch.autograd.grad((drawn * target).sum(), colour, retain_graph=into is front)
            into += grad.gather(1, layer[:, None])[:, 0]
    return (total > 1.0) & (front > MAX_FRONT_SHARE * total)


def _replace(path: Path, *parts: bytes) -> None:
    """Write next to *path* first, so that a crash never leaves half a model."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as fh:
        for part in parts:
            fh.write(part)
    os.replace(temporary, path)


def remove_rows(run_dir: Path | str, fog: np.ndarray) -> None:
    """Take the rows marked in *fog* out of ``splat.ply`` into ``fog.ply``, and out of the files made from it."""
    run = Path(run_dir)
    raw = (run / "splat.ply").read_bytes()
    start = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:start]
    if len(fog) == 0 or (len(raw) - start) % len(fog):
        raise ValueError(f"splat.ply does not hold {len(fog)} splats.")
    rows = np.frombuffer(raw, dtype=np.uint8, offset=start).reshape(len(fog), -1)

    def write(name: str, keep: np.ndarray) -> None:
        count = f"element vertex {int(keep.sum())}\n".encode()
        _replace(run / name, header.replace(f"element vertex {len(fog)}\n".encode(), count), rows[keep].tobytes())

    splat, reliability = run / "scene.splat", run / "reliability.npz"
    if splat.is_file():  # sorted differently, so the same splats are found by position
        web = np.fromfile(splat, dtype=np.uint8).reshape(-1, 32)
        position = np.dtype((np.void, 12))
        gone = np.isin(web[:, :12].copy().view(position)[:, 0], rows[fog, :12].copy().view(position)[:, 0])
        _replace(splat, web[~gone].tobytes())
    if reliability.is_file():
        with np.load(reliability) as data:
            kept = {name: data[name][~fog] for name in ("error", "views")} if len(data["error"]) == len(fog) else None
        if kept is not None:
            np.savez_compressed(reliability, **kept)
    write(FOG_FILE, fog)
    write("splat.ply", ~fog)


def clean(run_dir: Path | str, dataset: Any, *, device: str = "cuda:0") -> dict[str, float]:
    """Remove the haze of a finished run. What was removed stays in ``fog.ply``."""
    from d2m.foveated.scene import GPUSceneBuffer

    run = Path(run_dir)
    if (run / FOG_FILE).exists():
        raise ValueError(f"{run.name} was already cleaned ({FOG_FILE} exists).")
    scene = GPUSceneBuffer.from_ply(run / "splat.ply", device=device)
    fog = torch.zeros(len(scene.order), dtype=torch.bool, device=scene.order.device)
    fog[scene.order] = find_fog(scene, dataset)
    remove_rows(run, fog.cpu().numpy())
    return {"splats": len(fog), "removed": int(fog.sum())}
