"""How far each splat of a finished scene can be trusted: does the model look like the photos where it was filmed?

The scene is drawn from every training photo's position and compared with the photo. Each splat gets the average
error of the pixels it draws, and the number of keyframes that show it. On hidden photos the measured error ranks
real errors with a Spearman correlation of about 0.75. The number of keyframes covers what the error cannot: a splat
seen from one place only can match its photo and still be wrong from the side.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

RELIABILITY_FILE = "reliability.npz"
MIN_VIEWS = 3
# Structure errors drawn as fully green and fully red: the best and the worst fifth of hidden indoor tiles.
GOOD_ERROR, BAD_ERROR = 0.05, 0.35
_GREEN, _YELLOW, _RED, _PURPLE = (0.10, 0.75, 0.35), (0.98, 0.85, 0.20), (0.90, 0.15, 0.12), (0.55, 0.35, 0.85)


def structure_error(image: torch.Tensor, photo: torch.Tensor, window: int = 11) -> torch.Tensor:
    """``1 - SSIM`` of every pixel, on brightness. Both images are ``[H, W, 3]`` in 0..1."""
    def mean(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x[None, None], window, 1, window // 2, count_include_pad=False)[0, 0]

    a, b = image.mean(dim=-1), photo.mean(dim=-1)
    ma, mb = mean(a), mean(b)
    va, vb, cov = mean(a * a) - ma * ma, mean(b * b) - mb * mb, mean(a * b) - ma * mb
    ssim = (2 * ma * mb + 1e-4) * (2 * cov + 9e-4) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4))
    return (1.0 - ssim).clamp(0.0, 1.0)


def measure(scene: Any, dataset: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """``(error, views)`` of every splat of *scene*, over the training photos of *dataset*."""
    import gsplat

    from d2m.gs.eval import _fit_channel_affine

    n, dev = len(scene.means), scene.means.device
    error, weight = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    views = torch.zeros(n, dtype=torch.int32, device=dev)
    crops: dict[int, list[int]] = {}
    for kf, crop in dataset.train_views:
        crops.setdefault(int(kf), []).append(int(crop))
    geometry = dict(means=scene.means, quats=scene.quats, scales=scene.scales, opacities=scene.opacities)
    order = sorted(crops)
    with ThreadPoolExecutor(max_workers=1) as reader:  # the next photo is read while this one is measured
        coming = reader.submit(dataset._render_keyframe_crops, order[0]) if order else None
        for at, kf in enumerate(order):
            photos = dict(coming.result())
            if at + 1 < len(order):
                coming = reader.submit(dataset._render_keyframe_crops, order[at + 1])
            seen = torch.zeros(n, device=dev)
            for crop in crops[kf]:
                dataset._cache[(kf, crop)] = photos[crop]
                sample = dataset.get_view(kf, crop, device=dev)
                h, w = sample.rgb.shape[:2]
                camera = dict(viewmats=sample.viewmat.reshape(1, 4, 4), Ks=sample.K.reshape(1, 3, 3), width=w, height=h,
                              near_plane=0.1, packed=True, rasterize_mode="antialiased")
                with torch.no_grad():
                    image = gsplat.rasterization(**geometry, colors=scene.sh_full, sh_degree=scene.sh_degree, **camera)[0][0]
                    image = _fit_channel_affine(image.clamp(0, 1), sample.rgb, sample.mask)
                    wrong = structure_error(image, sample.rgb)
                    valid = torch.ones_like(wrong) if sample.mask is None else sample.mask.reshape(h, w).float()
                    target = torch.stack([wrong * valid, valid, torch.zeros_like(valid)], dim=-1)
                # The gradient of a drawn image with respect to a splat's colour is how much of each pixel is that splat.
                share = torch.zeros((n, 3), device=dev, requires_grad=True)
                (gsplat.rasterization(**geometry, colors=share, sh_degree=None, **camera)[0][0] * target).sum().backward()
                error += share.grad[:, 0]
                seen += share.grad[:, 1]
            dataset._cache.clear()
            weight += seen
            views += seen > 1.0  # at least one whole pixel
    return error / weight.clamp_min(1e-3), views


def colours(error: torch.Tensor, views: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
    """Green to red by error, purple where fewer than ``MIN_VIEWS`` keyframes; the scene's shading stays visible."""
    palette = torch.tensor([_GREEN, _YELLOW, _RED, _PURPLE], device=error.device)
    t = ((error - GOOD_ERROR) / (BAD_ERROR - GOOD_ERROR)).clamp(0.0, 1.0)[:, None] * 2.0
    colour = torch.where(t < 1.0, palette[0].lerp(palette[1], t.clamp(max=1.0)), palette[1].lerp(palette[2], (t - 1.0).clamp(min=0.0)))
    colour = torch.where((views < MIN_VIEWS)[:, None], palette[3], colour)
    return colour * (0.35 + 0.65 * rgb.clamp(0.0, 1.0).mean(dim=-1, keepdim=True))


def load(run_dir: Path | str, scene: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The saved ``(error, views)`` in the order of *scene*; None if absent or made for another version of it."""
    path = Path(run_dir) / RELIABILITY_FILE
    if not path.is_file():
        return None
    with np.load(path) as data:
        error, views = data["error"], data["views"]
    if len(error) != len(scene.means):
        return None
    order, dev = scene.order, scene.means.device
    return torch.from_numpy(error).to(dev)[order].float() / 255.0, torch.from_numpy(views).to(dev)[order].int()


def open_dataset(run_dir: Path | str, poses: Path | str | None = None, drone_mask: Path | str | None = None) -> Any:
    """The photos a run was trained on. Poses default to the ``poses`` folder named like the extracted one."""
    from d2m.gs.pose_refine import apply_saved_pose_state
    from d2m.gs.single_lens_crops import StreamingSingleLensCropDataset

    run = Path(run_dir)
    summary = json.loads((run / "train_summary.json").read_text(encoding="utf-8"))
    if summary.get("camera_mode") != "single_lens":
        raise ValueError("The reliability map needs a model trained with --camera-mode single_lens.")
    manifest = Path(json.loads((run / "frames_index.json").read_text(encoding="utf-8"))["source_manifest"])
    if poses is None:
        poses = manifest.parents[2] / "poses" / manifest.parent.name / "poses.json"
    if not Path(poses).is_file():
        raise FileNotFoundError(f"No poses at {poses}. Pass --poses.")
    mask = Path(drone_mask) if drone_mask is not None else Path(poses).parent / "drone_mask.npz"
    dataset = StreamingSingleLensCropDataset(
        manifest, None, poses, work_res=int(summary["work_res"]), drone_mask_path=mask if mask.is_file() else None,
    )
    if summary.get("engine") == "native":
        dataset.use_half_pixel_centres()
    apply_saved_pose_state(dataset, run)
    return dataset


def build(run_dir: Path | str, dataset: Any, *, device: str = "cuda:0") -> dict[str, float]:
    """Write ``reliability.npz`` next to the scene and return a summary."""
    from d2m.foveated.scene import GPUSceneBuffer

    run = Path(run_dir)
    scene = GPUSceneBuffer.from_ply(run / "splat.ply", device=device)
    error, views = measure(scene, dataset)
    in_file_order = torch.empty_like(scene.order)
    in_file_order[scene.order] = torch.arange(len(scene.order), device=scene.order.device)
    np.savez_compressed(
        run / RELIABILITY_FILE,
        error=(error * 255).round().clamp(0, 255).to(torch.uint8)[in_file_order].cpu().numpy(),
        views=views.clamp(max=255).to(torch.uint8)[in_file_order].cpu().numpy(),
    )
    enough = views >= MIN_VIEWS
    return {
        "median_error": round(float(error[enough].median()), 4) if bool(enough.any()) else 1.0,
        "barely_filmed_pct": round(100.0 * float((~enough).float().mean()), 2),
    }
