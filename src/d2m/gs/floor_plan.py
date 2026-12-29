"""A plan of an indoor scene: the model seen straight from above, with everything over a cut height taken away.

Only what the drone could see from its path is drawn. The depth of the model is rendered around the path, and the
surfaces it hits give the area of the plan; surfaces hit at head height are walls and tall furniture.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PLAN_IMAGE, PLAN_META = "floor_plan.png", "floor_plan.json"
CUT_M = 1.9  # above the floor: under door frames, over furniture
WALL_BAND_M = (1.3, 1.9)
MIRROR_M = 5.0  # a shiny floor is reconstructed partly as a mirror image, this far below its real level
# Edges and fog have no single depth. A wall must be sharp; to know that the way there is open, less will do.
WALL_SPREAD_M, OPEN_SPREAD_M = 0.1, 0.4
REACH_M = 7.0  # surfaces farther from the drone are too uncertain to draw
MAX_SIDE_PX = 4096
_FACE_PX = 256
# Rows are the camera's x, y and z axes in the world: four sides and down.
_FACES = [
    [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
    [[0, 1, 0], [0, 0, -1], [-1, 0, 0]],
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
    [[-1, 0, 0], [0, 0, -1], [0, -1, 0]],
    [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
]


def floor_height(means: torch.Tensor, opacities: torch.Tensor, path: torch.Tensor) -> float:
    """Height of the floor: the level under the flight path that holds the most solid splats."""
    levels = []
    for part in means[opacities > 0.5].split(100_000):  # all at once would not fit for a long flight
        distance, at = torch.cdist(part[:, :2], path[:, :2]).min(dim=1)
        levels.append(part[(distance < 1.0) & (part[:, 2] < path[at, 2] - 0.2), 2])
    z = torch.cat(levels)
    if len(z) < 100:
        raise ValueError("No floor was found under the flight path.")
    low, high = float(path[:, 2].min()) - 5.0, float(path[:, 2].max())
    bins = max(1, int((high - low) / 0.05))
    return low + (int(torch.histc(z, bins=bins, min=low, max=high).argmax()) + 0.5) * (high - low) / bins


@torch.no_grad()
def _seen_surfaces(scene: Any, path: torch.Tensor) -> Iterator[torch.Tensor]:
    """Surfaces around one position of the path after the other: world points and their depth spread, ``[N, 4]``."""
    import gsplat

    dev, half = scene.means.device, _FACE_PX / 2
    K = torch.tensor([[half, 0.0, half], [0.0, half, half], [0.0, 0.0, 1.0]], device=dev)
    grid = (torch.arange(_FACE_PX, device=dev) + 0.5 - half) / half
    v, u = torch.meshgrid(grid, grid, indexing="ij")
    rays = torch.stack([u, v, torch.ones_like(u)], dim=-1)
    faces = torch.tensor(_FACES, dtype=torch.float32, device=dev)
    for position in path:
        view = torch.eye(4, device=dev).repeat(len(faces), 1, 1)
        view[:, :3, :3], view[:, :3, 3] = faces, -faces @ position
        points = []
        for i, face in enumerate(faces):
            z = (scene.means - position) @ face[2]
            drawn, alpha, _ = gsplat.rasterization(
                means=scene.means, quats=scene.quats, scales=scene.scales, opacities=scene.opacities,
                colors=torch.stack([z, z * z, torch.ones_like(z)], dim=-1), viewmats=view[i : i + 1], Ks=K[None], width=_FACE_PX,
                height=_FACE_PX, sh_degree=None, near_plane=0.1, packed=True,
            )
            depth, squared = (drawn[0, :, :, :2] / alpha[0].clamp_min(1e-3)).unbind(-1)
            local = rays * depth[..., None]
            spread = (squared - depth * depth).clamp_min(0).sqrt()
            ok = (alpha[0, :, :, 0] > 0.8) & (spread < OPEN_SPREAD_M) & (local.norm(dim=-1) < REACH_M)
            points.append(torch.cat([local[ok] @ face + position, spread[ok][:, None]], dim=1))
        yield torch.cat(points)


def draw(scene: Any, path: np.ndarray, *, metres_per_px: float = 0.02) -> tuple[np.ndarray, dict[str, Any]]:
    """``(rgb image, metadata)``. North (+y) is up. ``origin`` is the world x, y of the image's top left corner."""
    import gsplat

    dev = scene.means.device
    track = torch.as_tensor(np.asarray(path), dtype=torch.float32, device=dev)
    floor = floor_height(scene.means, scene.opacities, track)
    steps = torch.cat([torch.zeros(1, device=dev), (track[1:] - track[:-1]).norm(dim=1).cumsum(0)])
    every_half_metre = torch.arange(0.0, float(steps[-1]) + 0.5, 0.5, device=dev)
    stops = track[torch.searchsorted(steps, every_half_metre).clamp(max=len(track) - 1).unique()]

    corner_low, corner_high = track[:, :2].amin(0) - REACH_M, track[:, :2].amax(0) + REACH_M
    metres_per_px = max(metres_per_px, float((corner_high - corner_low).max()) / MAX_SIDE_PX)
    cell = max(0.05, metres_per_px)
    size = ((corner_high - corner_low) / cell).ceil().int().tolist()

    def cells(points: torch.Tensor) -> torch.Tensor:
        """1 in each cell that has a point."""
        at = ((points[:, :2] - corner_low) / cell).long()
        hit = torch.zeros(size[1], size[0], device=dev)
        hit[at[:, 1].clamp(0, size[1] - 1), at[:, 0].clamp(0, size[0] - 1)] = 1.0
        return hit

    # Whatever lies between the drone and a surface it saw is open space, also where a shiny floor has no clear depth.
    along = torch.linspace(0.0, 1.0, int(REACH_M / cell) + 1, device=dev)[:, None, None]
    crossed, band = torch.zeros(size[1], size[0], device=dev), torch.zeros(size[1], size[0], device=dev)
    for stop, p in zip(stops, _seen_surfaces(scene, stops), strict=True):
        crossed += cells((stop + (p[:: max(1, len(p) // 6000), :3] - stop) * along).reshape(-1, 3))
        band += cells(p[(p[:, 3] < WALL_SPREAD_M) & (p[:, 2] > floor + WALL_BAND_M[0]) & (p[:, 2] < floor + WALL_BAND_M[1])])

    # Seen from at least three stops. The first row of the image is the north edge.
    walls = (band.flip(0) >= 3).float()[None, None]
    area = torch.maximum((crossed.flip(0) >= 3).float()[None, None], walls)
    area = F.max_pool2d(area, 7, 1, 3)
    area = 1.0 - F.max_pool2d(1.0 - area, 7, 1, 3)  # closes gaps up to about 30 cm

    rows, columns = (area[0, 0] > 0).nonzero(as_tuple=True)
    if len(rows) == 0:
        raise ValueError("Nothing around the flight path was solid enough to draw.")
    top, left = max(0, int(rows.min()) - 6), max(0, int(columns.min()) - 6)
    bottom, right = int(rows.max()) + 7, int(columns.max()) + 7
    area, walls = area[..., top:bottom, left:right], walls[..., top:bottom, left:right]
    west, north = float(corner_low[0]) + left * cell, float(corner_low[1]) + (size[1] - top) * cell
    width, height = (round(n * cell / metres_per_px) for n in (area.shape[3], area.shape[2]))

    keep = (scene.means[:, 2] < floor + CUT_M) & (scene.means[:, 2] > floor - MIRROR_M)
    view = torch.tensor([[1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, -1.0, floor + 50.0], [0, 0, 0, 1.0]], device=dev)
    K = torch.tensor([[1 / metres_per_px, 0, -west / metres_per_px], [0, 1 / metres_per_px, north / metres_per_px], [0, 0, 1.0]], device=dev)
    with torch.no_grad():
        drawn, alpha, _ = gsplat.rasterization(
            means=scene.means[keep], quats=scene.quats[keep], scales=scene.scales[keep], opacities=scene.opacities[keep],
            colors=scene.sh0[keep], viewmats=view[None], Ks=K[None], width=width, height=height, sh_degree=0,
            camera_model="ortho", packed=True,
        )
    fit = dict(size=(height, width), mode="bilinear", align_corners=False)
    inside = F.interpolate(area, **fit)[0, 0, :, :, None]
    wall = (F.interpolate(walls, **fit)[0, 0, :, :, None] > 0.5).float() * inside
    image = (drawn[0].clamp(0, 1) + (1 - alpha[0])).clamp(0, 1)
    image = image * (1 - 0.75 * wall) * inside + (1 - inside)
    meta = {
        "origin": [round(west, 3), round(north, 3)], "metres_per_px": metres_per_px, "width": width, "height": height,
        "floor_z": round(floor, 3), "cut_z": round(floor + CUT_M, 3), "area_m2": round(float(area.sum()) * cell * cell, 1),
    }
    return (image * 255).round().to(torch.uint8).cpu().numpy(), meta


def annotate(image: np.ndarray, meta: dict[str, Any], path: np.ndarray) -> np.ndarray:
    """Add the flown path and a scale bar."""
    out, scale = image.copy(), meta["metres_per_px"]
    pixels = (np.asarray(path)[:, :2] - meta["origin"]) / scale * [1, -1]
    cv2.polylines(out, [np.round(pixels).astype(np.int32)], False, (242, 150, 0), max(2, round(0.05 / scale)), cv2.LINE_AA)
    metres = 10 ** math.floor(math.log10(max(meta["width"] * scale / 3, 1.0)))
    metres = next(m for m in (5 * metres, 2 * metres, metres) if m <= max(meta["width"] * scale / 2, 1.0))
    margin = cv2.copyMakeBorder(out, 0, 70, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    y, end = out.shape[0] + 25, 20 + round(metres / scale)
    cv2.line(margin, (20, y), (end, y), (20, 20, 20), 4)
    cv2.putText(margin, f"{metres} m", (20, y + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    return margin


def build(run_dir: Path | str, *, device: str = "cuda:0") -> dict[str, Any]:
    """Write ``floor_plan.png`` and ``floor_plan.json`` next to the scene and return the metadata."""
    from d2m.foveated.scene import GPUSceneBuffer

    run = Path(run_dir)
    path = np.array([f["pos"] for f in json.loads((run / "path.json").read_text(encoding="utf-8"))["frames"]], dtype=np.float32)
    image, meta = draw(GPUSceneBuffer.from_ply(run / "splat.ply", device=device), path)
    ok, png = cv2.imencode(".png", cv2.cvtColor(annotate(image, meta, path), cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("The plan could not be encoded.")
    (run / PLAN_IMAGE).write_bytes(png.tobytes())
    (run / PLAN_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
