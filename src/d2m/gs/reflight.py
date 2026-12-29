"""Where to fly again: free places close to the parts of a scene that came out badly.

Weak surfaces come from the reliability map. Places to fly come from the collision grid: open space, connected to the
flown path, away from walls. The place that sees the most weak surface from close by is taken first, then the next one
for what is left. Only surfaces the model holds can be listed; a room that was never filmed is not in it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

REFLIGHT_FILE, REFLIGHT_MAP = "reflight.json", "reflight.png"
CELL_M = 0.4  # weak surface is counted in cubes of this size
WEAK_ERROR = 0.25  # structure error against the photos, see d2m.gs.reliability
FEW_VIEWS = 5
CLEARANCE_M = 0.5  # the drone's centre stays this far from walls
NEAR_M, FAR_M = 0.7, 2.5  # a surface is worth filming again from this range
REACH_M = 4.0  # how far from the flown path a place may lie
MAX_PLACES = 8
MIN_SIGHTINGS = 3
ROOM_SHARE = 0.6  # places in the filmed rooms had 0.64 or more; one behind a doorway 0.5
MIN_CELLS = 3  # fewer weak cubes than this are not worth a stop


def weak_cells(
    means: np.ndarray, area: np.ndarray, error: np.ndarray, views: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(centres [N, 3], barely filmed [N])`` of the cubes whose surface does not match the photos."""
    cell = np.floor(means / CELL_M).astype(np.int64)
    key, at = np.unique(cell, axis=0, return_inverse=True)
    at = at.reshape(-1)
    total = np.bincount(at, area, len(key))
    solid = total > 0.25 * CELL_M**2
    total = np.maximum(total, 1e-9)
    mean_error = np.bincount(at, area * error, len(key)) / total
    few = np.bincount(at, area * views, len(key)) / total < FEW_VIEWS
    centre = np.stack([np.bincount(at, area * means[:, i], len(key)) / total for i in range(3)], axis=1)
    weak = solid & (few | (mean_error > WEAK_ERROR))
    return centre[weak], few[weak]


def open_places(grid: np.ndarray, origin: np.ndarray, voxel_m: float, path: np.ndarray) -> np.ndarray:
    """Positions ``[N, 3]`` the drone can reach from its path without coming close to a wall."""
    from scipy import ndimage

    reach = int(np.ceil(REACH_M / voxel_m)) + 2
    flown = np.floor((path - origin) / voxel_m).astype(int)
    low = np.maximum(flown.min(0) - reach, 0)
    high = np.minimum(flown.max(0) + reach + 1, grid.shape)
    part = np.pad(grid[tuple(slice(a, b) for a, b in zip(low, high, strict=True))], 1, constant_values=True)
    clear = ndimage.distance_transform_edt(~part) * voxel_m > CLEARANCE_M
    labels, _ = ndimage.label(clear)
    inside = ((flown >= low) & (flown < high)).all(1)
    ids = np.unique(labels[tuple((flown[inside] - low + 1).T)])
    found = np.argwhere(np.isin(labels, ids[ids > 0]))
    step = max(1, round(CELL_M / voxel_m))
    found = found[(found % step == 0).all(1)]
    places = (found - 1 + low + 0.5) * voxel_m + origin
    from scipy.spatial import cKDTree

    return places[cKDTree(path).query(places)[0] <= REACH_M] if len(places) else places


def in_sight(
    grid: np.ndarray, origin: np.ndarray, voxel_m: float, start: np.ndarray, ends: np.ndarray, *, reach_m: float = FAR_M,
) -> np.ndarray:
    """Which of *ends*, at most *reach_m* away, can be seen from *start*. The last half metre may be solid."""
    away = ends - start
    distance = np.linalg.norm(away, axis=1)
    steps = np.linspace(0.0, 1.0, int(reach_m / (0.5 * voxel_m)) + 1)[:, None]
    along = steps * np.maximum(1.0 - 0.5 / np.maximum(distance, 1e-6), 0.0)
    at = np.floor((start + along[..., None] * away - origin) / voxel_m).astype(int)
    ok = ((at >= 0) & (at < grid.shape)).all(-1)
    at = np.where(ok[..., None], at, 0)
    return ~(grid[at[..., 0], at[..., 1], at[..., 2]] & ok).any(0)


def filmed_from(
    points: np.ndarray, reach_m: float, grid: np.ndarray, origin: np.ndarray, voxel_m: float, path: np.ndarray,
    *, min_share: float = 0.0,
) -> np.ndarray:
    """Distance from each point to the closest flown position that saw it; infinite if fewer than three did.

    *min_share* also asks that this part of the positions within reach saw it. Without it, a place behind a doorway or
    a hole in the wall would count as part of the room.
    """
    from scipy.spatial import cKDTree

    count, within = np.zeros(len(points), dtype=int), np.zeros(len(points), dtype=int)
    closest = np.full(len(points), np.inf)
    if len(points):
        tree = cKDTree(points)
        for position in path:
            near = np.array(tree.query_ball_point(position, reach_m), dtype=int)
            if len(near):
                within[near] += 1
                near = near[in_sight(grid, origin, voxel_m, position, points[near], reach_m=reach_m)]
                count[near] += 1
                closest[near] = np.minimum(closest[near], np.linalg.norm(points[near] - position, axis=1))
    return np.where((count >= min(MIN_SIGHTINGS, len(path))) & (count >= min_share * within), closest, np.inf)


def plan(
    cells: np.ndarray, few: np.ndarray, before: np.ndarray, places: np.ndarray, grid: np.ndarray, origin: np.ndarray, voxel_m: float,
) -> list[dict[str, Any]]:
    """Up to ``MAX_PLACES`` places, the most useful first. *before* is how close the old flight came to each cell.

    A cell counts in full when the new place halves that distance, and a tenth when it comes no closer: there only a
    slower flight can help.
    """
    from scipy.sparse import csr_array
    from scipy.spatial import cKDTree

    if len(cells) == 0 or len(places) == 0:
        return []
    seen, value = [], []
    tree = cKDTree(cells)
    for place in places:
        near = np.array(tree.query_ball_point(place, FAR_M), dtype=int)
        near = near[np.linalg.norm(cells[near] - place, axis=1) >= NEAR_M]
        near = near[in_sight(grid, origin, voxel_m, place, cells[near])]
        closer = before[near] / np.linalg.norm(cells[near] - place, axis=1) - 1.0
        seen.append(near)
        value.append(np.maximum(np.clip(closer, 0.0, 1.0), 0.1))
    # Each place sees few of the cells, so only those are stored: a long flight has far too many pairs.
    ends = np.cumsum([0, *map(len, seen)])
    worth = csr_array((np.concatenate(value), np.concatenate(seen), ends), shape=(len(places), len(cells)))
    left = np.ones(len(cells))
    found = []
    while len(found) < MAX_PLACES:
        at = int((worth @ left).argmax())
        covered = np.zeros(len(cells), dtype=bool)
        covered[seen[at]] = True
        covered &= left > 0
        if covered.sum() < MIN_CELLS:
            break
        distance = float(np.median(np.linalg.norm(cells[covered] - places[at], axis=1)))
        was = float(np.median(before[covered]))
        found.append({
            "pos": np.round(places[at], 2).tolist(),
            "look_at": np.round(cells[covered].mean(0), 2).tolist(),
            "weak_cells": int(covered.sum()),
            "reason": "barely_filmed" if few[covered].mean() > 0.5 else "blurred",
            "advice": "closer" if was > 1.3 * distance else "slower",
            "distance_m": round(distance, 1),
            "filmed_from_m": round(was, 1),
        })
        left[covered] = 0.0
    return found


def draw_map(run: Path, places: list[dict[str, Any]]) -> bool:
    """Number the places on the floor plan, to take along to the flight. False if the scene has no floor plan."""
    import cv2

    from d2m.gs.floor_plan import PLAN_IMAGE, PLAN_META

    if not (run / PLAN_IMAGE).is_file() or not (run / PLAN_META).is_file():
        return False
    meta = json.loads((run / PLAN_META).read_text(encoding="utf-8"))
    image = cv2.imdecode(np.frombuffer((run / PLAN_IMAGE).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    size = 0.3 / meta["metres_per_px"]

    def pixel(p: list[float]) -> tuple[int, int]:
        x, y = (p[0] - meta["origin"][0], meta["origin"][1] - p[1])
        return round(x / meta["metres_per_px"]), round(y / meta["metres_per_px"])

    for place in places:
        cv2.arrowedLine(image, pixel(place["pos"]), pixel(place["look_at"]), (40, 40, 220), max(2, round(size / 4)), cv2.LINE_AA)
    for number, place in enumerate(places, 1):
        x, y = pixel(place["pos"])
        cv2.circle(image, (x, y), max(8, round(size)), (40, 40, 220), -1, cv2.LINE_AA)
        (w, h), _ = cv2.getTextSize(str(number), cv2.FONT_HERSHEY_SIMPLEX, size / 16, 2)
        cv2.putText(image, str(number), (x - w // 2, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX, size / 16, (255, 255, 255), 2, cv2.LINE_AA)
    (run / REFLIGHT_MAP).write_bytes(cv2.imencode(".png", image)[1].tobytes())
    return True


def build(run_dir: Path | str) -> dict[str, Any]:
    """Write ``reflight.json`` next to the scene. Needs its reliability map and collision grid."""
    from d2m.collision.voxel_grid import decode_collision_grid
    from d2m.foveated.scene import GPUSceneBuffer
    from d2m.gs import reliability
    from d2m.gs.floor_plan import floor_height

    run = Path(run_dir)
    for name, command in ((reliability.RELIABILITY_FILE, "d2m-train reliability"), ("collision_meta.json", "d2m-collision build")):
        if not (run / name).is_file():
            raise FileNotFoundError(f"{name} is missing. Build it with: {command} <run folder>")
    scene = GPUSceneBuffer.from_ply(run / "splat.ply", device="cpu")
    measured = reliability.load(run, scene)
    if measured is None:
        raise ValueError("reliability.npz was made for another version of this model. Build it again.")
    meta = json.loads((run / "collision_meta.json").read_text(encoding="utf-8"))
    grid = decode_collision_grid((run / "collision_grid.bin").read_bytes(), meta)
    origin, voxel_m = np.array(meta["origin"]), float(meta["voxel_m"])
    path = np.array([f["pos"] for f in json.loads((run / "path.json").read_text(encoding="utf-8"))["frames"]])

    solid = (scene.opacities > 0.3).numpy()
    axes = np.sort(scene.scales.numpy()[solid], axis=1)
    cells, few = weak_cells(
        scene.means.numpy()[solid].astype(float), np.minimum(np.pi * axes[:, 1] * axes[:, 2], CELL_M**2),
        measured[0].numpy()[solid], measured[1].numpy()[solid],
    )
    world = (grid, origin, voxel_m)
    stops = open_places(*world, path)
    try:  # a shiny floor is partly transparent in the model, with a mirror image of the room under it
        floor = floor_height(scene.means, scene.opacities, torch.as_tensor(path, dtype=torch.float32))
        cells, few, stops = cells[cells[:, 2] > floor - 0.3], few[cells[:, 2] > floor - 0.3], stops[stops[:, 2] > floor + CLEARANCE_M]
    except ValueError:
        pass  # nothing below the drone to call a floor
    stops = stops[np.isfinite(filmed_from(stops, REACH_M + 0.1, *world, path, min_share=ROOM_SHARE))]
    before = filmed_from(cells, REACH_M + FAR_M, *world, path)
    known = np.isfinite(before)
    places = plan(cells[known], few[known], before[known], stops, *world)
    result = {"schema_version": "1.0", "weak_cells": int(known.sum()), "places": places}
    temporary = run / (REFLIGHT_FILE + ".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(temporary, run / REFLIGHT_FILE)
    draw_map(run, places)
    return result
