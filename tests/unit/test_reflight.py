"""Where to fly again, in a room whose weak wall is known."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from d2m.gs import reflight

VOXEL = 0.2
ORIGIN = np.zeros(3)


@pytest.fixture()
def room() -> np.ndarray:
    """10 x 6 x 3 m of air with solid walls."""
    grid = np.ones((52, 32, 17), dtype=bool)
    grid[1:-1, 1:-1, 1:-1] = False
    return grid


PATH = np.stack([np.linspace(1.5, 8.5, 30), np.full(30, 1.2), np.full(30, 1.6)], axis=1)  # along the south wall


def _north_wall() -> np.ndarray:
    x, z = np.meshgrid(np.arange(4.0, 6.1, 0.4), np.arange(1.0, 2.3, 0.4))
    return np.stack([x.ravel(), np.full(x.size, 6.15), z.ravel()], axis=1)


def _plan(cells: np.ndarray, grid: np.ndarray, path: np.ndarray = PATH) -> list[dict]:
    world = (grid, ORIGIN, VOXEL)
    before = reflight.filmed_from(cells, 6.5, *world, path)
    known = np.isfinite(before)
    stops = reflight.open_places(*world, path)
    stops = stops[np.isfinite(reflight.filmed_from(stops, 4.1, *world, path))]
    return reflight.plan(cells[known], np.zeros(known.sum(), bool), before[known], stops, *world)


def test_a_weak_far_wall_is_visited_from_closer(room: np.ndarray) -> None:
    first = _plan(_north_wall(), room)[0]
    assert first["advice"] == "closer" and first["distance_m"] < first["filmed_from_m"] / 1.3
    assert first["look_at"][1] > first["pos"][1]
    x, y, z = first["pos"]
    assert 0.7 < x < 9.7 and 0.7 < y < 5.7 and 0.7 < z < 2.7  # half a metre from every wall


def test_a_weak_wall_beside_the_path_asks_for_a_slower_flight(room: np.ndarray) -> None:
    near = np.stack([np.linspace(3, 5, 8), np.full(8, 0.15), np.full(8, 1.6)], axis=1)
    assert {p["advice"] for p in _plan(near, room)} == {"slower"}


def test_what_is_behind_a_wall_is_left_out(room: np.ndarray) -> None:
    room[:, 16:18, :] = True
    assert _plan(_north_wall(), room) == []


def test_a_place_seen_only_through_a_doorway_is_not_part_of_the_room(room: np.ndarray) -> None:
    room[:, 16:18, :] = True
    room[24:28, 16:18, 1:12] = False
    behind = np.array([[5.1, 4.5, 1.6]])
    world = (room, ORIGIN, VOXEL)
    assert np.isfinite(reflight.filmed_from(behind, 4.1, *world, PATH))
    assert np.isinf(reflight.filmed_from(behind, 4.1, *world, PATH, min_share=reflight.ROOM_SHARE))


def test_only_cubes_that_differ_from_the_photos_are_weak() -> None:
    means = np.concatenate([np.full((50, 3), 0.2), np.full((50, 3), 1.0), np.full((50, 3), 1.8)])
    area = np.full(150, 0.01)
    error = np.repeat([0.05, 0.5, 0.05], 50)
    views = np.repeat([40, 40, 2], 50)
    centres, few = reflight.weak_cells(means, area, error, views)
    assert np.allclose(centres[:, 0], [1.0, 1.8]) and few.tolist() == [False, True]


def test_the_map_is_drawn_only_on_an_existing_floor_plan(tmp_path: Path) -> None:
    import cv2

    places = [{"pos": [1.0, 3.0, 1.0], "look_at": [2.0, 3.0, 1.0]}]
    assert reflight.draw_map(tmp_path, places) is False
    cv2.imwrite(str(tmp_path / "floor_plan.png"), np.full((200, 200, 3), 255, np.uint8))
    (tmp_path / "floor_plan.json").write_text(json.dumps({"origin": [0.0, 4.0], "metres_per_px": 0.02}), encoding="utf-8")
    assert reflight.draw_map(tmp_path, places) is True
    drawn = cv2.imread(str(tmp_path / "reflight.png"))
    assert drawn[50, 38].tolist() == [40, 40, 220] and drawn[150, 150].tolist() == [255, 255, 255]


def test_missing_inputs_name_the_command_that_makes_them(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="d2m-train reliability"):
        reflight.build(tmp_path)
