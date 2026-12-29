"""Notes and the floor plan of a scene, through the server."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app

NOTE = {"id": "a", "pos": [1.0, -2.0, 0.5], "text": "סדק בקיר"}


@pytest.fixture()
def client(tmp_path: Path):
    run = tmp_path / "cache" / "runs" / "scene"
    run.mkdir(parents=True)
    (run / "splat.ply").write_bytes(b"ply\n")
    (run / "path.json").write_text("{}", encoding="utf-8")
    settings = APISettings(
        repo_root=tmp_path, cache_dir=tmp_path / "cache", data_dir=tmp_path, uploads_dir=tmp_path / "cache" / "uploads",
        jobs_dir=tmp_path / "cache" / "jobs", runs_dir=tmp_path / "cache" / "runs",
    )
    with TestClient(create_app(settings)) as c:
        yield c


def test_notes_are_kept_beside_the_scene(client: TestClient, tmp_path: Path) -> None:
    url = "/api/viewer/run-scene/notes"
    assert client.get(url).json()["notes"] == []
    assert client.put(url, json={"notes": [NOTE]}).status_code == 200
    assert client.get(url).json()["notes"] == [NOTE]
    run = tmp_path / "cache" / "runs" / "scene"
    assert sorted(p.name for p in run.iterdir()) == ["notes.json", "path.json", "splat.ply"]


@pytest.mark.parametrize("bad", [{"text": "  "}, {"text": "x" * 501}, {"pos": [1.0, 2.0]}, {"id": ""}])
def test_bad_notes_are_refused_and_the_saved_ones_stay(client: TestClient, bad: dict) -> None:
    url = "/api/viewer/run-scene/notes"
    client.put(url, json={"notes": [NOTE]})
    assert client.put(url, json={"notes": [{**NOTE, **bad}]}).status_code == 422
    assert client.get(url).json()["notes"] == [NOTE]
    assert client.get("/api/viewer/none/notes").status_code == 404


def test_floor_plan_is_served_once_it_exists(client: TestClient, tmp_path: Path) -> None:
    url = "/api/viewer/run-scene/"
    assert client.get(url + "floor-plan").status_code == 404
    assert client.get(url + "bundle").json()["has_floor_plan"] is False
    (tmp_path / "cache" / "runs" / "scene" / "floor_plan.png").write_bytes(b"\x89PNG")
    assert client.get(url + "bundle").json()["has_floor_plan"] is True
    served = client.get(url + "floor-plan")
    assert (served.status_code, served.headers["content-type"], served.content) == (200, "image/png", b"\x89PNG")


def test_the_reflight_plan_is_served_when_it_was_built(client: TestClient, tmp_path: Path) -> None:
    url, run = "/api/viewer/run-scene/reflight", tmp_path / "cache" / "runs" / "scene"
    missing = client.get(url)
    assert missing.status_code == 404 and "d2m-train reflight" in missing.json()["detail"]
    assert client.get(f"{url}/map").status_code == 404
    place = {"pos": [1, 2, 3], "look_at": [1, 3, 3], "weak_cells": 8, "reason": "blurred", "advice": "closer", "distance_m": 1.0, "filmed_from_m": 2.4}
    (run / "reflight.json").write_text(json.dumps({"schema_version": "1.0", "weak_cells": 9, "places": [place]}), encoding="utf-8")
    assert client.get("/api/viewer/run-scene/bundle").json()["has_reflight"] is True
    assert client.get(url).json() == {"places": [{**place, "pos": [1.0, 2.0, 3.0], "look_at": [1.0, 3.0, 3.0]}], "has_map": False}
    (run / "reflight.png").write_bytes(b"png")
    assert client.get(url).json()["has_map"] is True
    assert client.get(f"{url}/map").content == b"png"


def test_the_video_can_be_read_in_parts(client: TestClient, tmp_path: Path) -> None:
    url = "/api/viewer/run-scene/video"
    missing = client.get(url)
    assert missing.status_code == 404 and "d2m-render video" in missing.json()["detail"]
    (tmp_path / "cache" / "runs" / "scene" / "flythrough.mp4").write_bytes(b"0123456789")
    assert client.get("/api/viewer/run-scene/bundle").json()["has_video"] is True
    part = client.get(url, headers={"Range": "bytes=2-4"})
    assert part.status_code == 206 and part.content == b"234" and part.headers["content-type"] == "video/mp4"
