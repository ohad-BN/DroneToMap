"""The camera path of the fly-through video."""
from __future__ import annotations

import numpy as np
import pytest

from d2m.foveated.video import MAX_SECONDS, camera_views, encoder_command


def _eyes(views: np.ndarray) -> np.ndarray:
    return -np.einsum("nji,nj->ni", views[:, :3, :3], views[:, :3, 3])


def test_even_speed_and_no_time_spent_hovering() -> None:
    out = np.linspace([0, 0, 1], [0, 10, 1], 20)
    views = camera_views(np.concatenate([out[:10], np.repeat(out[9:10], 200, axis=0), out[10:]]), fps=30)
    assert len(views) == pytest.approx(300, abs=5)  # 10 m at 1 m/s
    steps = np.linalg.norm(np.diff(_eyes(views)[30:-30], axis=0), axis=1)
    assert steps.max() < 1.1 / 30
    assert np.allclose(views[:, 2, :3], [0, 1, 0], atol=1e-3)  # looks along the flight


def test_a_turn_back_is_a_calm_pan() -> None:
    there = np.linspace([0, 0, 1], [0, 8, 1], 40)
    views = camera_views(np.concatenate([there, there[::-1] + [0.4, 0, 0]]), fps=30)
    look = views[:, 2, :3]
    turned = np.degrees(np.arccos(np.clip((look[1:] * look[:-1]).sum(1), -1, 1))) * 30
    assert look[30, 1] > 0.99 and look[-30, 1] < -0.99
    assert turned.max() < 120  # degrees per second


def test_long_flights_are_shown_faster_and_too_short_ones_refused() -> None:
    views = camera_views(np.linspace([0, 0, 1], [0, 500, 1], 600), fps=10)
    assert len(views) <= MAX_SECONDS * 10 + 1
    with pytest.raises(ValueError, match="too short"):
        camera_views(np.zeros((5, 3)), fps=30)


def test_the_encoder_makes_a_file_browsers_can_play(tmp_path) -> None:
    command = encoder_command("ffmpeg", tmp_path / "a.tmp", 1920, 1080, 30)
    assert "yuv420p" in command and "1920x1080" in command and command[command.index("-f") + 1] == "rawvideo" and command[-2] == "mp4"
