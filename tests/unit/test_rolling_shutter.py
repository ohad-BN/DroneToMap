"""Rolling-shutter correction of keypoints and training crops."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import torch

from d2m.pose.rig import project_kb, so3_exp
from d2m.pose.rolling_shutter import body_rates, source_offsets, to_mid_frame

INTR = {"f": 277.0, "cx": 511.0, "cy": 512.0, "k1": 0.05, "k2": 0.01, "k3": -0.01, "k4": 0.0}
RATE = np.radians([20.0, -35.0, 60.0])
READOUT = 0.0155


def _rays(n: int = 400) -> np.ndarray:
    rng = np.random.default_rng(3)
    theta, phi = np.radians(rng.uniform(2, 88, n)), rng.uniform(0, 2 * np.pi, n)
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], 1)


def _seen(rays: np.ndarray) -> np.ndarray:
    """Pixels where a turning camera records *rays*, found by scanning over readout times."""
    taus = np.linspace(-0.5, 0.5, 2001) * READOUT
    turned = np.einsum("tij,nj->tni", so3_exp(torch.tensor(-taus[:, None] * RATE)).numpy(), rays)
    uv = project_kb(torch.from_numpy(turned), *INTR.values())[0].numpy()
    row_time = (uv[..., 1] - 511.5) / 1024 * READOUT
    best = np.abs(row_time - taus[:, None]).argmin(0)
    return uv[best, np.arange(len(rays))]


def test_keypoints_move_to_where_a_global_shutter_sees_them() -> None:
    rays = _rays()
    still = project_kb(torch.from_numpy(rays), *INTR.values())[0].numpy()
    seen = _seen(rays)
    assert np.abs(seen - still).max() > 2.0
    np.testing.assert_allclose(to_mid_frame(seen, RATE, INTR, 1024, READOUT), still, atol=0.01)


def test_crop_offsets_point_at_the_recorded_pixel() -> None:
    rays = _rays()
    still = project_kb(torch.from_numpy(rays), *INTR.values())[0].numpy()
    offsets = source_offsets(rays, RATE, tuple(INTR.values()), 1024, READOUT)
    np.testing.assert_allclose(still + offsets, _seen(rays), atol=0.01)


def test_body_rates_come_from_neighbouring_attitudes(tmp_path: Path) -> None:
    rate, path = 0.8, tmp_path / "telemetry.csv"
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "t_s", "att_w", "att_x", "att_y", "att_z"])
        for i in range(10):
            t = i / 30
            out.writerow([i + 1, t, math.cos(rate * t / 2), 0.0, 0.0, math.sin(rate * t / 2)])
    rates = body_rates(path, [1, 5, 10])
    assert rates is not None
    np.testing.assert_allclose(rates, np.tile([0.0, 0.0, rate], (3, 1)), atol=1e-6)
    assert body_rates(path, [99]) is None
    assert body_rates(tmp_path / "none.csv", [1]) is None


