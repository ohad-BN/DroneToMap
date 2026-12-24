"""Math & geometric invariant tests for rays & (0,0)->(1,0) warping (Layer 2, M2)."""
from __future__ import annotations

import numpy as np
import pytest

from d2m.depth.rays import (
    build_fisheye_rays,
    dirs_to_equirect_uv,
    equirect_uv_to_dirs,
    project_fisheye,
    unproject_fisheye,
)
from d2m.depth.warp import warp_frame


@pytest.mark.math
def test_fisheye_rays_unit_norm_and_roundtrip() -> None:
    h, w = 128, 128
    rays, circle = build_fisheye_rays(w, h, fov_deg=190.0)
    norms = np.linalg.norm(rays, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    # Corner pixel must be outside circular FOV
    assert bool(circle[0, 0]) is False
    assert bool(circle[h // 2, w // 2]) is True

    depth = np.full((h, w), 4.0, dtype=np.float32)
    pts, valid = unproject_fisheye(depth, fov_deg=190.0)
    uv, rad, pvalid = project_fisheye(pts[valid], w, h, fov_deg=190.0)
    assert np.all(pvalid)
    assert np.allclose(rad, 4.0, atol=1e-4)

    yy, xx = np.nonzero(valid)
    expected_uv = np.stack([xx, yy], axis=-1).astype(np.float32)
    max_px_err = float(np.max(np.linalg.norm(uv - expected_uv, axis=-1)))
    assert max_px_err < 1e-3


@pytest.mark.math
def test_equirect_direction_roundtrip() -> None:
    w, h = 64, 32
    dirs = equirect_uv_to_dirs(w, h)
    uv = dirs_to_equirect_uv(dirs, w, h)
    expected_u, expected_v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    assert np.allclose(uv[..., 0], expected_u, atol=1e-3)
    assert np.allclose(uv[..., 1], expected_v, atol=1e-3)


@pytest.mark.math
def test_identity_warp_returns_exact_image_and_depth() -> None:
    h, w = 96, 96
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    depth = np.full((h, w), 5.0, dtype=np.float32)
    res = warp_frame(rgb, depth, np.eye(3), np.zeros(3), fov_deg=190.0, depth_dst=depth)
    vm = res["valid_mask"]
    assert np.allclose(res["warped_depth"][vm], 5.0, atol=1e-4)
    assert np.array_equal(res["warped_rgb"][vm], rgb[vm])
    assert res["stats"]["consistency_pct"] == pytest.approx(100.0, abs=0.1)


@pytest.mark.math
def test_synthetic_parallax_0_0_to_1_0_near_shifts_faster_than_far() -> None:
    # Center pixel looking straight along +z: near plane (2 m) vs far plane (10 m).
    # Translating camera by +1 m in x means scene shifts by T = (-1, 0, 0) in camera coords.
    pts = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 10.0]], dtype=np.float32)
    uv0, _, v0 = project_fisheye(pts, 256, 256, fov_deg=180.0)
    uv1, _, v1 = project_fisheye(pts + np.array([-1.0, 0.0, 0.0], dtype=np.float32), 256, 256, fov_deg=180.0)
    assert np.all(v0) and np.all(v1)
    shift_near = abs(float(uv1[0, 0] - uv0[0, 0]))
    shift_far = abs(float(uv1[1, 0] - uv0[1, 0]))
    assert shift_near > 3.5 * shift_far
