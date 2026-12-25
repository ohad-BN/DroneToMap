"""L2 math tests for eccentricity, smoothstep mask, TrajectoryPlayer & GPUSceneBuffer (M6.P1)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from d2m.foveated.camera import (
    TrajectoryPlayer,
    build_foveal_blend_mask,
    compute_eccentricity_rad,
    slerp_wxyz,
)
from d2m.foveated.scene import GPUSceneBuffer
from d2m.gs.export import export_ply, export_splat
from d2m.gs.init_points import GaussianModel, rgb_to_sh0


def test_compute_eccentricity_rad_exact_and_antipode_safe() -> None:
    a = torch.tensor(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    b = torch.tensor(
        [
            [0.0, 0.0, 1.0],   # 0 deg
            [1.0, 0.0, 1.0],   # 45 deg
            [1.0, 0.0, 0.0],   # 90 deg
            [0.0, 0.0, -1.0],  # 180 deg antipode
        ],
        dtype=torch.float32,
    )
    ang = compute_eccentricity_rad(a, b)
    assert bool(torch.isfinite(ang).all().item())
    np.testing.assert_allclose(
        np.degrees(ang.numpy()),
        [0.0, 45.0, 90.0, 180.0],
        atol=1e-4,
    )


def test_build_foveal_blend_mask_tile_aligned_and_smooth() -> None:
    mask, (x0, y0, wf, hf) = build_foveal_blend_mask(
        1080, 1920, gaze_xy=(0.5, 0.5), fovea_frac=0.38, feather_frac=0.32, tile_align=16, device="cpu"
    )
    assert x0 % 16 == 0 and y0 % 16 == 0 and wf % 16 == 0 and hf % 16 == 0
    assert 0 <= x0 and x0 + wf <= 1920
    assert 0 <= y0 and y0 + hf <= 1080
    assert mask.shape == (hf, wf, 1)
    assert float(mask[hf // 2, wf // 2, 0].item()) == 1.0
    assert float(mask[0, 0, 0].item()) == 0.0
    assert float(mask[-1, -1, 0].item()) == 0.0

    # Monotonic non-increasing from center horizontally to edge.
    row = mask[hf // 2, wf // 2 :, 0].numpy()
    assert bool(np.all(np.diff(row) <= 1e-6))

    # Off-center gaze shifts crop box toward bottom-left corner.
    _, (x1, y1, wf1, hf1) = build_foveal_blend_mask(
        720, 1280, gaze_xy=(0.2, 0.8), fovea_frac=0.35, feather_frac=0.30, tile_align=16, device="cpu"
    )
    assert x1 % 16 == 0 and y1 % 16 == 0 and wf1 % 16 == 0 and hf1 % 16 == 0
    assert x1 + wf1 // 2 < 1280 // 2
    assert y1 + hf1 // 2 > 720 // 2


def test_trajectory_player_slerp_reverse_and_camera_modes() -> None:
    frames = [
        {"frame_idx": i * 5, "t_s": float(i), "pos": [float(i) * 2.0, 0.0, 1.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}
        for i in range(5)
    ]
    # Flip sign on frame 2 quaternion to verify shortest-arc SLERP.
    frames[2]["quat_wxyz"] = [-1.0, 0.0, 0.0, 0.0]
    player = TrajectoryPlayer(frames)
    assert math.isclose(player.duration_s, 4.0)
    assert math.isclose(player.total_length_m, 8.0)

    q_mid = slerp_wxyz(np.array([1.0, 0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0, 0.0]), 0.5)
    assert math.isclose(float(np.linalg.norm(q_mid)), 1.0, abs_tol=1e-6)
    assert abs(float(q_mid[0])) > 0.999

    # Forward, reverse, variable speed, and loop checks.
    assert math.isclose(player.step_time(1.0, 0.5, speed=2.0, reverse=False, loop=True), 2.0)
    assert math.isclose(player.step_time(2.0, 0.5, speed=2.0, reverse=True, loop=True), 1.0)
    assert math.isclose(player.step_time(0.2, 0.5, speed=1.0, reverse=True, loop=True), 3.7)
    assert math.isclose(player.step_time(0.2, 0.5, speed=1.0, reverse=True, loop=False), 0.0)

    for mode in ("fpv", "chase", "overview"):
        pose = player.pose_at(2.0, mode=mode)
        R = pose.viewmat[:3, :3]
        assert np.isfinite(pose.viewmat).all()
        assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-5)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-5)
        if mode == "fpv":
            np.testing.assert_allclose(pose.pos, [4.0, 0.0, 1.0], atol=1e-5)


def test_gpu_scene_buffer_ply_and_splat_importance_order(tmp_path: Path) -> None:
    n = 10
    means = torch.randn((n, 3), dtype=torch.float32)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, 4).clone()
    scales_lin = torch.linspace(0.05, 0.5, n).unsqueeze(-1).expand(n, 3).clone()
    scales_log = torch.log(scales_lin)
    opas = torch.linspace(0.2, 0.95, n)
    opa_logit = torch.log(opas / (1.0 - opas))
    sh0 = rgb_to_sh0(torch.rand((n, 3)))
    shN = torch.randn((n, 3, 3)) * 0.01
    model = GaussianModel(means, quats, scales_log, opa_logit, sh0, shN, sh_degree=1)

    ply_p = tmp_path / "scene.ply"
    splat_p = tmp_path / "scene.splat"
    export_ply(model, ply_p, min_opacity=0.01)
    export_splat(model, splat_p, min_opacity=0.01)

    for buf, expected_sh in ((GPUSceneBuffer.from_ply(ply_p, device="cpu"), 1), (GPUSceneBuffer.from_splat(splat_p, device="cpu"), 0)):
        assert buf.num_gaussians == n
        assert buf.sh_degree == expected_sh
        imp = buf.importance.numpy()
        assert bool(np.all(np.diff(imp) <= 1e-6))

        pm, pq, ps, po, pc = buf.get_peripheral_slice(0.5)
        assert len(pm) == 5
        assert pc.shape == (5, 1, 3)
        # Verify zero-allocation prefix slice shares underlying storage!
        assert pm.data_ptr() == buf.means.data_ptr()
        assert pq.data_ptr() == buf.quats.data_ptr()
        assert ps.data_ptr() == buf.scales.data_ptr()
        assert po.data_ptr() == buf.opacities.data_ptr()
