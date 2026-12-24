"""Math & geometric tests for Kannala-Brandt rig, so(3) algebra & DualFisheyeRig (Layer 2, M3.P1.3)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from d2m.pose.rig import (
    DualFisheyeRig,
    active_circle_mask,
    default_bottom_nadir_R_cam_from_body,
    default_top_zenith_R_cam_from_body,
    project_kb,
    quat_wxyz_to_rotmat,
    so3_exp,
    so3_log,
    unproject_kb,
)


@pytest.mark.math
def test_so3_exp_log_roundtrip_and_near_zero_stability() -> None:
    omegas = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1e-6, -2e-6, 3e-6],
            [0.3, -0.2, 0.5],
            [-0.7, 0.4, 0.1],
        ],
        dtype=torch.float64,
    )
    R = so3_exp(omegas)
    # Proper SO(3): orthogonal and det == +1
    eye = torch.eye(3, dtype=torch.float64).expand_as(R)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-10)
    assert torch.allclose(torch.linalg.det(R), torch.ones(len(omegas), dtype=torch.float64), atol=1e-10)

    rec = so3_log(R)
    assert torch.allclose(rec, omegas, atol=1e-6)


@pytest.mark.math
def test_kb_project_unproject_roundtrip_wide_fov_under_1e3_px() -> None:
    torch.manual_seed(0)
    # Generate 3D points spanning up to 95 deg off-axis (190 deg total FOV)
    theta = torch.rand(500, dtype=torch.float64) * math.radians(95.0)
    phi = torch.rand(500, dtype=torch.float64) * (2.0 * math.pi)
    r = 1.0 + torch.rand(500, dtype=torch.float64) * 10.0
    pts = torch.stack(
        [r * torch.sin(theta) * torch.cos(phi), r * torch.sin(theta) * torch.sin(phi), r * torch.cos(theta)],
        dim=-1,
    )
    f, cx, cy, k1, k2 = 231.0, 383.5, 383.5, -0.04, 0.008
    uv, rad, valid = project_kb(pts, f, cx, cy, k1, k2)
    assert bool(valid.all())
    assert torch.allclose(rad, r, atol=1e-6)

    rays = unproject_kb(uv, f, cx, cy, k1, k2, n_iters=10)
    assert torch.allclose(torch.linalg.norm(rays, dim=-1), torch.ones_like(r), atol=1e-10)

    uv_back, _, v_back = project_kb(rays * rad[:, None], f, cx, cy, k1, k2)
    assert bool(v_back.all())
    max_px_err = float(torch.max(torch.linalg.norm(uv_back - uv, dim=-1)).item())
    assert max_px_err < 1e-3


@pytest.mark.math
def test_kb_autograd_gradients_finite() -> None:
    pts = torch.tensor([[0.5, -0.3, 2.0], [1.2, 0.8, 1.5]], dtype=torch.float64, requires_grad=True)
    f = torch.tensor(230.0, dtype=torch.float64, requires_grad=True)
    k1 = torch.tensor(-0.02, dtype=torch.float64, requires_grad=True)
    k2 = torch.tensor(0.005, dtype=torch.float64, requires_grad=True)
    uv, _, _ = project_kb(pts, f, 383.5, 383.5, k1, k2)
    loss = (uv ** 2).sum()
    loss.backward()
    for t in (pts, f, k1, k2):
        assert t.grad is not None and bool(torch.isfinite(t.grad).all())


@pytest.mark.math
def test_active_circle_mask_and_default_mounting_determinants() -> None:
    mask = active_circle_mask(100, 100, valid_frac=0.94)
    assert bool(mask[50, 50]) is True
    assert bool(mask[0, 0]) is False
    assert bool(mask[0, 50]) is False  # inside bezel ring (r > 0.94 * r_max)

    R_top = default_top_zenith_R_cam_from_body()
    R_bot = default_bottom_nadir_R_cam_from_body()
    assert np.isclose(np.linalg.det(R_top), 1.0, atol=1e-6)
    assert np.isclose(np.linalg.det(R_bot), 1.0, atol=1e-6)

    rig = DualFisheyeRig(torch.tensor(R_top), torch.tensor(R_bot))
    R_wb = quat_wxyz_to_rotmat(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
    t_wb = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    T_top = rig.world_to_cam_4x4(R_wb, t_wb, lens_id=0)
    T_bot = rig.world_to_cam_4x4(R_wb, t_wb, lens_id=1)
    # World point straight above body (1, 2, 10) -> positive z in top cam, negative z in bottom cam
    p_w = torch.tensor([1.0, 2.0, 10.0, 1.0], dtype=torch.float64)
    assert float((T_top @ p_w)[2].item()) == pytest.approx(7.0)
    assert float((T_bot @ p_w)[2].item()) == pytest.approx(-7.0)


@pytest.mark.math
def test_joint_ba_recovers_perturbed_poses_and_interlens_rotation() -> None:
    from d2m.pose.ba import run_joint_bundle_adjustment

    rng = np.random.default_rng(123)
    n_cams = 8
    n_lms = 60

    R_cb_top_gt = default_top_zenith_R_cam_from_body()
    R_cb_bot_gt = default_bottom_nadir_R_cam_from_body()
    f, cx, cy, k1, k2 = 231.0, 383.5, 383.5, 0.0, 0.0

    # Smooth trajectory
    R_wb_gt = np.stack([
        so3_exp(torch.tensor([0.04 * np.sin(i), 0.03 * np.cos(i), 0.12 * i], dtype=torch.float64)).numpy()
        for i in range(n_cams)
    ])
    t_wb_gt = np.column_stack([np.linspace(0.0, 4.0, n_cams), np.sin(np.linspace(0, 1.5, n_cams)), np.zeros(n_cams)])

    # Landmarks above (seen by top) and below (seen by bottom)
    lms_top = np.column_stack([rng.uniform(-2, 6, n_lms // 2), rng.uniform(-3, 3, n_lms // 2), rng.uniform(3, 8, n_lms // 2)])
    lms_bot = np.column_stack([rng.uniform(-2, 6, n_lms // 2), rng.uniform(-3, 3, n_lms // 2), rng.uniform(-8, -3, n_lms // 2)])
    lms_gt = np.vstack([lms_top, lms_bot])

    tracks = []
    for j, X in enumerate(lms_gt):
        lid = 0 if j < n_lms // 2 else 1
        R_cb = R_cb_top_gt if lid == 0 else R_cb_bot_gt
        obs = []
        for i in range(n_cams):
            X_b = R_wb_gt[i].T @ (X - t_wb_gt[i])
            X_c = R_cb @ X_b
            uv, _, ok = project_kb(torch.from_numpy(X_c), f, cx, cy, k1, k2)
            if bool(ok.item()):
                obs.append((i, lid, float(uv[0].item()), float(uv[1].item())))
        if len(obs) >= 3:
            tracks.append(obs)

    # Perturb poses by ~2 deg / ~0.2 m, landmarks by ~0.15 m, and bottom inter-lens rot by 1.5 deg
    R_wb_init = R_wb_gt.copy()
    t_wb_init = t_wb_gt.copy()
    for i in range(1, n_cams):
        R_wb_init[i] = so3_exp(torch.from_numpy(rng.uniform(-0.035, 0.035, 3))).numpy() @ R_wb_gt[i]
        t_wb_init[i] = t_wb_gt[i] + rng.uniform(-0.18, 0.18, 3)
    R_cb_bot_init = so3_exp(torch.tensor([math.radians(1.5), 0.0, 0.0], dtype=torch.float64)).numpy() @ R_cb_bot_gt
    lms_init = lms_gt + rng.uniform(-0.15, 0.15, lms_gt.shape)

    res = run_joint_bundle_adjustment(
        R_wb_init, t_wb_init, R_cb_top_gt, R_cb_bot_init, lms_init, tracks,
        {"f": f, "cx": cx, "cy": cy, "k1": k1, "k2": k2},
        device="cuda:0",
        stage_a_iters=400,
        stage_b_iters=250,
        lr_pose=1.5e-2,
        lr_lm=4e-2,
        lr_rig=8e-3,
        lambda_rot=0.0,
        lambda_xy=0.0,
        lambda_z=0.0,
        optimize_intrinsics=False,
    )
    assert res["stats"]["mean_reproj_px"] < 0.05
    # Verify inter-lens rotation & camera poses recovered cleanly
    err_bot = res["R_cb_bot"].T @ R_cb_bot_gt
    ang_bot_deg = math.degrees(math.acos(float(np.clip((np.trace(err_bot) - 1.0) * 0.5, -1.0, 1.0))))
    assert ang_bot_deg < 0.15
    # With lambda_xy=0 (pure visual), global scale is gauge-free; check scale-aligned error < 0.02 m
    est = res["t_wb"]
    s_opt = float(np.sum(est * t_wb_gt) / max(np.sum(est * est), 1e-12))
    pos_err_aligned = float(np.max(np.linalg.norm(s_opt * est - t_wb_gt, axis=1)))
    assert pos_err_aligned < 0.02

