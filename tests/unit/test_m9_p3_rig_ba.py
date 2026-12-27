"""Unit & math tests for Milestone M9.P3: 4-term KB, stratified tracks, Schur-LM Rig-BA & live pose refine."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from d2m.gs.single_lens_crops import StreamingSingleLensCropDataset
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig, _apply_se3_delta
from d2m.pose.ba import run_joint_bundle_adjustment
from d2m.pose.features import select_stratified_tracks
from d2m.pose.rig import (
    default_bottom_nadir_R_cam_from_body,
    default_top_zenith_R_cam_from_body,
    project_kb,
    so3_exp,
    unproject_kb,
)


def test_kb4_project_unproject_roundtrip_and_grad() -> None:
    torch.manual_seed(7)
    theta = torch.rand(400, dtype=torch.float64) * math.radians(98.0)
    phi = torch.rand(400, dtype=torch.float64) * (2.0 * math.pi)
    r = 1.0 + torch.rand(400, dtype=torch.float64) * 12.0
    pts = torch.stack(
        [r * torch.sin(theta) * torch.cos(phi), r * torch.sin(theta) * torch.sin(phi), r * torch.cos(theta)],
        dim=-1,
    )
    f, cx, cy, k1, k2, k3, k4 = 300.8, 511.5, 511.5, -0.025, 0.008, -0.0012, 0.0001
    uv, rad, valid = project_kb(pts, f, cx, cy, k1, k2, k3, k4)
    assert bool(valid.all())
    rays = unproject_kb(uv, f, cx, cy, k1, k2, k3, k4, n_iters=10)
    uv_back, _, ok_b = project_kb(rays * rad[:, None], f, cx, cy, k1, k2, k3, k4)
    assert bool(ok_b.all())
    assert float(torch.max(torch.linalg.norm(uv_back - uv, dim=-1)).item()) < 1e-4

    # Verify autograd finite on k3, k4
    k3_t = torch.tensor(k3, dtype=torch.float64, requires_grad=True)
    k4_t = torch.tensor(k4, dtype=torch.float64, requires_grad=True)
    uv_g, _, _ = project_kb(pts[:16], f, cx, cy, k1, k2, k3_t, k4_t)
    uv_g.sum().backward()
    assert k3_t.grad is not None and bool(torch.isfinite(k3_t.grad))
    assert k4_t.grad is not None and bool(torch.isfinite(k4_t.grad))


def test_select_stratified_tracks_balances_keyframes() -> None:
    # 5 keyframes: keyframes 0..2 have 100 long tracks, keyframes 3..4 only have short 2-view tracks
    tracks = []
    for _ in range(100):
        tracks.append([(0, 1, 1.0, 1.0), (1, 1, 2.0, 2.0), (2, 1, 3.0, 3.0)])
    for _ in range(25):
        tracks.append([(3, 1, 4.0, 4.0), (4, 1, 5.0, 5.0)])
    sel = select_stratified_tracks(tracks, n_cams=5, max_tracks=60, min_obs_per_cam=20)
    assert len(sel) == 60
    cnt = [0] * 5
    for tr in sel:
        for kf, _lid, _u, _v in tr:
            cnt[kf] += 1
    assert all(c >= 20 for c in cnt)


def test_schur_lm_recovers_independent_kb_intrinsics_and_cross_lens_rig() -> None:
    rng = np.random.default_rng(2026)
    n_cams = 8
    n_lms = 80

    R_cb_top_gt = default_top_zenith_R_cam_from_body()
    R_cb_bot_gt = default_bottom_nadir_R_cam_from_body()
    intr_top_gt = {"f": 300.0, "cx": 511.5, "cy": 511.5, "k1": -0.020, "k2": 0.004, "k3": 0.0, "k4": 0.0}
    intr_bot_gt = {"f": 306.0, "cx": 512.0, "cy": 511.0, "k1": -0.010, "k2": 0.002, "k3": 0.0, "k4": 0.0}

    R_wb_gt = np.stack(
        [so3_exp(torch.tensor([0.04 * np.sin(i), 0.03 * np.cos(i), 0.10 * i], dtype=torch.float64)).numpy() for i in range(n_cams)]
    )
    t_wb_gt = np.column_stack([np.linspace(0.0, 5.0, n_cams), np.sin(np.linspace(0.0, 1.8, n_cams)), np.zeros(n_cams)])

    lms_top = np.column_stack([rng.uniform(-2, 7, n_lms // 2), rng.uniform(-4, 4, n_lms // 2), rng.uniform(3, 9, n_lms // 2)])
    lms_bot = np.column_stack([rng.uniform(-2, 7, n_lms // 2), rng.uniform(-4, 4, n_lms // 2), rng.uniform(-9, -3, n_lms // 2)])
    lms_gt = np.vstack([lms_top, lms_bot])

    tracks = []
    for j, X in enumerate(lms_gt):
        lid = 0 if j < n_lms // 2 else 1
        R_cb = R_cb_top_gt if lid == 0 else R_cb_bot_gt
        intr = intr_top_gt if lid == 0 else intr_bot_gt
        obs = []
        for i in range(n_cams):
            X_b = R_wb_gt[i].T @ (X - t_wb_gt[i])
            X_c = R_cb @ X_b
            uv, _, ok = project_kb(torch.from_numpy(X_c), intr["f"], intr["cx"], intr["cy"], intr["k1"], intr["k2"])
            if bool(ok.item()):
                obs.append((i, lid, float(uv[0].item()), float(uv[1].item())))
        if len(obs) >= 3:
            tracks.append(obs)

    # Synthetic cross-lens equator tie-points at far horizon (40 m)
    R_bt_gt = R_cb_bot_gt @ R_cb_top_gt.T
    cross_ties = []
    for phi in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
        d_top = np.array([math.cos(phi), math.sin(phi), -0.05], dtype=np.float64)
        d_top /= np.linalg.norm(d_top)
        d_bot = R_bt_gt @ d_top
        uv_t, _, ok_t = project_kb(torch.from_numpy(40.0 * d_top), intr_top_gt["f"], intr_top_gt["cx"], intr_top_gt["cy"], intr_top_gt["k1"], intr_top_gt["k2"])
        uv_b, _, ok_b = project_kb(torch.from_numpy(40.0 * d_bot), intr_bot_gt["f"], intr_bot_gt["cx"], intr_bot_gt["cy"], intr_bot_gt["k1"], intr_bot_gt["k2"])
        if bool(ok_t.item()) and bool(ok_b.item()):
            cross_ties.append((0, float(uv_t[0].item()), float(uv_t[1].item()), float(uv_b[0].item()), float(uv_b[1].item())))

    # Perturb poses, rig rotation (1.5 deg), landmarks, AND intrinsics (+8 px focal error, k1=k2=0 init!)
    R_wb_init = R_wb_gt.copy()
    t_wb_init = t_wb_gt.copy()
    for i in range(1, n_cams):
        R_wb_init[i] = so3_exp(torch.from_numpy(rng.uniform(-0.03, 0.03, 3))).numpy() @ R_wb_gt[i]
        t_wb_init[i] = t_wb_gt[i] + rng.uniform(-0.15, 0.15, 3)
    R_cb_bot_init = so3_exp(torch.tensor([math.radians(1.5), 0.0, 0.0], dtype=torch.float64)).numpy() @ R_cb_bot_gt
    lms_init = lms_gt + rng.uniform(-0.15, 0.15, lms_gt.shape)
    intr_bad = {"f": 308.0, "cx": 511.5, "cy": 511.5, "k1": 0.0, "k2": 0.0, "k3": 0.0, "k4": 0.0}

    res = run_joint_bundle_adjustment(
        R_wb_init,
        t_wb_init,
        R_cb_top_gt,
        R_cb_bot_init,
        lms_init,
        tracks,
        intr_bad,
        intrinsics_top_init=intr_bad,
        intrinsics_bot_init=intr_bad,
        cross_lens_ties=cross_ties,
        independent_intrinsics=True,
        use_schur_lm=True,
        lm_iters=20,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        stage_a_iters=250,
        stage_b_iters=200,
        lambda_rot=0.0,
        lambda_xy=0.0,
        lambda_z=0.0,
        optimize_intrinsics=True,
    )
    assert res["stats"]["mean_reproj_px"] < 0.05
    assert res["stats"]["cross_lens_reproj_px"] is not None
    assert res["stats"]["cross_lens_reproj_px"] < 0.2
    err_bot = res["R_cb_bot"].T @ R_cb_bot_gt
    ang_deg = math.degrees(math.acos(float(np.clip((np.trace(err_bot) - 1.0) * 0.5, -1.0, 1.0))))
    assert ang_deg < 0.15


def test_single_lens_live_pose_refinement_has_nonzero_grad() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for gsplat live pose grad check")
    from d2m.gs.rasterizer import masked_photometric_loss, render_fisheye

    dev = torch.device("cuda:0")
    means = torch.tensor([[0.0, 0.0, 3.0], [0.5, -0.2, 3.5], [-0.4, 0.3, 3.2]], device=dev)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3, device=dev)
    scales = torch.full((3, 3), 0.25, device=dev)
    opas = torch.full((3,), 0.85, device=dev)
    cols = torch.tensor([[[0.9, 0.2, 0.1]], [[0.1, 0.8, 0.2]], [[0.2, 0.3, 0.9]]], device=dev)
    K = torch.tensor([[[64.0, 0.0, 31.5], [0.0, 64.0, 31.5], [0.0, 0.0, 1.0]]], device=dev)
    vm_gt = torch.eye(4, device=dev).unsqueeze(0)
    with torch.no_grad():
        gt, _, _, _ = render_fisheye(means, quats, scales, opas, cols, vm_gt, K, 64, 64, sh_degree=0, camera_model="pinhole", render_mode="RGB")
    delta = torch.tensor([0.01, -0.01, 0.0, 0.0, 0.0, 0.0], device=dev, requires_grad=True)
    vm_pert = _apply_se3_delta(vm_gt, delta)
    pred, _, _, _ = render_fisheye(means, quats, scales, opas, cols, vm_pert, K, 64, 64, sh_degree=0, camera_model="pinhole", render_mode="RGB")
    loss, _, _ = masked_photometric_loss(pred, gt, None, all_valid=True)
    loss.backward()
    assert delta.grad is not None and float(delta.grad.norm().item()) > 1e-4
