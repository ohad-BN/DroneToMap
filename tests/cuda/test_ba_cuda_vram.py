"""CUDA & VRAM test for PyTorch/CUDA Joint Bundle Adjustment (Layer 3, M3.P4)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from d2m.pose.ba import M3_BA_VRAM_LIMIT_MB, run_joint_bundle_adjustment
from d2m.pose.rig import default_bottom_nadir_R_cam_from_body, default_top_zenith_R_cam_from_body, project_kb
from d2m.vram import vram_snapshot


@pytest.mark.cuda
def test_joint_ba_cuda_under_budget_and_releases_vram() -> None:
    rng = np.random.default_rng(0)
    n_cams = 20
    n_lms = 200
    R_wb = np.repeat(np.eye(3)[None], n_cams, axis=0)
    t_wb = np.column_stack([np.linspace(0, 5, n_cams), np.zeros(n_cams), np.zeros(n_cams)])
    R_top = default_top_zenith_R_cam_from_body()
    R_bot = default_bottom_nadir_R_cam_from_body()
    lms = np.column_stack([rng.uniform(-2, 7, n_lms), rng.uniform(-3, 3, n_lms), rng.uniform(-6, -3, n_lms)])

    tracks = []
    for X in lms:
        obs = []
        for i in range(0, n_cams, 2):
            X_c = R_bot @ (X - t_wb[i])
            uv, _, ok = project_kb(torch.from_numpy(X_c), 231.0, 383.5, 383.5)
            if bool(ok.item()):
                obs.append((i, 1, float(uv[0].item()), float(uv[1].item())))
        if len(obs) >= 2:
            tracks.append(obs)

    res = run_joint_bundle_adjustment(
        R_wb, t_wb, R_top, R_bot, lms + 0.05, tracks,
        {"f": 231.0, "cx": 383.5, "cy": 383.5, "k1": 0.0, "k2": 0.0},
        device="cuda:0", stage_a_iters=50, stage_b_iters=30, optimize_intrinsics=True,
    )
    assert res["stats"]["peak_vram_mb"] < M3_BA_VRAM_LIMIT_MB
    assert np.isfinite(res["stats"]["mean_reproj_px"])
    assert vram_snapshot()["allocated_mb"] < 100.0
