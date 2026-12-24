"""Unit tests for d2m.pose.handeye (Layer 1, M3.P3)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from d2m.pose.handeye import solve_handeye_rotation, triangulate_tracks_midpoint
from d2m.pose.rig import project_kb, so3_exp


@pytest.mark.unit
def test_solve_handeye_rotation_recovers_bottom_mount_with_outlier() -> None:
    rng = np.random.default_rng(7)
    R_cb_gt = so3_exp(torch.tensor([np.pi, 0.08, -0.15], dtype=torch.float64)).numpy()

    R_body_list = []
    R_cam_list = []
    for k in range(15):
        wb = rng.uniform(-0.25, 0.25, size=3)
        if np.linalg.norm(wb) < 0.05:
            wb += np.array([0.1, -0.05, 0.08])
        Rb = so3_exp(torch.from_numpy(wb)).numpy()
        Rc = R_cb_gt @ Rb @ R_cb_gt.T
        if k == 0:
            # Plant one gross outlier
            Rc = so3_exp(torch.tensor([1.0, 0.5, -0.8], dtype=torch.float64)).numpy()
        R_body_list.append(Rb)
        R_cam_list.append(Rc)

    res = solve_handeye_rotation(R_body_list, R_cam_list, min_angle_deg=1.0, inlier_thresh_deg=3.0)
    R_est = res["R_cam_from_body"]
    assert res["inlier_count"] >= 13
    err = R_est.T @ R_cb_gt
    ang_err = np.degrees(np.arccos(np.clip((np.trace(err) - 1.0) * 0.5, -1.0, 1.0)))
    assert ang_err < 1e-3


@pytest.mark.unit
def test_triangulate_tracks_midpoint_recovers_3d_point() -> None:
    p_gt = np.array([1.2, -0.5, 4.5], dtype=np.float64)
    intr = {"f": 231.0, "cx": 383.5, "cy": 383.5, "k1": 0.0, "k2": 0.0}

    T0 = np.eye(4, dtype=np.float64)
    T1 = np.eye(4, dtype=np.float64)
    T1[0, 3] = -1.0  # camera moved +1 m along x
    T2 = np.eye(4, dtype=np.float64)
    T2[1, 3] = -0.8  # camera moved +0.8 m along y

    obs = []
    for k, T in enumerate((T0, T1, T2)):
        pc = T[:3, :3] @ p_gt + T[:3, 3]
        uv, _, _ = project_kb(torch.from_numpy(pc), intr["f"], intr["cx"], intr["cy"])
        obs.append((k, 1, float(uv[0].item()), float(uv[1].item())))

    out = triangulate_tracks_midpoint([obs], {1: np.stack([T0, T1, T2])}, {1: intr})
    assert len(out["xyz"]) == 1
    assert np.allclose(out["xyz"][0], p_gt, atol=1e-4)
    assert float(out["reproj_err_px"][0]) < 1e-3
