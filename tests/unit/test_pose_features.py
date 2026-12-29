"""Unit tests for d2m.pose.features (Layer 1, M3.P2)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from d2m.pose.features import (
    PairwiseEdge,
    build_multiview_tracks,
    estimate_relative_pose_bearing,
    find_loop_closure_candidates,
)
from d2m.pose.rig import so3_exp
import torch


@pytest.mark.unit
def test_find_loop_closure_candidates_detects_revisit() -> None:
    times = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    # Drone flies out and returns near (0, 0) at t=10
    xy = np.array([[0.0, 0.0], [3.0, 0.0], [6.0, 0.0], [6.0, 3.0], [3.0, 2.0], [0.5, 0.5]])
    pairs = find_loop_closure_candidates(times, xy, min_loop_gap_s=5.0, loop_radius_m=2.0)
    assert (0, 5) in pairs
    assert (0, 1) not in pairs  # too close in time


@pytest.mark.unit
def test_build_multiview_tracks_merges_and_drops_collisions() -> None:
    eye = np.eye(3, dtype=np.float64)
    t = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e01 = PairwiseEdge(
        kf_i=0, kf_j=1, lens_id=1, R_j_from_i=eye, t_dir_j_from_i=t,
        inlier_kp_i=np.array([10, 20]), inlier_kp_j=np.array([11, 21]),
        uv_i=np.array([[100.0, 100.0], [200.0, 200.0]], dtype=np.float32),
        uv_j=np.array([[102.0, 100.0], [202.0, 200.0]], dtype=np.float32),
    )
    # Valid 3-view extension for kp 10->11->12, colliding duplicate for kp 21->22 & 20->23
    e12 = PairwiseEdge(
        kf_i=1, kf_j=2, lens_id=1, R_j_from_i=eye, t_dir_j_from_i=t,
        inlier_kp_i=np.array([11, 21]), inlier_kp_j=np.array([12, 22]),
        uv_i=np.array([[102.0, 100.0], [202.0, 200.0]], dtype=np.float32),
        uv_j=np.array([[104.0, 100.0], [204.0, 200.0]], dtype=np.float32),
    )
    e02 = PairwiseEdge(
        kf_i=0, kf_j=2, lens_id=1, R_j_from_i=eye, t_dir_j_from_i=t,
        inlier_kp_i=np.array([20]), inlier_kp_j=np.array([23]),  # collides on kf 2!
        uv_i=np.array([[200.0, 200.0]], dtype=np.float32),
        uv_j=np.array([[208.0, 200.0]], dtype=np.float32),
    )
    tracks = build_multiview_tracks([e01, e12, e02], min_track_len=2)
    assert len(tracks) == 1
    assert len(tracks[0]) == 3


@pytest.mark.unit
@pytest.mark.parametrize("opencv_fails", [False, True])
def test_estimate_relative_pose_bearing_recovers_rotation(opencv_fails: bool, monkeypatch) -> None:
    if opencv_fails:  # OpenCV 5 can stop inside the five-point solver; the eight-point one takes over
        def broken(*_args, **_kwargs):
            raise cv2.error("solvePoly")

        monkeypatch.setattr(cv2, "findEssentialMat", broken)
    rng = np.random.default_rng(42)
    pts = np.column_stack([
        rng.uniform(-3.0, 3.0, 80),
        rng.uniform(-3.0, 3.0, 80),
        rng.uniform(3.0, 10.0, 80),
    ])
    R_gt = so3_exp(torch.tensor([0.05, -0.08, 0.12], dtype=torch.float64)).numpy()
    t_gt = np.array([0.8, 0.1, -0.2], dtype=np.float64)
    pts_j = pts @ R_gt.T + t_gt[None, :]

    vi = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    vj = pts_j / np.linalg.norm(pts_j, axis=1, keepdims=True)
    res = estimate_relative_pose_bearing(vi, vj, angular_thresh_deg=1.5, min_inliers=20)
    assert res is not None
    R_est, _t_est, inliers = res
    assert int(np.sum(inliers)) >= 70
    err_mat = R_est.T @ R_gt
    ang_err = np.degrees(np.arccos(np.clip((np.trace(err_mat) - 1.0) * 0.5, -1.0, 1.0)))
    assert ang_err < 1.0
