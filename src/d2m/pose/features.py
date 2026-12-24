"""Spherical bearing-vector RootSIFT extraction, Essential RANSAC & track builder (M3.P2)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2  # type: ignore
import numpy as np
import torch

from d2m.pose.rig import active_circle_mask, unproject_kb


@dataclass
class FrameFeatures:
    kf_pos: int
    frame_idx: int
    lens_id: int
    uv: np.ndarray          # [K, 2] float32
    bearings: np.ndarray    # [K, 3] float32 unit vectors
    desc: np.ndarray        # [K, 128] float32 RootSIFT


@dataclass
class PairwiseEdge:
    kf_i: int
    kf_j: int
    lens_id: int
    R_j_from_i: np.ndarray  # [3, 3] float64
    t_dir_j_from_i: np.ndarray  # [3] float64
    inlier_kp_i: np.ndarray  # [M] int32
    inlier_kp_j: np.ndarray  # [M] int32
    uv_i: np.ndarray         # [M, 2] float32
    uv_j: np.ndarray         # [M, 2] float32
    is_loop: bool = False


def extract_rootsift(
    image_bgr_or_gray: np.ndarray,
    *,
    valid_frac: float = 0.94,
    max_features: int = 2000,
    f: float = 231.0,
    cx: float | None = None,
    cy: float | None = None,
    k1: float = 0.0,
    k2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract RootSIFT keypoints strictly inside the active fisheye circle.

    Returns ``(uv [K, 2], bearings [K, 3], descriptors [K, 128])``.
    """
    gray = (
        cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)
        if image_bgr_or_gray.ndim == 3
        else image_bgr_or_gray
    )
    h, w = gray.shape[:2]
    mask_bool = active_circle_mask(w, h, valid_frac=valid_frac)
    mask_u8 = (mask_bool.astype(np.uint8)) * 255

    sift = cv2.SIFT_create(nfeatures=max_features)
    kps, desc = sift.detectAndCompute(gray, mask_u8)
    if not kps or desc is None or len(kps) == 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 128), dtype=np.float32),
        )

    uv = np.array([kp.pt for kp in kps], dtype=np.float32)
    # RootSIFT: L1-normalize then sqrt (better matching invariance under lighting changes)
    desc_f = desc.astype(np.float32)
    desc_f /= np.maximum(desc_f.sum(axis=1, keepdims=True), 1e-7)
    desc_root = np.sqrt(desc_f)

    cx_v = (w - 1) * 0.5 if cx is None else cx
    cy_v = (h - 1) * 0.5 if cy is None else cy
    with torch.no_grad():
        bearings_t = unproject_kb(torch.from_numpy(uv).double(), f, cx_v, cy_v, k1, k2)
    bearings = bearings_t.numpy().astype(np.float32)
    return uv, bearings, desc_root


def match_features_mutual(
    desc_i: np.ndarray,
    desc_j: np.ndarray,
    *,
    ratio: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Lowe ratio test + mutual cross-check matching on RootSIFT descriptors."""
    if len(desc_i) < 2 or len(desc_j) < 2:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn_ij = matcher.knnMatch(desc_i, desc_j, k=2)
    best_ij: dict[int, int] = {}
    for pair in knn_ij:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            best_ij[pair[0].queryIdx] = pair[0].trainIdx

    knn_ji = matcher.knnMatch(desc_j, desc_i, k=2)
    idx_i: list[int] = []
    idx_j: list[int] = []
    for pair in knn_ji:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            q_j, t_i = pair[0].queryIdx, pair[0].trainIdx
            if best_ij.get(t_i) == q_j:
                idx_i.append(t_i)
                idx_j.append(q_j)

    return np.asarray(idx_i, dtype=np.int32), np.asarray(idx_j, dtype=np.int32)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def _epipolar_angular_error_deg(v_i: np.ndarray, v_j: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Distortion-free spherical epipolar angle error ``asin(|v_j^T (E v_i)| / ||E v_i||)`` in deg."""
    ev = (E @ v_i.T).T  # [M, 3]
    denom = np.maximum(np.linalg.norm(ev, axis=1), 1e-12)
    num = np.abs(np.sum(v_j * ev, axis=1))
    return np.degrees(np.arcsin(np.clip(num / denom, 0.0, 1.0)))


def estimate_relative_pose_bearing(
    bearings_i: np.ndarray,
    bearings_j: np.ndarray,
    *,
    angular_thresh_deg: float = 1.5,
    min_inliers: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Estimate relative ``(R_ji, t_dir_ji, inlier_mask)`` from matched unit bearing vectors.

    Uses normalized perspective-cone rays (``z > 0.25``) to bootstrap OpenCV's 5-point
    Essential matrix RANSAC cleanly, then scores **all** fisheye bearing rays (including
    wide ``> 80°`` points) using spherical epipolar angular error.
    """
    if len(bearings_i) < min_inliers:
        return None
    vi = np.asarray(bearings_i, dtype=np.float64)
    vj = np.asarray(bearings_j, dtype=np.float64)

    cone = (vi[:, 2] > 0.25) & (vj[:, 2] > 0.25)
    if int(np.sum(cone)) < 8:
        return None

    pi = (vi[cone, :2] / vi[cone, 2:3]).astype(np.float64)
    pj = (vj[cone, :2] / vj[cone, 2:3]).astype(np.float64)
    thresh_norm = math.tan(math.radians(angular_thresh_deg))

    E, _mask = cv2.findEssentialMat(
        pi, pj, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999, threshold=thresh_norm
    )
    if E is None or E.shape[0] < 3:
        return None
    if E.shape[0] > 3:
        E = E[:3, :]

    _n_in, R, t, _pm = cv2.recoverPose(E, pi, pj, focal=1.0, pp=(0.0, 0.0))
    t_vec = t.reshape(3)
    t_norm = float(np.linalg.norm(t_vec))
    t_dir = t_vec / t_norm if t_norm > 1e-12 else t_vec
    E_clean = _skew(t_dir) @ R

    errs_deg = _epipolar_angular_error_deg(vi, vj, E_clean)
    inliers = errs_deg <= angular_thresh_deg
    if int(np.sum(inliers)) < min_inliers:
        return None
    return R.astype(np.float64), t_dir.astype(np.float64), inliers


def find_loop_closure_candidates(
    times_s: np.ndarray,
    enu_xy_m: np.ndarray,
    *,
    min_loop_gap_s: float = 5.0,
    loop_radius_m: float = 5.0,
    max_candidates: int = 60,
) -> list[tuple[int, int]]:
    """Find candidate loop-closure keyframe index pairs ``(i, j)`` with ``j > i``."""
    n = len(times_s)
    if n < 2:
        return []
    candidates: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if float(times_s[j] - times_s[i]) < min_loop_gap_s:
                continue
            dist = float(np.hypot(enu_xy_m[j, 0] - enu_xy_m[i, 0], enu_xy_m[j, 1] - enu_xy_m[i, 1]))
            if dist <= loop_radius_m:
                candidates.append((dist, i, j))
    candidates.sort(key=lambda x: x[0])
    return [(i, j) for _d, i, j in candidates[:max_candidates]]


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}

    def find(self, x: tuple[int, int, int]) -> tuple[int, int, int]:
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: tuple[int, int, int], b: tuple[int, int, int]) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_multiview_tracks(
    edges: list[PairwiseEdge],
    *,
    min_track_len: int = 2,
) -> list[list[tuple[int, int, float, float]]]:
    """Merge pairwise inlier matches into multi-view tracks via Union-Find.

    Returns list of tracks, each a list of ``(kf_pos, lens_id, u, v)``.
    Drops tracks containing duplicate observations from the same ``(kf_pos, lens_id)``.
    """
    uf = _UnionFind()
    node_uv: dict[tuple[int, int, int], tuple[float, float]] = {}

    for e in edges:
        for ki, kj, uvi, uvj in zip(e.inlier_kp_i, e.inlier_kp_j, e.uv_i, e.uv_j):
            na = (int(e.kf_i), int(e.lens_id), int(ki))
            nb = (int(e.kf_j), int(e.lens_id), int(kj))
            node_uv[na] = (float(uvi[0]), float(uvi[1]))
            node_uv[nb] = (float(uvj[0]), float(uvj[1]))
            uf.union(na, nb)

    groups: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for node in node_uv:
        root = uf.find(node)
        groups.setdefault(root, []).append(node)

    tracks: list[list[tuple[int, int, float, float]]] = []
    for nodes in groups.values():
        seen_cam: set[tuple[int, int]] = set()
        collision = False
        obs: list[tuple[int, int, float, float]] = []
        for kf_pos, lens_id, kp_idx in nodes:
            cam_key = (kf_pos, lens_id)
            if cam_key in seen_cam:
                collision = True
                break
            seen_cam.add(cam_key)
            u, v = node_uv[(kf_pos, lens_id, kp_idx)]
            obs.append((kf_pos, lens_id, u, v))
        if not collision and len(obs) >= min_track_len:
            tracks.append(obs)
    return tracks
