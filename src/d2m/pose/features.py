"""Spherical bearing-vector RootSIFT extraction, Essential RANSAC & track builder (M3.P2)."""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from d2m.pose.factory_lens import FactoryLens
from d2m.pose.rig import active_circle_mask, scale_principal_point, unproject_kb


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
    k3: float = 0.0,
    k4: float = 0.0,
    custom_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract RootSIFT keypoints strictly inside the active fisheye circle (and optional mask).

    Returns ``(uv [K, 2], bearings [K, 3], descriptors [K, 128])``.
    """
    gray = (
        cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)
        if image_bgr_or_gray.ndim == 3
        else image_bgr_or_gray
    )
    h, w = gray.shape[:2]
    mask_bool = active_circle_mask(w, h, valid_frac=valid_frac)
    if custom_mask is not None:
        cm = np.asarray(custom_mask, dtype=bool)
        if cm.shape != (h, w):
            cm = cv2.resize(cm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        mask_bool = mask_bool & cm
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
        bearings_t = unproject_kb(torch.from_numpy(uv).double(), f, cx_v, cy_v, k1, k2, k3, k4)
    bearings = bearings_t.numpy().astype(np.float32)
    return uv, bearings, desc_root


def _best_two(desc_i: torch.Tensor, desc_j: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest neighbour and squared distances of the nearest two, from i to j and from j to i."""
    d2 = (desc_i * desc_i).sum(1)[:, None] + (desc_j * desc_j).sum(1)[None] - 2.0 * (desc_i @ desc_j.T)
    d2 = d2.clamp(min=1e-5)  # below this is rounding, which differs between processors: equal descriptors must tie
    ij, ji = d2.topk(2, dim=1, largest=False), d2.topk(2, dim=0, largest=False)
    return ij.indices[:, 0], ij.values, ji.indices[0], ji.values.T


def match_features_mutual(
    desc_i: np.ndarray | torch.Tensor,
    desc_j: np.ndarray | torch.Tensor,
    *,
    ratio: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Lowe ratio test + mutual cross-check matching on RootSIFT descriptors.

    Tensors are matched on the device they live on.
    """
    if len(desc_i) < 2 or len(desc_j) < 2:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    ti, tj = torch.as_tensor(desc_i), torch.as_tensor(desc_j)
    nn_ij, d_ij, nn_ji, d_ji = _best_two(ti, tj)
    ok_i = d_ij[:, 0] < ratio * ratio * d_ij[:, 1]
    ok_j = d_ji[:, 0] < ratio * ratio * d_ji[:, 1]
    j = torch.arange(len(tj), device=tj.device)
    keep = ok_j & ok_i[nn_ji] & (nn_ij[nn_ji] == j)
    pairs = torch.stack([nn_ji[keep], j[keep]]).cpu().numpy().astype(np.int32)
    return pairs[0], pairs[1]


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
    finite = np.isfinite(pi).all(axis=1) & np.isfinite(pj).all(axis=1)
    if int(np.sum(finite)) < 8:
        return None
    pi = pi[finite]
    pj = pj[finite]
    thresh_norm = math.tan(math.radians(angular_thresh_deg))

    E: np.ndarray | None = None
    try:
        E, _mask = cv2.findEssentialMat(
            pi, pj, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999, threshold=thresh_norm
        )
    except cv2.error:
        # OpenCV 5.x solvePoly can assert on degenerate 5-point RANSAC samples; fall back to 8-pt FM_RANSAC.
        try:
            F, _mask = cv2.findFundamentalMat(
                pi, pj, method=cv2.FM_RANSAC, ransacReprojThreshold=thresh_norm, confidence=0.999
            )
            if F is not None and F.shape == (3, 3):
                U, _, Vt = np.linalg.svd(F)
                if np.linalg.det(U @ Vt) < 0:
                    Vt = -Vt
                E = U @ np.diag([1.0, 1.0, 0.0]) @ Vt
        except cv2.error:
            return None
    if E is None or E.shape[0] < 3:
        return None
    if E.shape[0] > 3:
        E = E[:3, :]

    try:
        _n_in, R, t, _pm = cv2.recoverPose(E, pi, pj, focal=1.0, pp=(0.0, 0.0))
    except cv2.error:
        return None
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


def build_multiview_tracks(
    edges: list[PairwiseEdge],
    *,
    min_track_len: int = 2,
) -> list[list[tuple[int, int, float, float]]]:
    """Merge pairwise inlier matches into multi-view tracks (connected components of the match graph).

    Returns list of tracks, each a list of ``(kf_pos, lens_id, u, v)``.
    Drops tracks containing duplicate observations from the same ``(kf_pos, lens_id)``.
    """
    edges = [e for e in edges if len(e.inlier_kp_i)]
    if not edges:
        return []
    stride = 1 + max(int(max(e.inlier_kp_i.max(), e.inlier_kp_j.max())) for e in edges)
    # Interleave both ends of every match so that nodes are numbered by first appearance.
    keys, uvs = [], []
    for e in edges:
        ends = [(2 * kf + e.lens_id) * stride + np.asarray(kp, dtype=np.int64) for kf, kp in ((e.kf_i, e.inlier_kp_i), (e.kf_j, e.inlier_kp_j))]
        keys.append(np.stack(ends, axis=1).ravel())
        uvs.append(np.stack([e.uv_i, e.uv_j], axis=1).reshape(-1, 2))
    key = np.concatenate(keys)
    node_key, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    n = len(node_key)
    graph = coo_matrix((np.ones(len(key) // 2, dtype=np.int8), (inverse[::2], inverse[1::2])), shape=(n, n))
    n_tracks, label = connected_components(graph, directed=False)

    cam, uv = node_key // stride, np.concatenate(uvs)[first]
    track_first = np.full(n_tracks, len(key), dtype=np.int64)
    np.minimum.at(track_first, label, first)
    order = np.lexsort((first, track_first[label]))
    label, cam, uv = label[order], cam[order], uv[order].astype(np.float64)
    start = np.flatnonzero(np.r_[True, label[1:] != label[:-1]])
    end = np.r_[start[1:], n]
    by_cam = np.lexsort((cam, label))
    same = (label[by_cam][1:] == label[by_cam][:-1]) & (cam[by_cam][1:] == cam[by_cam][:-1])
    collides = np.zeros(n_tracks, dtype=bool)
    collides[label[by_cam][1:][same]] = True

    obs = list(zip((cam // 2).tolist(), (cam % 2).tolist(), uv[:, 0].tolist(), uv[:, 1].tolist()))
    return [
        obs[a:b]
        for a, b, bad in zip(start.tolist(), end.tolist(), collides[label[start]].tolist())
        if not bad and b - a >= min_track_len
    ]


def select_stratified_tracks(
    all_tracks: list[list[tuple[int, int, float, float]]],
    n_cams: int,
    *,
    max_tracks: int = 8000,
    min_obs_per_cam: int = 40,
) -> list[list[tuple[int, int, float, float]]]:
    """Select up to *max_tracks* longest tracks while guaranteeing balanced coverage per keyframe."""
    if not all_tracks or max_tracks <= 0:
        return []
    ordered = sorted(all_tracks, key=len, reverse=True)
    counts = [0] * max(0, int(n_cams))
    chosen: list[list[tuple[int, int, float, float]]] = []
    chosen_idx: set[int] = set()

    # Pass 1: prioritize tracks touching under-observed keyframes.
    for idx, tr in enumerate(ordered):
        if len(chosen) >= max_tracks:
            break
        if any(0 <= int(kf) < n_cams and counts[int(kf)] < min_obs_per_cam for kf, _lid, _u, _v in tr):
            chosen.append(tr)
            chosen_idx.add(idx)
            for kf, _lid, _u, _v in tr:
                ki = int(kf)
                if 0 <= ki < n_cams:
                    counts[ki] += 1

    # Pass 2: fill remaining budget with longest remaining tracks.
    if len(chosen) < max_tracks:
        for idx, tr in enumerate(ordered):
            if len(chosen) >= max_tracks:
                break
            if idx not in chosen_idx:
                chosen.append(tr)
    return chosen


def select_balanced_tracks(
    all_tracks: list[list[tuple[int, int, float, float]]],
    max_tracks: int,
) -> list[list[tuple[int, int, float, float]]]:
    """Cap *all_tracks* fairly across every ``(first keyframe, lens)`` bucket, longest tracks first.

    Tracks arrive grouped by lens and time, so a plain ``[:max_tracks]`` slice drops the whole
    top lens and the end of long flights.
    """
    if max_tracks <= 0:
        return []
    if len(all_tracks) <= max_tracks:
        return list(all_tracks)
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, tr in enumerate(all_tracks):
        kf, lens = min((int(o[0]), int(o[1])) for o in tr)
        buckets.setdefault((kf, lens), []).append(idx)
    ranked: list[tuple[int, int, int]] = []
    for idxs in buckets.values():
        idxs.sort(key=lambda i: (-len(all_tracks[i]), i))
        ranked.extend((rank, -len(all_tracks[i]), i) for rank, i in enumerate(idxs))
    ranked.sort()
    return [all_tracks[i] for _rank, _neg_len, i in ranked[:max_tracks]]


def _kb4_project_np_grid(
    dirs_lens: np.ndarray,
    f_kb: float,
    cx_kb: float,
    cy_kb: float,
    k1: float = 0.0,
    k2: float = 0.0,
    k3: float = 0.0,
    k4: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    x = dirs_lens[..., 0]
    y = dirs_lens[..., 1]
    z = dirs_lens[..., 2]
    r_xy = np.sqrt(x * x + y * y)
    theta = np.arctan2(r_xy, z)
    t2 = theta * theta
    t4 = t2 * t2
    th_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t4 * t2 + k4 * t4 * t4)
    scale = np.where(r_xy > 1e-8, th_d / np.maximum(r_xy, 1e-8), 1.0)
    u = (f_kb * x * scale + cx_kb).astype(np.float32)
    v = (f_kb * y * scale + cy_kb).astype(np.float32)
    return u, v


_HORIZ_R_TOP = np.array(
    [
        [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]],
        [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]],
    ],
    dtype=np.float32,
)


def calibrate_initial_fov_from_equator(
    rgb_pairs: list[tuple[np.ndarray, np.ndarray]],
    r_bot_from_top: np.ndarray,
    *,
    mask_top: np.ndarray | None = None,
    mask_bot: np.ndarray | None = None,
    fov_range: tuple[float, float] = (186.0, 204.0),
) -> tuple[float, float]:
    """Find initial full fisheye FOV [deg] minimizing top-vs-bottom equator shift via phase correlation.

    Returns ``(best_fov_deg, median_abs_dy_px_at_1024)``.
    """
    if not rgb_pairs:
        return 195.0, 0.0
    h0, w0 = rgb_pairs[0][0].shape[:2]
    cx0, cy0 = (w0 - 1) * 0.5, (h0 - 1) * 0.5
    r_bt = np.asarray(r_bot_from_top, dtype=np.float32)

    strip_w, strip_h = 384, 96
    f_pin = (strip_w * 0.5) / math.tan(math.radians(46.0))
    yy, xx = np.mgrid[0:strip_h, 0:strip_w].astype(np.float32)
    dirs_face = np.stack(
        [(xx - (strip_w - 1) * 0.5) / f_pin, (yy - (strip_h - 1) * 0.5) / f_pin, np.ones_like(xx)],
        axis=-1,
    )
    dirs_face /= np.linalg.norm(dirs_face, axis=-1, keepdims=True)
    dirs_top_all = [dirs_face @ _HORIZ_R_TOP[fid] for fid in range(4)]
    dirs_bot_all = [dt @ r_bt.T for dt in dirs_top_all]

    del mask_top, mask_bot  # Phase correlation uses full band MAE + shift robustly.

    def _score_fov(fov_deg: float) -> tuple[float, float]:
        f_kb = (w0 * 0.5) / math.radians(fov_deg * 0.5)
        dys: list[float] = []
        maes: list[float] = []
        for fid in range(4):
            ut, vt = _kb4_project_np_grid(dirs_top_all[fid], f_kb, cx0, cy0)
            ub, vb = _kb4_project_np_grid(dirs_bot_all[fid], f_kb, cx0, cy0)
            for rgb_t, rgb_b in rgb_pairs:
                st = cv2.remap(rgb_t, ut, vt, cv2.INTER_LINEAR)
                sb = cv2.remap(rgb_b, ub, vb, cv2.INTER_LINEAR)
                gt = cv2.cvtColor(st, cv2.COLOR_BGR2GRAY).astype(np.float32)
                gb = cv2.cvtColor(sb, cv2.COLOR_BGR2GRAY).astype(np.float32)
                (_dx, dy), resp = cv2.phaseCorrelate(gt, gb)
                if resp > 0.05:
                    dys.append(abs(float(dy)) * (1024.0 / float(strip_w)))
                maes.append(float(np.mean(np.abs(gt - gb))))
        med_dy = float(np.median(dys)) if dys else 999.0
        mean_mae = float(np.mean(maes)) if maes else 999.0
        return med_dy, mean_mae

    lo, hi = float(fov_range[0]), float(fov_range[1])
    best_fov = 195.0
    best_cost = float("inf")
    best_dy = 999.0
    for fov in np.arange(lo, hi + 0.01, 1.0):
        dy, mae = _score_fov(float(fov))
        cost = dy + 0.1 * mae
        if cost < best_cost:
            best_cost = cost
            best_fov = float(fov)
            best_dy = dy

    for fov in np.arange(max(lo, best_fov - 1.0), min(hi, best_fov + 1.0) + 0.01, 0.25):
        dy, mae = _score_fov(float(fov))
        cost = dy + 0.1 * mae
        if cost < best_cost:
            best_cost = cost
            best_fov = float(fov)
            best_dy = dy

    return round(best_fov, 3), round(best_dy, 3)


def extract_cross_lens_equator_matches(
    rgb_pairs_with_kf: list[tuple[int, np.ndarray, np.ndarray]],
    r_bot_from_top: np.ndarray,
    intr_top: dict[str, float],
    intr_bot: dict[str, float],
    work_res: int,
    *,
    mask_top: np.ndarray | None = None,
    mask_bot: np.ndarray | None = None,
    max_per_kf: int = 80,
    factory_top: FactoryLens | None = None,
    factory_bot: FactoryLens | None = None,
) -> list[tuple[int, float, float, float, float]]:
    """Extract drone-masked cross-lens tie-points ``(kf_pos, u_t, v_t, u_b, v_b)`` in the equator overlap band.

    With factory lenses the images are sampled at raw pixels while the returned points are ideal pixels.
    """
    if not rgb_pairs_with_kf:
        return []
    r_bt = np.asarray(r_bot_from_top, dtype=np.float32)
    h0, w0 = rgb_pairs_with_kf[0][1].shape[:2]
    sx = float(w0) / float(work_res)
    sy = float(h0) / float(work_res)

    mt_s = (
        cv2.resize(mask_top.astype(np.uint8), (w0, h0), interpolation=cv2.INTER_NEAREST) > 0
        if mask_top is not None
        else np.ones((h0, w0), dtype=bool)
    )
    mb_s = (
        cv2.resize(mask_bot.astype(np.uint8), (w0, h0), interpolation=cv2.INTER_NEAREST) > 0
        if mask_bot is not None
        else np.ones((h0, w0), dtype=bool)
    )

    strip_w, strip_h = 512, 160
    f_pin = (strip_w * 0.5) / math.tan(math.radians(46.0))
    yy, xx = np.mgrid[0:strip_h, 0:strip_w].astype(np.float32)
    dirs_face = np.stack(
        [(xx - (strip_w - 1) * 0.5) / f_pin, (yy - (strip_h - 1) * 0.5) / f_pin, np.ones_like(xx)],
        axis=-1,
    )
    dirs_face /= np.linalg.norm(dirs_face, axis=-1, keepdims=True)

    maps_t: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    maps_b: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    ideal_maps: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for fid in range(4):
        dt = dirs_face @ _HORIZ_R_TOP[fid]
        db = dt @ r_bt.T
        ut, vt = _kb4_project_np_grid(
            dt,
            float(intr_top["f"]) * sx,
            scale_principal_point(intr_top["cx"], sx),
            scale_principal_point(intr_top["cy"], sy),
            float(intr_top.get("k1", 0.0)),
            float(intr_top.get("k2", 0.0)),
            float(intr_top.get("k3", 0.0)),
            float(intr_top.get("k4", 0.0)),
        )
        ub, vb = _kb4_project_np_grid(
            db,
            float(intr_bot["f"]) * sx,
            scale_principal_point(intr_bot["cx"], sx),
            scale_principal_point(intr_bot["cy"], sy),
            float(intr_bot.get("k1", 0.0)),
            float(intr_bot.get("k2", 0.0)),
            float(intr_bot.get("k3", 0.0)),
            float(intr_bot.get("k4", 0.0)),
        )
        ideal_maps.append((ut, vt, ub, vb))
        if factory_top is not None:
            ut, vt = (m.astype(np.float32) for m in factory_top.ideal_to_raw(ut, vt, w0))
        if factory_bot is not None:
            ub, vb = (m.astype(np.float32) for m in factory_bot.ideal_to_raw(ub, vb, w0))
        uti = np.clip(np.rint(ut).astype(np.int32), 0, w0 - 1)
        vti = np.clip(np.rint(vt).astype(np.int32), 0, h0 - 1)
        ubi = np.clip(np.rint(ub).astype(np.int32), 0, w0 - 1)
        vbi = np.clip(np.rint(vb).astype(np.int32), 0, h0 - 1)
        valid_t = mt_s[vti, uti] & (ut >= 0) & (ut < w0) & (vt >= 0) & (vt < h0)
        valid_b = mb_s[vbi, ubi] & (ub >= 0) & (ub < w0) & (vb >= 0) & (vb < h0)
        maps_t.append((ut, vt, valid_t))
        maps_b.append((ub, vb, valid_b))

    sift = cv2.SIFT_create(nfeatures=400)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches: list[tuple[int, float, float, float, float, float, float]] = []

    for kf_pos, rgb_t, rgb_b in rgb_pairs_with_kf:
        kf_items: list[tuple[int, float, float, float, float, float, float]] = []
        for fid in range(4):
            ut, vt, vmt = maps_t[fid]
            ub, vb, vmb = maps_b[fid]
            st = cv2.remap(rgb_t, ut, vt, cv2.INTER_LINEAR)
            sb = cv2.remap(rgb_b, ub, vb, cv2.INTER_LINEAR)
            gt = cv2.cvtColor(st, cv2.COLOR_BGR2GRAY)
            gb = cv2.cvtColor(sb, cv2.COLOR_BGR2GRAY)
            k1, d1 = sift.detectAndCompute(gt, (vmt.astype(np.uint8) * 255))
            k2, d2 = sift.detectAndCompute(gb, (vmb.astype(np.uint8) * 255))
            if not k1 or not k2 or d1 is None or d2 is None or len(k1) < 5 or len(k2) < 5:
                continue
            d1f = d1.astype(np.float32)
            d1f /= np.maximum(d1f.sum(axis=1, keepdims=True), 1e-7)
            d1r = np.sqrt(d1f)
            d2f = d2.astype(np.float32)
            d2f /= np.maximum(d2f.sum(axis=1, keepdims=True), 1e-7)
            d2r = np.sqrt(d2f)
            m12 = bf.knnMatch(d1r, d2r, k=2)
            best12 = {p[0].queryIdx: p[0].trainIdx for p in m12 if len(p) == 2 and p[0].distance < 0.72 * p[1].distance}
            m21 = bf.knnMatch(d2r, d1r, k=2)
            for p in m21:
                if len(p) == 2 and p[0].distance < 0.72 * p[1].distance:
                    q2, t1 = p[0].queryIdx, p[0].trainIdx
                    if best12.get(t1) != q2:
                        continue
                    x1, y1 = k1[t1].pt
                    x2, y2 = k2[q2].pt
                    xi1, yi1 = int(np.clip(round(x1), 0, strip_w - 1)), int(np.clip(round(y1), 0, strip_h - 1))
                    xi2, yi2 = int(np.clip(round(x2), 0, strip_w - 1)), int(np.clip(round(y2), 0, strip_h - 1))
                    if not (vmt[yi1, xi1] and vmb[yi2, xi2]):
                        continue
                    uti_f, vti_f, ubi_f, vbi_f = ideal_maps[fid]
                    ut_w = scale_principal_point(uti_f[yi1, xi1], 1.0 / sx)
                    vt_w = scale_principal_point(vti_f[yi1, xi1], 1.0 / sy)
                    ub_w = scale_principal_point(ubi_f[yi2, xi2], 1.0 / sx)
                    vb_w = scale_principal_point(vbi_f[yi2, xi2], 1.0 / sy)
                    kf_items.append((int(kf_pos), ut_w, vt_w, ub_w, vb_w, x2 - x1, y2 - y1))
        if kf_items:
            raw_matches.extend(kf_items[:max_per_kf])

    if len(raw_matches) < 6:
        return [(a, b, c, d, e) for a, b, c, d, e, _dx, _dy in raw_matches]

    dxs = np.array([m[5] for m in raw_matches], dtype=np.float64)
    dys = np.array([m[6] for m in raw_matches], dtype=np.float64)
    mdx, mdy = float(np.median(dxs)), float(np.median(dys))
    kept: list[tuple[int, float, float, float, float]] = []
    for a, b, c, d, e, dx, dy in raw_matches:
        if abs(dx - mdx) < 12.0 and abs(dy - mdy) < 12.0:
            kept.append((a, b, c, d, e))
    return kept


def compute_single_lens_sampson_report(
    manifest_path: Path | str,
    poses_path: Path | str,
    *,
    max_pairs_per_crop: int = 10,
    work_res: int = 1024,
    drone_mask_path: Path | str | None = None,
) -> dict[str, Any]:
    """Independent SIFT Sampson epipolar check across all 10 unstitched single-lens crops."""
    from d2m.gs.single_lens_crops import CROP_LENS_IDS, CROP_NAMES, StreamingSingleLensCropDataset

    ds = StreamingSingleLensCropDataset(
        manifest_path,
        None,
        poses_path,
        work_res=work_res,
        use_drone_mask=True,
        drone_mask_path=drone_mask_path,
        max_cache_items=240,
    )
    n_kfs = len(ds._frame_indices)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    K = ds.K.astype(np.float64)
    Kinv = np.linalg.inv(K)

    step_kf = 2 if n_kfs >= 6 else 1
    stride = max(1, (n_kfs - step_kf) // max(1, max_pairs_per_crop))
    pair_kfs = list(range(0, max(1, n_kfs - step_kf), stride))[:max_pairs_per_crop]
    pairs = [(kf, min(kf + step_kf, n_kfs - 1)) for kf in pair_kfs]
    pairs = [(a, b) for a, b in pairs if b > a]

    def crop_features(kf: int) -> list[tuple[Any, Any]]:
        sift = cv2.SIFT_create(nfeatures=1200)
        return [
            sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), ds._crop_masks_np[cid].astype(np.uint8) * 255)
            for cid, rgb in ds._render_keyframe_crops(kf)
        ]

    def crop_w2c(kf: int, cid: int) -> np.ndarray:
        lens_w2c = (ds.cameras.w2c_top if CROP_LENS_IDS[cid] == 0 else ds.cameras.w2c_bot)[kf].astype(np.float64)
        out = np.eye(4)
        out[:3] = ds._R_crops[cid].astype(np.float64) @ lens_w2c[:3]
        return out

    used = sorted({kf for pair in pairs for kf in pair})
    with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 4))) as pool:
        features = dict(zip(used, pool.map(crop_features, used)))

    per_crop: dict[str, dict[str, Any]] = {}
    all_pair_meds: list[float] = []
    all_pair_p90s: list[float] = []

    for cid in range(10):
        cname = CROP_NAMES[cid]
        meds: list[float] = []
        p90s: list[float] = []
        for kf, kf2 in pairs:
            k1, d1 = features[kf][cid]
            k2, d2 = features[kf2][cid]
            if d1 is None or d2 is None or len(d1) < 20 or len(d2) < 20:
                continue
            ms = bf.knnMatch(d1, d2, k=2)
            good = [p[0] for p in ms if len(p) == 2 and p[0].distance < 0.72 * p[1].distance]
            if len(good) < 15:
                continue
            p1 = np.array([k1[m.queryIdx].pt for m in good], dtype=np.float64)
            p2 = np.array([k2[m.trainIdx].pt for m in good], dtype=np.float64)
            T1, T2 = crop_w2c(kf, cid), crop_w2c(kf2, cid)
            T21 = T2 @ np.linalg.inv(T1)
            R, t = T21[:3, :3], T21[:3, 3]
            if np.linalg.norm(t) < 0.05:
                continue
            tx = np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])
            F = Kinv.T @ (tx @ R) @ Kinv
            p1h = np.hstack([p1, np.ones((len(p1), 1))])
            p2h = np.hstack([p2, np.ones((len(p2), 1))])
            Fp1 = (F @ p1h.T).T
            FTp2 = (F.T @ p2h.T).T
            num = np.abs(np.sum(p2h * Fp1, axis=1))
            den = np.sqrt(Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2 + FTp2[:, 0] ** 2 + FTp2[:, 1] ** 2 + 1e-12)
            err = num / den
            _, inl = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.5, 0.999)
            if inl is not None and int(inl.sum()) >= 10:
                inl_b = inl.ravel().astype(bool)
                meds.append(float(np.median(err[inl_b])))
                p90s.append(float(np.percentile(err[inl_b], 90)))
        if meds:
            cm = float(np.median(meds))
            cp = float(np.median(p90s))
            per_crop[cname] = {"pairs": len(meds), "median_px": round(cm, 4), "p90_px": round(cp, 4)}
            all_pair_meds.append(cm)
            all_pair_p90s.append(cp)

    return {
        "median_px": round(float(np.median(all_pair_meds)), 4) if all_pair_meds else None,
        "p90_px": round(float(np.median(all_pair_p90s)), 4) if all_pair_p90s else None,
        "per_crop": per_crop,
    }
