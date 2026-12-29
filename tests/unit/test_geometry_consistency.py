"""Regression tests: pixel-centre convention, balanced dense landmarks, persisted pose refinement."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2  # type: ignore
import numpy as np
import pytest
import torch

from d2m.gs.pose_refine import (
    build_refined_lens_w2c,
    load_pose_state,
    merge_chunk_pose_states,
    save_pose_state,
    se3_delta_matrix,
    summarize_pose_state,
)
from d2m.pose.features import select_balanced_tracks
from d2m.pose.rig import scale_principal_point


def _cams(n: int = 7) -> SimpleNamespace:
    rng = np.random.default_rng(3)
    mats = np.repeat(np.eye(4)[None], n, axis=0)
    for i in range(n):
        mats[i, :3, :3] = cv2.Rodrigues(rng.normal(size=3))[0]
        mats[i, :3, 3] = rng.normal(size=3)
    return SimpleNamespace(frame_idx=np.arange(n, dtype=np.int32) * 5, w2c_top=mats.astype(np.float32), w2c_bot=mats[::-1].astype(np.float32))


def _center(w2c: np.ndarray) -> np.ndarray:
    return -(w2c[:3, :3].T @ w2c[:3, 3])


@pytest.mark.parametrize("scale", [1024 / 3840, 0.25, 0.75, 3.0])
def test_scale_principal_point_matches_opencv_resize(scale: float) -> None:
    n = 960
    x = np.arange(n, dtype=np.float32)
    ramp = np.repeat(x[None, :], n, axis=0)
    m = int(n * scale)
    out = cv2.resize(ramp, (m, m), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    c = 100.0
    # Fit value -> column on the interior (averages out INTER_AREA ripple at non-integer ratios).
    cols = np.arange(8, m - 8)
    slope, offset = np.polyfit(out[0, 8:-8], cols, 1)
    col = slope * c + offset
    assert scale_principal_point(c, scale) == pytest.approx(col, abs=1e-2)
    assert scale_principal_point(scale_principal_point(c, scale), 1.0 / scale) == pytest.approx(c)


def test_balanced_tracks_cover_both_lenses_and_whole_flight() -> None:
    # Same arrival order as pose_solve: whole bottom lens first, then top; time ascending.
    tracks = [
        [(kf + s, lens, 0.0, 0.0) for s in range(2 + i % 3)]
        for lens in (1, 0) for kf in range(50) for i in range(30)
    ]
    sel = select_balanced_tracks(tracks, 1000)
    assert len(sel) == 1000
    counts = np.zeros((2, 50), dtype=int)
    for tr in sel:
        counts[tr[0][1], tr[0][0]] += 1
    assert counts.min() == counts.max() == 10
    assert all(len(tr) == 4 for tr in sel)  # longest tracks win inside each bucket
    assert select_balanced_tracks(tracks, len(tracks)) == tracks
    assert select_balanced_tracks(tracks, 0) == []


def test_balanced_tracks_redistribute_unused_budget() -> None:
    tracks = [[(0, 1, 0.0, 0.0), (1, 1, 0.0, 0.0)]] * 100 + [[(5, 0, 0.0, 0.0), (6, 0, 0.0, 0.0)]] * 3
    sel = select_balanced_tracks(tracks, 50)
    assert len(sel) == 50
    assert sum(tr[0][1] == 0 for tr in sel) == 3


def test_refined_poses_and_heldout_interpolation() -> None:
    cams = _cams()
    # Identical world-frame correction on kf 2 and 4 must be reproduced on held-out kf 3.
    shift, rot = np.array([0.03, -0.02, 0.01]), cv2.Rodrigues(np.array([0.0, 0.002, 0.001]))[0]
    key_to_idx, deltas = {}, []
    for kf in (2, 4):
        base = cams.w2c_top[kf].astype(np.float64)
        new = np.eye(4)
        new[:3, :3] = base[:3, :3] @ rot.T
        new[:3, 3] = -(new[:3, :3] @ (_center(base) + shift))
        d = new @ np.linalg.inv(base)
        key_to_idx[(kf, 0)] = len(deltas)
        deltas.append(np.concatenate([cv2.Rodrigues(d[:3, :3])[0].ravel(), d[:3, 3]]))
    state = {"key_to_idx": key_to_idx, "deltas": torch.tensor(np.array(deltas), dtype=torch.float32)}
    out = build_refined_lens_w2c(cams, state, interpolate_kfs=[3])
    assert set(out) == {(2, 0), (4, 0), (3, 0)}
    for kf in (2, 3, 4):
        np.testing.assert_allclose(_center(out[(kf, 0)]), _center(cams.w2c_top[kf]) + shift, atol=1e-5)
        np.testing.assert_allclose(out[(kf, 0)][:3, :3], cams.w2c_top[kf][:3, :3] @ rot.T, atol=1e-5)
    stats = summarize_pose_state(state)
    assert stats["persisted"] and stats["views"] == 2


def test_chunk_pose_merge_uses_owning_chunk() -> None:
    def st(kfs: list[int], v: float) -> dict:
        return {"key_to_idx": {(k, 0): i for i, k in enumerate(kfs)}, "deltas": torch.full((len(kfs), 6), v)}

    merged = merge_chunk_pose_states([st([0, 1, 2], 1.0), None, st([1, 2, 3], 2.0)], [[0, 1], [], [2, 3]])
    assert merged is not None
    got = {k: float(merged["deltas"][i, 0]) for k, i in merged["key_to_idx"].items()}
    assert got == {(0, 0): 1.0, (1, 0): 1.0, (2, 0): 2.0, (3, 0): 2.0}
    assert merge_chunk_pose_states([None], [[0]]) is None


def test_pose_state_file_roundtrip_and_mismatch(tmp_path: Path) -> None:
    cams = _cams()
    deltas = torch.arange(18, dtype=torch.float32).reshape(3, 6) * 1e-3
    state = {"key_to_idx": {(4, 0): 0, (2, 1): 1, (2, 0): 2}, "deltas": deltas}
    path = save_pose_state(tmp_path, state, cams)
    assert path is not None
    loaded = load_pose_state(path, cams)
    assert set(loaded["key_to_idx"]) == set(state["key_to_idx"])
    for key, row in state["key_to_idx"].items():
        assert torch.equal(loaded["deltas"][loaded["key_to_idx"][key]], deltas[row])

    other = _cams()
    other.w2c_top[4, 0, 3] += 0.01  # a different pose solve must be rejected, not silently mixed
    with pytest.raises(ValueError, match="different pose solve"):
        load_pose_state(path, other)

    # Retraining into the same directory without refinement must not leave the old file behind.
    assert save_pose_state(tmp_path, None, cams) is None
    assert not path.exists()


def test_se3_delta_matches_trainer() -> None:
    pytest.importorskip("gsplat")
    from d2m.gs.trainer import _apply_se3_delta

    d = np.array([0.01, -0.02, 0.005, 0.1, 0.2, -0.3])
    ref = _apply_se3_delta(torch.eye(4).unsqueeze(0), torch.tensor(d, dtype=torch.float32))[0].numpy()
    np.testing.assert_allclose(se3_delta_matrix(d), ref, atol=1e-6)


@pytest.mark.cuda
@pytest.mark.parametrize("camera_model", ["pinhole", "fisheye"])
def test_rendered_centroid_matches_repo_pixel_convention(camera_model: str) -> None:
    pytest.importorskip("gsplat")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from d2m.gs.rasterizer import render_fisheye

    dev = torch.device("cuda:0")
    size, c = 257, 128.0  # a point on the optical axis belongs exactly on pixel index 128
    K = torch.tensor([[[150.0, 0.0, c], [0.0, 150.0, c], [0.0, 0.0, 1.0]]], device=dev)
    _rgb, alpha, _d, _m = render_fisheye(
        torch.tensor([[0.0, 0.0, 2.0]], device=dev), torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev),
        torch.full((1, 3), 0.05, device=dev), torch.tensor([0.99], device=dev),
        torch.ones((1, 1, 3), device=dev), torch.eye(4, device=dev).unsqueeze(0), K, size, size,
        sh_degree=0, camera_model=camera_model,
    )
    idx = torch.arange(size, device=dev, dtype=torch.float32)
    w = alpha.sum()
    assert float((alpha.sum(0) * idx).sum() / w) == pytest.approx(c, abs=0.02)
    assert float((alpha.sum(1) * idx).sum() / w) == pytest.approx(c, abs=0.02)
