"""Persist live SE(3) pose refinement beyond the training loop (prune, polish, held-out eval).

A *pose state* is ``{"key_to_idx": {(kf_pos, lens_id): row}, "deltas": [N, 6] tensor}`` where each
row is the physical-lens tangent ``(omega, trans)`` left-multiplied onto the lens w2c matrix.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np
import torch

LensKey = tuple[int, int]

POSE_REFINEMENT_FILE = "pose_refinement.npz"


def se3_delta_matrix(delta6: np.ndarray) -> np.ndarray:
    """Return the ``[4, 4]`` matrix equal to ``trainer._apply_se3_delta(eye(4), delta6)``."""
    d = np.asarray(delta6, dtype=np.float64).reshape(6)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = cv2.Rodrigues(d[:3])[0]
    out[:3, 3] = d[3:]
    return out


def _base_w2c(cameras: Any, key: LensKey) -> np.ndarray:
    return np.asarray((cameras.w2c_top if key[1] == 0 else cameras.w2c_bot)[key[0]], dtype=np.float64)


def build_refined_lens_w2c(
    cameras: Any,
    state: dict[str, Any],
    *,
    interpolate_kfs: list[int] | None = None,
) -> dict[LensKey, np.ndarray]:
    """Return refined lens w2c matrices for every key in *state* plus *interpolate_kfs*.

    Keyframes in *interpolate_kfs* that were never optimized (e.g. held-out views) get the world-frame
    correction interpolated between their nearest refined neighbours on the same lens, so no
    held-out pixel ever influences its own pose.
    """
    deltas = state["deltas"].detach().cpu().numpy()
    out: dict[LensKey, np.ndarray] = {}
    # World-frame correction per refined view: rotation vector and camera-centre shift.
    corr: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {0: {}, 1: {}}
    for key, row in state["key_to_idx"].items():
        k: LensKey = (int(key[0]), int(key[1]))
        base = _base_w2c(cameras, k)
        new = se3_delta_matrix(deltas[row]) @ base
        out[k] = new.astype(np.float32)
        r_old, r_new = base[:3, :3], new[:3, :3]
        rot_w = cv2.Rodrigues(r_new.T @ r_old)[0].ravel()
        dc = -(r_new.T @ new[:3, 3]) + (r_old.T @ base[:3, 3])
        corr[k[1]][k[0]] = (rot_w, dc)

    for lid in (0, 1):
        known = sorted(corr[lid])
        if not known:
            continue
        rots = np.stack([corr[lid][k][0] for k in known])
        shifts = np.stack([corr[lid][k][1] for k in known])
        for kf in interpolate_kfs or []:
            key = (int(kf), lid)
            if key in out:
                continue
            rv = np.array([np.interp(kf, known, rots[:, a]) for a in range(3)])
            dc = np.array([np.interp(kf, known, shifts[:, a]) for a in range(3)])
            base = _base_w2c(cameras, key)
            r_old = base[:3, :3]
            c_new = -(r_old.T @ base[:3, 3]) + dc
            r_new = r_old @ cv2.Rodrigues(rv)[0].T
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :3] = r_new
            mat[:3, 3] = -(r_new @ c_new)
            out[key] = mat.astype(np.float32)
    return out


def merge_chunk_pose_states(
    states: list[dict[str, Any] | None],
    core_kfs_per_chunk: list[list[int]],
) -> dict[str, Any] | None:
    """Merge per-chunk states, taking each keyframe from the chunk that owns it as a core frame."""
    key_to_idx: dict[LensKey, int] = {}
    rows: list[torch.Tensor] = []
    for state, core in zip(states, core_kfs_per_chunk):
        if state is None:
            continue
        core_set = {int(k) for k in core}
        for key, row in state["key_to_idx"].items():
            if int(key[0]) in core_set:
                key_to_idx[(int(key[0]), int(key[1]))] = len(rows)
                rows.append(state["deltas"][row].detach().cpu().float())
    if not rows:
        return None
    return {"key_to_idx": key_to_idx, "deltas": torch.stack(rows)}


def save_pose_state(run_dir: Path | str, state: dict[str, Any] | None, cameras: Any) -> Path | None:
    """Write *state* next to ``splat.ply``; with no state, drop any stale file from an earlier run.

    The unrefined w2c matrices are stored too, so loading can reject a different pose solve.
    """
    path = Path(run_dir) / POSE_REFINEMENT_FILE
    if state is None or not state["key_to_idx"]:
        path.unlink(missing_ok=True)
        return None
    items = sorted((int(kf), int(lens), int(row)) for (kf, lens), row in state["key_to_idx"].items())
    kf_pos = np.array([i[0] for i in items], dtype=np.int32)
    np.savez_compressed(
        path,
        kf_pos=kf_pos,
        lens_id=np.array([i[1] for i in items], dtype=np.int32),
        frame_idx=np.asarray(cameras.frame_idx)[kf_pos].astype(np.int32),
        deltas=state["deltas"].detach().cpu().float().numpy()[[i[2] for i in items]],
        base_w2c=np.stack([_base_w2c(cameras, (i[0], i[1])) for i in items]).astype(np.float32),
    )
    return path


def load_pose_state(path: Path | str, cameras: Any) -> dict[str, Any]:
    """Read a saved pose state, raising ``ValueError`` if it belongs to a different pose solve."""
    with np.load(path) as data:
        kf_pos, lens_id, frame_idx, deltas, base = (
            data[k] for k in ("kf_pos", "lens_id", "frame_idx", "deltas", "base_w2c")
        )
    cam_frames = np.asarray(cameras.frame_idx)
    keys: list[LensKey] = [(int(k), int(lens)) for k, lens in zip(kf_pos, lens_id)]
    matches = (
        int(kf_pos.max()) < len(cam_frames)
        and np.array_equal(cam_frames[kf_pos], frame_idx)
        and np.allclose(np.stack([_base_w2c(cameras, k) for k in keys]), base, atol=1e-5)
    )
    if not matches:
        raise ValueError(
            f"{path} was trained on a different pose solve than the given --poses. "
            "Use the poses.json from that training run, or pass --no-refined-poses."
        )
    return {"key_to_idx": {k: i for i, k in enumerate(keys)}, "deltas": torch.from_numpy(deltas)}


def apply_saved_pose_state(dataset: Any, run_dir: Path | str) -> dict[str, Any] | None:
    """Make *dataset* serve the refined poses saved in *run_dir*; return them, or None if absent."""
    path = Path(run_dir) / POSE_REFINEMENT_FILE
    if not path.is_file():
        return None
    if not hasattr(dataset, "set_pose_refinement"):
        print(f"[Poses] Ignoring {path}: refined poses apply to --camera-mode single_lens only.", flush=True)
        return None
    state = load_pose_state(path, dataset.cameras)
    dataset.set_pose_refinement(state)
    print(f"[Poses] Using {len(state['key_to_idx'])} refined lens poses from {path}", flush=True)
    return state


def summarize_pose_state(state: dict[str, Any] | None) -> dict[str, Any]:
    """JSON-safe magnitude statistics for run summaries."""
    if state is None or not state["key_to_idx"]:
        return {"persisted": False, "views": 0}
    d = state["deltas"].detach().cpu().float()
    rot = torch.rad2deg(torch.linalg.norm(d[:, :3], dim=-1))
    trans = torch.linalg.norm(d[:, 3:], dim=-1) * 100.0
    return {
        "persisted": True,
        "views": int(d.shape[0]),
        "rot_deg_median": round(float(rot.median()), 5),
        "rot_deg_max": round(float(rot.max()), 5),
        "trans_cm_median": round(float(trans.median()), 4),
        "trans_cm_max": round(float(trans.max()), 4),
    }
