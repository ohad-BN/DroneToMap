"""Standard 3DGS exporters: binary .ply, compact 32B .splat, and path.json (M4.P4.2)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from d2m.gs.init_points import GaussianModel
from d2m.gs.rasterizer import SH_C0
from d2m.osv.schema import OSVManifest
from d2m.pose.schema import PoseRigManifest, load_pose_manifest


def _filter_model_arrays(model: GaussianModel, min_opacity: float = 0.02) -> dict[str, np.ndarray]:
    """Detach GaussianModel arrays to CPU float32 and drop non-finite or low-opacity Gaussians."""
    with torch.no_grad():
        means_t = model.means.detach().cpu().float()
        quats_t = model.activated_quats().detach().cpu().float()
        scales_log_t = torch.clamp(model.scales.detach().cpu().float(), min=-12.0, max=4.0)
        scales_lin_t = torch.exp(scales_log_t)
        opa_logit_t = model.opacities.detach().cpu().float()
        opa_lin_t = torch.sigmoid(opa_logit_t)
        sh0_t = model.sh0.detach().cpu().float()
        shN_t = model.shN.detach().cpu().float()

        finite = (
            torch.isfinite(means_t).all(dim=1)
            & torch.isfinite(quats_t).all(dim=1)
            & torch.isfinite(scales_log_t).all(dim=1)
            & torch.isfinite(opa_logit_t)
            & torch.isfinite(sh0_t.reshape(sh0_t.shape[0], -1)).all(dim=1)
            & (
                torch.isfinite(shN_t.reshape(shN_t.shape[0], -1)).all(dim=1)
                if shN_t.shape[1] > 0
                else torch.ones(means_t.shape[0], dtype=torch.bool)
            )
        )
        keep = finite & (opa_lin_t >= float(min_opacity))

    return {
        "means": means_t[keep].numpy().astype(np.float32),
        "quats": quats_t[keep].numpy().astype(np.float32),
        "scales_log": scales_log_t[keep].numpy().astype(np.float32),
        "scales_lin": scales_lin_t[keep].numpy().astype(np.float32),
        "opacities_logit": opa_logit_t[keep].numpy().astype(np.float32),
        "opacities_lin": opa_lin_t[keep].numpy().astype(np.float32),
        "sh0": sh0_t[keep].numpy().astype(np.float32),
        "shN": shN_t[keep].numpy().astype(np.float32),
    }


def export_ply(
    model: GaussianModel,
    out_path: Path | str,
    *,
    min_opacity: float = 0.02,
) -> dict[str, Any]:
    """Write standard binary little-endian 3DGS ``.ply`` (SuperSplat / LichtFeld / Inria compatible)."""
    arrs = _filter_model_arrays(model, min_opacity=min_opacity)
    m = int(arrs["means"].shape[0])
    f_dc = arrs["sh0"].reshape(m, 3)
    # Channel-major f_rest layout expected by standard 3DGS viewers: [R0..Rk, G0..Gk, B0..Bk].
    f_rest = arrs["shN"].transpose(0, 2, 1).reshape(m, -1) if arrs["shN"].shape[1] > 0 else np.zeros((m, 0), dtype=np.float32)
    normals = np.zeros((m, 3), dtype=np.float32)
    opa_col = arrs["opacities_logit"].reshape(m, 1)

    data = np.concatenate(
        [arrs["means"], normals, f_dc, f_rest, opa_col, arrs["scales_log"], arrs["quats"]],
        axis=1,
    ).astype("<f4", copy=False)

    prop_names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {m}",
        *[f"property float {name}" for name in prop_names],
        "end_header",
    ]
    header_bytes = ("\n".join(header_lines) + "\n").encode("ascii")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        fh.write(header_bytes)
        fh.write(np.ascontiguousarray(data).tobytes())

    return {
        "path": str(out),
        "num_gaussians": m,
        "size_bytes": int(out.stat().st_size),
        "sh_degree": int(model.sh_degree),
    }


def export_splat(
    model: GaussianModel,
    out_path: Path | str,
    *,
    min_opacity: float = 0.02,
) -> dict[str, Any]:
    """Write compact 32-byte/Gaussian ``.splat`` sorted descending by ``scale.prod() * opacity``."""
    arrs = _filter_model_arrays(model, min_opacity=min_opacity)
    m = int(arrs["means"].shape[0])

    if m > 0:
        importance = np.prod(arrs["scales_lin"], axis=1) * arrs["opacities_lin"]
        order = np.argsort(-importance, kind="mergesort")
        pos = arrs["means"][order].astype("<f4")
        scale = arrs["scales_lin"][order].astype("<f4")
        rgb_01 = np.clip(arrs["sh0"][order, 0, :] * SH_C0 + 0.5, 0.0, 1.0)
        alpha_01 = np.clip(arrs["opacities_lin"][order], 0.0, 1.0)
        rgba = np.empty((m, 4), dtype=np.uint8)
        rgba[:, :3] = np.clip(np.round(rgb_01 * 255.0), 0.0, 255.0).astype(np.uint8)
        rgba[:, 3] = np.clip(np.round(alpha_01 * 255.0), 0.0, 255.0).astype(np.uint8)
        rot = np.clip(np.round(arrs["quats"][order] * 128.0 + 128.0), 0.0, 255.0).astype(np.uint8)
    else:
        pos = np.zeros((0, 3), dtype="<f4")
        scale = np.zeros((0, 3), dtype="<f4")
        rgba = np.zeros((0, 4), dtype=np.uint8)
        rot = np.zeros((0, 4), dtype=np.uint8)

    splat_dtype = np.dtype(
        [
            ("pos", "<f4", (3,)),
            ("scale", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("rot", "u1", (4,)),
        ]
    )
    records = np.empty(m, dtype=splat_dtype)
    if m > 0:
        records["pos"] = pos
        records["scale"] = scale
        records["rgba"] = rgba
        records["rot"] = rot

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(records.tobytes())

    return {
        "path": str(out),
        "num_gaussians": m,
        "size_bytes": int(out.stat().st_size),
    }


def export_path_json(
    pose_manifest: PoseRigManifest | Path | str,
    out_path: Path | str,
) -> dict[str, Any]:
    """Export camera flight trajectory ``path.json`` for the M8 3D route line & follow camera."""
    pm = (
        pose_manifest
        if isinstance(pose_manifest, PoseRigManifest)
        else load_pose_manifest(pose_manifest)
    )
    poses = pm.poses
    duration_s = float(poses[-1].t_s - poses[0].t_s) if len(poses) >= 2 else 0.0

    total_length_m = 0.0
    for i in range(1, len(poses)):
        p0 = poses[i - 1].local_pos_m
        p1 = poses[i].local_pos_m
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        dz = p1[2] - p0[2]
        total_length_m += math.sqrt(dx * dx + dy * dy + dz * dz)

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "enu_origin_m": [float(v) for v in pm.enu_origin_m],
        "frame_count": len(poses),
        "duration_s": round(duration_s, 6),
        "total_length_m": round(total_length_m, 4),
        "frames": [
            {
                "frame_idx": int(p.frame_idx),
                "t_s": float(p.t_s),
                "pos": [float(v) for v in p.local_pos_m],
                "quat_wxyz": [float(v) for v in p.att_wxyz],
            }
            for p in poses
        ],
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return payload


def export_frames_index(
    pose_manifest: PoseRigManifest,
    osv_manifest: OSVManifest,
    out_path: Path | str,
) -> list[dict[str, Any]]:
    """Write ``frames_index.json``: the captured frame behind every pose of ``path.json``.

    Contract: ``docs/V2_SIMULATOR_AGENDA.md`` section 4 on ``devohad``. ``quat_wxyz`` rotates drone body to ENU, and
    the image locations are relative to the directory of the extraction manifest.
    """
    images = {kf.frame_idx: kf for kf in osv_manifest.keyframes}
    frames: list[dict[str, Any]] = []
    for p in pose_manifest.poses:
        kf = images.get(p.frame_idx)
        if kf is None or not kf.front_path or not kf.rear_path:
            continue
        frames.append(
            {
                "frame_id": int(p.frame_idx),
                "t_s": float(p.t_s),
                "pos": [float(v) for v in p.local_pos_m],
                "quat_wxyz": [float(v) for v in p.att_wxyz],
                "format": "dual_fisheye",
                "url_front": Path(kf.front_path).as_posix(),
                "url_rear": Path(kf.rear_path).as_posix(),
            }
        )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(frames, indent=2, allow_nan=False), encoding="utf-8")
    return frames
