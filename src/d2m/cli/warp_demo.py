"""Standalone CLI prototype: ``d2m-warp`` (M2.P4.1)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from d2m.depth.model import load_depth_manifest, load_depth_npz, run_depth_on_manifest
from d2m.depth.scale import align_scale_to_pair_median, rel_to_metric_depth
from d2m.depth.warp import warp_frame
from d2m.osv.schema import load_manifest


def _load_rgb(path: str, size: int) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def _colorize_mask(mask: np.ndarray, rgb_bg: np.ndarray | None = None, color=(255, 64, 64)) -> np.ndarray:
    out = np.zeros((*mask.shape, 3), dtype=np.uint8) if rgb_bg is None else rgb_bg.copy()
    out[mask] = color
    return out


def _save_grid(panels: list[np.ndarray], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = np.concatenate(panels, axis=1)
    Image.fromarray(canvas).save(out_path)


def cmd_depth(args: argparse.Namespace) -> int:
    dm = run_depth_on_manifest(
        args.manifest,
        args.out,
        model_key=args.model,
        work_res=args.work_res,
        max_frames=args.max_frames,
    )
    print("=== d2m-warp depth complete ===")
    print(f"Model      : {dm.model_id} ({dm.dtype})")
    print(f"Work res   : {dm.work_res}x{dm.work_res}")
    print(f"Keyframes  : {len(dm.entries)}")
    print(f"Elapsed    : {dm.depth_s:.2f} s | Peak VRAM: {dm.peak_vram_mb:.2f} MB (freed)")
    print(f"Manifest   : {args.out / 'depth_manifest.json'}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    dm_path = Path(args.depth_manifest).resolve()
    dm_root = dm_path.parent
    dm = load_depth_manifest(dm_path)
    src_manifest = load_manifest(dm.source_manifest)
    kf_by_idx = {k.frame_idx: k for k in src_manifest.keyframes}

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    i0 = args.pair_idx
    i1 = min(i0 + 1, len(dm.entries) - 1)
    e0, e1 = dm.entries[i0], dm.entries[i1]

    rgb0 = _load_rgb(e0.front_rgb_path, dm.work_res)
    rgb1 = _load_rgb(e1.front_rgb_path, dm.work_res)
    d0_rel = load_depth_npz(dm_root / e0.front_depth_path)
    d1_rel = load_depth_npz(dm_root / e1.front_depth_path)

    d0_m, d1_m, _ = align_scale_to_pair_median(d0_rel, d1_rel, anchor_median_m=5.0)

    # 1. Synthetic (0,0,0) -> (shift_x, shift_y, shift_z) parallax demo
    T_syn = np.array([args.shift_x, args.shift_y, args.shift_z], dtype=np.float32)
    res_syn = warp_frame(rgb0, d0_m, np.eye(3, dtype=np.float32), T_syn, fov_deg=args.fov_deg, splat_radius_px=1)
    disocc_vis = _colorize_mask(res_syn["disocclusion_mask"], color=(255, 70, 70))
    _save_grid([rgb0, res_syn["warped_rgb"], disocc_vis], out_dir / "warp_0_to_1.png")

    # 2. Temporal t-1 -> t demo using IMU attitude delta + horizontal ENU step
    k0, k1 = kf_by_idx[e0.frame_idx], kf_by_idx[e1.frame_idx]
    if k0.att_wxyz and k1.att_wxyz:
        q0 = np.array([k0.att_wxyz[1], k0.att_wxyz[2], k0.att_wxyz[3], k0.att_wxyz[0]])
        q1 = np.array([k1.att_wxyz[1], k1.att_wxyz[2], k1.att_wxyz[3], k1.att_wxyz[0]])
        R0 = Rotation.from_quat(q0).as_matrix()
        R1 = Rotation.from_quat(q1).as_matrix()
        R_rel = (R1.T @ R0).astype(np.float32)
    else:
        R_rel = np.eye(3, dtype=np.float32)

    if k0.enu_pos_m and k1.enu_pos_m:
        # Express horizontal delta in camera-approx frame (soft height clamped)
        dp_enu = np.array(k1.enu_pos_m, dtype=np.float64) - np.array(k0.enu_pos_m, dtype=np.float64)
        dp_enu[2] = np.clip(dp_enu[2], -0.25, 0.25)
        T_rel = (-R1.T @ dp_enu).astype(np.float32) if (k0.att_wxyz and k1.att_wxyz) else (-dp_enu).astype(np.float32)
    else:
        T_rel = np.zeros(3, dtype=np.float32)

    res_tmp = warp_frame(
        rgb0, d0_m, R_rel, T_rel,
        fov_deg=args.fov_deg,
        depth_dst=d1_m,
        consistency_tol_m=0.8,
        splat_radius_px=1,
    )
    vm = res_tmp["valid_mask"]
    if np.any(vm):
        mae_unwarped = float(np.mean(np.abs(rgb0[vm].astype(np.float32) - rgb1[vm].astype(np.float32))))
        mae_warped = float(np.mean(np.abs(res_tmp["warped_rgb"][vm].astype(np.float32) - rgb1[vm].astype(np.float32))))
    else:
        mae_unwarped = mae_warped = 0.0

    overlay = res_tmp["warped_rgb"].copy()
    overlay[res_tmp["disocclusion_mask"]] = (255, 64, 64)
    _save_grid([rgb0, res_tmp["warped_rgb"], rgb1, overlay], out_dir / "warp_temporal_pair.png")

    stats = {
        "pair_frames": [e0.frame_idx, e1.frame_idx],
        "synthetic_shift_m": [args.shift_x, args.shift_y, args.shift_z],
        "synthetic_warp": res_syn["stats"],
        "temporal_warp": res_tmp["stats"],
        "mae_unwarped_rgb": round(mae_unwarped, 3),
        "mae_warped_rgb": round(mae_warped, 3),
        "mae_delta_rgb": round(mae_warped - mae_unwarped, 3),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "warp_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("=== d2m-warp demo complete ===")
    print(f"Pair       : frame {e0.frame_idx} -> {e1.frame_idx}")
    print(f"Synth (0->1): valid={res_syn['stats']['valid_pct']}% | disocc={res_syn['stats']['disocclusion_pct']}%")
    print(f"Temporal   : valid={res_tmp['stats']['valid_pct']}% | cons={res_tmp['stats']['consistency_pct']}% | MAE {mae_unwarped:.2f} -> {mae_warped:.2f}")
    print(f"Outputs    : {out_dir / 'warp_0_to_1.png'}, {out_dir / 'warp_temporal_pair.png'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="d2m-warp", description="Frozen fp16 Depth Anything V2 & (0,0)->(1,0) warping CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    pd = sub.add_parser("depth", help="Extract compressed fp16 depth maps for an osv-extract manifest.json.")
    pd.add_argument("manifest", type=Path)
    pd.add_argument("--out", required=True, type=Path)
    pd.add_argument("--model", choices=["small", "base"], default="small")
    pd.add_argument("--work-res", type=int, default=768)
    pd.add_argument("--max-frames", type=int, default=None)
    pd.set_defaults(func=cmd_depth)

    pm = sub.add_parser("demo", help="Render (0,0)->(1,0) and temporal t-1->t parallax warp previews.")
    pm.add_argument("depth_manifest", type=Path)
    pm.add_argument("--out", required=True, type=Path)
    pm.add_argument("--pair-idx", type=int, default=0)
    pm.add_argument("--shift-x", type=float, default=1.0)
    pm.add_argument("--shift-y", type=float, default=0.0)
    pm.add_argument("--shift-z", type=float, default=0.0)
    pm.add_argument("--fov-deg", type=float, default=190.0)
    pm.set_defaults(func=cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
