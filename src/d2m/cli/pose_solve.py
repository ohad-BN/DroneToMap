"""Standalone CLI: ``d2m-pose`` — IMU-Seeded Joint Pose & Dual-Fisheye Calibration Solver (M3.P5)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np
import torch

from d2m.bench.schema import (
    BenchmarkRecord,
    StageTimes,
    TrajectoryMetrics,
    save_benchmark,
)
from d2m.depth.model import load_depth_manifest, load_depth_npz
from d2m.depth.scale import align_scale_to_pair_median
from d2m.osv.schema import load_manifest
from d2m.pose.ba import run_joint_bundle_adjustment
from d2m.pose.features import (
    FrameFeatures,
    PairwiseEdge,
    build_multiview_tracks,
    estimate_relative_pose_bearing,
    extract_rootsift,
    find_loop_closure_candidates,
    match_features_mutual,
)
from d2m.pose.handeye import (
    evaluate_temporal_warp_mae,
    solve_handeye_rotation,
    triangulate_tracks_midpoint,
)
from d2m.pose.rig import (
    DualFisheyeRig,
    default_bottom_nadir_R_cam_from_body,
    default_top_zenith_R_cam_from_body,
    quat_wxyz_to_rotmat,
)
from d2m.pose.schema import (
    LensExtrinsic,
    LensIntrinsics,
    LoopClosureEdge,
    PoseEntry,
    PoseRigManifest,
    PoseSolveStats,
    save_pose_manifest,
)


def _mat3_tuple(R: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    return (
        (float(R[0, 0]), float(R[0, 1]), float(R[0, 2])),
        (float(R[1, 0]), float(R[1, 1]), float(R[1, 2])),
        (float(R[2, 0]), float(R[2, 1]), float(R[2, 2])),
    )


def _rotmat_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    from scipy.spatial.transform import Rotation

    qx, qy, qz, qw = Rotation.from_matrix(R).as_quat()
    return (float(qw), float(qx), float(qy), float(qz))


def _save_diagnostics_plot(
    t_s: np.ndarray,
    t_imu: np.ndarray,
    t_ba: np.ndarray,
    out_path: Path,
) -> bool:
    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(t_imu[:, 0], t_imu[:, 1], "--", color="#888888", label="IMU Init (ENU)")
    axes[0].plot(t_ba[:, 0], t_ba[:, 1], "-", color="#f2c230", lw=2.0, label="Joint BA Refined")
    axes[0].scatter([t_ba[0, 0]], [t_ba[0, 1]], c="#2ecc71", s=60, label="Start", zorder=5)
    axes[0].scatter([t_ba[-1, 0]], [t_ba[-1, 1]], c="#e74c3c", s=60, label="End", zorder=5)
    axes[0].set_xlabel("Local East [m]")
    axes[0].set_ylabel("Local North [m]")
    axes[0].set_title("Trajectory XY: IMU Prior vs Joint BA")
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(t_s, t_imu[:, 2], "--", color="#888888", label="IMU Up (soft prior)")
    axes[1].plot(t_s, t_ba[:, 2], "-", color="#3a7bd5", lw=2.0, label="Joint BA Up")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Local Up [m]")
    axes[1].set_title("Height Profile (Soft Indoor Height Prior)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


def cmd_solve(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    manifest_path = Path(args.manifest).resolve()
    src_root = manifest_path.parent
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    m1 = load_manifest(manifest_path)
    kfs = m1.keyframes[: args.max_frames] if args.max_frames is not None else m1.keyframes
    n_cams = len(kfs)
    if n_cams < 2:
        raise RuntimeError(f"Need at least 2 keyframes to solve poses, got {n_cams}.")

    work_res = int(args.work_res)
    f_init = work_res * (0.5 / np.radians(95.0))  # equidistant 190 deg FOV init
    cx_init = (work_res - 1) * 0.5
    cy_init = (work_res - 1) * 0.5
    intr_init = {"f": float(f_init), "cx": float(cx_init), "cy": float(cy_init), "k1": 0.0, "k2": 0.0}

    # Center local ENU around keyframe 0 (avoids ~636 m float precision loss!)
    enu_origin = np.array(kfs[0].enu_pos_m, dtype=np.float64) if kfs[0].enu_pos_m else np.zeros(3)
    t_wb_init = np.array(
        [np.array(k.enu_pos_m, dtype=np.float64) - enu_origin if k.enu_pos_m else np.zeros(3) for k in kfs],
        dtype=np.float64,
    )
    # DJI att_wxyz is R_ned_from_body; convert world frame NED -> ENU to match enu_pos_m.
    C_enu_from_ned = np.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
    )
    R_wb_init = np.stack(
        [
            C_enu_from_ned @ quat_wxyz_to_rotmat(torch.tensor(k.att_wxyz, dtype=torch.float64)).numpy()
            if k.att_wxyz
            else np.eye(3, dtype=np.float64)
            for k in kfs
        ],
        axis=0,
    )
    times_s = np.array([k.t_s for k in kfs], dtype=np.float64)

    # 1. Extract RootSIFT features & sample exact RGB colors for bottom (1) and top (0) lenses
    print(f"[M3] Extracting RootSIFT on {n_cams} keyframes @ {work_res}x{work_res}...")
    feats: dict[int, list[FrameFeatures]] = {0: [], 1: []}
    uv_rgb_map: dict[tuple[int, int], dict[tuple[float, float], np.ndarray]] = {}
    for kf_pos, k in enumerate(kfs):
        for lid, rel_path in ((1, k.rear_path), (0, k.front_path)):
            if rel_path is None or not (src_root / rel_path).exists():
                feats[lid].append(
                    FrameFeatures(kf_pos, k.frame_idx, lid, np.zeros((0, 2), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 128), np.float32))
                )
                continue
            im = cv2.imread(str(src_root / rel_path))
            im = cv2.resize(im, (work_res, work_res), interpolation=cv2.INTER_AREA)
            uv, br, desc = extract_rootsift(
                im, valid_frac=0.94, max_features=args.max_features,
                f=intr_init["f"], cx=intr_init["cx"], cy=intr_init["cy"],
            )
            feats[lid].append(FrameFeatures(kf_pos, k.frame_idx, lid, uv, br, desc))
            if len(uv) > 0:
                ui = np.clip(np.rint(uv[:, 0]).astype(np.int32), 0, work_res - 1)
                vi = np.clip(np.rint(uv[:, 1]).astype(np.int32), 0, work_res - 1)
                # BGR uint8 -> RGB float32 in [0, 1]
                rgb_pts = im[vi, ui, ::-1].astype(np.float32) * (1.0 / 255.0)
                uv_rgb_map[(kf_pos, lid)] = {
                    (round(float(uv[idx, 0]), 2), round(float(uv[idx, 1]), 2)): rgb_pts[idx]
                    for idx in range(len(uv))
                }

    # 2. Sequential matching + unit-sphere Essential RANSAC
    print("[M3] Matching sequential pairs + spherical Essential RANSAC...")
    edges: list[PairwiseEdge] = []
    handeye_pairs: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {0: ([], []), 1: ([], [])}

    for lid in (1, 0):
        for i in range(n_cams):
            for step in range(1, args.match_window + 1):
                j = i + step
                if j >= n_cams:
                    continue
                fi, fj = feats[lid][i], feats[lid][j]
                mi, mj = match_features_mutual(fi.desc, fj.desc, ratio=0.75)
                res = estimate_relative_pose_bearing(fi.bearings[mi], fj.bearings[mj], angular_thresh_deg=2.0, min_inliers=12)
                if res is None:
                    continue
                R_ji, t_dir, inl = res
                edges.append(
                    PairwiseEdge(
                        kf_i=i, kf_j=j, lens_id=lid, R_j_from_i=R_ji, t_dir_j_from_i=t_dir,
                        inlier_kp_i=mi[inl], inlier_kp_j=mj[inl],
                        uv_i=fi.uv[mi[inl]], uv_j=fj.uv[mj[inl]], is_loop=False,
                    )
                )
                if step == 1:
                    handeye_pairs[lid][0].append(R_wb_init[j].T @ R_wb_init[i])
                    handeye_pairs[lid][1].append(R_ji)

    # 3. Spatial loop-closure detection & verification (bottom nadir lens)
    loop_edges: list[LoopClosureEdge] = []
    candidates = find_loop_closure_candidates(times_s, t_wb_init[:, :2], min_loop_gap_s=5.0, loop_radius_m=args.loop_radius)
    for i, j in candidates:
        fi, fj = feats[1][i], feats[1][j]
        mi, mj = match_features_mutual(fi.desc, fj.desc, ratio=0.75)
        res = estimate_relative_pose_bearing(fi.bearings[mi], fj.bearings[mj], angular_thresh_deg=2.0, min_inliers=30)
        if res is None:
            continue
        R_ji, t_dir, inl = res
        n_inl = int(np.sum(inl))
        edges.append(
            PairwiseEdge(
                kf_i=i, kf_j=j, lens_id=1, R_j_from_i=R_ji, t_dir_j_from_i=t_dir,
                inlier_kp_i=mi[inl], inlier_kp_j=mj[inl],
                uv_i=fi.uv[mi[inl]], uv_j=fj.uv[mj[inl]], is_loop=True,
            )
        )
        loop_edges.append(LoopClosureEdge(frame_i=kfs[i].frame_idx, frame_j=kfs[j].frame_idx, inliers=n_inl))

    # 4. Automatic hand-eye R_cam_from_body calibration
    print(f"[M3] Solving hand-eye R_cam_from_body ({len(edges)} edges, {len(loop_edges)} loop closures)...")
    try:
        he_bot = solve_handeye_rotation(handeye_pairs[1][0], handeye_pairs[1][1], min_angle_deg=1.0, inlier_thresh_deg=8.0)
        R_cb_bot_init = he_bot["R_cam_from_body"]
    except ValueError:
        R_cb_bot_init = default_bottom_nadir_R_cam_from_body()
    try:
        he_top = solve_handeye_rotation(handeye_pairs[0][0], handeye_pairs[0][1], min_angle_deg=1.0, inlier_thresh_deg=8.0)
        R_cb_top_init = he_top["R_cam_from_body"]
    except ValueError:
        R_cb_top_init = default_top_zenith_R_cam_from_body()

    # 5. Build multi-view tracks & triangulate initial 3D landmarks for BA
    all_raw_tracks = build_multiview_tracks(edges, min_track_len=2)
    # Prefer longest tracks (most multi-view constraints)
    all_raw_tracks.sort(key=len, reverse=True)
    ba_tracks = all_raw_tracks[: args.max_tracks]

    rig_init = DualFisheyeRig(
        torch.tensor(R_cb_top_init, dtype=torch.float64),
        torch.tensor(R_cb_bot_init, dtype=torch.float64),
    )
    w2c_top_init = rig_init.world_to_cam_4x4(
        torch.tensor(R_wb_init, dtype=torch.float64),
        torch.tensor(t_wb_init, dtype=torch.float64),
        lens_id=0,
    ).numpy()
    w2c_bot_init = rig_init.world_to_cam_4x4(
        torch.tensor(R_wb_init, dtype=torch.float64),
        torch.tensor(t_wb_init, dtype=torch.float64),
        lens_id=1,
    ).numpy()

    tri = triangulate_tracks_midpoint(
        ba_tracks,
        {0: w2c_top_init, 1: w2c_bot_init},
        {0: intr_init, 1: intr_init},
        min_depth_m=0.3,
        max_depth_m=120.0,
        max_reproj_px=20.0,
    )
    print(f"[M3] Triangulated {len(tri['xyz'])} BA landmarks from {len(ba_tracks)} tracks ({len(all_raw_tracks)} total).")

    # 6. Two-stage Joint Visual-Inertial BA on CUDA
    print(f"[M3] Running two-stage Joint BA on {args.device} (soft lambda_z={args.soft_height_weight})...")
    ba_res = run_joint_bundle_adjustment(
        R_wb_init,
        t_wb_init,
        R_cb_top_init,
        R_cb_bot_init,
        tri["xyz"],
        tri["tracks"],
        intr_init,
        device=args.device,
        stage_a_iters=args.stage_a_iters,
        stage_b_iters=args.stage_b_iters,
        outlier_px=2.0,
        lambda_rot=50.0,
        lambda_xy=2.0,
        lambda_z=args.soft_height_weight,
        lbfgs_polish_iters=35,
    )

    # 7. Temporal warp verification (rear pair 0 -> 1) using solved R_cb_bot + refined poses
    warp_before = warp_after = None
    if args.depth is not None and Path(args.depth).exists():
        dm_path = Path(args.depth).resolve()
        dm_root = dm_path.parent
        dm = load_depth_manifest(dm_path)
        de_by_idx = {e.frame_idx: e for e in dm.entries}
        k0, k1 = kfs[0], kfs[1]
        if k0.frame_idx in de_by_idx and k1.frame_idx in de_by_idx:
            e0, e1 = de_by_idx[k0.frame_idx], de_by_idx[k1.frame_idx]
            if e0.rear_depth_path and e1.rear_depth_path and k0.rear_path and k1.rear_path:
                rgb0 = cv2.cvtColor(cv2.resize(cv2.imread(str(src_root / k0.rear_path)), (dm.work_res, dm.work_res)), cv2.COLOR_BGR2RGB)
                rgb1 = cv2.cvtColor(cv2.resize(cv2.imread(str(src_root / k1.rear_path)), (dm.work_res, dm.work_res)), cv2.COLOR_BGR2RGB)
                d0m, d1m, _ = align_scale_to_pair_median(
                    load_depth_npz(dm_root / e0.rear_depth_path),
                    load_depth_npz(dm_root / e1.rear_depth_path),
                    anchor_median_m=5.0,
                )
                rig_fin = DualFisheyeRig(
                    torch.tensor(ba_res["R_cb_top"], dtype=torch.float64),
                    torch.tensor(ba_res["R_cb_bot"], dtype=torch.float64),
                    t_cb_bot=torch.tensor(ba_res["t_cb_bot"], dtype=torch.float64),
                )
                R0, t0_cw = rig_fin.world_to_cam(torch.tensor(ba_res["R_wb"][0]), torch.tensor(ba_res["t_wb"][0]), 1)
                R1, t1_cw = rig_fin.world_to_cam(torch.tensor(ba_res["R_wb"][1]), torch.tensor(ba_res["t_wb"][1]), 1)
                wcheck = evaluate_temporal_warp_mae(
                    rgb0, rgb1, d0m, d1m, R0.numpy(), t0_cw.numpy(), R1.numpy(), t1_cw.numpy(), fov_deg=190.0
                )
                warp_before = wcheck["mae_unwarped_rgb"]
                warp_after = wcheck["mae_warped_rgb"]

    # 8. Export poses.json, cameras.npz, sparse_points.npz, diagnostics & benchmark
    rig_out = DualFisheyeRig(
        torch.tensor(ba_res["R_cb_top"], dtype=torch.float64),
        torch.tensor(ba_res["R_cb_bot"], dtype=torch.float64),
        t_cb_bot=torch.tensor(ba_res["t_cb_bot"], dtype=torch.float64),
    )
    w2c_top_out = rig_out.world_to_cam_4x4(torch.tensor(ba_res["R_wb"]), torch.tensor(ba_res["t_wb"]), 0).numpy()
    w2c_bot_out = rig_out.world_to_cam_4x4(torch.tensor(ba_res["R_wb"]), torch.tensor(ba_res["t_wb"]), 1).numpy()

    intr = ba_res["intrinsics"]
    elapsed_s = round(time.perf_counter() - t0, 3)
    st = ba_res["stats"]

    pose_entries = [
        PoseEntry(
            frame_idx=kfs[i].frame_idx,
            t_s=kfs[i].t_s,
            local_pos_m=(float(ba_res["t_wb"][i, 0]), float(ba_res["t_wb"][i, 1]), float(ba_res["t_wb"][i, 2])),
            att_wxyz=_rotmat_to_quat_wxyz(ba_res["R_wb"][i]),
            reproj_error_px=round(ba_res["per_cam_reproj_px"][i], 4),
            obs_count=ba_res["per_cam_obs_count"][i],
        )
        for i in range(n_cams)
    ]

    pose_manifest = PoseRigManifest(
        source_manifest=str(manifest_path),
        enu_origin_m=(float(enu_origin[0]), float(enu_origin[1]), float(enu_origin[2])),
        top_lens=LensIntrinsics(lens_id=0, role="top_zenith", width=work_res, height=work_res, **intr),
        bottom_lens=LensIntrinsics(lens_id=1, role="bottom_nadir", width=work_res, height=work_res, **intr),
        top_extrinsic=LensExtrinsic(lens_id=0, R_cam_from_body_3x3=_mat3_tuple(ba_res["R_cb_top"])),
        bottom_extrinsic=LensExtrinsic(
            lens_id=1,
            R_cam_from_body_3x3=_mat3_tuple(ba_res["R_cb_bot"]),
            t_cam_in_body_m=(float(ba_res["t_cb_bot"][0]), float(ba_res["t_cb_bot"][1]), float(ba_res["t_cb_bot"][2])),
        ),
        poses=pose_entries,
        loop_edges=loop_edges,
        stats=PoseSolveStats(
            mean_reproj_px=st["mean_reproj_px"],
            p95_reproj_px=st["p95_reproj_px"],
            rot_consistency_deg=st["rot_consistency_deg"],
            path_closure_horiz_m=st["path_closure_horiz_m"],
            path_closure_vert_m=st["path_closure_vert_m"],
            landmark_count=st["landmark_count"],
            track_count=len(tri["tracks"]),
            loop_closures=len(loop_edges),
            elapsed_s=elapsed_s,
            peak_vram_mb=st["peak_vram_mb"],
            warp_mae_before=warp_before,
            warp_mae_after=warp_after,
        ),
    )
    save_pose_manifest(pose_manifest, out_dir / "poses.json")

    np.savez_compressed(
        out_dir / "cameras.npz",
        frame_idx=np.array([k.frame_idx for k in kfs], dtype=np.int32),
        w2c_top=w2c_top_out,
        w2c_bot=w2c_bot_out,
        enu_origin_m=enu_origin,
        intrinsics=np.array([intr["f"], intr["cx"], intr["cy"], intr["k1"], intr["k2"]], dtype=np.float64),
    )
    # Post-BA dense colored triangulation using refined poses & intrinsics (Phase Q2)
    def _median_rgb_for_tracks(track_list: list[list[tuple[int, int, float, float]]]) -> np.ndarray:
        if not track_list:
            return np.zeros((0, 3), dtype=np.float32)
        out = np.empty((len(track_list), 3), dtype=np.float32)
        fallback = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        for t_idx, tr in enumerate(track_list):
            samples: list[np.ndarray] = []
            for kf_pos, lid, u, v in tr:
                m = uv_rgb_map.get((int(kf_pos), int(lid)))
                if m is not None:
                    c = m.get((round(float(u), 2), round(float(v), 2)))
                    if c is not None:
                        samples.append(c)
            if samples:
                out[t_idx] = np.median(np.stack(samples, axis=0), axis=0)
            else:
                out[t_idx] = fallback
        return out

    dense_xyz = np.asarray(ba_res["landmarks_xyz"], dtype=np.float32)
    dense_rgb = _median_rgb_for_tracks(ba_res.get("tracks", tri["tracks"][: len(dense_xyz)]))
    if int(args.dense_landmarks_cap) > 0 and len(all_raw_tracks) > 0:
        dense_tri = triangulate_tracks_midpoint(
            all_raw_tracks[: int(args.dense_landmarks_cap)],
            {0: w2c_top_out, 1: w2c_bot_out},
            {0: intr, 1: intr},
            min_depth_m=0.3,
            max_depth_m=120.0,
            max_reproj_px=1.5,
        )
        if len(dense_tri["xyz"]) > len(dense_xyz):
            dense_xyz = dense_tri["xyz"].astype(np.float32)
            dense_rgb = _median_rgb_for_tracks(dense_tri["tracks"])

    np.savez_compressed(
        out_dir / "sparse_points.npz",
        xyz=dense_xyz.astype(np.float32),
        rgb=dense_rgb.astype(np.float32),
    )
    _save_diagnostics_plot(times_s, t_wb_init, ba_res["t_wb"], out_dir / "pose_diagnostics.png")

    bench = BenchmarkRecord(
        run_id="m3_pose_slice_30s",
        dataset=m1.source_files[0].file_name,
        frame_count=n_cams,
        slice_start_s=m1.slice_start_s,
        slice_end_s=m1.slice_end_s,
        stage_times=StageTimes(pose_s=elapsed_s, total_s=elapsed_s),
        trajectory=TrajectoryMetrics(
            path_closure_horiz_m=st["path_closure_horiz_m"],
            path_closure_vert_m=st["path_closure_vert_m"],
            rot_consistency_deg=st["rot_consistency_deg"],
            reproj_error_px=st["mean_reproj_px"],
        ),
        peak_vram_mb=st["peak_vram_mb"],
        notes=f"IMU-seeded Joint Dual-Fisheye BA (soft lambda_z={args.soft_height_weight}), {len(loop_edges)} loop closures.",
    )
    save_benchmark(bench, out_dir / "pose_benchmark.json")

    print("=== d2m-pose solve complete ===")
    print(f"Keyframes   : {n_cams} | Landmarks: {st['landmark_count']} | Loops: {len(loop_edges)}")
    print(f"Dense RGB   : {len(dense_xyz)} colored landmarks")
    print(f"Reproj err  : mean={st['mean_reproj_px']} px | p95={st['p95_reproj_px']} px")
    print(f"Rot consist : {st['rot_consistency_deg']} deg")
    print(f"Intrinsics  : f={intr['f']:.2f} cx={intr['cx']:.2f} cy={intr['cy']:.2f} k1={intr['k1']:.5f} k2={intr['k2']:.5f}")
    if warp_before is not None and warp_after is not None:
        print(f"Warp check  : MAE {warp_before:.3f} -> {warp_after:.3f} ({warp_after - warp_before:+.3f})")
    print(f"Elapsed     : {elapsed_s:.2f} s | Peak VRAM: {st['peak_vram_mb']:.2f} MB")
    print(f"Outputs     : {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="d2m-pose", description="IMU-seeded Joint Pose & Dual-Fisheye Calibration Solver.")
    sub = parser.add_subparsers(dest="command", required=True)
    ps = sub.add_parser("solve", help="Solve poses & dual-fisheye rig calibration from osv-extract manifest.json.")
    ps.add_argument("manifest", type=Path)
    ps.add_argument("--depth", type=Path, default=None)
    ps.add_argument("--out", required=True, type=Path)
    ps.add_argument("--work-res", type=int, default=768)
    ps.add_argument("--max-features", type=int, default=3000)
    ps.add_argument("--max-tracks", type=int, default=6000)
    ps.add_argument("--dense-landmarks-cap", type=int, default=30000)
    ps.add_argument("--match-window", type=int, default=3)
    ps.add_argument("--loop-radius", type=float, default=5.0)
    ps.add_argument("--soft-height-weight", type=float, default=0.1)
    ps.add_argument("--stage-a-iters", type=int, default=250)
    ps.add_argument("--stage-b-iters", type=int, default=200)
    ps.add_argument("--max-frames", type=int, default=None)
    ps.add_argument("--device", default="cuda:0")
    ps.set_defaults(func=cmd_solve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
