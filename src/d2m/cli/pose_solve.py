"""Standalone CLI: ``d2m-pose`` — IMU-Seeded Joint Pose & Dual-Fisheye Calibration Solver (M3.P5)."""
from __future__ import annotations

import argparse
import dataclasses
import os
import time
from concurrent.futures import ThreadPoolExecutor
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
from d2m.osv.drone_mask import compute_static_drone_masks, resize_mask
from d2m.osv.factory_calib import read_factory_calibration
from d2m.osv.schema import OSVManifest, load_manifest
from d2m.pose.ba import run_joint_bundle_adjustment
from d2m.pose.factory_lens import FactoryLens
from d2m.pose.features import (
    FrameFeatures,
    PairwiseEdge,
    build_multiview_tracks,
    calibrate_initial_fov_from_equator,
    compute_single_lens_sampson_report,
    estimate_relative_pose_bearing,
    extract_cross_lens_equator_matches,
    extract_rootsift,
    find_loop_closure_candidates,
    match_features_mutual,
    select_balanced_tracks,
    select_stratified_tracks,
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
    unproject_kb,
)
from d2m.pose.rolling_shutter import READOUT_S, body_rates, to_mid_frame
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


def resolve_factory_lenses(m1: OSVManifest) -> tuple[FactoryLens, FactoryLens] | None:
    """Factory lenses from the manifest, or from the source .OSV for manifests extracted before they were saved."""
    pair = (m1.calibration.top, m1.calibration.bottom)
    if pair[0] is None or pair[1] is None:
        src = Path(m1.source_files[0].path) if m1.source_files else None
        read = read_factory_calibration(src, m1.streams.cam_meta_idx) if src is not None and src.is_file() else None
        if read is None:
            return None
        pair = read
    return FactoryLens(pair[0]), FactoryLens(pair[1])


def _read_pairs(src_root: Path, kfs: list[Any], indices: np.ndarray, pool: ThreadPoolExecutor) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """``(keyframe position, top image, bottom image)`` of the keyframes whose two images can be read."""

    def read(rel: str | None) -> np.ndarray | None:
        return cv2.imread(str(src_root / rel)) if rel and (src_root / rel).exists() else None

    paths = [rel for i in indices for rel in (kfs[int(i)].front_path, kfs[int(i)].rear_path)]
    images = list(pool.map(read, paths))
    return [(int(i), t, b) for i, t, b in zip(indices, images[::2], images[1::2]) if t is not None and b is not None]


def _track_colors(
    tracks: list[list[tuple[int, int, float, float]]],
    uv_rgb_map: dict[tuple[int, int], dict[tuple[float, float], np.ndarray]],
) -> np.ndarray:
    """Median colour of each track's observations, or grey when none was sampled."""
    out = np.full((len(tracks), 3), 0.5, dtype=np.float32)
    by_count: dict[int, tuple[list[int], list[list[np.ndarray]]]] = {}
    empty: dict[tuple[float, float], np.ndarray] = {}
    for idx, tr in enumerate(tracks):
        found = [uv_rgb_map.get((kf, lens), empty).get((round(u, 2), round(v, 2))) for kf, lens, u, v in tr]
        samples = [c for c in found if c is not None]
        if samples:
            ids, colors = by_count.setdefault(len(samples), ([], []))
            ids.append(idx)
            colors.append(samples)
    for ids, colors in by_count.values():
        out[ids] = np.median(np.array(colors), axis=1)
    return out


def cmd_solve(args: argparse.Namespace) -> int:
    with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 4))) as pool:
        return _solve(args, pool)


def _solve(args: argparse.Namespace, pool: ThreadPoolExecutor) -> int:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[M3] No NVIDIA card: solving on the processor.")
        args.device = "cpu"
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
    # 0. Static drone-body mask (prevents fuselage/prop guards from polluting RootSIFT & cross-lens ties)
    mask_top_res: np.ndarray | None = None
    mask_bot_res: np.ndarray | None = None
    drone_mask_npz: Path | None = None
    if bool(args.drone_mask) and n_cams >= 2:
        dm_res = compute_static_drone_masks(manifest_path, out_dir=out_dir)
        mask_top_res = resize_mask(dm_res["mask_top"], work_res, work_res)
        mask_bot_res = resize_mask(dm_res["mask_bot"], work_res, work_res)
        if dm_res.get("npz_path"):
            drone_mask_npz = Path(dm_res["npz_path"])

    factory = resolve_factory_lenses(m1) if bool(args.factory_calibration) else None
    if bool(args.factory_calibration) and factory is None:
        raise RuntimeError("No factory calibration in the manifest or the source .OSV; run without --factory-calibration.")
    fac_top, fac_bot = factory if factory is not None else (None, None)

    # 0b. Data-driven initial fisheye FOV from equator overlap phase correlation
    fov_sample_idx = np.linspace(0, n_cams - 1, min(6, n_cams), dtype=int)
    fov_pairs = [(t, b) for _i, t, b in _read_pairs(src_root, kfs, fov_sample_idx, pool)]
    # Initial nominal back-to-back rig rotation (matches Avata 360 top/bottom orientation)
    r_bt_nom = np.diag([-1.0, 1.0, -1.0]).astype(np.float32)
    fov_init_deg, init_eq_dy = calibrate_initial_fov_from_equator(fov_pairs, r_bt_nom)
    f_init = work_res * (0.5 / np.radians(fov_init_deg * 0.5))
    cx_init = (work_res - 1) * 0.5
    cy_init = (work_res - 1) * 0.5
    intr_init = {
        "f": float(f_init),
        "cx": float(cx_init),
        "cy": float(cy_init),
        "k1": 0.0,
        "k2": 0.0,
        "k3": 0.0,
        "k4": 0.0,
    }
    print(f"[M3] Initial FOV from equator overlap: {fov_init_deg:.2f} deg (f={f_init:.2f}, dy={init_eq_dy:.2f} px)", flush=True)
    intr_init_top = fac_top.base_intrinsics(work_res) if fac_top is not None else intr_init
    intr_init_bot = fac_bot.base_intrinsics(work_res) if fac_bot is not None else intr_init
    optimize_intrinsics = factory is None or bool(args.refine_factory_calibration)
    print(
        "[M3] Lens calibration: "
        + ("self-calibrated" if factory is None else "factory (.OSV)" + (" + refinement" if optimize_intrinsics else "")),
        flush=True,
    )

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

    def extract(job: tuple[int, int]) -> tuple[FrameFeatures, np.ndarray]:
        kf_pos, lid = job
        k = kfs[kf_pos]
        rel_path = k.rear_path if lid == 1 else k.front_path
        if rel_path is None or not (src_root / rel_path).exists():
            nothing = FrameFeatures(kf_pos, k.frame_idx, lid, np.zeros((0, 2), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 128), np.float32))
            return nothing, np.zeros((0, 3), np.float32)
        im = cv2.imread(str(src_root / rel_path))
        im = cv2.resize(im, (work_res, work_res), interpolation=cv2.INTER_AREA)
        intr_lens = intr_init_top if lid == 0 else intr_init_bot
        uv_raw, br, desc = extract_rootsift(
            im, valid_frac=0.94, max_features=args.max_features,
            custom_mask=mask_top_res if lid == 0 else mask_bot_res, **intr_lens
        )
        uv = uv_raw
        fac_lens = fac_top if lid == 0 else fac_bot
        if fac_lens is not None and len(uv_raw) > 0:
            uv = np.stack(fac_lens.raw_to_ideal(uv_raw[:, 0], uv_raw[:, 1], work_res), axis=1).astype(np.float32)
            br = unproject_kb(torch.from_numpy(uv).double(), **intr_lens).numpy().astype(np.float32)
        ui = np.clip(np.rint(uv_raw[:, 0]).astype(np.int32), 0, work_res - 1)
        vi = np.clip(np.rint(uv_raw[:, 1]).astype(np.int32), 0, work_res - 1)
        # BGR uint8 -> RGB float32 in [0, 1]
        rgb_pts = im[vi, ui, ::-1].astype(np.float32) * (1.0 / 255.0)
        return FrameFeatures(kf_pos, k.frame_idx, lid, uv, br, desc), rgb_pts

    extracted = {(kf_pos, lid): pool.submit(extract, (kf_pos, lid)) for kf_pos in range(n_cams) for lid in (1, 0)}

    def features(lid: int, kf_pos: int) -> FrameFeatures:
        return extracted[(kf_pos, lid)].result()[0]

    # 2. Sequential matching + unit-sphere Essential RANSAC, on the GPU while the CPU is still extracting
    print("[M3] Matching sequential pairs + spherical Essential RANSAC...")
    device_desc: dict[tuple[int, int], torch.Tensor] = {}

    def on_device(ff: FrameFeatures) -> torch.Tensor:
        key = (ff.lens_id, ff.kf_pos)
        if key not in device_desc:
            while len(device_desc) >= 64:  # ~2 MB each
                device_desc.pop(next(iter(device_desc)))
            device_desc[key] = torch.from_numpy(ff.desc).to(args.device)
        return device_desc[key]

    def verified_edges(pairs: list[tuple[int, int, int]], min_inliers: int, is_loop: bool) -> list[PairwiseEdge]:
        """Match ``(lens, i, j)`` pairs and keep those with a consistent relative pose."""

        def verify(lid: int, i: int, j: int, mi: np.ndarray, mj: np.ndarray) -> PairwiseEdge | None:
            fi, fj = features(lid, i), features(lid, j)
            res = estimate_relative_pose_bearing(fi.bearings[mi], fj.bearings[mj], angular_thresh_deg=2.0, min_inliers=min_inliers)
            if res is None:
                return None
            R_ji, t_dir, inl = res
            return PairwiseEdge(
                kf_i=i, kf_j=j, lens_id=lid, R_j_from_i=R_ji, t_dir_j_from_i=t_dir,
                inlier_kp_i=mi[inl], inlier_kp_j=mj[inl],
                uv_i=fi.uv[mi[inl]], uv_j=fj.uv[mj[inl]], is_loop=is_loop,
            )

        jobs = {}
        for lid, i, j in sorted(pairs, key=lambda pair: pair[2]):  # in the order the features arrive
            matches = match_features_mutual(on_device(features(lid, i)), on_device(features(lid, j)), ratio=0.75)
            jobs[(lid, i, j)] = pool.submit(verify, lid, i, j, *matches)
        return [e for e in (jobs[pair].result() for pair in pairs) if e is not None]

    edges = verified_edges(
        [
            (lid, i, i + step)
            for lid in (1, 0) for i in range(n_cams) for step in range(1, args.match_window + 1)
            if i + step < n_cams
        ],
        min_inliers=12, is_loop=False,
    )
    handeye_pairs: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {0: ([], []), 1: ([], [])}
    for e in edges:
        if e.kf_j == e.kf_i + 1:
            handeye_pairs[e.lens_id][0].append(R_wb_init[e.kf_j].T @ R_wb_init[e.kf_i])
            handeye_pairs[e.lens_id][1].append(e.R_j_from_i)

    # 3. Spatial loop-closure detection & verification (bottom nadir lens)
    candidates = find_loop_closure_candidates(times_s, t_wb_init[:, :2], min_loop_gap_s=5.0, loop_radius_m=args.loop_radius)
    loops = verified_edges([(1, i, j) for i, j in candidates], min_inliers=30, is_loop=True)
    edges += loops
    loop_edges = [
        LoopClosureEdge(frame_i=kfs[e.kf_i].frame_idx, frame_j=kfs[e.kf_j].frame_idx, inliers=len(e.inlier_kp_i)) for e in loops
    ]
    device_desc.clear()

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

    # 4a. Undo the rolling shutter. Everything up to here tolerates it; bundle adjustment works at a fraction of a pixel.
    rates = body_rates(manifest_path.parent / "telemetry.csv", [k.frame_idx for k in kfs]) if args.rolling_shutter else None
    print(f"[M3] Rolling shutter: {'not corrected' if rates is None else f'{READOUT_S * 1e3:.1f} ms readout'}", flush=True)

    def steady(uv: np.ndarray, kf_pos: int, lid: int) -> np.ndarray:
        if rates is None:
            return uv
        r_cb, intr_lens = (R_cb_top_init, intr_init_top) if lid == 0 else (R_cb_bot_init, intr_init_bot)
        return to_mid_frame(uv, r_cb @ rates[kf_pos], intr_lens, work_res)

    steady_uv = {(kf_pos, lid): steady(features(lid, kf_pos).uv, kf_pos, lid) for kf_pos, lid in extracted}
    edges = [
        dataclasses.replace(
            e, uv_i=steady_uv[(e.kf_i, e.lens_id)][e.inlier_kp_i], uv_j=steady_uv[(e.kf_j, e.lens_id)][e.inlier_kp_j]
        )
        for e in edges
    ]
    uv_rgb_map = {
        key: {(round(u, 2), round(v, 2)): c for (u, v), c in zip(steady_uv[key].tolist(), job.result()[1])}
        for key, job in extracted.items()
    }

    # 4b. Extract drone-masked cross-lens equator tie-points
    r_bt_init = (R_cb_bot_init @ R_cb_top_init.T).astype(np.float32)
    tie_idx = np.linspace(0, n_cams - 1, min(16, n_cams), dtype=int)
    tie_pairs = _read_pairs(src_root, kfs, tie_idx, pool)
    cross_ties = extract_cross_lens_equator_matches(
        tie_pairs, r_bt_init, intr_init_top, intr_init_bot, work_res,
        mask_top=mask_top_res, mask_bot=mask_bot_res,
        factory_top=fac_top, factory_bot=fac_bot,
    )
    cross_ties = [
        (kf_pos, *steady(np.array([tie[:2]]), kf_pos, 0)[0].tolist(), *steady(np.array([tie[2:]]), kf_pos, 1)[0].tolist())
        for kf_pos, *tie in cross_ties
    ]
    print(f"[M3] Cross-lens equator tie-points: {len(cross_ties)} across {len(tie_pairs)} keyframes", flush=True)

    # 5. Build multi-view tracks & select stratified balanced subset for BA
    all_raw_tracks = build_multiview_tracks(edges, min_track_len=2)
    ba_tracks = select_stratified_tracks(
        all_raw_tracks, n_cams, max_tracks=args.max_tracks, min_obs_per_cam=args.min_obs_per_cam
    )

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
        {0: intr_init_top, 1: intr_init_bot},
        min_depth_m=0.3,
        max_depth_m=120.0,
        max_reproj_px=20.0,
    )
    print(f"[M3] Triangulated {len(tri['xyz'])} BA landmarks from {len(ba_tracks)} tracks ({len(all_raw_tracks)} total).")

    # 6. Two-stage Joint Dual-Fisheye Rig BA with Schur-LM polish on CUDA
    print(
        f"[M3] Running Dual-Lens 4-Term Rig-BA (Schur-LM) on {args.device} "
        f"(lambda_rot={args.lambda_rot}, lambda_xy={args.lambda_xy}, lambda_z={args.soft_height_weight})...",
        flush=True,
    )
    ba_res = run_joint_bundle_adjustment(
        R_wb_init,
        t_wb_init,
        R_cb_top_init,
        R_cb_bot_init,
        tri["xyz"],
        tri["tracks"],
        intr_init,
        intrinsics_top_init=intr_init_top,
        intrinsics_bot_init=intr_init_bot,
        optimize_intrinsics=optimize_intrinsics,
        cross_lens_ties=cross_ties,
        independent_intrinsics=True,
        use_schur_lm=True,
        lm_iters=20,
        lambda_cross_lens=2.0,
        device=args.device,
        stage_a_iters=args.stage_a_iters,
        stage_b_iters=args.stage_b_iters,
        outlier_px=2.0,
        lambda_rot=args.lambda_rot,
        lambda_xy=args.lambda_xy,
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

    intr_top = ba_res.get("intrinsics_top", ba_res["intrinsics"])
    intr_bot = ba_res.get("intrinsics_bot", ba_res["intrinsics"])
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
        top_lens=LensIntrinsics(lens_id=0, role="top_zenith", width=work_res, height=work_res, factory=fac_top.params if fac_top else None, **intr_top),
        bottom_lens=LensIntrinsics(lens_id=1, role="bottom_nadir", width=work_res, height=work_res, factory=fac_bot.params if fac_bot else None, **intr_bot),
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
            cross_lens_overlap_px=st.get("cross_lens_reproj_px"),
            cross_lens_matches=int(st.get("cross_lens_matches", 0)),
        ),
    )
    poses_json_path = out_dir / "poses.json"
    save_pose_manifest(pose_manifest, poses_json_path)

    np.savez_compressed(
        out_dir / "cameras.npz",
        frame_idx=np.array([k.frame_idx for k in kfs], dtype=np.int32),
        w2c_top=w2c_top_out,
        w2c_bot=w2c_bot_out,
        enu_origin_m=enu_origin,
        **({} if rates is None else {"rate_body": rates, "readout_s": READOUT_S}),
        intrinsics=np.array([intr_bot["f"], intr_bot["cx"], intr_bot["cy"], intr_bot["k1"], intr_bot["k2"]], dtype=np.float64),
        intrinsics_top=np.array(
            [intr_top["f"], intr_top["cx"], intr_top["cy"], intr_top["k1"], intr_top["k2"], intr_top.get("k3", 0.0), intr_top.get("k4", 0.0)],
            dtype=np.float64,
        ),
        intrinsics_bot=np.array(
            [intr_bot["f"], intr_bot["cx"], intr_bot["cy"], intr_bot["k1"], intr_bot["k2"], intr_bot.get("k3", 0.0), intr_bot.get("k4", 0.0)],
            dtype=np.float64,
        ),
    )
    # Post-BA dense colored triangulation using independent refined poses & intrinsics
    dense_xyz = np.asarray(ba_res["landmarks_xyz"], dtype=np.float32)
    dense_rgb = _track_colors([tri["tracks"][int(i)] for i in ba_res["landmark_ids"]], uv_rgb_map)
    if int(args.dense_landmarks_cap) > 0 and len(all_raw_tracks) > 0:
        dense_tri = triangulate_tracks_midpoint(
            select_balanced_tracks(all_raw_tracks, int(args.dense_landmarks_cap)),
            {0: w2c_top_out, 1: w2c_bot_out},
            {0: intr_top, 1: intr_bot},
            min_depth_m=0.3,
            max_depth_m=200.0,
            max_reproj_px=2.5,
            min_parallax_deg=1.5,
        )
        if len(dense_tri["xyz"]) > len(dense_xyz):
            dense_xyz = dense_tri["xyz"].astype(np.float32)
            dense_rgb = _track_colors(dense_tri["tracks"], uv_rgb_map)

    np.savez_compressed(
        out_dir / "sparse_points.npz",
        xyz=dense_xyz.astype(np.float32),
        rgb=dense_rgb.astype(np.float32),
    )

    sampson_summary: dict[str, Any] | None = None
    if bool(args.sampson_check):
        sampson_summary = compute_single_lens_sampson_report(
            manifest_path, poses_json_path, work_res=work_res, drone_mask_path=drone_mask_npz
        )
        pose_manifest.stats.sampson_median_px = sampson_summary["median_px"]
        pose_manifest.stats.sampson_p90_px = sampson_summary["p90_px"]
        save_pose_manifest(pose_manifest, poses_json_path)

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
        notes=f"Dual-Lens 4-Term Schur-LM Rig-BA (lambda_rot={args.lambda_rot}, lambda_xy={args.lambda_xy}, lambda_z={args.soft_height_weight}), {len(loop_edges)} loops, {len(cross_ties)} cross-lens ties.",
    )
    save_benchmark(bench, out_dir / "pose_benchmark.json")

    print("=== d2m-pose solve complete ===")
    print(f"Keyframes   : {n_cams} | Landmarks: {st['landmark_count']} | Loops: {len(loop_edges)} | CrossTies: {len(cross_ties)}")
    print(f"Dense RGB   : {len(dense_xyz)} colored landmarks")
    print(f"Reproj err  : mean={st['mean_reproj_px']} px | p95={st['p95_reproj_px']} px | cross_lens={st.get('cross_lens_reproj_px')} px")
    if sampson_summary is not None:
        print(f"Sampson 10c : median={sampson_summary['median_px']} px | p90={sampson_summary['p90_px']} px")
        for cn, cs in sampson_summary["per_crop"].items():
            print(f"  {cn:8s}  : med={cs['median_px']:.4f} px | p90={cs['p90_px']:.4f} px ({cs['pairs']} pairs)")
    print(f"Rot consist : {st['rot_consistency_deg']} deg")
    print(f"Top intr    : f={intr_top['f']:.2f} cx={intr_top['cx']:.2f} cy={intr_top['cy']:.2f} k1={intr_top['k1']:.5f} k2={intr_top['k2']:.5f} k3={intr_top.get('k3',0):.5f} k4={intr_top.get('k4',0):.5f}")
    print(f"Bot intr    : f={intr_bot['f']:.2f} cx={intr_bot['cx']:.2f} cy={intr_bot['cy']:.2f} k1={intr_bot['k1']:.5f} k2={intr_bot['k2']:.5f} k3={intr_bot.get('k3',0):.5f} k4={intr_bot.get('k4',0):.5f}")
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
    ps.add_argument("--work-res", type=int, default=1024)
    ps.add_argument("--max-features", type=int, default=4000)
    ps.add_argument("--max-tracks", type=int, default=8000)
    ps.add_argument("--min-obs-per-cam", type=int, default=40)
    ps.add_argument("--dense-landmarks-cap", type=int, default=120000)
    ps.add_argument("--match-window", type=int, default=3)
    ps.add_argument("--loop-radius", type=float, default=5.0)
    ps.add_argument("--lambda-rot", type=float, default=0.2)
    ps.add_argument("--lambda-xy", type=float, default=0.02)
    ps.add_argument("--soft-height-weight", type=float, default=0.02)
    ps.add_argument("--drone-mask", action=argparse.BooleanOptionalAction, default=True)
    ps.add_argument(
        "--factory-calibration", action=argparse.BooleanOptionalAction, default=False,
        help="Use the lens calibration DJI stores in the .OSV instead of self-calibrating (default: False)",
    )
    ps.add_argument(
        "--refine-factory-calibration", action=argparse.BooleanOptionalAction, default=False,
        help="With --factory-calibration, let bundle adjustment adjust it (default: False)",
    )
    ps.add_argument(
        "--rolling-shutter", action=argparse.BooleanOptionalAction, default=True,
        help="Correct for the sensor's row-by-row readout, here and in the training crops (default: True)",
    )
    ps.add_argument("--sampson-check", action=argparse.BooleanOptionalAction, default=True)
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
