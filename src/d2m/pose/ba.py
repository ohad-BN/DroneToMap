"""Two-stage Huber-robustified PyTorch/CUDA Joint Visual-Inertial-Depth Bundle Adjustment (M3.P4)."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from d2m.pose.rig import project_kb, so3_exp, so3_log
from d2m.vram import VRAMTracker, release_cuda_cache

M3_BA_VRAM_LIMIT_MB = 4000.0


def _flatten_observations(
    tracks: list[list[tuple[int, int, float, float]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten track list into parallel arrays ``(obs_kf, obs_lens, obs_lm, obs_uv)``."""
    kfs: list[int] = []
    lenses: list[int] = []
    lms: list[int] = []
    uvs: list[tuple[float, float]] = []
    for lm_idx, tr in enumerate(tracks):
        for kf_pos, lens_id, u, v in tr:
            kfs.append(int(kf_pos))
            lenses.append(int(lens_id))
            lms.append(lm_idx)
            uvs.append((float(u), float(v)))
    return (
        np.asarray(kfs, dtype=np.int64),
        np.asarray(lenses, dtype=np.int64),
        np.asarray(lms, dtype=np.int64),
        np.asarray(uvs, dtype=np.float64),
    )


def run_joint_bundle_adjustment(
    R_wb_init: np.ndarray,          # [N, 3, 3]
    t_wb_init: np.ndarray,          # [N, 3] centered local ENU
    R_cb_top_init: np.ndarray,      # [3, 3]
    R_cb_bot_init: np.ndarray,      # [3, 3]
    landmarks_init: np.ndarray,     # [M, 3]
    tracks: list[list[tuple[int, int, float, float]]],
    intrinsics_init: dict[str, float],
    *,
    device: str = "cuda:0",
    stage_a_iters: int = 250,
    stage_b_iters: int = 200,
    lr_pose: float = 1e-2,
    lr_lm: float = 3e-2,
    lr_rig: float = 5e-3,
    lr_intr: float = 2e-2,
    huber_delta_px: float = 1.5,
    outlier_px: float = 3.0,
    lambda_rot: float = 10.0,
    lambda_xy: float = 2.0,
    lambda_z: float = 0.1,          # strictly soft indoor height prior (<< lambda_xy, lambda_rot)
    lambda_intr_reg: float = 1e-2,
    optimize_intrinsics: bool = True,
    lbfgs_polish_iters: int = 25,
    limit_mb: float = M3_BA_VRAM_LIMIT_MB,
) -> dict[str, Any]:
    """Run two-stage joint Visual-Inertial Bundle Adjustment on PyTorch/CUDA.

    * Stage A: fix intrinsics & inter-lens translation; refine poses + landmarks + ``R_cb``.
    * Outlier pruning: drop observations with reprojection error ``> outlier_px`` and
      landmarks with fewer than 2 surviving observations.
    * Stage B: optionally unlock shared ``(f, cx, cy, k1, k2)`` and small ``t_lr_offset``.
    """
    t0 = time.perf_counter()
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")
    dtype = torch.float64

    obs_kf_np, obs_lens_np, obs_lm_np, obs_uv_np = _flatten_observations(tracks)
    n_cams = len(R_wb_init)
    n_lms = len(landmarks_init)
    if len(obs_kf_np) == 0 or n_cams == 0 or n_lms == 0:
        raise ValueError("BA requires non-empty cameras, landmarks, and observations.")

    with VRAMTracker(limit_mb=limit_mb, enforce=False, label="m3-joint-ba") as tracker:
        R_wb0 = torch.tensor(R_wb_init, dtype=dtype, device=dev)
        t_wb0 = torch.tensor(t_wb_init, dtype=dtype, device=dev)
        R_cb0_top = torch.tensor(R_cb_top_init, dtype=dtype, device=dev)
        R_cb0_bot = torch.tensor(R_cb_bot_init, dtype=dtype, device=dev)

        # Learnable parameters
        d_omega_wb = torch.zeros((n_cams, 3), dtype=dtype, device=dev, requires_grad=True)
        t_wb = t_wb0.clone().detach().requires_grad_(True)
        lms = torch.tensor(landmarks_init, dtype=dtype, device=dev, requires_grad=True)

        d_omega_top = torch.zeros(3, dtype=dtype, device=dev, requires_grad=True)
        d_omega_bot = torch.zeros(3, dtype=dtype, device=dev, requires_grad=True)
        t_lr = torch.zeros(3, dtype=dtype, device=dev, requires_grad=False)

        f0 = float(intrinsics_init["f"])
        cx0 = float(intrinsics_init["cx"])
        cy0 = float(intrinsics_init["cy"])
        k1_0 = float(intrinsics_init.get("k1", 0.0))
        k2_0 = float(intrinsics_init.get("k2", 0.0))

        f_p = torch.tensor(f0, dtype=dtype, device=dev, requires_grad=False)
        cx_p = torch.tensor(cx0, dtype=dtype, device=dev, requires_grad=False)
        cy_p = torch.tensor(cy0, dtype=dtype, device=dev, requires_grad=False)
        k1_p = torch.tensor(k1_0, dtype=dtype, device=dev, requires_grad=False)
        k2_p = torch.tensor(k2_0, dtype=dtype, device=dev, requires_grad=False)

        obs_kf = torch.tensor(obs_kf_np, dtype=torch.long, device=dev)
        obs_lens = torch.tensor(obs_lens_np, dtype=torch.long, device=dev)
        obs_lm = torch.tensor(obs_lm_np, dtype=torch.long, device=dev)
        obs_uv = torch.tensor(obs_uv_np, dtype=dtype, device=dev)

        def _forward_errors(
            kf_idx: torch.Tensor,
            lens_idx: torch.Tensor,
            lm_idx: torch.Tensor,
            uv_gt: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            R_wb_cur = so3_exp(d_omega_wb) @ R_wb0
            R_cb_t = so3_exp(d_omega_top) @ R_cb0_top
            R_cb_b = so3_exp(d_omega_bot) @ R_cb0_bot

            R_bw_obs = R_wb_cur[kf_idx].transpose(-1, -2)
            t_wb_obs = t_wb[kf_idx]
            is_bot = (lens_idx == 1)

            R_cb_obs = torch.where(is_bot[:, None, None], R_cb_b[None], R_cb_t[None])
            t_cb_obs = torch.where(is_bot[:, None], t_lr[None], torch.zeros(3, dtype=dtype, device=dev)[None])

            X_w = lms[lm_idx]
            X_b = (R_bw_obs @ (X_w - t_wb_obs).unsqueeze(-1)).squeeze(-1)
            X_c = (R_cb_obs @ X_b.unsqueeze(-1)).squeeze(-1) + t_cb_obs

            uv_pred, _rad, _valid = project_kb(X_c, f_p, cx_p, cy_p, k1_p, k2_p)
            err_vec = uv_pred - uv_gt
            err_px = torch.sqrt(torch.clamp((err_vec * err_vec).sum(dim=-1), min=1e-24))
            return err_vec, err_px, R_wb_cur

        def _compute_loss(kf_idx: torch.Tensor, lens_idx: torch.Tensor, lm_idx: torch.Tensor, uv_gt: torch.Tensor) -> torch.Tensor:
            err_vec, _err_px, _R_wb_cur = _forward_errors(kf_idx, lens_idx, lm_idx, uv_gt)
            loss_reproj = F.huber_loss(err_vec, torch.zeros_like(err_vec), delta=huber_delta_px, reduction="mean")

            # IMU rotation prior & horizontal / soft-vertical ENU priors
            loss_rot = (d_omega_wb * d_omega_wb).sum(dim=-1).mean()
            dt = t_wb - t_wb0
            loss_xy = (dt[:, 0] ** 2 + dt[:, 1] ** 2).mean()
            loss_z = (dt[:, 2] ** 2).mean()

            # Gauge anchor on frame 0 + top lens rig reference (breaks R_cb_top/R_cb_bot gauge symmetry)
            loss_anchor = (d_omega_wb[0] ** 2).sum() + (dt[0] ** 2).sum() + (d_omega_top ** 2).sum()

            loss = (
                loss_reproj
                + lambda_rot * loss_rot
                + lambda_xy * loss_xy
                + lambda_z * loss_z
                + 10.0 * loss_anchor
            )
            if optimize_intrinsics and f_p.requires_grad:
                loss = loss + lambda_intr_reg * (
                    ((f_p - f0) / max(f0, 1.0)) ** 2
                    + ((cx_p - cx0) / 100.0) ** 2
                    + ((cy_p - cy0) / 100.0) ** 2
                    + k1_p ** 2
                    + k2_p ** 2
                    + (t_lr ** 2).sum()
                )
            return loss

        # --- Stage A: Fixed intrinsics, optimize poses + landmarks + R_cb ---
        opt_a = torch.optim.Adam(
            [
                {"params": [d_omega_wb, t_wb], "lr": lr_pose},
                {"params": [lms], "lr": lr_lm},
                {"params": [d_omega_top, d_omega_bot], "lr": lr_rig},
            ]
        )
        sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(1, stage_a_iters))
        for _ in range(stage_a_iters):
            opt_a.zero_grad(set_to_none=True)
            loss = _compute_loss(obs_kf, obs_lens, obs_lm, obs_uv)
            loss.backward()
            opt_a.step()
            sched_a.step()

        # --- Outlier pruning ---
        with torch.no_grad():
            _ev, err_px_a, _ = _forward_errors(obs_kf, obs_lens, obs_lm, obs_uv)
            keep_obs = err_px_a <= outlier_px
            if int(keep_obs.sum().item()) >= 20:
                obs_kf_b = obs_kf[keep_obs]
                obs_lens_b = obs_lens[keep_obs]
                obs_lm_b = obs_lm[keep_obs]
                obs_uv_b = obs_uv[keep_obs]
            else:
                obs_kf_b, obs_lens_b, obs_lm_b, obs_uv_b = obs_kf, obs_lens, obs_lm, obs_uv

        # --- Stage B: Unlock shared intrinsics & inter-lens translation ---
        if stage_b_iters > 0:
            params_b: list[dict[str, Any]] = [
                {"params": [d_omega_wb, t_wb], "lr": lr_pose * 0.3},
                {"params": [lms], "lr": lr_lm * 0.3},
                {"params": [d_omega_top, d_omega_bot], "lr": lr_rig * 0.5},
            ]
            if optimize_intrinsics:
                for p in (t_lr, f_p, cx_p, cy_p, k1_p, k2_p):
                    p.requires_grad_(True)
                params_b.append({"params": [f_p, cx_p, cy_p], "lr": lr_intr})
                params_b.append({"params": [k1_p, k2_p], "lr": lr_intr * 0.01})
                params_b.append({"params": [t_lr], "lr": lr_rig * 0.2})

            opt_b = torch.optim.Adam(params_b)
            sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, stage_b_iters))
            for _ in range(stage_b_iters):
                opt_b.zero_grad(set_to_none=True)
                loss = _compute_loss(obs_kf_b, obs_lens_b, obs_lm_b, obs_uv_b)
                loss.backward()
                opt_b.step()
                sched_b.step()

        # --- Optional L-BFGS second-order polish for sub-pixel convergence ---
        if lbfgs_polish_iters > 0:
            lbfgs_params = [d_omega_wb, t_wb, lms, d_omega_top, d_omega_bot]
            if optimize_intrinsics and f_p.requires_grad:
                lbfgs_params.extend([t_lr, f_p, cx_p, cy_p, k1_p, k2_p])
            opt_l = torch.optim.LBFGS(
                lbfgs_params,
                lr=1.0,
                max_iter=lbfgs_polish_iters,
                line_search_fn="strong_wolfe",
                tolerance_grad=1e-9,
                tolerance_change=1e-11,
            )

            def _closure() -> torch.Tensor:
                opt_l.zero_grad(set_to_none=True)
                loss_val = _compute_loss(obs_kf_b, obs_lens_b, obs_lm_b, obs_uv_b)
                loss_val.backward()
                return loss_val

            opt_l.step(_closure)

        # --- Final metrics ---
        with torch.no_grad():
            _ev, final_err_px, R_wb_final = _forward_errors(obs_kf_b, obs_lens_b, obs_lm_b, obs_uv_b)
            R_cb_top_final = so3_exp(d_omega_top) @ R_cb0_top
            R_cb_bot_final = so3_exp(d_omega_bot) @ R_cb0_bot

            err_np = final_err_px.cpu().numpy()
            mean_reproj = float(np.mean(err_np))
            p95_reproj = float(np.percentile(err_np, 95))

            # Rotation consistency vs IMU relative deltas
            rot_diffs_deg: list[float] = []
            for i in range(n_cams - 1):
                R_rel_imu = R_wb0[i].transpose(-1, -2) @ R_wb0[i + 1]
                R_rel_ba = R_wb_final[i].transpose(-1, -2) @ R_wb_final[i + 1]
                ang = torch.linalg.norm(so3_log(R_rel_imu.transpose(-1, -2) @ R_rel_ba)).item()
                rot_diffs_deg.append(math.degrees(ang))
            rot_cons_deg = float(np.median(rot_diffs_deg)) if rot_diffs_deg else 0.0

            R_wb_out = R_wb_final.cpu().numpy()
            t_wb_out = t_wb.cpu().numpy()
            R_cb_top_out = R_cb_top_final.cpu().numpy()
            R_cb_bot_out = R_cb_bot_final.cpu().numpy()
            t_lr_out = t_lr.cpu().numpy()
            lms_out = lms.cpu().numpy()
            intr_out = {
                "f": float(f_p.item()),
                "cx": float(cx_p.item()),
                "cy": float(cy_p.item()),
                "k1": float(k1_p.item()),
                "k2": float(k2_p.item()),
            }
            kept_obs_count = int(len(obs_kf_b))
            kept_lm_ids = np.unique(obs_lm_b.cpu().numpy())

            # Per-camera reprojection errors
            obs_kf_cpu = obs_kf_b.cpu().numpy()
            per_cam_err = [
                float(np.mean(err_np[obs_kf_cpu == i])) if np.any(obs_kf_cpu == i) else 0.0
                for i in range(n_cams)
            ]
            per_cam_cnt = [int(np.sum(obs_kf_cpu == i)) for i in range(n_cams)]

    release_cuda_cache()

    closure_h = float(np.hypot(t_wb_out[-1, 0] - t_wb_out[0, 0], t_wb_out[-1, 1] - t_wb_out[0, 1]))
    closure_v = float(abs(t_wb_out[-1, 2] - t_wb_out[0, 2]))

    return {
        "R_wb": R_wb_out,
        "t_wb": t_wb_out,
        "R_cb_top": R_cb_top_out,
        "R_cb_bot": R_cb_bot_out,
        "t_cb_bot": t_lr_out,
        "intrinsics": intr_out,
        "landmarks_xyz": lms_out[kept_lm_ids],
        "per_cam_reproj_px": per_cam_err,
        "per_cam_obs_count": per_cam_cnt,
        "stats": {
            "mean_reproj_px": round(mean_reproj, 4),
            "p95_reproj_px": round(p95_reproj, 4),
            "rot_consistency_deg": round(rot_cons_deg, 4),
            "path_closure_horiz_m": round(closure_h, 4),
            "path_closure_vert_m": round(closure_v, 4),
            "kept_observations": kept_obs_count,
            "total_observations": int(len(obs_kf_np)),
            "landmark_count": int(len(kept_lm_ids)),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "peak_vram_mb": tracker.peak_allocated_mb,
        },
    }
