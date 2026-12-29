"""Two-stage Huber-robustified Dual-Lens 4-Term Joint Bundle Adjustment with Schur-LM (M3.P4 / M9.P3)."""
from __future__ import annotations

import math
import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from d2m.pose.rig import project_kb, so3_exp, so3_log, unproject_kb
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


def _kb4_project_and_jac_xc(
    X_c: torch.Tensor,
    f: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    k3: torch.Tensor,
    k4: torch.Tensor,
    *,
    return_intr_jac: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(uv [K,2], J_xc [K,2,3])`` (and optionally ``J_intr [K,2,7]``) analytically for 4-term KB."""
    x, y, z = X_c[:, 0], X_c[:, 1], X_c[:, 2]
    r_sq = x * x + y * y
    r = torch.sqrt(torch.clamp(r_sq, min=1e-24))
    rho_sq = r_sq + z * z
    rho_sq_safe = torch.clamp(rho_sq, min=1e-24)
    theta = torch.atan2(r, z)
    t2 = theta * theta
    t4 = t2 * t2
    t6 = t4 * t2
    t8 = t4 * t4
    th_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8)
    dthd_dth = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8

    on_axis = r < 1e-10
    r_safe = torch.where(on_axis, torch.ones_like(r), r)
    ux = torch.where(on_axis, torch.zeros_like(x), x / r_safe)
    uy = torch.where(on_axis, torch.zeros_like(y), y / r_safe)

    u = cx + f * th_d * ux
    v = cy + f * th_d * uy
    uv = torch.stack([u, v], dim=-1)

    # d(theta)/d(r) = z / (r^2 + z^2), d(theta)/d(z) = -r / (r^2 + z^2)
    dth_dr = z / rho_sq_safe
    dth_dz = -r / rho_sq_safe
    s_r = torch.where(on_axis, f / torch.clamp(z, min=1e-6), f * th_d / r_safe)
    ds_dth = f * dthd_dth

    # d(u)/d(x) = s_r + (f*dthd_dth*dth_dr - s_r) * ux^2
    coef_rr = torch.where(on_axis, torch.zeros_like(x), ds_dth * dth_dr - s_r)
    du_dx = s_r + coef_rr * ux * ux
    du_dy = coef_rr * ux * uy
    dv_dx = du_dy
    dv_dy = s_r + coef_rr * uy * uy
    du_dz = torch.where(on_axis, torch.zeros_like(x), ds_dth * dth_dz * ux)
    dv_dz = torch.where(on_axis, torch.zeros_like(x), ds_dth * dth_dz * uy)

    J_xc = torch.stack(
        [
            torch.stack([du_dx, du_dy, du_dz], dim=-1),
            torch.stack([dv_dx, dv_dy, dv_dz], dim=-1),
        ],
        dim=-2,
    )
    if not return_intr_jac:
        return uv, J_xc

    ones = torch.ones_like(u)
    zeros = torch.zeros_like(u)
    t3 = theta * t2
    t5 = theta * t4
    t7 = theta * t6
    t9 = theta * t8
    J_intr = torch.stack(
        [
            torch.stack([th_d * ux, ones, zeros, f * t3 * ux, f * t5 * ux, f * t7 * ux, f * t9 * ux], dim=-1),
            torch.stack([th_d * uy, zeros, ones, f * t3 * uy, f * t5 * uy, f * t7 * uy, f * t9 * uy], dim=-1),
        ],
        dim=-2,
    )
    return uv, J_xc, J_intr


def _skew_batch(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[:, 0])
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    return torch.stack(
        [
            torch.stack([z, -vz, vy], dim=-1),
            torch.stack([vz, z, -vx], dim=-1),
            torch.stack([-vy, vx, z], dim=-1),
        ],
        dim=-2,
    )


def _huber_weights(err_px: torch.Tensor, delta: float) -> torch.Tensor:
    """IRLS weights matching Huber loss: 1 inside *delta*, delta / err outside."""
    return torch.where(err_px <= delta, torch.ones_like(err_px), delta / torch.clamp(err_px, min=1e-12))


def _huber_cost_scalar(err_vec: torch.Tensor, delta: float) -> float:
    mag = torch.sqrt(torch.clamp((err_vec * err_vec).sum(dim=-1), min=1e-24))
    quad = 0.5 * mag * mag
    lin = delta * (mag - 0.5 * delta)
    return float(torch.where(mag <= delta, quad, lin).sum().item())


def _observation_pairs(
    lm_local: torch.Tensor, n_lms: int, chunk: int = 400_000
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Every ordered pair of observations of the same landmark, about *chunk* pairs at a time."""
    order = torch.argsort(lm_local, stable=True)
    count = torch.bincount(lm_local, minlength=n_lms)
    start = torch.cumsum(count, 0) - count
    partners = count[lm_local[order]]  # one per observation, itself included
    total = torch.cumsum(partners, 0)
    lo, n = 0, len(order)
    while lo < n:
        done = total[lo - 1] if lo else total.new_zeros(())
        hi = max(lo + 1, int(torch.searchsorted(total, done + chunk, right=True)))
        rep = partners[lo:hi]
        pos = torch.repeat_interleave(torch.arange(lo, hi, device=lm_local.device), rep)
        nth = torch.arange(len(pos), device=lm_local.device) - (total[pos] - partners[pos] - done)
        yield order[pos], order[start[lm_local[order[pos]]] + nth]
        lo = hi


def _run_schur_lm_polish(
    R_wb: torch.Tensor,
    t_wb: torch.Tensor,
    R_cb_t: torch.Tensor,
    R_cb_b: torch.Tensor,
    t_lr: torch.Tensor,
    lms: torch.Tensor,
    intr_t: torch.Tensor,     # [7]: f, cx, cy, k1, k2, k3, k4
    intr_b: torch.Tensor,     # [7]: f, cx, cy, k1, k2, k3, k4
    obs_kf: torch.Tensor,
    obs_lens: torch.Tensor,
    obs_lm: torch.Tensor,
    obs_uv: torch.Tensor,
    *,
    R_wb0: torch.Tensor,
    t_wb0: torch.Tensor,
    intr_t0: torch.Tensor,
    intr_b0: torch.Tensor,
    tie_kf: torch.Tensor | None,
    tie_uv_t: torch.Tensor | None,
    tie_uv_b: torch.Tensor | None,
    independent_intrinsics: bool,
    optimize_intrinsics: bool,
    huber_delta_px: float,
    lambda_rot: float,
    lambda_xy: float,
    lambda_z: float,
    lambda_cross_lens: float,
    lm_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Second-order Schur-complement Levenberg-Marquardt solver in float64."""
    dev = R_wb.device
    dtype = R_wb.dtype
    n_cams = int(R_wb.shape[0])
    n_obs = int(obs_kf.shape[0])

    # Compact active landmark indices (skip unused landmarks cleanly)
    uniq_lms, lm_local = torch.unique(obs_lm, sorted=True, return_inverse=True)
    n_lms = int(uniq_lms.shape[0])
    lms_a = lms[uniq_lms].clone()
    pair_chunks = list(_observation_pairs(lm_local, n_lms))

    # Global parameter layout: [d_omega_bot (3), t_lr (3), (intr_t (7), intr_b (7)) | (intr_shared (7))]
    if optimize_intrinsics:
        if independent_intrinsics:
            p_g = 6 + 14
        else:
            p_g = 6 + 7
    else:
        p_g = 6  # calibrated lenses: only d_omega_bot and t_lr

    p_pose = 6 * n_cams
    p_c = p_pose + p_g

    def _unpack_intr(it: torch.Tensor, ib: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return it, ib

    def _forward_obs(
        R_wb_c: torch.Tensor,
        t_wb_c: torch.Tensor,
        R_cb_b_c: torch.Tensor,
        t_lr_c: torch.Tensor,
        lms_c: torch.Tensor,
        it_c: torch.Tensor,
        ib_c: torch.Tensor,
        *,
        need_intr_jac: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        R_bw = R_wb_c[obs_kf].transpose(-1, -2)
        is_bot = obs_lens == 1
        R_cb = torch.where(is_bot[:, None, None], R_cb_b_c[None], R_cb_t[None])
        t_cb = torch.where(is_bot[:, None], t_lr_c[None], torch.zeros(3, dtype=dtype, device=dev)[None])
        X_rel = lms_c[lm_local] - t_wb_c[obs_kf]
        X_b = (R_bw @ X_rel.unsqueeze(-1)).squeeze(-1)
        X_c = (R_cb @ X_b.unsqueeze(-1)).squeeze(-1) + t_cb
        f_v = torch.where(is_bot, ib_c[0], it_c[0])
        cx_v = torch.where(is_bot, ib_c[1], it_c[1])
        cy_v = torch.where(is_bot, ib_c[2], it_c[2])
        k1_v = torch.where(is_bot, ib_c[3], it_c[3])
        k2_v = torch.where(is_bot, ib_c[4], it_c[4])
        k3_v = torch.where(is_bot, ib_c[5], it_c[5])
        k4_v = torch.where(is_bot, ib_c[6], it_c[6])
        if need_intr_jac:
            uv_pred, J_xc, J_intr = _kb4_project_and_jac_xc(
                X_c, f_v, cx_v, cy_v, k1_v, k2_v, k3_v, k4_v, return_intr_jac=True
            )
            return uv_pred - obs_uv, J_xc, R_cb, R_bw, X_c, J_intr
        uv_pred, J_xc = _kb4_project_and_jac_xc(X_c, f_v, cx_v, cy_v, k1_v, k2_v, k3_v, k4_v)
        return uv_pred - obs_uv, J_xc, R_cb, R_bw, X_c, None

    def _cross_lens_res(
        R_cb_b_c: torch.Tensor,
        t_lr_c: torch.Tensor,
        it_c: torch.Tensor,
        ib_c: torch.Tensor,
        *,
        rays_t_cached: torch.Tensor | None = None,
        rays_b_cached: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if tie_uv_t is None or tie_uv_b is None or tie_uv_t.shape[0] == 0:
            return None
        on = R_cb_b_c.device
        R_top, uv_t, uv_b = R_cb_t.to(on), tie_uv_t.to(on), tie_uv_b.to(on)
        R_bt = R_cb_b_c @ R_top.T
        rays_t = (
            rays_t_cached
            if rays_t_cached is not None
            else unproject_kb(uv_t, it_c[0], it_c[1], it_c[2], it_c[3], it_c[4], it_c[5], it_c[6], n_iters=4)
        )
        X_b = (R_bt @ (40.0 * rays_t).unsqueeze(-1)).squeeze(-1) + t_lr_c[None]
        uv_b_pred, _, _ = project_kb(X_b, ib_c[0], ib_c[1], ib_c[2], ib_c[3], ib_c[4], ib_c[5], ib_c[6])
        rays_b = (
            rays_b_cached
            if rays_b_cached is not None
            else unproject_kb(uv_b, ib_c[0], ib_c[1], ib_c[2], ib_c[3], ib_c[4], ib_c[5], ib_c[6], n_iters=4)
        )
        X_t = (R_bt.T @ (40.0 * rays_b - t_lr_c[None]).unsqueeze(-1)).squeeze(-1)
        uv_t_pred, _, _ = project_kb(X_t, it_c[0], it_c[1], it_c[2], it_c[3], it_c[4], it_c[5], it_c[6])
        return torch.cat([uv_b_pred - uv_b, uv_t_pred - uv_t], dim=0)

    def _total_cost(
        R_wb_c: torch.Tensor,
        t_wb_c: torch.Tensor,
        R_cb_b_c: torch.Tensor,
        t_lr_c: torch.Tensor,
        lms_c: torch.Tensor,
        it_c: torch.Tensor,
        ib_c: torch.Tensor,
    ) -> float:
        err_v, *_ = _forward_obs(R_wb_c, t_wb_c, R_cb_b_c, t_lr_c, lms_c, it_c, ib_c)
        c_obs = _huber_cost_scalar(err_v, huber_delta_px)
        # Scale priors to match summed residual objective
        s_p = float(n_obs)
        dw = so3_log(R_wb_c @ R_wb0.transpose(-1, -2))
        dt = t_wb_c - t_wb0
        c_prior = 0.5 * s_p * (
            lambda_rot * float((dw * dw).sum().item()) / max(n_cams, 1)
            + lambda_xy * float((dt[:, 0] ** 2 + dt[:, 1] ** 2).sum().item()) / max(n_cams, 1)
            + lambda_z * float((dt[:, 2] ** 2).sum().item()) / max(n_cams, 1)
        )
        c_anchor = 0.5 * 100.0 * s_p * (float((dw[0] * dw[0]).sum().item()) + float((dt[0] * dt[0]).sum().item()))
        c_tie = 0.0
        tie_r = _cross_lens_res(R_cb_b_c, t_lr_c, it_c, ib_c)
        if tie_r is not None:
            c_tie = lambda_cross_lens * _huber_cost_scalar(tie_r, huber_delta_px)
        c_tlr = 0.5 * 1e4 * float((t_lr_c * t_lr_c).sum().item())
        c_reg = c_tlr
        if optimize_intrinsics:
            if independent_intrinsics:
                c_reg = c_tlr + 0.5 * (
                    1e-2 * float(((it_c[1] - intr_t0[1]) ** 2 + (it_c[2] - intr_t0[2]) ** 2).item())
                    + 1e-2 * float(((ib_c[1] - intr_b0[1]) ** 2 + (ib_c[2] - intr_b0[2]) ** 2).item())
                    + 1e1 * float((it_c[5] ** 2 + it_c[6] ** 2 + ib_c[5] ** 2 + ib_c[6] ** 2).item())
                )
            else:
                c_reg = c_tlr + 0.5 * 1e1 * float((ib_c[5] ** 2 + ib_c[6] ** 2).item())
        return c_obs + c_prior + c_anchor + c_tie + c_reg

    # Finite-difference step sizes for global parameters
    eps_glob = torch.full((p_g,), 1e-6, dtype=dtype, device=dev)
    if optimize_intrinsics:
        eps_glob[0:3] = 1e-6   # d_omega_bot
        eps_glob[3:6] = 1e-6   # t_lr
        # f, cx, cy, k1, k2, k3, k4
        intr_eps = torch.tensor([1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6, 1e-6], dtype=dtype, device=dev)
        if independent_intrinsics:
            eps_glob[6:13] = intr_eps
            eps_glob[13:20] = intr_eps
        else:
            eps_glob[6:13] = intr_eps

    def _apply_glob(
        R_cb_b_c: torch.Tensor,
        t_lr_c: torch.Tensor,
        it_c: torch.Tensor,
        ib_c: torch.Tensor,
        dg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        R_cb_b_n = so3_exp(dg[0:3]) @ R_cb_b_c
        t_lr_n = t_lr_c + dg[3:6]
        if not optimize_intrinsics:
            return R_cb_b_n, t_lr_n, it_c, ib_c
        if independent_intrinsics:
            return R_cb_b_n, t_lr_n, it_c + dg[6:13], ib_c + dg[13:20]
        it_n = it_c + dg[6:13]
        return R_cb_b_n, t_lr_n, it_n, it_n.clone()

    cur_R_wb = R_wb.clone()
    cur_t_wb = t_wb.clone()
    cur_R_cb_b = R_cb_b.clone()
    cur_t_lr = t_lr.clone()
    cur_lms = lms_a.clone()
    cur_it = intr_t.clone()
    cur_ib = intr_b.clone()

    lam = 1e-3
    cur_cost = _total_cost(cur_R_wb, cur_t_wb, cur_R_cb_b, cur_t_lr, cur_lms, cur_it, cur_ib)

    for _it in range(max(1, int(lm_iters))):
        err_v, J_xc, R_cb, R_bw, X_c, J_intr = _forward_obs(
            cur_R_wb, cur_t_wb, cur_R_cb_b, cur_t_lr, cur_lms, cur_it, cur_ib,
            need_intr_jac=optimize_intrinsics,
        )
        err_px = torch.sqrt(torch.clamp((err_v * err_v).sum(dim=-1), min=1e-24))
        w = _huber_weights(err_px, huber_delta_px)  # [K]
        sw = torch.sqrt(w)

        # Analytic J_lm [K, 2, 3] and J_pose [K, 2, 6] (left tangent delta on R_wb, additive on t_wb)
        M_cw = R_cb @ R_bw  # [K, 3, 3]
        J_lm = J_xc @ M_cw  # [K, 2, 3]
        # d(X_b)/d(d_omega_wb) = R_bw @ [-(X_w - t_wb)]_x  -> -(X_w - t_wb) = -(R_bw^T @ X_b)
        X_rel = cur_lms[lm_local] - cur_t_wb[obs_kf]
        J_omega = J_xc @ (M_cw @ _skew_batch(X_rel))
        J_trans = -J_lm
        J_pose = torch.cat([J_omega, J_trans], dim=-1)  # [K, 2, 6]

        # Exact analytic global parameter Jacobian J_glob [K, 2, p_g]
        is_bot = obs_lens == 1
        is_bot_f = is_bot.to(dtype)[:, None, None]
        is_top_f = (~is_bot).to(dtype)[:, None, None]
        X_cb_nobias = X_c - torch.where(is_bot[:, None], cur_t_lr[None], torch.zeros(3, dtype=dtype, device=dev)[None])
        J_omega_bot = -(J_xc @ _skew_batch(X_cb_nobias)) * is_bot_f
        J_tlr = J_xc * is_bot_f
        if optimize_intrinsics:
            assert J_intr is not None
            if independent_intrinsics:
                J_glob = torch.cat([J_omega_bot, J_tlr, J_intr * is_top_f, J_intr * is_bot_f], dim=-1)
            else:
                J_glob = torch.cat([J_omega_bot, J_tlr, J_intr], dim=-1)
        else:
            J_glob = torch.cat([J_omega_bot, J_tlr], dim=-1)

        # Weight residuals & Jacobians by sqrt(Huber weight)
        Jw_p = J_pose * sw[:, None, None]
        Jw_l = J_lm * sw[:, None, None]
        Jw_g = J_glob * sw[:, None, None]
        rw = err_v * sw[:, None]

        # Landmark block-diagonal Hessian H_ll [n_lms, 3, 3] and RHS g_l [n_lms, 3]
        H_ll_obs = Jw_l.transpose(-1, -2) @ Jw_l  # [K, 3, 3]
        g_l_obs = (Jw_l.transpose(-1, -2) @ rw.unsqueeze(-1)).squeeze(-1)  # [K, 3]
        H_ll = torch.zeros((n_lms, 3, 3), dtype=dtype, device=dev)
        H_ll.index_add_(0, lm_local, H_ll_obs)
        g_l = torch.zeros((n_lms, 3), dtype=dtype, device=dev)
        g_l.index_add_(0, lm_local, g_l_obs)

        # Damped H_ll^{-1}
        diag_l = torch.diagonal(H_ll, dim1=-2, dim2=-1)
        damp_l = torch.diag_embed(lam * torch.clamp(diag_l, min=1e-4))
        try:
            H_ll_inv = torch.linalg.inv(H_ll + damp_l)  # [n_lms, 3, 3]
        except RuntimeError:
            lam = min(1e6, lam * 10.0)
            continue

        # Camera-global Hessian H_cc [p_c, p_c] and g_c [p_c]
        H_cc = torch.zeros((p_c, p_c), dtype=dtype, device=dev)
        g_c = torch.zeros((p_c,), dtype=dtype, device=dev)

        # Pose-pose diagonal blocks
        H_pp_obs = Jw_p.transpose(-1, -2) @ Jw_p  # [K, 6, 6]
        g_p_obs = (Jw_p.transpose(-1, -2) @ rw.unsqueeze(-1)).squeeze(-1)  # [K, 6]
        H_pp = torch.zeros((n_cams, 6, 6), dtype=dtype, device=dev)
        H_pp.index_add_(0, obs_kf, H_pp_obs)
        g_p = torch.zeros((n_cams, 6), dtype=dtype, device=dev)
        g_p.index_add_(0, obs_kf, g_p_obs)
        idx_cam = torch.arange(n_cams, device=dev)
        for a in range(6):
            g_c[a::6][:n_cams] = g_p[:, a]
            for b in range(6):
                H_cc[idx_cam * 6 + a, idx_cam * 6 + b] = H_pp[:, a, b]

        # Pose-global & global-global blocks
        H_pg_obs = Jw_p.transpose(-1, -2) @ Jw_g  # [K, 6, p_g]
        H_pg = torch.zeros((n_cams, 6, p_g), dtype=dtype, device=dev)
        H_pg.index_add_(0, obs_kf, H_pg_obs)
        H_pg_flat = H_pg.reshape(p_pose, p_g)
        H_cc[:p_pose, p_pose:] = H_pg_flat
        H_cc[p_pose:, :p_pose] = H_pg_flat.T
        H_cc[p_pose:, p_pose:] = torch.einsum("kci,kcj->ij", Jw_g, Jw_g)
        g_c[p_pose:] = torch.einsum("kci,kc->i", Jw_g, rw)

        # Schur complement H_S = H_cc - H_cl @ H_ll_inv @ H_lc, summed over pairs of observations of one landmark:
        # a landmark is seen by few keyframes, so nearly all of H_cl is zero.
        H_pl_obs = Jw_p.transpose(-1, -2) @ Jw_l  # [K, 6, 3]
        H_gl_obs = Jw_g.transpose(-1, -2) @ Jw_l  # [K, p_g, 3]
        H_gl = torch.zeros((n_lms, p_g, 3), dtype=dtype, device=dev)
        H_gl.index_add_(0, lm_local, H_gl_obs)
        B_p = H_pl_obs @ H_ll_inv[lm_local]  # [K, 6, 3]
        B_g = H_gl @ H_ll_inv  # [n_lms, p_g, 3]

        S_pp = torch.zeros((n_cams * n_cams, 6, 6), dtype=dtype, device=dev)
        for first, second in pair_chunks:
            # B_p @ H_pl^T written out: a batched matmul of matrices this small is many times slower.
            left, right = B_p[first], H_pl_obs[second]
            block = left[:, :, None, 0] * right[:, None, :, 0]
            block.addcmul_(left[:, :, None, 1], right[:, None, :, 1])
            block.addcmul_(left[:, :, None, 2], right[:, None, :, 2])
            S_pp.index_add_(0, obs_kf[first] * n_cams + obs_kf[second], block)
        S_pg = torch.zeros((n_cams, 6, p_g), dtype=dtype, device=dev)
        S_pg.index_add_(0, obs_kf, B_p @ H_gl[lm_local].transpose(-1, -2))
        S_pg_flat = S_pg.reshape(p_pose, p_g)
        s_p_rhs = torch.zeros((n_cams, 6), dtype=dtype, device=dev)
        s_p_rhs.index_add_(0, obs_kf, (B_p @ g_l[lm_local].unsqueeze(-1)).squeeze(-1))

        H_S = H_cc.clone()
        H_S[:p_pose, :p_pose] -= S_pp.view(n_cams, n_cams, 6, 6).permute(0, 2, 1, 3).reshape(p_pose, p_pose)
        H_S[:p_pose, p_pose:] -= S_pg_flat
        H_S[p_pose:, :p_pose] -= S_pg_flat.T
        H_S[p_pose:, p_pose:] -= torch.einsum("mic,mjc->ij", B_g, H_gl)
        g_S = g_c.clone()
        g_S[:p_pose] -= s_p_rhs.reshape(p_pose)
        g_S[p_pose:] -= torch.einsum("mic,mc->i", B_g, g_l)

        # Add weak IMU/GPS priors + gauge anchor (vectorized)
        s_p = float(n_obs)
        dw = so3_log(cur_R_wb @ R_wb0.transpose(-1, -2))
        dt = cur_t_wb - t_wb0
        w_rot = s_p * lambda_rot / max(n_cams, 1)
        w_xy = s_p * lambda_xy / max(n_cams, 1)
        w_z = s_p * lambda_z / max(n_cams, 1)
        prior_w = torch.full((n_cams, 6), 0.0, dtype=dtype, device=dev)
        prior_w[:, :3] = w_rot
        prior_w[:, 3:5] = w_xy
        prior_w[:, 5] = w_z
        prior_w[0, :] += 100.0 * s_p
        prior_idx = torch.arange(p_pose, device=dev)
        prior_w_flat = prior_w.reshape(p_pose)
        prior_r_flat = torch.cat([dw, dt], dim=-1).reshape(p_pose)
        H_S[prior_idx, prior_idx] += prior_w_flat
        g_S[:p_pose] += prior_w_flat * prior_r_flat

        # Add cross-lens tie-point Gauss-Newton terms on global parameters
        if tie_uv_t is not None and tie_uv_b is not None and tie_uv_t.shape[0] > 0:
            rays_t0 = unproject_kb(
                tie_uv_t, cur_it[0], cur_it[1], cur_it[2], cur_it[3], cur_it[4], cur_it[5], cur_it[6], n_iters=4
            )
            rays_b0 = unproject_kb(
                tie_uv_b, cur_ib[0], cur_ib[1], cur_ib[2], cur_ib[3], cur_ib[4], cur_ib[5], cur_ib[6], n_iters=4
            )
            tie_r = _cross_lens_res(
                cur_R_cb_b, cur_t_lr, cur_it, cur_ib, rays_t_cached=rays_t0, rays_b_cached=rays_b0
            )
        else:
            rays_t0 = None
            rays_b0 = None
            tie_r = None
        if tie_r is not None:
            tie_px = torch.sqrt(torch.clamp((tie_r * tie_r).sum(dim=-1), min=1e-24))
            tw = torch.sqrt(lambda_cross_lens * _huber_weights(tie_px, huber_delta_px))
            # About a thousand ties, once per column: far too little work per call for the GPU.
            J_tie = torch.empty((tie_r.shape[0], 2, p_g), dtype=dtype)
            here = [v.cpu() for v in (cur_R_cb_b, cur_t_lr, cur_it, cur_ib)]
            rays_t0, rays_b0, tie_0 = rays_t0.cpu(), rays_b0.cpu(), tie_r.cpu()
            eps_cpu = eps_glob.cpu()
            for col in range(p_g):
                dg_p = torch.zeros(p_g, dtype=dtype)
                dg_p[col] = eps_cpu[col]
                Rb_p, tl_p, it_p, ib_p = _apply_glob(*here, dg_p)
                if optimize_intrinsics:
                    if independent_intrinsics:
                        rt_c = None if (6 <= col < 13) else rays_t0
                        rb_c = None if (13 <= col < 20) else rays_b0
                    else:
                        rt_c = None if (6 <= col < 13) else rays_t0
                        rb_c = None if (6 <= col < 13) else rays_b0
                else:
                    rt_c = rays_t0
                    rb_c = rays_b0
                tr_p = _cross_lens_res(Rb_p, tl_p, it_p, ib_p, rays_t_cached=rt_c, rays_b_cached=rb_c)
                assert tr_p is not None
                J_tie[:, :, col] = (tr_p - tie_0) / eps_cpu[col]
            Jt_w = J_tie.to(dev) * tw[:, None, None]
            rt_w = tie_r * tw[:, None]
            H_S[p_pose:, p_pose:] += torch.einsum("kci,kcj->ij", Jt_w, Jt_w)
            g_S[p_pose:] += torch.einsum("kci,kc->i", Jt_w, rt_w)

        # Soft conditioning on t_lr, principal point & higher-order k3, k4 (matches _total_cost c_reg)
        for d in range(3):
            H_S[p_pose + 3 + d, p_pose + 3 + d] += 1e4
            g_S[p_pose + 3 + d] += 1e4 * cur_t_lr[d]
        if optimize_intrinsics:
            if independent_intrinsics:
                for off, vec_c, vec_0 in ((6, cur_it, intr_t0), (13, cur_ib, intr_b0)):
                    H_S[p_pose + off + 1, p_pose + off + 1] += 1e-2
                    g_S[p_pose + off + 1] += 1e-2 * (vec_c[1] - vec_0[1])
                    H_S[p_pose + off + 2, p_pose + off + 2] += 1e-2
                    g_S[p_pose + off + 2] += 1e-2 * (vec_c[2] - vec_0[2])
                    H_S[p_pose + off + 5, p_pose + off + 5] += 1e1
                    g_S[p_pose + off + 5] += 1e1 * vec_c[5]
                    H_S[p_pose + off + 6, p_pose + off + 6] += 1e1
                    g_S[p_pose + off + 6] += 1e1 * vec_c[6]
            else:
                off = 6
                H_S[p_pose + off + 5, p_pose + off + 5] += 1e1
                g_S[p_pose + off + 5] += 1e1 * cur_ib[5]
                H_S[p_pose + off + 6, p_pose + off + 6] += 1e1
                g_S[p_pose + off + 6] += 1e1 * cur_ib[6]

        diag_S = torch.clamp(torch.diagonal(H_S), min=1e-4)
        H_S_damped = H_S + torch.diag(lam * diag_S)
        try:
            dx_c = torch.linalg.solve(H_S_damped, -g_S)
        except RuntimeError:
            lam = min(1e6, lam * 10.0)
            continue

        if not bool(torch.isfinite(dx_c).all().item()):
            lam = min(1e6, lam * 10.0)
            continue

        # Back-substitute landmark steps dx_l = -H_ll_inv @ (g_l + H_lc @ dx_c)
        rhs_l = g_l.clone()
        dx_p_obs = dx_c[:p_pose].reshape(n_cams, 6)[obs_kf]  # [K, 6]
        dx_g = dx_c[p_pose:]
        rhs_l_obs = (
            torch.bmm(H_pl_obs.transpose(-1, -2), dx_p_obs.unsqueeze(-1)).squeeze(-1)
            + torch.einsum("kgi,g->ki", H_gl_obs, dx_g)
        )
        rhs_l.index_add_(0, lm_local, rhs_l_obs)
        dx_l = -torch.bmm(H_ll_inv, rhs_l.unsqueeze(-1)).squeeze(-1)

        if not bool(torch.isfinite(dx_l).all().item()):
            lam = min(1e6, lam * 10.0)
            continue

        # Trial update
        dx_poses = dx_c[:p_pose].reshape(n_cams, 6)
        cand_R_wb = so3_exp(dx_poses[:, :3]) @ cur_R_wb
        cand_t_wb = cur_t_wb + dx_poses[:, 3:]
        cand_R_cb_b, cand_t_lr, cand_it, cand_ib = _apply_glob(cur_R_cb_b, cur_t_lr, cur_it, cur_ib, dx_g)
        cand_lms = cur_lms + dx_l

        cand_cost = _total_cost(cand_R_wb, cand_t_wb, cand_R_cb_b, cand_t_lr, cand_lms, cand_it, cand_ib)
        if math.isfinite(cand_cost) and cand_cost < cur_cost:
            rel_imp = (cur_cost - cand_cost) / max(cur_cost, 1e-9)
            cur_R_wb, cur_t_wb = cand_R_wb, cand_t_wb
            cur_R_cb_b, cur_t_lr = cand_R_cb_b, cand_t_lr
            cur_lms, cur_it, cur_ib = cand_lms, cand_it, cand_ib
            cur_cost = cand_cost
            lam = max(1e-6, lam / 3.0)
            if rel_imp < 1e-6:
                break
        else:
            lam = min(1e6, lam * 5.0)
            if lam >= 1e6:
                break

    lms_out = lms.clone()
    lms_out[uniq_lms] = cur_lms
    return cur_R_wb, cur_t_wb, cur_R_cb_b, cur_t_lr, lms_out, cur_it, cur_ib


def run_joint_bundle_adjustment(
    R_wb_init: np.ndarray,          # [N, 3, 3]
    t_wb_init: np.ndarray,          # [N, 3] centered local ENU
    R_cb_top_init: np.ndarray,      # [3, 3]
    R_cb_bot_init: np.ndarray,      # [3, 3]
    landmarks_init: np.ndarray,     # [M, 3]
    tracks: list[list[tuple[int, int, float, float]]],
    intrinsics_init: dict[str, float],
    *,
    intrinsics_top_init: dict[str, float] | None = None,
    intrinsics_bot_init: dict[str, float] | None = None,
    cross_lens_ties: list[tuple[int, float, float, float, float]] | None = None,
    independent_intrinsics: bool = True,
    use_schur_lm: bool = True,
    lm_iters: int = 20,
    lambda_cross_lens: float = 2.0,
    device: str = "cuda:0",
    stage_a_iters: int = 250,
    stage_b_iters: int = 200,
    lr_pose: float = 1e-2,
    lr_lm: float = 3e-2,
    lr_rig: float = 5e-3,
    lr_intr: float = 2e-2,
    huber_delta_px: float = 1.5,
    outlier_px: float = 3.0,
    lambda_rot: float = 0.2,
    lambda_xy: float = 0.02,
    lambda_z: float = 0.02,
    lambda_intr_reg: float = 1e-2,
    optimize_intrinsics: bool = True,
    lbfgs_polish_iters: int = 25,
    limit_mb: float = M3_BA_VRAM_LIMIT_MB,
) -> dict[str, Any]:
    """Run two-stage joint Visual-Inertial-Rig Bundle Adjustment with Schur-LM polish on CUDA."""
    t0 = time.perf_counter()
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")
    dtype = torch.float64

    obs_kf_np, obs_lens_np, obs_lm_np, obs_uv_np = _flatten_observations(tracks)
    n_cams = len(R_wb_init)
    n_lms = len(landmarks_init)
    if len(obs_kf_np) == 0 or n_cams == 0 or n_lms == 0:
        raise ValueError("BA requires non-empty cameras, landmarks, and observations.")

    it0_d = intrinsics_top_init if intrinsics_top_init is not None else intrinsics_init
    ib0_d = intrinsics_bot_init if intrinsics_bot_init is not None else intrinsics_init

    with VRAMTracker(limit_mb=limit_mb, enforce=False, label="m3-joint-ba") as tracker:
        R_wb0 = torch.tensor(R_wb_init, dtype=dtype, device=dev)
        t_wb0 = torch.tensor(t_wb_init, dtype=dtype, device=dev)
        R_cb0_top = torch.tensor(R_cb_top_init, dtype=dtype, device=dev)
        R_cb0_bot = torch.tensor(R_cb_bot_init, dtype=dtype, device=dev)

        d_omega_wb = torch.zeros((n_cams, 3), dtype=dtype, device=dev, requires_grad=True)
        t_wb = t_wb0.clone().detach().requires_grad_(True)
        lms = torch.tensor(landmarks_init, dtype=dtype, device=dev, requires_grad=True)

        d_omega_top = torch.zeros(3, dtype=dtype, device=dev, requires_grad=False)
        d_omega_bot = torch.zeros(3, dtype=dtype, device=dev, requires_grad=True)
        t_lr = torch.zeros(3, dtype=dtype, device=dev, requires_grad=False)

        def _intr_vec(d: dict[str, float]) -> torch.Tensor:
            return torch.tensor(
                [
                    float(d["f"]),
                    float(d["cx"]),
                    float(d["cy"]),
                    float(d.get("k1", 0.0)),
                    float(d.get("k2", 0.0)),
                    float(d.get("k3", 0.0)),
                    float(d.get("k4", 0.0)),
                ],
                dtype=dtype,
                device=dev,
            )

        intr_t0 = _intr_vec(it0_d)
        intr_b0 = _intr_vec(ib0_d)
        intr_t_p = intr_t0.clone().detach()
        intr_b_p = intr_b0.clone().detach()

        obs_kf = torch.tensor(obs_kf_np, dtype=torch.long, device=dev)
        obs_lens = torch.tensor(obs_lens_np, dtype=torch.long, device=dev)
        obs_lm = torch.tensor(obs_lm_np, dtype=torch.long, device=dev)
        obs_uv = torch.tensor(obs_uv_np, dtype=dtype, device=dev)

        tie_kf: torch.Tensor | None = None
        tie_uv_t: torch.Tensor | None = None
        tie_uv_b: torch.Tensor | None = None
        if cross_lens_ties:
            tie_kf = torch.tensor([x[0] for x in cross_lens_ties], dtype=torch.long, device=dev)
            tie_uv_t = torch.tensor([[x[1], x[2]] for x in cross_lens_ties], dtype=dtype, device=dev)
            tie_uv_b = torch.tensor([[x[3], x[4]] for x in cross_lens_ties], dtype=dtype, device=dev)

        def _cur_intr() -> tuple[torch.Tensor, torch.Tensor]:
            if independent_intrinsics:
                return intr_t_p, intr_b_p
            return intr_b_p, intr_b_p

        def _forward_errors(
            kf_idx: torch.Tensor,
            lens_idx: torch.Tensor,
            lm_idx: torch.Tensor,
            uv_gt: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            R_wb_cur = so3_exp(d_omega_wb) @ R_wb0
            R_cb_t = R_cb0_top
            R_cb_b = so3_exp(d_omega_bot) @ R_cb0_bot
            R_bw_obs = R_wb_cur[kf_idx].transpose(-1, -2)
            t_wb_obs = t_wb[kf_idx]
            is_bot = lens_idx == 1
            R_cb_obs = torch.where(is_bot[:, None, None], R_cb_b[None], R_cb_t[None])
            t_cb_obs = torch.where(is_bot[:, None], t_lr[None], torch.zeros(3, dtype=dtype, device=dev)[None])
            X_w = lms[lm_idx]
            X_b = (R_bw_obs @ (X_w - t_wb_obs).unsqueeze(-1)).squeeze(-1)
            X_c = (R_cb_obs @ X_b.unsqueeze(-1)).squeeze(-1) + t_cb_obs
            it_c, ib_c = _cur_intr()
            f_v = torch.where(is_bot, ib_c[0], it_c[0])
            cx_v = torch.where(is_bot, ib_c[1], it_c[1])
            cy_v = torch.where(is_bot, ib_c[2], it_c[2])
            k1_v = torch.where(is_bot, ib_c[3], it_c[3])
            k2_v = torch.where(is_bot, ib_c[4], it_c[4])
            k3_v = torch.where(is_bot, ib_c[5], it_c[5])
            k4_v = torch.where(is_bot, ib_c[6], it_c[6])
            uv_pred, _rad, _valid = project_kb(X_c, f_v, cx_v, cy_v, k1_v, k2_v, k3_v, k4_v)
            err_vec = uv_pred - uv_gt
            err_px = torch.sqrt(torch.clamp((err_vec * err_vec).sum(dim=-1), min=1e-24))
            return err_vec, err_px, R_wb_cur

        def _compute_loss(
            kf_idx: torch.Tensor,
            lens_idx: torch.Tensor,
            lm_idx: torch.Tensor,
            uv_gt: torch.Tensor,
            *,
            include_tie: bool = True,
        ) -> torch.Tensor:
            err_vec, _err_px, _ = _forward_errors(kf_idx, lens_idx, lm_idx, uv_gt)
            loss_reproj = F.huber_loss(err_vec, torch.zeros_like(err_vec), delta=huber_delta_px, reduction="mean")
            loss_rot = (d_omega_wb * d_omega_wb).sum(dim=-1).mean()
            dt = t_wb - t_wb0
            loss_xy = (dt[:, 0] ** 2 + dt[:, 1] ** 2).mean()
            loss_z = (dt[:, 2] ** 2).mean()
            loss_anchor = (d_omega_wb[0] ** 2).sum() + (dt[0] ** 2).sum()
            loss = loss_reproj + lambda_rot * loss_rot + lambda_xy * loss_xy + lambda_z * loss_z + 10.0 * loss_anchor

            if include_tie and tie_uv_t is not None and tie_uv_b is not None and tie_uv_t.shape[0] > 0:
                it_c, ib_c = _cur_intr()
                R_cb_b = so3_exp(d_omega_bot) @ R_cb0_bot
                R_bt = R_cb_b @ R_cb0_top.T
                rays_t = unproject_kb(tie_uv_t, it_c[0], it_c[1], it_c[2], it_c[3], it_c[4], it_c[5], it_c[6], n_iters=6)
                X_b = (R_bt @ (40.0 * rays_t).unsqueeze(-1)).squeeze(-1) + t_lr[None]
                uv_bp, _, _ = project_kb(X_b, ib_c[0], ib_c[1], ib_c[2], ib_c[3], ib_c[4], ib_c[5], ib_c[6])
                tie_loss = F.huber_loss(uv_bp - tie_uv_b, torch.zeros_like(tie_uv_b), delta=huber_delta_px, reduction="mean")
                loss = loss + lambda_cross_lens * tie_loss

            if optimize_intrinsics and intr_b_p.requires_grad:
                it_c, ib_c = _cur_intr()
                loss = loss + lambda_intr_reg * (
                    ((ib_c[1] - intr_b0[1]) / 200.0) ** 2
                    + ((ib_c[2] - intr_b0[2]) / 200.0) ** 2
                    + 0.1 * (ib_c[5] ** 2 + ib_c[6] ** 2)
                    + (t_lr ** 2).sum()
                )
                if independent_intrinsics:
                    loss = loss + lambda_intr_reg * (
                        ((it_c[1] - intr_t0[1]) / 200.0) ** 2
                        + ((it_c[2] - intr_t0[2]) / 200.0) ** 2
                        + 0.1 * (it_c[5] ** 2 + it_c[6] ** 2)
                    )
            return loss

        # --- Stage A: Fixed intrinsics, optimize poses + landmarks + R_cb_bot ---
        eff_stage_a = min(int(stage_a_iters), 120) if use_schur_lm else int(stage_a_iters)
        if eff_stage_a > 0:
            opt_a = torch.optim.Adam(
                [
                    {"params": [d_omega_wb, t_wb], "lr": lr_pose},
                    {"params": [lms], "lr": lr_lm},
                    {"params": [d_omega_bot], "lr": lr_rig},
                ]
            )
            sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(1, eff_stage_a))
            for _ in range(eff_stage_a):
                opt_a.zero_grad(set_to_none=True)
                loss = _compute_loss(obs_kf, obs_lens, obs_lm, obs_uv, include_tie=not use_schur_lm)
                loss.backward()
                opt_a.step()
                sched_a.step()

        # --- Second-order Schur-LM path (skip Stage B Adam to avoid scale-invariance drift) ---
        if use_schur_lm and len(obs_kf) >= 20:
            with torch.no_grad():
                _ev, err_px_a, _ = _forward_errors(obs_kf, obs_lens, obs_lm, obs_uv)
                loose_thresh = max(float(outlier_px) * 3.0, 8.0)
                keep_loose = err_px_a <= loose_thresh
                if int(keep_loose.sum().item()) >= 20:
                    obs_kf_1 = obs_kf[keep_loose]
                    obs_lens_1 = obs_lens[keep_loose]
                    obs_lm_1 = obs_lm[keep_loose]
                    obs_uv_1 = obs_uv[keep_loose]
                else:
                    obs_kf_1, obs_lens_1, obs_lm_1, obs_uv_1 = obs_kf, obs_lens, obs_lm, obs_uv

                R_wb_cur = so3_exp(d_omega_wb.detach()) @ R_wb0
                t_wb_cur = t_wb.detach().clone()
                R_cb_b_cur = so3_exp(d_omega_bot.detach()) @ R_cb0_bot
                t_lr_cur = t_lr.detach().clone()
                lms_cur = lms.detach().clone()
                it_cur, ib_cur = _cur_intr()
                it_cur = it_cur.detach().clone()
                ib_cur = ib_cur.detach().clone()

                # Pass 1: Loose Huber Schur-LM to jointly calibrate poses, rig & independent 4-term KB intrinsics
                R_wb_cur, t_wb_cur, R_cb_b_cur, t_lr_cur, lms_cur, it_cur, ib_cur = _run_schur_lm_polish(
                    R_wb_cur,
                    t_wb_cur,
                    R_cb0_top,
                    R_cb_b_cur,
                    t_lr_cur,
                    lms_cur,
                    it_cur,
                    ib_cur,
                    obs_kf_1,
                    obs_lens_1,
                    obs_lm_1,
                    obs_uv_1,
                    R_wb0=R_wb0,
                    t_wb0=t_wb0,
                    intr_t0=intr_t0,
                    intr_b0=intr_b0,
                    tie_kf=tie_kf,
                    tie_uv_t=tie_uv_t,
                    tie_uv_b=tie_uv_b,
                    independent_intrinsics=independent_intrinsics,
                    optimize_intrinsics=optimize_intrinsics,
                    huber_delta_px=max(float(huber_delta_px), 2.0),
                    lambda_rot=lambda_rot,
                    lambda_xy=lambda_xy,
                    lambda_z=lambda_z,
                    lambda_cross_lens=lambda_cross_lens,
                    lm_iters=max(15, int(lm_iters)),
                )

                # Tight outlier pruning after intrinsic calibration
                R_bw_1 = R_wb_cur[obs_kf_1].transpose(-1, -2)
                is_bot_1 = obs_lens_1 == 1
                R_cb_1 = torch.where(is_bot_1[:, None, None], R_cb_b_cur[None], R_cb0_top[None])
                t_cb_1 = torch.where(is_bot_1[:, None], t_lr_cur[None], torch.zeros(3, dtype=dtype, device=dev)[None])
                X_b_1 = (R_bw_1 @ (lms_cur[obs_lm_1] - t_wb_cur[obs_kf_1]).unsqueeze(-1)).squeeze(-1)
                X_c_1 = (R_cb_1 @ X_b_1.unsqueeze(-1)).squeeze(-1) + t_cb_1
                uv_1, _, _ = project_kb(
                    X_c_1,
                    torch.where(is_bot_1, ib_cur[0], it_cur[0]),
                    torch.where(is_bot_1, ib_cur[1], it_cur[1]),
                    torch.where(is_bot_1, ib_cur[2], it_cur[2]),
                    torch.where(is_bot_1, ib_cur[3], it_cur[3]),
                    torch.where(is_bot_1, ib_cur[4], it_cur[4]),
                    torch.where(is_bot_1, ib_cur[5], it_cur[5]),
                    torch.where(is_bot_1, ib_cur[6], it_cur[6]),
                )
                err_px_1 = torch.sqrt(torch.clamp(((uv_1 - obs_uv_1) ** 2).sum(dim=-1), min=1e-24))
                keep_tight = err_px_1 <= outlier_px
                if int(keep_tight.sum().item()) >= 20:
                    obs_kf_b = obs_kf_1[keep_tight]
                    obs_lens_b = obs_lens_1[keep_tight]
                    obs_lm_b = obs_lm_1[keep_tight]
                    obs_uv_b = obs_uv_1[keep_tight]
                else:
                    obs_kf_b, obs_lens_b, obs_lm_b, obs_uv_b = obs_kf_1, obs_lens_1, obs_lm_1, obs_uv_1

                # Pass 2: Tight inlier Schur-LM polish
                R_wb_cur, t_wb_cur, R_cb_b_cur, t_lr_cur, lms_cur, it_cur, ib_cur = _run_schur_lm_polish(
                    R_wb_cur,
                    t_wb_cur,
                    R_cb0_top,
                    R_cb_b_cur,
                    t_lr_cur,
                    lms_cur,
                    it_cur,
                    ib_cur,
                    obs_kf_b,
                    obs_lens_b,
                    obs_lm_b,
                    obs_uv_b,
                    R_wb0=R_wb0,
                    t_wb0=t_wb0,
                    intr_t0=intr_t0,
                    intr_b0=intr_b0,
                    tie_kf=tie_kf,
                    tie_uv_t=tie_uv_t,
                    tie_uv_b=tie_uv_b,
                    independent_intrinsics=independent_intrinsics,
                    optimize_intrinsics=optimize_intrinsics,
                    huber_delta_px=huber_delta_px,
                    lambda_rot=lambda_rot,
                    lambda_xy=lambda_xy,
                    lambda_z=lambda_z,
                    lambda_cross_lens=lambda_cross_lens,
                    lm_iters=max(15, int(lm_iters)),
                )
        else:
            # --- Fallback first-order / L-BFGS path (reparameterize k1..k4 instead of scaling Adam grads) ---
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

            k_scale = torch.tensor([0.01, 0.005, 0.001, 0.0005], dtype=dtype, device=dev)
            intr_b_f = intr_b0[:3].clone().detach()
            intr_b_k = (intr_b0[3:] / k_scale).clone().detach()
            intr_t_f = intr_t0[:3].clone().detach()
            intr_t_k = (intr_t0[3:] / k_scale).clone().detach()

            def _cur_intr_reparam() -> tuple[torch.Tensor, torch.Tensor]:
                ib_v = torch.cat([intr_b_f, intr_b_k * k_scale])
                if independent_intrinsics:
                    it_v = torch.cat([intr_t_f, intr_t_k * k_scale])
                    return it_v, ib_v
                return ib_v, ib_v

            nonlocal_orig_cur_intr = _cur_intr
            _cur_intr = _cur_intr_reparam  # type: ignore[assignment]
            try:
                if stage_b_iters > 0:
                    params_b: list[dict[str, Any]] = [
                        {"params": [d_omega_wb, t_wb], "lr": lr_pose * 0.3},
                        {"params": [lms], "lr": lr_lm * 0.3},
                        {"params": [d_omega_bot], "lr": lr_rig * 0.5},
                    ]
                    if optimize_intrinsics:
                        t_lr.requires_grad_(True)
                        intr_b_f.requires_grad_(True)
                        intr_b_k.requires_grad_(True)
                        intr_b_p.requires_grad_(True)
                        params_b.append({"params": [intr_b_f, intr_b_k], "lr": lr_intr * 0.5})
                        params_b.append({"params": [t_lr], "lr": lr_rig * 0.2})
                        if independent_intrinsics:
                            intr_t_f.requires_grad_(True)
                            intr_t_k.requires_grad_(True)
                            intr_t_p.requires_grad_(True)
                            params_b.append({"params": [intr_t_f, intr_t_k], "lr": lr_intr * 0.5})
                    opt_b = torch.optim.Adam(params_b)
                    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, stage_b_iters))
                    for _ in range(stage_b_iters):
                        opt_b.zero_grad(set_to_none=True)
                        loss = _compute_loss(obs_kf_b, obs_lens_b, obs_lm_b, obs_uv_b)
                        loss.backward()
                        opt_b.step()
                        sched_b.step()

                if lbfgs_polish_iters > 0:
                    lbfgs_params = [d_omega_wb, t_wb, lms, d_omega_bot]
                    if optimize_intrinsics and intr_b_f.requires_grad:
                        lbfgs_params.extend([t_lr, intr_b_f, intr_b_k])
                        if independent_intrinsics:
                            lbfgs_params.extend([intr_t_f, intr_t_k])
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
                        lv = _compute_loss(obs_kf_b, obs_lens_b, obs_lm_b, obs_uv_b)
                        lv.backward()
                        return lv

                    opt_l.step(_closure)

                with torch.no_grad():
                    R_wb_cur = so3_exp(d_omega_wb.detach()) @ R_wb0
                    t_wb_cur = t_wb.detach().clone()
                    R_cb_b_cur = so3_exp(d_omega_bot.detach()) @ R_cb0_bot
                    t_lr_cur = t_lr.detach().clone()
                    lms_cur = lms.detach().clone()
                    it_cur, ib_cur = _cur_intr()
                    it_cur = it_cur.detach().clone()
                    ib_cur = ib_cur.detach().clone()
            finally:
                _cur_intr = nonlocal_orig_cur_intr  # type: ignore[assignment]

        # --- Final metrics ---
        with torch.no_grad():
            R_bw_obs = R_wb_cur[obs_kf_b].transpose(-1, -2)
            is_bot = obs_lens_b == 1
            R_cb_obs = torch.where(is_bot[:, None, None], R_cb_b_cur[None], R_cb0_top[None])
            t_cb_obs = torch.where(is_bot[:, None], t_lr_cur[None], torch.zeros(3, dtype=dtype, device=dev)[None])
            X_b = (R_bw_obs @ (lms_cur[obs_lm_b] - t_wb_cur[obs_kf_b]).unsqueeze(-1)).squeeze(-1)
            X_c = (R_cb_obs @ X_b.unsqueeze(-1)).squeeze(-1) + t_cb_obs
            f_v = torch.where(is_bot, ib_cur[0], it_cur[0])
            cx_v = torch.where(is_bot, ib_cur[1], it_cur[1])
            cy_v = torch.where(is_bot, ib_cur[2], it_cur[2])
            k1_v = torch.where(is_bot, ib_cur[3], it_cur[3])
            k2_v = torch.where(is_bot, ib_cur[4], it_cur[4])
            k3_v = torch.where(is_bot, ib_cur[5], it_cur[5])
            k4_v = torch.where(is_bot, ib_cur[6], it_cur[6])
            uv_pred, _, _ = project_kb(X_c, f_v, cx_v, cy_v, k1_v, k2_v, k3_v, k4_v)
            final_err_px = torch.sqrt(torch.clamp(((uv_pred - obs_uv_b) ** 2).sum(dim=-1), min=1e-24))

            cross_lens_reproj_px: float | None = None
            if tie_uv_t is not None and tie_uv_b is not None and tie_uv_t.shape[0] > 0:
                R_bt = R_cb_b_cur @ R_cb0_top.T
                rays_t = unproject_kb(tie_uv_t, it_cur[0], it_cur[1], it_cur[2], it_cur[3], it_cur[4], it_cur[5], it_cur[6], n_iters=8)
                X_bt = (R_bt @ (40.0 * rays_t).unsqueeze(-1)).squeeze(-1) + t_lr_cur[None]
                uv_bp, _, _ = project_kb(X_bt, ib_cur[0], ib_cur[1], ib_cur[2], ib_cur[3], ib_cur[4], ib_cur[5], ib_cur[6])
                cross_lens_reproj_px = round(
                    float(torch.linalg.norm(uv_bp - tie_uv_b, dim=-1).median().item()), 4
                )

            err_np = final_err_px.cpu().numpy()
            mean_reproj = float(np.mean(err_np))
            p95_reproj = float(np.percentile(err_np, 95))

            rot_diffs_deg: list[float] = []
            for i in range(n_cams - 1):
                R_rel_imu = R_wb0[i].transpose(-1, -2) @ R_wb0[i + 1]
                R_rel_ba = R_wb_cur[i].transpose(-1, -2) @ R_wb_cur[i + 1]
                ang = torch.linalg.norm(so3_log(R_rel_imu.transpose(-1, -2) @ R_rel_ba)).item()
                rot_diffs_deg.append(math.degrees(ang))
            rot_cons_deg = float(np.median(rot_diffs_deg)) if rot_diffs_deg else 0.0

            R_wb_out = R_wb_cur.cpu().numpy()
            t_wb_out = t_wb_cur.cpu().numpy()
            R_cb_top_out = R_cb0_top.cpu().numpy()
            R_cb_bot_out = R_cb_b_cur.cpu().numpy()
            t_lr_out = t_lr_cur.cpu().numpy()
            lms_out = lms_cur.cpu().numpy()

            def _to_intr_dict(v: torch.Tensor) -> dict[str, float]:
                vals = v.cpu().tolist()
                return {
                    "f": float(vals[0]),
                    "cx": float(vals[1]),
                    "cy": float(vals[2]),
                    "k1": float(vals[3]),
                    "k2": float(vals[4]),
                    "k3": float(vals[5]),
                    "k4": float(vals[6]),
                }

            intr_top_out = _to_intr_dict(it_cur)
            intr_bot_out = _to_intr_dict(ib_cur)
            kept_obs_count = int(len(obs_kf_b))
            kept_lm_ids = np.unique(obs_lm_b.cpu().numpy())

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
        "intrinsics": intr_bot_out,
        "intrinsics_top": intr_top_out,
        "intrinsics_bot": intr_bot_out,
        "landmarks_xyz": lms_out[kept_lm_ids],
        "landmark_ids": kept_lm_ids,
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
            "cross_lens_reproj_px": cross_lens_reproj_px,
            "cross_lens_matches": int(len(cross_lens_ties) if cross_lens_ties else 0),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "peak_vram_mb": tracker.peak_allocated_mb,
        },
    }
