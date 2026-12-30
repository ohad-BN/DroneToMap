"""Temporal sequential + global polish fisheye 3DGS trainer (M4.P3.2)."""
from __future__ import annotations

import bisect
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gsplat.optimizers import SelectiveAdam
from gsplat.strategy import DefaultStrategy, MCMCStrategy

from d2m.blindspots.regularizers import (
    anisotropy_scale_loss,
    depth_to_normals_fisheye,
    edge_aware_normal_smoothness_loss,
    masked_depth_loss,
)
from d2m.blindspots.visdom import compute_gaussian_visibility, prune_visdom_floaters
from d2m.gs.bilagrid import BilateralGridAppearance, select_auto_bilagrid_shape
from d2m.gs.dataset import StreamingFisheyeDataset
from d2m.gs.init_points import GaussianModel, init_gaussians_from_landmarks, init_gaussians_hybrid
from d2m.gs.rasterizer import masked_photometric_loss, psnr_metric, render_fisheye
from d2m.gs.skybox import DirectionalSkybox, estimate_sky_init_rgb
from d2m.gs.temporal import seed_gaussians_from_frame
from d2m.vram import VRAMTracker, release_cuda_cache


class _DatasetLike(Protocol):
    train_kf_positions: list[int]
    train_views: list[tuple[int, int]]
    sparse_xyz: np.ndarray | None
    scene_scale_m: float

    def get_view(self, kf_pos: int, lens_id: int, device: str | torch.device = "cuda:0") -> Any: ...


@dataclass
class TrainConfig:
    total_iters: int = 9000
    stage1_iters: int = 1000
    sh_degree: int = 3
    sh_ramp_every: int = 1500
    max_gaussians: int = 300_000
    max_init_gaussians: int = 25_000
    seed_stride: int = 10
    max_new_per_frame: int = 2500
    min_seed_depth_m: float = 1.2
    min_cam_clearance_m: float = 0.7
    lambda_ssim: float = 0.2
    lambda_scale_reg: float = 0.01
    refine_start_iter: int = 300
    refine_stop_iter: int | None = None
    refine_every: int = 100
    reset_every: int = 2500
    grow_grad2d: float = 0.0002
    prune_opa: float = 0.005
    lambda_depth: float = 0.0
    lambda_normal: float = 0.0
    lambda_aniso: float = 0.0
    visdom_min_views: int = 0
    visdom_prune_at_frac: float = 0.5
    pose_refine_lr: float = 0.0
    persist_pose_refine: bool = True
    with_ut: bool = False
    init_mode: str = "hybrid"
    sky_shell_points: int = 2_000
    absgrad: bool = False
    revised_opacity: bool = False
    pause_refine_after_reset: int = 0
    refine_scale2d_stop_iter: int | None = None
    rasterize_mode: str = "classic"
    use_selective_adam: bool = False
    consistent_scene_scale: bool = False
    exposure_comp: bool = False
    exp_anchor_weight: float = 0.05
    exp_offdiag_weight: float = 1.0
    appearance_mode: str | None = None
    bilagrid_shape: str = "auto"
    bilagrid_lr: float = 2e-3
    bilagrid_tv_weight: float = 10.0
    bilagrid_anchor_weight: float = 0.05
    skybox: bool = False
    skybox_res: int = 64
    skybox_lr: float = 1e-2
    skybox_tv_weight: float = 0.05
    importance_sampling: bool = False
    sky_weight: float = 0.25
    strategy: str = "default"
    mcmc_noise_lr: float = 5e5
    mcmc_opacity_reg: float = 0.01
    mcmc_scale_reg: float = 0.01
    rate_boost: float = 1.0
    rate_boost_steps: int = 0
    schedule_scale: float = 1.0
    vram_limit_mb: float = 7200.0
    seed: int = 42

    @classmethod
    def tier1_defaults(cls, **overrides: Any) -> "TrainConfig":
        """Preset enabling Tier-1 geometric regularization and VisDom floater pruning."""
        defaults: dict[str, Any] = {
            "lambda_depth": 0.03,
            "lambda_normal": 0.015,
            "lambda_aniso": 0.002,
            "visdom_min_views": 2,
        }
        defaults.update(overrides)
        return cls(**defaults)


@dataclass
class TrainResult:
    model: GaussianModel
    total_iters: int
    stage1_iters: int
    stage2_iters: int
    initial_gaussians: int
    final_gaussians: int
    temporal_seeded_gaussians: int
    opacity_resets_fired: int
    train_loss_start: float
    train_loss_end: float
    train_psnr_end: float
    train_time_s: float
    peak_vram_mb: float
    visdom_pruned_count: int = 0
    exposure_state: dict[str, Any] | None = None
    pose_state: dict[str, Any] | None = None
    skybox_state: dict[str, Any] | None = None
    bilagrid_state: dict[str, Any] | None = None
    strategy: str = "default"
    mcmc_relocated_total: int = 0
    mcmc_added_total: int = 0
    rate_boost: float = 1.0
    schedule_scale: float = 1.0


def build_optimizers(
    params: dict[str, nn.Parameter],
    scene_scale: float = 1.0,
    *,
    use_selective_adam: bool = False,
    consistent_scale: bool = False,
) -> dict[str, torch.optim.Optimizer]:
    """Create one optimizer per Gaussian parameter key (``SelectiveAdam`` or fused ``Adam``)."""
    eff_scale = max(float(scene_scale), 1.0) if consistent_scale else min(max(float(scene_scale), 1.0), 15.0)
    lrs = {
        "means": 1.6e-4 * eff_scale,
        "quats": 1.0e-3,
        "scales": 5.0e-3,
        "opacities": 5.0e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    is_cuda = bool(params["means"].is_cuda)
    if use_selective_adam and is_cuda:
        return {
            name: SelectiveAdam([{"params": [param], "lr": lrs[name]}], eps=1e-15, betas=(0.9, 0.999))
            for name, param in params.items()
        }
    if is_cuda:
        return {
            name: torch.optim.Adam([param], lr=lrs[name], eps=1e-15, fused=True)
            for name, param in params.items()
        }
    return {
        name: torch.optim.Adam([param], lr=lrs[name], eps=1e-15)
        for name, param in params.items()
    }


def compute_rate_boost_multiplier(
    step: int,
    rate_boost: float,
    rate_boost_steps: int,
) -> float:
    """Return LR multiplier for fast-schedule ``rate_boost`` with linear cooldown."""
    b = float(rate_boost)
    hold = int(rate_boost_steps)
    if b <= 1.0 or hold <= 0:
        return 1.0
    if step < hold:
        return b
    if step < 2 * hold:
        t = float(step - hold) / float(hold)
        return b + (1.0 - b) * t
    return 1.0


class TrackedMCMCStrategy(MCMCStrategy):
    """``MCMCStrategy`` subclass tracking relocated and newly added Gaussian counts."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.relocated_total: int = 0
        self.added_total: int = 0

    def _relocate_gs(self, params: Any, optimizers: Any, binoms: Any) -> int:
        n = int(super()._relocate_gs(params, optimizers, binoms))
        self.relocated_total += n
        return n

    def _add_new_gs(self, params: Any, optimizers: Any, binoms: Any) -> int:
        n = int(super()._add_new_gs(params, optimizers, binoms))
        self.added_total += n
        return n


class TrackedDefaultStrategy(DefaultStrategy):
    """``DefaultStrategy`` subclass counting executed opacity resets."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.opacity_resets_fired: int = 0

    def step_post_backward(
        self,
        params: dict[str, nn.Parameter] | nn.ParameterDict,
        optimizers: dict[str, torch.optim.Optimizer],
        state: dict[str, Any],
        step: int,
        info: dict[str, Any],
        packed: bool = False,
    ) -> None:
        super().step_post_backward(
            params=params,
            optimizers=optimizers,
            state=state,
            step=step,
            info=info,
            packed=packed,
        )
        if step < self.refine_stop_iter and step % self.reset_every == 0 and step > 0:
            self.opacity_resets_fired += 1


def _colors_from_params(params: dict[str, nn.Parameter], active_sh_degree: int, sh_degree: int) -> torch.Tensor:
    if active_sh_degree >= sh_degree:
        return torch.cat([params["sh0"], params["shN"]], dim=1)
    deg = max(0, int(active_sh_degree))
    k_rest = (deg + 1) ** 2 - 1
    if k_rest == 0:
        return params["sh0"]
    return torch.cat([params["sh0"], params["shN"][:, :k_rest, :]], dim=1)


def _assert_finite_model(model: GaussianModel) -> None:
    for name, param in model.to_param_dict().items():
        if not bool(torch.isfinite(param).all().item()):
            raise RuntimeError(f"Non-finite values detected in GaussianModel.{name}")


def _apply_se3_delta(
    viewmat: torch.Tensor,
    delta6: torch.Tensor,
    R_crop: torch.Tensor | None = None,
) -> torch.Tensor:
    """Left-multiply a ``[1, 4, 4]`` w2c viewmat by a small float32 SE(3) tangent delta ``[6]``.

    When *R_crop* is provided (e.g. ``single_lens`` mode where 5 crops share one physical lens
    pose delta), conjugates ``(R_d, trans)`` from the physical lens frame into the crop frame so
    ``T_crop_new == R_crop @ (T_delta_lens @ T_lens_from_world)``.
    """
    omega = delta6[:3]
    trans = delta6[3:]
    theta_sq = torch.dot(omega, omega)
    theta = torch.sqrt(theta_sq + 1e-12)
    zero = torch.zeros((), device=omega.device, dtype=omega.dtype)
    wx, wy, wz = omega[0], omega[1], omega[2]
    K = torch.stack(
        [
            torch.stack([zero, -wz, wy]),
            torch.stack([wz, zero, -wx]),
            torch.stack([-wy, wx, zero]),
        ]
    )
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype)
    sin_c = torch.where(theta < 1e-4, 1.0 - theta_sq / 6.0, torch.sin(theta) / theta)
    cos_c = torch.where(theta < 1e-4, 0.5 - theta_sq / 24.0, (1.0 - torch.cos(theta)) / (theta_sq + 1e-12))
    R_d = eye + sin_c * K + cos_c * (K @ K)

    if R_crop is not None:
        R_d = R_crop @ R_d @ R_crop.T
        trans = R_crop @ trans

    R_new = R_d @ viewmat[0, :3, :3]
    t_new = R_d @ viewmat[0, :3, 3] + trans
    out = viewmat.clone()
    out[0, :3, :3] = R_new
    out[0, :3, 3] = t_new
    return out


def compute_view_sampling_weights(
    dataset: Any,
    train_views: list[tuple[int, int]],
    *,
    sky_weight: float = 0.25,
) -> np.ndarray:
    """Compute normalized importance-sampling probabilities that downweight empty sky crops.

    Combines a crop prior (``bot_* = 1.0``, ``top_h* = 0.75``, ``top_up = sky_weight``) with
    fast ``128x128`` Laplacian/Sobel edge energy when images are resident in CPU cache.
    """
    n = len(train_views)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)

    import cv2  # type: ignore

    view_names = tuple(getattr(dataset, "view_names", ()))
    is_sl10 = len(view_names) == 10
    cache: Any = getattr(dataset, "_cache", None)
    if cache is None and hasattr(dataset, "parent"):
        cache = getattr(dataset.parent, "_cache", None)

    priors = np.empty((n,), dtype=np.float64)
    energies = np.full((n,), -1.0, dtype=np.float64)
    sw = max(0.05, float(sky_weight))

    for i, (kf, cid) in enumerate(train_views):
        if is_sl10:
            name = view_names[int(cid)]
            if name == "top_up":
                priors[i] = sw
            elif name.startswith("top_"):
                priors[i] = 0.75
            else:
                priors[i] = 1.0
        else:
            priors[i] = 1.0

        if cache is not None:
            img_u8 = cache.get((int(kf), int(cid)))
            if isinstance(img_u8, np.ndarray) and img_u8.ndim == 3 and img_u8.shape[0] >= 16:
                small = cv2.resize(img_u8, (128, 128), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                energies[i] = float(np.mean(np.abs(gx) + np.abs(gy)))

    has_e = energies >= 0.0
    if bool(has_e.any()):
        med = float(np.median(energies[has_e]))
        norm_e = np.ones((n,), dtype=np.float64)
        if med > 1e-6:
            norm_e[has_e] = np.clip(energies[has_e] / med, 0.25, 1.5)
        raw_w = priors * norm_e
    else:
        raw_w = priors

    raw_w = np.maximum(raw_w, 1e-6)
    return (raw_w / raw_w.sum()).astype(np.float64)


class TemporalFisheyeGSTrainer:
    """Two-stage trainer: Stage 1 temporal growth, Stage 2 global polish with opacity-reset guard."""

    def __init__(self, config: TrainConfig | None = None, *, device: str | torch.device = "cuda:0") -> None:
        self.config = config or TrainConfig()
        self.device = torch.device(device)

    def _run_step(
        self,
        params: dict[str, nn.Parameter],
        optimizers: dict[str, torch.optim.Optimizer],
        sample: Any,
        *,
        active_sh: int,
        sh_degree: int,
        strategy: TrackedDefaultStrategy | MCMCStrategy | None = None,
        state: dict[str, Any] | None = None,
        step: int = 0,
        lr_means: float = 1.6e-4,
        max_gaussians: int | None = None,
        cam_centers_t: torch.Tensor | None = None,
        refine_stop: int = 0,
        apply_tier1_reg: bool = False,
        visdom_prune_ctx: dict[str, Any] | None = None,
        pose_delta: torch.Tensor | None = None,
        pose_R_crop: torch.Tensor | None = None,
        pose_opt: torch.optim.Optimizer | None = None,
        exp_params: tuple[torch.Tensor, torch.Tensor] | None = None,
        exp_all_params: tuple[torch.Tensor, torch.Tensor] | None = None,
        exp_opt: torch.optim.Optimizer | None = None,
        skybox: DirectionalSkybox | None = None,
        skybox_opt: torch.optim.Optimizer | None = None,
        bilagrid: BilateralGridAppearance | None = None,
        bg_key_idx: int | None = None,
        bg_opt: torch.optim.Optimizer | None = None,
        compute_metrics: bool = True,
    ) -> tuple[float, float, int]:
        quats = params["quats"] / torch.clamp(torch.linalg.norm(params["quats"], dim=-1, keepdim=True), min=1e-8)
        scales_lin = torch.exp(torch.clamp(params["scales"], min=-12.0, max=4.0))
        opacities = torch.sigmoid(params["opacities"])
        colors = _colors_from_params(params, active_sh, sh_degree)
        eff_viewmat = (
            _apply_se3_delta(sample.viewmat, pose_delta, R_crop=pose_R_crop)
            if pose_delta is not None
            else sample.viewmat
        )
        cam_model = str(getattr(sample, "camera_model", "fisheye"))
        need_depth_render = bool(
            apply_tier1_reg and (self.config.lambda_depth > 0.0 or self.config.lambda_normal > 0.0)
        )
        r_mode = "RGB+ED" if need_depth_render else "RGB"
        use_absgrad = bool(self.config.absgrad and not isinstance(strategy, MCMCStrategy))

        pred_rgb, pred_alpha, pred_depth, meta = render_fisheye(
            means=params["means"],
            quats=quats,
            scales=scales_lin,
            opacities=opacities,
            colors=colors,
            viewmat=eff_viewmat,
            K=sample.K,
            width=int(sample.rgb.shape[1]),
            height=int(sample.rgb.shape[0]),
            sh_degree=active_sh,
            radial_coeffs=sample.radial,
            with_ut=self.config.with_ut if cam_model == "fisheye" else False,
            camera_model=cam_model,
            render_mode=r_mode,
            absgrad=use_absgrad,
            rasterize_mode=self.config.rasterize_mode,
        )
        if strategy is not None and state is not None:
            strategy.step_pre_backward(params, optimizers, state, step, meta)

        sky_reg: torch.Tensor | None = None
        exp_reg: torch.Tensor | None = None
        used_fused_sb = False
        if skybox is not None and pred_rgb.is_cuda and pred_rgb.dtype == torch.float32:
            from d2m.cuda_ops import fused_sky_bilagrid, load_cuda_ops

            if load_cuda_ops() is not None:
                h_img, w_img = int(sample.rgb.shape[0]), int(sample.rgb.shape[1])
                rays_cam = skybox.compute_camera_rays_cam(
                    sample.K, w_img, h_img,
                    camera_model=cam_model, radial_coeffs=sample.radial,
                    device=pred_rgb.device,
                )
                r_w2c = eff_viewmat[0, :3, :3] if eff_viewmat.ndim == 3 else eff_viewmat[:3, :3]
                bg_slice = (
                    bilagrid.grids[int(bg_key_idx)]
                    if (bilagrid is not None and bg_key_idx is not None)
                    else None
                )
                pred_rgb = fused_sky_bilagrid(
                    pred_rgb, pred_alpha, rays_cam, r_w2c,
                    skybox.faces_rgb, bg_slice,
                    horizon_mask=True,
                )
                used_fused_sb = True
                if skybox_opt is not None and float(self.config.skybox_tv_weight) > 0.0:
                    sky_reg = float(self.config.skybox_tv_weight) * skybox.tv_loss()
                if bilagrid is not None and bg_key_idx is not None and bg_opt is not None:
                    tv_w = float(self.config.bilagrid_tv_weight)
                    anc_w = float(self.config.bilagrid_anchor_weight)
                    reg_terms: list[torch.Tensor] = []
                    if tv_w > 0.0:
                        reg_terms.append(tv_w * bilagrid.tv_loss(bg_key_idx))
                    if anc_w > 0.0:
                        reg_terms.append(anc_w * bilagrid.identity_anchor_loss(bg_key_idx))
                    if reg_terms:
                        exp_reg = sum(reg_terms)

        if not used_fused_sb and skybox is not None:
            sky_rgb = skybox.sample_view(
                eff_viewmat,
                sample.K,
                int(sample.rgb.shape[1]),
                int(sample.rgb.shape[0]),
                camera_model=cam_model,
                radial_coeffs=sample.radial,
                horizon_mask=True,
            )
            pred_rgb = pred_rgb + (1.0 - pred_alpha).unsqueeze(-1) * sky_rgb
            if skybox_opt is not None and float(self.config.skybox_tv_weight) > 0.0:
                sky_reg = float(self.config.skybox_tv_weight) * skybox.tv_loss()

        if not used_fused_sb and bilagrid is not None and bg_key_idx is not None:
            pred_rgb = bilagrid(pred_rgb, bg_key_idx)
            if bg_opt is not None:
                tv_w = float(self.config.bilagrid_tv_weight)
                anc_w = float(self.config.bilagrid_anchor_weight)
                reg_terms = []
                if tv_w > 0.0:
                    reg_terms.append(tv_w * bilagrid.tv_loss(bg_key_idx))
                if anc_w > 0.0:
                    reg_terms.append(anc_w * bilagrid.identity_anchor_loss(bg_key_idx))
                if reg_terms:
                    exp_reg = sum(reg_terms)
        elif not used_fused_sb and exp_params is not None:
            exp_a, exp_b = exp_params
            pred_rgb = torch.einsum("hwc,dc->hwd", pred_rgb, exp_a) + exp_b
            if exp_opt is not None:
                eye3 = torch.eye(3, device=exp_a.device, dtype=exp_a.dtype)
                exp_reg = 1e-2 * ((exp_a - eye3).pow(2).mean() + exp_b.pow(2).mean())
                if self.config.exp_offdiag_weight > 0.0:
                    offdiag_mask = 1.0 - eye3
                    exp_reg = exp_reg + float(self.config.exp_offdiag_weight) * (
                        (exp_a * offdiag_mask).pow(2).sum()
                    )
                if exp_all_params is not None and self.config.exp_anchor_weight > 0.0:
                    all_a, all_b = exp_all_params
                    mean_a = all_a.mean(dim=0)
                    mean_b = all_b.mean(dim=0)
                    exp_reg = exp_reg + float(self.config.exp_anchor_weight) * (
                        (mean_a - eye3).pow(2).mean() + mean_b.pow(2).mean()
                    )

        photo_loss, _l1, _ssim = masked_photometric_loss(
            pred_rgb,
            sample.rgb,
            sample.mask,
            lambda_ssim=self.config.lambda_ssim,
            all_valid=bool(getattr(sample, "all_valid_mask", False)),
        )
        loss = photo_loss
        if sky_reg is not None:
            loss = loss + sky_reg
        if exp_reg is not None:
            loss = loss + exp_reg
        if self.config.lambda_scale_reg > 0.0:
            loss = loss + self.config.lambda_scale_reg * F.relu(scales_lin - 0.25).mean()
        if isinstance(strategy, MCMCStrategy):
            loss = (
                loss
                + float(self.config.mcmc_opacity_reg) * opacities.mean()
                + float(self.config.mcmc_scale_reg) * scales_lin.mean()
            )
        if apply_tier1_reg:
            if (
                self.config.lambda_depth > 0.0
                and pred_depth is not None
                and sample.depth_m.numel() > 0
            ):
                loss = loss + self.config.lambda_depth * masked_depth_loss(
                    pred_depth,
                    sample.depth_m,
                    sample.mask,
                    alpha=pred_alpha,
                )
            if self.config.lambda_normal > 0.0 and pred_depth is not None:
                pred_normals = depth_to_normals_fisheye(pred_depth, sample.K, sample.radial)
                loss = loss + self.config.lambda_normal * edge_aware_normal_smoothness_loss(
                    pred_normals,
                    sample.rgb,
                    sample.mask,
                )
            if self.config.lambda_aniso > 0.0:
                loss = loss + self.config.lambda_aniso * anisotropy_scale_loss(scales_lin)
        if compute_metrics and not bool(torch.isfinite(loss).item()):
            raise RuntimeError(f"Non-finite training loss at step {step}: {loss.item()}")

        loss.backward()
        use_masked_mcmc = False
        if isinstance(strategy, MCMCStrategy) and params["means"].is_cuda:
            from d2m.cuda_ops import load_cuda_ops, masked_adam_step

            use_masked_mcmc = load_cuda_ops() is not None

        vis_mask: torch.Tensor | None = None
        if use_masked_mcmc or any(isinstance(opt, SelectiveAdam) for opt in optimizers.values()):
            n_gs = params["means"].shape[0]
            if "gaussian_ids" in meta:
                vis_mask = torch.zeros(n_gs, dtype=torch.bool, device=params["means"].device)
                vis_mask[meta["gaussian_ids"]] = True
            else:
                radii = meta["radii"]
                vis_mask = (radii > 0).all(dim=-1)
                if vis_mask.ndim > 1:
                    vis_mask = vis_mask.any(dim=0)
        for opt in optimizers.values():
            if isinstance(opt, SelectiveAdam):
                opt.step(visibility=vis_mask)
            elif use_masked_mcmc and vis_mask is not None:
                with torch.no_grad():
                    for group in opt.param_groups:
                        lr_g = float(group["lr"])
                        b1, b2 = group["betas"]
                        eps_g = float(group["eps"])
                        for p in group["params"]:
                            if p.grad is None:
                                continue
                            st = opt.state[p]
                            if not st:
                                st["step"] = torch.tensor(0.0, device=p.device, dtype=torch.float32)
                                st["exp_avg"] = torch.zeros_like(p, memory_format=torch.contiguous_format)
                                st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.contiguous_format)
                            st["step"] += 1.0
                            step_i = int(st["step"].item())
                            masked_adam_step(
                                p, p.grad, st["exp_avg"], st["exp_avg_sq"], vis_mask,
                                lr=lr_g, beta1=float(b1), beta2=float(b2), eps=eps_g, step_t=step_i,
                            )
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
        if pose_opt is not None:
            pose_opt.step()
            pose_opt.zero_grad(set_to_none=True)
        if exp_opt is not None:
            exp_opt.step()
            exp_opt.zero_grad(set_to_none=True)
        if skybox_opt is not None:
            skybox_opt.step()
            skybox_opt.zero_grad(set_to_none=True)
        if bg_opt is not None:
            bg_opt.step()
            bg_opt.zero_grad(set_to_none=True)

        visdom_pruned_step = 0
        if strategy is not None and state is not None:
            if visdom_prune_ctx is not None:
                with torch.no_grad():
                    vis_count = compute_gaussian_visibility(
                        params["means"].detach(),
                        visdom_prune_ctx["cameras"],
                        visdom_prune_ctx["train_views"],
                        active_mask_frac=0.98,
                        device=self.device,
                    )
                    keep_mask, v_report = prune_visdom_floaters(
                        params["means"].detach(),
                        torch.sigmoid(params["opacities"].detach()),
                        vis_count,
                        min_views=int(visdom_prune_ctx["min_views"]),
                        path_centers=visdom_prune_ctx["path_centers"],
                    )
                    drop_mask = ~keep_mask
                    if bool(drop_mask.any()) and int(keep_mask.sum().item()) > 100:
                        params["opacities"].data[drop_mask] = -10.0
                        visdom_pruned_step = int(drop_mask.sum().item())
                    print(
                        f"[M5 VisDom] step {step}: pruned={visdom_pruned_step} "
                        f"(low_vis={v_report.pruned_low_vis}, sky={v_report.pruned_sky_floater})",
                        flush=True,
                    )
            if (
                cam_centers_t is not None
                and self.config.min_cam_clearance_m > 0.0
                and step > self.config.refine_start_iter
                and step % self.config.refine_every == 0
                and step < refine_stop
                and (
                    self.config.pause_refine_after_reset <= 0
                    or self.config.reset_every <= 0
                    or (step % self.config.reset_every) >= self.config.pause_refine_after_reset
                )
            ):
                with torch.no_grad():
                    min_dist = torch.cdist(params["means"].detach(), cam_centers_t).min(dim=1).values
                    too_close = min_dist < float(self.config.min_cam_clearance_m)
                    if bool(too_close.any()):
                        params["opacities"].data[too_close] = -10.0
            if isinstance(strategy, MCMCStrategy):
                strategy.step_post_backward(
                    params=params,
                    optimizers=optimizers,
                    state=state,
                    step=step,
                    info=meta,
                    lr=lr_means,
                )
            else:
                saved_grow_2d = strategy.grow_grad2d
                saved_grow_3d = strategy.grow_scale3d
                saved_grow_s2d = strategy.grow_scale2d
                if max_gaussians is not None and params["means"].shape[0] >= max_gaussians:
                    strategy.grow_grad2d = 1e9
                    strategy.grow_scale3d = 1e9
                    strategy.grow_scale2d = 1e9
                try:
                    strategy.step_post_backward(
                        params=params,
                        optimizers=optimizers,
                        state=state,
                        step=step,
                        info=meta,
                        packed=True if cam_model != "fisheye" else (not self.config.with_ut),
                    )
                finally:
                    strategy.grow_grad2d = saved_grow_2d
                    strategy.grow_scale3d = saved_grow_3d
                    strategy.grow_scale2d = saved_grow_s2d

        if compute_metrics:
            loss_val = float(photo_loss.detach().item())
            psnr_val = psnr_metric(pred_rgb.detach(), sample.rgb, mask=sample.mask)
            return loss_val, psnr_val, visdom_pruned_step
        return float("nan"), float("nan"), visdom_pruned_step

    def train(self, dataset: _DatasetLike) -> TrainResult:
        cfg = self.config
        if not dataset.train_kf_positions or not dataset.train_views:
            raise ValueError("Dataset contains zero training keyframes/views.")
        if cfg.with_ut and float(cfg.pose_refine_lr) > 0.0:
            raise ValueError(
                "gsplat 1.5.3 eval3d backward does not support viewmat gradients; "
                "use with_ut=False for live SE(3) pose refinement or set pose_refine_lr=0.0."
            )

        rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)

        use_landmarks_init = (
            cfg.init_mode == "landmarks"
            and dataset.sparse_xyz is not None
            and len(dataset.sparse_xyz) > 0
        )
        stage1_iters = 0 if use_landmarks_init else max(0, min(int(cfg.stage1_iters), int(cfg.total_iters)))
        stage2_iters = max(1, int(cfg.total_iters) - stage1_iters)
        refine_stop = (
            int(cfg.refine_stop_iter)
            if cfg.refine_stop_iter is not None
            else int(0.8 * stage2_iters)
        )
        scene_scale = max(float(getattr(dataset, "scene_scale_m", 10.0)), 1.0)
        r_scene = (
            max(float(getattr(dataset, "camera_radius_m", scene_scale)), 1.0)
            if cfg.consistent_scene_scale
            else scene_scale
        )
        dev_idx = self.device.index if (self.device.type == "cuda" and self.device.index is not None) else 0
        cam_centers_t: torch.Tensor | None = None
        if hasattr(dataset, "cameras") and hasattr(dataset.cameras, "w2c_bot"):
            w2c_train = dataset.cameras.w2c_bot[dataset.train_kf_positions]
            R_w2c = w2c_train[:, :3, :3]
            t_w2c = w2c_train[:, :3, 3]
            centers_np = -np.einsum("nji,nj->ni", R_w2c, t_w2c).astype(np.float32)
            cam_centers_t = torch.from_numpy(centers_np).to(device=self.device, dtype=torch.float32)

        t0 = time.perf_counter()
        losses_all: list[float] = []
        psnrs_tail: list[float] = []
        temporal_seeded = 0
        visdom_pruned_total = 0

        with VRAMTracker(
            limit_mb=cfg.vram_limit_mb,
            device=dev_idx,
            enforce=(self.device.type == "cuda"),
            label="gs_train",
        ) as tracker:
            # --- Stage 1: Initialization + Temporal Sequential Growth (or clean landmarks init) ---
            has_fisheye_init = hasattr(dataset, "get_fisheye_view")
            is_cubemap = getattr(dataset, "camera_model", "fisheye") == "pinhole"
            first_kf = dataset.train_kf_positions[0]
            if use_landmarks_init:
                assert dataset.sparse_xyz is not None
                model = init_gaussians_from_landmarks(
                    dataset.sparse_xyz,
                    getattr(dataset, "sparse_rgb", None),
                    sh_degree=cfg.sh_degree,
                    init_opacity=0.1,
                    max_init_gaussians=max(cfg.max_init_gaussians, 100_000),
                    sky_shell_points=cfg.sky_shell_points,
                    scene_scale_m=r_scene,
                    device=self.device,
                    seed=cfg.seed,
                )
            else:
                s0_front = (
                    dataset.get_fisheye_view(first_kf, 0, device=self.device)
                    if has_fisheye_init
                    else dataset.get_view(first_kf, 0, device=self.device)
                )
                s0_rear = (
                    dataset.get_fisheye_view(first_kf, 1, device=self.device)
                    if has_fisheye_init
                    else dataset.get_view(first_kf, 1, device=self.device)
                )
                model = init_gaussians_hybrid(
                    dataset.sparse_xyz,
                    [
                        {
                            "rgb": s0_front.rgb,
                            "depth_m": s0_front.depth_m,
                            "viewmat": s0_front.viewmat,
                            "K": s0_front.K,
                            "radial": s0_front.radial,
                            "mask": s0_front.mask,
                        },
                        {
                            "rgb": s0_rear.rgb,
                            "depth_m": s0_rear.depth_m,
                            "viewmat": s0_rear.viewmat,
                            "K": s0_rear.K,
                            "radial": s0_rear.radial,
                            "mask": s0_rear.mask,
                        },
                    ],
                    sparse_rgb=getattr(dataset, "sparse_rgb", None),
                    sh_degree=cfg.sh_degree,
                    init_opacity=0.25,
                    max_init_gaussians=cfg.max_init_gaussians,
                    stride=cfg.seed_stride,
                    min_depth_m=cfg.min_seed_depth_m,
                    device=self.device,
                )
            initial_gaussians = model.num_gaussians

            if stage1_iters > 0:
                kfs = dataset.train_kf_positions
                n_kfs = len(kfs)
                # Spread temporal seeding evenly across sequential keyframes.
                seed_step = max(1, n_kfs // max(1, min(n_kfs, 16)))
                seed_positions = [kfs[i] for i in range(seed_step, n_kfs, seed_step)]
                bursts = max(1, len(seed_positions) + 1)
                iters_per_burst = max(1, math.ceil(stage1_iters / bursts))

                params = model.to_param_dict()
                optimizers = build_optimizers(params, scene_scale=scene_scale)
                recent_views: list[tuple[int, int]] = (
                    [(first_kf, fid) for fid in range(6)]
                    if is_cubemap
                    else [(first_kf, 0), (first_kf, 1)]
                )
                max_recent = 36 if is_cubemap else 12
                s1_done = 0

                for burst_idx in range(bursts):
                    if burst_idx > 0 and (burst_idx - 1) < len(seed_positions):
                        kf_pos = seed_positions[burst_idx - 1]
                        added_kf = 0
                        for lens_id in (0, 1):
                            sample = (
                                dataset.get_fisheye_view(kf_pos, lens_id, device=self.device)
                                if has_fisheye_init
                                else dataset.get_view(kf_pos, lens_id, device=self.device)
                            )
                            stats = seed_gaussians_from_frame(
                                model=model,
                                rgb=sample.rgb,
                                depth_m=sample.depth_m,
                                viewmat=sample.viewmat,
                                K=sample.K,
                                radial=sample.radial,
                                mask=sample.mask,
                                stride=cfg.seed_stride,
                                max_new_per_frame=cfg.max_new_per_frame,
                                max_gaussians=cfg.max_gaussians,
                                active_sh_degree=0,
                                init_opacity=0.25,
                                min_depth_m=cfg.min_seed_depth_m,
                                append=True,
                                seed=cfg.seed + kf_pos * 10 + lens_id,
                            )
                            added_kf += int(stats["added_gaussians"])
                            if not is_cubemap:
                                recent_views.append((kf_pos, lens_id))
                        if is_cubemap:
                            recent_views.extend((kf_pos, fid) for fid in range(6))
                        if len(recent_views) > max_recent:
                            recent_views = recent_views[-max_recent:]
                        if added_kf > 0:
                            temporal_seeded += added_kf
                            params = model.to_param_dict()
                            optimizers = build_optimizers(params, scene_scale=scene_scale)

                    n_run = min(iters_per_burst, stage1_iters - s1_done)
                    for _ in range(n_run):
                        v_kf, v_lens = rng.choice(recent_views)
                        sample = dataset.get_view(v_kf, v_lens, device=self.device)
                        need_m = (s1_done < 10) or (s1_done % 100 == 0) or (s1_done == stage1_iters - 1)
                        loss_v, _psnr_v, _vp = self._run_step(
                            params,
                            optimizers,
                            sample,
                            active_sh=0,
                            sh_degree=cfg.sh_degree,
                            step=s1_done,
                            compute_metrics=need_m,
                        )
                        if need_m:
                            losses_all.append(loss_v)
                        s1_done += 1
                    if s1_done >= stage1_iters:
                        break

                model.sync_from_param_dict(params)
                print(
                    f"[M4] Stage 1 complete ({time.perf_counter() - t0:.1f}s): "
                    f"GS={model.num_gaussians} (+{temporal_seeded} temporal seeded)",
                    flush=True,
                )
                del optimizers
                release_cuda_cache()

            # --- Stage 2: Global Polish + Dual Strategy (MCMC or Default) ---
            use_mcmc = bool(cfg.with_ut or str(cfg.strategy).lower() == "mcmc")
            eff_sched = min(max(float(cfg.schedule_scale), 0.1), 1.0)
            eff_refine_start = max(50, int(round(cfg.refine_start_iter * eff_sched))) if eff_sched < 1.0 else int(cfg.refine_start_iter)
            eff_refine_every = max(25, int(round(cfg.refine_every * eff_sched))) if eff_sched < 1.0 else int(cfg.refine_every)
            eff_sh_ramp = max(100, int(round(cfg.sh_ramp_every * eff_sched))) if eff_sched < 1.0 else int(cfg.sh_ramp_every)

            eff_sel_adam = bool(cfg.use_selective_adam)
            if use_mcmc and eff_sel_adam:
                eff_sel_adam = False
                print("[M4] strategy=mcmc: using fused Adam for safe relocation optimizer state.", flush=True)

            params = model.to_param_dict()
            optimizers = build_optimizers(
                params,
                scene_scale=r_scene,
                use_selective_adam=eff_sel_adam,
                consistent_scale=cfg.consistent_scene_scale,
            )
            base_lrs = {name: float(opt.param_groups[0]["lr"]) for name, opt in optimizers.items()}
            lr_means_init = base_lrs["means"]
            lr_means_final = lr_means_init * 0.01
            strategy_scale = r_scene if cfg.consistent_scene_scale else min(scene_scale, 10.0)
            strategy: TrackedDefaultStrategy | MCMCStrategy
            if use_mcmc:
                strategy = TrackedMCMCStrategy(
                    cap_max=cfg.max_gaussians,
                    noise_lr=float(cfg.mcmc_noise_lr) / max(strategy_scale, 1.0),
                    refine_start_iter=eff_refine_start,
                    refine_stop_iter=refine_stop,
                    refine_every=eff_refine_every,
                    min_opacity=cfg.prune_opa,
                    verbose=False,
                )
                strategy.check_sanity(params, optimizers)
                state = strategy.initialize_state()
            else:
                r2d_stop = (
                    refine_stop
                    if cfg.refine_scale2d_stop_iter is None
                    else int(cfg.refine_scale2d_stop_iter)
                )
                strategy = TrackedDefaultStrategy(
                    prune_opa=cfg.prune_opa,
                    grow_grad2d=cfg.grow_grad2d,
                    refine_scale2d_stop_iter=r2d_stop,
                    refine_start_iter=eff_refine_start,
                    refine_stop_iter=refine_stop,
                    refine_every=eff_refine_every,
                    reset_every=cfg.reset_every,
                    pause_refine_after_reset=cfg.pause_refine_after_reset,
                    absgrad=cfg.absgrad,
                    revised_opacity=cfg.revised_opacity,
                    verbose=False,
                )
                strategy.check_sanity(params, optimizers)
                state = strategy.initialize_state(scene_scale=strategy_scale)

            train_views = dataset.train_views
            visdom_views = [(p, lens) for p in dataset.train_kf_positions for lens in (0, 1)]
            is_streaming = isinstance(dataset, StreamingFisheyeDataset)
            need_depth_s2 = bool(cfg.lambda_depth > 0.0)
            apply_tier1 = bool(
                cfg.lambda_depth > 0.0 or cfg.lambda_normal > 0.0 or cfg.lambda_aniso > 0.0
            )
            visdom_step = -1
            if cfg.visdom_min_views > 0 and hasattr(dataset, "cameras"):
                raw_vstep = int(cfg.visdom_prune_at_frac * refine_stop)
                # Align to refine_every so DefaultStrategy._prune_gs removes flagged opacities immediately.
                re = max(1, int(cfg.refine_every))
                visdom_step = max(cfg.refine_start_iter + re, (raw_vstep // re) * re)
                if visdom_step >= refine_stop:
                    visdom_step = -1
            tail_window = max(10, min(50, stage2_iters // 5))
            denom = max(1, stage2_iters - 1)
            pose_deltas_param: nn.Parameter | None = None
            pose_opt: torch.optim.Optimizer | None = None
            pose_lr_init = float(cfg.pose_refine_lr)
            pose_view_idx: dict[tuple[int, int], int] = {}
            is_single_lens_10 = len(getattr(dataset, "view_names", ())) == 10
            r_crops_t: torch.Tensor | None = (
                torch.from_numpy(dataset._R_crops).to(device=self.device, dtype=torch.float32)
                if (is_single_lens_10 and hasattr(dataset, "_R_crops"))
                else None
            )
            raw_pose_start = max(cfg.refine_start_iter, 2000) if stage2_iters > 2500 else cfg.refine_start_iter
            pose_start_step = max(eff_refine_start, int(round(raw_pose_start * eff_sched))) if eff_sched < 1.0 else raw_pose_start
            if pose_lr_init > 0.0:
                if is_single_lens_10:
                    phys_keys = sorted({(int(kf), 0 if int(cid) < 5 else 1) for kf, cid in train_views})
                    key_to_i = {pk: i for i, pk in enumerate(phys_keys)}
                    pose_view_idx = {v: key_to_i[(int(v[0]), 0 if int(v[1]) < 5 else 1)] for v in train_views}
                    n_pose_params = len(phys_keys)
                else:
                    pose_view_idx = {v: i for i, v in enumerate(train_views)}
                    n_pose_params = len(train_views)
                pose_deltas_param = nn.Parameter(
                    torch.zeros(n_pose_params, 6, device=self.device, dtype=torch.float32)
                )
                pose_opt = torch.optim.Adam([pose_deltas_param], lr=pose_lr_init, eps=1e-15)
            exp_a_param: nn.Parameter | None = None
            exp_b_param: nn.Parameter | None = None
            exp_opt: torch.optim.Optimizer | None = None
            exp_key_idx: dict[tuple[int, int], int] = {}
            exp_cam_model = str(getattr(dataset, "camera_model", "fisheye"))

            def _exp_key(kf: int, v_id: int) -> tuple[int, int]:
                if is_single_lens_10:
                    return (int(kf), 0 if int(v_id) < 5 else 1)
                if exp_cam_model == "fisheye":
                    return (int(kf), int(v_id))
                return (int(kf), 0)

            eff_app_mode = (
                str(cfg.appearance_mode).strip().lower()
                if cfg.appearance_mode is not None
                else ("affine" if cfg.exposure_comp else "none")
            )
            skybox_mod: DirectionalSkybox | None = None
            skybox_opt: torch.optim.Optimizer | None = None
            if cfg.skybox:
                init_sky_rgb = estimate_sky_init_rgb(dataset)
                skybox_mod = DirectionalSkybox(res=int(cfg.skybox_res), init_rgb=init_sky_rgb).to(self.device)
                skybox_opt = torch.optim.Adam([skybox_mod.logits], lr=float(cfg.skybox_lr), eps=1e-15)
                print(
                    f"[M2.2] Skybox ON: 6x{skybox_mod.res}x{skybox_mod.res} ENU cubemap "
                    f"(init_rgb=({init_sky_rgb[0]:.2f},{init_sky_rgb[1]:.2f},{init_sky_rgb[2]:.2f}), "
                    f"tv={cfg.skybox_tv_weight})",
                    flush=True,
                )

            bilagrid_mod: BilateralGridAppearance | None = None
            bg_opt: torch.optim.Optimizer | None = None
            bg_key_idx_map: dict[tuple[int, int], int] = {}
            if eff_app_mode == "bilagrid":
                unique_bg_keys = sorted({(int(kf), int(v)) for kf, v in train_views})
                bg_key_idx_map = {k: i for i, k in enumerate(unique_bg_keys)}
                bg_shape = select_auto_bilagrid_shape(len(unique_bg_keys), cfg.bilagrid_shape)
                bilagrid_mod = BilateralGridAppearance(len(unique_bg_keys), shape=bg_shape).to(self.device)
                bg_opt = torch.optim.Adam([bilagrid_mod.grids], lr=float(cfg.bilagrid_lr), eps=1e-15)
                bg_mb = (bilagrid_mod.grids.numel() * 4) / (1024 ** 2)
                print(
                    f"[M2.2] Bilagrid ON: {len(unique_bg_keys)} views x {bg_shape[0]}x{bg_shape[1]}x{bg_shape[2]} "
                    f"({bg_mb:.1f} MB params, tv={cfg.bilagrid_tv_weight}, anchor={cfg.bilagrid_anchor_weight})",
                    flush=True,
                )
            elif eff_app_mode == "affine":
                unique_exp_keys = sorted({_exp_key(kf, v) for kf, v in train_views})
                exp_key_idx = {ek: i for i, ek in enumerate(unique_exp_keys)}
                exp_a_param = nn.Parameter(
                    torch.eye(3, device=self.device, dtype=torch.float32)
                    .unsqueeze(0)
                    .repeat(len(unique_exp_keys), 1, 1)
                )
                exp_b_param = nn.Parameter(
                    torch.zeros(len(unique_exp_keys), 3, device=self.device, dtype=torch.float32)
                )
                exp_opt = torch.optim.Adam([exp_a_param, exp_b_param], lr=1e-3, eps=1e-15)
            sampling_cdf: list[float] | None = None
            if cfg.importance_sampling and len(train_views) > 1:
                w_probs = compute_view_sampling_weights(
                    dataset, train_views, sky_weight=cfg.sky_weight
                )
                sampling_cdf = np.cumsum(w_probs).tolist()
                sampling_cdf[-1] = 1.0

            for step in range(stage2_iters):
                active_sh = min(cfg.sh_degree, step // max(1, eff_sh_ramp))
                lr_t = lr_means_init * ((lr_means_final / lr_means_init) ** (step / denom))
                optimizers["means"].param_groups[0]["lr"] = lr_t
                if float(cfg.rate_boost) > 1.0 and int(cfg.rate_boost_steps) > 0:
                    rb = compute_rate_boost_multiplier(step, cfg.rate_boost, cfg.rate_boost_steps)
                    rb2 = rb * rb
                    optimizers["scales"].param_groups[0]["lr"] = base_lrs["scales"] * rb
                    optimizers["quats"].param_groups[0]["lr"] = base_lrs["quats"] * rb
                    optimizers["sh0"].param_groups[0]["lr"] = base_lrs["sh0"] * rb
                    optimizers["shN"].param_groups[0]["lr"] = base_lrs["shN"] * rb
                    optimizers["opacities"].param_groups[0]["lr"] = base_lrs["opacities"] * rb2
                if pose_opt is not None:
                    p_lr = pose_lr_init * (0.1 ** (step / denom))
                    pose_opt.param_groups[0]["lr"] = p_lr
                if sampling_cdf is not None:
                    v_idx = bisect.bisect_left(sampling_cdf, rng.random())
                    if v_idx >= len(train_views):
                        v_idx = len(train_views) - 1
                    v_kf, v_lens = train_views[v_idx]
                else:
                    v_kf, v_lens = rng.choice(train_views)
                sample = (
                    dataset.get_view(v_kf, v_lens, device=self.device, need_depth=need_depth_s2)
                    if is_streaming
                    else dataset.get_view(v_kf, v_lens, device=self.device)
                )
                v_ctx = (
                    {
                        "cameras": dataset.cameras,
                        "train_views": visdom_views,
                        "min_views": cfg.visdom_min_views,
                        "path_centers": cam_centers_t,
                    }
                    if step == visdom_step
                    else None
                )
                p_delta = (
                    pose_deltas_param[pose_view_idx[(v_kf, v_lens)]]
                    if (pose_deltas_param is not None and step >= pose_start_step)
                    else None
                )
                p_r_crop = (
                    r_crops_t[int(v_lens)]
                    if (p_delta is not None and r_crops_t is not None)
                    else None
                )
                e_pair = (
                    (exp_a_param[exp_key_idx[_exp_key(v_kf, v_lens)]], exp_b_param[exp_key_idx[_exp_key(v_kf, v_lens)]])
                    if (exp_a_param is not None and exp_b_param is not None)
                    else None
                )
                need_m = (
                    (step < 10)
                    or ((step + 1) % 100 == 0)
                    or (step >= stage2_iters - tail_window)
                    or ((step + 1) == stage2_iters)
                )
                loss_v, psnr_v, vp_step = self._run_step(
                    params,
                    optimizers,
                    sample,
                    active_sh=active_sh,
                    sh_degree=cfg.sh_degree,
                    strategy=strategy,
                    state=state,
                    step=step,
                    lr_means=lr_t,
                    max_gaussians=cfg.max_gaussians,
                    cam_centers_t=cam_centers_t,
                    refine_stop=refine_stop,
                    apply_tier1_reg=apply_tier1,
                    visdom_prune_ctx=v_ctx,
                    pose_delta=p_delta,
                    pose_R_crop=p_r_crop,
                    pose_opt=pose_opt if p_delta is not None else None,
                    exp_params=e_pair,
                    exp_all_params=(
                        (exp_a_param, exp_b_param)
                        if (exp_a_param is not None and exp_b_param is not None)
                        else None
                    ),
                    exp_opt=exp_opt if e_pair is not None else None,
                    skybox=skybox_mod,
                    skybox_opt=skybox_opt,
                    bilagrid=bilagrid_mod,
                    bg_key_idx=(
                        bg_key_idx_map[(int(v_kf), int(v_lens))]
                        if bilagrid_mod is not None
                        else None
                    ),
                    bg_opt=bg_opt,
                    compute_metrics=need_m,
                )
                visdom_pruned_total += vp_step
                if need_m:
                    losses_all.append(loss_v)
                    if step >= stage2_iters - tail_window:
                        psnrs_tail.append(psnr_v)
                if (step + 1) % 1000 == 0 or (step + 1) == stage2_iters:
                    if isinstance(strategy, MCMCStrategy):
                        strat_tag = (
                            f"reloc={int(getattr(strategy, 'relocated_total', 0))} | "
                            f"added={int(getattr(strategy, 'added_total', 0))}"
                        )
                    else:
                        strat_tag = f"resets={int(getattr(strategy, 'opacity_resets_fired', 0))}"
                    print(
                        f"[M4] Stage 2 step {step + 1}/{stage2_iters} | "
                        f"GS={params['means'].shape[0]} | SH={active_sh} | "
                        f"loss={loss_v:.4f} | psnr={psnr_v:.2f} dB | "
                        f"{strat_tag} | "
                        f"elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )

            model.sync_from_param_dict(params)
            _assert_finite_model(model)
            opacity_resets_fired = int(getattr(strategy, "opacity_resets_fired", 0))
            mcmc_reloc_total = int(getattr(strategy, "relocated_total", 0))
            mcmc_added_total = int(getattr(strategy, "added_total", 0))
            exposure_state_out: dict[str, Any] | None = None
            if exp_a_param is not None and exp_b_param is not None:
                exposure_state_out = {
                    "key_to_idx": dict(exp_key_idx),
                    "exp_a": exp_a_param.detach().cpu().clone(),
                    "exp_b": exp_b_param.detach().cpu().clone(),
                    "is_single_lens_10": is_single_lens_10,
                    "camera_model": exp_cam_model,
                }
            pose_state_out: dict[str, Any] | None = None
            if pose_deltas_param is not None and is_single_lens_10 and cfg.persist_pose_refine:
                pose_state_out = {
                    "key_to_idx": dict(key_to_i),
                    "deltas": pose_deltas_param.detach().cpu().clone(),
                }
            skybox_state_out = skybox_mod.to_state() if skybox_mod is not None else None
            bilagrid_state_out = (
                bilagrid_mod.to_state(key_to_idx=bg_key_idx_map)
                if bilagrid_mod is not None
                else None
            )
            del optimizers, state, skybox_opt, bg_opt
            release_cuda_cache()

        train_time_s = round(time.perf_counter() - t0, 3)
        start_win = max(1, min(10, max(1, len(losses_all) // 4)))
        end_win = max(1, min(20, max(1, len(losses_all) // 4)))
        train_loss_start = float(sum(losses_all[:start_win]) / start_win) if losses_all else 0.0
        train_loss_end = float(sum(losses_all[-end_win:]) / end_win) if losses_all else 0.0
        train_psnr_end = float(sum(psnrs_tail) / max(1, len(psnrs_tail))) if psnrs_tail else 0.0

        return TrainResult(
            model=model,
            total_iters=stage1_iters + stage2_iters,
            stage1_iters=stage1_iters,
            stage2_iters=stage2_iters,
            initial_gaussians=initial_gaussians,
            final_gaussians=model.num_gaussians,
            temporal_seeded_gaussians=temporal_seeded,
            opacity_resets_fired=opacity_resets_fired,
            train_loss_start=round(train_loss_start, 6),
            train_loss_end=round(train_loss_end, 6),
            train_psnr_end=round(train_psnr_end, 3),
            train_time_s=train_time_s,
            peak_vram_mb=round(float(tracker.peak_allocated_mb), 2),
            visdom_pruned_count=visdom_pruned_total,
            exposure_state=exposure_state_out,
            pose_state=pose_state_out,
            skybox_state=skybox_state_out,
            bilagrid_state=bilagrid_state_out,
            strategy="mcmc" if use_mcmc else "default",
            mcmc_relocated_total=mcmc_reloc_total,
            mcmc_added_total=mcmc_added_total,
            rate_boost=float(cfg.rate_boost),
            schedule_scale=float(cfg.schedule_scale),
        )

    def polish_model(
        self,
        model: GaussianModel,
        dataset: _DatasetLike,
        *,
        iters: int = 1500,
        lambda_aniso: float = 0.003,
        exposure_state: dict[str, Any] | None = None,
        skybox_state: dict[str, Any] | None = None,
        bilagrid_state: dict[str, Any] | None = None,
        importance_sampling: bool = False,
    ) -> TrainResult:
        """Short fixed-count polish pass (no densify/reset) to seal micro-gaps after pruning."""
        cfg = self.config
        n_iters = max(1, int(iters))
        rng = random.Random(cfg.seed + 777)
        scene_scale = max(float(getattr(dataset, "scene_scale_m", 10.0)), 1.0)
        r_scene = (
            max(float(getattr(dataset, "camera_radius_m", scene_scale)), 1.0)
            if cfg.consistent_scene_scale
            else scene_scale
        )
        dev_idx = self.device.index if (self.device.type == "cuda" and self.device.index is not None) else 0
        train_views = list(dataset.train_views)
        is_streaming = isinstance(dataset, StreamingFisheyeDataset)
        orig_aniso = cfg.lambda_aniso
        orig_depth = cfg.lambda_depth
        orig_norm = cfg.lambda_normal
        cfg.lambda_aniso = float(lambda_aniso)
        cfg.lambda_depth = 0.0
        cfg.lambda_normal = 0.0

        t0 = time.perf_counter()
        losses: list[float] = []
        psnrs_tail: list[float] = []
        initial_n = model.num_gaussians
        tail_w = max(10, min(50, n_iters // 5))
        denom = max(1, n_iters - 1)

        try:
            with VRAMTracker(
                limit_mb=cfg.vram_limit_mb,
                device=dev_idx,
                enforce=(self.device.type == "cuda"),
                label="gs_polish",
            ) as tracker:
                params = model.to_param_dict()
                optimizers = build_optimizers(
                    params,
                    scene_scale=r_scene,
                    use_selective_adam=cfg.use_selective_adam,
                    consistent_scale=cfg.consistent_scene_scale,
                )
                exp_a_pol: torch.Tensor | None = None
                exp_b_pol: torch.Tensor | None = None
                exp_pol_idx: dict[tuple[int, int], int] = {}
                pol_is_sl10 = False
                pol_cam_model = str(getattr(dataset, "camera_model", "fisheye"))
                if exposure_state is not None:
                    exp_pol_idx = dict(exposure_state["key_to_idx"])
                    exp_a_pol = exposure_state["exp_a"].detach().to(device=self.device, dtype=torch.float32)
                    exp_b_pol = exposure_state["exp_b"].detach().to(device=self.device, dtype=torch.float32)
                    pol_is_sl10 = bool(exposure_state.get("is_single_lens_10", False))
                    pol_cam_model = str(exposure_state.get("camera_model", pol_cam_model))

                def _pol_exp_pair(kf: int, v_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
                    if exp_a_pol is None or exp_b_pol is None:
                        return None
                    if pol_is_sl10:
                        k = (int(kf), 0 if int(v_id) < 5 else 1)
                    elif pol_cam_model == "fisheye":
                        k = (int(kf), int(v_id))
                    else:
                        k = (int(kf), 0)
                    idx = exp_pol_idx.get(k)
                    if idx is None:
                        return None
                    return (exp_a_pol[idx], exp_b_pol[idx])

                pol_skybox: DirectionalSkybox | None = None
                if skybox_state is not None:
                    pol_skybox = DirectionalSkybox.from_state(skybox_state, device=self.device)
                    pol_skybox.logits.requires_grad_(False)
                pol_bilagrid: BilateralGridAppearance | None = None
                pol_bg_idx: dict[tuple[int, int], int] = {}
                if bilagrid_state is not None:
                    pol_bilagrid = BilateralGridAppearance.from_state(bilagrid_state, device=self.device)
                    pol_bilagrid.grids.requires_grad_(False)
                    pol_bg_idx = dict(bilagrid_state.get("key_to_idx", {}))

                pol_sampling_cdf: list[float] | None = None
                if importance_sampling and len(train_views) > 1:
                    w_probs = compute_view_sampling_weights(
                        dataset, train_views, sky_weight=cfg.sky_weight
                    )
                    pol_sampling_cdf = np.cumsum(w_probs).tolist()
                    pol_sampling_cdf[-1] = 1.0

                lr_init = 2e-5 * r_scene
                lr_final = 2e-6 * r_scene
                for step in range(n_iters):
                    lr_t = lr_init * ((lr_final / lr_init) ** (step / denom))
                    optimizers["means"].param_groups[0]["lr"] = lr_t
                    if pol_sampling_cdf is not None:
                        v_idx = bisect.bisect_left(pol_sampling_cdf, rng.random())
                        if v_idx >= len(train_views):
                            v_idx = len(train_views) - 1
                        v_kf, v_lens = train_views[v_idx]
                    else:
                        v_kf, v_lens = rng.choice(train_views)
                    sample = (
                        dataset.get_view(v_kf, v_lens, device=self.device, need_depth=False)
                        if is_streaming
                        else dataset.get_view(v_kf, v_lens, device=self.device)
                    )
                    need_m = (
                        (step < 10)
                        or ((step + 1) % 100 == 0)
                        or (step >= n_iters - tail_w)
                        or ((step + 1) == n_iters)
                    )
                    loss_v, psnr_v, _ = self._run_step(
                        params,
                        optimizers,
                        sample,
                        active_sh=cfg.sh_degree,
                        sh_degree=cfg.sh_degree,
                        step=step,
                        lr_means=lr_t,
                        apply_tier1_reg=(cfg.lambda_aniso > 0.0),
                        exp_params=_pol_exp_pair(v_kf, v_lens),
                        exp_opt=None,
                        skybox=pol_skybox,
                        skybox_opt=None,
                        bilagrid=pol_bilagrid,
                        bg_key_idx=(
                            pol_bg_idx.get((int(v_kf), int(v_lens)))
                            if pol_bilagrid is not None
                            else None
                        ),
                        bg_opt=None,
                        compute_metrics=need_m,
                    )
                    if need_m:
                        losses.append(loss_v)
                        if step >= n_iters - tail_w:
                            psnrs_tail.append(psnr_v)
                    if (step + 1) % 500 == 0 or (step + 1) == n_iters:
                        print(
                            f"[Q4 Polish] step {step + 1}/{n_iters} | GS={params['means'].shape[0]} | "
                            f"loss={loss_v:.4f} | psnr={psnr_v:.2f} dB | elapsed={time.perf_counter() - t0:.1f}s",
                            flush=True,
                        )
                model.sync_from_param_dict(params)
                _assert_finite_model(model)
                del optimizers
                release_cuda_cache()
        finally:
            cfg.lambda_aniso = orig_aniso
            cfg.lambda_depth = orig_depth
            cfg.lambda_normal = orig_norm

        elapsed = round(time.perf_counter() - t0, 3)
        start_w = max(1, min(10, max(1, len(losses) // 4)))
        end_w = max(1, min(20, max(1, len(losses) // 4)))
        return TrainResult(
            model=model,
            total_iters=n_iters,
            stage1_iters=0,
            stage2_iters=n_iters,
            initial_gaussians=initial_n,
            final_gaussians=model.num_gaussians,
            temporal_seeded_gaussians=0,
            opacity_resets_fired=0,
            train_loss_start=round(float(sum(losses[:start_w]) / start_w), 6) if losses else 0.0,
            train_loss_end=round(float(sum(losses[-end_w:]) / end_w), 6) if losses else 0.0,
            train_psnr_end=round(float(sum(psnrs_tail) / max(1, len(psnrs_tail))), 3) if psnrs_tail else 0.0,
            train_time_s=elapsed,
            peak_vram_mb=round(float(tracker.peak_allocated_mb), 2),
        )
