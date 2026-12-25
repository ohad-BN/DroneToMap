"""Temporal sequential + global polish fisheye 3DGS trainer (M4.P3.2)."""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gsplat.strategy import DefaultStrategy

from d2m.gs.init_points import GaussianModel, init_gaussians_hybrid
from d2m.gs.rasterizer import masked_photometric_loss, psnr_metric, render_fisheye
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
    total_iters: int = 6000
    stage1_iters: int = 1200
    sh_degree: int = 3
    sh_ramp_every: int = 1000
    max_gaussians: int = 300_000
    max_init_gaussians: int = 45_000
    seed_stride: int = 6
    max_new_per_frame: int = 6000
    lambda_ssim: float = 0.2
    lambda_scale_reg: float = 0.005
    refine_start_iter: int = 300
    refine_stop_iter: int | None = None
    refine_every: int = 100
    reset_every: int = 1500
    grow_grad2d: float = 0.0002
    prune_opa: float = 0.005
    vram_limit_mb: float = 7200.0
    seed: int = 42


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


def build_optimizers(
    params: dict[str, nn.Parameter],
    scene_scale: float = 1.0,
) -> dict[str, torch.optim.Optimizer]:
    """Create one Adam optimizer per Gaussian parameter key (required by ``DefaultStrategy``)."""
    scale = max(float(scene_scale), 1.0)
    lrs = {
        "means": 1.6e-4 * scale,
        "quats": 1.0e-3,
        "scales": 5.0e-3,
        "opacities": 5.0e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    return {
        name: torch.optim.Adam([param], lr=lrs[name], eps=1e-15)
        for name, param in params.items()
    }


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
        strategy: TrackedDefaultStrategy | None = None,
        state: dict[str, Any] | None = None,
        step: int = 0,
        max_gaussians: int | None = None,
    ) -> tuple[float, float]:
        quats = params["quats"] / torch.clamp(torch.linalg.norm(params["quats"], dim=-1, keepdim=True), min=1e-8)
        scales_lin = torch.exp(torch.clamp(params["scales"], min=-12.0, max=4.0))
        opacities = torch.sigmoid(params["opacities"])
        colors = _colors_from_params(params, active_sh, sh_degree)

        pred_rgb, _alpha, _depth, meta = render_fisheye(
            means=params["means"],
            quats=quats,
            scales=scales_lin,
            opacities=opacities,
            colors=colors,
            viewmat=sample.viewmat,
            K=sample.K,
            width=int(sample.rgb.shape[1]),
            height=int(sample.rgb.shape[0]),
            sh_degree=active_sh,
            radial_coeffs=sample.radial,
            with_ut=False,
            render_mode="RGB+ED",
        )
        if strategy is not None and state is not None:
            strategy.step_pre_backward(params, optimizers, state, step, meta)

        photo_loss, _l1, _ssim = masked_photometric_loss(
            pred_rgb,
            sample.rgb,
            sample.mask,
            lambda_ssim=self.config.lambda_ssim,
        )
        scale_reg = self.config.lambda_scale_reg * F.relu(scales_lin - 0.5).mean()
        loss = photo_loss + scale_reg
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError(f"Non-finite training loss at step {step}: {loss.item()}")

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        if strategy is not None and state is not None:
            saved_grow = strategy.grow_grad2d
            if max_gaussians is not None and params["means"].shape[0] > max_gaussians:
                strategy.grow_grad2d = 1e9
            try:
                strategy.step_post_backward(
                    params=params,
                    optimizers=optimizers,
                    state=state,
                    step=step,
                    info=meta,
                    packed=True,
                )
            finally:
                strategy.grow_grad2d = saved_grow

        loss_val = float(photo_loss.detach().item())
        psnr_val = psnr_metric(pred_rgb.detach(), sample.rgb, mask=sample.mask)
        return loss_val, psnr_val

    def train(self, dataset: _DatasetLike) -> TrainResult:
        cfg = self.config
        if not dataset.train_kf_positions or not dataset.train_views:
            raise ValueError("Dataset contains zero training keyframes/views.")

        rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)

        stage1_iters = max(0, min(int(cfg.stage1_iters), int(cfg.total_iters)))
        stage2_iters = max(1, int(cfg.total_iters) - stage1_iters)
        refine_stop = (
            int(cfg.refine_stop_iter)
            if cfg.refine_stop_iter is not None
            else int(0.8 * stage2_iters)
        )
        scene_scale = max(float(getattr(dataset, "scene_scale_m", 10.0)), 1.0)
        dev_idx = self.device.index if (self.device.type == "cuda" and self.device.index is not None) else 0

        t0 = time.perf_counter()
        losses_all: list[float] = []
        psnrs_tail: list[float] = []
        temporal_seeded = 0

        with VRAMTracker(
            limit_mb=cfg.vram_limit_mb,
            device=dev_idx,
            enforce=(self.device.type == "cuda"),
            label="gs_train",
        ) as tracker:
            # --- Stage 1: Initialization + Temporal Sequential Growth ---
            first_kf = dataset.train_kf_positions[0]
            s0_front = dataset.get_view(first_kf, 0, device=self.device)
            s0_rear = dataset.get_view(first_kf, 1, device=self.device)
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
                sh_degree=cfg.sh_degree,
                max_init_gaussians=cfg.max_init_gaussians,
                stride=cfg.seed_stride,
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
                recent_views: list[tuple[int, int]] = [(first_kf, 0), (first_kf, 1)]
                s1_done = 0

                for burst_idx in range(bursts):
                    if burst_idx > 0 and (burst_idx - 1) < len(seed_positions):
                        kf_pos = seed_positions[burst_idx - 1]
                        added_kf = 0
                        for lens_id in (0, 1):
                            sample = dataset.get_view(kf_pos, lens_id, device=self.device)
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
                                append=True,
                                seed=cfg.seed + kf_pos * 10 + lens_id,
                            )
                            added_kf += int(stats["added_gaussians"])
                            recent_views.append((kf_pos, lens_id))
                        if len(recent_views) > 12:
                            recent_views = recent_views[-12:]
                        if added_kf > 0:
                            temporal_seeded += added_kf
                            params = model.to_param_dict()
                            optimizers = build_optimizers(params, scene_scale=scene_scale)

                    n_run = min(iters_per_burst, stage1_iters - s1_done)
                    for _ in range(n_run):
                        v_kf, v_lens = rng.choice(recent_views)
                        sample = dataset.get_view(v_kf, v_lens, device=self.device)
                        loss_v, _psnr_v = self._run_step(
                            params,
                            optimizers,
                            sample,
                            active_sh=0,
                            sh_degree=cfg.sh_degree,
                            step=s1_done,
                        )
                        losses_all.append(loss_v)
                        s1_done += 1
                    if s1_done >= stage1_iters:
                        break

                model.sync_from_param_dict(params)
                del optimizers
                release_cuda_cache()

            # --- Stage 2: Global Polish + TrackedDefaultStrategy ---
            params = model.to_param_dict()
            optimizers = build_optimizers(params, scene_scale=scene_scale)
            strategy = TrackedDefaultStrategy(
                prune_opa=cfg.prune_opa,
                grow_grad2d=cfg.grow_grad2d,
                refine_start_iter=cfg.refine_start_iter,
                refine_stop_iter=refine_stop,
                refine_every=cfg.refine_every,
                reset_every=cfg.reset_every,
                absgrad=False,
                verbose=False,
            )
            strategy.check_sanity(params, optimizers)
            state = strategy.initialize_state(scene_scale=scene_scale)

            train_views = dataset.train_views
            tail_window = max(10, min(50, stage2_iters // 5))
            for step in range(stage2_iters):
                active_sh = min(cfg.sh_degree, step // max(1, cfg.sh_ramp_every))
                v_kf, v_lens = rng.choice(train_views)
                sample = dataset.get_view(v_kf, v_lens, device=self.device)
                loss_v, psnr_v = self._run_step(
                    params,
                    optimizers,
                    sample,
                    active_sh=active_sh,
                    sh_degree=cfg.sh_degree,
                    strategy=strategy,
                    state=state,
                    step=step,
                    max_gaussians=cfg.max_gaussians,
                )
                losses_all.append(loss_v)
                if step >= stage2_iters - tail_window:
                    psnrs_tail.append(psnr_v)

            model.sync_from_param_dict(params)
            _assert_finite_model(model)
            opacity_resets_fired = int(strategy.opacity_resets_fired)
            del optimizers, state
            release_cuda_cache()

        train_time_s = round(time.perf_counter() - t0, 3)
        start_win = max(1, min(10, len(losses_all) // 4))
        end_win = max(1, min(20, len(losses_all) // 4))
        train_loss_start = float(sum(losses_all[:start_win]) / start_win)
        train_loss_end = float(sum(losses_all[-end_win:]) / end_win)
        train_psnr_end = float(sum(psnrs_tail) / max(1, len(psnrs_tail)))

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
        )
