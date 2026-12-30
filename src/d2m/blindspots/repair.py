"""Optional decoupled Tier-2 blindspot repair: Render -> Unload -> Repair -> Unload -> Retrain (M5.P4)."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2  # type: ignore
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from d2m.blindspots.probes import OffPathProbe
from d2m.config import default_cache_dir
from d2m.gs.dataset import StreamingFisheyeDataset
from d2m.gs.init_points import GaussianModel, unproject_frame_to_world
from d2m.gs.rasterizer import masked_photometric_loss, render_fisheye
from d2m.pose.rig import active_circle_mask
from d2m.vram import VRAMTracker, release_cuda_cache


class RepairBackend(Protocol):
    name: str

    def load(self) -> None: ...

    def repair(
        self,
        rgb_u8: np.ndarray,
        hole_mask: np.ndarray,
        depth_m: np.ndarray | None = None,
    ) -> np.ndarray: ...

    def unload(self) -> None: ...


class TeleaDepthRepairBackend:
    """Zero-download offline 2D inpainting backend (0 MB VRAM, bit-exact outside hole_mask)."""

    name = "telea_depth"

    def __init__(self, *, inpaint_radius: int = 5, dilate_px: int = 3) -> None:
        self.inpaint_radius = int(inpaint_radius)
        self.dilate_px = max(1, int(dilate_px))

    def load(self) -> None:
        return None

    def repair(
        self,
        rgb_u8: np.ndarray,
        hole_mask: np.ndarray,
        depth_m: np.ndarray | None = None,
    ) -> np.ndarray:
        del depth_m
        mask_bool = np.asarray(hole_mask, dtype=bool)
        if not mask_bool.any():
            return rgb_u8.copy()

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.dilate_px, self.dilate_px))
        mask_u8 = cv2.dilate((mask_bool.astype(np.uint8)) * 255, k, iterations=1)
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        inpainted_bgr = cv2.inpaint(bgr, mask_u8, self.inpaint_radius, cv2.INPAINT_TELEA)
        smoothed_bgr = cv2.bilateralFilter(inpainted_bgr, d=5, sigmaColor=35, sigmaSpace=7)
        repaired_rgb = cv2.cvtColor(smoothed_bgr, cv2.COLOR_BGR2RGB)

        out = rgb_u8.copy()
        out[mask_bool] = repaired_rgb[mask_bool]
        return out

    def unload(self) -> None:
        return None


class DifixRepairBackend:
    """Optional frozen fp16 single-step neural enhancer (batch_size=1, VRAM-isolated)."""

    name = "difix"

    def __init__(
        self,
        *,
        model_id: str = "nvidia/difix_ref",
        hf_cache_dir: Path | str | None = None,
        device: str = "cuda:0",
    ) -> None:
        self.model_id = model_id
        self.hf_cache_dir = Path(hf_cache_dir) if hf_cache_dir is not None else default_cache_dir() / "hf_cache"
        self.device = device
        self._pipe: Any = None

    @staticmethod
    def is_available(
        *,
        model_id: str = "nvidia/difix_ref",
        hf_cache_dir: Path | str | None = None,
    ) -> bool:
        try:
            import diffusers  # type: ignore  # noqa: F401
        except ImportError:
            return False
        cache_root = Path(hf_cache_dir) if hf_cache_dir is not None else default_cache_dir() / "hf_cache"
        if not cache_root.exists():
            return False
        slug = "models--" + model_id.replace("/", "--")
        return any(cache_root.rglob(f"{slug}*"))

    def load(self) -> None:
        if self._pipe is not None:
            return
        try:
            from diffusers import AutoPipelineForImage2Image  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "DifixRepairBackend requires 'diffusers'. Install it or use --repair-backend telea_depth."
            ) from exc

        try:
            pipe = AutoPipelineForImage2Image.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16,
                cache_dir=str(self.hf_cache_dir),
                local_files_only=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Cached weights for '{self.model_id}' not found under {self.hf_cache_dir}. "
                "Use --repair-backend telea_depth or pre-cache weights first."
            ) from exc

        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        pipe.to(self.device)
        self._pipe = pipe

    def repair(
        self,
        rgb_u8: np.ndarray,
        hole_mask: np.ndarray,
        depth_m: np.ndarray | None = None,
    ) -> np.ndarray:
        del depth_m
        if self._pipe is None:
            raise RuntimeError("DifixRepairBackend.load() must be called before repair().")
        mask_bool = np.asarray(hole_mask, dtype=bool)
        if not mask_bool.any():
            return rgb_u8.copy()

        pil_in = Image.fromarray(rgb_u8, mode="RGB")
        with torch.no_grad():
            res = self._pipe(
                prompt="clean photorealistic outdoor scene, remove rendering artifacts",
                image=pil_in,
                num_inference_steps=1,
                strength=0.35,
                guidance_scale=0.0,
            )
        gen_rgb = np.asarray(res.images[0].convert("RGB"), dtype=np.uint8)
        if gen_rgb.shape[:2] != rgb_u8.shape[:2]:
            gen_rgb = cv2.resize(gen_rgb, (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = rgb_u8.copy()
        out[mask_bool] = gen_rgb[mask_bool]
        return out

    def unload(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
        release_cuda_cache()


def select_repair_backend(
    backend_name: str = "auto",
    *,
    model_id: str = "nvidia/difix_ref",
    hf_cache_dir: Path | str | None = None,
    device: str = "cuda:0",
) -> RepairBackend:
    name = str(backend_name).strip().lower()
    if name == "telea_depth":
        return TeleaDepthRepairBackend()
    if name == "difix":
        return DifixRepairBackend(model_id=model_id, hf_cache_dir=hf_cache_dir, device=device)
    if name == "auto":
        if DifixRepairBackend.is_available(model_id=model_id, hf_cache_dir=hf_cache_dir):
            return DifixRepairBackend(model_id=model_id, hf_cache_dir=hf_cache_dir, device=device)
        return TeleaDepthRepairBackend()
    raise ValueError(f"Unknown repair backend: {backend_name!r} (expected auto|telea_depth|difix)")


@dataclass
class Tier2RepairResult:
    model: GaussianModel
    backend_used: str
    views_repaired: int
    seeded_hole_gaussians: int
    retrain_iters: int
    mean_hole_before: float
    mean_hole_after: float
    mean_alpha_before: float
    mean_alpha_after: float
    stage_a_vram_mb: float
    stage_b_vram_mb: float
    stage_c_vram_mb: float
    peak_vram_mb: float
    elapsed_s: float
    grid_path: str | None = None


def _save_repair_grid(
    rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path | str,
    *,
    header_h: int = 28,
) -> Path:
    if not rows:
        raise ValueError("Cannot save empty repair grid.")
    th, tw = int(rows[0][1].shape[0]), int(rows[0][1].shape[1])
    stacked: list[np.ndarray] = []
    for label, before_u8, mask_bool, after_u8 in rows:
        overlay = before_u8.copy()
        hm = np.asarray(mask_bool, dtype=bool)
        if hm.any():
            overlay[hm] = np.round(0.3 * overlay[hm] + 0.7 * np.array([255, 40, 40])).astype(np.uint8)
        strip = np.concatenate([before_u8, overlay, after_u8], axis=1)
        header = np.full((header_h, tw * 3, 3), 24, dtype=np.uint8)
        cv2.putText(header, f"{label} | BEFORE", (10, header_h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(header, "HOLE MASK", (tw + 10, header_h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 110, 255), 1, cv2.LINE_AA)
        cv2.putText(header, "REPAIRED", (tw * 2 + 10, header_h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 235, 140), 1, cv2.LINE_AA)
        stacked.append(np.concatenate([header, strip], axis=0))

    grid_rgb = np.concatenate(stacked, axis=0)
    grid_bgr = cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out), grid_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise IOError(f"Failed to write Tier-2 repair grid JPEG to {out}")
    return out


def _inpaint_hole_depth(depth_np: np.ndarray, hole_mask: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Fill missing depth inside *hole_mask* using neighboring observed depths (clamped [1.5, 40 m])."""
    out = np.asarray(depth_np, dtype=np.float32).copy()
    valid = active_mask & (~hole_mask) & np.isfinite(out) & (out > 0.3) & (out < 60.0)
    fallback = float(np.median(out[valid])) if valid.any() else 6.0
    fallback = float(np.clip(fallback, 1.5, 40.0))
    out[~valid] = fallback
    if hole_mask.any():
        mask_u8 = (hole_mask.astype(np.uint8)) * 255
        # Normalize depth to 0..255 for fast OpenCV Telea depth diffusion.
        d_min, d_max = float(np.min(out)), float(max(np.max(out), np.min(out) + 1e-3))
        d_norm = np.round(np.clip((out - d_min) / (d_max - d_min), 0.0, 1.0) * 255.0).astype(np.uint8)
        d_filled = cv2.inpaint(d_norm, mask_u8, 7, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        out[hole_mask] = d_filled[hole_mask] * (d_max - d_min) + d_min
    return np.clip(out, 1.5, 40.0).astype(np.float32)


def _unproject_pinhole_to_world(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    viewmat: np.ndarray,
    K: np.ndarray,
    mask: np.ndarray,
    *,
    stride: int = 12,
    min_depth_m: float = 1.2,
    max_depth_m: float = 45.0,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unproject pinhole z-depth pixels directly into world coordinates."""
    rgb_t = torch.from_numpy(rgb_u8).to(device=device, dtype=torch.float32)
    if rgb_t.max().item() > 1.5:
        rgb_t = rgb_t / 255.0
    rgb_t = rgb_t.clamp(0.0, 1.0)
    d_t = torch.from_numpy(np.asarray(depth_m, dtype=np.float32)).to(device=device)
    m_t = torch.from_numpy(np.asarray(mask, dtype=bool)).to(device=device)
    vm = torch.from_numpy(np.asarray(viewmat, dtype=np.float32)).to(device=device)
    K_t = np.asarray(K, dtype=np.float32)
    fx = float(K_t[0, 0])
    fy = float(K_t[1, 1])
    cx = float(K_t[0, 2])
    cy = float(K_t[1, 2])

    h, w = d_t.shape[:2]
    step = max(1, int(stride))
    grid_mask = torch.zeros((h, w), dtype=torch.bool, device=device)
    grid_mask[::step, ::step] = True
    valid = m_t & grid_mask & torch.isfinite(d_t) & (d_t >= min_depth_m) & (d_t <= max_depth_m)
    ys, xs = torch.nonzero(valid, as_tuple=True)
    if len(xs) == 0:
        empty3 = torch.zeros((0, 3), dtype=torch.float32, device=device)
        return empty3, empty3, empty3

    d_sel = d_t[ys, xs]
    x_c = (xs.float() - cx) / max(fx, 1e-6) * d_sel
    y_c = (ys.float() - cy) / max(fy, 1e-6) * d_sel
    pts_c = torch.stack([x_c, y_c, d_sel], dim=-1)
    R_cw = vm[:3, :3]
    t_cw = vm[:3, 3]
    pts_w = (pts_c - t_cw.unsqueeze(0)) @ R_cw
    s_iso = torch.clamp(d_sel * (step / max(fx, 1.0)) * 0.35, min=2e-3, max=0.20)
    scales_lin = s_iso.unsqueeze(-1).expand(-1, 3).contiguous()
    return pts_w.contiguous(), rgb_t[ys, xs].contiguous(), scales_lin


def run_decoupled_tier2_repair(
    model: GaussianModel,
    dataset: Any,
    probes: list[OffPathProbe],
    *,
    backend: str = "auto",
    active_sh_degree: int | None = None,
    alpha_hole_thresh: float = 0.6,
    min_hole_frac: float = 0.01,
    max_repair_views: int = 6,
    retrain_iters: int = 400,
    repair_loss_weight: float = 0.15,
    max_seed_per_view: int = 1500,
    max_gaussians: int = 350_000,
    vram_limit_mb: float = 7200.0,
    out_grid_path: Path | str | None = None,
    rasterize_mode: str = "antialiased",
    device: str | torch.device = "cuda:0",
    seed: int = 42,
) -> Tier2RepairResult:
    """Execute strictly VRAM-isolated Render -> Unload -> Repair -> Unload -> Retrain loop."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    dev_idx = dev.index if (dev.type == "cuda" and dev.index is not None) else 0
    sh_deg = model.sh_degree if active_sh_degree is None else min(int(active_sh_degree), model.sh_degree)
    width = int(getattr(dataset, "width", dataset.cameras.width))
    height = int(getattr(dataset, "height", dataset.cameras.height))
    probe_cam_model = str(getattr(probes[0], "camera_model", getattr(dataset, "camera_model", "fisheye"))) if probes else str(getattr(dataset, "camera_model", "fisheye"))
    is_pinhole_probe = probe_cam_model == "pinhole"
    if is_pinhole_probe:
        active_mask_np = np.ones((height, width), dtype=bool)
    else:
        fov_frac = float(getattr(dataset.cameras, "fov_valid_frac", 0.94))
        active_mask_np = active_circle_mask(width, height, valid_frac=fov_frac)
    active_px = max(int(active_mask_np.sum()), 1)

    backend_obj = select_repair_backend(backend, device=str(dev))

    # --- Stage A: Render probes & unload GPU model ---
    snapshots: list[dict[str, Any]] = []
    with VRAMTracker(limit_mb=vram_limit_mb, device=dev_idx, enforce=(dev.type == "cuda"), label="tier2_stage_a") as tr_a:
        model.to(dev)
        active_mask_t = torch.from_numpy(active_mask_np).to(device=dev, dtype=torch.bool)
        with torch.no_grad():
            means = model.means
            quats = model.activated_quats()
            scales = model.activated_scales()
            opas = model.activated_opacities()
            cols = model.colors_sh(active_sh_degree=sh_deg)

            for p in probes:
                vm = torch.from_numpy(p.viewmat).to(device=dev, dtype=torch.float32).unsqueeze(0)
                K_t = torch.from_numpy(p.K).to(device=dev, dtype=torch.float32).unsqueeze(0)
                rad_t = torch.from_numpy(p.radial).to(device=dev, dtype=torch.float32).unsqueeze(0)
                p_cam = str(getattr(p, "camera_model", probe_cam_model))
                rgb, alpha, depth, _m = render_fisheye(
                    means=means, quats=quats, scales=scales, opacities=opas, colors=cols,
                    viewmat=vm, K=K_t, width=width, height=height,
                    sh_degree=sh_deg, radial_coeffs=rad_t, with_ut=False, rasterize_mode=rasterize_mode,
                    camera_model=p_cam, render_mode="RGB+ED",
                )
                hole_t = active_mask_t & (alpha < float(alpha_hole_thresh))
                h_frac = float(hole_t.sum().item()) / float(active_px)
                m_alpha = float(alpha[active_mask_t].mean().item())
                if h_frac >= float(min_hole_frac):
                    rgb_u8 = np.round(rgb.detach().cpu().float().clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
                    depth_np = (
                        depth.detach().cpu().float().numpy()
                        if depth is not None
                        else np.full((height, width), 6.0, dtype=np.float32)
                    )
                    snapshots.append(
                        {
                            "probe": p,
                            "rgb_u8": rgb_u8,
                            "hole_mask": hole_t.detach().cpu().numpy(),
                            "depth_np": depth_np,
                            "hole_frac": h_frac,
                            "mean_alpha": m_alpha,
                        }
                    )
        # Unload model off CUDA before loading any repair backend!
        model.to("cpu")
        release_cuda_cache()

    snapshots.sort(key=lambda s: s["hole_frac"], reverse=True)
    selected = snapshots[: max(0, int(max_repair_views))]
    if not selected:
        model.to(dev)
        return Tier2RepairResult(
            model=model,
            backend_used=backend_obj.name,
            views_repaired=0,
            seeded_hole_gaussians=0,
            retrain_iters=0,
            mean_hole_before=0.0,
            mean_hole_after=0.0,
            mean_alpha_before=1.0,
            mean_alpha_after=1.0,
            stage_a_vram_mb=round(float(tr_a.peak_allocated_mb), 2),
            stage_b_vram_mb=0.0,
            stage_c_vram_mb=0.0,
            peak_vram_mb=round(float(tr_a.peak_allocated_mb), 2),
            elapsed_s=round(time.perf_counter() - t0, 3),
            grid_path=None,
        )

    mean_hole_before = float(np.mean([s["hole_frac"] for s in selected]))
    mean_alpha_before = float(np.mean([s["mean_alpha"] for s in selected]))

    # --- Stage B: Isolated 2D repair (batch_size=1) & unload ---
    repaired_items: list[dict[str, Any]] = []
    grid_rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    grid_path_str: str | None = None
    with VRAMTracker(limit_mb=vram_limit_mb, device=dev_idx, enforce=(dev.type == "cuda"), label="tier2_stage_b") as tr_b:
        backend_obj.load()
        try:
            for s in selected:
                d_filled = _inpaint_hole_depth(s["depth_np"], s["hole_mask"], active_mask_np)
                rep_u8 = backend_obj.repair(s["rgb_u8"], s["hole_mask"], d_filled)
                repaired_items.append(
                    {
                        "probe": s["probe"],
                        "repaired_u8": rep_u8,
                        "hole_mask": s["hole_mask"],
                        "depth_filled": d_filled,
                    }
                )
                if out_grid_path is not None:
                    label = f"{s['probe'].probe_id} hole={s['hole_frac']*100:.1f}%"
                    grid_rows.append((label, s["rgb_u8"], s["hole_mask"], rep_u8))
        finally:
            backend_obj.unload()
            release_cuda_cache()

    if out_grid_path is not None and grid_rows:
        grid_path_str = str(_save_repair_grid(grid_rows, out_grid_path))

    # --- Stage C: Seed repaired holes & short low-weight fine-tuning ---
    seeded_total = 0
    rng = random.Random(seed)
    scene_scale = max(float(getattr(dataset, "scene_scale_m", 10.0)), 1.0)
    is_streaming = isinstance(dataset, StreamingFisheyeDataset)

    with VRAMTracker(limit_mb=vram_limit_mb, device=dev_idx, enforce=(dev.type == "cuda"), label="tier2_stage_c") as tr_c:
        model.to(dev)
        active_mask_t = torch.from_numpy(active_mask_np).to(device=dev, dtype=torch.bool)
        for idx, item in enumerate(repaired_items):
            rem = max(0, int(max_gaussians) - model.num_gaussians)
            cap = min(int(max_seed_per_view), rem)
            if cap <= 0:
                break
            p: OffPathProbe = item["probe"]
            p_cam = str(getattr(p, "camera_model", probe_cam_model))
            if p_cam == "pinhole":
                new_xyz, new_rgb, new_scales = _unproject_pinhole_to_world(
                    item["repaired_u8"],
                    item["depth_filled"],
                    p.viewmat,
                    p.K,
                    item["hole_mask"],
                    stride=12,
                    min_depth_m=1.2,
                    max_depth_m=45.0,
                    device=dev,
                )
            else:
                new_xyz, new_rgb, new_scales = unproject_frame_to_world(
                    item["repaired_u8"],
                    item["depth_filled"],
                    p.viewmat,
                    p.K,
                    p.radial,
                    item["hole_mask"],
                    stride=12,
                    min_depth_m=1.2,
                    max_depth_m=45.0,
                    device=dev,
                )
            if len(new_xyz) > cap:
                gen = torch.Generator(device=dev).manual_seed(seed + idx)
                sel = torch.randperm(len(new_xyz), generator=gen, device=dev)[:cap]
                new_xyz, new_rgb, new_scales = new_xyz[sel], new_rgb[sel], new_scales[sel]
            if len(new_xyz) > 0:
                seeded_total += model.append_gaussians(new_xyz, new_rgb, new_scales, init_opacity=0.25)

        if retrain_iters > 0 and dataset.train_views:
            from d2m.gs.trainer import _assert_finite_model, _colors_from_params, build_optimizers

            params = model.to_param_dict()
            optimizers = build_optimizers(
                params,
                scene_scale=scene_scale,
                consistent_scale=is_pinhole_probe,
            )
            optimizers["means"].param_groups[0]["lr"] *= 0.5
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

            repair_tensors = [
                {
                    "probe": it["probe"],
                    "rgb": torch.from_numpy(it["repaired_u8"]).to(device=dev, dtype=torch.float32).div_(255.0),
                    "mask": torch.from_numpy(
                        cv2.dilate((it["hole_mask"].astype(np.uint8)) * 255, k_dil, iterations=1) > 0
                    ).to(device=dev, dtype=torch.bool),
                    "viewmat": torch.from_numpy(it["probe"].viewmat).to(device=dev, dtype=torch.float32).unsqueeze(0),
                    "K": torch.from_numpy(it["probe"].K).to(device=dev, dtype=torch.float32).unsqueeze(0),
                    "radial": torch.from_numpy(it["probe"].radial).to(device=dev, dtype=torch.float32).unsqueeze(0),
                }
                for it in repaired_items
            ]

            for step in range(int(retrain_iters)):
                use_repair = (step % 5 == 0) and bool(repair_tensors)
                quats = params["quats"] / torch.clamp(torch.linalg.norm(params["quats"], dim=-1, keepdim=True), min=1e-8)
                scales_lin = torch.exp(torch.clamp(params["scales"], min=-12.0, max=4.0))
                opas = torch.sigmoid(params["opacities"])
                colors = _colors_from_params(params, sh_deg, model.sh_degree)

                if use_repair:
                    rt = rng.choice(repair_tensors)
                    rt_cam = str(getattr(rt["probe"], "camera_model", probe_cam_model))
                    pred_rgb, _a, _d, _m = render_fisheye(
                        means=params["means"], quats=quats, scales=scales_lin, opacities=opas, colors=colors,
                        viewmat=rt["viewmat"], K=rt["K"], width=width, height=height,
                        sh_degree=sh_deg, radial_coeffs=rt["radial"], with_ut=False, rasterize_mode=rasterize_mode,
                        camera_model=rt_cam, render_mode="RGB+ED",
                    )
                    # Low-weight supervision strictly inside repaired hole mask (+ soft seam ring).
                    photo_loss, _l1, _ss = masked_photometric_loss(pred_rgb, rt["rgb"], rt["mask"], lambda_ssim=0.2)
                    loss = float(repair_loss_weight) * photo_loss
                else:
                    v_kf, v_lens = rng.choice(dataset.train_views)
                    sample = (
                        dataset.get_view(v_kf, v_lens, device=dev, need_depth=False)
                        if is_streaming
                        else dataset.get_view(v_kf, v_lens, device=dev)
                    )
                    s_cam = str(getattr(sample, "camera_model", probe_cam_model))
                    pred_rgb, _a, _d, _m = render_fisheye(
                        means=params["means"], quats=quats, scales=scales_lin, opacities=opas, colors=colors,
                        viewmat=sample.viewmat, K=sample.K, width=int(sample.rgb.shape[1]), height=int(sample.rgb.shape[0]),
                        sh_degree=sh_deg, radial_coeffs=sample.radial, with_ut=False, rasterize_mode=rasterize_mode,
                        camera_model=s_cam, render_mode="RGB+ED",
                    )
                    photo_loss, _l1, _ss = masked_photometric_loss(
                        pred_rgb,
                        sample.rgb,
                        sample.mask,
                        lambda_ssim=0.2,
                        all_valid=bool(getattr(sample, "all_valid_mask", False)),
                    )
                    loss = photo_loss + 0.005 * F.relu(scales_lin - 0.25).mean()

                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(f"Non-finite Tier-2 retrain loss at step {step}: {loss.item()}")
                loss.backward()
                for opt in optimizers.values():
                    opt.step()
                    opt.zero_grad(set_to_none=True)

            model.sync_from_param_dict(params)
            _assert_finite_model(model)
            del optimizers

        # Re-evaluate repaired probes after Stage C to measure real hole/alpha change.
        after_holes: list[float] = []
        after_alphas: list[float] = []
        with torch.no_grad():
            means = model.means
            quats = model.activated_quats()
            scales = model.activated_scales()
            opas = model.activated_opacities()
            cols = model.colors_sh(active_sh_degree=sh_deg)
            for s in selected:
                p = s["probe"]
                vm = torch.from_numpy(p.viewmat).to(device=dev, dtype=torch.float32).unsqueeze(0)
                K_t = torch.from_numpy(p.K).to(device=dev, dtype=torch.float32).unsqueeze(0)
                rad_t = torch.from_numpy(p.radial).to(device=dev, dtype=torch.float32).unsqueeze(0)
                p_cam = str(getattr(p, "camera_model", probe_cam_model))
                _rgb, alpha, _d, _m = render_fisheye(
                    means=means, quats=quats, scales=scales, opacities=opas, colors=cols,
                    viewmat=vm, K=K_t, width=width, height=height,
                    sh_degree=sh_deg, radial_coeffs=rad_t, with_ut=False, rasterize_mode=rasterize_mode,
                    camera_model=p_cam, render_mode="RGB+ED",
                )
                after_holes.append(float((active_mask_t & (alpha < float(alpha_hole_thresh))).sum().item()) / float(active_px))
                after_alphas.append(float(alpha[active_mask_t].mean().item()))
        release_cuda_cache()

    peak_all = max(float(tr_a.peak_allocated_mb), float(tr_b.peak_allocated_mb), float(tr_c.peak_allocated_mb))
    return Tier2RepairResult(
        model=model,
        backend_used=backend_obj.name,
        views_repaired=len(selected),
        seeded_hole_gaussians=seeded_total,
        retrain_iters=int(retrain_iters),
        mean_hole_before=round(mean_hole_before, 5),
        mean_hole_after=round(float(np.mean(after_holes)), 5),
        mean_alpha_before=round(mean_alpha_before, 4),
        mean_alpha_after=round(float(np.mean(after_alphas)), 4),
        stage_a_vram_mb=round(float(tr_a.peak_allocated_mb), 2),
        stage_b_vram_mb=round(float(tr_b.peak_allocated_mb), 2),
        stage_c_vram_mb=round(float(tr_c.peak_allocated_mb), 2),
        peak_vram_mb=round(peak_all, 2),
        elapsed_s=round(time.perf_counter() - t0, 3),
        grid_path=grid_path_str,
    )
