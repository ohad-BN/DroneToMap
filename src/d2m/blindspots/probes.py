"""Off-path virtual camera probes, blindspot hole detector & distance-bin evaluator (M5.P3)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np
import torch

from d2m.gs.camera import FisheyeCameraSet
from d2m.gs.dataset import StreamingFisheyeDataset
from d2m.gs.eval import build_eval_comparison_grid
from d2m.gs.init_points import GaussianModel
from d2m.gs.rasterizer import psnr_metric, render_fisheye, ssim_score
from d2m.pose.rig import project_kb, unproject_kb

DISTANCE_BINS = ("0-1m", "1-2m", "2-4m", "4+m")


def distance_bin_label(dist_m: float) -> str:
    d = float(dist_m)
    if d < 1.0:
        return "0-1m"
    if d < 2.0:
        return "1-2m"
    if d < 4.0:
        return "2-4m"
    return "4+m"


@dataclass
class OffPathProbe:
    probe_id: str
    kf_pos: int
    frame_idx: int
    lens_id: int
    offset_m: float
    offset_vec_w: tuple[float, float, float]
    bin_label: str
    viewmat: np.ndarray  # [4, 4] float32
    K: np.ndarray        # [3, 3] float32
    radial: np.ndarray   # [4] float32
    camera_model: str = "fisheye"


def _shift_w2c(w2c: np.ndarray, delta_w: np.ndarray) -> np.ndarray:
    """Shift camera world center by *delta_w* while keeping rotation unchanged."""
    out = np.array(w2c, dtype=np.float32, copy=True)
    R = out[:3, :3]
    out[:3, 3] = out[:3, 3] - (R @ delta_w.astype(np.float32))
    return out


def _camera_centers(w2c: np.ndarray) -> np.ndarray:
    return -np.einsum("nji,nj->ni", w2c[:, :3, :3], w2c[:, :3, 3])


def _flight_basis(centers: np.ndarray, kf_pos: int) -> tuple[np.ndarray, np.ndarray]:
    """Return horizontal unit ``(right, up)`` basis perpendicular to the flight path at *kf_pos*."""
    n = len(centers)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if n >= 2:
        i0 = max(0, kf_pos - 1)
        i1 = min(n - 1, kf_pos + 1)
        fwd = centers[i1] - centers[i0]
        fwd[2] = 0.0
        n_fwd = float(np.linalg.norm(fwd))
        if n_fwd > 1e-4:
            fwd /= n_fwd
            right = np.cross(fwd, up)
            n_right = float(np.linalg.norm(right))
            if n_right > 1e-4:
                return right / n_right, up
    return np.array([1.0, 0.0, 0.0], dtype=np.float64), up


def generate_offpath_probes(
    cameras: FisheyeCameraSet,
    kf_positions: list[int] | None = None,
    *,
    offsets_m: tuple[float, ...] = (0.75, 1.5, 2.5, 4.0),
    max_probes: int = 24,
    camera_model: str = "fisheye",
    width: int | None = None,
    height: int | None = None,
    fov_deg: float = 90.0,
) -> list[OffPathProbe]:
    """Generate lateral, vertical & diagonal virtual off-path camera probes around the flight path."""
    n_kf = len(cameras.frame_idx)
    if n_kf == 0 or max_probes <= 0 or not offsets_m:
        return []

    cam_m = str(camera_model)
    if cam_m == "pinhole":
        w = int(width) if width is not None else int(cameras.width)
        h = int(height) if height is not None else int(cameras.height)
        f = float(w) * 0.5 / max(math.tan(math.radians(float(fov_deg)) * 0.5), 1e-6)
        cx = (float(w) - 1.0) * 0.5
        cy = (float(h) - 1.0) * 0.5
        probe_K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
        probe_rad = np.zeros((4,), dtype=np.float32)
    else:
        probe_K = cameras.K.copy()
        probe_rad = cameras.radial_coeffs.copy()

    positions = list(kf_positions) if kf_positions else list(range(n_kf))
    centers = _camera_centers(cameras.w2c_bot)
    # Sample evenly spaced anchor keyframes so probes cover the full trajectory.
    dirs_per_kf = 4  # +right, -right, +up, diagonal
    n_anchors = max(1, math.ceil(max_probes / max(1, len(offsets_m))))
    if len(positions) > n_anchors:
        idx = np.linspace(0, len(positions) - 1, n_anchors, dtype=int)
        anchor_kfs = [positions[i] for i in idx]
    else:
        anchor_kfs = positions

    probes: list[OffPathProbe] = []
    # Cycle offsets outer or balanced so every distance bin is represented even for small max_probes.
    dir_specs = ("+right", "-right", "+up", "diag")
    diag_scale = 1.0 / math.sqrt(2.0)

    for a_idx, kf_pos in enumerate(anchor_kfs):
        right, up = _flight_basis(centers, kf_pos)
        for o_idx, off in enumerate(offsets_m):
            if len(probes) >= max_probes:
                return probes
            d_name = dir_specs[(a_idx + o_idx) % dirs_per_kf]
            if d_name == "+right":
                u_dir = right
            elif d_name == "-right":
                u_dir = -right
            elif d_name == "+up":
                u_dir = up
            else:
                u_dir = (right + up) * diag_scale
            delta_w = u_dir * float(off)
            lens_id = (a_idx + o_idx) % 2
            base_w2c = cameras.w2c_top[kf_pos] if lens_id == 0 else cameras.w2c_bot[kf_pos]
            vm = _shift_w2c(base_w2c, delta_w)
            probes.append(
                OffPathProbe(
                    probe_id=f"kf{int(cameras.frame_idx[kf_pos])}_l{lens_id}_{d_name}_{off:.2f}m",
                    kf_pos=int(kf_pos),
                    frame_idx=int(cameras.frame_idx[kf_pos]),
                    lens_id=int(lens_id),
                    offset_m=float(off),
                    offset_vec_w=(float(delta_w[0]), float(delta_w[1]), float(delta_w[2])),
                    bin_label=distance_bin_label(off),
                    viewmat=vm,
                    K=probe_K.copy(),
                    radial=probe_rad.copy(),
                    camera_model=cam_m,
                )
            )
    return probes


def _hole_overlay_u8(
    rgb_t: torch.Tensor,
    hole_mask: torch.Tensor,
    discont_mask: torch.Tensor,
) -> np.ndarray:
    """Create RGB visualization highlighting hole pixels (red) and depth jumps (yellow)."""
    vis = rgb_t.detach().cpu().float().clamp(0.0, 1.0).numpy().copy()
    hm = hole_mask.detach().cpu().numpy()
    dm = discont_mask.detach().cpu().numpy() & (~hm)
    if hm.any():
        vis[hm] = 0.35 * vis[hm] + 0.65 * np.array([1.0, 0.12, 0.12], dtype=np.float32)
    if dm.any():
        vis[dm] = 0.45 * vis[dm] + 0.55 * np.array([1.0, 0.9, 0.1], dtype=np.float32)
    return np.round(np.clip(vis, 0.0, 1.0) * 255.0).astype(np.uint8)


def _rgb_to_u8(rgb_t: torch.Tensor) -> np.ndarray:
    arr = rgb_t.detach().cpu().float().clamp(0.0, 1.0).numpy()
    return np.round(arr * 255.0).astype(np.uint8)


def detect_blindspots(
    model: GaussianModel,
    probes: list[OffPathProbe],
    width: int,
    height: int,
    active_mask: torch.Tensor | np.ndarray,
    *,
    alpha_hole_thresh: float = 0.6,
    depth_jump_ratio: float = 0.35,
    active_sh_degree: int | None = None,
    out_grid_path: Path | str | None = None,
    max_grid_rows: int = 4,
    camera_model: str | None = None,
    rasterize_mode: str = "antialiased",
    device: str | torch.device = "cuda:0",
) -> dict[str, Any]:
    """Render off-path probes, measure hole/depth-discontinuity blindspots, and write visual grid."""
    if not probes:
        raise ValueError("Cannot run detect_blindspots with an empty probes list.")

    dev = torch.device(device)
    sh_deg = model.sh_degree if active_sh_degree is None else min(int(active_sh_degree), model.sh_degree)
    mask_t = (
        active_mask.to(device=dev, dtype=torch.bool)
        if isinstance(active_mask, torch.Tensor)
        else torch.from_numpy(np.asarray(active_mask)).to(device=dev, dtype=torch.bool)
    )
    active_px = max(int(mask_t.sum().item()), 1)

    probe_records: list[dict[str, Any]] = []
    # Keep tiny CPU snapshots only for worst-ranking grid rendering.
    snapshots: list[tuple[np.ndarray, np.ndarray]] = []
    bin_buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in DISTANCE_BINS}

    with torch.no_grad():
        means = model.means.to(dev)
        quats = model.activated_quats().to(dev)
        scales = model.activated_scales().to(dev)
        opacities = model.activated_opacities().to(dev)
        colors = model.colors_sh(active_sh_degree=sh_deg).to(dev)

        for p in probes:
            vm = torch.from_numpy(p.viewmat).to(device=dev, dtype=torch.float32).unsqueeze(0)
            K_t = torch.from_numpy(p.K).to(device=dev, dtype=torch.float32).unsqueeze(0)
            rad_t = torch.from_numpy(p.radial).to(device=dev, dtype=torch.float32).unsqueeze(0)
            p_cam = str(camera_model or getattr(p, "camera_model", "fisheye"))
            rgb, alpha, depth, _meta = render_fisheye(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmat=vm,
                K=K_t,
                width=int(width),
                height=int(height),
                sh_degree=sh_deg,
                radial_coeffs=rad_t,
                with_ut=False,
                rasterize_mode=rasterize_mode,
                camera_model=p_cam,
                render_mode="RGB+ED",
            )
            hole_mask = mask_t & (alpha < float(alpha_hole_thresh))
            hole_frac = float(hole_mask.sum().item()) / float(active_px)
            mean_alpha = float(alpha[mask_t].mean().item()) if bool(mask_t.any()) else 0.0

            discont_mask = torch.zeros_like(mask_t)
            if depth is not None and height >= 4 and width >= 4:
                log_d = torch.log(depth.clamp(min=0.1))
                dx = torch.zeros_like(log_d)
                dy = torch.zeros_like(log_d)
                dx[:, 1:] = torch.abs(log_d[:, 1:] - log_d[:, :-1])
                dy[1:, :] = torch.abs(log_d[1:, :] - log_d[:-1, :])
                jump = torch.maximum(dx, dy)
                discont_mask = mask_t & (jump > float(depth_jump_ratio)) & (alpha < 0.9)
            discont_frac = float(discont_mask.sum().item()) / float(active_px)
            score = 0.75 * hole_frac + 0.25 * discont_frac

            rec = {
                "probe_id": p.probe_id,
                "kf_pos": p.kf_pos,
                "frame_idx": p.frame_idx,
                "lens_id": p.lens_id,
                "offset_m": round(p.offset_m, 3),
                "bin_label": p.bin_label,
                "hole_fraction": round(hole_frac, 5),
                "depth_discont_fraction": round(discont_frac, 5),
                "mean_alpha": round(mean_alpha, 4),
                "blindspot_score": round(score, 5),
            }
            probe_records.append(rec)
            bin_buckets[p.bin_label].append(rec)
            if out_grid_path is not None:
                snapshots.append((_rgb_to_u8(rgb), _hole_overlay_u8(rgb, hole_mask, discont_mask)))

    by_bin: dict[str, dict[str, Any]] = {}
    for b in DISTANCE_BINS:
        recs = bin_buckets[b]
        if not recs:
            by_bin[b] = {
                "count": 0,
                "mean_hole_fraction": None,
                "mean_alpha": None,
                "mean_blindspot_score": None,
            }
        else:
            by_bin[b] = {
                "count": len(recs),
                "mean_hole_fraction": round(float(np.mean([r["hole_fraction"] for r in recs])), 5),
                "mean_alpha": round(float(np.mean([r["mean_alpha"] for r in recs])), 4),
                "mean_blindspot_score": round(float(np.mean([r["blindspot_score"] for r in recs])), 5),
            }

    grid_path_str: str | None = None
    if out_grid_path is not None:
        order = sorted(range(len(probe_records)), key=lambda i: probe_records[i]["blindspot_score"], reverse=True)
        chosen = order[: max(1, int(max_grid_rows))]
        panels: list[tuple[str, np.ndarray, np.ndarray]] = []
        for i in chosen:
            r = probe_records[i]
            label = (
                f"WORST {r['probe_id']} hole={r['hole_fraction']*100:.1f}% "
                f"a={r['mean_alpha']:.2f} score={r['blindspot_score']:.3f}"
            )
            rendered_u8, overlay_u8 = snapshots[i]
            panels.append((label, rendered_u8, overlay_u8))
        written = build_eval_comparison_grid(
            panels,
            out_grid_path,
            left_tag="RENDERED",
            right_tag="BLINDSPOT MASK",
        )
        grid_path_str = str(written)

    return {
        "num_probes": len(probe_records),
        "alpha_hole_thresh": float(alpha_hole_thresh),
        "mean_hole_fraction": round(float(np.mean([r["hole_fraction"] for r in probe_records])), 5),
        "mean_alpha": round(float(np.mean([r["mean_alpha"] for r in probe_records])), 4),
        "mean_blindspot_score": round(float(np.mean([r["blindspot_score"] for r in probe_records])), 5),
        "by_bin": by_bin,
        "probes": probe_records,
        "grid_path": grid_path_str,
    }


def _reprojected_consistency_psnr(
    model: GaussianModel,
    dataset: Any,
    *,
    probe_offset_m: float,
    max_views: int,
    active_sh_degree: int,
    rasterize_mode: str,
    device: torch.device,
) -> float | None:
    """Warp real held-out RGB+depth into a laterally shifted virtual view and compute PSNR vs 3DGS."""
    if not hasattr(dataset, "cameras"):
        return None
    centers = _camera_centers(dataset.cameras.w2c_bot)
    is_streaming = isinstance(dataset, StreamingFisheyeDataset)
    eval_views = list(dataset.eval_views)
    if not eval_views:
        return None
    step = max(1, len(eval_views) // max(1, int(max_views)))
    selected = eval_views[::step][: max(1, int(max_views))]

    psnrs: list[float] = []
    with torch.no_grad():
        means = model.means.to(device)
        quats = model.activated_quats().to(device)
        scales = model.activated_scales().to(device)
        opacities = model.activated_opacities().to(device)
        colors = model.colors_sh(active_sh_degree=active_sh_degree).to(device)

        for kf_pos, lens_id in selected:
            sample = (
                dataset.get_view(kf_pos, lens_id, device=device, need_depth=True)
                if is_streaming
                else dataset.get_view(kf_pos, lens_id, device=device)
            )
            if sample.depth_m.numel() == 0:
                continue
            right, _up = _flight_basis(centers, kf_pos)
            delta_w = right * float(probe_offset_m)
            base_vm_np = sample.viewmat[0].detach().cpu().numpy()
            shift_vm_np = _shift_w2c(base_vm_np, delta_w)
            shift_vm = torch.from_numpy(shift_vm_np).to(device=device, dtype=torch.float32).unsqueeze(0)

            h, w = int(sample.rgb.shape[0]), int(sample.rgb.shape[1])
            pred_rgb, pred_alpha, _pred_d, _meta = render_fisheye(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmat=shift_vm,
                K=sample.K,
                width=w,
                height=h,
                sh_degree=active_sh_degree,
                radial_coeffs=sample.radial,
                with_ut=False,
                rasterize_mode=rasterize_mode,
                render_mode="RGB+ED",
            )
            pred_rgb_c = pred_rgb.clamp(0.0, 1.0)

            # Subsample source pixels on a 4x4 grid, unproject M2 depth, reproject into shifted camera.
            K_t = sample.K[0]
            f = float(K_t[0, 0].item())
            cx = float(K_t[0, 2].item())
            cy = float(K_t[1, 2].item())
            rad = sample.radial.reshape(-1)
            k1 = float(rad[0].item()) if len(rad) >= 1 else 0.0
            k2 = float(rad[1].item()) if len(rad) >= 2 else 0.0

            grid = torch.zeros((h, w), dtype=torch.bool, device=device)
            grid[::4, ::4] = True
            valid_src = sample.mask & grid & torch.isfinite(sample.depth_m) & (sample.depth_m >= 1.0) & (sample.depth_m <= 50.0)
            ys, xs = torch.nonzero(valid_src, as_tuple=True)
            if len(xs) < 64:
                continue

            uv_s = torch.stack([xs.float(), ys.float()], dim=-1).double()
            rays_s = unproject_kb(uv_s, f, cx, cy, k1, k2).float()
            pts_c0 = rays_s * sample.depth_m[ys, xs].unsqueeze(-1)
            R0 = sample.viewmat[0, :3, :3]
            t0 = sample.viewmat[0, :3, 3]
            pts_w = (pts_c0 - t0.unsqueeze(0)) @ R0
            R1 = shift_vm[0, :3, :3]
            t1 = shift_vm[0, :3, 3]
            pts_c1 = pts_w @ R1.T + t1.unsqueeze(0)
            uv1, _r1, ok1 = project_kb(pts_c1.double(), f, cx, cy, k1, k2)
            u1 = torch.round(uv1[:, 0]).long()
            v1 = torch.round(uv1[:, 1]).long()
            in_b = ok1 & (pts_c1[:, 2] > 0.3) & (u1 >= 0) & (u1 < w) & (v1 >= 0) & (v1 < h)
            if int(in_b.sum().item()) < 32:
                continue
            uu = u1[in_b]
            vv = v1[in_b]
            in_vis = sample.mask[vv, uu] & (pred_alpha[vv, uu] >= 0.5)
            if int(in_vis.sum().item()) < 32:
                continue
            src_col = sample.rgb[ys[in_b][in_vis], xs[in_b][in_vis]].clamp(0.0, 1.0)
            ren_col = pred_rgb_c[vv[in_vis], uu[in_vis]]
            mse = float(((ren_col - src_col) ** 2).mean().item())
            psnr_v = 100.0 if mse <= 1e-10 else float(-10.0 * math.log10(mse))
            psnrs.append(psnr_v)

    if not psnrs:
        return None
    return round(float(np.mean(psnrs)), 4)


def evaluate_offpath_distance_bins(
    model: GaussianModel,
    dataset: Any,
    *,
    device: str | torch.device = "cuda:0",
    active_sh_degree: int | None = None,
    probe_offset_m: float = 1.5,
    max_consistency_views: int = 8,
    camera_model: str | None = None,
    rasterize_mode: str = "antialiased",
) -> dict[str, Any]:
    """Bin held-out eval views by distance to nearest train camera + compute 1.5 m warp consistency PSNR."""
    dev = torch.device(device)
    sh_deg = model.sh_degree if active_sh_degree is None else min(int(active_sh_degree), model.sh_degree)
    is_streaming = isinstance(dataset, StreamingFisheyeDataset)

    train_centers: np.ndarray | None = None
    if hasattr(dataset, "cameras") and dataset.train_kf_positions:
        train_centers = _camera_centers(dataset.cameras.w2c_bot[dataset.train_kf_positions])

    buckets: dict[str, list[dict[str, float]]] = {b: [] for b in DISTANCE_BINS}
    with torch.no_grad():
        means = model.means.to(dev)
        quats = model.activated_quats().to(dev)
        scales = model.activated_scales().to(dev)
        opacities = model.activated_opacities().to(dev)
        colors = model.colors_sh(active_sh_degree=sh_deg).to(dev)

        for kf_pos, lens_id in dataset.eval_views:
            sample = (
                dataset.get_view(kf_pos, lens_id, device=dev, need_depth=False)
                if is_streaming
                else dataset.get_view(kf_pos, lens_id, device=dev)
            )
            vm_np = sample.viewmat[0].detach().cpu().numpy()
            c_eval = -vm_np[:3, :3].T @ vm_np[:3, 3]
            if train_centers is not None and len(train_centers) > 0:
                min_dist = float(np.linalg.norm(train_centers - c_eval[None, :], axis=1).min())
            else:
                min_dist = 0.0
            b_label = distance_bin_label(min_dist)

            h, w = int(sample.rgb.shape[0]), int(sample.rgb.shape[1])
            s_cam = str(camera_model or getattr(sample, "camera_model", "fisheye"))
            pred_rgb, _a, _d, _m = render_fisheye(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmat=sample.viewmat,
                K=sample.K,
                width=w,
                height=h,
                sh_degree=sh_deg,
                radial_coeffs=sample.radial,
                with_ut=False,
                rasterize_mode=rasterize_mode,
                camera_model=s_cam,
                render_mode="RGB+ED",
            )
            p_clamped = pred_rgb.clamp(0.0, 1.0)
            psnr_v = psnr_metric(p_clamped, sample.rgb, mask=sample.mask)
            ssim_v = float(ssim_score(p_clamped, sample.rgb.clamp(0.0, 1.0), mask=sample.mask).item())
            buckets[b_label].append({"dist_m": min_dist, "psnr_db": psnr_v, "ssim": ssim_v})

    bins_out: dict[str, dict[str, Any]] = {}
    for b in DISTANCE_BINS:
        recs = buckets[b]
        if not recs:
            bins_out[b] = {"count": 0, "mean_psnr_db": None, "mean_ssim": None}
        else:
            bins_out[b] = {
                "count": len(recs),
                "mean_psnr_db": round(float(np.mean([r["psnr_db"] for r in recs])), 4),
                "mean_ssim": round(float(np.mean([r["ssim"] for r in recs])), 5),
            }

    psnr_offpath_1_4m = _reprojected_consistency_psnr(
        model,
        dataset,
        probe_offset_m=probe_offset_m,
        max_views=max_consistency_views,
        active_sh_degree=sh_deg,
        rasterize_mode=rasterize_mode,
        device=dev,
    )
    return {
        "probe_offset_m": float(probe_offset_m),
        "psnr_offpath_1_4m_db": psnr_offpath_1_4m,
        "by_bin": bins_out,
    }
