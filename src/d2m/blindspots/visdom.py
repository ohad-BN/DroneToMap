"""VisDom multi-view visibility accumulator, floater pruning & binary .ply loader (M5.P1.1)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from d2m.gs.camera import FisheyeCameraSet
from d2m.gs.init_points import GaussianModel
from d2m.pose.rig import project_kb


@dataclass
class VisDomReport:
    total_before: int
    kept: int
    pruned_low_vis: int
    pruned_sky_floater: int
    min_views: int
    view_count_histogram: dict[str, int]
    elapsed_s: float


def compute_gaussian_visibility(
    means: torch.Tensor,
    cameras: FisheyeCameraSet,
    train_views: list[tuple[int, int]],
    *,
    active_mask_frac: float | None = None,
    min_depth_m: float = 0.4,
    max_depth_m: float = 80.0,
    chunk_size: int = 100_000,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Count distinct training views observing each 3D Gaussian inside the active fisheye circle.

    Uses chunked Kannala-Brandt projection so peak VRAM stays well under 200 MB even for 600k+ GS.
    Returns an ``int32`` tensor of shape ``[N]`` on ``means.device``.
    """
    out_dev = means.device
    dev = torch.device(device) if device is not None else out_dev
    n = int(means.shape[0])
    if n == 0 or not train_views:
        return torch.zeros((n,), dtype=torch.int32, device=out_dev)

    width = int(cameras.width)
    height = int(cameras.height)
    f = float(cameras.K[0, 0])
    cx = float(cameras.K[0, 2])
    cy = float(cameras.K[1, 2])
    k1 = float(cameras.radial_coeffs[0])
    k2 = float(cameras.radial_coeffs[1])

    frac = float(cameras.fov_valid_frac if active_mask_frac is None else active_mask_frac)
    cx_c = (width - 1) * 0.5
    cy_c = (height - 1) * 0.5
    r_max_sq = (frac * min(width, height) * 0.5) ** 2

    vis_cpu = torch.zeros((n,), dtype=torch.int32, device=dev)
    step = max(1, int(chunk_size))

    # Pre-move camera extrinsics as tiny tensors on dev (K views x 4x4 < 100 KB).
    view_mats: list[tuple[torch.Tensor, torch.Tensor]] = []
    for kf_pos, lens_id in train_views:
        w2c = cameras.w2c_top[kf_pos] if lens_id == 0 else cameras.w2c_bot[kf_pos]
        R_t = torch.from_numpy(w2c[:3, :3]).to(device=dev, dtype=torch.float32)
        t_t = torch.from_numpy(w2c[:3, 3]).to(device=dev, dtype=torch.float32)
        view_mats.append((R_t, t_t))

    with torch.no_grad():
        for start in range(0, n, step):
            end = min(start + step, n)
            pts_w = means[start:end].to(device=dev, dtype=torch.float32)
            counts = torch.zeros((end - start,), dtype=torch.int32, device=dev)

            for R_t, t_t in view_mats:
                pts_c = pts_w @ R_t.T + t_t
                uv, radial_dist, valid = project_kb(pts_c, f, cx, cy, k1, k2)
                u = uv[:, 0]
                v = uv[:, 1]
                in_bounds = (
                    valid
                    & (pts_c[:, 2] > 0.0)
                    & (radial_dist >= float(min_depth_m))
                    & (radial_dist <= float(max_depth_m))
                    & (u >= 0.0)
                    & (u < float(width))
                    & (v >= 0.0)
                    & (v < float(height))
                    & (((u - cx_c) ** 2 + (v - cy_c) ** 2) <= r_max_sq)
                )
                counts += in_bounds.to(dtype=torch.int32)

            vis_cpu[start:end] = counts

    return vis_cpu.to(device=out_dev)


def _chunked_min_dist(
    pts: torch.Tensor,
    centers: torch.Tensor,
    *,
    chunk_size: int = 65_536,
) -> torch.Tensor:
    n = int(pts.shape[0])
    out = torch.empty((n,), dtype=torch.float32, device=pts.device)
    c_f = centers.to(device=pts.device, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            d = torch.cdist(pts[start:end].float(), c_f)
            out[start:end] = d.min(dim=1).values
    return out


def prune_visdom_floaters(
    means: torch.Tensor,
    opacities_lin: torch.Tensor,
    vis_count: torch.Tensor,
    *,
    min_views: int = 2,
    max_dist_from_path_m: float = 55.0,
    path_centers: torch.Tensor | None = None,
    far_high_vis_protect: int = 5,
    far_high_opa_protect: float = 0.8,
) -> tuple[torch.Tensor, VisDomReport]:
    """Identify low-visibility single-view floaters and uncorroborated distant sky floaters."""
    t0 = time.perf_counter()
    n = int(means.shape[0])
    vc = vis_count.to(device=means.device, dtype=torch.int32)
    opa = opacities_lin.to(device=means.device, dtype=torch.float32)

    low_vis = vc < int(min_views)
    sky_floater = torch.zeros((n,), dtype=torch.bool, device=means.device)

    if path_centers is not None and int(path_centers.shape[0]) > 0 and n > 0:
        min_dist = _chunked_min_dist(means, path_centers)
        sky_floater = (
            (~low_vis)
            & (min_dist > float(max_dist_from_path_m))
            & (vc < int(far_high_vis_protect))
            & (opa < float(far_high_opa_protect))
        )

    keep_mask = ~(low_vis | sky_floater)
    hist = {
        "0": int((vc == 0).sum().item()),
        "1": int((vc == 1).sum().item()),
        "2": int((vc == 2).sum().item()),
        "3-4": int(((vc >= 3) & (vc <= 4)).sum().item()),
        "5-9": int(((vc >= 5) & (vc <= 9)).sum().item()),
        "10+": int((vc >= 10).sum().item()),
    }
    report = VisDomReport(
        total_before=n,
        kept=int(keep_mask.sum().item()),
        pruned_low_vis=int(low_vis.sum().item()),
        pruned_sky_floater=int(sky_floater.sum().item()),
        min_views=int(min_views),
        view_count_histogram=hist,
        elapsed_s=round(time.perf_counter() - t0, 4),
    )
    return keep_mask, report


def apply_visdom_mask_to_model(model: GaussianModel, keep_mask: torch.Tensor) -> GaussianModel:
    """Return a new ``GaussianModel`` retaining only rows where ``keep_mask`` is True."""
    m = keep_mask.to(device=model.device, dtype=torch.bool)
    if int(m.sum().item()) <= 0:
        raise ValueError("VisDom mask would prune all Gaussians (kept == 0).")
    with torch.no_grad():
        return GaussianModel(
            means=model.means.detach()[m].clone(),
            quats=model.quats.detach()[m].clone(),
            scales_log=model.scales.detach()[m].clone(),
            opacities_logit=model.opacities.detach()[m].clone(),
            sh0=model.sh0.detach()[m].clone(),
            shN=model.shN.detach()[m].clone(),
            sh_degree=model.sh_degree,
        )


def load_ply_to_gaussian_model(
    ply_path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> GaussianModel:
    """Load a binary little-endian 3DGS ``.ply`` file written by ``d2m.gs.export.export_ply``."""
    p = Path(ply_path).resolve()
    raw = p.read_bytes()
    marker = b"end_header\n"
    sep = raw.find(marker)
    if sep < 0:
        raise ValueError(f"Invalid PLY file (missing end_header): {p}")

    header_lines = raw[:sep].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header_lines:
        raise ValueError(f"Unsupported PLY format in {p}; expected binary_little_endian 1.0.")

    n_verts = -1
    prop_names: list[str] = []
    for line in header_lines:
        parts = line.strip().split()
        if len(parts) == 3 and parts[0] == "element" and parts[1] == "vertex":
            n_verts = int(parts[2])
        elif len(parts) == 3 and parts[0] == "property" and parts[1] == "float":
            prop_names.append(parts[2])

    if n_verts < 0 or not prop_names:
        raise ValueError(f"Could not parse vertex count / float properties from PLY header: {p}")

    n_props = len(prop_names)
    payload = raw[sep + len(marker) :]
    expected_bytes = n_verts * n_props * 4
    if len(payload) != expected_bytes:
        raise ValueError(
            f"PLY payload size mismatch in {p}: got {len(payload)} bytes, expected {expected_bytes}"
        )

    arr = np.frombuffer(payload, dtype="<f4").reshape(n_verts, n_props)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values found in PLY file: {p}")

    col = {name: i for i, name in enumerate(prop_names)}
    means_np = arr[:, [col["x"], col["y"], col["z"]]].copy()
    sh0_np = arr[:, [col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]]].reshape(n_verts, 1, 3).copy()
    opa_np = arr[:, col["opacity"]].copy()
    scales_np = arr[:, [col["scale_0"], col["scale_1"], col["scale_2"]]].copy()
    quats_np = arr[:, [col["rot_0"], col["rot_1"], col["rot_2"], col["rot_3"]]].copy()

    rest_cols = sorted(
        (int(name.split("_")[-1]), idx)
        for name, idx in col.items()
        if name.startswith("f_rest_")
    )
    if rest_cols:
        n_rest = len(rest_cols)
        if n_rest % 3 != 0:
            raise ValueError(f"f_rest count ({n_rest}) not divisible by 3 in {p}")
        k_rest = n_rest // 3
        sh_deg_f = math.sqrt(k_rest + 1) - 1.0
        sh_degree = int(round(sh_deg_f))
        if (sh_degree + 1) ** 2 - 1 != k_rest:
            raise ValueError(f"Unexpected SH rest coefficient count k_rest={k_rest} in {p}")
        ordered_indices = [idx for _order, idx in rest_cols]
        # Reverse channel-major [N, 3, K_rest] -> [N, K_rest, 3]
        shN_np = arr[:, ordered_indices].reshape(n_verts, 3, k_rest).transpose(0, 2, 1).copy()
    else:
        sh_degree = 0
        shN_np = np.zeros((n_verts, 0, 3), dtype=np.float32)

    dev = torch.device(device)
    return GaussianModel(
        means=torch.from_numpy(means_np).to(dev),
        quats=torch.from_numpy(quats_np).to(dev),
        scales_log=torch.from_numpy(scales_np).to(dev),
        opacities_logit=torch.from_numpy(opa_np).to(dev),
        sh0=torch.from_numpy(sh0_np).to(dev),
        shN=torch.from_numpy(shN_np).to(dev),
        sh_degree=sh_degree,
    )


def prune_by_render_weight(
    model: GaussianModel,
    dataset: Any,
    *,
    min_views: int = 2,
    rel_thresh: float = 0.1,
    min_px: float = 0.5,
    downscale: int = 2,
    min_opacity: float = 0.05,
    max_anisotropy: float = 25.0,
    rasterize_mode: str = "antialiased",
    device: str | torch.device = "cuda:0",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact per-Gaussian pixel blending-weight support pruning + haze/needle cleanup.

    Inspired by ``drone360.prune``: renders each training view at half resolution with a scalar
    color ``w = 1`` and measures each Gaussian's total pixel contribution ``d(sum(img))/dw``.
    """
    import gsplat  # type: ignore

    from d2m.gs.rasterizer import to_gsplat_K

    t0 = time.perf_counter()
    dev = torch.device(device)
    n = model.num_gaussians
    if n == 0:
        empty = torch.zeros((0,), dtype=torch.bool, device=model.device)
        return empty, {
            "total_before": 0,
            "kept": 0,
            "pruned_low_support": 0,
            "pruned_low_opacity": 0,
            "pruned_high_aniso": 0,
            "support_histogram": {},
            "elapsed_s": 0.0,
        }

    train_views = list(dataset.train_views)
    ds_factor = max(1, int(downscale))

    with torch.no_grad():
        means = model.means.detach().to(dev)
        quats = model.activated_quats().detach().to(dev)
        scales = model.activated_scales().detach().to(dev)
        opacities = model.activated_opacities().detach().to(dev)
        wmax = torch.zeros((n,), dtype=torch.float32, device=dev)
        support = torch.zeros((n,), dtype=torch.int32, device=dev)

    def _view_weights(sample: Any) -> torch.Tensor:
        h_full, w_full = int(sample.rgb.shape[0]), int(sample.rgb.shape[1])
        h_ds = max(64, h_full // ds_factor)
        w_ds = max(64, w_full // ds_factor)
        sx = float(w_ds) / float(w_full)
        sy = float(h_ds) / float(h_full)
        K_ds = to_gsplat_K(sample.K.to(dev))  # edge-based cx/cy scale linearly
        K_ds[:, 0, 0] *= sx
        K_ds[:, 0, 2] *= sx
        K_ds[:, 1, 1] *= sy
        K_ds[:, 1, 2] *= sy
        cam_model = str(getattr(sample, "camera_model", "fisheye"))
        w = torch.ones((n, 1), dtype=torch.float32, device=dev, requires_grad=True)
        with torch.enable_grad():
            renders, _alphas, _meta = gsplat.rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=w,
                viewmats=sample.viewmat.to(dev),
                Ks=K_ds,
                width=w_ds,
                height=h_ds,
                sh_degree=None,
                packed=False,
                camera_model=cam_model,
                rasterize_mode=rasterize_mode,
                render_mode="RGB",
            )
            renders.sum().backward()
        if w.grad is None:
            return torch.zeros((n,), dtype=torch.float32, device=dev)
        return w.grad[:, 0].detach()

    # Pass 1: maximum blending weight per Gaussian across all training views
    for kf_pos, view_id in train_views:
        sample = dataset.get_view(kf_pos, view_id, device=dev, need_depth=False)
        wi = _view_weights(sample)
        wmax = torch.maximum(wmax, wi)

    # Pass 2: count views contributing >= rel_thresh * wmax and >= min_px (scaled to downsampled area)
    eff_min_px = float(min_px) / float(ds_factor * ds_factor)
    thresh_map = torch.clamp(wmax * float(rel_thresh), min=eff_min_px)
    for kf_pos, view_id in train_views:
        sample = dataset.get_view(kf_pos, view_id, device=dev, need_depth=False)
        wi = _view_weights(sample)
        support += (wi >= thresh_map).to(dtype=torch.int32)

    low_support = support < int(min_views)
    low_opacity = opacities < float(min_opacity)
    aniso = scales.max(dim=-1).values / torch.clamp(scales.min(dim=-1).values, min=1e-6)
    high_aniso = aniso > float(max_anisotropy)
    keep_mask = ~(low_support | low_opacity | high_aniso)

    min_keep = min(n, max(100, int(round(0.05 * n))))
    if int(keep_mask.sum().item()) < min_keep:
        score = opacities * (support.float() + 1.0)
        top_idx = torch.topk(score, k=min_keep, largest=True).indices
        keep_mask = torch.zeros((n,), dtype=torch.bool, device=dev)
        keep_mask[top_idx] = True

    hist = {
        "0": int((support == 0).sum().item()),
        "1": int((support == 1).sum().item()),
        "2": int((support == 2).sum().item()),
        "3-4": int(((support >= 3) & (support <= 4)).sum().item()),
        "5+": int((support >= 5).sum().item()),
    }
    report = {
        "total_before": n,
        "kept": int(keep_mask.sum().item()),
        "pruned_low_support": int(low_support.sum().item()),
        "pruned_low_opacity": int(low_opacity.sum().item()),
        "pruned_high_aniso": int(high_aniso.sum().item()),
        "support_histogram": hist,
        "min_views": int(min_views),
        "min_opacity": float(min_opacity),
        "max_anisotropy": float(max_anisotropy),
        "downscale": ds_factor,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return keep_mask.to(device=model.device), report
