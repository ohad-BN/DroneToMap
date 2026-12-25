"""VisDom multi-view visibility accumulator, floater pruning & binary .ply loader (M5.P1.1)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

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
