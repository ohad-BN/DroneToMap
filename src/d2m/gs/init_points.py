"""Hybrid depth + M3 landmark GaussianModel initializer (M4.P2.1).

Stores parameters in the exact dict-key convention expected by ``gsplat.strategy.DefaultStrategy``:
``means``, ``quats``, ``scales`` (log-space), ``opacities`` (logit-space), ``sh0``, ``shN``.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn

from d2m.gs.rasterizer import SH_C0
from d2m.pose.rig import unproject_kb


def rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB in ``[0, 1]`` of shape ``[N, 3]`` to DC spherical harmonic ``[N, 1, 3]``."""
    return ((rgb.clamp(0.0, 1.0) - 0.5) / SH_C0).unsqueeze(1)


def sh0_to_rgb(sh0: torch.Tensor) -> torch.Tensor:
    """Convert DC spherical harmonic ``[N, 1, 3]`` back to RGB in ``[0, 1]`` of shape ``[N, 3]``."""
    return (sh0.squeeze(1) * SH_C0 + 0.5).clamp(0.0, 1.0)


def _logit(p: float) -> float:
    p_c = min(max(p, 1e-5), 1.0 - 1e-5)
    return math.log(p_c / (1.0 - p_c))


class GaussianModel(nn.Module):
    """Differentiable 3D Gaussian scene representation compatible with ``gsplat 1.5.3``."""

    def __init__(
        self,
        means: torch.Tensor,
        quats: torch.Tensor,
        scales_log: torch.Tensor,
        opacities_logit: torch.Tensor,
        sh0: torch.Tensor,
        shN: torch.Tensor,
        *,
        sh_degree: int = 3,
    ) -> None:
        super().__init__()
        self.sh_degree = int(sh_degree)
        self.means = nn.Parameter(means.float())
        self.quats = nn.Parameter(quats.float())
        self.scales = nn.Parameter(scales_log.float())
        self.opacities = nn.Parameter(opacities_logit.float())
        self.sh0 = nn.Parameter(sh0.float())
        self.shN = nn.Parameter(shN.float())

    @property
    def num_gaussians(self) -> int:
        return int(self.means.shape[0])

    @property
    def device(self) -> torch.device:
        return self.means.device

    def activated_scales(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.scales, min=-12.0, max=4.0))

    def activated_opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.opacities)

    def activated_quats(self) -> torch.Tensor:
        return self.quats / torch.clamp(torch.linalg.norm(self.quats, dim=-1, keepdim=True), min=1e-8)

    def colors_sh(self, active_sh_degree: int | None = None) -> torch.Tensor:
        """Return ``[N, K, 3]`` SH tensor truncated to *active_sh_degree*."""
        if active_sh_degree is None or active_sh_degree >= self.sh_degree:
            return torch.cat([self.sh0, self.shN], dim=1)
        deg = max(0, int(active_sh_degree))
        k_rest = (deg + 1) ** 2 - 1
        if k_rest == 0:
            return self.sh0
        return torch.cat([self.sh0, self.shN[:, :k_rest, :]], dim=1)

    def to_param_dict(self) -> dict[str, nn.Parameter]:
        """Return parameter dict matching ``gsplat.strategy.DefaultStrategy`` keys."""
        return {
            "means": self.means,
            "quats": self.quats,
            "scales": self.scales,
            "opacities": self.opacities,
            "sh0": self.sh0,
            "shN": self.shN,
        }

    def sync_from_param_dict(self, params: dict[str, nn.Parameter]) -> None:
        """Sync module parameters after ``DefaultStrategy`` densify/prune replacements."""
        self.means = params["means"]
        self.quats = params["quats"]
        self.scales = params["scales"]
        self.opacities = params["opacities"]
        self.sh0 = params["sh0"]
        self.shN = params["shN"]

    def append_gaussians(
        self,
        new_means: torch.Tensor,
        new_rgb: torch.Tensor,
        new_scales_lin: torch.Tensor,
        *,
        init_opacity: float = 0.5,
    ) -> int:
        """Append new Gaussians (initializing identity quats & zero higher-order SH).

        Note: intended for Stage 1 temporal seeding before creating a global optimizer
        (or caller should rebuild/update optimizer state afterward).
        """
        n_new = int(new_means.shape[0])
        if n_new == 0:
            return 0
        dev = self.device
        nm = new_means.to(device=dev, dtype=torch.float32)
        nr = new_rgb.to(device=dev, dtype=torch.float32)
        ns = torch.log(torch.clamp(new_scales_lin.to(device=dev, dtype=torch.float32), min=1e-4, max=2.0))
        if ns.ndim == 1:
            ns = ns.unsqueeze(-1).expand(-1, 3)

        nq = torch.zeros((n_new, 4), device=dev, dtype=torch.float32)
        nq[:, 0] = 1.0
        no = torch.full((n_new,), _logit(init_opacity), device=dev, dtype=torch.float32)
        nsh0 = rgb_to_sh0(nr)
        k_rest = (self.sh_degree + 1) ** 2 - 1
        nshN = torch.zeros((n_new, k_rest, 3), device=dev, dtype=torch.float32)

        with torch.no_grad():
            self.means = nn.Parameter(torch.cat([self.means.detach(), nm], dim=0))
            self.quats = nn.Parameter(torch.cat([self.quats.detach(), nq], dim=0))
            self.scales = nn.Parameter(torch.cat([self.scales.detach(), ns], dim=0))
            self.opacities = nn.Parameter(torch.cat([self.opacities.detach(), no], dim=0))
            self.sh0 = nn.Parameter(torch.cat([self.sh0.detach(), nsh0], dim=0))
            self.shN = nn.Parameter(torch.cat([self.shN.detach(), nshN], dim=0))
        return n_new


def _to_tensor(arr: torch.Tensor | np.ndarray, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.to(device=device, dtype=dtype)
    return torch.from_numpy(np.asarray(arr)).to(device=device, dtype=dtype)


def unproject_frame_to_world(
    rgb: torch.Tensor | np.ndarray,         # [H, W, 3] float [0, 1] or uint8
    depth_m: torch.Tensor | np.ndarray,     # [H, W] float32 metric depth
    viewmat: torch.Tensor | np.ndarray,     # [1, 4, 4] or [4, 4] w2c
    K: torch.Tensor | np.ndarray,           # [1, 3, 3] or [3, 3]
    radial: torch.Tensor | np.ndarray | None,
    mask: torch.Tensor | np.ndarray,        # [H, W] bool
    *,
    stride: int = 8,
    min_depth_m: float = 0.3,
    max_depth_m: float = 60.0,
    device: str | torch.device = "cuda:0",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Subsample valid pixels on a ``stride x stride`` grid and unproject to world Gaussians.

    Returns ``(xyz_w [M, 3], rgb_01 [M, 3], scales_lin [M, 3])``.
    """
    dev = torch.device(device)
    rgb_t = _to_tensor(rgb, dev, torch.float32)
    if rgb_t.max().item() > 1.5:
        rgb_t = rgb_t / 255.0
    rgb_t = rgb_t.clamp(0.0, 1.0)

    d_t = _to_tensor(depth_m, dev, torch.float32)
    m_t = _to_tensor(mask, dev, torch.bool)
    vm = _to_tensor(viewmat, dev, torch.float32)
    if vm.ndim == 3:
        vm = vm[0]
    K_t = _to_tensor(K, dev, torch.float32)
    if K_t.ndim == 3:
        K_t = K_t[0]

    f = float(K_t[0, 0].item())
    cx = float(K_t[0, 2].item())
    cy = float(K_t[1, 2].item())
    if radial is not None:
        rad_t = _to_tensor(radial, dev, torch.float32).reshape(-1)
        k1 = float(rad_t[0].item()) if len(rad_t) >= 1 else 0.0
        k2 = float(rad_t[1].item()) if len(rad_t) >= 2 else 0.0
    else:
        k1 = k2 = 0.0

    h, w = d_t.shape[:2]
    step = max(1, int(stride))
    grid_mask = torch.zeros((h, w), dtype=torch.bool, device=dev)
    grid_mask[::step, ::step] = True

    valid = m_t & grid_mask & torch.isfinite(d_t) & (d_t >= min_depth_m) & (d_t <= max_depth_m)
    ys, xs = torch.nonzero(valid, as_tuple=True)
    if len(xs) == 0:
        empty3 = torch.zeros((0, 3), dtype=torch.float32, device=dev)
        return empty3, empty3, empty3

    uv = torch.stack([xs.float(), ys.float()], dim=-1)
    d_sel = d_t[ys, xs]
    rgb_sel = rgb_t[ys, xs]

    with torch.no_grad():
        rays_c = unproject_kb(uv.double(), f, cx, cy, k1, k2).float()
        pts_c = rays_c * d_sel.unsqueeze(-1)
        R_cw = vm[:3, :3]
        t_cw = vm[:3, 3]
        pts_w = (pts_c - t_cw.unsqueeze(0)) @ R_cw  # R_cw^T @ (X_c - t_cw)
        s_iso = torch.clamp(d_sel * (step / max(f, 1.0)) * 0.35, min=2e-3, max=0.20)
        scales_lin = s_iso.unsqueeze(-1).expand(-1, 3).contiguous()

    return pts_w.contiguous(), rgb_sel.contiguous(), scales_lin


def _deterministic_subsample(
    xyz: torch.Tensor,
    rgb: torch.Tensor,
    scales: torch.Tensor,
    max_points: int,
    *,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(xyz) <= max_points:
        return xyz, rgb, scales
    gen = torch.Generator(device=xyz.device).manual_seed(seed)
    idx = torch.randperm(len(xyz), generator=gen, device=xyz.device)[:max_points]
    return xyz[idx], rgb[idx], scales[idx]


def _knn_isotropic_scales(
    xyz_np: np.ndarray,
    *,
    min_scale_m: float = 0.005,
    max_scale_m: float = 1.5,
) -> np.ndarray:
    """Compute per-point initial isotropic scale as 0.5 * mean(3 nearest neighbors)."""
    from scipy.spatial import cKDTree

    n = len(xyz_np)
    if n <= 1:
        return np.full((n, 3), min(max(0.05, min_scale_m), max_scale_m), dtype=np.float32)
    k_q = min(4, n)
    tree = cKDTree(xyz_np)
    dists, _ = tree.query(xyz_np, k=k_q, workers=-1)
    # Exclude self distance at column 0.
    nn_dists = dists[:, 1:]
    mean_d = np.mean(nn_dists, axis=1)
    s = np.clip(mean_d * 0.5, float(min_scale_m), float(max_scale_m)).astype(np.float32)
    return np.repeat(s[:, None], 3, axis=1)


def _fibonacci_sphere(n: int) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def init_gaussians_from_landmarks(
    sparse_xyz: np.ndarray | torch.Tensor,
    sparse_rgb: np.ndarray | torch.Tensor | None = None,
    *,
    sh_degree: int = 3,
    init_opacity: float = 0.1,
    max_init_gaussians: int = 100_000,
    min_scale_m: float = 0.005,
    max_scale_m: float = 1.5,
    sky_shell_points: int = 2_000,
    scene_scale_m: float | None = None,
    sky_rgb: tuple[float, float, float] = (0.55, 0.70, 0.90),
    device: str | torch.device = "cuda:0",
    seed: int = 0,
) -> GaussianModel:
    """Initialize a ``GaussianModel`` cleanly from multi-view colored landmarks + 3-NN scales.

    Avoids noisy monocular-depth floaters at step 0 (mirrors ``splatfacto`` SfM initialization)
    while optionally adding a sparse far-field Fibonacci sky shell to absorb infinite sky.
    """
    dev = torch.device(device)
    xyz_np = (
        sparse_xyz.detach().cpu().numpy().astype(np.float32)
        if isinstance(sparse_xyz, torch.Tensor)
        else np.asarray(sparse_xyz, dtype=np.float32)
    )
    if xyz_np.ndim != 2 or xyz_np.shape[1] != 3 or len(xyz_np) == 0:
        raise ValueError("init_gaussians_from_landmarks requires non-empty [M, 3] sparse_xyz.")

    fin = np.isfinite(xyz_np).all(axis=1)
    xyz_np = xyz_np[fin]

    rgb_np: np.ndarray
    if sparse_rgb is not None:
        raw_rgb = (
            sparse_rgb.detach().cpu().numpy().astype(np.float32)
            if isinstance(sparse_rgb, torch.Tensor)
            else np.asarray(sparse_rgb, dtype=np.float32)
        )
        if raw_rgb.shape == (len(fin), 3):
            rgb_np = np.clip(raw_rgb[fin], 0.0, 1.0)
        else:
            rgb_np = np.full((len(xyz_np), 3), 0.5, dtype=np.float32)
    else:
        rgb_np = np.full((len(xyz_np), 3), 0.5, dtype=np.float32)

    if len(xyz_np) == 0:
        raise ValueError("No finite landmarks remain after filtering.")

    if len(xyz_np) > int(max_init_gaussians):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(xyz_np), size=int(max_init_gaussians), replace=False)
        xyz_np = xyz_np[idx]
        rgb_np = rgb_np[idx]

    t_init0 = time.perf_counter()
    scales_np = _knn_isotropic_scales(xyz_np, min_scale_m=min_scale_m, max_scale_m=max_scale_m)
    if len(xyz_np) >= 10_000:
        med_s = float(np.median(scales_np[:, 0]))
        print(
            f"[init] 3-NN scales for {len(xyz_np):,} landmarks in "
            f"{time.perf_counter() - t_init0:.2f}s (median_scale={med_s:.4f} m)",
            flush=True,
        )

    if int(sky_shell_points) > 0:
        med = np.median(xyz_np, axis=0)
        if scene_scale_m is not None and float(scene_scale_m) > 0.0:
            r_scene = float(scene_scale_m)
        else:
            r_scene = max(10.0, float(np.percentile(np.linalg.norm(xyz_np - med, axis=1), 90)))
        sky_xyz = med[None, :] + _fibonacci_sphere(int(sky_shell_points)) * (3.0 * r_scene)
        sky_s = float(np.clip(0.15 * r_scene, 0.5, 10.0))
        sky_scales = np.full((len(sky_xyz), 3), sky_s, dtype=np.float32)
        sky_colors = np.broadcast_to(np.asarray(sky_rgb, dtype=np.float32), (len(sky_xyz), 3)).copy()
        xyz_np = np.concatenate([xyz_np, sky_xyz], axis=0)
        rgb_np = np.concatenate([rgb_np, sky_colors], axis=0)
        scales_np = np.concatenate([scales_np, sky_scales], axis=0)

    n = len(xyz_np)
    xyz_t = torch.from_numpy(xyz_np).to(device=dev, dtype=torch.float32)
    rgb_t = torch.from_numpy(rgb_np).to(device=dev, dtype=torch.float32)
    scales_log = torch.log(torch.clamp(torch.from_numpy(scales_np).to(device=dev, dtype=torch.float32), min=1e-4, max=20.0))
    quats = torch.zeros((n, 4), device=dev, dtype=torch.float32)
    quats[:, 0] = 1.0
    opacities_logit = torch.full((n,), _logit(init_opacity), device=dev, dtype=torch.float32)
    sh0 = rgb_to_sh0(rgb_t)
    k_rest = (int(sh_degree) + 1) ** 2 - 1
    shN = torch.zeros((n, k_rest, 3), device=dev, dtype=torch.float32)
    return GaussianModel(xyz_t, quats, scales_log, opacities_logit, sh0, shN, sh_degree=sh_degree)


def init_gaussians_hybrid(
    sparse_xyz: np.ndarray | torch.Tensor | None,
    frame_samples: list[dict],
    *,
    sparse_rgb: np.ndarray | torch.Tensor | None = None,
    sh_degree: int = 3,
    init_opacity: float = 0.5,
    max_init_gaussians: int = 60_000,
    landmark_scale_m: float = 0.05,
    stride: int = 8,
    min_depth_m: float = 0.3,
    max_depth_m: float = 60.0,
    device: str | torch.device = "cuda:0",
) -> GaussianModel:
    """Build initial ``GaussianModel`` from M3 sparse landmarks + unprojected depth frames.

    Each entry in *frame_samples* is a dict with keys:
    ``rgb``, ``depth_m``, ``viewmat``, ``K``, ``radial`` (optional), ``mask``.
    """
    dev = torch.device(device)
    xyz_parts: list[torch.Tensor] = []
    rgb_parts: list[torch.Tensor] = []
    scale_parts: list[torch.Tensor] = []

    if sparse_xyz is not None:
        lm = _to_tensor(sparse_xyz, dev, torch.float32)
        if lm.ndim == 2 and lm.shape[1] == 3 and len(lm) > 0:
            fin = torch.isfinite(lm).all(dim=1)
            lm = lm[fin]
            if len(lm) > 0:
                xyz_parts.append(lm)
                if sparse_rgb is not None:
                    sr = _to_tensor(sparse_rgb, dev, torch.float32)
                    if sr.shape == (len(fin), 3):
                        rgb_parts.append(sr[fin].clamp(0.0, 1.0))
                    else:
                        rgb_parts.append(torch.full((len(lm), 3), 0.5, device=dev, dtype=torch.float32))
                else:
                    rgb_parts.append(torch.full((len(lm), 3), 0.5, device=dev, dtype=torch.float32))
                scale_parts.append(torch.full((len(lm), 3), float(landmark_scale_m), device=dev, dtype=torch.float32))

    for sample in frame_samples:
        px, pr, ps = unproject_frame_to_world(
            sample["rgb"],
            sample["depth_m"],
            sample["viewmat"],
            sample["K"],
            sample.get("radial"),
            sample["mask"],
            stride=sample.get("stride", stride),
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            device=dev,
        )
        if len(px) > 0:
            xyz_parts.append(px)
            rgb_parts.append(pr)
            scale_parts.append(ps)

    if not xyz_parts:
        raise ValueError("Cannot initialize GaussianModel: zero valid landmarks or depth points.")

    xyz = torch.cat(xyz_parts, dim=0)
    rgb = torch.cat(rgb_parts, dim=0)
    scales_lin = torch.cat(scale_parts, dim=0)
    xyz, rgb, scales_lin = _deterministic_subsample(xyz, rgb, scales_lin, max_init_gaussians, seed=0)

    n = len(xyz)
    quats = torch.zeros((n, 4), device=dev, dtype=torch.float32)
    quats[:, 0] = 1.0
    scales_log = torch.log(torch.clamp(scales_lin, min=1e-4, max=2.0))
    opacities_logit = torch.full((n,), _logit(init_opacity), device=dev, dtype=torch.float32)
    sh0 = rgb_to_sh0(rgb)
    k_rest = (int(sh_degree) + 1) ** 2 - 1
    shN = torch.zeros((n, k_rest, 3), device=dev, dtype=torch.float32)

    return GaussianModel(xyz, quats, scales_log, opacities_logit, sh0, shN, sh_degree=sh_degree)
