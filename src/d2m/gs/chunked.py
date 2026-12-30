"""Chunked spatial 3DGS trainer with loop-safe neighbor_dedup / Voronoi merge (M10.5 + M2.3)."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from d2m.blindspots.visdom import apply_visdom_mask_to_model, prune_by_render_weight
from d2m.gs.init_points import GaussianModel
from d2m.gs.pose_refine import build_refined_lens_w2c, merge_chunk_pose_states
from d2m.gs.rasterizer import psnr_metric, render_fisheye
from d2m.gs.single_lens_crops import CROP_LENS_IDS
from d2m.gs.skybox import DirectionalSkybox
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig, TrainResult
from d2m.vram import release_cuda_cache

MergeMode = Literal["voronoi_global", "neighbor_dedup"]


@dataclass
class TrajectoryChunk:
    """One arc-length chunk of a flight trajectory with symmetric context overlap."""

    chunk_id: int
    core_kf_positions: list[int]
    all_kf_positions: list[int]
    core_centers_w: np.ndarray  # [K, 3] float32
    chunk_center_w: np.ndarray  # [3] float32
    radius_m: float
    arc_length_m: float


@dataclass
class ChunkedTrainResult:
    """Combined output and per-chunk telemetry from ``ChunkedSingleLensTrainer``."""

    train_result: TrainResult
    num_chunks: int
    chunks: list[dict[str, Any]] = field(default_factory=list)
    merge_stats: dict[str, Any] = field(default_factory=dict)


def _camera_centers_for_positions(cameras: Any, kf_positions: list[int]) -> np.ndarray:
    if not kf_positions:
        return np.zeros((0, 3), dtype=np.float32)
    w2c = cameras.w2c_bot[kf_positions]
    return (-np.einsum("nji,nj->ni", w2c[:, :3, :3], w2c[:, :3, 3])).astype(np.float32)


def partition_trajectory_chunks(
    cameras: Any,
    kf_positions: list[int],
    *,
    chunk_length_m: float = 22.0,
    overlap_kfs: int = 4,
    min_core_kfs: int = 8,
) -> list[TrajectoryChunk]:
    """Split ordered *kf_positions* into arc-length chunks with symmetric overlap context."""
    ordered = list(kf_positions)
    n = len(ordered)
    if n == 0:
        raise ValueError("Cannot partition empty kf_positions list.")

    centers = _camera_centers_for_positions(cameras, ordered)
    if n == 1:
        return [
            TrajectoryChunk(
                chunk_id=0,
                core_kf_positions=ordered,
                all_kf_positions=ordered,
                core_centers_w=centers,
                chunk_center_w=centers[0].copy(),
                radius_m=3.0,
                arc_length_m=0.0,
            )
        ]

    seg_lens = np.linalg.norm(np.diff(centers, axis=0), axis=1).astype(np.float64)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_len[-1])
    target_len = max(1.0, float(chunk_length_m))
    min_kfs = max(1, min(int(min_core_kfs), n))

    ranges: list[tuple[int, int]] = []
    if total_len <= target_len * 1.15 or n < min_kfs * 2:
        ranges.append((0, n))
    else:
        start = 0
        while start < n:
            end = start + 1
            while end < n and (cum_len[end] - cum_len[start]) < target_len:
                end += 1
            if (end - start) < min_kfs and start + min_kfs <= n:
                end = start + min_kfs
            rem = n - end
            if 0 < rem < min_kfs:
                end = n
            ranges.append((start, end))
            start = end

    ov = max(0, int(overlap_kfs))
    chunks: list[TrajectoryChunk] = []
    for cid, (s, e) in enumerate(ranges):
        core_kfs = ordered[s:e]
        all_s = max(0, s - ov)
        all_e = min(n, e + ov)
        all_kfs = ordered[all_s:all_e]
        core_c = centers[s:e]
        all_c = centers[all_s:all_e]
        center_w = core_c.mean(axis=0).astype(np.float32)
        radius_m = max(float(np.linalg.norm(all_c - center_w[None, :], axis=1).max()), 3.0)
        arc_m = float(cum_len[e - 1] - cum_len[s]) if e - 1 > s else 0.0
        chunks.append(
            TrajectoryChunk(
                chunk_id=cid,
                core_kf_positions=core_kfs,
                all_kf_positions=all_kfs,
                core_centers_w=core_c,
                chunk_center_w=center_w,
                radius_m=round(radius_m, 3),
                arc_length_m=round(arc_m, 3),
            )
        )
    return chunks


def _voxel_dedup_non_adjacent(
    means: torch.Tensor,
    owners: torch.Tensor,
    scores: torch.Tensor,
    *,
    voxel_size_m: float,
) -> torch.Tensor:
    """Deduplicate Gaussians sharing a coarse voxel strictly across non-adjacent chunks.

    Points from the same chunk or temporally adjacent chunks (``|a - b| <= 1``) are never
    suppressed by each other; only distant revisited passes (``|a - b| >= 2``) keep the
    highest-scoring Gaussian per voxel.
    """
    n = int(means.shape[0])
    if n == 0 or voxel_size_m <= 0.0:
        return torch.ones((n,), dtype=torch.bool)

    pts_np = means.numpy()
    owners_np = owners.numpy()
    scores_np = scores.numpy()

    vox = np.floor(pts_np / float(voxel_size_m)).astype(np.int64)
    # Shift into positive range and pack (vx, vy, vz) -> deterministic tuple key hash via void bytes.
    vmin = vox.min(axis=0)
    vox_s = (vox - vmin).astype(np.int32)
    keys = np.ascontiguousarray(vox_s).view(np.dtype((np.void, vox_s.dtype.itemsize * 3))).ravel()

    # Sort descending by score so highest-scoring candidate per voxel arrives first.
    order = np.argsort(-scores_np, kind="mergesort")
    keep_np = np.ones((n,), dtype=bool)
    first_owner: dict[bytes, int] = {}

    # Track only voxels that have appeared to deduplicate |owner - prev_owner| >= 2.
    # For speed in pure Python/NumPy on large clouds, filter to unique repeated keys first.
    sorted_keys = keys[order]
    sorted_owners = owners_np[order]

    # Group identical keys via lexicographic sort on (key, -score).
    k_order = np.argsort(sorted_keys, kind="mergesort")
    g_keys = sorted_keys[k_order]
    g_owners = sorted_owners[k_order]
    g_orig = order[k_order]

    # Fast check: identify boundaries where consecutive keys differ.
    n_g = len(g_keys)
    i = 0
    while i < n_g:
        j = i + 1
        while j < n_g and g_keys[j] == g_keys[i]:
            j += 1
        if j - i > 1:
            # Keep the highest-score entry (i); drop later entries from non-adjacent chunks.
            kept_o = [int(g_owners[i])]
            for k in range(i + 1, j):
                ok = int(g_owners[k])
                conflict = any(abs(ok - po) >= 2 for po in kept_o)
                if conflict:
                    keep_np[g_orig[k]] = False
                else:
                    kept_o.append(ok)
        i = j

    del first_owner
    return torch.from_numpy(keep_np)


def merge_chunk_models(
    chunk_models: list[GaussianModel],
    chunks: list[TrajectoryChunk],
    *,
    max_total_gaussians: int = 2_200_000,
    sky_dedup_dist_m: float = 150.0,
    merge_mode: MergeMode = "neighbor_dedup",
    voxel_dedup_m: float = 0.08,
) -> tuple[GaussianModel, dict[str, Any]]:
    """Merge overlapping chunk models via ``neighbor_dedup`` (loop-safe) or ``voronoi_global``.

    * ``neighbor_dedup`` (default in M2.3): applies exact nearest-core Voronoi ownership
      strictly between **temporally adjacent** chunks (``|a - b| <= 1``) so looping/revisited
      flights cannot starve earlier chunks, then runs coarse voxel deduplication across
      distant non-adjacent overlaps (``|a - b| >= 2``). Identical to ``voronoi_global`` on
      2 non-revisiting chunks.
    * ``voronoi_global``: legacy M10.5 global nearest-core Voronoi ownership.
    """
    if len(chunk_models) != len(chunks) or not chunk_models:
        raise ValueError("chunk_models and chunks must be non-empty and equal length.")

    if merge_mode not in ("voronoi_global", "neighbor_dedup"):
        raise ValueError(f"Unknown merge_mode: {merge_mode!r}")

    if len(chunk_models) == 1:
        m0 = chunk_models[0]
        n0 = m0.num_gaussians
        stats = {
            "merge_mode": merge_mode,
            "total_input_gs": n0,
            "voronoi_kept_gs": n0,
            "sky_dedup_dropped_gs": 0,
            "voxel_dedup_dropped_gs": 0,
            "cap_trimmed_gs": 0,
            "final_merged_gs": n0,
            "per_chunk_input": [n0],
            "per_chunk_kept": [n0],
            "per_chunk_kept_frac": [1.0],
        }
        return m0, stats

    # Build per-chunk center tensors for fast neighbor lookup and full array for sky check.
    centers_by_cid: dict[int, torch.Tensor] = {
        int(ch.chunk_id): torch.from_numpy(np.asarray(ch.core_centers_w, dtype=np.float32))
        for ch in chunks
    }
    all_centers_list = [np.asarray(ch.core_centers_w, dtype=np.float32) for ch in chunks]
    all_owners_list = [
        np.full((len(ch.core_centers_w),), int(ch.chunk_id), dtype=np.int32) for ch in chunks
    ]
    all_centers = torch.from_numpy(np.concatenate(all_centers_list, axis=0))
    all_owners = torch.from_numpy(np.concatenate(all_owners_list, axis=0))
    sky_thresh = float(sky_dedup_dist_m)
    chunk_ids = [int(ch.chunk_id) for ch in chunks]

    means_parts: list[torch.Tensor] = []
    quats_parts: list[torch.Tensor] = []
    scales_parts: list[torch.Tensor] = []
    opas_parts: list[torch.Tensor] = []
    sh0_parts: list[torch.Tensor] = []
    shN_parts: list[torch.Tensor] = []
    owner_parts: list[torch.Tensor] = []

    total_in = 0
    sky_dropped = 0
    per_chunk_input: list[int] = []
    per_chunk_kept: list[int] = []
    sh_degree = chunk_models[0].sh_degree

    for model, chunk in zip(chunk_models, chunks):
        m_cpu = model.means.detach().cpu().float()
        n_m = int(m_cpu.shape[0])
        total_in += n_m
        per_chunk_input.append(n_m)
        if n_m == 0:
            per_chunk_kept.append(0)
            continue

        cid = int(chunk.chunk_id)
        if merge_mode == "neighbor_dedup":
            nbr_ids = [c for c in (cid - 1, cid, cid + 1) if c in centers_by_cid]
            nbr_centers = torch.cat([centers_by_cid[c] for c in nbr_ids], dim=0)
            nbr_owners = torch.cat(
                [torch.full((centers_by_cid[c].shape[0],), c, dtype=torch.int32) for c in nbr_ids],
                dim=0,
            )
        else:
            nbr_centers = all_centers
            nbr_owners = all_owners

        keep_mask = torch.zeros((n_m,), dtype=torch.bool)
        batch_sz = 131_072
        for s in range(0, n_m, batch_sz):
            e = min(n_m, s + batch_sz)
            pts = m_cpu[s:e]
            dists_nbr = torch.cdist(pts, nbr_centers)
            min_d_nbr, min_idx_nbr = dists_nbr.min(dim=1)
            owner = nbr_owners[min_idx_nbr]

            if merge_mode == "neighbor_dedup" and len(chunks) > 2:
                # For sky shell test use global nearest core distance so sky stays chunk-0 only.
                min_d_all = torch.cdist(pts, all_centers).min(dim=1).values
            else:
                min_d_all = min_d_nbr

            is_sky = min_d_all > sky_thresh
            if cid == 0:
                keep_b = is_sky | (owner == cid)
            else:
                keep_b = (~is_sky) & (owner == cid)
                sky_dropped += int(is_sky.sum().item())
            keep_mask[s:e] = keep_b

        kept_n = int(keep_mask.sum().item())
        per_chunk_kept.append(kept_n)
        if kept_n > 0:
            means_parts.append(m_cpu[keep_mask])
            quats_parts.append(model.quats.detach().cpu().float()[keep_mask])
            scales_parts.append(model.scales.detach().cpu().float()[keep_mask])
            opas_parts.append(model.opacities.detach().cpu().float()[keep_mask])
            sh0_parts.append(model.sh0.detach().cpu().float()[keep_mask])
            shN_parts.append(model.shN.detach().cpu().float()[keep_mask])
            owner_parts.append(torch.full((kept_n,), cid, dtype=torch.int32))

    if not means_parts:
        raise RuntimeError("Chunk merge produced zero Gaussians.")

    means = torch.cat(means_parts, dim=0)
    quats = torch.cat(quats_parts, dim=0)
    scales = torch.cat(scales_parts, dim=0)
    opas = torch.cat(opas_parts, dim=0)
    sh0 = torch.cat(sh0_parts, dim=0)
    shN = torch.cat(shN_parts, dim=0)
    owners_cat = torch.cat(owner_parts, dim=0)
    voronoi_kept = int(means.shape[0])

    voxel_dropped = 0
    if merge_mode == "neighbor_dedup" and len(chunk_ids) > 2 and voxel_dedup_m > 0.0:
        opa_lin = torch.sigmoid(opas)
        sc_mean = torch.exp(torch.clamp(scales, min=-12.0, max=4.0)).mean(dim=-1).clamp(min=1e-4, max=2.0)
        score = opa_lin * sc_mean
        v_keep = _voxel_dedup_non_adjacent(means, owners_cat, score, voxel_size_m=voxel_dedup_m)
        voxel_dropped = voronoi_kept - int(v_keep.sum().item())
        if voxel_dropped > 0:
            means = means[v_keep]
            quats = quats[v_keep]
            scales = scales[v_keep]
            opas = opas[v_keep]
            sh0 = sh0[v_keep]
            shN = shN[v_keep]
            owners_cat = owners_cat[v_keep]
            # Refresh per-chunk kept counts after voxel dedup.
            per_chunk_kept = [int((owners_cat == cid).sum().item()) for cid in chunk_ids]

    cap_trimmed = 0
    cap = int(max_total_gaussians)
    if cap > 0 and int(means.shape[0]) > cap:
        opa_lin = torch.sigmoid(opas)
        sc_mean = torch.exp(torch.clamp(scales, min=-12.0, max=4.0)).mean(dim=-1).clamp(min=1e-4, max=2.0)
        score = opa_lin * sc_mean
        topk_idx = torch.topk(score, k=cap, largest=True, sorted=False).indices
        cap_trimmed = int(means.shape[0]) - cap
        means = means[topk_idx]
        quats = quats[topk_idx]
        scales = scales[topk_idx]
        opas = opas[topk_idx]
        sh0 = sh0[topk_idx]
        shN = shN[topk_idx]
        owners_cat = owners_cat[topk_idx]
        per_chunk_kept = [int((owners_cat == cid).sum().item()) for cid in chunk_ids]

    per_chunk_frac = [
        round(float(k) / float(inp), 4) if inp > 0 else 1.0
        for k, inp in zip(per_chunk_kept, per_chunk_input)
    ]
    for cid, frac in zip(chunk_ids, per_chunk_frac):
        if frac < 0.30:
            print(
                f"[WARN] Chunk {cid} kept only {frac * 100.0:.1f}% of its Gaussians after {merge_mode} merge!",
                flush=True,
            )

    merged = GaussianModel(
        means=means.contiguous(),
        quats=quats.contiguous(),
        scales_log=scales.contiguous(),
        opacities_logit=opas.contiguous(),
        sh0=sh0.contiguous(),
        shN=shN.contiguous(),
        sh_degree=sh_degree,
    )
    stats = {
        "merge_mode": merge_mode,
        "voxel_dedup_m": float(voxel_dedup_m),
        "total_input_gs": total_in,
        "voronoi_kept_gs": voronoi_kept,
        "sky_dedup_dropped_gs": sky_dropped,
        "voxel_dedup_dropped_gs": voxel_dropped,
        "cap_trimmed_gs": cap_trimmed,
        "final_merged_gs": merged.num_gaussians,
        "per_chunk_input": per_chunk_input,
        "per_chunk_kept": per_chunk_kept,
        "per_chunk_kept_frac": per_chunk_frac,
    }
    return merged, stats


def _merge_exposure_states(states: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """Average overlapping per-``(kf, physical_lens)`` exposure states across chunks."""
    valid = [s for s in states if s is not None]
    if not valid:
        return None
    all_keys = sorted({k for s in valid for k in s["key_to_idx"]})
    if not all_keys:
        return None
    key_to_idx = {k: i for i, k in enumerate(all_keys)}
    sum_a = torch.zeros((len(all_keys), 3, 3), dtype=torch.float32)
    sum_b = torch.zeros((len(all_keys), 3), dtype=torch.float32)
    counts = torch.zeros((len(all_keys),), dtype=torch.float32)
    for s in valid:
        ea = s["exp_a"].detach().cpu().float()
        eb = s["exp_b"].detach().cpu().float()
        for k, src_i in s["key_to_idx"].items():
            dst_i = key_to_idx[k]
            sum_a[dst_i] += ea[src_i]
            sum_b[dst_i] += eb[src_i]
            counts[dst_i] += 1.0
    counts_a = counts.view(-1, 1, 1).clamp(min=1.0)
    counts_b = counts.view(-1, 1).clamp(min=1.0)
    return {
        "key_to_idx": key_to_idx,
        "exp_a": (sum_a / counts_a).contiguous(),
        "exp_b": (sum_b / counts_b).contiguous(),
        "is_single_lens_10": bool(valid[0].get("is_single_lens_10", True)),
        "camera_model": str(valid[0].get("camera_model", "pinhole")),
    }


def _merge_skybox_states(states: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """Average per-chunk ``DirectionalSkybox`` face probabilities back into logit space."""
    valid = [s for s in states if s is not None]
    if not valid:
        return None
    res = int(valid[0]["res"])
    probs_sum = torch.zeros_like(valid[0]["logits"].detach().cpu().float())
    for s in valid:
        probs_sum += torch.sigmoid(s["logits"].detach().cpu().float())
    probs_avg = (probs_sum / float(len(valid))).clamp(1e-4, 1.0 - 1e-4)
    logits_avg = torch.log(probs_avg / (1.0 - probs_avg)).contiguous()
    return {"res": res, "logits": logits_avg}


def _merge_bilagrid_states(states: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """Average overlapping per-view ``BilateralGridAppearance`` grids across chunks."""
    valid = [s for s in valid_list(states)]
    if not valid:
        return None
    shape_raw = valid[0]["grid_shape"]
    shape = (int(shape_raw[0]), int(shape_raw[1]), int(shape_raw[2]))
    all_keys = sorted({k for s in valid for k in s.get("key_to_idx", {})})
    if not all_keys:
        return None
    key_to_idx = {k: i for i, k in enumerate(all_keys)}
    w_g, h_g, d_g = shape
    grids_sum = torch.zeros((len(all_keys), 12, d_g, h_g, w_g), dtype=torch.float32)
    counts = torch.zeros((len(all_keys),), dtype=torch.float32)
    for s in valid:
        g_cpu = s["grids"].detach().cpu().float()
        for k, src_i in s.get("key_to_idx", {}).items():
            dst_i = key_to_idx[k]
            grids_sum[dst_i] += g_cpu[src_i]
            counts[dst_i] += 1.0
    grids_avg = (grids_sum / counts.view(-1, 1, 1, 1, 1).clamp(min=1.0)).contiguous()
    return {
        "num_keys": len(all_keys),
        "grid_shape": shape,
        "grids": grids_avg,
        "key_to_idx": key_to_idx,
    }


def valid_list(items: list[dict[str, Any] | None]) -> list[dict[str, Any]]:
    return [x for x in items if x is not None]


def save_chunk_bundle(
    out_dir: Path,
    chunk: TrajectoryChunk,
    model_cpu: GaussianModel,
    *,
    exposure_state: dict[str, Any] | None = None,
    skybox_state: dict[str, Any] | None = None,
    bilagrid_state: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
) -> Path:
    """Persist one post-prune chunk model + appearance/skybox states to disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"chunk_{chunk.chunk_id:02d}.pt"
    payload = {
        "chunk_id": int(chunk.chunk_id),
        "sh_degree": int(model_cpu.sh_degree),
        "means": model_cpu.means.detach().cpu(),
        "quats": model_cpu.quats.detach().cpu(),
        "scales": model_cpu.scales.detach().cpu(),
        "opacities": model_cpu.opacities.detach().cpu(),
        "sh0": model_cpu.sh0.detach().cpu(),
        "shN": model_cpu.shN.detach().cpu(),
        "exposure_state": exposure_state,
        "skybox_state": skybox_state,
        "bilagrid_state": bilagrid_state,
        "report": report or {},
    }
    torch.save(payload, str(pt_path))
    return pt_path


def save_chunks_manifest(out_dir: Path, chunks: list[TrajectoryChunk]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = [
        {
            "chunk_id": int(ch.chunk_id),
            "core_kf_positions": [int(k) for k in ch.core_kf_positions],
            "all_kf_positions": [int(k) for k in ch.all_kf_positions],
            "core_centers_w": ch.core_centers_w.tolist(),
            "chunk_center_w": ch.chunk_center_w.tolist(),
            "radius_m": float(ch.radius_m),
            "arc_length_m": float(ch.arc_length_m),
            "bundle_file": f"chunk_{ch.chunk_id:02d}.pt",
        }
        for ch in chunks
    ]
    manifest_path = out_dir / "chunks_manifest.json"
    manifest_path.write_text(json.dumps({"num_chunks": len(entries), "chunks": entries}, indent=2), encoding="utf-8")
    return manifest_path


def load_chunk_bundles(
    chunks_dir: Path | str,
) -> tuple[
    list[GaussianModel],
    list[TrajectoryChunk],
    list[dict[str, Any] | None],
    list[dict[str, Any] | None],
    list[dict[str, Any] | None],
]:
    """Load saved chunk bundles and manifest for instant offline re-merging."""
    cdir = Path(chunks_dir).resolve()
    manifest = json.loads((cdir / "chunks_manifest.json").read_text(encoding="utf-8"))
    models: list[GaussianModel] = []
    chunks: list[TrajectoryChunk] = []
    exp_states: list[dict[str, Any] | None] = []
    sky_states: list[dict[str, Any] | None] = []
    bg_states: list[dict[str, Any] | None] = []

    for entry in manifest["chunks"]:
        ch = TrajectoryChunk(
            chunk_id=int(entry["chunk_id"]),
            core_kf_positions=[int(k) for k in entry["core_kf_positions"]],
            all_kf_positions=[int(k) for k in entry["all_kf_positions"]],
            core_centers_w=np.asarray(entry["core_centers_w"], dtype=np.float32),
            chunk_center_w=np.asarray(entry["chunk_center_w"], dtype=np.float32),
            radius_m=float(entry["radius_m"]),
            arc_length_m=float(entry["arc_length_m"]),
        )
        data = torch.load(str(cdir / entry["bundle_file"]), map_location="cpu", weights_only=False)
        model = GaussianModel(
            means=data["means"].float(),
            quats=data["quats"].float(),
            scales_log=data["scales"].float(),
            opacities_logit=data["opacities"].float(),
            sh0=data["sh0"].float(),
            shN=data["shN"].float(),
            sh_degree=int(data["sh_degree"]),
        )
        chunks.append(ch)
        models.append(model)
        exp_states.append(data.get("exposure_state"))
        sky_states.append(data.get("skybox_state"))
        bg_states.append(data.get("bilagrid_state"))
    return models, chunks, exp_states, sky_states, bg_states


def _probe_psnr(
    model: GaussianModel,
    dataset: Any,
    *,
    skybox_state: dict[str, Any] | None = None,
    active_sh_degree: int = 3,
    rasterize_mode: str = "antialiased",
    max_views: int = 20,
    device: torch.device,
) -> float | None:
    """Fast <= 20-view PSNR probe right after merge / after polish (< 2 s on GPU)."""
    views = list(getattr(dataset, "train_views", ()))
    if not views:
        return None
    step = max(1, len(views) // max(1, int(max_views)))
    chosen = views[::step][: max(1, int(max_views))]
    sb = DirectionalSkybox.from_state(skybox_state, device=device) if skybox_state is not None else None
    psnrs: list[float] = []
    with torch.no_grad():
        means = model.means.to(device)
        quats = model.activated_quats().to(device)
        scales = model.activated_scales().to(device)
        opas = model.activated_opacities().to(device)
        colors = model.colors_sh(active_sh_degree=min(active_sh_degree, model.sh_degree)).to(device)
        for kf_pos, vid in chosen:
            sample = dataset.get_view(kf_pos, vid, device=device, need_depth=False)
            h, w = int(sample.rgb.shape[0]), int(sample.rgb.shape[1])
            cam_model = str(getattr(sample, "camera_model", "pinhole"))
            pred, alpha, _d, _m = render_fisheye(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opas,
                colors=colors,
                viewmat=sample.viewmat,
                K=sample.K,
                width=w,
                height=h,
                sh_degree=min(active_sh_degree, model.sh_degree),
                radial_coeffs=sample.radial,
                camera_model=cam_model,
                render_mode="RGB",
                rasterize_mode=rasterize_mode,
            )
            if sb is not None:
                sky = sb.sample_view(sample.viewmat, sample.K, w, h, camera_model=cam_model, radial_coeffs=sample.radial)
                pred = pred + (1.0 - alpha).unsqueeze(-1) * sky
            psnrs.append(psnr_metric(pred.clamp(0.0, 1.0), sample.rgb.clamp(0.0, 1.0), mask=sample.mask))
    return round(float(np.mean(psnrs)), 3) if psnrs else None


class _ChunkDatasetView:
    """Lightweight chunk-scoped wrapper sharing the parent dataset's image cache with zero RAM copy."""

    def __init__(
        self,
        parent: Any,
        kf_positions: list[int],
        *,
        local_radius_m: float,
        chunk_center_w: np.ndarray,
    ) -> None:
        self.parent = parent
        self.cameras = parent.cameras
        self.depth_scale = float(getattr(parent, "depth_scale", 1.0))
        self.scene_scale_m = float(getattr(parent, "scene_scale_m", 10.0))
        self.camera_radius_m = max(float(local_radius_m), 1.0)
        self.width = int(parent.width)
        self.height = int(parent.height)
        self.camera_model = str(getattr(parent, "camera_model", "pinhole"))
        self.view_names = tuple(getattr(parent, "view_names", ()))
        self.K = getattr(parent, "K", None)
        self.mask_np = getattr(parent, "mask_np", None)
        if hasattr(parent, "_R_crops"):
            self._R_crops = parent._R_crops
        if hasattr(parent, "_cache"):
            self._cache = parent._cache

        n_views_per_kf = len(self.view_names) if self.view_names else 10
        self.train_kf_positions = list(kf_positions)
        self.train_views = [(int(p), int(cid)) for p in self.train_kf_positions for cid in range(n_views_per_kf)]
        self.eval_views = list(getattr(parent, "eval_views", []))
        self._refined_lens_w2c: dict[tuple[int, int], np.ndarray] = {}

        s_xyz = getattr(parent, "sparse_xyz", None)
        s_rgb = getattr(parent, "sparse_rgb", None)
        if s_xyz is not None and len(s_xyz) > 0:
            keep_r = max(40.0, float(local_radius_m) * 3.0)
            dists = np.linalg.norm(s_xyz - chunk_center_w[None, :], axis=1)
            mask = dists <= keep_r
            if int(mask.sum()) >= 500:
                self.sparse_xyz = s_xyz[mask]
                self.sparse_rgb = s_rgb[mask] if (s_rgb is not None and len(s_rgb) == len(s_xyz)) else s_rgb
            else:
                self.sparse_xyz = s_xyz
                self.sparse_rgb = s_rgb
        else:
            self.sparse_xyz = s_xyz
            self.sparse_rgb = s_rgb

    def set_pose_refinement(self, state: dict[str, Any] | None) -> None:
        """Apply this chunk's own refined poses without touching the shared parent dataset."""
        self._refined_lens_w2c = build_refined_lens_w2c(self.cameras, state) if state is not None else {}

    def get_view(self, kf_pos: int, view_id: int, device: str | torch.device = "cuda:0", **kwargs: Any) -> Any:
        if self._refined_lens_w2c:
            override = self._refined_lens_w2c.get((int(kf_pos), CROP_LENS_IDS[int(view_id)]))
            if override is not None:
                kwargs["lens_w2c_override"] = override
        return self.parent.get_view(kf_pos, view_id, device=device, **kwargs)


class ChunkedSingleLensTrainer:
    """Trains overlapping arc-length chunks in a locked global pose frame, merges & polishes."""

    def __init__(
        self,
        base_config: TrainConfig,
        *,
        chunk_length_m: float = 22.0,
        overlap_kfs: int = 4,
        chunk_max_gaussians: int = 1_100_000,
        chunk_iters: int = 7_500,
        max_total_gaussians: int = 2_200_000,
        post_polish_iters: int = 1_000,
        prune_render_weight: bool = True,
        prune_min_views: int = 2,
        prune_min_px: float = 0.2,
        prune_min_opacity: float = 0.015,
        prune_max_anisotropy: float = 40.0,
        sky_dedup_dist_m: float = 150.0,
        merge_mode: MergeMode = "neighbor_dedup",
        voxel_dedup_m: float = 0.08,
        allow_chunk_pose_refine: bool = False,
        auto_polish_iters: bool = True,
        save_chunks_dir: str | Path | None = None,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.base_config = base_config
        self.chunk_length_m = float(chunk_length_m)
        self.overlap_kfs = int(overlap_kfs)
        self.chunk_max_gaussians = int(chunk_max_gaussians)
        self.chunk_iters = int(chunk_iters)
        self.max_total_gaussians = int(max_total_gaussians)
        self.post_polish_iters = int(post_polish_iters)
        self.prune_render_weight = bool(prune_render_weight)
        self.prune_min_views = int(prune_min_views)
        self.prune_min_px = float(prune_min_px)
        self.prune_min_opacity = float(prune_min_opacity)
        self.prune_max_anisotropy = float(prune_max_anisotropy)
        self.sky_dedup_dist_m = float(sky_dedup_dist_m)
        self.merge_mode: MergeMode = merge_mode
        self.voxel_dedup_m = float(voxel_dedup_m)
        self.allow_chunk_pose_refine = bool(allow_chunk_pose_refine)
        self.auto_polish_iters = bool(auto_polish_iters)
        self.save_chunks_dir = Path(save_chunks_dir).resolve() if save_chunks_dir is not None else None
        self.device = torch.device(device)

    def _build_chunk_config(self, chunk_id: int) -> TrainConfig:
        c_cfg = copy.deepcopy(self.base_config)
        c_cfg.total_iters = self.chunk_iters
        c_cfg.stage1_iters = 0
        c_cfg.max_gaussians = self.chunk_max_gaussians
        if not self.allow_chunk_pose_refine:
            c_cfg.pose_refine_lr = 0.0
        if c_cfg.refine_stop_iter is None or c_cfg.refine_stop_iter >= self.chunk_iters:
            c_cfg.refine_stop_iter = int(0.70 * self.chunk_iters)
        c_cfg.seed = int(self.base_config.seed) + int(chunk_id) * 101
        return c_cfg

    def train(self, dataset: Any) -> ChunkedTrainResult:
        t0 = time.perf_counter()
        chunks = partition_trajectory_chunks(
            dataset.cameras,
            dataset.train_kf_positions,
            chunk_length_m=self.chunk_length_m,
            overlap_kfs=self.overlap_kfs,
        )
        print(
            f"[Ultra+ Chunked] Partitioned {len(dataset.train_kf_positions)} train kfs into "
            f"{len(chunks)} chunks (mode={self.merge_mode}, pose_lock={not self.allow_chunk_pose_refine}, "
            f"target={self.chunk_length_m:.1f} m, overlap={self.overlap_kfs} kfs, "
            f"res={dataset.width}x{dataset.height}, strategy={self.base_config.strategy})",
            flush=True,
        )
        if self.save_chunks_dir is not None:
            save_chunks_manifest(self.save_chunks_dir, chunks)

        chunk_models_cpu: list[GaussianModel] = []
        chunk_exp_states: list[dict[str, Any] | None] = []
        chunk_pose_states: list[dict[str, Any] | None] = []
        chunk_sky_states: list[dict[str, Any] | None] = []
        chunk_bg_states: list[dict[str, Any] | None] = []
        chunk_reports: list[dict[str, Any]] = []
        peak_vram_all = 0.0
        total_iters_all = 0
        initial_gs_sum = 0
        resets_total = 0
        loss_starts: list[float] = []
        loss_ends: list[float] = []
        psnr_ends: list[float] = []

        for chunk in chunks:
            c_ds = _ChunkDatasetView(
                dataset,
                chunk.all_kf_positions,
                local_radius_m=chunk.radius_m,
                chunk_center_w=chunk.chunk_center_w,
            )
            c_cfg = self._build_chunk_config(chunk.chunk_id)

            print(
                f"[Ultra+ Chunk {chunk.chunk_id + 1}/{len(chunks)}] "
                f"core={len(chunk.core_kf_positions)} kfs, all={len(chunk.all_kf_positions)} kfs, "
                f"arc={chunk.arc_length_m:.1f} m, r={chunk.radius_m:.1f} m, "
                f"init_pts={0 if c_ds.sparse_xyz is None else len(c_ds.sparse_xyz)}, "
                f"iters={c_cfg.total_iters}, cap={c_cfg.max_gaussians:,}, "
                f"pose_lr={c_cfg.pose_refine_lr}",
                flush=True,
            )
            c_trainer = TemporalFisheyeGSTrainer(c_cfg, device=self.device)
            c_res = c_trainer.train(c_ds)
            c_model = c_res.model
            if c_res.pose_state is not None:
                c_ds.set_pose_refinement(c_res.pose_state)
            c_time_s = float(c_res.train_time_s)
            c_peak_vram = float(c_res.peak_vram_mb)

            if self.prune_render_weight:
                keep_mask, _p_rep = prune_by_render_weight(
                    c_model,
                    c_ds,
                    min_views=self.prune_min_views,
                    min_px=self.prune_min_px,
                    min_opacity=self.prune_min_opacity,
                    max_anisotropy=self.prune_max_anisotropy,
                    rasterize_mode=c_cfg.rasterize_mode,
                    device=self.device,
                )
                c_model = apply_visdom_mask_to_model(c_model, keep_mask)

            c_model_cpu = GaussianModel(
                means=c_model.means.detach().cpu().clone(),
                quats=c_model.quats.detach().cpu().clone(),
                scales_log=c_model.scales.detach().cpu().clone(),
                opacities_logit=c_model.opacities.detach().cpu().clone(),
                sh0=c_model.sh0.detach().cpu().clone(),
                shN=c_model.shN.detach().cpu().clone(),
                sh_degree=c_model.sh_degree,
            )
            del c_model, c_trainer
            release_cuda_cache()

            rep = {
                "chunk_id": chunk.chunk_id,
                "core_kf_count": len(chunk.core_kf_positions),
                "all_kf_count": len(chunk.all_kf_positions),
                "kf_range": [int(chunk.core_kf_positions[0]), int(chunk.core_kf_positions[-1])],
                "arc_length_m": chunk.arc_length_m,
                "radius_m": chunk.radius_m,
                "final_gs": c_model_cpu.num_gaussians,
                "train_psnr_end": c_res.train_psnr_end,
                "train_time_s": round(c_time_s, 2),
                "peak_vram_mb": round(c_peak_vram, 2),
            }
            if self.save_chunks_dir is not None:
                save_chunk_bundle(
                    self.save_chunks_dir,
                    chunk,
                    c_model_cpu,
                    exposure_state=c_res.exposure_state,
                    skybox_state=c_res.skybox_state,
                    bilagrid_state=c_res.bilagrid_state,
                    report=rep,
                )

            chunk_models_cpu.append(c_model_cpu)
            chunk_exp_states.append(c_res.exposure_state)
            chunk_pose_states.append(c_res.pose_state)
            chunk_sky_states.append(c_res.skybox_state)
            chunk_bg_states.append(c_res.bilagrid_state)
            peak_vram_all = max(peak_vram_all, c_peak_vram)
            total_iters_all += int(c_res.total_iters)
            initial_gs_sum += int(c_res.initial_gaussians)
            resets_total += int(c_res.opacity_resets_fired)
            loss_starts.append(float(c_res.train_loss_start))
            loss_ends.append(float(c_res.train_loss_end))
            psnr_ends.append(float(c_res.train_psnr_end))
            chunk_reports.append(rep)
            print(
                f"[Ultra+ Chunk {chunk.chunk_id + 1}/{len(chunks)}] DONE: "
                f"GS={c_model_cpu.num_gaussians:,} | psnr={c_res.train_psnr_end:.2f} dB | "
                f"time={c_time_s:.1f}s | peak_vram={c_peak_vram:.1f} MB",
                flush=True,
            )

        merged_model, merge_stats = merge_chunk_models(
            chunk_models_cpu,
            chunks,
            max_total_gaussians=self.max_total_gaussians,
            sky_dedup_dist_m=self.sky_dedup_dist_m,
            merge_mode=self.merge_mode,
            voxel_dedup_m=self.voxel_dedup_m,
        )
        del chunk_models_cpu
        print(f"[Ultra+ Merge] {merge_stats}", flush=True)

        merged_exp = _merge_exposure_states(chunk_exp_states)
        merged_pose = merge_chunk_pose_states(chunk_pose_states, [c.core_kf_positions for c in chunks])
        if merged_pose is not None:
            dataset.set_pose_refinement(merged_pose)
        merged_sky = _merge_skybox_states(chunk_sky_states)
        merged_bg = _merge_bilagrid_states(chunk_bg_states)
        merged_model = merged_model.to(self.device)

        # M2.3: Pre-polish probe catches merge collapse immediately.
        pre_probe = _probe_psnr(
            merged_model,
            dataset,
            skybox_state=merged_sky,
            active_sh_degree=int(self.base_config.sh_degree),
            rasterize_mode=str(self.base_config.rasterize_mode),
            device=self.device,
        )
        merge_stats["merge_psnr_before_polish_db"] = pre_probe

        # M2.3: Run gentle opacity/anisotropy cleanup BEFORE polish so polish heals any gaps.
        if self.post_polish_iters > 0:
            with torch.no_grad():
                opa = merged_model.activated_opacities()
                sc = merged_model.activated_scales()
                aniso = sc.max(dim=-1).values / torch.clamp(sc.min(dim=-1).values, min=1e-6)
                keep2 = (opa >= self.prune_min_opacity) & (aniso <= self.prune_max_anisotropy)
                if int(keep2.sum().item()) > 100:
                    merged_model = apply_visdom_mask_to_model(merged_model, keep2)
            merge_stats["merged_before_polish"] = merged_model.num_gaussians

            eff_polish = int(self.post_polish_iters)
            if self.auto_polish_iters:
                n_views = len(getattr(dataset, "train_views", ()))
                eff_polish = max(eff_polish, min(8000, int(1.0 * n_views)))
            merge_stats["eff_polish_iters"] = eff_polish

            pol_cfg = copy.deepcopy(self.base_config)
            pol_cfg.total_iters = eff_polish
            pol_cfg.stage1_iters = 0
            pol_trainer = TemporalFisheyeGSTrainer(pol_cfg, device=self.device)
            pol_res = pol_trainer.polish_model(
                merged_model,
                dataset,
                iters=eff_polish,
                lambda_aniso=float(self.base_config.lambda_aniso),
                exposure_state=merged_exp,
                skybox_state=merged_sky,
                bilagrid_state=merged_bg,
                importance_sampling=bool(self.base_config.importance_sampling),
            )
            merged_model = pol_res.model
            peak_vram_all = max(peak_vram_all, float(pol_res.peak_vram_mb))
            total_iters_all += int(pol_res.total_iters)
            loss_ends.append(float(pol_res.train_loss_end))
            psnr_ends.append(float(pol_res.train_psnr_end))

            post_probe = _probe_psnr(
                merged_model,
                dataset,
                skybox_state=merged_sky,
                active_sh_degree=int(self.base_config.sh_degree),
                rasterize_mode=str(self.base_config.rasterize_mode),
                device=self.device,
            )
            merge_stats["merge_psnr_after_polish_db"] = post_probe
        else:
            merge_stats["merge_psnr_after_polish_db"] = pre_probe

        merge_stats["merged_after_polish"] = merged_model.num_gaussians
        elapsed_total = round(time.perf_counter() - t0, 3)

        train_res = TrainResult(
            model=merged_model,
            total_iters=total_iters_all,
            stage1_iters=0,
            stage2_iters=total_iters_all,
            initial_gaussians=initial_gs_sum,
            final_gaussians=merged_model.num_gaussians,
            temporal_seeded_gaussians=0,
            opacity_resets_fired=resets_total,
            train_loss_start=round(float(np.mean(loss_starts)), 6) if loss_starts else 0.0,
            train_loss_end=round(float(np.mean(loss_ends)), 6) if loss_ends else 0.0,
            train_psnr_end=round(float(np.mean(psnr_ends)), 3) if psnr_ends else 0.0,
            train_time_s=elapsed_total,
            peak_vram_mb=round(peak_vram_all, 2),
            exposure_state=merged_exp,
            pose_state=merged_pose,
            skybox_state=merged_sky,
            bilagrid_state=merged_bg,
            strategy=str(self.base_config.strategy),
        )
        return ChunkedTrainResult(
            train_result=train_res,
            num_chunks=len(chunks),
            chunks=chunk_reports,
            merge_stats=merge_stats,
        )
