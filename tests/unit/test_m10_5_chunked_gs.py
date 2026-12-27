"""Unit tests for Milestone M10.5.P1: sky-downweight sampler, Voronoi chunk merge & ChunkedSingleLensTrainer."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from d2m.cli.train_gs import build_parser
from d2m.foveated.renderer import FoveatedConfig
from d2m.gs.camera import FisheyeCameraSet
from d2m.gs.chunked import (
    ChunkedSingleLensTrainer,
    merge_chunk_models,
    partition_trajectory_chunks,
)
from d2m.gs.dataset import FisheyeFrameSample
from d2m.gs.init_points import GaussianModel
from d2m.gs.single_lens_crops import CROP_NAMES
from d2m.gs.trainer import TrainConfig, compute_view_sampling_weights


def _make_linear_cameras(n_kf: int = 30, step_m: float = 2.0) -> FisheyeCameraSet:
    w2c_top = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_kf, axis=0)
    w2c_bot = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_kf, axis=0)
    for i in range(n_kf):
        # Camera at x = i * step_m => t_w2c = -R @ c = [-i*step_m, 0, 0]
        w2c_top[i, 0, 3] = -float(i) * step_m
        w2c_bot[i, 0, 3] = -float(i) * step_m
    K = np.array([[32.0, 0.0, 15.5], [0.0, 32.0, 15.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    return FisheyeCameraSet(
        frame_idx=np.arange(n_kf, dtype=np.int32) * 5,
        w2c_top=w2c_top,
        w2c_bot=w2c_bot,
        K=K,
        radial_coeffs=np.zeros((4,), dtype=np.float32),
        width=32,
        height=32,
        fov_valid_frac=0.94,
        enu_origin_m=np.zeros((3,), dtype=np.float64),
    )


def _tiny_gaussian_model(xyz: np.ndarray, *, sh_degree: int = 0, opa_logit: float = 2.0) -> GaussianModel:
    pts = torch.from_numpy(xyz.astype(np.float32))
    n = pts.shape[0]
    return GaussianModel(
        means=pts,
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(n, 1),
        scales_log=torch.full((n, 3), -2.0, dtype=torch.float32),
        opacities_logit=torch.full((n,), float(opa_logit), dtype=torch.float32),
        sh0=torch.zeros((n, 1, 3), dtype=torch.float32),
        shN=torch.zeros((n, (sh_degree + 1) ** 2 - 1, 3), dtype=torch.float32),
        sh_degree=sh_degree,
    )


def test_partition_trajectory_chunks_exact_cover_and_overlap() -> None:
    cams = _make_linear_cameras(n_kf=30, step_m=2.0)  # 58 m total
    kfs = list(range(30))
    chunks = partition_trajectory_chunks(cams, kfs, chunk_length_m=20.0, overlap_kfs=4, min_core_kfs=6)
    assert len(chunks) >= 2

    # Every keyframe belongs to EXACTLY one core chunk
    all_cores = [k for ch in chunks for k in ch.core_kf_positions]
    assert sorted(all_cores) == kfs
    assert len(all_cores) == len(set(all_cores))

    # Context overlaps present at interior boundary
    assert len(set(chunks[0].all_kf_positions) & set(chunks[1].all_kf_positions)) >= 4

    # Short flight collapses cleanly to 1 chunk
    short_cams = _make_linear_cameras(n_kf=6, step_m=1.0)
    short_chunks = partition_trajectory_chunks(short_cams, list(range(6)), chunk_length_m=22.0, overlap_kfs=4)
    assert len(short_chunks) == 1
    assert short_chunks[0].core_kf_positions == list(range(6))


def test_merge_chunk_models_voronoi_ownership_sky_dedup_and_cap() -> None:
    cams = _make_linear_cameras(n_kf=20, step_m=2.0)  # x in [0, 38]
    chunks = partition_trajectory_chunks(cams, list(range(20)), chunk_length_m=18.0, overlap_kfs=3, min_core_kfs=6)
    assert len(chunks) == 2

    # Plant identical overlapping wall points + sky shell inside both chunks
    wall_c0 = np.array([[2.0, 0.0, 2.0], [4.0, 0.0, 2.0]], dtype=np.float32)
    wall_c1 = np.array([[32.0, 0.0, 2.0], [34.0, 0.0, 2.0]], dtype=np.float32)
    sky = np.array([[0.0, 0.0, 300.0], [10.0, 0.0, 300.0]], dtype=np.float32)
    m0 = _tiny_gaussian_model(np.concatenate([wall_c0, wall_c1, sky], axis=0))
    m1 = _tiny_gaussian_model(np.concatenate([wall_c0, wall_c1, sky], axis=0))

    merged, stats = merge_chunk_models([m0, m1], chunks, max_total_gaussians=100, sky_dedup_dist_m=150.0)
    # Only 4 unique wall points + 2 deduplicated sky points = 6 total (zero duplicates!)
    assert merged.num_gaussians == 6
    assert stats["sky_dedup_dropped_gs"] == 2
    assert stats["voronoi_kept_gs"] == 6

    # Cap trim keeps highest-scoring Gaussians
    merged_cap, stats_cap = merge_chunk_models([m0, m1], chunks, max_total_gaussians=3, sky_dedup_dist_m=150.0)
    assert merged_cap.num_gaussians == 3
    assert stats_cap["cap_trimmed_gs"] == 3


def test_importance_sampling_downweights_blank_sky() -> None:
    rng = np.random.default_rng(0)

    class _FakeDS:
        view_names = CROP_NAMES
        _cache = {
            # Blank blue sky on top_up (cid=0)
            (0, 0): np.full((64, 64, 3), [130, 175, 235], dtype=np.uint8),
            # High-contrast checkerboard on bot_down (cid=5)
            (0, 5): rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8),
            # Moderate texture on top_h0 (cid=1)
            (0, 1): np.tile(np.linspace(0, 200, 64, dtype=np.uint8)[None, :, None], (64, 1, 3)),
        }

    views = [(0, 0), (0, 1), (0, 5)]
    probs = compute_view_sampling_weights(_FakeDS(), views, sky_weight=0.25)
    assert probs.shape == (3,)
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)
    assert np.all(np.isfinite(probs))
    # Textured bottom crop must dominate blank blue top_up sky crop strongly
    assert probs[2] > probs[0] * 3.0


def test_far_plane_and_cli_chunked_flags() -> None:
    assert FoveatedConfig().far_plane == pytest.approx(1000.0)
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "m.json",
            "--poses",
            "p.json",
            "--out",
            "out",
            "--camera-mode",
            "single_lens",
            "--chunked",
            "--chunk-length-m",
            "25.0",
            "--chunk-overlap-kfs",
            "6",
            "--chunk-max-gaussians",
            "850000",
            "--chunk-iters",
            "6000",
            "--importance-sampling",
            "--sky-weight",
            "0.2",
        ]
    )
    assert args.chunked is True
    assert args.chunk_length_m == pytest.approx(25.0)
    assert args.chunk_overlap_kfs == 6
    assert args.chunk_max_gaussians == 850_000
    assert args.chunk_iters == 6_000
    assert args.importance_sampling is True
    assert args.sky_weight == pytest.approx(0.2)


def test_chunked_single_lens_trainer_two_chunk_cuda_smoke() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for chunked trainer smoke test")

    cams = _make_linear_cameras(n_kf=16, step_m=2.0)  # 30 m -> 2 chunks @ 15 m

    class _MiniSLDS:
        cameras = cams
        width = 32
        height = 32
        camera_model = "pinhole"
        view_names = CROP_NAMES
        depth_scale = 1.0
        scene_scale_m = 30.0
        camera_radius_m = 16.0
        train_kf_positions = list(range(16))
        train_views = [(k, cid) for k in range(16) for cid in range(10)]
        eval_views = [(4, 5)]
        sparse_xyz = np.stack(
            [
                np.linspace(0.0, 30.0, 64, dtype=np.float32),
                np.zeros((64,), dtype=np.float32),
                np.full((64,), 3.0, dtype=np.float32),
            ],
            axis=-1,
        )
        sparse_rgb = np.full((64, 3), 0.55, dtype=np.float32)
        _R_crops = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], 10, axis=0)
        _cache: dict[tuple[int, int], np.ndarray] = {}

        def get_view(self, kf_pos: int, cid: int, device: str | torch.device = "cuda:0", **_: object) -> FisheyeFrameSample:
            dev = torch.device(device)
            K = torch.from_numpy(self.cameras.K).to(dev).unsqueeze(0)
            vm = torch.from_numpy(self.cameras.w2c_top[kf_pos]).to(dev).unsqueeze(0)
            return FisheyeFrameSample(
                kf_pos=kf_pos,
                frame_idx=int(self.cameras.frame_idx[kf_pos]),
                lens_id=cid,
                rgb=torch.full((32, 32, 3), 0.55, device=dev),
                depth_m=torch.zeros((0,), dtype=torch.float32, device=dev),
                viewmat=vm,
                K=K,
                radial=torch.zeros((1, 4), dtype=torch.float32, device=dev),
                mask=torch.ones((32, 32), dtype=torch.bool, device=dev),
                camera_model="pinhole",
                all_valid_mask=True,
            )

    base_cfg = TrainConfig(
        total_iters=20,
        stage1_iters=0,
        sh_degree=0,
        max_gaussians=500,
        refine_start_iter=500,
        init_mode="landmarks",
        sky_shell_points=10,
        consistent_scene_scale=True,
        exposure_comp=True,
        importance_sampling=True,
        rasterize_mode="antialiased",
        use_selective_adam=True,
        seed=11,
    )
    ct = ChunkedSingleLensTrainer(
        base_cfg,
        chunk_length_m=15.0,
        overlap_kfs=2,
        chunk_max_gaussians=200,
        chunk_iters=15,
        max_total_gaussians=300,
        post_polish_iters=10,
        prune_render_weight=False,
        device="cuda:0",
    )
    out = ct.train(_MiniSLDS())
    assert out.num_chunks == 2
    assert 0 < out.train_result.final_gaussians <= 300
    assert out.train_result.peak_vram_mb < 1500.0
    for name, p in out.train_result.model.to_param_dict().items():
        assert bool(torch.isfinite(p).all().item()), f"Non-finite {name}"
