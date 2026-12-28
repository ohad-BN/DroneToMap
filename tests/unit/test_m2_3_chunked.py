"""Unit, math & CUDA smoke tests for M2.3 (loop-safe neighbor_dedup chunked MCMC)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from d2m.cli.train_gs import build_parser, cmd_merge_chunks
from d2m.gs.bilagrid import BilateralGridAppearance
from d2m.gs.chunked import (
    ChunkedSingleLensTrainer,
    TrajectoryChunk,
    _merge_bilagrid_states,
    _merge_skybox_states,
    load_chunk_bundles,
    merge_chunk_models,
    save_chunk_bundle,
    save_chunks_manifest,
)
from d2m.gs.init_points import GaussianModel
from d2m.gs.skybox import DirectionalSkybox
from d2m.gs.trainer import TrainConfig


def _make_dummy_model(xyz: np.ndarray, *, opa_logit: float = 1.0, sh_degree: int = 1) -> GaussianModel:
    n = len(xyz)
    k_rest = (sh_degree + 1) ** 2 - 1
    return GaussianModel(
        means=torch.from_numpy(xyz.astype(np.float32)),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        scales_log=torch.full((n, 3), -2.5, dtype=torch.float32),
        opacities_logit=torch.full((n,), float(opa_logit), dtype=torch.float32),
        sh0=torch.zeros((n, 1, 3), dtype=torch.float32),
        shN=torch.zeros((n, k_rest, 3), dtype=torch.float32),
        sh_degree=sh_degree,
    )


def test_neighbor_dedup_prevents_loop_starvation() -> None:
    """6-chunk loop where chunks 4-5 revisit chunks 0-1 at identical XYZ."""
    rng = np.random.default_rng(12)
    loop_centers = [
        np.array([[0.0, 0.0, 2.0]], dtype=np.float32),
        np.array([[10.0, 0.0, 2.0]], dtype=np.float32),
        np.array([[20.0, 10.0, 2.0]], dtype=np.float32),
        np.array([[10.0, 20.0, 2.0]], dtype=np.float32),
        np.array([[0.2, 0.1, 2.0]], dtype=np.float32),   # revisits chunk 0
        np.array([[10.2, 0.1, 2.0]], dtype=np.float32),  # revisits chunk 1
    ]
    chunks: list[TrajectoryChunk] = []
    models: list[GaussianModel] = []
    for cid, c in enumerate(loop_centers):
        pts = c + rng.uniform(-1.5, 1.5, size=(200, 3)).astype(np.float32)
        chunks.append(
            TrajectoryChunk(
                chunk_id=cid,
                core_kf_positions=[cid],
                all_kf_positions=[cid],
                core_centers_w=c,
                chunk_center_w=c[0],
                radius_m=5.0,
                arc_length_m=10.0,
            )
        )
        models.append(_make_dummy_model(pts, opa_logit=1.0))

    _m_v, stats_v = merge_chunk_models(models, chunks, merge_mode="voronoi_global")
    _m_n, stats_n = merge_chunk_models(models, chunks, merge_mode="neighbor_dedup", voxel_dedup_m=0.08)

    assert stats_n["merge_mode"] == "neighbor_dedup"
    assert min(stats_n["per_chunk_kept_frac"]) >= 0.45
    assert sum(stats_n["per_chunk_kept"]) >= sum(stats_v["per_chunk_kept"])


def test_neighbor_dedup_matches_voronoi_on_two_straight_chunks() -> None:
    rng = np.random.default_rng(7)
    c0 = np.array([[0.0, 0.0, 2.0]], dtype=np.float32)
    c1 = np.array([[12.0, 0.0, 2.0]], dtype=np.float32)
    chunks = [
        TrajectoryChunk(0, [0], [0, 1], c0, c0[0], 6.0, 6.0),
        TrajectoryChunk(1, [1], [0, 1], c1, c1[0], 6.0, 6.0),
    ]
    models = [
        _make_dummy_model(c0 + rng.uniform(-8.0, 8.0, size=(300, 3)).astype(np.float32)),
        _make_dummy_model(c1 + rng.uniform(-8.0, 8.0, size=(300, 3)).astype(np.float32)),
    ]
    m_v, sv = merge_chunk_models(models, chunks, merge_mode="voronoi_global")
    m_n, sn = merge_chunk_models(models, chunks, merge_mode="neighbor_dedup")
    assert sv["per_chunk_kept"] == sn["per_chunk_kept"]
    assert torch.allclose(m_v.means, m_n.means)


def test_pose_lock_default_and_opt_in() -> None:
    base = TrainConfig(pose_refine_lr=5e-5, strategy="mcmc")
    t_locked = ChunkedSingleLensTrainer(base, allow_chunk_pose_refine=False)
    assert t_locked._build_chunk_config(0).pose_refine_lr == 0.0
    t_free = ChunkedSingleLensTrainer(base, allow_chunk_pose_refine=True)
    assert t_free._build_chunk_config(0).pose_refine_lr == 5e-5


def test_skybox_and_bilagrid_state_merge_telemetry() -> None:
    sb0 = DirectionalSkybox(res=8, init_rgb=(0.2, 0.4, 0.6))
    sb1 = DirectionalSkybox(res=8, init_rgb=(0.6, 0.8, 0.8))
    m_sky = _merge_skybox_states([sb0.to_state(), sb1.to_state()])
    assert m_sky is not None
    sb_out = DirectionalSkybox.from_state(m_sky, device="cpu")
    assert abs(float(sb_out.faces_rgb[:, 0].mean().item()) - 0.4) < 1e-3

    bg0 = BilateralGridAppearance(num_keys=2, shape=(8, 8, 6))
    bg1 = BilateralGridAppearance(num_keys=2, shape=(8, 8, 6))
    with torch.no_grad():
        bg0.grids[1] += 0.2
        bg1.grids[0] += 0.4
    m_bg = _merge_bilagrid_states([
        bg0.to_state({(0, 0): 0, (1, 0): 1}),
        bg1.to_state({(1, 0): 0, (2, 0): 1}),
    ])
    assert m_bg is not None
    assert m_bg["num_keys"] == 3
    # Overlapping key (1, 0) averages 0.2 and 0.4 -> 0.3 offset above identity.
    diff = float((m_bg["grids"][1] - bg0.grids[0]).mean().item())
    assert abs(diff - 0.3) < 1e-4


def test_save_chunks_and_offline_merge_cli_telemetry(tmp_path: Path) -> None:
    cdir = tmp_path / "chunks"
    c0 = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    c1 = np.array([[10.0, 0.0, 1.0]], dtype=np.float32)
    chunks = [
        TrajectoryChunk(0, [0], [0, 1], c0, c0[0], 5.0, 5.0),
        TrajectoryChunk(1, [1], [0, 1], c1, c1[0], 5.0, 5.0),
    ]
    save_chunks_manifest(cdir, chunks)
    sb = DirectionalSkybox(res=8, init_rgb=(0.5, 0.7, 0.9))
    for ch, ctr in zip(chunks, (c0, c1)):
        m = _make_dummy_model(ctr + np.random.default_rng(ch.chunk_id).uniform(-1.0, 1.0, (50, 3)).astype(np.float32))
        save_chunk_bundle(cdir, ch, m, skybox_state=sb.to_state())

    models, loaded_chunks, _ex, skies, _bgs = load_chunk_bundles(cdir)
    assert len(models) == 2
    assert len(loaded_chunks) == 2
    assert all(s is not None for s in skies)

    out_dir = tmp_path / "merged_out"
    parser = build_parser()
    args = parser.parse_args(["merge-chunks", str(cdir), "--out", str(out_dir), "--merge-mode", "neighbor_dedup"])
    rc = cmd_merge_chunks(args)
    assert rc == 0
    assert (out_dir / "splat.ply").is_file()
    assert (out_dir / "scene.splat").is_file()
    assert (out_dir / "skybox.npz").is_file()
    assert (out_dir / "merge_report.json").is_file()


class _SyntheticLoopDataset:
    def __init__(self, n_kfs: int = 16, h: int = 48, w: int = 48) -> None:
        self.width = w
        self.height = h
        self.camera_model = "pinhole"
        self.view_names = ("top_up", "top_h0")
        self.train_kf_positions = list(range(n_kfs))
        self.train_views = [(k, v) for k in range(n_kfs) for v in (0, 1)]
        self.eval_views = [(0, 0)]
        self.scene_scale_m = 20.0
        self.camera_radius_m = 10.0

        w2c = np.tile(np.eye(4, dtype=np.float32), (n_kfs, 1, 1))
        for k in range(n_kfs):
            # Move 0 -> 24 m along X (triggers 2 chunks at chunk_length_m=10.0)
            w2c[k, 0, 3] = -(k * 1.6)
        self.cameras = SimpleNamespace(w2c_bot=w2c)

        rng = np.random.default_rng(3)
        self.sparse_xyz = rng.uniform(-2.0, 26.0, size=(120, 3)).astype(np.float32)
        self.sparse_xyz[:, 1] = rng.uniform(-2.0, 2.0, size=(120,))
        self.sparse_xyz[:, 2] = rng.uniform(1.5, 4.0, size=(120,))
        self.sparse_rgb = rng.uniform(0.2, 0.8, size=(120, 3)).astype(np.float32)

        self._K = torch.tensor([[[24.0, 0.0, 24.0], [0.0, 24.0, 24.0], [0.0, 0.0, 1.0]]])
        img = torch.zeros((h, w, 3), dtype=torch.float32)
        img[: h // 2] = torch.tensor([0.5, 0.72, 0.94])
        img[h // 2 :] = torch.tensor([0.3, 0.4, 0.25])
        self._img = img
        self._mask = torch.ones((h, w), dtype=torch.bool)
        self._cache = {(0, 0): (img.numpy() * 255).astype(np.uint8)}

    def get_view(self, kf_pos: int, lens_id: int, device: str | torch.device = "cuda:0", need_depth: bool = False):
        dev = torch.device(device)
        vm = torch.from_numpy(self.cameras.w2c_bot[kf_pos]).unsqueeze(0).to(dev)
        return SimpleNamespace(
            kf_pos=kf_pos,
            frame_idx=kf_pos * 10,
            lens_id=lens_id,
            rgb=self._img.to(dev),
            mask=self._mask.to(dev),
            all_valid_mask=True,
            depth_m=torch.empty(0, device=dev),
            viewmat=vm,
            K=self._K.to(dev),
            radial=None,
            camera_model="pinhole",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_chunked_mcmc_skybox_bilagrid_polish_order_smoke(tmp_path: Path) -> None:
    ds = _SyntheticLoopDataset(n_kfs=16)
    cfg = TrainConfig(
        total_iters=60,
        stage1_iters=0,
        sh_degree=1,
        sh_ramp_every=30,
        max_gaussians=300,
        init_mode="landmarks",
        sky_shell_points=0,
        strategy="mcmc",
        mcmc_noise_lr=5000.0,
        mcmc_opacity_reg=0.002,
        mcmc_scale_reg=0.002,
        refine_start_iter=15,
        refine_every=15,
        pose_refine_lr=5e-5,  # must be locked to 0.0 inside chunks!
        consistent_scene_scale=True,
        appearance_mode="bilagrid",
        bilagrid_shape="8x8x6",
        skybox=True,
        skybox_res=8,
        vram_limit_mb=4000.0,
    )
    trainer = ChunkedSingleLensTrainer(
        cfg,
        chunk_length_m=10.0,
        overlap_kfs=2,
        chunk_max_gaussians=200,
        chunk_iters=40,
        max_total_gaussians=350,
        post_polish_iters=20,
        prune_render_weight=False,
        merge_mode="neighbor_dedup",
        allow_chunk_pose_refine=False,
        auto_polish_iters=False,
        save_chunks_dir=tmp_path / "saved_chunks",
        device="cuda:0",
    )
    out = trainer.train(ds)
    assert out.num_chunks >= 2
    assert out.train_result.peak_vram_mb < 2000.0
    assert out.train_result.skybox_state is not None
    assert out.train_result.bilagrid_state is not None
    assert "merge_psnr_before_polish_db" in out.merge_stats
    assert "merge_psnr_after_polish_db" in out.merge_stats
    assert "merged_before_polish" in out.merge_stats
    assert "per_chunk_kept_frac" in out.merge_stats
    assert (tmp_path / "saved_chunks" / "chunks_manifest.json").is_file()
