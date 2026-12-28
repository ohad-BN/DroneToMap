"""End-to-end check that live SE(3) refinement survives chunk merge, polish and held-out eval."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from d2m.cli import blindspots, train_gs
from d2m.gs.chunked import ChunkedSingleLensTrainer
from d2m.gs.eval import evaluate_heldout
from d2m.gs.pose_refine import load_pose_state
from d2m.gs.single_lens_crops import StreamingSingleLensCropDataset
from d2m.gs.trainer import TrainConfig
from tests.unit.test_single_lens_crops import _write_synth_dual_fisheye


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("persist", [True, False])
def test_chunked_training_applies_refined_poses_to_dataset(tmp_path: Path, persist: bool) -> None:
    m_path, p_path = _write_synth_dual_fisheye(tmp_path, n_kfs=24, raw_res=128)
    ds = StreamingSingleLensCropDataset(m_path, None, p_path, work_res=64, use_drone_mask=False)
    train_kf, eval_kf = ds.train_kf_positions[3], ds.eval_kf_positions[0]
    before = {kf: ds.get_view(kf, 0, device="cpu").viewmat.numpy().copy() for kf in (train_kf, eval_kf)}

    cfg = TrainConfig(
        total_iters=60, stage1_iters=0, sh_degree=0, max_gaussians=3_000, sky_shell_points=200,
        init_mode="landmarks", refine_start_iter=5, pose_refine_lr=1e-3, persist_pose_refine=persist,
        exposure_comp=True, consistent_scene_scale=True,
    )
    out = ChunkedSingleLensTrainer(
        cfg, chunk_length_m=9.0, overlap_kfs=2, chunk_max_gaussians=3_000, chunk_iters=60,
        max_total_gaussians=5_000, post_polish_iters=10,
    ).train(ds)

    assert out.num_chunks >= 2
    state = out.train_result.pose_state
    moved = {
        kf: float(np.abs(ds.get_view(kf, 0, device="cpu").viewmat.numpy() - before[kf]).max())
        for kf in before
    }
    if persist:
        assert state is not None
        # Every training view is owned by exactly one chunk; held-out views are never optimized.
        assert set(state["key_to_idx"]) == {(k, lens) for k in ds.train_kf_positions for lens in (0, 1)}
        assert all(delta > 0.0 for delta in moved.values())
    else:
        assert state is None
        assert all(delta == 0.0 for delta in moved.values())
    assert np.isfinite(evaluate_heldout(out.train_result.model, ds).mean_psnr_db)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_standalone_commands_reuse_saved_refined_poses(tmp_path: Path) -> None:
    m_path, p_path = _write_synth_dual_fisheye(tmp_path, n_kfs=8, raw_res=128)
    base = tmp_path / "base"
    base.mkdir()
    train_args = [
        "run", str(m_path), "--poses", str(p_path), "--out", str(base), "--camera-mode", "single_lens",
        "--work-res", "64", "--no-drone-mask", "--iters", "60", "--stage1-iters", "0", "--sh-degree", "0",
        "--refine-start-iter", "5", "--pose-refine-lr", "0.02", "--post-prune-polish", "5",
        "--max-gaussians", "3000", "--sky-shell-points", "200", "--min-opacity", "0",
    ]
    assert train_gs.main(train_args) == 0
    trained = json.loads((base / "train_summary.json").read_text())["eval_summary"]["mean_psnr_db"]

    def prune(name: str, *extra: str) -> float:
        out = tmp_path / name
        args = [
            "prune", "--ply", str(base / "splat.ply"), "--manifest", str(m_path), "--poses", str(p_path),
            "--out", str(out), "--camera-mode", "single_lens", "--work-res", "64", "--no-drone-mask",
            "--post-polish-iters", "0", "--min-views", "0", "--min-opacity", "0", "--max-anisotropy", "1e9",
        ]
        assert train_gs.main([*args, *extra]) == 0
        return json.loads((out / "prune_report.json").read_text())["eval_summary"]["mean_psnr_db"]

    # Nothing is pruned, so a rerun must reproduce the training run's own held-out score.
    assert prune("refined") == pytest.approx(trained, abs=0.01)
    assert abs(prune("raw", "--no-refined-poses") - trained) > 0.01
    assert not (tmp_path / "raw" / "pose_refinement.npz").exists()

    ref_out = tmp_path / "m5"
    assert blindspots.main([
        "refine", str(m_path), "--poses", str(p_path), "--out", str(ref_out), "--base-run", str(base),
        "--work-res", "64", "--max-probes", "2", "--hole-trigger", "1.1",
    ]) == 0
    assert json.loads((ref_out / "m5_ab_report.json").read_text())["pose_refinement"]["persisted"] is True
    ds = StreamingSingleLensCropDataset(m_path, None, p_path, work_res=64, use_drone_mask=False)
    want = load_pose_state(base / "pose_refinement.npz", ds.cameras)
    for name in ("refined", "m5"):
        got = load_pose_state(tmp_path / name / "pose_refinement.npz", ds.cameras)
        assert got["key_to_idx"] == want["key_to_idx"] and torch.equal(got["deltas"], want["deltas"])
