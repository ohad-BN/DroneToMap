"""End-to-end check that live SE(3) refinement survives chunk merge, polish and held-out eval."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from d2m.gs.chunked import ChunkedSingleLensTrainer
from d2m.gs.eval import evaluate_heldout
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
