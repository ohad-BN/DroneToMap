"""End-to-end check that live SE(3) refinement survives chunk merge, polish and held-out eval."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from d2m.blindspots.visdom import load_ply_to_gaussian_model
from d2m.cli import blindspots, train_gs
from d2m.gs.chunked import ChunkedSingleLensTrainer
from d2m.gs.eval import evaluate_heldout
from d2m.gs.export import export_ply
from d2m.gs.pose_refine import load_pose_state
from d2m.gs.single_lens_crops import StreamingSingleLensCropDataset
from d2m.gs.trainer import TrainConfig
from tests.unit.test_single_lens_crops import _write_synth_dual_fisheye


def _full_mask(tmp_path: Path) -> Path:
    """Same bezel-only mask that ``--no-drone-mask`` training uses."""
    yy, xx = np.mgrid[0:128, 0:128]
    circle = np.hypot(xx - 63.5, yy - 63.5) / 64.0 <= 0.96
    path = tmp_path / "mask.npz"
    np.savez(path, mask_top=circle, mask_bot=circle)
    return path


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("persist", "unlock"), [(True, True), (False, True), (True, False)])
def test_chunked_training_applies_refined_poses_to_dataset(tmp_path: Path, persist: bool, unlock: bool) -> None:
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
        allow_chunk_pose_refine=unlock,
    ).train(ds)

    assert out.num_chunks >= 2
    state = out.train_result.pose_state
    moved = {
        kf: float(np.abs(ds.get_view(kf, 0, device="cpu").viewmat.numpy() - before[kf]).max())
        for kf in before
    }
    if persist and unlock:
        assert state is not None
        # Every training view is owned by exactly one chunk; held-out views are never optimized.
        assert set(state["key_to_idx"]) == {(k, lens) for k in ds.train_kf_positions for lens in (0, 1)}
        assert all(delta > 0.0 for delta in moved.values())
    else:  # Chunks train in a locked global pose frame unless refinement is explicitly allowed.
        assert state is None
        assert all(delta == 0.0 for delta in moved.values())
    assert np.isfinite(evaluate_heldout(out.train_result.model, ds).mean_psnr_db)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["antialiased", "classic"])
def test_standalone_commands_match_training_poses_and_render_mode(
    tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    m_path, p_path = _write_synth_dual_fisheye(tmp_path, n_kfs=8, raw_res=128)
    base = tmp_path / "base"
    base.mkdir()
    train_args = [
        "run", str(m_path), "--poses", str(p_path), "--out", str(base), "--camera-mode", "single_lens",
        "--work-res", "64", "--no-drone-mask", "--iters", "60", "--stage1-iters", "0", "--sh-degree", "0",
        "--refine-start-iter", "5", "--pose-refine-lr", "0.02", "--post-prune-polish", "5",
        "--max-gaussians", "3000", "--sky-shell-points", "200", "--min-opacity", "0",
        "--rasterize-mode", mode,
    ]
    assert train_gs.main(train_args) == 0
    trained = json.loads((base / "train_summary.json").read_text())["eval_summary"]["mean_psnr_db"]

    def prune(name: str, *extra: str) -> float:
        out = tmp_path / name
        args = [
            "prune", "--ply", str(base / "splat.ply"), "--manifest", str(m_path), "--poses", str(p_path),
            "--out", str(out), "--camera-mode", "single_lens", "--work-res", "64", "--no-drone-mask",
            "--post-polish-iters", "0", "--min-views", "0", "--min-opacity", "0", "--max-anisotropy", "1e9",
            "--rasterize-mode", mode,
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
    report = json.loads((ref_out / "m5_ab_report.json").read_text())
    assert report["pose_refinement"]["persisted"] is True
    assert report["rasterize_mode"] == mode

    # Scanning the copied base must pick up both poses and mode and give the training score again.
    scan_args = [
        "scan", str(m_path), "--poses", str(p_path), "--ply", str(ref_out / "splat.ply"),
        "--work-res", "64", "--max-probes", "2", "--drone-mask-path", str(_full_mask(tmp_path)),
    ]
    scan_out = tmp_path / "scan"
    assert blindspots.main([*scan_args, "--out", str(scan_out)]) == 0
    scan = json.loads((scan_out / "offpath_metrics.json").read_text())
    assert scan["rasterize_mode"] == mode
    assert scan["onpath_psnr_db"] == pytest.approx(trained, abs=0.01)

    # Every render of audit, repair, fine-tune and re-audit must use the training mode.
    import gsplat

    seen: list[str] = []
    real = gsplat.rasterization

    def spy(*args, **kwargs):
        seen.append(kwargs["rasterize_mode"])
        return real(*args, **kwargs)

    monkeypatch.setattr(gsplat, "rasterization", spy)
    model = load_ply_to_gaussian_model(base / "splat.ply", device="cpu")
    model.scales.data -= 3.0  # shrink every Gaussian so the probes see real holes to repair
    export_ply(model, base / "splat.ply", min_opacity=0.0)
    fix_out = tmp_path / "repair"
    assert blindspots.main([
        "refine", str(m_path), "--poses", str(p_path), "--out", str(fix_out), "--base-run", str(base),
        "--work-res", "64", "--max-probes", "2", "--hole-trigger", "0", "--repair-blindspots",
        "--repair-backend", "telea_depth", "--retrain-iters", "10",
    ]) == 0
    fixed = json.loads((fix_out / "m5_ab_report.json").read_text())
    assert fixed["tier1_tier2"]["repair_meta"]["views_repaired"] > 0
    assert set(seen) == {mode}

    ds = StreamingSingleLensCropDataset(m_path, None, p_path, work_res=64, use_drone_mask=False)
    want = load_pose_state(base / "pose_refinement.npz", ds.cameras)
    for name in ("refined", "m5"):
        got = load_pose_state(tmp_path / name / "pose_refinement.npz", ds.cameras)
        assert got["key_to_idx"] == want["key_to_idx"] and torch.equal(got["deltas"], want["deltas"])
