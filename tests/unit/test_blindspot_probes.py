"""L1/L3 tests for off-path virtual probes, blindspot hole detection & distance bins (M5.P3)."""
from __future__ import annotations

import math
from pathlib import Path

import cv2  # type: ignore
import numpy as np
import pytest
import torch

from d2m.blindspots.probes import (
    DISTANCE_BINS,
    detect_blindspots,
    distance_bin_label,
    evaluate_offpath_distance_bins,
    generate_offpath_probes,
)
from d2m.gs.camera import FisheyeCameraSet
from d2m.gs.dataset import FisheyeFrameSample
from d2m.gs.init_points import GaussianModel, rgb_to_sh0
from d2m.gs.rasterizer import render_fisheye
from d2m.pose.rig import active_circle_mask


def _make_cameras(n_kf: int = 8, res: int = 128) -> FisheyeCameraSet:
    w2c_top = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_kf, axis=0)
    w2c_bot = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_kf, axis=0)
    for i in range(n_kf):
        w2c_top[i, 0, 3] = -float(i) * 0.5
        w2c_bot[i, 0, 3] = -float(i) * 0.5
        w2c_bot[i, 1, 1] = -1.0
        w2c_bot[i, 2, 2] = -1.0
    K = np.array([[res * 0.3, 0.0, (res - 1) * 0.5], [0.0, res * 0.3, (res - 1) * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    return FisheyeCameraSet(
        frame_idx=np.arange(n_kf, dtype=np.int32) * 5,
        w2c_top=w2c_top,
        w2c_bot=w2c_bot,
        K=K,
        radial_coeffs=np.zeros((4,), dtype=np.float32),
        width=res,
        height=res,
        fov_valid_frac=0.94,
        enu_origin_m=np.zeros((3,), dtype=np.float64),
    )


def test_generate_offpath_probes_offsets_and_bins() -> None:
    cams = _make_cameras(n_kf=8, res=128)
    probes = generate_offpath_probes(cams, offsets_m=(0.75, 1.5, 2.5, 4.0), max_probes=12)

    assert len(probes) == 12
    assert {p.bin_label for p in probes} == set(DISTANCE_BINS)
    assert distance_bin_label(0.5) == "0-1m"
    assert distance_bin_label(1.5) == "1-2m"
    assert distance_bin_label(3.0) == "2-4m"
    assert distance_bin_label(4.0) == "4+m"

    for p in probes:
        base_vm = cams.w2c_top[p.kf_pos] if p.lens_id == 0 else cams.w2c_bot[p.kf_pos]
        c_base = -base_vm[:3, :3].T @ base_vm[:3, 3]
        c_probe = -p.viewmat[:3, :3].T @ p.viewmat[:3, 3]
        dist = float(np.linalg.norm(c_probe - c_base))
        assert math.isclose(dist, p.offset_m, abs_tol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for detect_blindspots test")
def test_detect_blindspots_flags_unobserved_hole_and_writes_grid(tmp_path: Path) -> None:
    dev = torch.device("cuda:0")
    res = 128
    cams = _make_cameras(n_kf=4, res=res)
    # Build a dense wall strictly on the left half (x in [-4, -0.3]) leaving right half completely empty.
    xs = torch.linspace(-3.5, -0.4, 16, device=dev)
    ys = torch.linspace(-2.0, 2.0, 16, device=dev)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    means = torch.stack([xx.reshape(-1), yy.reshape(-1), torch.full((256,), 2.2, device=dev)], dim=-1)
    n = len(means)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(n, 4).clone()
    scales_log = torch.log(torch.full((n, 3), 0.25, device=dev))
    opa_logit = torch.full((n,), 4.0, device=dev)
    sh0 = rgb_to_sh0(torch.full((n, 3), 0.7, device=dev))
    shN = torch.zeros((n, 0, 3), device=dev)
    model = GaussianModel(means, quats, scales_log, opa_logit, sh0, shN, sh_degree=0)

    probes = generate_offpath_probes(cams, kf_positions=[0, 1], offsets_m=(0.75, 1.5), max_probes=4)
    # Force lens_id=0 looking toward +Z so half the image hits the wall and half is empty.
    for p in probes:
        p.lens_id = 0
        p.viewmat = cams.w2c_top[p.kf_pos].copy()

    mask = active_circle_mask(res, res, valid_frac=0.94)
    out_grid = tmp_path / "offpath_probes.jpg"
    report = detect_blindspots(model, probes, res, res, mask, out_grid_path=out_grid, device=dev)

    assert report["num_probes"] == 4
    assert report["mean_hole_fraction"] > 0.25
    assert report["by_bin"]["0-1m"]["count"] > 0
    assert report["by_bin"]["1-2m"]["count"] > 0
    assert out_grid.exists()
    img = cv2.imread(str(out_grid), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[1] == 2 * res


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for evaluate_offpath_distance_bins test")
def test_evaluate_offpath_distance_bins_schema() -> None:
    dev = torch.device("cuda:0")
    res = 128
    cams = _make_cameras(n_kf=6, res=res)
    xs = torch.linspace(-2.5, 4.0, 12, device=dev)
    ys = torch.linspace(-2.5, 2.5, 12, device=dev)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    means = torch.stack([xx.reshape(-1), yy.reshape(-1), torch.full((144,), 3.0, device=dev)], dim=-1)
    n = len(means)
    model = GaussianModel(
        means=means,
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(n, 4).clone(),
        scales_log=torch.log(torch.full((n, 3), 0.3, device=dev)),
        opacities_logit=torch.full((n,), 4.0, device=dev),
        sh0=rgb_to_sh0(torch.full((n, 3), 0.6, device=dev)),
        shN=torch.zeros((n, 0, 3), device=dev),
        sh_degree=0,
    )
    K_t = torch.from_numpy(cams.K).to(dev).unsqueeze(0)
    rad_t = torch.from_numpy(cams.radial_coeffs).to(dev).unsqueeze(0)
    mask_t = torch.from_numpy(active_circle_mask(res, res, valid_frac=0.94)).to(dev, dtype=torch.bool)

    class _MiniDS:
        cameras = cams
        train_kf_positions = [0, 1, 2, 4, 5]
        eval_views = [(3, 0)]

        def get_view(self, kf_pos: int, lens_id: int, device: str | torch.device = "cuda:0", *, need_depth: bool = True) -> FisheyeFrameSample:
            vm = torch.from_numpy(cams.w2c_top[kf_pos]).to(dev).unsqueeze(0)
            with torch.no_grad():
                rgb, _a, ed, _m = render_fisheye(
                    means=model.means,
                    quats=model.activated_quats(),
                    scales=model.activated_scales(),
                    opacities=model.activated_opacities(),
                    colors=model.colors_sh(0),
                    viewmat=vm,
                    K=K_t,
                    width=res,
                    height=res,
                    sh_degree=0,
                    radial_coeffs=rad_t,
                    with_ut=False,
                    render_mode="RGB+ED",
                )
            d_t = ed.clamp(0.5, 20.0) if (need_depth and ed is not None) else torch.empty((0, 0), device=dev)
            return FisheyeFrameSample(
                kf_pos=kf_pos,
                frame_idx=int(cams.frame_idx[kf_pos]),
                lens_id=lens_id,
                rgb=rgb.clamp(0.0, 1.0),
                depth_m=d_t,
                viewmat=vm,
                K=K_t,
                radial=rad_t,
                mask=mask_t,
            )

    res_dict = evaluate_offpath_distance_bins(model, _MiniDS(), device=dev, active_sh_degree=0, probe_offset_m=0.5)
    assert set(res_dict["by_bin"].keys()) == set(DISTANCE_BINS)
    assert res_dict["by_bin"]["0-1m"]["count"] == 1
    assert res_dict["by_bin"]["4+m"]["count"] == 0
    assert res_dict["by_bin"]["4+m"]["mean_psnr_db"] is None
    if res_dict["psnr_offpath_1_4m_db"] is not None:
        assert math.isfinite(res_dict["psnr_offpath_1_4m_db"])
