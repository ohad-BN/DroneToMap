"""L1 unit tests for .ply, .splat, path.json exporters and eval comparison grid (M4.P4)."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from types import SimpleNamespace

import cv2  # type: ignore
import numpy as np
import torch

from d2m.gs.dataset import FisheyeFrameSample
from d2m.gs.eval import build_eval_comparison_grid, evaluate_heldout
from d2m.gs.export import export_frames_index, export_path_json, export_ply, export_splat
from d2m.gs.init_points import GaussianModel, rgb_to_sh0
from d2m.gs.rasterizer import SH_C0, render_fisheye
from d2m.pose.rig import active_circle_mask
from d2m.pose.schema import LensExtrinsic, LensIntrinsics, PoseEntry, PoseRigManifest


def _make_small_model(sh_degree: int = 2) -> GaussianModel:
    means = torch.tensor(
        [
            [0.0, 0.0, 2.0],
            [1.0, -0.5, 3.0],
            [-0.5, 0.8, 2.5],
            [5.0, 5.0, 5.0],  # low opacity -> should be filtered out
        ],
        dtype=torch.float32,
    )
    quats = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],  # unnormalized -> exporter normalizes
            [0.7071, 0.0, 0.7071, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    scales_lin = torch.tensor(
        [
            [0.10, 0.10, 0.10],  # vol=0.001, opa~0.8 -> 0.0008
            [0.50, 0.50, 0.50],  # vol=0.125, opa~0.9 -> 0.1125 (largest importance)
            [0.25, 0.25, 0.25],  # vol=0.015625, opa~0.6 -> 0.009375
            [0.90, 0.90, 0.90],  # filtered
        ],
        dtype=torch.float32,
    )
    scales_log = torch.log(scales_lin)
    opa_lin = torch.tensor([0.8, 0.9, 0.6, 0.005], dtype=torch.float32)
    opa_logit = torch.log(opa_lin / (1.0 - opa_lin))
    rgb = torch.tensor(
        [
            [0.2, 0.4, 0.8],
            [0.9, 0.2, 0.1],
            [0.1, 0.8, 0.3],
            [0.5, 0.5, 0.5],
        ],
        dtype=torch.float32,
    )
    sh0 = rgb_to_sh0(rgb)
    k_rest = (sh_degree + 1) ** 2 - 1
    shN = torch.arange(4 * k_rest * 3, dtype=torch.float32).reshape(4, k_rest, 3) * 0.001
    return GaussianModel(means, quats, scales_log, opa_logit, sh0, shN, sh_degree=sh_degree)


def test_export_ply_header_and_binary_layout(tmp_path: Path) -> None:
    model = _make_small_model(sh_degree=2)
    out_ply = tmp_path / "splat.ply"
    meta = export_ply(model, out_ply, min_opacity=0.02)

    assert meta["num_gaussians"] == 3
    assert meta["sh_degree"] == 2

    raw = out_ply.read_bytes()
    marker = b"end_header\n"
    sep = raw.index(marker)
    header = raw[:sep].decode("ascii")
    payload = raw[sep + len(marker):]

    assert "format binary_little_endian 1.0" in header
    assert "element vertex 3" in header
    k_rest = (2 + 1) ** 2 - 1
    num_props = 3 + 3 + 3 + (3 * k_rest) + 1 + 3 + 4
    assert len(payload) == 3 * num_props * 4

    arr = np.frombuffer(payload, dtype="<f4").reshape(3, num_props)
    assert np.isfinite(arr).all()
    np.testing.assert_allclose(arr[0, 0:3], [0.0, 0.0, 2.0], atol=1e-6)
    np.testing.assert_allclose(arr[0, 6:9], model.sh0[0, 0].detach().numpy(), atol=1e-6)
    # Channel-major f_rest check
    expected_rest_row1 = model.shN[1].detach().numpy().transpose(1, 0).reshape(-1)
    np.testing.assert_allclose(arr[1, 9 : 9 + 3 * k_rest], expected_rest_row1, atol=1e-6)
    # Normalized rotation wxyz check for row 1 ([0, 2, 0, 0] -> [0, 1, 0, 0])
    np.testing.assert_allclose(arr[1, -4:], [0.0, 1.0, 0.0, 0.0], atol=1e-6)
    # Log-scale check
    np.testing.assert_allclose(arr[2, -7:-4], model.scales[2].detach().numpy(), atol=1e-6)


def test_export_splat_32b_and_sort_order(tmp_path: Path) -> None:
    model = _make_small_model(sh_degree=1)
    out_splat = tmp_path / "scene.splat"
    meta = export_splat(model, out_splat, min_opacity=0.02)

    assert meta["num_gaussians"] == 3
    assert meta["size_bytes"] == 3 * 32

    raw = out_splat.read_bytes()
    assert len(raw) == 96

    importances: list[float] = []
    positions: list[tuple[float, float, float]] = []
    rgbas: list[tuple[int, int, int, int]] = []
    rots: list[tuple[int, int, int, int]] = []
    for i in range(3):
        chunk = raw[i * 32 : (i + 1) * 32]
        px, py, pz, sx, sy, sz = struct.unpack("<6f", chunk[:24])
        r, g, b, a = struct.unpack("<4B", chunk[24:28])
        qw, qx, qy, qz = struct.unpack("<4B", chunk[28:32])
        importances.append(sx * sy * sz * (a / 255.0))
        positions.append((px, py, pz))
        rgbas.append((r, g, b, a))
        rots.append((qw, qx, qy, qz))

    assert importances[0] >= importances[1] >= importances[2]
    # Highest importance is original row 1 at (1.0, -0.5, 3.0) with quat (0, 1, 0, 0)
    np.testing.assert_allclose(positions[0], [1.0, -0.5, 3.0], atol=1e-6)
    expected_r = round(float(np.clip(model.sh0[1, 0, 0].item() * SH_C0 + 0.5, 0.0, 1.0)) * 255.0)
    assert abs(rgbas[0][0] - expected_r) <= 1
    assert rots[0] == (128, 255, 128, 128)


def test_export_path_json_schema(tmp_path: Path) -> None:
    intr_top = LensIntrinsics(
        lens_id=0, role="top_zenith", width=768, height=768, f=231.0, cx=383.5, cy=383.5
    )
    intr_bot = LensIntrinsics(
        lens_id=1, role="bottom_nadir", width=768, height=768, f=231.0, cx=383.5, cy=383.5
    )
    poses = [
        PoseEntry(
            frame_idx=i * 10,
            t_s=float(i) * 0.5,
            local_pos_m=(float(i) * 1.0, 0.0, 0.0),
            att_wxyz=(1.0, 0.0, 0.0, 0.0),
        )
        for i in range(5)
    ]
    pm = PoseRigManifest(
        source_manifest="manifest.json",
        enu_origin_m=(5.0, 2.0, 636.0),
        top_lens=intr_top,
        bottom_lens=intr_bot,
        top_extrinsic=LensExtrinsic(
            lens_id=0, R_cam_from_body_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        ),
        bottom_extrinsic=LensExtrinsic(
            lens_id=1, R_cam_from_body_3x3=((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
        ),
        poses=poses,
    )

    out_json = tmp_path / "path.json"
    export_path_json(pm, out_json)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))

    assert loaded["schema_version"] == "1.0"
    assert loaded["enu_origin_m"] == [5.0, 2.0, 636.0]
    assert loaded["frame_count"] == 5
    assert math.isclose(loaded["duration_s"], 2.0, abs_tol=1e-6)
    assert math.isclose(loaded["total_length_m"], 4.0, abs_tol=1e-6)
    assert len(loaded["frames"]) == 5
    ts = [f["t_s"] for f in loaded["frames"]]
    assert all(ts[i] < ts[i + 1] for i in range(len(ts) - 1))
    assert loaded["frames"][2]["frame_idx"] == 20
    assert loaded["frames"][2]["pos"] == [2.0, 0.0, 0.0]

    # frames_index.json: same poses, only for frames whose two images were extracted.
    keyframes = [
        SimpleNamespace(frame_idx=i * 10, front_path=f"front\\f{i}.jpg", rear_path=f"rear\\f{i}.jpg" if i != 3 else None)
        for i in range(5)
    ]
    export_frames_index(pm, SimpleNamespace(keyframes=keyframes), tmp_path / "frames_index.json")
    index = json.loads((tmp_path / "frames_index.json").read_text(encoding="utf-8"))
    assert [f["frame_id"] for f in index] == [0, 10, 20, 40]
    assert index[2] == {
        "frame_id": 20, "t_s": 1.0, "pos": [2.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "format": "dual_fisheye", "url_front": "front/f2.jpg", "url_rear": "rear/f2.jpg",
    }
    assert loaded["frames"][2]["quat_wxyz"] == [1.0, 0.0, 0.0, 0.0]


def test_eval_comparison_grid_and_cuda_eval(tmp_path: Path) -> None:
    h, w = 64, 64
    panels = [
        ("BEST", np.full((h, w, 3), 200, dtype=np.uint8), np.full((h, w, 3), 195, dtype=np.uint8)),
        ("MEDIAN", np.full((h, w, 3), 120, dtype=np.uint8), np.full((h, w, 3), 115, dtype=np.uint8)),
        ("WORST", np.full((h, w, 3), 50, dtype=np.uint8), np.full((h, w, 3), 90, dtype=np.uint8)),
    ]
    grid_path = tmp_path / "eval_comparison.jpg"
    build_eval_comparison_grid(panels, grid_path, header_h=24)
    assert grid_path.exists()
    img = cv2.imread(str(grid_path), cv2.IMREAD_COLOR)
    assert img is not None
    assert img.shape == (3 * (h + 24), 2 * w, 3)

    if not torch.cuda.is_available():
        return

    dev = torch.device("cuda:0")
    model = _make_small_model(sh_degree=0).to(dev)
    res = 128
    f = res * 0.3
    cx = cy = (res - 1) * 0.5
    K = torch.tensor([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=torch.float32, device=dev).unsqueeze(0)
    radial = torch.zeros((1, 4), dtype=torch.float32, device=dev)
    mask = torch.from_numpy(active_circle_mask(res, res, valid_frac=0.94)).to(device=dev, dtype=torch.bool)

    samples: dict[tuple[int, int], FisheyeFrameSample] = {}
    with torch.no_grad():
        for p in range(3):
            vm = torch.eye(4, dtype=torch.float32, device=dev)
            vm[0, 3] = -0.15 * p
            rgb, _a, _d, _m = render_fisheye(
                means=model.means,
                quats=model.activated_quats(),
                scales=model.activated_scales(),
                opacities=model.activated_opacities(),
                colors=model.colors_sh(0),
                viewmat=vm.unsqueeze(0),
                K=K,
                width=res,
                height=res,
                sh_degree=0,
                radial_coeffs=radial,
                with_ut=False,
                render_mode="RGB+ED",
            )
            samples[(p, 0)] = FisheyeFrameSample(
                kf_pos=p,
                frame_idx=p * 5,
                lens_id=0,
                rgb=rgb.clamp(0.0, 1.0),
                depth_m=torch.full((res, res), 2.5, device=dev),
                viewmat=vm.unsqueeze(0),
                K=K,
                radial=radial,
                mask=mask,
            )

    class _MiniEvalDS:
        eval_views = [(0, 0), (1, 0), (2, 0)]

        def get_view(self, kf_pos: int, lens_id: int, device: str | torch.device = "cuda:0") -> FisheyeFrameSample:
            return samples[(kf_pos, lens_id)]

    out_eval = tmp_path / "cuda_eval_comparison.jpg"
    summary = evaluate_heldout(model, _MiniEvalDS(), out_comparison_path=out_eval, active_sh_degree=0, device=dev)
    assert summary.num_views == 3
    assert summary.mean_psnr_db > 15.0
    assert 0.0 <= summary.mean_ssim <= 1.0
    assert out_eval.exists()
