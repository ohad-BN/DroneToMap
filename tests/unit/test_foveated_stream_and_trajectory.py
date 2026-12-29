"""L1/L3 unit tests for FoveatedRenderSession streaming API and TrajectoryPlayer (M6.P3)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2  # type: ignore
import numpy as np
import pytest
import torch

from d2m.foveated.camera import TrajectoryPlayer
from d2m.foveated.stream import FoveatedRenderSession
from d2m.gs.export import export_splat
from d2m.gs.init_points import GaussianModel, rgb_to_sh0


def _write_test_path_json(path: Path, n_frames: int = 6) -> Path:
    payload = {
        "schema_version": "1.0",
        "enu_origin_m": [0.0, 0.0, 0.0],
        "frame_count": n_frames,
        "duration_s": float(n_frames - 1),
        "total_length_m": float(n_frames - 1) * 1.5,
        "frames": [
            {
                "frame_idx": i * 5,
                "t_s": float(i),
                "pos": [0.0, float(i) * 1.5, 1.0],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            }
            for i in range(n_frames)
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_trajectory_from_path_json_and_playback(tmp_path: Path) -> None:
    pj = _write_test_path_json(tmp_path / "path.json", n_frames=6)
    player = TrajectoryPlayer.from_path_json(pj)
    assert player.frame_count == 6
    assert math.isclose(player.duration_s, 5.0)
    assert math.isclose(player.step_time(1.0, 1.0, speed=0.25, reverse=False), 1.25)
    assert math.isclose(player.step_time(1.0, 0.5, speed=4.0, reverse=False), 3.0)
    assert math.isclose(player.step_time(3.0, 0.5, speed=2.0, reverse=True), 2.0)

    for mode in ("fpv", "chase", "overview"):
        pose = player.pose_at(2.5, mode=mode)
        assert np.isfinite(pose.viewmat).all()
        assert math.isclose(float(np.linalg.det(pose.viewmat[:3, :3])), 1.0, abs_tol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FoveatedRenderSession test")
def test_foveated_render_session_jpeg_webp_and_telemetry(tmp_path: Path) -> None:
    n = 200
    torch.manual_seed(5)
    means = torch.randn((n, 3)) * 1.5 + torch.tensor([0.0, 6.0, 1.0])
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, 4).clone()
    scales_log = torch.log(torch.full((n, 3), 0.25))
    opa_logit = torch.full((n,), 2.0)
    sh0 = rgb_to_sh0(torch.rand((n, 3)))
    shN = torch.zeros((n, 0, 3))
    model = GaussianModel(means, quats, scales_log, opa_logit, sh0, shN, sh_degree=0)

    splat_path = tmp_path / "scene.splat"
    export_splat(model, splat_path, min_opacity=0.01)
    path_json = _write_test_path_json(tmp_path / "path.json", n_frames=6)

    with FoveatedRenderSession.from_paths(splat_path, path_json, mode="balanced", device="cuda:0") as sess:
        jpg_bytes, tel_jpg = sess.render_at_time(
            1.5, camera_mode="fpv", width=640, height=360, fmt="jpeg", quality=85
        )
        assert len(jpg_bytes) == tel_jpg["bytes_len"]
        assert tel_jpg["mode"] == "balanced"
        assert tel_jpg["fmt"] == "jpeg"
        assert tel_jpg["gpu_ms"] > 0.0
        assert tel_jpg["encode_ms"] >= 0.0
        assert tel_jpg["fps_gpu_est"] > 0.0
        assert tel_jpg["camera_mode"] == "fpv"
        dec_jpg = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert dec_jpg is not None and dec_jpg.shape == (360, 640, 3)

        pose = sess.trajectory.pose_at(2.0, mode="chase")  # type: ignore[union-attr]
        webp_bytes, tel_webp = sess.render_frame(
            pose.viewmat, width=640, height=360, mode="aggressive", show_debug_ring=True, fmt="webp", quality=80
        )
        assert len(webp_bytes) == tel_webp["bytes_len"]
        assert tel_webp["mode"] == "aggressive"
        assert tel_webp["fmt"] == "webp"
        dec_webp = cv2.imdecode(np.frombuffer(webp_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert dec_webp is not None and dec_webp.shape == (360, 640, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pick_finds_the_wall_under_the_click_and_nothing_beside_it() -> None:
    from d2m.foveated.scene import GPUSceneBuffer

    y, x = torch.meshgrid(torch.linspace(-1, 1, 60), torch.linspace(-1, 1, 60), indexing="ij")
    means = torch.stack([x, y, torch.full_like(x, 4.0)], dim=-1).reshape(-1, 3).cuda()
    n = len(means)
    quats = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(n, 4).cuda()
    scene = GPUSceneBuffer(
        means, quats, torch.full((n, 3), 0.03).cuda(), torch.full((n,), 0.95).cuda(), torch.zeros(n, 1, 3).cuda(), sh_degree=0
    )
    turn = math.radians(20)  # the camera is turned and moved, so world and camera axes differ
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = [[math.cos(turn), 0, -math.sin(turn)], [0, 1, 0], [math.sin(turn), 0, math.cos(turn)]]
    w2c[:3, 3] = -w2c[:3, :3] @ np.array([-1.0, 0.2, 0.0], dtype=np.float32)
    size = dict(width=1280, height=720, fov_deg=70.0)
    f = 640 / math.tan(math.radians(35))
    session = FoveatedRenderSession(scene, mode="off")
    for target in ([0.0, 0.0, 4.0], [0.7, -0.6, 4.0]):
        cam = w2c[:3, :3] @ np.array(target) + w2c[:3, 3]
        xy = (float((f * cam[0] / cam[2] + 640) / 1280), float((f * cam[1] / cam[2] + 360) / 720))
        hit = session.pick(w2c, xy=xy, **size)
        assert hit is not None and np.allclose(hit["point"], target, atol=0.02)
        assert math.isclose(hit["distance_m"], float(np.linalg.norm(cam)), abs_tol=0.02)
        assert hit["spread_m"] < 0.03
    assert session.pick(w2c, xy=(0.02, 0.02), **size) is None
