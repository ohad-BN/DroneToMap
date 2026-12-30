"""Factory lens calibration: .OSV parsing, exact lens mapping and use by the crop dataset."""
from __future__ import annotations

import struct

import numpy as np
import pytest
import torch

from d2m.osv.factory_calib import parse_factory_calibration
from d2m.osv.schema import CameraCalibrationInfo, FactoryLensParams
from d2m.pose.factory_lens import FactoryLens
from d2m.pose.rig import project_kb
from d2m.pose.schema import LensIntrinsics

TOP = FactoryLensParams(
    width=3840, height=3840, fx=1036.43, fy=1036.74, cx=1925.3, cy=1922.45,
    k=(0.0869294, -0.0387288, 0.0240987, -0.0098428, 0.0012190), p=(-0.0014284, -0.0005848),
)
BOTTOM = FactoryLensParams(
    width=3840, height=3840, fx=1043.49, fy=1043.51, cx=1915.0, cy=1921.64,
    k=(0.0849807, -0.0375008, 0.0236286, -0.0098054, 0.0012199), p=(-0.0002614, 0.0002482),
)


def _varint(n: int) -> bytes:
    out = b""
    while True:
        out += bytes([(n & 0x7F) | (0x80 if n > 0x7F else 0)])
        n >>= 7
        if not n:
            return out


def _msg(field: int, body: bytes) -> bytes:
    return _varint(field << 3 | 2) + _varint(len(body)) + body


def _f32(field: int, value: float) -> bytes:
    return _varint(field << 3 | 5) + struct.pack("<f", value)


def _entry(lens: FactoryLensParams) -> bytes:
    body = b"".join(_f32(i, v) for i, v in enumerate((lens.fx, lens.fy, lens.cx, lens.cy), start=1))
    body += b"".join(_f32(i, v) for i, v in zip((5, 6, 7, 8, 15), lens.k))
    body += _f32(10, lens.width) + _f32(11, lens.height)
    return body + _msg(20, struct.pack("<2f", *lens.p))


def _packet(top: FactoryLensParams, bottom: FactoryLensParams) -> bytes:
    return _msg(1, b"\x08\x01") + _msg(2, _msg(5, _msg(3, _entry(bottom)) + _msg(4, _entry(top))))


def _rays(max_theta_deg: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    theta = np.radians(rng.uniform(0.5, max_theta_deg, 500))
    phi = rng.uniform(0.0, 2.0 * np.pi, 500)
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=1)


def _factory_project(lens: FactoryLensParams, rays: np.ndarray, width: int) -> np.ndarray:
    """Independent forward implementation of the documented factory model."""
    r = np.hypot(rays[:, 0], rays[:, 1])
    th = np.arctan2(r, rays[:, 2])
    td = th * (1 + sum(k * th ** (2 * i + 2) for i, k in enumerate(lens.k)))
    x, y = td * rays[:, 0] / r, td * rays[:, 1] / r
    p1, p2 = lens.p
    xd = x + 2 * p1 * x * y + p2 * (x * x + y * y + 2 * x * x)
    yd = y + p1 * (x * x + y * y + 2 * y * y) + 2 * p2 * x * y
    uv = np.stack([lens.fx * xd + lens.cx, lens.fy * yd + lens.cy], axis=1)
    return (uv + 0.5) * width / lens.width - 0.5


def test_parse_assigns_master_to_top_and_slave_to_bottom() -> None:
    parsed = parse_factory_calibration(_packet(TOP, BOTTOM))
    assert parsed is not None
    for got, want in zip(parsed, (TOP, BOTTOM)):
        assert got.fx == pytest.approx(want.fx, rel=1e-6)
        assert got.cx == pytest.approx(want.cx, rel=1e-6)
        assert got.k == pytest.approx(want.k, rel=1e-6)
        assert got.p == pytest.approx(want.p, rel=1e-6)


def test_parse_rejects_damaged_or_implausible_packets() -> None:
    good = _packet(TOP, BOTTOM)
    assert parse_factory_calibration(b"") is None
    assert parse_factory_calibration(good[: len(good) // 2]) is None
    assert parse_factory_calibration(_packet(TOP.model_copy(update={"fx": 300.0, "fy": 300.0}), BOTTOM)) is None


@pytest.mark.parametrize("lens", [TOP, BOTTOM])
@pytest.mark.parametrize("width", [1024, 3840])
def test_ideal_lens_plus_mapping_reproduces_factory_model(lens: FactoryLensParams, width: int) -> None:
    fl = FactoryLens(lens)
    rays = _rays(95.0)
    ideal, _, _ = project_kb(torch.from_numpy(rays), **fl.base_intrinsics(width))
    raw = np.stack(fl.ideal_to_raw(ideal[:, 0].numpy(), ideal[:, 1].numpy(), width), axis=1)
    np.testing.assert_allclose(raw, _factory_project(lens, rays, width), atol=1e-3)
    back = np.stack(fl.raw_to_ideal(raw[:, 0], raw[:, 1], width), axis=1)
    np.testing.assert_allclose(back, ideal.numpy(), atol=1e-3)
    # Consumers that ignore the mapping stay within a few pixels of the truth.
    assert np.linalg.norm(raw - ideal.numpy(), axis=1).max() < 4.0 * width / 1024


def test_schemas_accept_old_and_new_payloads() -> None:
    old = LensIntrinsics(lens_id=0, role="top_zenith", width=1024, height=1024, f=277.0, cx=511.5, cy=511.5)
    assert old.factory is None
    new = old.model_copy(update={"factory": TOP})
    assert LensIntrinsics.model_validate_json(new.model_dump_json()).factory == TOP
    assert CameraCalibrationInfo.model_validate({"source": "uncalibrated"}).top is None


def test_crops_sample_the_factory_model(tmp_path) -> None:
    """Paint raw frames as a smooth function of the true ray; every crop pixel must return its own ray's colour."""
    pytest.importorskip("gsplat")
    import json

    import cv2

    from d2m.gs.single_lens_crops import CROP_LENS_IDS, StreamingSingleLensCropDataset
    from d2m.pose.rig import unproject_kb
    from tests.unit.test_single_lens_crops import _write_synth_dual_fisheye

    res = 512
    m_path, p_path = _write_synth_dual_fisheye(tmp_path, raw_res=res)

    def paint(rays: np.ndarray) -> np.ndarray:
        return (127.5 + 100.0 * np.sin(9.0 * rays)).clip(0, 255)

    lenses = (FactoryLens(TOP), FactoryLens(BOTTOM))
    vv, uu = np.mgrid[0:res, 0:res].astype(np.float64)
    for folder, lens in zip(("front", "rear"), lenses):
        ideal = np.stack(lens.raw_to_ideal(uu, vv, res), axis=-1)
        rays = unproject_kb(torch.from_numpy(ideal), **lens.base_intrinsics(res), n_iters=20).numpy()
        img = np.nan_to_num(paint(rays)).astype(np.uint8)
        for path in (m_path.parent / folder).glob("*"):
            cv2.imwrite(str(path), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 100])

    def worst_error(with_factory: bool) -> float:
        d = json.loads(p_path.read_text(encoding="utf-8"))
        for key, lens in zip(("top_lens", "bottom_lens"), lenses):
            d[key].update(lens.base_intrinsics(res), width=res, height=res)
            d[key]["factory"] = lens.params.model_dump() if with_factory else None
        p_path.write_text(json.dumps(d), encoding="utf-8")
        ds = StreamingSingleLensCropDataset(m_path, None, p_path, work_res=128, use_drone_mask=False)
        k_inv = np.linalg.inv(ds.K)
        px = np.stack(np.broadcast_arrays(*np.meshgrid(np.arange(128), np.arange(128)), 1.0), axis=-1)
        rays_crop = px @ k_inv.T
        rays_crop /= np.linalg.norm(rays_crop, axis=-1, keepdims=True)
        errs = []
        for cid in range(10):
            got = ds.get_view(0, cid, device="cpu").rgb.numpy() * 255.0
            mask = ds._crop_masks_np[cid]
            errs.append(np.abs(got - paint(rays_crop @ ds._R_crops[cid]))[mask].mean())
        assert set(CROP_LENS_IDS) == {0, 1}
        return float(max(errs))

    exact, approx = worst_error(True), worst_error(False)
    assert exact < 1.5  # 8-bit, JPEG and interpolation noise
    assert approx > 1.3 * exact


def test_ba_solves_lens_offset_with_calibrated_lenses() -> None:
    from d2m.pose.ba import run_joint_bundle_adjustment
    from d2m.pose.rig import default_bottom_nadir_R_cam_from_body, default_top_zenith_R_cam_from_body, so3_exp

    rng = np.random.default_rng(5)
    r_top, r_bot = default_top_zenith_R_cam_from_body(), default_bottom_nadir_R_cam_from_body()
    offset = np.array([0.02, -0.01, -0.06])
    intr = {"f": 277.0, "cx": 511.5, "cy": 511.5, "k1": 0.068, "k2": -0.004, "k3": -0.003, "k4": 0.0}
    r_wb = np.stack([
        so3_exp(torch.tensor([0.5 * np.sin(i), 0.4 * np.cos(2 * i), 0.4 * i], dtype=torch.float64)).numpy() for i in range(10)
    ])
    t_wb = np.column_stack([np.linspace(0, 2, 10), np.sin(np.arange(10.0)) * 0.5, np.cos(np.arange(10.0)) * 0.3])
    pts = rng.uniform(-4.0, 4.0, (160, 3)) + np.array([1.0, 0.0, 0.0])
    tracks, kept = [], []
    for x_w in pts:
        obs = []
        for i in range(10):
            x_b = r_wb[i].T @ (x_w - t_wb[i])
            for lid, (r_cb, t_cb) in enumerate(((r_top, np.zeros(3)), (r_bot, offset))):
                x_c = r_cb @ x_b + t_cb
                if np.linalg.norm(x_c) > 0.8 and x_c[2] > 0.1:
                    uv, _, _ = project_kb(torch.from_numpy(x_c), **intr)
                    obs.append((i, lid, float(uv[0]), float(uv[1])))
        if len(obs) >= 4:
            tracks.append(obs)
            kept.append(x_w)
    out = run_joint_bundle_adjustment(
        r_wb, t_wb, r_top, r_bot, np.array(kept) + rng.normal(0, 0.02, (len(kept), 3)), tracks, intr,
        optimize_intrinsics=False, device="cpu", stage_a_iters=20, lm_iters=25,
        lambda_rot=0.0, lambda_xy=0.02, lambda_z=0.02,
    )
    # The solver keeps a soft pull of the offset towards zero, strong for a scene this small.
    assert np.linalg.norm(out["t_cb_bot"] - offset) < 0.5 * np.linalg.norm(offset)
    assert out["intrinsics_top"] == pytest.approx(intr)
