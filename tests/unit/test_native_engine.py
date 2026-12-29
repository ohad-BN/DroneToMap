"""The Python side of the native engine: recipe, scene and model files, and the training subprocess.

These run without a GPU or a built engine; native/tests covers the engine itself.
"""
from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from d2m.gs import native_engine
from d2m.gs.init_points import GaussianModel
from d2m.gs.native_engine import NATIVE_ITERS, NATIVE_MAX_SPLATS, read_model, recipe, train_native, write_scene
from d2m.gs.single_lens_crops import CROP_LENS_IDS

pytestmark = pytest.mark.unit

SIZE = 8


class _Dataset:
    """The attributes write_scene reads: three keyframes, the middle one held out, ten crops each."""

    def __init__(self, image_dir: Path | None) -> None:
        self._nvme_cache_dir = image_dir
        self.width = self.height = SIZE
        self.camera_radius_m = 2.5
        self.train_kf_positions = [0, 2]
        self.train_views = [(kf, crop) for kf in self.train_kf_positions for crop in range(10)]
        w2c = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
        w2c[:, 0, 3] = [0.0, -1.0, -2.0]
        self.cameras = SimpleNamespace(w2c_top=w2c, w2c_bot=w2c.copy())
        self.K = np.array([[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        self._R_crops = np.tile(np.eye(3, dtype=np.float32), (10, 1, 1))
        self._crop_masks_np = [np.ones((SIZE, SIZE), dtype=bool) for _ in range(10)]
        self.sparse_xyz = np.random.default_rng(0).normal(size=(20, 3)).astype(np.float32)
        self.sparse_rgb = np.full((20, 3), 0.5, dtype=np.float32)

    def use_half_pixel_centres(self) -> None:
        self.K[0, 2] = self.K[1, 2] = SIZE / 2


def _model(n: int = 5) -> GaussianModel:
    rng = torch.Generator().manual_seed(1)
    return GaussianModel(
        torch.randn(n, 3, generator=rng), torch.randn(n, 4, generator=rng), torch.randn(n, 3, generator=rng),
        torch.randn(n, generator=rng), torch.randn(n, 1, 3, generator=rng), torch.randn(n, 15, 3, generator=rng),
        sh_degree=3,
    )


def _model_bytes(splats: int, lenses: int) -> bytes:
    """A model file as Trainer::save in native/src/train/trainer.cpp writes it."""
    floats = np.arange(splats * (11 + 48) + lenses * (12 + 6), dtype="<f4")
    return b"D2MMDL01" + struct.pack("<iiff", splats, lenses, 12.5, 640.0) + floats.tobytes()


def test_recipe_scales_with_the_run_and_reaches_the_splat_cap() -> None:
    settings = recipe(NATIVE_ITERS, NATIVE_MAX_SPLATS, 1500)
    assert settings["iters"] == NATIVE_ITERS + 1500
    assert settings["prune_at"] == NATIVE_ITERS
    assert settings["refine_start"] < settings["refine_stop"] < settings["prune_at"]
    refinements = (settings["refine_stop"] - settings["refine_start"]) / settings["refine_every"]
    assert 80_000 * settings["growth"] ** refinements >= NATIVE_MAX_SPLATS
    assert recipe(47_000, NATIVE_MAX_SPLATS, 0)["prune_at"] == 0
    assert recipe(8_000, NATIVE_MAX_SPLATS, 0)["growth"] > settings["growth"]  # a short run has to grow faster


@pytest.mark.parametrize("iters", [1, 10, 100])
def test_recipe_is_usable_for_very_short_runs(iters: int) -> None:
    settings = recipe(iters, 1000, 0)
    assert settings["sh_ramp"] >= 1
    assert settings["growth"] >= 1.05


def test_scene_file_holds_what_the_engine_expects(tmp_path: Path) -> None:
    data, model = _Dataset(tmp_path / "crops"), _model()
    scene = tmp_path / "scene.bin"
    write_scene(scene, data, model, importance_sampling=False)
    with open(scene, "rb") as f:
        assert f.read(8) == b"D2MSCN01"
        assert np.fromfile(f, "<i4", 2).tolist() == [SIZE, SIZE]
        # The engine puts pixel centres at i + 0.5, so the principal point is half the image.
        assert np.fromfile(f, "<f4", 5).tolist() == [4.0, 4.0, SIZE / 2, SIZE / 2, 2.5]
        crops = int(np.fromfile(f, "<i4", 1)[0])
        np.testing.assert_array_equal(np.fromfile(f, "<f4", crops * 9).reshape(-1, 3, 3), data._R_crops)
        assert np.fromfile(f, "u1", crops * SIZE * SIZE).all()
        lenses = int(np.fromfile(f, "<i4", 1)[0])
        assert lenses == 4  # two training keyframes, two lenses each
        assert np.fromfile(f, "<f4", lenses * 12).reshape(-1, 12)[:, 9].tolist() == [0.0, 0.0, -2.0, -2.0]
        views = np.fromfile(f, native_engine._VIEW, int(np.fromfile(f, "<i4", 1)[0]))
        assert [(int(v["keyframe"]), int(v["crop"])) for v in views] == data.train_views
        for v in views:
            assert v["lens"] == 2 * [0, 2].index(v["keyframe"]) + CROP_LENS_IDS[int(v["crop"])]
        np.testing.assert_allclose(views["weight"], 1.0, rtol=1e-6)
        centres = np.fromfile(f, "<f4", 3 * int(np.fromfile(f, "<i4", 1)[0])).reshape(-1, 3)
        np.testing.assert_allclose(centres, [[0, 0, 0], [2, 0, 0]], atol=1e-6)
        n = int(np.fromfile(f, "<i4", 1)[0])
        geometry = np.fromfile(f, "<f4", n * 11).reshape(n, 11)
        np.testing.assert_allclose(geometry[:, :3], model.means.detach().numpy())
        np.testing.assert_allclose(geometry[:, 10], model.opacities.detach().numpy())
        colour = np.fromfile(f, "<f4", n * 48).reshape(n, 16, 3)
        np.testing.assert_allclose(colour[:, 1:], model.shN.detach().numpy())
        folder = f.read(int(np.fromfile(f, "<i4", 1)[0]))
        assert folder.endswith(b"/crops") and b"\\" not in folder
        assert f.read() == b""


def test_scene_needs_a_crop_folder(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="nvme_cache_dir"):
        write_scene(tmp_path / "scene.bin", _Dataset(None), _model())


def test_reads_back_a_model(tmp_path: Path) -> None:
    path = tmp_path / "model.bin"
    path.write_bytes(_model_bytes(splats=3, lenses=4))
    model, exposure, pose, seconds, memory = read_model(path, _Dataset(tmp_path), "cpu")
    assert (seconds, memory) == (12.5, 640.0)
    assert model.num_gaussians == 3
    geometry = np.arange(33, dtype=np.float32).reshape(3, 11)
    np.testing.assert_array_equal(model.means.detach().numpy(), geometry[:, :3])
    np.testing.assert_array_equal(model.opacities.detach().numpy(), geometry[:, 10])
    assert exposure["exp_a"].shape == (4, 3, 3) and exposure["exp_b"].shape == (4, 3)
    assert pose["deltas"].shape == (4, 6)
    assert list(pose["key_to_idx"]) == [(0, 0), (0, 1), (2, 0), (2, 1)]


def test_rejects_foreign_and_mismatched_models(tmp_path: Path) -> None:
    path = tmp_path / "model.bin"
    path.write_bytes(b"SOMETHING ELSE")
    with pytest.raises(ValueError, match="not a model"):
        read_model(path, _Dataset(tmp_path), "cpu")
    path.write_bytes(_model_bytes(splats=3, lenses=2))
    with pytest.raises(ValueError, match="2 lens images"):
        read_model(path, _Dataset(tmp_path), "cpu")


@pytest.fixture
def fake_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Replaces d2m.exe by a script with the same command line, output and exit code."""

    def install(body: str) -> None:
        script = tmp_path / "engine.py"
        script.write_text("import sys\nargs = sys.argv[1:]\n" + body, encoding="utf-8")
        real = subprocess.Popen
        monkeypatch.setattr(native_engine, "engine_path", lambda: script)
        monkeypatch.setattr(
            native_engine.subprocess, "Popen", lambda command, **kw: real([sys.executable, *command], **kw)
        )

    return install


def test_training_passes_settings_and_reports_the_result(tmp_path: Path, fake_engine) -> None:
    (tmp_path / "result.bin").write_bytes(_model_bytes(splats=7, lenses=4))
    fake_engine(
        "import shutil\n"
        "assert args[0] == 'train' and args[3:] == ['--seed', '42', '--iters', '1000'], args\n"
        "print('progress step=500/1000 splats=30 loss=0.5000 recycled=2')\n"
        "print('progress step=1000/1000 splats=40 loss=0.2500 recycled=9')\n"
        f"shutil.copy({str(tmp_path / 'result.bin')!r}, args[2])\n"
    )
    lines: list[str] = []
    out = tmp_path / "run"
    result = train_native(
        _Dataset(tmp_path), out, {"iters": 1000}, sky_shell_points=0, importance_sampling=False, device="cpu",
        on_line=lines.append,
    )
    assert (result.train_loss_start, result.train_loss_end) == (0.5, 0.25)
    assert (result.total_iters, result.final_gaussians, result.mcmc_relocated_total) == (1000, 7, 9)
    assert (result.train_time_s, result.peak_vram_mb) == (12.5, 640.0)
    assert len(lines) == 2
    assert list(out.iterdir()) == []  # the exchange files are gone


def test_training_failure_shows_the_engine_message(tmp_path: Path, fake_engine) -> None:
    fake_engine("print('error: out of memory')\nsys.exit(3)\n")
    with pytest.raises(RuntimeError, match=r"exit code 3(.|\n)*out of memory"):
        train_native(_Dataset(tmp_path), tmp_path / "run", importance_sampling=False, device="cpu")


def test_training_needs_an_engine_and_landmarks(tmp_path: Path, fake_engine, monkeypatch) -> None:
    fake_engine("")
    data = _Dataset(tmp_path)
    data.sparse_xyz = None
    with pytest.raises(ValueError, match="landmarks"):
        train_native(data, tmp_path / "run", device="cpu")
    monkeypatch.undo()
    monkeypatch.setenv("D2M_NATIVE_BUILD", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="build.ps1"):
        train_native(data, tmp_path / "run", device="cpu")
