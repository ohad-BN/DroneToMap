"""Spirula Studio as a second engine: which computers it fits, how it is started, and what it is given."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from d2m.spirula import hardware, release, train
from d2m.spirula.levels import LEVELS

DEVICES = """\
Device  Name                    Type           VRAM   UUID   Status
0   Intel(R) Graphics    integrated     7.8 G uuid:8680aa  ok
1   NVIDIA GeForce RTX 3050 6GB Laptop GPU  discrete     5.9 G uuid:de10bb  ok
2   llvmpipe (LLVM 17)   cpu   15.0 G uuid:0000cc  ok
3   Old Card   discrete   2.0 G uuid:1111dd  no bufferDeviceAddress
"""


def pretend(monkeypatch, system: str, machine: str, mac: str = "") -> None:
    monkeypatch.setattr(release.platform, "system", lambda: system)
    monkeypatch.setattr(release.platform, "machine", lambda: machine)
    monkeypatch.setattr(release.platform, "mac_ver", lambda: (mac, ("", "", ""), machine))


@pytest.mark.unit
@pytest.mark.parametrize(
    "system, machine, mac, reason",
    [
        ("Windows", "AMD64", "", None),
        ("Linux", "x86_64", "", None),
        ("Linux", "aarch64", "", None),
        ("Darwin", "arm64", "14.5", None),
        ("Darwin", "arm64", "12.7", "macOS 13 or newer"),
        ("Darwin", "x86_64", "14.5", "Apple Silicon"),
        ("Windows", "ARM64", "", "no version for Windows"),
        ("FreeBSD", "amd64", "", "no version for FreeBSD"),
    ],
)
def test_supported_systems(monkeypatch, system, machine, mac, reason):
    pretend(monkeypatch, system, machine, mac)
    said = release.unsupported_reason()
    assert said is None if reason is None else reason in said


@pytest.mark.unit
def test_cards_are_read_and_the_software_renderer_refused():
    gpus = hardware.parse_devices(DEVICES)
    assert [(g.name, g.usable) for g in gpus] == [
        ("Intel(R) Graphics", True), ("NVIDIA GeForce RTX 3050 6GB Laptop GPU", True), ("llvmpipe (LLVM 17)", False), ("Old Card", False),
    ]
    assert "stand-in" in gpus[2].problem
    assert gpus[3].problem == "no bufferDeviceAddress"


@pytest.mark.unit
def test_verdict_for_the_user(monkeypatch):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    intel, nvidia, software, old = hardware.parse_devices(DEVICES)
    assert hardware.judge([intel, nvidia], 16).level == "ok"
    assert "RTX 3050" in hardware.judge([intel, nvidia], 16).message
    assert hardware.judge([intel], 16).level == "slow"
    assert hardware.judge([nvidia], 4).level == "slow"
    nothing = hardware.judge([software, old])
    assert nothing.level == "unsupported" and "bufferDeviceAddress" in nothing.message
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    assert hardware.judge([intel], 16).level == "ok"  # Apple's processors have no separate card


class _Answer(io.BytesIO):
    headers: dict[str, str] = {}


@pytest.mark.unit
def test_install_checks_the_download(monkeypatch, tmp_path):
    pretend(monkeypatch, "Linux", "x86_64")
    monkeypatch.delenv("D2M_SPIRULA", raising=False)
    monkeypatch.setenv("D2M_CACHE_DIR", str(tmp_path))
    name = "spirula.exe" if sys.platform == "win32" else "spirula"
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as z:
        z.writestr(f"bin/{name}", b"program")
    data = packed.getvalue()
    monkeypatch.setattr(release.urllib.request, "urlopen", lambda *_a, **_k: _Answer(data))

    with pytest.raises(release.SpirulaUnavailable, match="not the published one"):
        release.install(lambda _line: None)
    assert release.program_path() is None

    good = release.Asset("spirula.zip", hashlib.sha256(data).hexdigest(), 1)
    monkeypatch.setitem(release.ASSETS, ("Linux", "x86_64"), good)
    program = release.install(lambda _line: None)
    assert program.read_bytes() == b"program" and program == release.program_path()
    assert [p.name for p in release.install_dir().parent.iterdir()] == [release.VERSION]  # nothing half-done stays


@pytest.mark.unit
def test_unzip_refuses_to_write_outside(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../outside.txt", "x")
    with pytest.raises(release.SpirulaUnavailable):
        release._unzip(archive, tmp_path / "in")
    assert not (tmp_path / "outside.txt").exists()


@pytest.mark.unit
def test_command_and_progress(monkeypatch):
    monkeypatch.delenv("D2M_SPIRULA_DEVICE", raising=False)
    command = train.train_command(Path("spirula"), Path("data"), Path("out/model"), "standard", ["--seed", "1"])
    assert command[1:3] == ["train", "360-camera"] and command[-2:] == ["--seed", "1"]
    assert command[command.index("--cap-max") + 1] == str(LEVELS["standard"].max_splats)
    line = "step  12001/50000 ( 24%)  splats 1000000  images/step: 1  [elapsed 4m02s | ETA 12m10s]  rgb_loss=0.02"
    assert train.progress_line(line) == "progress step=12001/50000 splats=1000000 eta=12m10s"
    assert train.progress_line("Loading images") is None


@pytest.mark.unit
def test_failure_says_why_and_what_to_do():
    script = "print('vk: OUT_OF_DEVICE_MEMORY'); raise SystemExit(3)"
    with pytest.raises(RuntimeError, match="(?s)exit code 3.*OUT_OF_DEVICE_MEMORY.*lower quality"):
        train.run_spirula([sys.executable, "-c", script], lambda _line: None)


@pytest.mark.unit
def test_fisheye_and_camera_conventions():
    pytest.importorskip("cv2")
    from d2m.spirula.dataset import MAX_THETA_DEG, fisheye_dirs, opengl_c2w

    rays, theta = fisheye_dirs(np.array([50.0, 100.0]), np.array([50.0, 50.0]), 100)
    np.testing.assert_allclose(rays[0], [0, 0, 1], atol=1e-12)
    assert np.degrees(theta[1]) == pytest.approx(MAX_THETA_DEG)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0)
    w2c = np.eye(4)
    w2c[:3, 3] = [0, 0, 5]
    c2w = opengl_c2w(w2c)
    np.testing.assert_allclose(c2w[:3, 3], [0, 0, -5])
    np.testing.assert_allclose(c2w[:3, 2], [0, 0, -1])  # looks along +z, so its own z points back


@pytest.mark.unit
def test_job_request_takes_its_numbers_from_the_level():
    from pydantic import ValidationError

    from d2m.api.schemas import JobCreateRequest

    job = JobCreateRequest(dataset_name="a.OSV", engine_version="spirula", spirula_quality="maximum")
    assert (job.work_res, job.iters, job.max_gaussians) == (3840, 50_000, 3_000_000)
    assert json.loads(job.model_dump_json())["spirula_quality"] == "maximum"
    with pytest.raises(ValidationError):
        JobCreateRequest(dataset_name="a.OSV", engine_version="native", work_res=3840)


@pytest.mark.unit
def test_temporary_files_go_once_the_stopped_program_lets_go(tmp_path, monkeypatch):
    from d2m.api import worker

    folder = tmp_path / "spirula_work"
    folder.mkdir()
    real, calls = worker.shutil.rmtree, []

    def held_twice(path, ignore_errors=False):
        calls.append(path)
        if len(calls) > 2:
            real(path, ignore_errors=ignore_errors)

    monkeypatch.setattr(worker.shutil, "rmtree", held_twice)
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    assert worker.remove_folder(folder) and len(calls) == 3
    folder.mkdir()
    monkeypatch.setattr(worker.shutil, "rmtree", lambda *a, **k: None)
    assert not worker.remove_folder(folder)
