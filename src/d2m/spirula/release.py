"""Fetches the official Spirula Studio release for this computer and says where its program is."""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from d2m.config import default_cache_dir

VERSION = "2026.12.30"
PROJECT_URL = "https://github.com/harry7557558/spirula-studio"
MIN_MACOS = 13


@dataclass(frozen=True)
class Asset:
    name: str
    sha256: str
    size_mb: int

    @property
    def url(self) -> str:
        return f"{PROJECT_URL}/releases/download/v{VERSION}/{self.name}"


# Checksums as published with the release. A new version needs new ones, and a test run: its options may change.
ASSETS: dict[tuple[str, str], Asset] = {
    ("Windows", "x86_64"): Asset(
        f"spirula-{VERSION}-windows-vulkan-x86_64.zip", "a30e5b9acdc11027516f3041799c8f7107d5db044ba037a3910d90bfe770c7d9", 91
    ),
    ("Linux", "x86_64"): Asset(
        f"spirula-{VERSION}-ubuntu-vulkan-x86_64.zip", "84c57637e70d3f81d2f924049827defb4b9ef76a5b4df1b774b27c5d97b0c95f", 85
    ),
    ("Linux", "arm64"): Asset(
        f"spirula-{VERSION}-ubuntu-vulkan-arm64.zip", "3d310172a304ca5368087a339cf4afa29b9bf64baa6a33254c416c5dec4e4546", 84
    ),
    ("Darwin", "arm64"): Asset(
        f"spirula-{VERSION}-macos-vulkan-arm64.dmg", "594f15c0ea53d895ec5869a04720e6462d93390ca1fcf33d4b561c420eb5ec69", 90
    ),
}


class SpirulaUnavailable(RuntimeError):
    """Spirula cannot run here. The message is written for the person using the program."""


def _machine() -> str:
    name = platform.machine().lower()
    return {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(name, name)


def unsupported_reason() -> str | None:
    """Why no release fits this operating system, or None if one does."""
    system, machine = platform.system(), _machine()
    if system == "Darwin":
        if machine != "arm64":
            return "This Mac has an Intel processor. Spirula Studio needs an Apple Silicon Mac (M1 or newer)."
        version = platform.mac_ver()[0]
        if version and int(version.split(".")[0]) < MIN_MACOS:
            return f"This Mac runs macOS {version}. Spirula Studio needs macOS {MIN_MACOS} or newer."
    if (system, machine) not in ASSETS:
        return f"Spirula Studio has no version for {system or 'this system'} on a {machine or 'unknown'} processor."
    return None


def install_dir() -> Path:
    return default_cache_dir() / "spirula" / VERSION


def program_path() -> Path | None:
    """The installed program, or None. D2M_SPIRULA names another copy, such as one built from source."""
    chosen = os.environ.get("D2M_SPIRULA")
    if chosen:
        return Path(chosen) if Path(chosen).is_file() else None
    name = "spirula.exe" if os.name == "nt" else "spirula"
    for path in sorted(install_dir().rglob("*")) if install_dir().is_dir() else []:
        if path.name.lower() == name and path.is_file():
            return path
    if platform.system() == "Darwin" and install_dir().is_dir():
        # An app bundle holds one program, whatever it is called.
        for path in sorted(install_dir().glob("*.app/Contents/MacOS/*")):
            if path.is_file():
                return path
    return None


def _download(asset: Asset, target: Path, on_line: Callable[[str], None]) -> None:
    digest, done, shown = hashlib.sha256(), 0, -1
    request = urllib.request.Request(asset.url, headers={"User-Agent": "d2m-setup"})
    with urllib.request.urlopen(request, timeout=60) as response, target.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        while block := response.read(1 << 20):
            out.write(block)
            digest.update(block)
            done += len(block)
            if total and done * 10 // total > shown:
                shown = done * 10 // total
                on_line(f"Downloading Spirula Studio: {shown * 10}%")
    if digest.hexdigest() != asset.sha256:
        raise SpirulaUnavailable("The downloaded Spirula Studio file is not the published one. Nothing was installed; try again.")


def _unzip(archive: Path, target: Path) -> None:
    root = target.resolve()
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if not (root / item.filename).resolve().is_relative_to(root):
                raise SpirulaUnavailable(f"Unexpected path in {archive.name}: {item.filename}")
        z.extractall(target)


def _copy_from_dmg(image: Path, target: Path) -> None:
    mount = Path(tempfile.mkdtemp(prefix="d2m_spirula_"))
    subprocess.run(["hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint", str(mount), str(image)], check=True, capture_output=True)
    try:
        apps = list(mount.glob("*.app"))
        if not apps:
            raise SpirulaUnavailable("The Spirula Studio disk image holds no application.")
        # ditto keeps the signature, without which Apple Silicon refuses to run a program.
        subprocess.run(["ditto", str(apps[0]), str(target / apps[0].name)], check=True, capture_output=True)
    finally:
        subprocess.run(["hdiutil", "detach", str(mount), "-force"], check=False, capture_output=True)
        shutil.rmtree(mount, ignore_errors=True)


def install(on_line: Callable[[str], None] = print) -> Path:
    """Download, verify and unpack the release unless it is there already; returns the program's path."""
    ready = program_path()
    if ready is not None:
        return ready
    if os.environ.get("D2M_SPIRULA"):
        raise SpirulaUnavailable(f"D2M_SPIRULA points to {os.environ['D2M_SPIRULA']}, which does not exist.")
    reason = unsupported_reason()
    if reason:
        raise SpirulaUnavailable(reason)
    asset = ASSETS[(platform.system(), _machine())]
    home = install_dir().parent
    home.mkdir(parents=True, exist_ok=True)
    # Unpacked beside the final folder and renamed at the end, so that a broken download is never taken for an install.
    work = Path(tempfile.mkdtemp(prefix="installing_", dir=home))
    try:
        archive, unpacked = work / asset.name, work / "program"
        unpacked.mkdir()
        on_line(f"Downloading Spirula Studio {VERSION} ({asset.size_mb} MB) from {PROJECT_URL}")
        try:
            _download(asset, archive, on_line)
        except OSError as exc:
            raise SpirulaUnavailable(f"Spirula Studio could not be downloaded ({exc}). Check the internet connection and try again.") from exc
        if archive.suffix == ".dmg":
            _copy_from_dmg(archive, unpacked)
        else:
            _unzip(archive, unpacked)
        if install_dir().exists():
            shutil.rmtree(install_dir())
        unpacked.rename(install_dir())
    finally:
        shutil.rmtree(work, ignore_errors=True)
    program = program_path()
    if program is None:
        raise SpirulaUnavailable("The Spirula Studio download holds no program.")
    if os.name != "nt":
        program.chmod(program.stat().st_mode | 0o755)
    on_line(f"Spirula Studio is installed: {program}")
    return program
