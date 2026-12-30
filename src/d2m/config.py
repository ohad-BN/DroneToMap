"""Runtime configuration, ASCII cache safety, and disk-space preflight helpers."""
from __future__ import annotations

import os
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CACHE_DIR = Path(r"C:\d2m_cache") if os.name == "nt" else Path.home() / "d2m_cache"
CACHE_SUBDIRS = ("tmp", "extracted", "depth", "runs", "reports")
DEFAULT_MIN_FREE_DISK_GB = 20.0


def default_cache_dir() -> Path:
    """Where recordings, models and downloads are kept; D2M_CACHE_DIR overrides it."""
    return Path(os.environ.get("D2M_CACHE_DIR") or DEFAULT_CACHE_DIR)


def _default_project_root() -> Path:
    # src/d2m/config.py -> parents[2] is DroneToMap(360MoreBetter)
    return Path(__file__).resolve().parents[2]


def is_ascii_path(path: Path | str, *, allow_spaces: bool = True, allow_parens: bool = True) -> bool:
    """Return True if *path* contains only ASCII characters (and optionally no spaces/parens)."""
    s = str(path)
    try:
        s.encode("ascii")
    except UnicodeEncodeError:
        return False
    if not allow_spaces and " " in s:
        return False
    if not allow_parens and ("(" in s or ")" in s):
        return False
    return True


def check_free_disk_gb(path: Path | str, min_gb: float = DEFAULT_MIN_FREE_DISK_GB) -> dict[str, Any]:
    """Check free disk space on the volume hosting *path*.

    Walks upward to the nearest existing ancestor if *path* does not exist yet.
    """
    target = Path(path).resolve()
    probe = target
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent

    usage = shutil.disk_usage(probe)
    gb = 1024 ** 3
    free_gb = round(usage.free / gb, 2)
    total_gb = round(usage.total / gb, 2)
    used_gb = round(usage.used / gb, 2)
    return {
        "path": str(target),
        "probe_path": str(probe),
        "free_gb": free_gb,
        "used_gb": used_gb,
        "total_gb": total_gb,
        "min_required_gb": float(min_gb),
        "ok": free_gb >= min_gb,
    }


@dataclass(frozen=True)
class D2MConfig:
    """Centralized path and safety configuration for DroneToMap(360MoreBetter)."""

    project_root: Path
    data_dir: Path
    cache_dir: Path

    @classmethod
    def from_env(cls, *, project_root: Path | None = None, strict_ascii_cache: bool = False) -> "D2MConfig":
        root = Path(project_root).resolve() if project_root is not None else _default_project_root()

        env_data = os.getenv("D2M_DATA_DIR")
        data_dir = Path(env_data).resolve() if env_data else (root.parent / "data").resolve()

        env_cache = os.getenv("D2M_CACHE_DIR")
        cache_dir = Path(env_cache) if env_cache else DEFAULT_CACHE_DIR

        if not is_ascii_path(cache_dir, allow_spaces=False, allow_parens=False):
            msg = (
                f"D2M_CACHE_DIR '{cache_dir}' contains non-ASCII characters, spaces, or parentheses; "
                "native CUDA/FFmpeg tools may fail on Windows."
            )
            if strict_ascii_cache:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

        return cls(project_root=root, data_dir=data_dir, cache_dir=cache_dir)

    def cache_subdir(self, name: str) -> Path:
        return self.cache_dir / name

    def ensure_cache_dirs(self) -> dict[str, Path]:
        """Create standard ASCII cache subdirectories if missing."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        created: dict[str, Path] = {}
        for name in CACHE_SUBDIRS:
            sub = self.cache_dir / name
            sub.mkdir(parents=True, exist_ok=True)
            created[name] = sub
        return created

    def check_disk(self, min_gb: float = DEFAULT_MIN_FREE_DISK_GB) -> dict[str, Any]:
        return check_free_disk_gb(self.cache_dir, min_gb=min_gb)
