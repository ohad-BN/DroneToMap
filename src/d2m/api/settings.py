"""Configuration settings for the DroneToMap FastAPI service (M7)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _parse_cors_origins(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return list(DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins if origins else list(DEFAULT_CORS_ORIGINS)


@dataclass
class APISettings:
    """Runtime paths and limits for the FastAPI backend."""

    repo_root: Path = field(default_factory=_default_repo_root)
    cache_dir: Path = field(default_factory=lambda: Path(r"C:\d2m_cache"))
    data_dir: Path | None = None
    uploads_dir: Path | None = None
    jobs_dir: Path | None = None
    runs_dir: Path | None = None
    cors_origins: list[str] = field(default_factory=lambda: list(DEFAULT_CORS_ORIGINS))
    upload_chunk_bytes: int = 1024 * 1024  # 1 MiB
    max_upload_bytes: int = 30 * 1024 ** 3  # 30 GiB
    ffprobe_bin: str = "ffprobe"
    ws_poll_interval_s: float = 0.25

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root)
        self.cache_dir = Path(self.cache_dir)
        if self.data_dir is None:
            self.data_dir = self.repo_root.parent / "data"
        else:
            self.data_dir = Path(self.data_dir)
        if self.uploads_dir is None:
            self.uploads_dir = self.cache_dir / "uploads"
        else:
            self.uploads_dir = Path(self.uploads_dir)
        if self.jobs_dir is None:
            self.jobs_dir = self.cache_dir / "jobs"
        else:
            self.jobs_dir = Path(self.jobs_dir)
        if self.runs_dir is None:
            self.runs_dir = self.cache_dir / "runs"
        else:
            self.runs_dir = Path(self.runs_dir)

    @classmethod
    def from_env(cls) -> "APISettings":
        """Build settings from ``D2M_*`` environment variables with safe defaults."""
        repo_root = _default_repo_root()
        cache_dir = Path(os.environ.get("D2M_CACHE_DIR", r"C:\d2m_cache"))
        data_raw = os.environ.get("D2M_DATA_DIR")
        uploads_raw = os.environ.get("D2M_UPLOADS_DIR")
        jobs_raw = os.environ.get("D2M_JOBS_DIR")
        runs_raw = os.environ.get("D2M_RUNS_DIR")
        return cls(
            repo_root=repo_root,
            cache_dir=cache_dir,
            data_dir=Path(data_raw) if data_raw else repo_root.parent / "data",
            uploads_dir=Path(uploads_raw) if uploads_raw else cache_dir / "uploads",
            jobs_dir=Path(jobs_raw) if jobs_raw else cache_dir / "jobs",
            runs_dir=Path(runs_raw) if runs_raw else cache_dir / "runs",
            cors_origins=_parse_cors_origins(os.environ.get("D2M_CORS_ORIGINS")),
            ffprobe_bin=os.environ.get("D2M_FFPROBE_BIN", "ffprobe"),
        )

    def ensure_dirs(self) -> None:
        """Create writable ASCII-safe runtime directories if they do not exist."""
        for directory in (self.uploads_dir, self.jobs_dir, self.runs_dir):
            assert directory is not None
            directory.mkdir(parents=True, exist_ok=True)
