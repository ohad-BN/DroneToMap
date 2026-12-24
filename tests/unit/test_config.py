"""Unit tests for d2m.config (M0.P1.2)."""
from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from d2m.config import (
    CACHE_SUBDIRS,
    DEFAULT_CACHE_DIR,
    D2MConfig,
    check_free_disk_gb,
    is_ascii_path,
)


@pytest.mark.unit
def test_is_ascii_path_accepts_clean_windows_path() -> None:
    assert is_ascii_path(r"C:\d2m_cache\venv", allow_spaces=False, allow_parens=False) is True


@pytest.mark.unit
def test_is_ascii_path_rejects_hebrew() -> None:
    assert is_ascii_path(r"C:\Users\ohadb\Desktop\קורסים\מונחה עצמים") is False


@pytest.mark.unit
def test_is_ascii_path_spaces_and_parens_flags() -> None:
    assert is_ascii_path(r"C:\Program Files\App", allow_spaces=True) is True
    assert is_ascii_path(r"C:\Program Files\App", allow_spaces=False) is False
    assert is_ascii_path(r"C:\DroneToMap(360MoreBetter)", allow_parens=True) is True
    assert is_ascii_path(r"C:\DroneToMap(360MoreBetter)", allow_parens=False) is False


@pytest.mark.unit
def test_check_free_disk_gb_reports_valid_fields(tmp_path: Path) -> None:
    nested = tmp_path / "does_not_exist_yet" / "sub"
    report = check_free_disk_gb(nested, min_gb=0.001)
    assert report["ok"] is True
    assert report["free_gb"] > 0.0
    assert report["total_gb"] >= report["free_gb"]
    assert Path(report["probe_path"]).exists()


@pytest.mark.unit
def test_check_free_disk_gb_flags_impossible_requirement(tmp_path: Path) -> None:
    report = check_free_disk_gb(tmp_path, min_gb=1e9)
    assert report["ok"] is False


@pytest.mark.unit
def test_config_from_env_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("D2M_CACHE_DIR", raising=False)
    monkeypatch.delenv("D2M_DATA_DIR", raising=False)
    cfg = D2MConfig.from_env(project_root=tmp_path / "proj")
    assert cfg.cache_dir == DEFAULT_CACHE_DIR
    assert cfg.data_dir == (tmp_path / "data").resolve()


@pytest.mark.unit
def test_config_from_env_strict_rejects_non_ascii(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("D2M_CACHE_DIR", r"C:\tmp\קורסים")
    with pytest.raises(ValueError, match="non-ASCII"):
        D2MConfig.from_env(project_root=tmp_path, strict_ascii_cache=True)


@pytest.mark.unit
def test_config_from_env_warns_non_ascii_when_not_strict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("D2M_CACHE_DIR", r"C:\tmp\DroneToMap(360)")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        D2MConfig.from_env(project_root=tmp_path, strict_ascii_cache=False)
    assert len(caught) == 1
    assert "D2M_CACHE_DIR" in str(caught[0].message)


@pytest.mark.unit
def test_ensure_cache_dirs_creates_expected_subdirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cache = tmp_path / "d2m_cache"
    monkeypatch.setenv("D2M_CACHE_DIR", str(cache))
    cfg = D2MConfig.from_env(project_root=tmp_path)
    created = cfg.ensure_cache_dirs()
    assert set(created.keys()) == set(CACHE_SUBDIRS)
    for sub in created.values():
        assert sub.is_dir()
