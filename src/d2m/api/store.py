"""Thread-safe atomic JSON JobStore and pre-existing runs auto-importer (M7.P2.1)."""
from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable

from d2m.api.schemas import JobRecord, StageName
from d2m.api.security import resolve_safe_child, sanitize_filename

BENCHMARK_CANDIDATES: tuple[str, ...] = (
    "m6_benchmark.json",
    "m5_benchmark.json",
    "train_benchmark.json",
    "pose_benchmark.json",
)


def _finite_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".job.{uuid.uuid4().hex}.tmp"
    encoded = json.dumps(payload, indent=2, allow_nan=False)
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _discover_run_artifacts(run_dir: Path) -> dict[str, Any] | None:
    """Inspect a run directory and return resolved artifact metadata if complete."""
    scene_path: Path | None = None
    splat_path: Path | None = None
    path_json: Path | None = None

    direct_ply = run_dir / "splat.ply"
    direct_splat = run_dir / "scene.splat"
    direct_path = run_dir / "path.json"
    render_report_path = run_dir / "m6_render_report.json"

    if (direct_ply.is_file() or direct_splat.is_file()) and direct_path.is_file():
        scene_path = direct_ply if direct_ply.is_file() else direct_splat
        splat_path = direct_splat if direct_splat.is_file() else None
        path_json = direct_path
    elif render_report_path.is_file():
        report = _load_json_dict(render_report_path)
        if report is not None:
            raw_scene = report.get("scene_path")
            raw_path = report.get("path_json")
            if isinstance(raw_scene, str) and isinstance(raw_path, str):
                cand_scene = Path(raw_scene)
                cand_path = Path(raw_path)
                if cand_scene.is_file() and cand_path.is_file():
                    scene_path = cand_scene.resolve()
                    path_json = cand_path.resolve()
                    sibling_splat = scene_path.parent / "scene.splat"
                    if sibling_splat.is_file():
                        splat_path = sibling_splat.resolve()
                    elif direct_splat.is_file():
                        splat_path = direct_splat.resolve()

    if scene_path is None or path_json is None:
        return None

    benchmark_path: Path | None = None
    benchmark_data: dict[str, Any] | None = None
    for cand_name in BENCHMARK_CANDIDATES:
        cand = run_dir / cand_name
        parsed = _load_json_dict(cand)
        if parsed is not None:
            benchmark_path = cand.resolve()
            benchmark_data = parsed
            break

    render_report = _load_json_dict(render_report_path)

    dataset_name = run_dir.name
    peak_vram_mb = 0.0
    metrics: dict[str, Any] = {
        "scene_path": str(scene_path.resolve()),
        "path_json": str(path_json.resolve()),
    }
    if splat_path is not None:
        metrics["splat_path"] = str(splat_path.resolve())
    if benchmark_path is not None:
        metrics["benchmark_json"] = str(benchmark_path)

    if benchmark_data is not None:
        raw_ds = benchmark_data.get("dataset")
        if isinstance(raw_ds, str) and raw_ds.strip():
            dataset_name = raw_ds.strip()
        vram = _finite_or_none(benchmark_data.get("peak_vram_mb"))
        if vram is not None:
            peak_vram_mb = vram
        gc = benchmark_data.get("gaussian_count")
        if isinstance(gc, int) and not isinstance(gc, bool):
            metrics["gaussian_count"] = gc
        quality = benchmark_data.get("quality")
        if isinstance(quality, dict):
            psnr = _finite_or_none(quality.get("psnr_onpath_db"))
            if psnr is not None:
                metrics["psnr_onpath_db"] = psnr
        render = benchmark_data.get("render")
        if isinstance(render, dict):
            fps = _finite_or_none(render.get("fps_median"))
            if fps is not None:
                metrics["fps_median"] = fps
        stage_times = benchmark_data.get("stage_times")
        if isinstance(stage_times, dict):
            total_s = _finite_or_none(stage_times.get("total_s"))
            if total_s is not None:
                metrics["total_s"] = total_s

    if render_report is not None:
        if "gaussian_count" not in metrics:
            gc = render_report.get("gaussian_count")
            if isinstance(gc, int) and not isinstance(gc, bool):
                metrics["gaussian_count"] = gc
        vram = _finite_or_none(render_report.get("peak_vram_mb"))
        if vram is not None and vram > peak_vram_mb:
            peak_vram_mb = vram
        resolutions = render_report.get("resolutions")
        if isinstance(resolutions, dict) and "fps_median" not in metrics:
            preferred = resolutions.get("1920x1080") or resolutions.get("1280x720")
            if isinstance(preferred, dict):
                balanced = preferred.get("balanced")
                if isinstance(balanced, dict):
                    fps = _finite_or_none(balanced.get("fps_median"))
                    if fps is not None:
                        metrics["fps_median"] = fps

    return {
        "dataset_name": dataset_name,
        "peak_vram_mb": peak_vram_mb,
        "metrics": metrics,
    }


class JobStore:
    """Thread-safe persistent JSON store for pipeline jobs and imported runs."""

    def __init__(self, jobs_dir: Path) -> None:
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        with self._lock:
            for entry in sorted(self.jobs_dir.iterdir(), key=lambda p: p.name.lower()):
                if not entry.is_dir():
                    continue
                job_file = entry / "job.json"
                if not job_file.is_file():
                    continue
                try:
                    raw = json.loads(job_file.read_text(encoding="utf-8"))
                    record = JobRecord.model_validate(raw)
                except (OSError, json.JSONDecodeError, ValueError):
                    continue
                if not record.read_only and record.status == "running":
                    record.status = "failed"
                    record.error = "Interrupted by server restart; use resume to continue."
                    record.finished_ts = time.time()
                    record.updated_ts = record.finished_ts
                    for stage in record.stages:
                        if stage.status == "running":
                            stage.status = "failed"
                            stage.error = "Interrupted by server restart."
                            stage.finished_ts = record.finished_ts
                    _atomic_write_json(job_file, record.model_dump(mode="json"))
                self._jobs[record.job_id] = record

    def job_dir(self, job_id: str) -> Path:
        clean_id = sanitize_filename(job_id)
        return resolve_safe_child(self.jobs_dir, clean_id)

    def stage_dir(self, job_id: str, stage_name: StageName) -> Path:
        base = self.job_dir(job_id)
        clean_stage = sanitize_filename(stage_name)
        return resolve_safe_child(base / "stages", clean_stage)

    def log_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "worker.log"

    def save(self, job: JobRecord) -> JobRecord:
        with self._lock:
            jdir = self.job_dir(job.job_id)
            jdir.mkdir(parents=True, exist_ok=True)
            job.updated_ts = time.time()
            payload = job.model_dump(mode="json")
            _atomic_write_json(jdir / "job.json", payload)
            stored = JobRecord.model_validate(payload)
            self._jobs[stored.job_id] = stored
            return stored.model_copy(deep=True)

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            return rec.model_copy(deep=True) if rec is not None else None

    def list_jobs(self) -> list[JobRecord]:
        with self._lock:
            records = sorted(
                self._jobs.values(),
                key=lambda r: (r.created_ts, r.job_id),
                reverse=True,
            )
            return [r.model_copy(deep=True) for r in records]

    def update(self, job_id: str, mutator: Callable[[JobRecord], None]) -> JobRecord:
        with self._lock:
            current = self._jobs.get(job_id)
            if current is None:
                raise KeyError(f"Unknown job_id: '{job_id}'")
            working = current.model_copy(deep=True)
            mutator(working)
            return self.save(working)

    def append_log(self, job_id: str, line: str) -> None:
        with self._lock:
            lp = self.log_path(job_id)
            lp.parent.mkdir(parents=True, exist_ok=True)
            text = line if line.endswith("\n") else f"{line}\n"
            with lp.open("a", encoding="utf-8", errors="replace") as fh:
                fh.write(text)

    def read_log_tail(self, job_id: str, lines: int = 200) -> list[str]:
        if lines <= 0:
            return []
        with self._lock:
            lp = self.log_path(job_id)
            if not lp.is_file():
                return []
            buf: deque[str] = deque(maxlen=lines)
            with lp.open("r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    buf.append(raw.rstrip("\r\n"))
            return list(buf)

    def import_existing_runs(self, runs_dir: Path) -> list[JobRecord]:
        """Idempotently register completed runs from ``runs_dir`` as read-only jobs."""
        target = Path(runs_dir)
        if not target.exists() or not target.is_dir():
            return []

        imported: list[JobRecord] = []
        with self._lock:
            for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
                if not entry.is_dir():
                    continue
                if entry.name.startswith("."):
                    continue
                job_id = f"run-{entry.name}"
                try:
                    sanitize_filename(job_id)
                except ValueError:
                    continue
                if job_id in self._jobs:
                    continue

                info = _discover_run_artifacts(entry)
                if info is None:
                    continue

                mtime = float(entry.stat().st_mtime)
                record = JobRecord(
                    job_id=job_id,
                    dataset_name=str(info["dataset_name"]),
                    status="completed",
                    current_stage=None,
                    progress_pct=100.0,
                    created_ts=mtime,
                    updated_ts=time.time(),
                    started_ts=mtime,
                    finished_ts=mtime,
                    peak_vram_mb=float(info["peak_vram_mb"]),
                    read_only=True,
                    source_run_dir=str(entry.resolve()),
                    mock_mode=False,
                    request=None,
                    stages=[],
                    metrics=dict(info["metrics"]),
                )
                saved = self.save(record)
                imported.append(saved)
        return imported
