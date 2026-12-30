"""Job CRUD, logs, cancel/resume, HTTP 206 Range artifacts, compare/e6 & WS telemetry (M7.P3)."""
from __future__ import annotations

import asyncio
import mimetypes
import re
from pathlib import Path
from typing import Any, Iterator

from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import StreamingResponse

from d2m.api.schemas import ArtifactItem, JobCreateRequest, JobLogsResponse, JobRecord
from d2m.api.security import PathSecurityError, reject_nan_json, sanitize_filename
from d2m.api.settings import APISettings
from d2m.api.store import BENCHMARK_CANDIDATES, JobStore
from d2m.api.tiers import detect_host_ram_mb
from d2m.api.worker import TERMINAL_STATUSES, JobOrchestrator
from d2m.bench.compare import E6_FIXTURE, compare_records
from d2m.bench.schema import load_benchmark
from d2m.gs.native_paths import engine_path
from d2m.spirula.hardware import check as spirula_check
from d2m.vram import vram_snapshot

router = APIRouter(prefix="/api/jobs", tags=["jobs"])

ALLOWED_ARTIFACT_EXTS: frozenset[str] = frozenset(
    {".ply", ".splat", ".json", ".bin", ".jpg", ".jpeg", ".png", ".csv", ".log"}
)
_ARTIFACT_STAGE_PRIORITY: tuple[str, ...] = (
    "render_bench",
    "blindspots",
    "train",
    "pose",
    "depth",
    "extract",
)
_RANGE_HEADER_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_STREAM_CHUNK_BYTES = 256 * 1024

_CONTENT_TYPE_MAP: dict[str, str] = {
    ".ply": "application/octet-stream",
    ".splat": "application/octet-stream",
    ".json": "application/json",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".csv": "text/csv; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
}


def _content_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _CONTENT_TYPE_MAP:
        return _CONTENT_TYPE_MAP[ext]
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def _require_job(store: JobStore, job_id: str) -> JobRecord:
    try:
        clean_id = sanitize_filename(job_id)
    except PathSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    job = store.get(clean_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{clean_id}' not found.")
    return job


def _register_dir_artifacts(target: Path, out: dict[str, Path]) -> None:
    if not target.exists() or not target.is_dir():
        return
    for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        if entry.suffix.lower() not in ALLOWED_ARTIFACT_EXTS:
            continue
        if entry.name not in out:
            out[entry.name] = entry.resolve()


def collect_job_artifacts(store: JobStore, job: JobRecord) -> dict[str, Path]:
    """Return an allowlisted ``{artifact_name: resolved_path}`` mapping for a job."""
    artifacts: dict[str, Path] = {}
    if job.read_only and job.source_run_dir:
        _register_dir_artifacts(Path(job.source_run_dir), artifacts)
        # Expose referenced scene/path/benchmark aliases (e.g. M6 run referencing M5 ply/path.json)
        scene_raw = job.metrics.get("scene_path")
        if isinstance(scene_raw, str):
            p = Path(scene_raw)
            if p.is_file() and p.suffix.lower() == ".ply" and "splat.ply" not in artifacts:
                artifacts["splat.ply"] = p.resolve()
        splat_raw = job.metrics.get("splat_path")
        if isinstance(splat_raw, str):
            p = Path(splat_raw)
            if p.is_file() and "scene.splat" not in artifacts:
                artifacts["scene.splat"] = p.resolve()
        path_raw = job.metrics.get("path_json")
        if isinstance(path_raw, str):
            p = Path(path_raw)
            if p.is_file() and "path.json" not in artifacts:
                artifacts["path.json"] = p.resolve()
        bench_raw = job.metrics.get("benchmark_json")
        if isinstance(bench_raw, str):
            p = Path(bench_raw)
            if p.is_file() and p.suffix.lower() == ".json" and p.name not in artifacts:
                artifacts[p.name] = p.resolve()
        return artifacts

    stages_root = store.job_dir(job.job_id) / "stages"
    for stage_name in _ARTIFACT_STAGE_PRIORITY:
        _register_dir_artifacts(stages_root / stage_name, artifacts)

    lp = store.log_path(job.job_id)
    if lp.is_file():
        artifacts["worker.log"] = lp.resolve()
    return artifacts


def find_job_benchmark_path(store: JobStore, job: JobRecord) -> Path | None:
    """Locate the highest-priority canonical ``BenchmarkRecord`` JSON for a job."""
    raw = job.metrics.get("benchmark_json")
    if isinstance(raw, str):
        p = Path(raw)
        if p.is_file():
            return p.resolve()
    artifacts = collect_job_artifacts(store, job)
    for name in BENCHMARK_CANDIDATES:
        cand = artifacts.get(name)
        if cand is not None and cand.is_file():
            return cand
    return None


def _iter_file_range(path: Path, start: int, end: int) -> Iterator[bytes]:
    remaining = end - start + 1
    with path.open("rb") as fh:
        fh.seek(start)
        while remaining > 0:
            chunk = fh.read(min(_STREAM_CHUNK_BYTES, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def build_range_response(file_path: Path, request: Request, content_type: str) -> StreamingResponse:
    """Stream a file with full HTTP ``Range`` (``206 Partial Content``) support."""
    file_size = file_path.stat().st_size
    range_header = request.headers.get("range")
    base_headers = {"Accept-Ranges": "bytes"}

    if not range_header:
        headers = {**base_headers, "Content-Length": str(file_size)}
        if file_size == 0:
            return StreamingResponse(iter(()), status_code=200, media_type=content_type, headers=headers)
        return StreamingResponse(
            _iter_file_range(file_path, 0, file_size - 1),
            status_code=200,
            media_type=content_type,
            headers=headers,
        )

    match = _RANGE_HEADER_RE.fullmatch(range_header.strip())
    if not match or file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            detail="Invalid or unsatisfiable Range header.",
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    start_str, end_str = match.group(1), match.group(2)
    if not start_str and not end_str:
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            detail="Empty byte range.",
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    if start_str and not end_str:
        start = int(start_str)
        end = file_size - 1
    elif not start_str and end_str:
        suffix = int(end_str)
        if suffix <= 0:
            raise HTTPException(
                status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                detail="Suffix range must be positive.",
                headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
            )
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_str)
        end = min(int(end_str), file_size - 1)

    if start >= file_size or start > end or start < 0:
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            detail="Requested byte range exceeds file size.",
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    content_length = end - start + 1
    headers = {
        **base_headers,
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Content-Length": str(content_length),
    }
    return StreamingResponse(
        _iter_file_range(file_path, start, end),
        status_code=status.HTTP_206_PARTIAL_CONTENT,
        media_type=content_type,
        headers=headers,
    )


def _read_all_log_lines(store: JobStore, job_id: str) -> list[str]:
    lp = store.log_path(job_id)
    if not lp.is_file():
        return []
    try:
        return lp.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _ws_frame_payload(
    frame_type: str,
    job: JobRecord,
    *,
    active_gpu_owner: str | None,
    log_lines: list[str],
) -> dict[str, Any]:
    snap = vram_snapshot()
    payload = {
        "type": frame_type,
        "job_id": job.job_id,
        "status": job.status,
        "current_stage": job.current_stage,
        "progress_pct": float(job.progress_pct),
        "vram_mb": float(snap["allocated_mb"]),
        "active_gpu_owner": active_gpu_owner,
        "stages": [s.model_dump(mode="json") for s in job.stages],
        "log_lines": log_lines,
        "error": job.error,
    }
    return reject_nan_json(payload)


@router.post("", response_model=JobRecord, status_code=status.HTTP_201_CREATED)
def create_job(request: Request, body: JobCreateRequest) -> JobRecord:
    from d2m.api.app import resolve_dataset_path

    settings: APISettings = request.app.state.settings
    orchestrator: JobOrchestrator = request.app.state.orchestrator

    dataset_path: Path | None = None
    if body.mock_mode:
        try:
            sanitize_filename(body.dataset_name)
        except PathSecurityError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    else:
        try:
            _source, dataset_path = resolve_dataset_path(settings, body.dataset_name)
        except PathSecurityError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        if body.engine_version == "spirula":
            check = spirula_check(detect_host_ram_mb()[0] / 1024.0)
            if check.level == "unsupported":
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=check.message)
        elif not vram_snapshot()["cuda_available"]:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This engine needs an NVIDIA graphics card, and this computer has none that works. Choose the Spirula engine.",
            )
        if body.engine_version == "native" and not engine_path().is_file():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"The C++ engine is not built ({engine_path()} is missing). Build it with native\\build.ps1 (Linux: native/build.sh), or choose the Spirula engine.",
            )

    return orchestrator.enqueue(body, dataset_path=dataset_path)


@router.get("", response_model=list[JobRecord])
def list_jobs(request: Request) -> list[JobRecord]:
    store: JobStore = request.app.state.store
    return store.list_jobs()


@router.get("/{job_id}", response_model=JobRecord)
def get_job(request: Request, job_id: str) -> JobRecord:
    store: JobStore = request.app.state.store
    return _require_job(store, job_id)


@router.get("/{job_id}/logs", response_model=JobLogsResponse)
def get_job_logs(
    request: Request,
    job_id: str,
    lines: int = Query(default=200, ge=1, le=5000),
) -> JobLogsResponse:
    store: JobStore = request.app.state.store
    job = _require_job(store, job_id)
    return JobLogsResponse(job_id=job.job_id, lines=store.read_log_tail(job.job_id, lines=lines))


@router.post("/{job_id}/cancel", response_model=JobRecord)
def cancel_job(request: Request, job_id: str) -> JobRecord:
    orchestrator: JobOrchestrator = request.app.state.orchestrator
    try:
        clean_id = sanitize_filename(job_id)
    except PathSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    try:
        return orchestrator.cancel(clean_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/{job_id}/resume", response_model=JobRecord)
def resume_job(request: Request, job_id: str) -> JobRecord:
    orchestrator: JobOrchestrator = request.app.state.orchestrator
    try:
        clean_id = sanitize_filename(job_id)
    except PathSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    try:
        return orchestrator.resume(clean_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("/{job_id}/artifacts", response_model=list[ArtifactItem])
def list_job_artifacts(request: Request, job_id: str) -> list[ArtifactItem]:
    store: JobStore = request.app.state.store
    job = _require_job(store, job_id)
    mapping = collect_job_artifacts(store, job)
    items = [
        ArtifactItem(
            name=name,
            size_bytes=path.stat().st_size,
            content_type=_content_type_for(path),
        )
        for name, path in sorted(mapping.items(), key=lambda kv: kv[0].lower())
    ]
    return items


@router.get("/{job_id}/artifacts/{name:path}")
def download_job_artifact(request: Request, job_id: str, name: str) -> StreamingResponse:
    store: JobStore = request.app.state.store
    job = _require_job(store, job_id)
    try:
        clean_name = sanitize_filename(name)
    except PathSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    mapping = collect_job_artifacts(store, job)
    target = mapping.get(clean_name)
    if target is None or not target.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact '{clean_name}' not found for job '{job.job_id}'.",
        )
    return build_range_response(target, request, _content_type_for(target))


@router.get("/{job_id}/compare/e6")
def compare_job_to_e6(request: Request, job_id: str) -> dict[str, Any]:
    store: JobStore = request.app.state.store
    job = _require_job(store, job_id)
    bench_path = find_job_benchmark_path(store, job)
    if bench_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No benchmark JSON found for job '{job.job_id}'.",
        )
    candidate = load_benchmark(bench_path)
    baseline = load_benchmark(E6_FIXTURE)
    result = compare_records(candidate, baseline)
    return reject_nan_json(result)


@router.websocket("/{job_id}/stream")
async def stream_job_telemetry(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    store: JobStore = websocket.app.state.store
    settings: APISettings = websocket.app.state.settings

    try:
        clean_id = sanitize_filename(job_id)
    except PathSecurityError as exc:
        await websocket.send_json({"type": "error", "detail": str(exc)})
        await websocket.close(code=4404)
        return

    job = store.get(clean_id)
    if job is None:
        await websocket.send_json({"type": "error", "detail": f"Job '{clean_id}' not found."})
        await websocket.close(code=4404)
        return

    try:
        all_lines = _read_all_log_lines(store, clean_id)
        sent_count = len(all_lines)
        tail_lines = all_lines[-50:]
        await websocket.send_json(
            _ws_frame_payload(
                "snapshot",
                job,
                active_gpu_owner=websocket.app.state.active_gpu_owner,
                log_lines=tail_lines,
            )
        )
        if job.status in TERMINAL_STATUSES:
            await websocket.close(code=1000)
            return

        last_sig = (job.status, job.current_stage, job.progress_pct, job.error)
        while True:
            await asyncio.sleep(settings.ws_poll_interval_s)
            current = store.get(clean_id)
            if current is None:
                await websocket.send_json({"type": "error", "detail": "Job disappeared."})
                await websocket.close(code=4404)
                return

            lines_now = _read_all_log_lines(store, clean_id)
            new_lines = lines_now[sent_count:]
            sent_count = len(lines_now)
            sig = (current.status, current.current_stage, current.progress_pct, current.error)

            if current.status in TERMINAL_STATUSES:
                await websocket.send_json(
                    _ws_frame_payload(
                        "terminal",
                        current,
                        active_gpu_owner=websocket.app.state.active_gpu_owner,
                        log_lines=new_lines,
                    )
                )
                await websocket.close(code=1000)
                return

            if sig != last_sig or new_lines:
                last_sig = sig
                await websocket.send_json(
                    _ws_frame_payload(
                        "update",
                        current,
                        active_gpu_owner=websocket.app.state.active_gpu_owner,
                        log_lines=new_lines,
                    )
                )
    except WebSocketDisconnect:
        return
