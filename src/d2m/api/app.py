"""FastAPI application factory with health, dataset listing, streamed upload, and OSV inspect."""
from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Callable, Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from d2m.api.routes_frames import router as frames_router
from d2m.api.routes_jobs import router as jobs_router
from d2m.api.routes_viewer import ViewerSessionManager
from d2m.api.routes_viewer import router as viewer_router
from d2m.api.schemas import (
    DatasetItem,
    HealthResponse,
    OSVInspectRequest,
    OSVInspectResponse,
    OSVStreamSummary,
    UploadResponse,
)
from d2m.api.security import (
    PathSecurityError,
    StrictJSONResponse,
    resolve_safe_child,
    validate_osv_extension,
)
from d2m.api.settings import APISettings
from d2m.api.store import JobStore
from d2m.api.tiers import (
    detect_free_disk_gb,
    detect_host_ram_mb,
    get_tiers_payload,
    recommend_tier,
)
from d2m.api.worker import JobOrchestrator
from d2m.bench.probe_osv import probe_osv_file
from d2m.check_env import check_gsplat_opacity_reset
from d2m.config import is_ascii_path
from d2m.vram import HARD_VRAM_LIMIT_MB, server_draws, vram_snapshot

BYTES_PER_MB = 1024 ** 2
DatasetSource = Literal["uploads", "data_dir"]


def _iter_valid_osv_files(directory: Path | None) -> list[Path]:
    if directory is None or not directory.exists() or not directory.is_dir():
        return []
    result: list[Path] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file():
            continue
        name = entry.name
        if name.startswith("._"):
            continue
        if name.lower().endswith(".part"):
            continue
        try:
            validate_osv_extension(name)
        except PathSecurityError:
            continue
        result.append(entry)
    return result


def list_dataset_entries(settings: APISettings) -> list[tuple[DatasetItem, Path]]:
    """Return deduplicated ``.OSV`` datasets across ``uploads_dir`` and ``data_dir``.

    ``uploads_dir`` takes precedence on case-insensitive name collisions.
    """
    seen: set[str] = set()
    entries: list[tuple[DatasetItem, Path]] = []

    sources: tuple[tuple[DatasetSource, Path | None], ...] = (
        ("uploads", settings.uploads_dir),
        ("data_dir", settings.data_dir),
    )
    for source, directory in sources:
        for path in _iter_valid_osv_files(directory):
            key = path.name.lower()
            if key in seen:
                continue
            seen.add(key)
            stat = path.stat()
            item = DatasetItem(
                name=path.name,
                source=source,
                size_bytes=stat.st_size,
                size_mb=round(stat.st_size / BYTES_PER_MB, 2),
                modified_ts=round(stat.st_mtime, 3),
            )
            entries.append((item, path))
    return entries


def resolve_dataset_path(settings: APISettings, dataset_name: str) -> tuple[DatasetSource, Path]:
    """Validate and resolve a dataset name against ``uploads_dir`` then ``data_dir``."""
    clean_name = validate_osv_extension(dataset_name)
    sources: tuple[tuple[DatasetSource, Path | None], ...] = (
        ("uploads", settings.uploads_dir),
        ("data_dir", settings.data_dir),
    )
    for source, directory in sources:
        if directory is None or not directory.exists():
            continue
        candidate = resolve_safe_child(directory, clean_name)
        if candidate.is_file():
            return source, candidate
    raise FileNotFoundError(f"Dataset '{clean_name}' not found in uploads or data directory.")


def create_app(
    settings: APISettings | None = None,
    *,
    mock_stage_delay_s: float = 0.05,
) -> FastAPI:
    """Create and configure the DroneToMap FastAPI application."""
    cfg = settings if settings is not None else APISettings.from_env()
    cfg.ensure_dirs()
    assert cfg.jobs_dir is not None and cfg.runs_dir is not None

    store = JobStore(cfg.jobs_dir)
    store.import_existing_runs(cfg.runs_dir)
    before_gpu_acquire_hooks: list[Callable[[], None]] = []

    def _run_before_gpu_acquire() -> None:
        for hook in list(before_gpu_acquire_hooks):
            hook()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        orch: JobOrchestrator = app_instance.state.orchestrator
        vm: ViewerSessionManager = app_instance.state.viewer_manager
        orch.start()
        try:
            yield
        finally:
            orch.stop()
            vm.shutdown()

    app = FastAPI(
        title="DroneToMap 360MoreBetter API",
        version="0.1.0",
        description=(
            "FastAPI REST & WebSocket service for raw DJI .OSV ingestion, "
            "single-GPU VRAM-locked 3DGS job orchestration, and live CUDA foveated rendering."
        ),
        default_response_class=StrictJSONResponse,
        lifespan=lifespan,
    )

    def _set_job_gpu_owner(owner: str | None) -> None:
        app.state.active_gpu_owner = owner

    def _is_job_gpu_busy() -> bool:
        owner = app.state.active_gpu_owner
        return isinstance(owner, str) and owner.startswith("job:")

    def _set_viewer_gpu_owner(owner: str | None) -> None:
        if not _is_job_gpu_busy():
            app.state.active_gpu_owner = owner

    viewer_manager = ViewerSessionManager(
        is_job_gpu_busy=_is_job_gpu_busy,
        on_gpu_owner_change=_set_viewer_gpu_owner,
    )
    before_gpu_acquire_hooks.append(viewer_manager.release_all)

    orchestrator = JobOrchestrator(
        store,
        cfg,
        before_gpu_acquire=_run_before_gpu_acquire,
        on_gpu_owner_change=_set_job_gpu_owner,
        mock_stage_delay_s=mock_stage_delay_s,
    )

    app.state.settings = cfg
    app.state.store = store
    app.state.orchestrator = orchestrator
    app.state.viewer_manager = viewer_manager
    app.state.before_gpu_acquire_hooks = before_gpu_acquire_hooks
    app.state.active_gpu_owner = None

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-D2M-GPU-MS",
            "X-D2M-Encode-MS",
            "X-D2M-VRAM-MB",
            "X-D2M-FPS-GPU",
            "Content-Range",
            "Accept-Ranges",
        ],
    )

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def get_health(request: Request) -> HealthResponse:
        s: APISettings = request.app.state.settings
        snap = vram_snapshot()
        gsplat_info = check_gsplat_opacity_reset()
        ram_total_mb, ram_avail_mb = detect_host_ram_mb()
        vram_total_mb = float(snap["total_mb"])
        return HealthResponse(
            status="ok",
            cuda_available=bool(snap["cuda_available"]),
            viewer="server" if server_draws() else "browser",
            gpu_name=snap["device_name"],
            vram_total_mb=vram_total_mb,
            vram_allocated_mb=float(snap["allocated_mb"]),
            vram_reserved_mb=float(snap["reserved_mb"]),
            vram_free_mb=float(snap["free_mb"]),
            vram_hard_limit_mb=float(HARD_VRAM_LIMIT_MB),
            gsplat_opacity_reset_status=str(gsplat_info.get("status", "unknown")),
            gsplat_version=gsplat_info.get("version"),
            cache_dir=str(s.cache_dir),
            cache_ascii_clean=is_ascii_path(s.cache_dir),
            active_gpu_owner=request.app.state.active_gpu_owner,
            ram_total_mb=ram_total_mb,
            ram_avail_mb=ram_avail_mb,
            recommended_tier=recommend_tier(vram_total_mb, ram_avail_mb),
            nvme_cache_free_gb=detect_free_disk_gb(s.cache_dir),
        )

    @app.get("/api/tiers", tags=["system"])
    def get_tiers(request: Request) -> dict[str, object]:
        s: APISettings = request.app.state.settings
        snap = vram_snapshot()
        ram_total_mb, ram_avail_mb = detect_host_ram_mb()
        return get_tiers_payload(
            vram_total_mb=float(snap["total_mb"]),
            ram_total_mb=ram_total_mb,
            ram_avail_mb=ram_avail_mb,
            nvme_cache_free_gb=detect_free_disk_gb(s.cache_dir),
        )

    @app.get("/api/datasets", response_model=list[DatasetItem], tags=["datasets"])
    def get_datasets(request: Request) -> list[DatasetItem]:
        s: APISettings = request.app.state.settings
        return [item for item, _path in list_dataset_entries(s)]

    @app.post(
        "/api/datasets/upload",
        response_model=UploadResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["datasets"],
    )
    async def upload_dataset(request: Request, file: UploadFile = File(...)) -> UploadResponse:
        s: APISettings = request.app.state.settings
        assert s.uploads_dir is not None
        s.uploads_dir.mkdir(parents=True, exist_ok=True)

        raw_name = file.filename or ""
        try:
            clean_name = validate_osv_extension(raw_name)
            dest_path = resolve_safe_child(s.uploads_dir, clean_name)
        except PathSecurityError as exc:
            await file.close()
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        part_name = f".{clean_name}.{uuid.uuid4().hex}.part"
        part_path = (s.uploads_dir.resolve() / part_name).resolve()
        if not part_path.is_relative_to(s.uploads_dir.resolve()):
            await file.close()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Upload staging path escaped uploads directory.",
            )

        total_bytes = 0
        try:
            with part_path.open("wb") as out_fh:
                while True:
                    chunk = await file.read(s.upload_chunk_bytes)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > s.max_upload_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            detail=(
                                f"Upload exceeds maximum allowed size of "
                                f"{s.max_upload_bytes} bytes."
                            ),
                        )
                    out_fh.write(chunk)

            if total_bytes == 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Uploaded '.OSV' file must not be empty.",
                )

            os.replace(part_path, dest_path)
        except HTTPException:
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to stream upload to disk: {exc}",
            ) from exc
        finally:
            await file.close()

        return UploadResponse(
            name=clean_name,
            source="uploads",
            path=str(dest_path),
            size_bytes=total_bytes,
            size_mb=round(total_bytes / BYTES_PER_MB, 2),
        )

    @app.post("/api/osv/inspect", response_model=OSVInspectResponse, tags=["datasets"])
    async def inspect_osv(request: Request, payload: OSVInspectRequest) -> OSVInspectResponse:
        s: APISettings = request.app.state.settings
        try:
            source, file_path = resolve_dataset_path(s, payload.dataset_name)
        except PathSecurityError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

        try:
            probe = await run_in_threadpool(
                probe_osv_file,
                file_path,
                ffprobe_bin=s.ffprobe_bin,
            )
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

        cam_meta = list(probe.get("cam_meta_indices") or [])
        return OSVInspectResponse(
            dataset_name=file_path.name,
            source=source,
            file_name=str(probe.get("file_name", file_path.name)),
            size_bytes=int(probe.get("size_bytes", 0)),
            size_mb=float(probe.get("size_mb", 0.0)),
            duration_s=probe.get("duration_s"),
            format_name=probe.get("format_name"),
            stream_count=int(probe.get("stream_count", 0)),
            video_fisheye_indices=list(probe.get("video_fisheye_indices") or []),
            cam_meta_indices=cam_meta,
            cam_dbgi_indices=list(probe.get("cam_dbgi_indices") or []),
            cam_camd_indices=list(probe.get("cam_camd_indices") or []),
            thumbnail_indices=list(probe.get("thumbnail_indices") or []),
            has_gps_or_meta=len(cam_meta) > 0,
            streams=[OSVStreamSummary(**stream) for stream in (probe.get("streams") or [])],
            anomalies=list(probe.get("anomalies") or []),
        )

    app.include_router(jobs_router)
    app.include_router(viewer_router)
    app.include_router(frames_router)

    return app
