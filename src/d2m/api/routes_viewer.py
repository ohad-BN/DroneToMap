"""Live CUDA foveated viewer REST & WebSocket routes with single-GPU mutual exclusion (M7.P4)."""
from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, Response
from pydantic import ValidationError

from d2m.api.routes_jobs import collect_job_artifacts
from d2m.api.schemas import (
    CollisionMetaResponse,
    CoursePayload,
    CoursePreset,
    EsdfMetaResponse,
    FloorPlanMetaResponse,
    HitboxesPayload,
    JobRecord,
    ReflightResponse,
    ViewerBundleResponse,
    ViewerPickRequest,
    ViewerPickResponse,
    ViewerReleaseResponse,
    ViewerRenderRequest,
)
from d2m.api.security import PathSecurityError, reject_nan_json, sanitize_filename
from d2m.bundle import FramesIndex, SceneBundle, load_and_validate_bundle, write_scene_bundle
from d2m.collision.hitboxes import HitboxesFile, load_hitboxes, write_hitboxes
from d2m.course import CourseFile, generate_course_preset, load_course, write_course
from d2m.api.store import JobStore
from d2m.notes import NotesFile, load_notes, write_notes
from d2m.vram import release_cuda_cache, server_draws, vram_snapshot

# Written by d2m.gs.reliability, floor_plan, reflight and d2m.foveated.video, which need torch.
RELIABILITY_FILE, FLOOR_PLAN_FILE, FLOOR_PLAN_META_FILE, HOLOGRAM_POINTS_FILE = (
    "reliability.npz",
    "floor_plan.png",
    "floor_plan.json",
    "hologram_points.bin",
)
ESDF_GRID_FILE, ESDF_META_FILE, TSDF_MESH_FILE, TACTICAL_MAP_FILE = (
    "esdf_grid.bin",
    "esdf_meta.json",
    "tsdf_mesh.bin",
    "tactical_map.json",
)
DIORAMA_SPLAT_FILE, DIORAMA_META_FILE = ("diorama.splat", "diorama_meta.json")
REFLIGHT_FILE, REFLIGHT_MAP = "reflight.json", "reflight.png"
VIDEO_FILE = "flythrough.mp4"

router = APIRouter(prefix="/api/viewer", tags=["viewer"])


class GPUConflictError(RuntimeError):
    """Raised when a viewer session cannot acquire the GPU because a job is running."""


def _default_session_factory(
    scene_path: Path,
    path_json: Path | None,
    *,
    mode: str,
    device: str,
) -> Any:
    from d2m.foveated.stream import FoveatedRenderSession

    return FoveatedRenderSession.from_paths(
        scene_path,
        path_json,
        mode=mode,  # type: ignore[arg-type]
        device=device,
    )


def _parse_viewmat(raw: list[list[float]]) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.shape != (4, 4):
        raise ValueError(f"viewmat must have shape (4, 4), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("viewmat must contain only finite numbers.")
    return arr


class ViewerSessionManager:
    """Manages at most one active CUDA ``FoveatedRenderSession`` on a dedicated worker thread."""

    def __init__(
        self,
        *,
        is_job_gpu_busy: Callable[[], bool],
        on_gpu_owner_change: Callable[[str | None], None],
        device: str = "cuda:0",
        session_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._is_job_gpu_busy = is_job_gpu_busy
        self._on_gpu_owner_change = on_gpu_owner_change
        self._device = device
        self._session_factory = session_factory or _default_session_factory

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="d2m-viewer-cuda")
        self._lock = threading.RLock()
        self._active_job_id: str | None = None
        self._active_session: Any | None = None
        self._closed = False

    @property
    def active_job_id(self) -> str | None:
        with self._lock:
            return self._active_job_id

    def _close_active_unlocked(self) -> bool:
        sess = self._active_session
        had_session = sess is not None or self._active_job_id is not None
        self._active_session = None
        self._active_job_id = None
        if sess is not None:
            try:
                sess.close()
            finally:
                release_cuda_cache()
        if had_session and not self._is_job_gpu_busy():
            self._on_gpu_owner_change(None)
        return had_session

    def _session_unlocked(self, job_id: str, scene_path: Path, path_json: Path | None, mode: str) -> Any:
        if self._active_job_id != job_id or self._active_session is None:
            self._close_active_unlocked()
            self._active_session = self._session_factory(scene_path, path_json, mode=mode, device=self._device)
            self._active_job_id = job_id
            self._on_gpu_owner_change(f"viewer:{job_id}")
        return self._active_session

    def _pick_sync(self, job_id: str, scene_path: Path, path_json: Path | None, req: ViewerPickRequest) -> dict[str, Any] | None:
        if self._session_factory is _default_session_factory and not server_draws():
            if scene_path.suffix != ".ply":
                raise ValueError("Measuring needs the scene's splat.ply.")
            from d2m.foveated.cpu_pick import pick

            return pick(scene_path, _parse_viewmat(req.viewmat), width=req.width, height=req.height, fov_deg=req.fov_deg, xy=req.xy)
        with self._lock:
            if self._is_job_gpu_busy():
                raise GPUConflictError("GPU is currently busy running a pipeline job.")
            session = self._session_unlocked(job_id, scene_path, path_json, "off")
            return session.pick(
                _parse_viewmat(req.viewmat), width=req.width, height=req.height, fov_deg=req.fov_deg, xy=req.xy
            )

    async def pick_async(
        self, job_id: str, scene_path: Path, path_json: Path | None, req: ViewerPickRequest
    ) -> dict[str, Any] | None:
        return await asyncio.wrap_future(self._executor.submit(self._pick_sync, job_id, scene_path, path_json, req))

    def _render_sync(
        self,
        job_id: str,
        scene_path: Path,
        path_json: Path | None,
        req: ViewerRenderRequest,
    ) -> tuple[bytes, dict[str, Any]]:
        if self._is_job_gpu_busy():
            raise GPUConflictError("GPU is currently busy running a pipeline job.")

        with self._lock:
            if self._is_job_gpu_busy():
                raise GPUConflictError("GPU is currently busy running a pipeline job.")

            session = self._session_unlocked(job_id, scene_path, path_json, req.mode)
            extra = {"reliability": True} if req.reliability else {}
            if req.viewmat is not None:
                viewmat = _parse_viewmat(req.viewmat)
                return session.render_frame(
                    viewmat,
                    width=req.width,
                    height=req.height,
                    fov_deg=req.fov_deg,
                    mode=req.mode,
                    gaze_xy=req.gaze_xy,
                    show_debug_ring=req.debug_ring,
                    **extra,
                    fmt=req.fmt,
                    quality=req.quality,
                )

            if req.camera_mode == "free":
                raise ValueError("camera_mode='free' requires a 4x4 viewmat.")

            t_s = 0.0 if req.t_s is None else float(req.t_s)
            return session.render_at_time(
                t_s,
                camera_mode=req.camera_mode,
                width=req.width,
                height=req.height,
                fov_deg=req.fov_deg,
                mode=req.mode,
                gaze_xy=req.gaze_xy,
                show_debug_ring=req.debug_ring,
                **extra,
                fmt=req.fmt,
                quality=req.quality,
            )

    def render(
        self,
        job_id: str,
        scene_path: Path,
        path_json: Path | None,
        req: ViewerRenderRequest,
    ) -> tuple[bytes, dict[str, Any]]:
        future = self._executor.submit(self._render_sync, job_id, scene_path, path_json, req)
        return future.result()

    async def render_async(
        self,
        job_id: str,
        scene_path: Path,
        path_json: Path | None,
        req: ViewerRenderRequest,
    ) -> tuple[bytes, dict[str, Any]]:
        loop = asyncio.get_running_loop()
        future = self._executor.submit(self._render_sync, job_id, scene_path, path_json, req)
        return await asyncio.wrap_future(future, loop=loop)

    def _release_sync(self, job_id: str | None) -> tuple[bool, float]:
        with self._lock:
            released = False
            if job_id is None or self._active_job_id == job_id:
                released = self._close_active_unlocked()
            vram_mb = float(vram_snapshot()["allocated_mb"])
            return released, vram_mb

    def release(self, job_id: str | None = None) -> tuple[bool, float]:
        if self._closed:
            return False, float(vram_snapshot()["allocated_mb"])
        future = self._executor.submit(self._release_sync, job_id)
        return future.result()

    def release_all(self) -> tuple[bool, float]:
        return self.release(None)

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
        self.release_all()
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True)


def _require_job(store: JobStore, job_id: str) -> tuple[str, JobRecord]:
    try:
        clean_id = sanitize_filename(job_id)
    except PathSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    job = store.get(clean_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{clean_id}' not found.",
        )
    return clean_id, job


def resolve_job_scene_files(store: JobStore, job: JobRecord) -> tuple[Path, Path | None]:
    """Resolve ``(scene_path, path_json)`` for a completed job or imported run."""
    artifacts = collect_job_artifacts(store, job)

    scene_path: Path | None = None
    raw_scene = job.metrics.get("scene_path")
    if isinstance(raw_scene, str):
        cand = Path(raw_scene)
        if cand.is_file():
            scene_path = cand.resolve()
    if scene_path is None:
        for key in ("splat.ply", "scene.splat"):
            cand = artifacts.get(key)
            if cand is not None and cand.is_file():
                scene_path = cand.resolve()
                break
    if scene_path is None:
        raise FileNotFoundError(f"No scene file (.ply/.splat) found for job '{job.job_id}'.")

    path_json: Path | None = None
    raw_path = job.metrics.get("path_json")
    if isinstance(raw_path, str):
        cand = Path(raw_path)
        if cand.is_file():
            path_json = cand.resolve()
    if path_json is None:
        cand = artifacts.get("path.json")
        if cand is not None and cand.is_file():
            path_json = cand.resolve()

    return scene_path, path_json


def resolve_job_bundle(store: JobStore, job: JobRecord) -> ViewerBundleResponse:
    """Resolve engine-agnostic ``ViewerBundleResponse`` without leaking host paths (M3.1)."""
    artifacts = collect_job_artifacts(store, job)
    run_dirs: list[Path] = []
    if job.source_run_dir:
        run_dirs.append(Path(job.source_run_dir))
    for key in ("scene_bundle.json", "splat.ply", "scene.splat", "path.json"):
        p = artifacts.get(key)
        if p is not None:
            run_dirs.append(p.parent)

    bundle_path: Path | None = artifacts.get("scene_bundle.json")
    if bundle_path is None:
        for d in run_dirs:
            cand = d / "scene_bundle.json"
            if cand.is_file():
                bundle_path = cand.resolve()
                break

    if bundle_path is not None and bundle_path.is_file():
        b_dir = bundle_path.parent
        bundle = SceneBundle.model_validate(json.loads(bundle_path.read_text(encoding="utf-8")))
        has_splat = bool(bundle.splat_path and (b_dir / bundle.splat_path).is_file())
        has_skybox = bool(bundle.skybox_path and (b_dir / bundle.skybox_path).is_file())
        has_path = bool(bundle.path_json and (b_dir / bundle.path_json).is_file())
        has_collision = bool(
            bundle.collision_meta_json
            and bundle.collision_grid_bin
            and (b_dir / bundle.collision_meta_json).is_file()
            and (b_dir / bundle.collision_grid_bin).is_file()
        )
        has_hitboxes = bool(bundle.hitboxes_json and (b_dir / bundle.hitboxes_json).is_file())
        has_course = bool(bundle.course_json and (b_dir / bundle.course_json).is_file())

        has_frames = False
        frame_count = 0
        frame_format = None
        has_rig_extrinsics = False
        if bundle.frames_index_json and (b_dir / bundle.frames_index_json).is_file():
            idx = FramesIndex.model_validate(
                json.loads((b_dir / bundle.frames_index_json).read_text(encoding="utf-8"))
            )
            has_frames = True
            frame_count = idx.frame_count
            frame_format = idx.frames[0].format if idx.frames else None
            has_rig_extrinsics = idx.rig_extrinsics is not None

        return ViewerBundleResponse(
            job_id=job.job_id,
            bundle_version=bundle.bundle_version,
            scene_id=bundle.scene_id,
            engine=bundle.engine,
            coordinate_frame=bundle.coordinate_frame,
            has_splat=has_splat,
            has_skybox=has_skybox,
            has_path=has_path,
            has_frames=has_frames,
            frame_count=frame_count,
            frame_format=frame_format,
            has_rig_extrinsics=has_rig_extrinsics,
            has_collision=has_collision,
            has_hitboxes=has_hitboxes,
            has_course=has_course,
            has_reliability=has_splat and (b_dir / RELIABILITY_FILE).is_file(),
            has_floor_plan=(b_dir / FLOOR_PLAN_FILE).is_file(),
            has_reflight=(b_dir / REFLIGHT_FILE).is_file(),
            has_video=(b_dir / VIDEO_FILE).is_file(),
            has_hologram_points=(b_dir / HOLOGRAM_POINTS_FILE).is_file(),
            has_esdf=(b_dir / ESDF_GRID_FILE).is_file() and (b_dir / ESDF_META_FILE).is_file(),
            has_tsdf_mesh=(b_dir / TSDF_MESH_FILE).is_file(),
            has_tactical_map=(b_dir / TACTICAL_MAP_FILE).is_file(),
            has_diorama_splat=(b_dir / DIORAMA_SPLAT_FILE).is_file(),
            has_diorama_meta=(b_dir / DIORAMA_META_FILE).is_file(),
            synthesized_fallback=False,
        )

    # Backward-compatible fallback for older V1/V2 runs lacking scene_bundle.json
    scene_path: Path | None = None
    path_json: Path | None = None
    try:
        scene_path, path_json = resolve_job_scene_files(store, job)
    except FileNotFoundError:
        pass

    base_dir = scene_path.parent if scene_path is not None else (
        Path(job.source_run_dir) if job.source_run_dir else None
    )
    has_skybox = bool(
        (base_dir is not None and (base_dir / "skybox.npz").is_file())
        or ("skybox.npz" in artifacts)
    )
    has_collision = bool(
        base_dir is not None
        and (base_dir / "collision_meta.json").is_file()
        and (base_dir / "collision_grid.bin").is_file()
    )
    has_hitboxes = bool(
        (base_dir is not None and (base_dir / "hitboxes.json").is_file())
        or ("hitboxes.json" in artifacts)
    )
    has_course = bool(
        (base_dir is not None and (base_dir / "course.json").is_file())
        or ("course.json" in artifacts)
    )
    req_engine = job.request.engine_version if job.request is not None else None
    engine = {"v1": "d2m_v1", "native": "devenav", "spirula": "spirula"}.get(req_engine or "", "d2m_v2")

    return ViewerBundleResponse(
        job_id=job.job_id,
        bundle_version="1.0",
        scene_id=base_dir.name if base_dir is not None else job.job_id,
        engine=engine,
        coordinate_frame="ENU_right_handed_meters",
        has_splat=scene_path is not None and scene_path.is_file(),
        has_skybox=has_skybox,
        has_path=path_json is not None and path_json.is_file(),
        has_frames=False,
        frame_count=0,
        frame_format=None,
        has_rig_extrinsics=False,
        has_collision=has_collision,
        has_hitboxes=has_hitboxes,
        has_course=has_course,
        has_reliability=scene_path is not None and scene_path.name == "splat.ply"
        and (scene_path.parent / RELIABILITY_FILE).is_file(),
        has_floor_plan=base_dir is not None and (base_dir / FLOOR_PLAN_FILE).is_file(),
        has_reflight=base_dir is not None and (base_dir / REFLIGHT_FILE).is_file(),
        has_video=base_dir is not None and (base_dir / VIDEO_FILE).is_file(),
        has_hologram_points=base_dir is not None and (base_dir / HOLOGRAM_POINTS_FILE).is_file(),
        has_esdf=base_dir is not None and (base_dir / ESDF_GRID_FILE).is_file() and (base_dir / ESDF_META_FILE).is_file(),
        has_tsdf_mesh=base_dir is not None and (base_dir / TSDF_MESH_FILE).is_file(),
        has_tactical_map=base_dir is not None and (base_dir / TACTICAL_MAP_FILE).is_file(),
        has_diorama_splat=base_dir is not None and (base_dir / DIORAMA_SPLAT_FILE).is_file(),
        has_diorama_meta=base_dir is not None and (base_dir / DIORAMA_META_FILE).is_file(),
        synthesized_fallback=True,
    )


@router.get("/{job_id}/bundle", response_model=ViewerBundleResponse)
def get_viewer_bundle(request: Request, job_id: str) -> ViewerBundleResponse:
    """Return engine-agnostic Scene Bundle metadata for ``job_id`` (M3.1)."""
    store: JobStore = request.app.state.store
    _clean_id, job = _require_job(store, job_id)
    return resolve_job_bundle(store, job)


def _resolve_job_run_dir(store: JobStore, job: JobRecord, clean_id: str) -> Path:
    try:
        scene_path, _path_json = resolve_job_scene_files(store, job)
        return scene_path.parent
    except FileNotFoundError as exc:
        if job.source_run_dir:
            cand = Path(job.source_run_dir)
            if cand.is_dir():
                return cand.resolve()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{job_id}/collision/meta", response_model=CollisionMetaResponse)
def get_viewer_collision_meta(request: Request, job_id: str) -> CollisionMetaResponse:
    """Serve ``collision_meta.json`` for ``job_id`` (M3.3)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    run_dir = _resolve_job_run_dir(store, job, clean_id)
    meta_path = run_dir / "collision_meta.json"
    if not meta_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No collision_meta.json found for job '{clean_id}'.",
        )
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    reject_nan_json(raw)
    return CollisionMetaResponse.model_validate(raw)


@router.get("/{job_id}/collision/grid")
def get_viewer_collision_grid(request: Request, job_id: str) -> Response:
    """Serve raw zlib-compressed bitset ``collision_grid.bin`` (M3.3)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    run_dir = _resolve_job_run_dir(store, job, clean_id)
    grid_path = run_dir / "collision_grid.bin"
    if not grid_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No collision_grid.bin found for job '{clean_id}'.",
        )
    return Response(content=grid_path.read_bytes(), media_type="application/octet-stream")


@router.get("/{job_id}/hitboxes", response_model=HitboxesPayload)
def get_viewer_hitboxes(request: Request, job_id: str) -> HitboxesPayload:
    """Serve ``hitboxes.json`` (returns empty box list if none authored yet) (M3.3)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    run_dir = _resolve_job_run_dir(store, job, clean_id)
    hb_path = run_dir / "hitboxes.json"
    if not hb_path.is_file():
        return HitboxesPayload(boxes=[])
    hb = load_hitboxes(hb_path)
    return HitboxesPayload.model_validate(hb.model_dump())


@router.put("/{job_id}/hitboxes", response_model=HitboxesPayload)
def put_viewer_hitboxes(
    request: Request,
    job_id: str,
    body: HitboxesPayload,
) -> HitboxesPayload:
    """Validate and atomically save ``hitboxes.json`` for ``job_id`` (M3.3)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    run_dir = _resolve_job_run_dir(store, job, clean_id)
    try:
        validated = HitboxesFile.model_validate(body.model_dump())
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    write_hitboxes(validated, run_dir / "hitboxes.json")
    if (run_dir / "scene_bundle.json").is_file():
        res = load_and_validate_bundle(run_dir)
        if res.bundle is not None:
            write_scene_bundle(
                res.bundle.model_copy(update={"hitboxes_json": "hitboxes.json"}),
                run_dir / "scene_bundle.json",
            )
    return HitboxesPayload.model_validate(validated.model_dump())


@router.get("/{job_id}/floor-plan")
def get_viewer_floor_plan(request: Request, job_id: str) -> Response:
    """The picture of the scene from above, as PNG."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    path = _resolve_job_run_dir(store, job, clean_id) / FLOOR_PLAN_FILE
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No floor plan for job '{clean_id}'. Build it with: d2m-train floor-plan <run folder>",
        )
    return Response(content=path.read_bytes(), media_type="image/png")


@router.get("/{job_id}/floor-plan/meta", response_model=FloorPlanMetaResponse)
def get_viewer_floor_plan_meta(request: Request, job_id: str) -> FloorPlanMetaResponse:
    """World-to-pixel metadata for ``floor_plan.png`` (M4.2)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    meta_path = _resolve_job_run_dir(store, job, clean_id) / FLOOR_PLAN_META_FILE
    if not meta_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No floor_plan.json found for job '{clean_id}'.",
        )
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    reject_nan_json(raw)
    return FloorPlanMetaResponse.model_validate(raw)


@router.get("/{job_id}/hologram-points")
def get_viewer_hologram_points(request: Request, job_id: str) -> Response:
    """Optional compact ``D2MP`` RGB point cloud for M4.4 3D Hologram Overview."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    pts_path = _resolve_job_run_dir(store, job, clean_id) / HOLOGRAM_POINTS_FILE
    if not pts_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No {HOLOGRAM_POINTS_FILE} found for job '{clean_id}'.",
        )
    return Response(content=pts_path.read_bytes(), media_type="application/octet-stream")


@router.get("/{job_id}/esdf/meta", response_model=EsdfMetaResponse)
def get_viewer_esdf_meta(request: Request, job_id: str) -> EsdfMetaResponse:
    """Metadata for quantized ``esdf_grid.bin`` (M4.7)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    meta_path = _resolve_job_run_dir(store, job, clean_id) / ESDF_META_FILE
    if not meta_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No {ESDF_META_FILE} found for job '{clean_id}'.",
        )
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    reject_nan_json(raw)
    return EsdfMetaResponse.model_validate(raw)


@router.get("/{job_id}/esdf")
def get_viewer_esdf(request: Request, job_id: str) -> Response:
    """Serve ``zlib``-compressed ``int8`` Euclidean Signed Distance Field (M4.7)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    esdf_path = _resolve_job_run_dir(store, job, clean_id) / ESDF_GRID_FILE
    if not esdf_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No {ESDF_GRID_FILE} found for job '{clean_id}'.",
        )
    return Response(content=esdf_path.read_bytes(), media_type="application/octet-stream")


@router.get("/{job_id}/tsdf-mesh")
def get_viewer_tsdf_mesh(request: Request, job_id: str) -> Response:
    """Serve ``zlib``-compressed ``D2MM`` Surface Nets proxy collision mesh (M4.7)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    mesh_path = _resolve_job_run_dir(store, job, clean_id) / TSDF_MESH_FILE
    if not mesh_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No {TSDF_MESH_FILE} found for job '{clean_id}'.",
        )
    return Response(content=mesh_path.read_bytes(), media_type="application/octet-stream")


@router.get("/{job_id}/tactical-map")
def get_viewer_tactical_map(request: Request, job_id: str) -> dict[str, Any]:
    """Serve multi-floor semantic ``tactical_map.json`` (M4.9)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    tac_path = _resolve_job_run_dir(store, job, clean_id) / TACTICAL_MAP_FILE
    if not tac_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No {TACTICAL_MAP_FILE} found for job '{clean_id}'.",
        )
    raw = json.loads(tac_path.read_text(encoding="utf-8"))
    return reject_nan_json(raw)


@router.get("/{job_id}/diorama-splat")
def get_viewer_diorama_splat(request: Request, job_id: str) -> FileResponse:
    """Serve sky/cloud-stripped 32-byte ``diorama.splat`` for M4.10 3DGS Miniature Diorama."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    splat_path = _resolve_job_run_dir(store, job, clean_id) / DIORAMA_SPLAT_FILE
    if not splat_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No {DIORAMA_SPLAT_FILE} found for job '{clean_id}'.",
        )
    return FileResponse(
        path=splat_path,
        media_type="application/octet-stream",
        filename=DIORAMA_SPLAT_FILE,
    )


@router.get("/{job_id}/diorama-meta")
def get_viewer_diorama_meta(request: Request, job_id: str) -> dict[str, Any]:
    """Serve ``diorama_meta.json`` crop bounds & sky-filter counts (M4.10)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    meta_path = _resolve_job_run_dir(store, job, clean_id) / DIORAMA_META_FILE
    if not meta_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No {DIORAMA_META_FILE} found for job '{clean_id}'.",
        )
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    return reject_nan_json(raw)


@router.get("/{job_id}/reflight", response_model=ReflightResponse)
def get_viewer_reflight(request: Request, job_id: str) -> ReflightResponse:
    """Where to fly again to improve the weak parts of a scene."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    run = _resolve_job_run_dir(store, job, clean_id)
    if not (run / REFLIGHT_FILE).is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No re-flight plan for job '{clean_id}'. Build it with: d2m-train reflight <run folder>",
        )
    saved = json.loads((run / REFLIGHT_FILE).read_text(encoding="utf-8"))
    return ReflightResponse(places=saved["places"], has_map=(run / REFLIGHT_MAP).is_file())


@router.get("/{job_id}/reflight/map")
def get_viewer_reflight_map(request: Request, job_id: str) -> Response:
    """The floor plan with the numbered places, as PNG."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    path = _resolve_job_run_dir(store, job, clean_id) / REFLIGHT_MAP
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No re-flight map for job '{clean_id}'.")
    return Response(content=path.read_bytes(), media_type="image/png")


@router.get("/{job_id}/video")
def get_viewer_video(request: Request, job_id: str) -> FileResponse:
    """The fly-through video, in ranges so that a browser can skip in it."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    path = _resolve_job_run_dir(store, job, clean_id) / VIDEO_FILE
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No video for job '{clean_id}'. Make it with: d2m-render video <run folder>",
        )
    return FileResponse(path, media_type="video/mp4", filename=f"{clean_id}.mp4", content_disposition_type="inline")


@router.get("/{job_id}/notes", response_model=NotesFile)
def get_viewer_notes(request: Request, job_id: str) -> NotesFile:
    """The notes pinned to a scene; an empty list if there are none."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    return load_notes(_resolve_job_run_dir(store, job, clean_id))


@router.put("/{job_id}/notes", response_model=NotesFile)
def put_viewer_notes(request: Request, job_id: str, body: NotesFile) -> NotesFile:
    """Replace all notes of a scene."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    write_notes(body, _resolve_job_run_dir(store, job, clean_id))
    return body


@router.get("/{job_id}/course", response_model=CoursePayload)
def get_viewer_course(
    request: Request,
    job_id: str,
    preset: CoursePreset = "path_gates",
) -> CoursePayload:
    """Serve ``course.json`` or auto-generate a safe preset from ``path.json`` (M3.4)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    run_dir = _resolve_job_run_dir(store, job, clean_id)
    course_path = run_dir / "course.json"
    if preset == "custom" and course_path.is_file():
        c = load_course(course_path)
        return CoursePayload.model_validate(c.model_dump())

    if preset == "path_gates" and course_path.is_file():
        c = load_course(course_path)
        if c.preset == "path_gates":
            return CoursePayload.model_validate(c.model_dump())

    path_json = run_dir / "path.json"
    if not path_json.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No path.json or course.json found for job '{clean_id}'.",
        )
    path_data = json.loads(path_json.read_text(encoding="utf-8"))
    generated = generate_course_preset(path_data, preset=preset)
    return CoursePayload.model_validate(generated.model_dump())


@router.put("/{job_id}/course", response_model=CoursePayload)
def put_viewer_course(
    request: Request,
    job_id: str,
    body: CoursePayload,
) -> CoursePayload:
    """Validate and atomically save ``course.json`` for ``job_id`` (M3.4)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    run_dir = _resolve_job_run_dir(store, job, clean_id)
    try:
        validated = CourseFile.model_validate(body.model_dump())
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    write_course(validated, run_dir / "course.json")
    if (run_dir / "scene_bundle.json").is_file():
        res = load_and_validate_bundle(run_dir)
        if res.bundle is not None:
            write_scene_bundle(
                res.bundle.model_copy(update={"course_json": "course.json"}),
                run_dir / "scene_bundle.json",
            )
    return CoursePayload.model_validate(validated.model_dump())


@router.get("/{job_id}/skybox")
def get_viewer_skybox_preview(request: Request, job_id: str) -> Response:
    """Serve ``skybox_equirect.png`` preview for V2 scenes (404 for V1 runs without skybox)."""
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    try:
        scene_path, _path_json = resolve_job_scene_files(store, job)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    png_path = scene_path.parent / "skybox_equirect.png"
    if not png_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No skybox_equirect.png found for job '{clean_id}'.",
        )
    return Response(content=png_path.read_bytes(), media_type="image/png")


@router.get("/{job_id}/path")
def get_viewer_path(request: Request, job_id: str) -> dict[str, Any]:
    store: JobStore = request.app.state.store
    clean_id, job = _require_job(store, job_id)
    try:
        _scene, path_json = resolve_job_scene_files(store, job)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if path_json is None or not path_json.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No path.json found for job '{clean_id}'.",
        )
    data = json.loads(path_json.read_text(encoding="utf-8"))
    return reject_nan_json(data)


@router.post("/{job_id}/render")
async def render_viewer_frame(
    request: Request,
    job_id: str,
    body: ViewerRenderRequest,
) -> Response:
    store: JobStore = request.app.state.store
    manager: ViewerSessionManager = request.app.state.viewer_manager
    clean_id, job = _require_job(store, job_id)

    try:
        scene_path, path_json = resolve_job_scene_files(store, job)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    if body.viewmat is None and body.camera_mode != "free" and path_json is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No path.json found for trajectory rendering on job '{clean_id}'.",
        )

    try:
        img_bytes, telemetry = await manager.render_async(clean_id, scene_path, path_json, body)
    except GPUConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    media_type = "image/jpeg" if body.fmt == "jpeg" else "image/webp"
    headers = {
        "X-D2M-GPU-MS": str(telemetry.get("gpu_ms", 0.0)),
        "X-D2M-Encode-MS": str(telemetry.get("encode_ms", 0.0)),
        "X-D2M-VRAM-MB": str(telemetry.get("vram_mb", 0.0)),
        "X-D2M-FPS-GPU": str(telemetry.get("fps_gpu_est", 0.0)),
    }
    return Response(content=img_bytes, media_type=media_type, headers=headers)


@router.post("/{job_id}/pick", response_model=ViewerPickResponse)
async def pick_viewer_point(request: Request, job_id: str, body: ViewerPickRequest) -> ViewerPickResponse:
    """The point of the scene under a click, for measuring distances."""
    clean_id, job = _require_job(request.app.state.store, job_id)
    try:
        scene_path, path_json = resolve_job_scene_files(request.app.state.store, job)
        found = await request.app.state.viewer_manager.pick_async(clean_id, scene_path, path_json, body)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except GPUConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return ViewerPickResponse(point=None) if found is None else ViewerPickResponse(**found)


@router.websocket("/{job_id}/render")
async def stream_viewer_render(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    store: JobStore = websocket.app.state.store
    manager: ViewerSessionManager = websocket.app.state.viewer_manager

    try:
        clean_id = sanitize_filename(job_id)
    except PathSecurityError as exc:
        await websocket.send_json({"type": "error", "code": 400, "detail": str(exc)})
        await websocket.close(code=4400)
        return

    job = store.get(clean_id)
    if job is None:
        await websocket.send_json(
            {"type": "error", "code": 404, "detail": f"Job '{clean_id}' not found."}
        )
        await websocket.close(code=4404)
        return

    try:
        scene_path, path_json = resolve_job_scene_files(store, job)
    except FileNotFoundError as exc:
        await websocket.send_json({"type": "error", "code": 404, "detail": str(exc)})
        await websocket.close(code=4404)
        return

    try:
        while True:
            msg = await websocket.receive_json()
            if not isinstance(msg, dict):
                await websocket.send_json(
                    {"type": "error", "code": 400, "detail": "Expected JSON object message."}
                )
                continue

            if msg.get("action") == "release":
                _released, vram_mb = await asyncio.to_thread(manager.release, clean_id)
                await websocket.send_json(
                    {"type": "released", "job_id": clean_id, "vram_allocated_mb": vram_mb}
                )
                continue

            try:
                req = ViewerRenderRequest.model_validate(msg)
            except ValidationError as exc:
                await websocket.send_json(
                    {"type": "error", "code": 400, "detail": str(exc)}
                )
                continue

            if req.viewmat is None and req.camera_mode != "free" and path_json is None:
                await websocket.send_json(
                    {
                        "type": "error",
                        "code": 404,
                        "detail": f"No path.json found for job '{clean_id}'.",
                    }
                )
                continue

            try:
                img_bytes, telemetry = await manager.render_async(
                    clean_id, scene_path, path_json, req
                )
            except GPUConflictError as exc:
                await websocket.send_json(
                    {"type": "error", "code": 409, "detail": str(exc)}
                )
                await websocket.close(code=4409)
                return
            except ValueError as exc:
                await websocket.send_json(
                    {"type": "error", "code": 400, "detail": str(exc)}
                )
                continue

            frame_meta = reject_nan_json({"type": "frame", **telemetry})
            await websocket.send_json(frame_meta)
            await websocket.send_bytes(img_bytes)
    except WebSocketDisconnect:
        return


@router.post("/{job_id}/release", response_model=ViewerReleaseResponse)
async def release_viewer_session(request: Request, job_id: str) -> ViewerReleaseResponse:
    store: JobStore = request.app.state.store
    manager: ViewerSessionManager = request.app.state.viewer_manager
    clean_id, _job = _require_job(store, job_id)
    released, vram_mb = await asyncio.to_thread(manager.release, clean_id)
    return ViewerReleaseResponse(
        released=released,
        job_id=clean_id,
        vram_allocated_mb=vram_mb,
    )
