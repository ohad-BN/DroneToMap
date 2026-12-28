"""Real 360-degree / dual-fisheye captured frame lookup & image serving (M3.5)."""
from __future__ import annotations

import json
import math
import mimetypes
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import Response

from d2m.api.routes_viewer import _require_job, _resolve_job_run_dir
from d2m.api.schemas import NearestFrameResponse, ViewerFrameItem, ViewerFramesResponse
from d2m.api.security import PathSecurityError, resolve_safe_child, sanitize_filename
from d2m.api.store import JobStore
from d2m.bundle import FrameEntry, FramesIndex, SceneBundle

router = APIRouter(prefix="/api/viewer", tags=["viewer-frames"])

LensChoice = Literal["equirect", "front", "rear"]


def _load_frames_bundle(store: JobStore, job_id: str) -> tuple[str, Path, SceneBundle | None, FramesIndex]:
    clean_id, job = _require_job(store, job_id)
    run_dir = _resolve_job_run_dir(store, job, clean_id)

    bundle: SceneBundle | None = None
    bundle_path = run_dir / "scene_bundle.json"
    if bundle_path.is_file():
        bundle = SceneBundle.model_validate(json.loads(bundle_path.read_text(encoding="utf-8")))

    idx_rel = bundle.frames_index_json if (bundle and bundle.frames_index_json) else "frames_index.json"
    idx_path = resolve_safe_child(run_dir, idx_rel, allow_nested=True)
    if not idx_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No frames_index.json found for job '{clean_id}'.",
        )
    idx = FramesIndex.model_validate(json.loads(idx_path.read_text(encoding="utf-8")))
    return clean_id, run_dir, bundle, idx


def _to_item(f: FrameEntry) -> ViewerFrameItem:
    return ViewerFrameItem(
        frame_id=f.frame_id,
        frame_idx=f.frame_idx,
        t_s=f.t_s,
        pos=list(f.pos),
        quat_wxyz=list(f.quat_wxyz),
        format=f.format,
        has_front=bool(f.rel_front),
        has_rear=bool(f.rel_rear),
        has_equirect=bool(f.rel_equirect),
    )


def _resolve_image_root(run_dir: Path, bundle: SceneBundle | None, idx: FramesIndex) -> Path:
    if bundle and bundle.extracted_dir:
        cand = Path(bundle.extracted_dir)
        if cand.is_dir():
            return cand.resolve()
    if idx.source_manifest:
        cand = Path(idx.source_manifest).parent
        if cand.is_dir():
            return cand.resolve()
    return run_dir.resolve()


@router.get("/{job_id}/frames", response_model=ViewerFramesResponse)
def get_viewer_frames(request: Request, job_id: str) -> ViewerFramesResponse:
    """Return sanitized ``frames_index.json`` entries & optional ``rig_extrinsics`` (M3.5)."""
    store: JobStore = request.app.state.store
    clean_id, _run_dir, _bundle, idx = _load_frames_bundle(store, job_id)
    return ViewerFramesResponse(
        job_id=clean_id,
        coordinate_frame=idx.coordinate_frame,
        frame_count=idx.frame_count,
        rig_extrinsics=idx.rig_extrinsics.model_dump() if idx.rig_extrinsics else None,
        frames=[_to_item(f) for f in idx.frames],
    )


@router.get("/{job_id}/frames/nearest", response_model=NearestFrameResponse)
def get_nearest_viewer_frame(
    request: Request,
    job_id: str,
    x: float = Query(...),
    y: float = Query(...),
    z: float = Query(...),
) -> NearestFrameResponse:
    """Find the closest captured keyframe in ENU 3D distance (M3.5)."""
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Coordinates must be finite.")
    store: JobStore = request.app.state.store
    clean_id, _run_dir, _bundle, idx = _load_frames_bundle(store, job_id)
    if not idx.frames:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No frames recorded in frames_index.json for job '{clean_id}'.",
        )

    best_i = 0
    best_d2 = float("inf")
    for i, f in enumerate(idx.frames):
        dx = f.pos[0] - x
        dy = f.pos[1] - y
        dz = f.pos[2] - z
        d2 = dx * dx + dy * dy + dz * dz
        if d2 < best_d2:
            best_d2 = d2
            best_i = i

    prev_id = idx.frames[best_i - 1].frame_id if best_i > 0 else None
    next_id = idx.frames[best_i + 1].frame_id if best_i + 1 < len(idx.frames) else None
    return NearestFrameResponse(
        job_id=clean_id,
        frame=_to_item(idx.frames[best_i]),
        distance_m=round(math.sqrt(best_d2), 4),
        prev_frame_id=prev_id,
        next_frame_id=next_id,
    )


@router.get("/{job_id}/frames/{frame_id}/image")
def get_viewer_frame_image(
    request: Request,
    job_id: str,
    frame_id: str,
    lens: LensChoice = Query(default="front"),
) -> Response:
    """Serve raw captured image for ``frame_id`` via strict allowlist + containment (M3.5)."""
    try:
        clean_frame_id = sanitize_filename(frame_id)
    except PathSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    store: JobStore = request.app.state.store
    clean_id, run_dir, bundle, idx = _load_frames_bundle(store, job_id)

    match: FrameEntry | None = None
    for f in idx.frames:
        if f.frame_id == clean_frame_id:
            match = f
            break
    if match is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Frame '{clean_frame_id}' not found in job '{clean_id}'.",
        )

    rel_path = (
        match.rel_equirect
        if lens == "equirect"
        else (match.rel_front if lens == "front" else match.rel_rear)
    )
    if not rel_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No '{lens}' image available for frame '{clean_frame_id}'.",
        )

    img_root = _resolve_image_root(run_dir, bundle, idx)
    try:
        img_path = resolve_safe_child(img_root, rel_path, allow_nested=True)
    except PathSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    if not img_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Image file missing on disk for frame '{clean_frame_id}' ({lens}).",
        )

    media_type, _ = mimetypes.guess_type(img_path.name)
    return Response(
        content=img_path.read_bytes(),
        media_type=media_type or "image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )
