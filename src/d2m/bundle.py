"""Engine-agnostic Scene Bundle & ``frames_index.json`` contract (M3.1).

Defines the frozen ``scene_bundle.json`` (``bundle_version: "1.0"``) and
``frames_index.json`` (``schema_version: "1.0"``) schemas linking DroneToMap
reconstruction engines (``d2m_v1``, ``d2m_v2``, and future ``devenav``) to the
V3 simulator, collision, course, and 360-degree Street-View layers.

Coordinate & Quaternion Convention:
    - Right-handed ENU in meters (``+X`` East, ``+Y`` North, ``+Z`` Up).
    - ``quat_wxyz`` is the drone body-to-ENU unit quaternion ``[w, x, y, z]``,
      matching ``src/d2m/gs/export.py`` and ``path.json``.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

BundleEngine = Literal["d2m_v1", "d2m_v2", "devenav", "spirula"]
FrameFormat = Literal["dual_fisheye", "equirect"]

COORDINATE_FRAME_ENU = "ENU_right_handed_meters"
BUNDLE_VERSION = "1.0"
FRAMES_INDEX_SCHEMA_VERSION = "1.0"
_QUAT_NORM_TOL = 1e-4


def _validate_finite_floats(values: list[float], expected_len: int, label: str) -> list[float]:
    if len(values) != expected_len:
        raise ValueError(f"{label} must have length {expected_len}, got {len(values)}.")
    out: list[float] = []
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{label} contains non-finite value: {v!r}")
        out.append(fv)
    return out


def validate_safe_rel_path(value: str | None, label: str = "path") -> str | None:
    """Validate an optional relative path stays inside its root directory."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty relative path string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{label} contains control characters.")
    if value.startswith(("/", "\\")) or ":" in value:
        raise ValueError(f"{label} must be relative without drive prefixes: {value!r}")
    norm = value.replace("\\", "/")
    parts = norm.split("/")
    if any(part in {"", ".", ".."} or ".." in part for part in parts):
        raise ValueError(f"{label} contains invalid or traversal segment: {value!r}")
    return norm


def _atomic_write_strict_json(path: Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(raw)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


class RigExtrinsicsBundle(BaseModel):
    """Optional dual-fisheye lens intrinsics & extrinsics copied from ``poses.json``."""

    model_config = ConfigDict(extra="allow")

    top_lens: dict[str, Any] | None = None
    bottom_lens: dict[str, Any] | None = None
    top_extrinsic: dict[str, Any] | None = None
    bottom_extrinsic: dict[str, Any] | None = None


class FrameEntry(BaseModel):
    """Single keyframe pose + optional raw 360/dual-fisheye image references."""

    model_config = ConfigDict(frozen=True)

    frame_id: str = Field(..., min_length=1, max_length=64)
    frame_idx: int = Field(..., ge=0)
    t_s: float
    pos: list[float]
    quat_wxyz: list[float]
    format: FrameFormat = "dual_fisheye"
    rel_front: str | None = None
    rel_rear: str | None = None
    rel_equirect: str | None = None

    @field_validator("t_s")
    @classmethod
    def _check_t_s(cls, v: float) -> float:
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError(f"t_s must be finite and >= 0, got {v!r}")
        return fv

    @field_validator("pos")
    @classmethod
    def _check_pos(cls, v: list[float]) -> list[float]:
        return _validate_finite_floats(v, 3, "pos")

    @field_validator("quat_wxyz")
    @classmethod
    def _check_quat(cls, v: list[float]) -> list[float]:
        q = _validate_finite_floats(v, 4, "quat_wxyz")
        norm = math.sqrt(sum(c * c for c in q))
        if abs(norm - 1.0) > _QUAT_NORM_TOL:
            raise ValueError(f"quat_wxyz must be unit-normalized (|norm-1| <= {_QUAT_NORM_TOL}), got {norm:.6f}")
        return q

    @field_validator("rel_front", "rel_rear", "rel_equirect")
    @classmethod
    def _check_rel_paths(cls, v: str | None, info: Any) -> str | None:
        return validate_safe_rel_path(v, info.field_name or "rel_path")


class FramesIndex(BaseModel):
    """Canonical ``frames_index.json`` schema (``schema_version: "1.0"``)."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = FRAMES_INDEX_SCHEMA_VERSION
    coordinate_frame: Literal["ENU_right_handed_meters"] = COORDINATE_FRAME_ENU
    enu_origin_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    source_manifest: str | None = None
    rig_extrinsics: RigExtrinsicsBundle | None = None
    frame_count: int = Field(..., ge=0)
    frames: list[FrameEntry] = Field(default_factory=list)

    @field_validator("enu_origin_m")
    @classmethod
    def _check_origin(cls, v: list[float]) -> list[float]:
        return _validate_finite_floats(v, 3, "enu_origin_m")


class SceneBundle(BaseModel):
    """Canonical ``scene_bundle.json`` schema (``bundle_version: "1.0"``)."""

    model_config = ConfigDict(frozen=True)

    bundle_version: Literal["1.0"] = BUNDLE_VERSION
    scene_id: str = Field(..., min_length=1, max_length=200)
    engine: BundleEngine = "d2m_v2"
    coordinate_frame: Literal["ENU_right_handed_meters"] = COORDINATE_FRAME_ENU
    splat_path: str | None = "splat.ply"
    skybox_path: str | None = None
    path_json: str | None = "path.json"
    frames_index_json: str | None = "frames_index.json"
    collision_meta_json: str | None = None
    collision_grid_bin: str | None = None
    hitboxes_json: str | None = None
    course_json: str | None = None
    extracted_dir: str | None = None

    @field_validator(
        "splat_path",
        "skybox_path",
        "path_json",
        "frames_index_json",
        "collision_meta_json",
        "collision_grid_bin",
        "hitboxes_json",
        "course_json",
    )
    @classmethod
    def _check_artifact_rel_paths(cls, v: str | None, info: Any) -> str | None:
        return validate_safe_rel_path(v, info.field_name or "artifact_path")


@dataclass(frozen=True)
class BundleValidationResult:
    """Structured result returned by ``load_and_validate_bundle``."""

    valid: bool
    run_dir: Path
    bundle: SceneBundle | None
    frames_index: FramesIndex | None
    errors: list[str]
    warnings: list[str]


def _normalize_quat(q: list[float] | tuple[float, ...]) -> list[float]:
    arr = [float(c) for c in q]
    if len(arr) != 4 or not all(math.isfinite(c) for c in arr):
        raise ValueError(f"Invalid quaternion: {q!r}")
    norm = math.sqrt(sum(c * c for c in arr))
    if norm < 1e-8:
        raise ValueError(f"Zero-norm quaternion: {q!r}")
    return [c / norm for c in arr]


def _load_manifest_image_map(
    manifest_path: Path | None,
) -> tuple[dict[int, tuple[str | None, str | None]], str | None]:
    if manifest_path is None:
        return {}, None
    mp = Path(manifest_path)
    if not mp.is_file():
        return {}, None
    try:
        raw = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return {}, None

    img_map: dict[int, tuple[str | None, str | None]] = {}
    for kf in raw.get("keyframes", []):
        if not isinstance(kf, dict) or "frame_idx" not in kf:
            continue
        idx = int(kf["frame_idx"])
        fp = validate_safe_rel_path(kf.get("front_path"), "front_path") if kf.get("front_path") else None
        rp = validate_safe_rel_path(kf.get("rear_path"), "rear_path") if kf.get("rear_path") else None
        img_map[idx] = (fp, rp)
    return img_map, str(mp.parent.resolve())


def build_frames_index(
    pose_manifest: Any,
    *,
    manifest_path: Path | str | None = None,
) -> tuple[FramesIndex, str | None]:
    """Build a ``FramesIndex`` from a ``PoseRigManifest`` (or ``poses.json`` path/dict)."""
    if isinstance(pose_manifest, (str, Path)):
        pm_raw = json.loads(Path(pose_manifest).read_text(encoding="utf-8"))
    elif hasattr(pose_manifest, "model_dump"):
        pm_raw = pose_manifest.model_dump()
    elif isinstance(pose_manifest, dict):
        pm_raw = pose_manifest
    else:
        raise TypeError(f"Unsupported pose_manifest type: {type(pose_manifest)!r}")

    eff_manifest = Path(manifest_path) if manifest_path is not None else (
        Path(pm_raw["source_manifest"]) if pm_raw.get("source_manifest") else None
    )
    img_map, extracted_dir = _load_manifest_image_map(eff_manifest)

    rig_extrinsics: RigExtrinsicsBundle | None = None
    if any(
        pm_raw.get(k) is not None
        for k in ("top_lens", "bottom_lens", "top_extrinsic", "bottom_extrinsic")
    ):
        rig_extrinsics = RigExtrinsicsBundle(
            top_lens=pm_raw.get("top_lens"),
            bottom_lens=pm_raw.get("bottom_lens"),
            top_extrinsic=pm_raw.get("top_extrinsic"),
            bottom_extrinsic=pm_raw.get("bottom_extrinsic"),
        )

    entries: list[FrameEntry] = []
    for p in pm_raw.get("poses", []):
        fidx = int(p["frame_idx"])
        rel_front, rel_rear = img_map.get(fidx, (None, None))
        entries.append(
            FrameEntry(
                frame_id=f"{fidx:06d}",
                frame_idx=fidx,
                t_s=float(p["t_s"]),
                pos=[float(v) for v in p["local_pos_m"]],
                quat_wxyz=_normalize_quat(p["att_wxyz"]),
                format="dual_fisheye",
                rel_front=rel_front,
                rel_rear=rel_rear,
                rel_equirect=None,
            )
        )

    entries.sort(key=lambda e: (e.t_s, e.frame_idx))
    enu_origin = [float(v) for v in pm_raw.get("enu_origin_m", [0.0, 0.0, 0.0])]
    idx_obj = FramesIndex(
        enu_origin_m=enu_origin,
        source_manifest=str(eff_manifest.resolve()) if (eff_manifest is not None and eff_manifest.is_file()) else None,
        rig_extrinsics=rig_extrinsics,
        frame_count=len(entries),
        frames=entries,
    )
    return idx_obj, extracted_dir


def build_frames_index_from_path_json(path_json: Path | str) -> FramesIndex:
    """Fallback pose-only ``FramesIndex`` built directly from ``path.json``."""
    raw = json.loads(Path(path_json).read_text(encoding="utf-8"))
    entries: list[FrameEntry] = []
    for p in raw.get("frames", []):
        fidx = int(p["frame_idx"])
        entries.append(
            FrameEntry(
                frame_id=f"{fidx:06d}",
                frame_idx=fidx,
                t_s=float(p["t_s"]),
                pos=[float(v) for v in p["pos"]],
                quat_wxyz=_normalize_quat(p["quat_wxyz"]),
                format="dual_fisheye",
                rel_front=None,
                rel_rear=None,
                rel_equirect=None,
            )
        )
    entries.sort(key=lambda e: (e.t_s, e.frame_idx))
    enu_origin = [float(v) for v in raw.get("enu_origin_m", [0.0, 0.0, 0.0])]
    return FramesIndex(
        enu_origin_m=enu_origin,
        source_manifest=None,
        rig_extrinsics=None,
        frame_count=len(entries),
        frames=entries,
    )


def write_frames_index(frames_index: FramesIndex, out_path: Path | str) -> Path:
    """Atomically write ``frames_index.json`` with strict RFC 8259 JSON."""
    return _atomic_write_strict_json(Path(out_path), frames_index.model_dump())


def write_scene_bundle(bundle: SceneBundle, out_path: Path | str) -> Path:
    """Atomically write ``scene_bundle.json`` with strict RFC 8259 JSON."""
    return _atomic_write_strict_json(Path(out_path), bundle.model_dump())


def build_and_write_bundle(
    run_dir: Path | str,
    *,
    engine: BundleEngine = "d2m_v2",
    pose_manifest: Any | None = None,
    manifest_path: Path | str | None = None,
    scene_id: str | None = None,
) -> tuple[SceneBundle, FramesIndex | None]:
    """Discover artifacts in ``run_dir`` and write ``frames_index.json`` + ``scene_bundle.json``."""
    rdir = Path(run_dir).resolve()
    rdir.mkdir(parents=True, exist_ok=True)

    frames_idx: FramesIndex | None = None
    extracted_dir: str | None = None
    if pose_manifest is not None:
        frames_idx, extracted_dir = build_frames_index(pose_manifest, manifest_path=manifest_path)
    elif (rdir / "path.json").is_file():
        frames_idx = build_frames_index_from_path_json(rdir / "path.json")

    frames_rel: str | None = None
    if frames_idx is not None:
        write_frames_index(frames_idx, rdir / "frames_index.json")
        frames_rel = "frames_index.json"

    splat_rel = "splat.ply" if (rdir / "splat.ply").is_file() else (
        "scene.splat" if (rdir / "scene.splat").is_file() else None
    )
    bundle = SceneBundle(
        scene_id=scene_id or rdir.name,
        engine=engine,
        splat_path=splat_rel,
        skybox_path="skybox.npz" if (rdir / "skybox.npz").is_file() else None,
        path_json="path.json" if (rdir / "path.json").is_file() else None,
        frames_index_json=frames_rel,
        collision_meta_json="collision_meta.json" if (rdir / "collision_meta.json").is_file() else None,
        collision_grid_bin="collision_grid.bin" if (rdir / "collision_grid.bin").is_file() else None,
        hitboxes_json="hitboxes.json" if (rdir / "hitboxes.json").is_file() else None,
        course_json="course.json" if (rdir / "course.json").is_file() else None,
        extracted_dir=extracted_dir,
    )
    write_scene_bundle(bundle, rdir / "scene_bundle.json")
    return bundle, frames_idx


def load_and_validate_bundle(run_dir: Path | str) -> BundleValidationResult:
    """Load and validate ``scene_bundle.json`` + ``frames_index.json`` inside ``run_dir``."""
    rdir = Path(run_dir).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    bundle_path = rdir / "scene_bundle.json"

    if not bundle_path.is_file():
        return BundleValidationResult(
            valid=False,
            run_dir=rdir,
            bundle=None,
            frames_index=None,
            errors=[f"Missing scene_bundle.json in {rdir}"],
            warnings=[],
        )

    try:
        bundle_raw = json.loads(bundle_path.read_text(encoding="utf-8"))
        bundle = SceneBundle.model_validate(bundle_raw)
    except Exception as exc:
        return BundleValidationResult(
            valid=False,
            run_dir=rdir,
            bundle=None,
            frames_index=None,
            errors=[f"Invalid scene_bundle.json: {exc}"],
            warnings=[],
        )

    for field_name in (
        "splat_path",
        "skybox_path",
        "path_json",
        "frames_index_json",
        "collision_meta_json",
        "collision_grid_bin",
        "hitboxes_json",
        "course_json",
    ):
        rel = getattr(bundle, field_name)
        if rel is not None and not (rdir / rel).is_file():
            errors.append(f"Referenced {field_name}={rel!r} does not exist in {rdir}")

    frames_idx: FramesIndex | None = None
    if bundle.frames_index_json is not None and (rdir / bundle.frames_index_json).is_file():
        try:
            idx_raw = json.loads((rdir / bundle.frames_index_json).read_text(encoding="utf-8"))
            frames_idx = FramesIndex.model_validate(idx_raw)
            if frames_idx.frame_count != len(frames_idx.frames):
                errors.append(
                    f"frames_index.json frame_count={frames_idx.frame_count} != len(frames)={len(frames_idx.frames)}"
                )
            prev_t = -1.0
            for f in frames_idx.frames:
                if f.t_s < prev_t:
                    errors.append(f"Non-monotonic t_s in frames_index.json at frame_id={f.frame_id}")
                    break
                prev_t = f.t_s
            if frames_idx.frames and all(
                f.rel_front is None and f.rel_rear is None and f.rel_equirect is None
                for f in frames_idx.frames
            ):
                warnings.append("frames_index.json contains poses only (no image paths linked).")
        except Exception as exc:
            errors.append(f"Invalid frames_index.json: {exc}")

    return BundleValidationResult(
        valid=len(errors) == 0,
        run_dir=rdir,
        bundle=bundle,
        frames_index=frames_idx,
        errors=errors,
        warnings=warnings,
    )
