"""Pydantic v2 request/response schemas for the DroneToMap FastAPI backend (M7)."""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
StageName = Literal["extract", "depth", "pose", "train", "blindspots", "render_bench"]
StageStatus = Literal["pending", "running", "completed", "failed", "skipped"]
RepairBackend = Literal["telea_depth", "none", "auto", "difix"]
FoveatedMode = Literal["off", "balanced", "aggressive"]
CameraMode = Literal["fpv", "chase", "overview", "free"]
TrainCameraMode = Literal["single_lens", "cubemap", "fisheye"]
TierId = Literal["quick", "standard", "ultra", "ultra_plus"]
EngineVersion = Literal["v1", "v2", "native", "spirula"]  # native: ours in C++/CUDA; spirula: Spirula Studio, any graphics card
SpirulaQuality = Literal["fast", "standard", "best", "maximum"]
AppearanceMode = Literal["none", "affine", "bilagrid"]
MergeMode = Literal["neighbor_dedup", "voronoi_global"]
ImageFormat = Literal["jpeg", "webp"]
BundleEngine = Literal["d2m_v1", "d2m_v2", "devenav", "spirula"]
FrameFormat = Literal["dual_fisheye", "equirect"]


class StageCheckpoint(BaseModel):
    """Execution state for a single pipeline stage inside a job."""

    name: StageName
    status: StageStatus = "pending"
    started_ts: float | None = None
    finished_ts: float | None = None
    elapsed_s: float | None = None
    exit_code: int | None = None
    peak_vram_mb: float | None = None
    error: str | None = None
    output_dir: str | None = None


class JobCreateRequest(BaseModel):
    """Request payload to enqueue a new M1->M6 pipeline job."""

    dataset_name: str = Field(..., min_length=1, max_length=200)
    slice_start_s: float = Field(default=10.0, ge=0.0)
    slice_end_s: float = Field(default=40.0, gt=0.0)
    work_res: int = Field(default=768, ge=256, le=3840)
    max_gaussians: int = Field(default=600_000, ge=1_000, le=5_000_000)
    repair_blindspots: bool = False
    repair_backend: RepairBackend = "telea_depth"
    mock_mode: bool = False
    tier: TierId | None = None
    camera_mode: TrainCameraMode = "single_lens"
    indoor: bool = False  # native engine: twice as many photos, which helped indoors but not outdoors
    iters: int | None = Field(default=None, ge=100, le=200_000)
    grow_grad2d: float | None = Field(default=None, gt=0.0, le=0.1)
    refine_every: int | None = Field(default=None, ge=10, le=5_000)
    reset_every: int | None = Field(default=None, ge=100, le=50_000)
    nvme_fallback: bool | None = None
    chunked: bool | None = None
    chunk_length_m: float | None = Field(default=None, gt=2.0, le=200.0)
    chunk_overlap_kfs: int | None = Field(default=None, ge=0, le=30)
    importance_sampling: bool | None = None
    engine_version: EngineVersion = "native"
    spirula_quality: SpirulaQuality = "best"
    skybox: bool | None = None
    appearance_mode: AppearanceMode | None = None
    merge_mode: MergeMode | None = None

    @model_validator(mode="after")
    def _validate_slice_window(self) -> "JobCreateRequest":
        if self.slice_end_s <= self.slice_start_s:
            raise ValueError("slice_end_s must be strictly greater than slice_start_s.")
        python_only = self.camera_mode != "single_lens" or self.chunked or self.repair_blindspots
        if python_only and "engine_version" not in self.model_fields_set:
            self.engine_version = "v2"
        if self.engine_version in ("native", "spirula") and python_only:
            raise ValueError(f"The {self.engine_version} engine needs camera_mode single_lens, without chunked or repair_blindspots.")
        if self.engine_version != "spirula" and self.work_res > 2048:
            raise ValueError("work_res above 2048 needs the Spirula engine.")
        if self.engine_version == "spirula":
            from d2m.spirula.levels import LEVELS

            level = LEVELS[self.spirula_quality]
            self.tier = None
            self.work_res, self.iters, self.max_gaussians = level.image_size, level.steps, level.max_splats
        if self.engine_version == "native":
            # Fill in the recipe now: once stored, a default looks the same as a choice.
            from d2m.api.tiers import resolve_native_params

            self.tier = self.tier or "standard"
            iters, max_splats = resolve_native_params(self.tier, self.slice_end_s - self.slice_start_s)
            chosen = set(self.model_fields_set)
            if "work_res" not in chosen:
                self.work_res = 1024
            if "max_gaussians" not in chosen:
                self.max_gaussians = max_splats
            if self.iters is None:
                self.iters = iters
        return self


class JobRecord(BaseModel):
    """Persistent job record stored atomically under ``<jobs_dir>/<job_id>/job.json``."""

    job_id: str
    dataset_name: str
    status: JobStatus = "queued"
    current_stage: StageName | None = None
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    created_ts: float
    updated_ts: float
    started_ts: float | None = None
    finished_ts: float | None = None
    peak_vram_mb: float = 0.0
    error: str | None = None
    read_only: bool = False
    source_run_dir: str | None = None
    mock_mode: bool = False
    request: JobCreateRequest | None = None
    stages: list[StageCheckpoint] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """System, CUDA VRAM, gsplat patch, cache, and GPU mutex status."""

    status: Literal["ok"] = "ok"
    cuda_available: bool
    viewer: Literal["server", "browser"] = Field(
        default="server", description="Who draws the scenes: the server on an NVIDIA card, or the browser on any card."
    )
    gpu_name: str | None
    vram_total_mb: float
    vram_allocated_mb: float
    vram_reserved_mb: float
    vram_free_mb: float
    vram_hard_limit_mb: float
    gsplat_opacity_reset_status: str
    gsplat_version: str | None
    cache_dir: str
    cache_ascii_clean: bool
    active_gpu_owner: str | None
    ram_total_mb: float | None = None
    ram_avail_mb: float | None = None
    recommended_tier: TierId | None = None
    nvme_cache_free_gb: float | None = None


class DatasetItem(BaseModel):
    """Metadata for a discovered raw DJI ``.OSV`` clip."""

    name: str
    source: Literal["uploads", "data_dir"]
    size_bytes: int
    size_mb: float
    modified_ts: float


class UploadResponse(BaseModel):
    """Result of a streamed ``.OSV`` upload."""

    name: str
    source: Literal["uploads"] = "uploads"
    path: str
    size_bytes: int
    size_mb: float


class OSVInspectRequest(BaseModel):
    """Request body for ``POST /api/osv/inspect``."""

    dataset_name: str = Field(..., min_length=1, max_length=200)


class OSVStreamSummary(BaseModel):
    """Normalized summary for a single container stream reported by ``ffprobe``."""

    index: int
    codec_type: str
    codec_name: str
    codec_tag: str
    handler_name: str
    width: int | None = None
    height: int | None = None
    r_frame_rate: str | None = None
    nb_frames: int | None = None


class OSVInspectResponse(BaseModel):
    """Summary returned by ``POST /api/osv/inspect`` wrapping M1 ``probe_osv_file``."""

    dataset_name: str
    source: Literal["uploads", "data_dir"]
    file_name: str
    size_bytes: int
    size_mb: float
    duration_s: float | None = None
    format_name: str | None = None
    stream_count: int
    video_fisheye_indices: list[int]
    cam_meta_indices: list[int]
    cam_dbgi_indices: list[int]
    cam_camd_indices: list[int]
    thumbnail_indices: list[int]
    has_gps_or_meta: bool
    streams: list[OSVStreamSummary]
    anomalies: list[str]


class ViewerRenderRequest(BaseModel):
    """Frozen frame-render request schema for M7.P4 REST and WebSocket viewer endpoints."""

    model_config = ConfigDict(frozen=True)

    t_s: float | None = Field(default=None, ge=0.0)
    viewmat: list[list[float]] | None = None
    camera_mode: CameraMode = "fpv"
    width: int = Field(default=1280, ge=64, le=3840)
    height: int = Field(default=720, ge=64, le=2160)
    mode: FoveatedMode = "balanced"
    fov_deg: float = Field(default=70.0, gt=10.0, lt=160.0)
    gaze_xy: tuple[float, float] = (0.5, 0.5)
    debug_ring: bool = False
    reliability: bool = False
    fmt: ImageFormat = "jpeg"
    quality: int = Field(default=85, ge=10, le=100)


class ViewerPickRequest(BaseModel):
    """A click on the image that the viewer shows, to find which point of the scene it hit."""

    model_config = ConfigDict(frozen=True)

    viewmat: list[list[float]]
    width: int = Field(default=1280, ge=64, le=3840)
    height: int = Field(default=720, ge=64, le=2160)
    fov_deg: float = Field(default=70.0, gt=10.0, lt=160.0)
    xy: tuple[Annotated[float, Field(ge=0.0, le=1.0)], Annotated[float, Field(ge=0.0, le=1.0)]]


class ViewerPickResponse(BaseModel):
    """Where a click landed. ``point`` is in the scene's east, north, up metres, or null for empty space."""

    point: tuple[float, float, float] | None
    distance_m: float | None = None
    spread_m: float | None = None  # large when the click falls on an edge or in fog


class ViewerReleaseResponse(BaseModel):
    """Result of explicitly releasing an active viewer GPU session."""

    released: bool
    job_id: str
    vram_allocated_mb: float


class ArtifactItem(BaseModel):
    """Allowlisted downloadable artifact belonging to a job or imported run."""

    name: str
    size_bytes: int
    content_type: str


class JobLogsResponse(BaseModel):
    """Tail of worker stdout/stderr log lines for a job."""

    job_id: str
    lines: list[str]


class ViewerBundleResponse(BaseModel):
    """Engine-agnostic Scene Bundle metadata returned by ``GET /api/viewer/{id}/bundle`` (M3.1)."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    bundle_version: str = "1.0"
    scene_id: str
    engine: BundleEngine = "d2m_v2"
    coordinate_frame: str = "ENU_right_handed_meters"
    has_splat: bool
    has_skybox: bool
    has_path: bool
    has_frames: bool
    frame_count: int = Field(default=0, ge=0)
    frame_format: FrameFormat | None = None
    has_rig_extrinsics: bool = False
    has_collision: bool = False
    has_hitboxes: bool = False
    has_course: bool = False
    has_reliability: bool = False
    has_floor_plan: bool = False
    has_reflight: bool = False
    has_video: bool = False
    has_hologram_points: bool = False
    has_esdf: bool = False
    has_tsdf_mesh: bool = False
    has_tactical_map: bool = False
    has_diorama_splat: bool = False
    has_diorama_meta: bool = False
    synthesized_fallback: bool = False


class ReflightPlace(BaseModel):
    """A place worth flying to again. Positions are the scene's east, north, up metres."""

    pos: tuple[float, float, float]
    look_at: tuple[float, float, float]
    weak_cells: int
    reason: Literal["blurred", "barely_filmed"]
    advice: Literal["closer", "slower"]
    distance_m: float
    filmed_from_m: float


class ReflightResponse(BaseModel):
    """Contents of ``reflight.json``, the most useful place first."""

    places: list[ReflightPlace]
    has_map: bool = False


class CollisionMetaResponse(BaseModel):
    """Metadata for ``collision_grid.bin`` returned by ``GET /api/viewer/{id}/collision/meta``."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = "1.0"
    encoding: str = "zlib_packbits_xmajor_msb"
    origin: list[float]
    voxel_m: float
    dims: list[int]
    stats: dict[str, Any] = Field(default_factory=dict)


class EsdfMetaResponse(BaseModel):
    """Metadata for ``esdf_grid.bin`` returned by ``GET /api/viewer/{id}/esdf/meta`` (M4.7)."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = "1.0"
    encoding: str = "zlib_int8_xmajor"
    origin: list[float]
    voxel_m: float
    dims: list[int]
    esdf_min_m: float
    esdf_max_m: float
    scale: float
    offset: float
    stats: dict[str, Any] = Field(default_factory=dict)


class HitboxesPayload(BaseModel):
    """Payload for ``GET/PUT /api/viewer/{id}/hitboxes``."""

    schema_version: Literal["1.0"] = "1.0"
    coordinate_frame: Literal["ENU_right_handed_meters"] = "ENU_right_handed_meters"
    boxes: list[dict[str, Any]] = Field(default_factory=list)


CoursePreset = Literal["path_gates", "hover_box", "slalom", "custom"]


class CoursePayload(BaseModel):
    """Payload for ``GET/PUT /api/viewer/{id}/course`` (M3.4)."""

    schema_version: Literal["1.0"] = "1.0"
    coordinate_frame: Literal["ENU_right_handed_meters"] = "ENU_right_handed_meters"
    id: str
    title: str
    preset: CoursePreset = "path_gates"
    hover_dwell_s: float = 3.0
    best_time_s: float | None = None
    gates: list[dict[str, Any]] = Field(default_factory=list)
    ghost_samples: list[dict[str, Any]] = Field(default_factory=list)


class ViewerFrameItem(BaseModel):
    """Sanitized keyframe entry exposed by ``GET /api/viewer/{id}/frames`` (M3.5)."""

    frame_id: str
    frame_idx: int
    t_s: float
    pos: list[float]
    quat_wxyz: list[float]
    format: FrameFormat = "dual_fisheye"
    has_front: bool = False
    has_rear: bool = False
    has_equirect: bool = False


class ViewerFramesResponse(BaseModel):
    """Sanitized ``frames_index.json`` response without host filesystem paths (M3.5)."""

    job_id: str
    coordinate_frame: str = "ENU_right_handed_meters"
    frame_count: int
    rig_extrinsics: dict[str, Any] | None = None
    frames: list[ViewerFrameItem] = Field(default_factory=list)


class NearestFrameResponse(BaseModel):
    """Nearest captured 360° keyframe lookup response (M3.5)."""

    job_id: str
    frame: ViewerFrameItem
    distance_m: float
    prev_frame_id: str | None = None
    next_frame_id: str | None = None


class FloorPlanMetaResponse(BaseModel):
    """Metadata for ``floor_plan.png`` returned by ``GET /api/viewer/{id}/floor-plan/meta`` (M4.2)."""

    model_config = ConfigDict(extra="allow")

    origin: tuple[float, float]
    metres_per_px: float
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)
    floor_z: float
    cut_z: float
    area_m2: float = Field(default=0.0, ge=0.0)
