/**
 * TypeScript contract mirroring frozen docs/api/openapi.json (OpenAPI 3.1.0).
 * Do not diverge from backend Pydantic field names.
 */

export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";
export type StageName =
  | "extract"
  | "depth"
  | "pose"
  | "train"
  | "blindspots"
  | "render_bench";
export type StageStatus = "pending" | "running" | "completed" | "failed" | "skipped";
export type RepairBackend = "telea_depth" | "none" | "auto" | "difix";
export type FoveatedMode = "off" | "balanced" | "aggressive";
export type CameraMode = "fpv" | "chase" | "overview" | "free";
export type FlightMode = "N" | "S" | "M";
export type StickMode = "mode1" | "mode2" | "mode3";
export type SimCameraView = "fpv" | "chase" | "los";
export type ViewerMode = "playback" | "free" | "simulator";
export type TrainCameraMode = "single_lens" | "cubemap" | "fisheye";
export type TierId = "quick" | "standard" | "ultra" | "ultra_plus";
export type EngineVersion = "v1" | "v2" | "native" | "spirula";
export type AppearanceMode = "none" | "affine" | "bilagrid";
export type MergeMode = "neighbor_dedup" | "voronoi_global";
export type ImageFormat = "jpeg" | "webp";
export type BundleEngine = "d2m_v1" | "d2m_v2" | "devenav" | "spirula";
export type FrameFormat = "dual_fisheye" | "equirect";
export type DatasetSource = "uploads" | "data_dir";

export interface HealthResponse {
  status: "ok";
  cuda_available: boolean;
  /** Who draws the scenes: the server (NVIDIA only) or this browser. */
  viewer?: "server" | "browser";
  gpu_name: string | null;
  vram_total_mb: number;
  vram_allocated_mb: number;
  vram_reserved_mb: number;
  vram_free_mb: number;
  vram_hard_limit_mb: number;
  gsplat_opacity_reset_status: string;
  gsplat_version: string | null;
  cache_dir: string;
  cache_ascii_clean: boolean;
  active_gpu_owner: string | null;
  ram_total_mb?: number | null;
  ram_avail_mb?: number | null;
  recommended_tier?: TierId | null;
  nvme_cache_free_gb?: number | null;
}

export interface TierEta {
  extract_s: number;
  depth_s: number;
  pose_s: number;
  train_s: number;
  blindspots_s: number;
  render_bench_s: number;
  total_s: number;
  min_s: number;
  max_s: number;
}

export interface TierSpec {
  id: TierId;
  label: string;
  target_gpu: string;
  m1_resize: number;
  m3_work_res: number;
  m4_work_res: number;
  iters: number;
  max_gaussians: number;
  grow_grad2d: number;
  refine_every: number;
  reset_every: number;
  kf_spacing_s: number;
  kf_cap: number;
  est_120s_min_s: number;
  est_120s_max_s: number;
  peak_vram_mb_est: number;
  est_ram_120s_mb: number;
  est_ram_mb?: number;
  nvme_fallback_recommended?: boolean;
  recommended_default?: boolean;
  description?: string;
  eta_120s?: TierEta;
  max_train_kfs_120s?: number;
  chunked?: boolean;
  importance_sampling?: boolean;
  engine_version?: EngineVersion;
  v2_features?: string[];
  native_iters?: number;
  native_max_gaussians?: number;
}

export type SpirulaQuality = "fast" | "standard" | "best" | "maximum";

/** What this computer can train with (engines_payload in tiers.py). */
export interface EnginesInfo {
  nvidia: boolean;
  native: { available: boolean; reason: string | null };
  spirula: {
    level: "ok" | "slow" | "unsupported" | "unknown";
    message: string;
    installed: boolean;
    levels: Record<SpirulaQuality, { image_size: number; steps: number; max_splats: number; train_s: number }>;
  };
}

export interface TiersResponse {
  recommended_tier: TierId;
  vram_total_mb: number;
  ram_total_mb: number;
  avail_ram_mb: number;
  nvme_cache_free_gb: number;
  native_engine_ready?: boolean;
  engines?: EnginesInfo;
  tiers: TierSpec[];
}

export interface DatasetItem {
  name: string;
  source: DatasetSource;
  size_bytes: number;
  size_mb: number;
  modified_ts: number;
}

export interface UploadResponse {
  name: string;
  source: "uploads";
  path: string;
  size_bytes: number;
  size_mb: number;
}

export interface OSVInspectRequest {
  dataset_name: string;
}

export interface OSVStreamSummary {
  index: number;
  codec_type: string;
  codec_name: string;
  codec_tag: string;
  handler_name: string;
  width: number | null;
  height: number | null;
  r_frame_rate: string | null;
  nb_frames: number | null;
}

export interface OSVInspectResponse {
  dataset_name: string;
  source: DatasetSource;
  file_name: string;
  size_bytes: number;
  size_mb: number;
  duration_s: number | null;
  format_name: string | null;
  stream_count: number;
  video_fisheye_indices: number[];
  cam_meta_indices: number[];
  cam_dbgi_indices: number[];
  cam_camd_indices: number[];
  thumbnail_indices: number[];
  has_gps_or_meta: boolean;
  streams: OSVStreamSummary[];
  anomalies: string[];
}

export interface StageCheckpoint {
  name: StageName;
  status: StageStatus;
  started_ts: number | null;
  finished_ts: number | null;
  elapsed_s: number | null;
  exit_code: number | null;
  peak_vram_mb: number | null;
  error: string | null;
  output_dir: string | null;
}

export interface JobCreateRequest {
  dataset_name: string;
  slice_start_s?: number;
  slice_end_s?: number;
  work_res?: number;
  max_gaussians?: number;
  repair_blindspots?: boolean;
  repair_backend?: RepairBackend;
  mock_mode?: boolean;
  tier?: TierId;
  camera_mode?: TrainCameraMode;
  indoor?: boolean;
  iters?: number;
  grow_grad2d?: number;
  refine_every?: number;
  reset_every?: number;
  nvme_fallback?: boolean;
  chunked?: boolean;
  chunk_length_m?: number;
  chunk_overlap_kfs?: number;
  importance_sampling?: boolean;
  engine_version?: EngineVersion;
  spirula_quality?: SpirulaQuality;
  skybox?: boolean;
  appearance_mode?: AppearanceMode;
  merge_mode?: MergeMode;
}

export interface JobMetrics {
  scene_path?: string;
  splat_path?: string;
  path_json?: string;
  benchmark_json?: string;
  gaussian_count?: number;
  psnr_onpath_db?: number;
  exp_matched_psnr_db?: number;
  exp_matched_ssim?: number;
  sampson_median_px?: number;
  sampson_p90_px?: number;
  cross_lens_overlap_px?: number;
  camera_mode?: TrainCameraMode | string;
  tier?: TierId | string;
  chunking?: Record<string, unknown> | null;
  fps_median?: number;
  total_s?: number;
  [key: string]: unknown;
}

export interface JobRecord {
  job_id: string;
  dataset_name: string;
  status: JobStatus;
  current_stage: StageName | null;
  progress_pct: number;
  created_ts: number;
  updated_ts: number;
  started_ts: number | null;
  finished_ts: number | null;
  peak_vram_mb: number;
  error: string | null;
  read_only: boolean;
  source_run_dir: string | null;
  mock_mode: boolean;
  request: JobCreateRequest | null;
  stages: StageCheckpoint[];
  metrics: JobMetrics;
}

export interface ArtifactItem {
  name: string;
  size_bytes: number;
  content_type: string;
}

export interface JobLogsResponse {
  job_id: string;
  lines: string[];
}

export interface CompareE6Response {
  candidate_run_id: string;
  baseline_run_id: string;
  dataset: string;
  deltas: {
    psnr_onpath_db: number | null;
    ssim_onpath: number | null;
    lpips_onpath: number | null;
    psnr_offpath_1_4m_db: number | null;
    path_closure_horiz_m: number | null;
    path_closure_vert_m: number | null;
  };
  speedups: {
    total_x: number | null;
    pose_x: number | null;
  };
  vram: {
    peak_vram_mb: number;
    limit_mb: number;
    pass: boolean;
  };
  warnings: string[];
}

export interface JobStreamMessage {
  type: "snapshot" | "update" | "terminal" | "error";
  job_id?: string;
  status?: JobStatus;
  current_stage?: StageName | null;
  progress_pct?: number;
  vram_mb?: number;
  active_gpu_owner?: string | null;
  stages?: StageCheckpoint[];
  log_lines?: string[];
  error?: string | null;
  detail?: string;
}

export interface PathFrame {
  frame_idx: number;
  t_s: number;
  pos: [number, number, number];
  quat_wxyz: [number, number, number, number];
}

export interface PathJson {
  schema_version?: string;
  enu_origin_m?: [number, number, number];
  frame_count?: number;
  duration_s?: number;
  total_length_m?: number;
  frames: PathFrame[];
}

export interface ViewerRenderRequest {
  t_s?: number | null;
  viewmat?: number[][] | null;
  camera_mode?: CameraMode;
  width?: number;
  height?: number;
  mode?: FoveatedMode;
  fov_deg?: number;
  gaze_xy?: [number, number];
  debug_ring?: boolean;
  reliability?: boolean;
  fmt?: ImageFormat;
  quality?: number;
}

export interface SceneNote {
  id: string;
  pos: [number, number, number];
  text: string;
}

export interface ViewerPick {
  point: [number, number, number] | null;
  distance_m: number | null;
  spread_m: number | null;
}

export interface ViewerFrameMeta {
  type: "frame";
  mode: FoveatedMode;
  width: number;
  height: number;
  fmt: ImageFormat;
  bytes_len: number;
  gpu_ms: number;
  encode_ms: number;
  total_ms: number;
  fps_gpu_est: number;
  vram_mb: number;
  t_s?: number;
  camera_mode?: CameraMode;
  camera_pos?: [number, number, number];
}

export interface ViewerReleaseResponse {
  released: boolean;
  job_id: string;
  vram_allocated_mb: number;
}

export interface ViewerBundleResponse {
  job_id: string;
  bundle_version: string;
  scene_id: string;
  engine: BundleEngine;
  coordinate_frame: string;
  has_splat: boolean;
  has_skybox: boolean;
  has_path: boolean;
  has_frames: boolean;
  frame_count: number;
  frame_format: FrameFormat | null;
  has_rig_extrinsics: boolean;
  has_collision: boolean;
  has_hitboxes: boolean;
  has_course: boolean;
  has_reliability?: boolean;
  has_floor_plan?: boolean;
  has_reflight?: boolean;
  has_video?: boolean;
  has_hologram_points?: boolean;
  has_esdf?: boolean;
  has_tsdf_mesh?: boolean;
  has_tactical_map?: boolean;
  has_diorama_splat?: boolean;
  has_diorama_meta?: boolean;
  synthesized_fallback: boolean;
}

export interface DioramaMeta {
  version: number;
  source_file: string;
  is_indoor: boolean;
  floor_z: number;
  ceiling_z: number | null;
  default_cut_z: number;
  crop_bounds_enu: {
    min: [number, number, number];
    max: [number, number, number];
  };
  size_bytes: number;
  counts: {
    raw: number;
    dropped_bounds: number;
    dropped_opacity: number;
    dropped_scale: number;
    dropped_sky_color: number;
    dropped_isolated: number;
    dropped_cap: number;
    kept: number;
  };
  params: {
    min_opacity: number;
    max_scale_m: number;
    margin_xy_m: number;
    max_splats: number;
    keep_sky: boolean;
  };
}

export interface CollisionMeta {
  schema_version: string;
  encoding: string;
  origin: [number, number, number];
  voxel_m: number;
  dims: [number, number, number];
  stats?: {
    solid_voxels?: number;
    path_blocked_pct?: number;
    ray_hit_pct?: number;
    [key: string]: unknown;
  };
}

export type HitboxType = "aabb" | "obb";
export type HitboxKind = "building" | "obstacle" | "nofly";

export interface HitboxItem {
  id: string;
  label: string;
  type: HitboxType;
  kind: HitboxKind;
  center: [number, number, number];
  size: [number, number, number];
  quat_wxyz?: [number, number, number, number];
}

export interface HitboxesFile {
  schema_version: "1.0";
  coordinate_frame: "ENU_right_handed_meters";
  boxes: HitboxItem[];
}

export type CoursePreset = "path_gates" | "hover_box" | "slalom" | "custom";
export type CourseAssetType = "yellow_ring" | "start_arch" | "finish_arch" | "boost_ring" | "pylon";

export interface CourseGate {
  id: string;
  label: string;
  pos: [number, number, number];
  normal: [number, number, number];
  radius_m: number;
  asset_type?: CourseAssetType;
  color?: string;
}

export interface GhostSample {
  t_s: number;
  pos: [number, number, number];
  quat_wxyz: [number, number, number, number];
}

export interface CourseFile {
  schema_version: "1.0";
  coordinate_frame: "ENU_right_handed_meters";
  id: string;
  title: string;
  preset: CoursePreset;
  hover_dwell_s: number;
  best_time_s?: number | null;
  gates: CourseGate[];
  ghost_samples?: GhostSample[];
}

export interface ViewerFrameItem {
  frame_id: string;
  frame_idx: number;
  t_s: number;
  pos: [number, number, number];
  quat_wxyz: [number, number, number, number];
  format: FrameFormat;
  has_front: boolean;
  has_rear: boolean;
  has_equirect: boolean;
}

export interface ViewerFramesResponse {
  job_id: string;
  coordinate_frame: string;
  frame_count: number;
  rig_extrinsics?: Record<string, unknown> | null;
  frames: ViewerFrameItem[];
}

export interface NearestFrameResponse {
  job_id: string;
  frame: ViewerFrameItem;
  distance_m: number;
  prev_frame_id: string | null;
  next_frame_id: string | null;
}

/** A place worth flying to again, from GET /api/viewer/{id}/reflight. */
export interface ReflightPlace {
  pos: [number, number, number];
  look_at: [number, number, number];
  weak_cells: number;
  reason: "blurred" | "barely_filmed";
  advice: "closer" | "slower";
  distance_m: number;
  filmed_from_m: number;
}

export interface ReflightPlan {
  places: ReflightPlace[];
  has_map: boolean;
}

export interface FloorPlanMeta {
  origin: [number, number];
  metres_per_px: number;
  width: number;
  height: number;
  floor_z: number;
  cut_z: number;
  area_m2: number;
  [key: string]: unknown;
}

export interface EsdfMeta {
  schema_version: string;
  encoding: string;
  origin: [number, number, number];
  voxel_m: number;
  dims: [number, number, number];
  esdf_min_m: number;
  esdf_max_m: number;
  scale: number;
  offset: number;
  stats?: Record<string, unknown>;
}

export interface TacticalDoor {
  x: number;
  y: number;
  angle_rad: number;
  width_m: number;
  source?: string;
}

export interface TacticalCircle {
  x: number;
  y: number;
  r: number;
  source?: string;
}

export interface TacticalCar {
  cx: number;
  cy: number;
  length_m: number;
  width_m: number;
  yaw_rad: number;
}

export interface TacticalFloorLayer {
  index: number;
  label: string;
  floor_z: number;
  ceil_z: number;
  slice_z_min: number;
  slice_z_max: number;
  seen_polys: Array<Array<[number, number]>>;
  indoor_polys: Array<Array<[number, number]>>;
  wall_polys: Array<Array<[number, number]>>;
  wall_segments: Array<[number, number, number, number]>;
  doors: TacticalDoor[];
  poles: TacticalCircle[];
  trees: TacticalCircle[];
  cars: TacticalCar[];
  stats: {
    wall_polys: number;
    wall_segments?: number;
    indoor_polys?: number;
    doors: number;
    poles: number;
    trees: number;
    cars: number;
    suppressed_clutter_cells: number;
  };
}

export interface TacticalMapFile {
  schema_version: string;
  coordinate_frame: string;
  palette: string;
  semantic_ai: string;
  bounds: {
    min_x: number;
    max_x: number;
    min_y: number;
    max_y: number;
  };
  floors: TacticalFloorLayer[];
}
