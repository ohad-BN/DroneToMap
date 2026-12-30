import type {
  ArtifactItem,
  CompareE6Response,
  DatasetItem,
  DioramaMeta,
  HealthResponse,
  JobCreateRequest,
  JobLogsResponse,
  JobRecord,
  OSVInspectResponse,
  PathJson,
  TiersResponse,
  UploadResponse,
  CollisionMeta,
  CourseFile,
  CoursePreset,
  EsdfMeta,
  FloorPlanMeta,
  HitboxesFile,
  NearestFrameResponse,
  ViewerFramesResponse,
  ViewerBundleResponse,
  ViewerReleaseResponse,
  ReflightPlan,
  SceneNote,
  TacticalMapFile,
  ViewerPick,
  ViewerRenderRequest,
} from "./types";

export class ApiError extends Error {
  public readonly status: number;
  public readonly detail: string;

  constructor(status: number, detail: string) {
    super(`API ${status}: ${detail}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/+$/, "") ?? "";

export function apiUrl(path: string): string {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE}${normalized}`;
}

export function wsUrl(path: string): string {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  if (API_BASE) {
    const u = new URL(API_BASE);
    u.protocol = u.protocol === "https:" ? "wss:" : "ws:";
    u.pathname = normalized;
    u.search = "";
    return u.toString();
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}${normalized}`;
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown };
    if (typeof body?.detail === "string") return body.detail;
    if (body?.detail !== undefined) return JSON.stringify(body.detail);
  } catch {
    // ignore non-JSON body
  }
  return res.statusText || "Request failed";
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(path), {
    ...init,
    headers: {
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return (await res.json()) as T;
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health", { signal });
}

export function getTiers(signal?: AbortSignal): Promise<TiersResponse> {
  return requestJson<TiersResponse>("/api/tiers", { signal });
}

export function getDatasets(signal?: AbortSignal): Promise<DatasetItem[]> {
  return requestJson<DatasetItem[]>("/api/datasets", { signal });
}

export interface UploadProgress {
  loaded: number;
  total: number;
  pct: number;
  speedBps: number;
  etaS: number | null;
}

export interface UploadHandle {
  promise: Promise<UploadResponse>;
  abort: () => void;
}

export function uploadOsvWithProgress(
  file: File,
  onProgress?: (progress: UploadProgress) => void
): UploadHandle {
  const xhr = new XMLHttpRequest();
  const startedAt = performance.now();

  const promise = new Promise<UploadResponse>((resolve, reject) => {
    xhr.open("POST", apiUrl("/api/datasets/upload"), true);

    xhr.upload.onprogress = (ev) => {
      if (!onProgress || !ev.lengthComputable) return;
      const elapsedS = Math.max((performance.now() - startedAt) / 1000, 0.05);
      const speedBps = ev.loaded / elapsedS;
      const remaining = Math.max(0, ev.total - ev.loaded);
      onProgress({
        loaded: ev.loaded,
        total: ev.total,
        pct: ev.total > 0 ? Math.min(100, (ev.loaded / ev.total) * 100) : 0,
        speedBps,
        etaS: speedBps > 0 ? remaining / speedBps : null,
      });
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as UploadResponse);
        } catch {
          reject(new ApiError(xhr.status, "Invalid JSON response from upload endpoint."));
        }
        return;
      }
      let detail = xhr.statusText || "Upload failed";
      try {
        const parsed = JSON.parse(xhr.responseText) as { detail?: string };
        if (typeof parsed.detail === "string") detail = parsed.detail;
      } catch {
        // ignore
      }
      reject(new ApiError(xhr.status, detail));
    };

    xhr.onerror = () => reject(new ApiError(0, "Network error during upload."));
    xhr.onabort = () => reject(new ApiError(0, "Upload cancelled."));

    const form = new FormData();
    form.append("file", file, file.name);
    xhr.send(form);
  });

  return {
    promise,
    abort: () => xhr.abort(),
  };
}

export function inspectOsv(datasetName: string): Promise<OSVInspectResponse> {
  return requestJson<OSVInspectResponse>("/api/osv/inspect", {
    method: "POST",
    body: JSON.stringify({ dataset_name: datasetName }),
  });
}

export function createJob(payload: JobCreateRequest): Promise<JobRecord> {
  return requestJson<JobRecord>("/api/jobs", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listJobs(signal?: AbortSignal): Promise<JobRecord[]> {
  return requestJson<JobRecord[]>("/api/jobs", { signal });
}

export function getJob(jobId: string, signal?: AbortSignal): Promise<JobRecord> {
  return requestJson<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`, { signal });
}

export function getJobLogs(jobId: string, lines = 200): Promise<JobLogsResponse> {
  return requestJson<JobLogsResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/logs?lines=${encodeURIComponent(String(lines))}`
  );
}

export function cancelJob(jobId: string): Promise<JobRecord> {
  return requestJson<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
  });
}

export function resumeJob(jobId: string): Promise<JobRecord> {
  return requestJson<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}/resume`, {
    method: "POST",
  });
}

export function listJobArtifacts(jobId: string, signal?: AbortSignal): Promise<ArtifactItem[]> {
  return requestJson<ArtifactItem[]>(`/api/jobs/${encodeURIComponent(jobId)}/artifacts`, {
    signal,
  });
}

export function artifactUrl(jobId: string, name: string): string {
  return apiUrl(`/api/jobs/${encodeURIComponent(jobId)}/artifacts/${encodeURIComponent(name)}`);
}

export function compareJobE6(jobId: string, signal?: AbortSignal): Promise<CompareE6Response> {
  return requestJson<CompareE6Response>(`/api/jobs/${encodeURIComponent(jobId)}/compare/e6`, {
    signal,
  });
}

export function getViewerPath(jobId: string, signal?: AbortSignal): Promise<PathJson> {
  return requestJson<PathJson>(`/api/viewer/${encodeURIComponent(jobId)}/path`, { signal });
}

export function getViewerBundle(
  jobId: string,
  signal?: AbortSignal
): Promise<ViewerBundleResponse> {
  return requestJson<ViewerBundleResponse>(
    `/api/viewer/${encodeURIComponent(jobId)}/bundle`,
    { signal }
  );
}

export function getViewerCollisionMeta(
  jobId: string,
  signal?: AbortSignal
): Promise<CollisionMeta> {
  return requestJson<CollisionMeta>(
    `/api/viewer/${encodeURIComponent(jobId)}/collision/meta`,
    { signal }
  );
}

export async function getViewerCollisionGrid(
  jobId: string,
  signal?: AbortSignal
): Promise<Uint8Array> {
  const res = await fetch(apiUrl(`/api/viewer/${encodeURIComponent(jobId)}/collision/grid`), {
    signal,
  });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return new Uint8Array(await res.arrayBuffer());
}

export function getViewerHitboxes(
  jobId: string,
  signal?: AbortSignal
): Promise<HitboxesFile> {
  return requestJson<HitboxesFile>(
    `/api/viewer/${encodeURIComponent(jobId)}/hitboxes`,
    { signal }
  );
}

export function getViewerCourse(
  jobId: string,
  preset: CoursePreset = "path_gates",
  signal?: AbortSignal
): Promise<CourseFile> {
  return requestJson<CourseFile>(
    `/api/viewer/${encodeURIComponent(jobId)}/course?preset=${encodeURIComponent(preset)}`,
    { signal }
  );
}

export function putViewerCourse(
  jobId: string,
  course: CourseFile
): Promise<CourseFile> {
  return requestJson<CourseFile>(
    `/api/viewer/${encodeURIComponent(jobId)}/course`,
    { method: "PUT", body: JSON.stringify(course) }
  );
}

export function viewerFloorPlanUrl(jobId: string): string {
  return apiUrl(`/api/viewer/${encodeURIComponent(jobId)}/floor-plan`);
}

export function getViewerFloorPlanMeta(
  jobId: string,
  signal?: AbortSignal
): Promise<FloorPlanMeta> {
  return requestJson<FloorPlanMeta>(
    `/api/viewer/${encodeURIComponent(jobId)}/floor-plan/meta`,
    { signal }
  );
}

export async function getViewerHologramPoints(
  jobId: string,
  signal?: AbortSignal
): Promise<ArrayBuffer> {
  const res = await fetch(
    apiUrl(`/api/viewer/${encodeURIComponent(jobId)}/hologram-points`),
    { signal }
  );
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return res.arrayBuffer();
}

export function getViewerEsdfMeta(
  jobId: string,
  signal?: AbortSignal
): Promise<EsdfMeta> {
  return requestJson<EsdfMeta>(
    `/api/viewer/${encodeURIComponent(jobId)}/esdf/meta`,
    { signal }
  );
}

export async function getViewerEsdfGrid(
  jobId: string,
  signal?: AbortSignal
): Promise<Uint8Array> {
  const res = await fetch(apiUrl(`/api/viewer/${encodeURIComponent(jobId)}/esdf`), {
    signal,
  });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return new Uint8Array(await res.arrayBuffer());
}

export async function getViewerTsdfMesh(
  jobId: string,
  signal?: AbortSignal
): Promise<Uint8Array> {
  const res = await fetch(apiUrl(`/api/viewer/${encodeURIComponent(jobId)}/tsdf-mesh`), {
    signal,
  });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return new Uint8Array(await res.arrayBuffer());
}

export function getViewerTacticalMap(
  jobId: string,
  signal?: AbortSignal
): Promise<TacticalMapFile> {
  return requestJson<TacticalMapFile>(
    `/api/viewer/${encodeURIComponent(jobId)}/tactical-map`,
    { signal }
  );
}

export function viewerDioramaSplatUrl(jobId: string): string {
  return apiUrl(`/api/viewer/${encodeURIComponent(jobId)}/diorama-splat`);
}

export function getViewerDioramaMeta(
  jobId: string,
  signal?: AbortSignal
): Promise<DioramaMeta> {
  return requestJson<DioramaMeta>(
    `/api/viewer/${encodeURIComponent(jobId)}/diorama-meta`,
    { signal }
  );
}

export function getViewerReflight(jobId: string, signal?: AbortSignal): Promise<ReflightPlan> {
  return requestJson<ReflightPlan>(`/api/viewer/${encodeURIComponent(jobId)}/reflight`, { signal });
}

export function viewerReflightMapUrl(jobId: string): string {
  return apiUrl(`/api/viewer/${encodeURIComponent(jobId)}/reflight/map`);
}

export function viewerVideoUrl(jobId: string): string {
  return apiUrl(`/api/viewer/${encodeURIComponent(jobId)}/video`);
}

export async function getViewerNotes(jobId: string, signal?: AbortSignal): Promise<SceneNote[]> {
  return (await requestJson<{ notes: SceneNote[] }>(`/api/viewer/${encodeURIComponent(jobId)}/notes`, { signal })).notes;
}

/** Replaces all notes of the scene. */
export async function putViewerNotes(jobId: string, notes: SceneNote[]): Promise<SceneNote[]> {
  return (
    await requestJson<{ notes: SceneNote[] }>(`/api/viewer/${encodeURIComponent(jobId)}/notes`, {
      method: "PUT",
      body: JSON.stringify({ notes }),
    })
  ).notes;
}

export function getViewerFrames(
  jobId: string,
  signal?: AbortSignal
): Promise<ViewerFramesResponse> {
  return requestJson<ViewerFramesResponse>(
    `/api/viewer/${encodeURIComponent(jobId)}/frames`,
    { signal }
  );
}

export function getNearestViewerFrame(
  jobId: string,
  pos: [number, number, number],
  signal?: AbortSignal
): Promise<NearestFrameResponse> {
  const q = new URLSearchParams({
    x: String(pos[0]),
    y: String(pos[1]),
    z: String(pos[2]),
  });
  return requestJson<NearestFrameResponse>(
    `/api/viewer/${encodeURIComponent(jobId)}/frames/nearest?${q.toString()}`,
    { signal }
  );
}

export function viewerFrameImageUrl(
  jobId: string,
  frameId: string,
  lens: "equirect" | "front" | "rear"
): string {
  return apiUrl(
    `/api/viewer/${encodeURIComponent(jobId)}/frames/${encodeURIComponent(frameId)}/image?lens=${encodeURIComponent(lens)}`
  );
}

export interface SnapshotResult {
  blob: Blob;
  gpuMs: number;
  encodeMs: number;
  vramMb: number;
  fpsGpu: number;
}

/** The point of the scene under a click; xy is 0..1 across the rendered image. */
export function pickViewerPoint(
  jobId: string,
  body: Required<Pick<ViewerRenderRequest, "viewmat" | "width" | "height" | "fov_deg">> & { xy: [number, number] }
): Promise<ViewerPick> {
  return requestJson<ViewerPick>(`/api/viewer/${encodeURIComponent(jobId)}/pick`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function renderViewerSnapshot(
  jobId: string,
  body: ViewerRenderRequest
): Promise<SnapshotResult> {
  const res = await fetch(apiUrl(`/api/viewer/${encodeURIComponent(jobId)}/render`), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  const blob = await res.blob();
  return {
    blob,
    gpuMs: Number(res.headers.get("X-D2M-GPU-MS") ?? 0),
    encodeMs: Number(res.headers.get("X-D2M-Encode-MS") ?? 0),
    vramMb: Number(res.headers.get("X-D2M-VRAM-MB") ?? 0),
    fpsGpu: Number(res.headers.get("X-D2M-FPS-GPU") ?? 0),
  };
}

export function releaseViewerSession(jobId: string): Promise<ViewerReleaseResponse> {
  return requestJson<ViewerReleaseResponse>(
    `/api/viewer/${encodeURIComponent(jobId)}/release`,
    { method: "POST" }
  );
}
