import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { AlertCircle, Gamepad2, Loader2, Sliders } from "lucide-react";
import {
  artifactUrl,
  getJob,
  getNearestViewerFrame,
  getViewerBundle,
  getViewerDioramaMeta,
  getViewerFloorPlanMeta,
  getViewerHologramPoints,
  getViewerNotes,
  getViewerReflight,
  viewerDioramaSplatUrl,
  viewerFloorPlanUrl,
  viewerReflightMapUrl,
  viewerVideoUrl,
  getHealth,
  pickViewerPoint,
  putViewerNotes,
  getViewerCollisionGrid,
  getViewerCollisionMeta,
  getViewerCourse,
  getViewerEsdfGrid,
  getViewerEsdfMeta,
  getViewerFrames,
  getViewerHitboxes,
  getViewerPath,
  getViewerTacticalMap,
  getViewerTsdfMesh,
  putViewerCourse,
  renderViewerSnapshot,
} from "../api/client";
import type {
  CameraMode,
  CourseAssetType,
  CourseFile,
  CoursePreset,
  DioramaMeta,
  FlightMode,
  FloorPlanMeta,
  FoveatedMode,
  JobRecord,
  ReflightPlace,
  ReflightPlan,
  SceneNote,
  SimCameraView,
  TacticalMapFile,
  ViewerFrameItem,
  ViewerFrameMeta,
  ViewerMode,
  ViewerRenderRequest,
} from "../api/types";
import { BuilderToolbar } from "../components/BuilderToolbar";
import { FlightHud } from "../components/FlightHud";
import { FloorPlanModal } from "../components/FloorPlanModal";
import { HitboxLegend } from "../components/HitboxLegend";
import { HologramOverview3D } from "../components/HologramOverview3D";
import { NotesPanel } from "../components/NotesPanel";
import { ReflightPanel } from "../components/ReflightPanel";
import { SceneMinimap } from "../components/SceneMinimap";
import { FoveatedHud, type ViewerTool } from "../components/FoveatedHud";
import { MeasureOverlay, type MeasurePoint } from "../components/MeasureOverlay";
import { PlaybackDock } from "../components/PlaybackDock";
import { RouteOverlayCanvas } from "../components/RouteOverlayCanvas";
import { SimControlsDrawer } from "../components/SimControlsDrawer";
import { StreetViewModal } from "../components/StreetViewModal";
import { useToast } from "../components/ToastProvider";
import {
  chaseViewmat,
  dollyFreeCamera,
  freeCameraFromViewmat,
  freeCameraLookingAt,
  losViewmat,
  moveFreeCamera,
  rotateFreeCamera,
  viewmatFromFreeCamera,
  viewmatFromPose,
  type FreeCameraState,
  type Mat4,
  type Vec3,
} from "../viewer/cameraMath";
import { CollisionWorld, type SixDirProbes } from "../viewer/collisionWorld";
import {
  computePlacementAhead,
  createEmptyCustomCourse,
  deleteGate,
  placeAssetAtDrone,
  resizeGate,
  rotateGateYaw,
} from "../viewer/courseBuilder";
import { CourseEngine, type CourseProgress } from "../viewer/courseEngine";
import { CrashTracker, type CrashSnapshot } from "../viewer/crashTracker";
import {
  DEFAULT_HITBOX_VISIBILITY,
  type HitboxRenderStyle,
  type HitboxScope,
  type HitboxVisibility,
} from "../viewer/hitboxShaders";
import {
  createSimState,
  FlightPhysicsEngine,
  type SimConfig,
  type SimState,
} from "../viewer/flightPhysics";
import {
  DEFAULT_INPUT_CONFIG,
  InputManager,
  type GamepadSnapshot,
  type InputConfig,
} from "../viewer/inputManager";
import { RaceManager, type RaceSnapshot } from "../viewer/raceManager";
import { sampleRacingSpline, type RacingSplinePoint } from "../viewer/racingLine";
import { computeSceneBounds, type SceneBounds } from "../viewer/sceneBounds";
import { SimOverlay3D } from "../viewer/simOverlay3d";
import { selectDioramaSplatUrl } from "../viewer/dioramaModel";
import { decodeCompressedD2mmMesh, type TsdfSurfaceMesh } from "../viewer/tsdfMeshLoader";
import { buildGreedyVoxelMeshFromGrid, type GreedyMeshResult } from "../viewer/voxelMesher";
import { TrajectoryController } from "../viewer/trajectory";
import { BrowserFrameClient } from "../viewer/browserRenderer";
import { ViewerWsClient } from "../viewer/viewerWs";

const FOV_DEG = 70;
const FOVEA_CYCLE: FoveatedMode[] = ["off", "balanced", "aggressive"];
const FLIGHT_MODE_CYCLE: FlightMode[] = ["N", "S", "M"];
const SIM_VIEW_CYCLE: SimCameraView[] = ["fpv", "chase", "los"];

function alignedRenderSize(preset: "720p" | "1080p"): { width: number; height: number } {
  const maxW = preset === "1080p" ? 1920 : 1280;
  const maxH = preset === "1080p" ? 1080 : 720;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const vw = Math.max(320, Math.round(window.innerWidth * dpr));
  const vh = Math.max(240, Math.round(window.innerHeight * dpr));
  const scale = Math.min(maxW / vw, maxH / vh, 1);
  const w = Math.max(256, Math.round((vw * scale) / 16) * 16);
  const h = Math.max(144, Math.round((vh * scale) / 16) * 16);
  return { width: w, height: h };
}

const FREE_SPEED_MPS = 2;
const FREE_CAMERA_RADIUS_M = 0.25;
const FAR_FROM_PATH_M = 3;

export function ViewerPage() {
  const { jobId } = useParams();
  const toast = useToast();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<ViewerWsClient | BrowserFrameClient | null>(null);
  /** Whether this browser draws the scene, because the server has no NVIDIA card. Null until known. */
  const [inBrowser, setInBrowser] = useState<boolean | null>(() =>
    new URLSearchParams(window.location.search).get("render") === "browser" ? true : null
  );
  const [loadedPart, setLoadedPart] = useState<number | null>(null);

  const [job, setJob] = useState<JobRecord | null>(null);
  const [trajectory, setTrajectory] = useState<TrajectoryController | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [connected, setConnected] = useState(false);
  const [conflictDetail, setConflictDetail] = useState<string | null>(null);
  const [showMap3D, setShowMap3D] = useState(false);
  const showMap3DRef = useRef(false);
  showMap3DRef.current = showMap3D;
  const [meta, setMeta] = useState<ViewerFrameMeta | null>(null);
  const [hasFirstFrame, setHasFirstFrame] = useState(false);

  const [tS, setTS] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [reverse, setReverse] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [loop, setLoop] = useState(true);
  const [cameraMode, setCameraMode] = useState<CameraMode>("fpv");
  const [showRoute, setShowRoute] = useState(true);
  const [foveatedMode, setFoveatedMode] = useState<FoveatedMode>("off");
  const [debugRing, setDebugRing] = useState(false);
  const [reliability, setReliability] = useState(false);
  const [hasReliability, setHasReliability] = useState(false);
  const reliabilityRef = useRef(false);
  const [hasFloorPlan, setHasFloorPlan] = useState(false);
  const [hasHologramPoints, setHasHologramPoints] = useState(false);
  const [hasDioramaSplat, setHasDioramaSplat] = useState(false);
  const [hasSplat, setHasSplat] = useState(false);
  const [dioramaMeta, setDioramaMeta] = useState<DioramaMeta | null>(null);
  const [tacticalMap, setTacticalMap] = useState<TacticalMapFile | null>(null);
  const [bundleEngine, setBundleEngine] = useState<string | null>(null);
  const [physicsBadge, setPhysicsBadge] = useState<"ESDF · TSDF" | "Voxel" | "Boxes" | null>(null);
  const [floorPlanMeta, setFloorPlanMeta] = useState<FloorPlanMeta | null>(null);
  const [hologramPointsBuf, setHologramPointsBuf] = useState<ArrayBuffer | null>(null);
  const [collisionVersion, setCollisionVersion] = useState(0);
  const [sceneBounds, setSceneBounds] = useState<SceneBounds>(() =>
    computeSceneBounds(null, [])
  );
  const [breadcrumbs, setBreadcrumbs] = useState<Vec3[]>([]);
  const breadcrumbsRef = useRef<Vec3[]>([]);
  const [minimapPose, setMinimapPose] = useState<{ pos: Vec3; yaw: number }>({
    pos: [0, 0, 1.5],
    yaw: 0,
  });
  const [offPathM, setOffPathM] = useState(0);
  const [hasVideo, setHasVideo] = useState(false);
  const [reflight, setReflight] = useState<ReflightPlan | null>(null);
  const [floorPlanOpen, setFloorPlanOpen] = useState(false);
  const [tool, setTool] = useState<ViewerTool | null>(null);
  const [notes, setNotes] = useState<SceneNote[] | null>(null); // null until loaded: saving replaces the whole file
  const [noteDraft, setNoteDraft] = useState<Vec3 | null>(null);
  const [measurePoints, setMeasurePoints] = useState<MeasurePoint[]>([]);
  const pressRef = useRef({ x: 0, y: 0 });
  const [gazeFollow, setGazeFollow] = useState(false);
  const [resPreset, setResPreset] = useState<"720p" | "1080p">("1080p");
  const [showHelp, setShowHelp] = useState(false);
  const [activeViewmat, setActiveViewmat] = useState<Mat4 | null>(null);

  // M3.2 Flight Simulator state
  const [viewerMode, setViewerMode] = useState<ViewerMode>("playback");
  const [simDrawerOpen, setSimDrawerOpen] = useState(false);
  const [simCameraView, setSimCameraView] = useState<SimCameraView>("fpv");
  const [simState, setSimState] = useState<SimState>(() => createSimState());
  const [inputConfig, setInputConfig] = useState<InputConfig>(DEFAULT_INPUT_CONFIG);
  const [simConfig, setSimConfig] = useState<SimConfig>({
    speedScale: 1.0,
    bankingEnabled: true,
    droneRadiusM: 0.35,
  });
  const [gamepadSnap, setGamepadSnap] = useState<GamepadSnapshot>({
    connected: false,
    id: null,
    profile: "generic",
    axes: [0, 0, 0, 0],
  });
  const [showHitboxes, setShowHitboxes] = useState(false);
  const [hitboxVisibility, setHitboxVisibility] = useState<HitboxVisibility>(
    DEFAULT_HITBOX_VISIBILITY
  );
  const [hitboxStyle, setHitboxStyle] = useState<HitboxRenderStyle>("outline");
  const [hitboxScope, setHitboxScope] = useState<HitboxScope>("local");
  const [hitboxMeshStats, setHitboxMeshStats] = useState<{
    mergedTris: number;
    reductionPct: number;
  } | null>(null);
  const [collisionStatus, setCollisionStatus] = useState("Loading...");
  const [hitFlash, setHitFlash] = useState<"none" | "touch" | "crash">("none");
  const [crashSnapshot, setCrashSnapshot] = useState<CrashSnapshot>(() =>
    new CrashTracker().getSnapshot()
  );
  const [ignoreGentleLanding, setIgnoreGentleLanding] = useState(true);

  // M3.4 / M3.8 / M3.9 Course, Builder & Race state (OFF by default on Simulator entry)
  const [coursePreset, setCoursePreset] = useState<CoursePreset>("custom");
  const [courseActive, setCourseActive] = useState(false);
  const [courseData, setCourseData] = useState<CourseFile | null>(null);
  const [courseProgress, setCourseProgress] = useState<CourseProgress | null>(null);
  const [racingSpline, setRacingSpline] = useState<RacingSplinePoint[]>([]);
  const [builderMode, setBuilderMode] = useState(false);
  const [builderAsset, setBuilderAsset] = useState<CourseAssetType>("yellow_ring");
  const [selectedGateIdx, setSelectedGateIdx] = useState(-1);
  const [savingCourse, setSavingCourse] = useState(false);
  const [raceSnap, setRaceSnap] = useState<RaceSnapshot | null>(null);
  const [showHud, setShowHud] = useState(true);
  const [simProbes, setSimProbes] = useState<SixDirProbes | null>(null);
  const [hasFrames, setHasFrames] = useState(false);

  // M3.5 Pause & Real 360 Street-View state
  const [streetViewOpen, setStreetViewOpen] = useState(false);
  const [streetViewFrame, setStreetViewFrame] = useState<ViewerFrameItem | null>(null);
  const [streetViewDistM, setStreetViewDistM] = useState(0);
  const [streetViewPrevId, setStreetViewPrevId] = useState<string | null>(null);
  const [streetViewNextId, setStreetViewNextId] = useState<string | null>(null);
  const [streetViewFramesList, setStreetViewFramesList] = useState<ViewerFrameItem[]>([]);
  const [streetViewRig, setStreetViewRig] = useState<Record<string, unknown> | null>(null);
  const streetViewOpenRef = useRef(false);

  // Refs synced for rAF loop without re-subscribing
  const tRef = useRef(0);
  const playingRef = useRef(false);
  const reverseRef = useRef(false);
  const speedRef = useRef(1);
  const loopRef = useRef(true);
  const camModeRef = useRef<CameraMode>("fpv");
  const viewerModeRef = useRef<ViewerMode>("playback");
  const simCamViewRef = useRef<SimCameraView>("fpv");
  const simEngineRef = useRef<FlightPhysicsEngine>(new FlightPhysicsEngine());
  const inputMgrRef = useRef<InputManager>(new InputManager());
  const collisionWorldRef = useRef<CollisionWorld | null>(null);
  const courseEngineRef = useRef<CourseEngine | null>(null);
  const raceManagerRef = useRef<RaceManager>(new RaceManager());
  const courseDataRef = useRef<CourseFile | null>(null);
  const courseActiveRef = useRef(false);
  const showHitboxesRef = useRef(false);
  const hitboxVisibilityRef = useRef<HitboxVisibility>(DEFAULT_HITBOX_VISIBILITY);
  const hitboxStyleRef = useRef<HitboxRenderStyle>("outline");
  const hitboxScopeRef = useRef<HitboxScope>("local");
  const greedyMeshRef = useRef<GreedyMeshResult | null>(null);
  const tsdfMeshRef = useRef<TsdfSurfaceMesh | null>(null);
  const meshBuiltVersionRef = useRef<number>(-1);
  const crashTrackerRef = useRef<CrashTracker>(new CrashTracker());
  const hitFlashTimerRef = useRef<number | null>(null);
  const overlay3dCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlay3dRef = useRef<SimOverlay3D | null>(null);
  const racingSplineRef = useRef<RacingSplinePoint[]>([]);
  const courseProgressRef = useRef<CourseProgress | null>(null);
  const raceSnapRef = useRef<RaceSnapshot | null>(null);
  const builderModeRef = useRef(false);
  const selectedGateIdxRef = useRef(-1);
  const foveaRef = useRef<FoveatedMode>("off");
  const ringRef = useRef(false);
  const gazeRef = useRef<[number, number]>([0.5, 0.5]);
  const resRef = useRef<"720p" | "1080p">("1080p");
  const freeCamRef = useRef<FreeCameraState>({ pos: [0, 0, 1.5], yaw: 0, pitch: 0 });
  const keysRef = useRef<Set<string>>(new Set());
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 });
  const dirtyRef = useRef(true);
  const trajRef = useRef<TrajectoryController | null>(null);

  tRef.current = tS;
  playingRef.current = playing;
  reverseRef.current = reverse;
  speedRef.current = speed;
  loopRef.current = loop;
  camModeRef.current = cameraMode;
  viewerModeRef.current = viewerMode;
  simCamViewRef.current = simCameraView;
  showHitboxesRef.current = showHitboxes;
  hitboxVisibilityRef.current = hitboxVisibility;
  hitboxStyleRef.current = hitboxStyle;
  hitboxScopeRef.current = hitboxScope;
  streetViewOpenRef.current = streetViewOpen;
  courseDataRef.current = courseData;
  courseActiveRef.current = courseActive;
  racingSplineRef.current = racingSpline;
  courseProgressRef.current = courseProgress;
  raceSnapRef.current = raceSnap;
  builderModeRef.current = builderMode;
  selectedGateIdxRef.current = selectedGateIdx;
  foveaRef.current = foveatedMode;
  ringRef.current = debugRing;
  reliabilityRef.current = reliability && hasReliability && !inBrowser;
  resRef.current = resPreset;
  trajRef.current = trajectory;

  const computeSimViewmat = useCallback((st: SimState, view: SimCameraView): Mat4 => {
    if (view === "chase") return chaseViewmat(st.pos, st.quatWxyz);
    if (view === "los") return losViewmat(st.homePos, st.pos);
    return viewmatFromPose(st.pos, st.quatWxyz);
  }, []);

  const enterSimulatorMode = useCallback(() => {
    const tc = trajRef.current;
    if (!tc) return;
    setPlaying(false);
    const homePose = tc.poseAt(tc.tStart, "fpv");
    const homeFree = freeCameraFromViewmat(homePose.viewmat);
    const curViewmat =
      camModeRef.current === "free"
        ? viewmatFromFreeCamera(freeCamRef.current)
        : tc.poseAt(tRef.current, camModeRef.current as "fpv" | "chase" | "overview").viewmat;
    const curFree = freeCameraFromViewmat(curViewmat);

    const eng = new FlightPhysicsEngine(createSimState(homeFree.pos, homeFree.yaw, "N"), simConfig);
    eng.resetToPose(curFree.pos, curFree.yaw);
    simEngineRef.current = eng;
    setSimState({ ...eng.getState() });
    setViewerMode("simulator");
    setSimDrawerOpen(true);
    dirtyRef.current = true;
  }, [simConfig]);

  const openStreetView = useCallback(async () => {
    if (!jobId) return;
    setPlaying(false);
    let pos: [number, number, number];
    if (viewerModeRef.current === "simulator") {
      pos = simEngineRef.current.getState().pos;
    } else if (camModeRef.current === "free") {
      pos = freeCamRef.current.pos;
    } else if (trajRef.current) {
      const p = trajRef.current.poseAt(tRef.current, "fpv");
      pos = p.dronePos;
      freeCamRef.current = freeCameraFromViewmat(p.viewmat);
    } else {
      pos = freeCamRef.current.pos;
    }
    try {
      const [nearest, allFrames] = await Promise.all([
        getNearestViewerFrame(jobId, pos),
        streetViewFramesList.length > 0
          ? Promise.resolve(null)
          : getViewerFrames(jobId).catch(() => null),
      ]);
      if (allFrames) {
        setStreetViewFramesList(allFrames.frames);
        setStreetViewRig(allFrames.rig_extrinsics ?? null);
      }
      setStreetViewFrame(nearest.frame);
      setStreetViewDistM(nearest.distance_m);
      setStreetViewPrevId(nearest.prev_frame_id);
      setStreetViewNextId(nearest.next_frame_id);
      setStreetViewOpen(true);
    } catch (err) {
      toast.push(
        "error",
        "360° Inspector Unavailable",
        err instanceof Error ? err.message : "No frames_index.json found for this scene."
      );
    }
  }, [jobId, streetViewFramesList.length, toast]);

  const stepStreetViewFrame = useCallback(
    (targetId: string) => {
      const idx = streetViewFramesList.findIndex((f) => f.frame_id === targetId);
      if (idx < 0) return;
      setStreetViewFrame(streetViewFramesList[idx]);
      setStreetViewDistM(0);
      setStreetViewPrevId(idx > 0 ? streetViewFramesList[idx - 1].frame_id : null);
      setStreetViewNextId(
        idx + 1 < streetViewFramesList.length ? streetViewFramesList[idx + 1].frame_id : null
      );
    },
    [streetViewFramesList]
  );

  const buildRequest = useCallback((): ViewerRenderRequest | null => {
    const tc = trajRef.current;
    if (!tc) return null;
    const { width, height } = alignedRenderSize(resRef.current);
    if (viewerModeRef.current === "simulator") {
      return {
        camera_mode: "free",
        viewmat: computeSimViewmat(simEngineRef.current.getState(), simCamViewRef.current),
        width,
        height,
        fov_deg: FOV_DEG,
        mode: foveaRef.current,
        gaze_xy: gazeRef.current,
        debug_ring: ringRef.current,
        reliability: reliabilityRef.current,
        fmt: "jpeg",
        quality: 95,
      };
    }
    const mode = camModeRef.current;
    if (mode === "free") {
      return {
        camera_mode: "free",
        viewmat: viewmatFromFreeCamera(freeCamRef.current),
        width,
        height,
        fov_deg: FOV_DEG,
        mode: foveaRef.current,
        gaze_xy: gazeRef.current,
        debug_ring: ringRef.current,
        reliability: reliabilityRef.current,
        fmt: "jpeg",
        quality: 95,
      };
    }
    return {
      t_s: tRef.current,
      camera_mode: mode,
      width,
      height,
      fov_deg: FOV_DEG,
      mode: foveaRef.current,
      gaze_xy: gazeRef.current,
      debug_ring: ringRef.current,
      reliability: reliabilityRef.current,
      fmt: "jpeg",
      quality: 95,
    };
  }, [computeSimViewmat]);

  const closeFloorPlan = useCallback(() => setFloorPlanOpen(false), []);

  const toggleTool = useCallback((next: ViewerTool) => {
    setTool((current) => (current === next ? null : next));
    setMeasurePoints([]);
    setNoteDraft(null);
  }, []);

  const pushCurrentFrame = useCallback(() => {
    const req = buildRequest();
    if (!req) return;
    wsRef.current?.requestFrame(req);
  }, [buildRequest]);

  // Load job metadata + path.json
  useEffect(() => {
    if (!jobId) return;
    crashTrackerRef.current.reset();
    setCrashSnapshot(crashTrackerRef.current.getSnapshot());
    breadcrumbsRef.current = [];
    setBreadcrumbs([]);
    setFloorPlanMeta(null);
    setHologramPointsBuf(null);
    meshBuiltVersionRef.current = -1;
    greedyMeshRef.current = null;
    tsdfMeshRef.current = null;
    setHitboxMeshStats(null);
    let active = true;
    setLoading(true);
    setLoadError(null);
    setHasFirstFrame(false);
    setConflictDetail(null);

    Promise.all([getViewerPath(jobId), getJob(jobId).catch(() => null)])
      .then(([pathData, jobRec]) => {
        if (!active) return;
        const tc = new TrajectoryController(pathData);
        setTrajectory(tc);
        setJob(jobRec);
        tRef.current = tc.tStart;
        setTS(tc.tStart);
        // Open strictly ON the drone flight path (never origin!)
        const initialPose = tc.poseAt(tc.tStart, "fpv");
        freeCamRef.current = freeCameraFromViewmat(initialPose.viewmat);
        setActiveViewmat(initialPose.viewmat);
        dirtyRef.current = true;
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : "Failed to load flight trajectory.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    // M3.3 / M4.7 / M4.8: Load bundle first so optional ESDF/TSDF/hologram fetches avoid 404 console noise
    setCollisionStatus("Loading...");
    setPhysicsBadge(null);
    setHasHologramPoints(false);
    setHasDioramaSplat(false);
    setHasSplat(false);
    setDioramaMeta(null);
    setTacticalMap(null);
    setBundleEngine(null);

    const loadCollisionAssets = async (hints: {
      hasEsdf: boolean | null;
      hasTsdfMesh: boolean | null;
    }) => {
      const fetchEsdf = hints.hasEsdf !== false;
      const fetchMesh = hints.hasTsdfMesh !== false;
      const [metaRes, gridBytes, hbRes, esdfMeta, esdfBytes, tsdfMeshBytes] = await Promise.all([
        getViewerCollisionMeta(jobId).catch(() => null),
        getViewerCollisionGrid(jobId).catch(() => null),
        getViewerHitboxes(jobId).catch(() => null),
        fetchEsdf ? getViewerEsdfMeta(jobId).catch(() => null) : Promise.resolve(null),
        fetchEsdf ? getViewerEsdfGrid(jobId).catch(() => null) : Promise.resolve(null),
        fetchMesh ? getViewerTsdfMesh(jobId).catch(() => null) : Promise.resolve(null),
      ]);
      if (!active) return;
      const boxes = hbRes?.boxes ?? [];
      let loadedTsdfMesh: TsdfSurfaceMesh | null = null;
      if (tsdfMeshBytes) {
        try {
          loadedTsdfMesh = await decodeCompressedD2mmMesh(tsdfMeshBytes);
        } catch {
          loadedTsdfMesh = null;
        }
      }
      if (!active) return;
      tsdfMeshRef.current = loadedTsdfMesh;

      if (metaRes && gridBytes) {
        try {
          const cw = await CollisionWorld.fromCompressed(gridBytes, metaRes, boxes);
          let hasEsdf = false;
          if (esdfMeta && esdfBytes) {
            try {
              await cw.attachEsdf(esdfBytes, esdfMeta);
              hasEsdf = cw.hasEsdf;
            } catch {
              hasEsdf = false;
            }
          }
          if (!active) return;
          collisionWorldRef.current = cw;
          setCollisionVersion((v) => v + 1);
          const suffix = hasEsdf ? " · ESDF" : "";
          const meshSuffix = loadedTsdfMesh ? ` · TSDF (${loadedTsdfMesh.triCount.toLocaleString()} tris)` : "";
          setPhysicsBadge(hasEsdf && loadedTsdfMesh ? "ESDF · TSDF" : hasEsdf ? "ESDF · TSDF" : "Voxel");
          setCollisionStatus(
            `${cw.solidVoxelsCount.toLocaleString()} voxels · ${boxes.length} boxes${suffix}${meshSuffix}`
          );
          return;
        } catch {
          // fall through to boxes-only
        }
      }
      if (boxes.length > 0) {
        collisionWorldRef.current = CollisionWorld.fromBoxesOnly(boxes);
        setCollisionVersion((v) => v + 1);
        setPhysicsBadge("Boxes");
        setCollisionStatus(`Boxes only (${boxes.length})`);
      } else {
        collisionWorldRef.current = null;
        setCollisionVersion((v) => v + 1);
        setPhysicsBadge(null);
        setCollisionStatus("No collision map");
      }
    };

    getViewerBundle(jobId)
      .then((b) => {
        if (!active) return;
        setHasFrames(b.has_frames);
        setHasReliability(b.has_reliability ?? false);
        setHasFloorPlan(b.has_floor_plan ?? false);
        setHasVideo(b.has_video ?? false);
        setHasHologramPoints(b.has_hologram_points ?? false);
        setHasDioramaSplat(b.has_diorama_splat ?? false);
        setHasSplat(b.has_splat ?? false);
        setBundleEngine(b.engine ?? null);
        if (b.has_diorama_meta) {
          getViewerDioramaMeta(jobId)
            .then((dm) => {
              if (active) setDioramaMeta(dm);
            })
            .catch(() => {
              if (active) setDioramaMeta(null);
            });
        }
        if (b.has_tactical_map) {
          getViewerTacticalMap(jobId)
            .then((tm) => {
              if (active) setTacticalMap(tm);
            })
            .catch(() => {
              if (active) setTacticalMap(null);
            });
        }
        if (b.has_floor_plan) {
          getViewerFloorPlanMeta(jobId)
            .then((m) => {
              if (active) setFloorPlanMeta(m);
            })
            .catch(() => {
              if (active) setFloorPlanMeta(null);
            });
        }
        setReflight(null);
        if (b.has_reflight) {
          getViewerReflight(jobId)
            .then((plan) => {
              if (active) setReflight(plan);
            })
            .catch((err) => {
              if (active) toast.push("error", "The re-flight plan could not be loaded", err instanceof Error ? err.message : String(err));
            });
        }
        void loadCollisionAssets({
          hasEsdf: typeof b.has_esdf === "boolean" ? b.has_esdf : null,
          hasTsdfMesh: typeof b.has_tsdf_mesh === "boolean" ? b.has_tsdf_mesh : null,
        });
      })
      .catch(() => {
        if (!active) return;
        setHasFrames(false);
        setHasReliability(false);
        setHasFloorPlan(false);
        setHasVideo(false);
        setHasHologramPoints(false);
        setHasDioramaSplat(false);
        setHasSplat(false);
        setDioramaMeta(null);
        setBundleEngine(null);
        setReflight(null);
        void loadCollisionAssets({ hasEsdf: null, hasTsdfMesh: null });
      });

    setNotes(null);
    getViewerNotes(jobId)
      .then((found) => {
        if (active) setNotes(found);
      })
      .catch((err) => {
        if (active) toast.push("error", "Notes could not be loaded", err instanceof Error ? err.message : String(err));
      });

    return () => {
      active = false;
    };
  }, [jobId, toast]);

  // M3.8 / M3.9: Recompute Forza spline & CourseEngine whenever courseData changes
  useEffect(() => {
    if (!courseData || !courseActive) {
      setRacingSpline([]);
      courseEngineRef.current = null;
      setCourseProgress(null);
      return;
    }
    setRacingSpline(sampleRacingSpline(courseData.gates, 14));
    const ce = new CourseEngine(courseData);
    courseEngineRef.current = ce;
    setCourseProgress(
      ce.step(simEngineRef.current.getState().pos, simEngineRef.current.getState().pos, false, 0)
    );
  }, [courseData, courseActive]);

  const loadCourseFromServer = useCallback(
    async (preset: CoursePreset) => {
      if (!jobId) return;
      try {
        const c = await getViewerCourse(jobId, preset);
        setCoursePreset(preset);
        setCourseData(c);
        setCourseActive(true);
        setSelectedGateIdx(c.gates.length > 0 ? c.gates.length - 1 : -1);
      } catch (err) {
        toast.push(
          "error",
          "Course Unavailable",
          err instanceof Error ? err.message : "No saved course found."
        );
      }
    },
    [jobId, toast]
  );

  const startRace = useCallback(() => {
    const c = courseDataRef.current;
    if (!c || c.gates.length < 2) {
      toast.push("info", "Add Rings First", "Place at least 2 yellow rings before starting a race.");
      return;
    }
    setBuilderMode(false);
    setCourseActive(true);
    const startGate = c.gates[0];
    const startYaw = Math.atan2(startGate.normal[0], startGate.normal[1]);
    let spawnPos: [number, number, number] = [
      startGate.pos[0] - startGate.normal[0] * 1.5,
      startGate.pos[1] - startGate.normal[1] * 1.5,
      startGate.pos[2],
    ];
    // Prefer a guaranteed-safe point on the flown path.json 1.2-2.5m before START
    const tc = trajRef.current;
    if (tc) {
      const routePts = tc.getRoutePoints();
      for (let i = routePts.length - 1; i >= 0; i--) {
        const p = routePts[i];
        const d = Math.hypot(
          p[0] - startGate.pos[0],
          p[1] - startGate.pos[1],
          p[2] - startGate.pos[2]
        );
        const dot =
          (p[0] - startGate.pos[0]) * startGate.normal[0] +
          (p[1] - startGate.pos[1]) * startGate.normal[1] +
          (p[2] - startGate.pos[2]) * startGate.normal[2];
        if (dot < -0.5 && d >= 1.0 && d <= 3.0) {
          spawnPos = [p[0], p[1], p[2]];
          break;
        }
      }
    }
    if (collisionWorldRef.current) {
      const resolved = collisionWorldRef.current.resolveSphere(
        startGate.pos,
        spawnPos,
        [0, 0, 0],
        0.45
      );
      spawnPos = resolved.pos;
    }
    simEngineRef.current.resetToPose(spawnPos, startYaw);
    courseEngineRef.current?.reset();
    crashTrackerRef.current.reset();
    setCrashSnapshot(crashTrackerRef.current.getSnapshot());
    breadcrumbsRef.current = [];
    setBreadcrumbs([]);
    raceManagerRef.current.startRace(c, 4.5);
    setSimState({ ...simEngineRef.current.getState() });
    dirtyRef.current = true;
  }, [toast]);

  const saveCustomCourse = useCallback(async () => {
    if (!jobId || !courseDataRef.current) return;
    setSavingCourse(true);
    try {
      const saved = await putViewerCourse(jobId, courseDataRef.current);
      setCourseData(saved);
      toast.push("success", "Course Saved", `${saved.gates.length} rings saved to course.json`);
    } catch (err) {
      toast.push("error", "Save Failed", err instanceof Error ? err.message : String(err));
    } finally {
      setSavingCourse(false);
    }
  }, [jobId, toast]);

  useEffect(() => {
    if (inBrowser !== null) return;
    let active = true;
    getHealth().then(
      (h) => active && setInBrowser(h.viewer === "browser"),
      () => active && setInBrowser(false)
    );
    return () => {
      active = false;
    };
  }, [inBrowser]);

  const connectWs = useCallback(() => {
    if (!jobId || inBrowser === null) return;
    wsRef.current?.release();
    setConflictDetail(null);

    const viewmatOf = (req: ViewerRenderRequest): Mat4 | null => {
      if (req.viewmat) return req.viewmat;
      if (req.t_s == null || !trajRef.current) return null;
      return trajRef.current.poseAt(req.t_s, (req.camera_mode as "fpv" | "chase" | "overview") || "fpv").viewmat;
    };
    const callbacks = {
      onOpen: () => {
        setConnected(true);
        dirtyRef.current = true;
        const req = buildRequest();
        if (req) client.requestFrame(req);
      },
      onFrame: (picture: ImageBitmapSource, frameMeta: ViewerFrameMeta, renderedReq?: ViewerRenderRequest | null) => {
        setMeta(frameMeta);
        setHasFirstFrame(true);
        const canvas = canvasRef.current;
        if (!canvas) return;
        const exactViewmat = renderedReq ? viewmatOf(renderedReq) : null;

        void createImageBitmap(picture).then((bitmap) => {
          const ctx = canvas.getContext("2d");
          if (ctx) {
            if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
              canvas.width = bitmap.width;
              canvas.height = bitmap.height;
            }
            ctx.drawImage(bitmap, 0, 0);
          }
          if (exactViewmat) {
            setActiveViewmat(exactViewmat);
            const ov = overlay3dRef.current;
            if (ov) {
              ov.syncCameraFromViewmat(exactViewmat, bitmap.width, bitmap.height, FOV_DEG);
              if (viewerModeRef.current === "simulator") {
                const st = simEngineRef.current.getState();
                ov.updateOccluders(collisionWorldRef.current, st.pos);
                ov.updateHitboxState(
                  showHitboxesRef.current,
                  hitboxVisibilityRef.current,
                  hitboxStyleRef.current,
                  hitboxScopeRef.current,
                  st.pos,
                  performance.now() * 0.001
                );
                const cActive = courseActiveRef.current;
                ov.updateGates(
                  cActive ? courseDataRef.current?.gates : undefined,
                  courseProgressRef.current?.activeIdx ?? 0,
                  builderModeRef.current ? selectedGateIdxRef.current : -1,
                  builderModeRef.current,
                  performance.now()
                );
                ov.updateRacingLine(cActive ? racingSplineRef.current : undefined);
                ov.updateGhostDrone(cActive ? raceSnapRef.current?.ghostPose : null, performance.now());
                ov.updatePlacementReticle(
                  builderModeRef.current
                    ? { ...computePlacementAhead(st.pos, st.yaw, 2.0), radiusM: 1.35 }
                    : null
                );
              } else {
                ov.updateGates(undefined, 0, -1);
                ov.updateRacingLine(undefined);
                ov.updateGhostDrone(null, 0);
                ov.updatePlacementReticle(null);
              }
              ov.render();
            }
          }
          bitmap.close();
        });
      },
      onProgress: setLoadedPart,
      onConflict409: (detail: string) => {
        setConnected(false);
        setConflictDetail(detail);
        setShowMap3D(true);
      },
      onError: (_code: number, detail: string) => {
        toast.push("error", "Viewer error", detail);
      },
      onClose: () => {
        setConnected(false);
      },
    };
    const client = inBrowser ? new BrowserFrameClient(jobId, viewmatOf, callbacks) : new ViewerWsClient(jobId, callbacks);
    wsRef.current = client;
    client.connect();
  }, [jobId, inBrowser, buildRequest, toast]);

  useEffect(() => {
    const el = overlay3dCanvasRef.current;
    if (!el) return;
    try {
      const ov = new SimOverlay3D(el);
      overlay3dRef.current = ov;
      if (tsdfMeshRef.current) {
        ov.setTsdfSurfaceMesh(tsdfMeshRef.current, collisionWorldRef.current?.boxes ?? []);
      } else if (greedyMeshRef.current || collisionWorldRef.current?.boxes.length) {
        ov.setHitboxGeometry(
          greedyMeshRef.current,
          collisionWorldRef.current?.boxes ?? []
        );
      }
      return () => {
        ov.dispose();
        overlay3dRef.current = null;
      };
    } catch {
      return;
    }
  }, [trajectory]);

  // M4.3 / M4.7 / M4.10: Prefer smooth TSDF Surface Nets mesh for overlay outlines; never stall overview open!
  useEffect(() => {
    const cw = collisionWorldRef.current;
    if (!showHitboxes || !cw) return;
    if (meshBuiltVersionRef.current === collisionVersion) {
      if (tsdfMeshRef.current) {
        overlay3dRef.current?.setTsdfSurfaceMesh(tsdfMeshRef.current, cw.boxes);
      } else {
        overlay3dRef.current?.setHitboxGeometry(greedyMeshRef.current, cw.boxes);
      }
      return;
    }
    if (tsdfMeshRef.current) {
      setHitboxMeshStats({
        mergedTris: tsdfMeshRef.current.triCount,
        reductionPct: 0,
      });
      overlay3dRef.current?.setTsdfSurfaceMesh(tsdfMeshRef.current, cw.boxes);
      dirtyRef.current = true;
      return;
    }
    meshBuiltVersionRef.current = collisionVersion;
    const rawGrid = cw.getRawGrid();
    if (rawGrid.length === 0 || cw.solidVoxelsCount === 0) {
      greedyMeshRef.current = null;
      if (!tsdfMeshRef.current) {
        setHitboxMeshStats(null);
        overlay3dRef.current?.setHitboxGeometry(null, cw.boxes);
      }
      return;
    }

    let cancelled = false;
    const input = {
      grid: rawGrid,
      dims: cw.dims,
      origin: cw.origin,
      voxelM: cw.voxelM,
    };

    const applyMesh = (res: GreedyMeshResult) => {
      if (cancelled) return;
      greedyMeshRef.current = res;
      if (!tsdfMeshRef.current) {
        setHitboxMeshStats({
          mergedTris: res.mergedTris,
          reductionPct: res.reductionPct,
        });
        overlay3dRef.current?.setHitboxGeometry(res, cw.boxes);
      }
      dirtyRef.current = true;
    };

    try {
      const worker = new Worker(
        new URL("../viewer/voxelMesher.worker.ts", import.meta.url),
        { type: "module" }
      );
      worker.onmessage = (ev: MessageEvent<GreedyMeshResult>) => {
        applyMesh(ev.data);
        worker.terminate();
      };
      worker.onerror = () => {
        worker.terminate();
        applyMesh(buildGreedyVoxelMeshFromGrid(input));
      };
      worker.postMessage(input);
      return () => {
        cancelled = true;
        worker.terminate();
      };
    } catch {
      applyMesh(buildGreedyVoxelMeshFromGrid(input));
      return () => {
        cancelled = true;
      };
    }
  }, [showHitboxes, collisionVersion]);

  // M4.4 / M4.10: Only fetch legacy D2MP RGB point cloud fallback when no splat URL is available
  useEffect(() => {
    if (!showMap3D || !jobId || hologramPointsBuf || !hasHologramPoints || hasDioramaSplat || hasSplat) return;
    let alive = true;
    getViewerHologramPoints(jobId)
      .then((buf) => {
        if (alive) setHologramPointsBuf(buf);
      })
      .catch(() => {
        // Optional artifact; ignore gracefully
      });
    return () => {
      alive = false;
    };
  }, [showMap3D, jobId, hologramPointsBuf, hasHologramPoints, hasDioramaSplat, hasSplat]);

  // Keep overlay dirty when hitbox visual controls change
  useEffect(() => {
    dirtyRef.current = true;
  }, [showHitboxes, hitboxVisibility, hitboxStyle, hitboxScope]);

  useEffect(() => {
    if (!trajectory || !jobId) return;
    connectWs();
    const onBeforeUnload = () => wsRef.current?.release();
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => {
      window.removeEventListener("beforeunload", onBeforeUnload);
      wsRef.current?.release();
      wsRef.current = null;
    };
  }, [trajectory, jobId, connectWs]);

  // Mark dirty on render-affecting state changes
  useEffect(() => {
    dirtyRef.current = true;
  }, [tS, cameraMode, viewerMode, simCameraView, foveatedMode, debugRing, reliability, hasReliability, resPreset, gazeFollow]);

  const handleResetCrashes = useCallback(() => {
    crashTrackerRef.current.reset();
    setCrashSnapshot(crashTrackerRef.current.getSnapshot());
  }, []);

  const handleToggleIgnoreGentleLanding = useCallback((next: boolean) => {
    setIgnoreGentleLanding(next);
    crashTrackerRef.current.updateConfig({ ignoreGentleFloorLanding: next });
  }, []);

  useEffect(() => {
    return () => {
      if (hitFlashTimerRef.current !== null) {
        window.clearTimeout(hitFlashTimerRef.current);
      }
    };
  }, []);

  // Recompute shared scene bounds once collisionWorld, trajectory, or floorPlanMeta updates
  useEffect(() => {
    const pts = trajectory ? trajectory.getRoutePoints() : [];
    setSceneBounds(computeSceneBounds(collisionWorldRef.current, pts, floorPlanMeta));
  }, [trajectory, floorPlanMeta, collisionVersion]);

  const handleMinimapTeleport = useCallback(
    (posEnu: Vec3) => {
      if (viewerModeRef.current === "simulator") {
        const st = simEngineRef.current.getState();
        simEngineRef.current.resetToPose(posEnu, st.yaw);
        setSimState({ ...simEngineRef.current.getState() });
        setMinimapPose({ pos: [...posEnu] as Vec3, yaw: st.yaw });
      } else if (viewerModeRef.current === "free" || camModeRef.current === "free") {
        freeCamRef.current = { ...freeCamRef.current, pos: [...posEnu] as Vec3 };
        setMinimapPose({ pos: [...posEnu] as Vec3, yaw: freeCamRef.current.yaw });
      }
      dirtyRef.current = true;
    },
    []
  );

  // Main animation & input loop
  useEffect(() => {
    if (!trajectory) return;
    let rafId = 0;
    let lastMs = performance.now();
    let uiSyncAccum = 0;

    const tick = (nowMs: number) => {
      rafId = requestAnimationFrame(tick);
      const dtS = Math.min(0.1, Math.max(0.001, (nowMs - lastMs) / 1000));
      lastMs = nowMs;

      let moved = false;

      if (viewerModeRef.current === "simulator") {
        const polled = inputMgrRef.current.poll(dtS);
        if (streetViewOpenRef.current) {
          if (polled.actions.inspect360) {
            setStreetViewOpen(false);
            dirtyRef.current = true;
          }
          return;
        }
        const eng = simEngineRef.current;

        if (polled.actions.cycleMode) {
          const cur = eng.getState().mode;
          const next = FLIGHT_MODE_CYCLE[(FLIGHT_MODE_CYCLE.indexOf(cur) + 1) % FLIGHT_MODE_CYCLE.length];
          eng.setMode(next);
          dirtyRef.current = true;
        }
        if (polled.actions.cycleCamera) {
          setSimCameraView((v) => SIM_VIEW_CYCLE[(SIM_VIEW_CYCLE.indexOf(v) + 1) % SIM_VIEW_CYCLE.length]);
        }
        if (polled.actions.hoverBrake) eng.triggerHoverBrake();
        if (polled.actions.rth) eng.triggerRTH();
        if (polled.actions.reset) {
          const cData = courseDataRef.current;
          const aIdx = courseProgressRef.current?.activeIdx ?? 0;
          if (courseActiveRef.current && cData && cData.gates.length > 0 && aIdx > 0) {
            const cpGate = cData.gates[Math.min(aIdx - 1, cData.gates.length - 1)];
            const cpYaw = Math.atan2(cpGate.normal[0], cpGate.normal[1]);
            const spawnPos: [number, number, number] = [
              cpGate.pos[0] + cpGate.normal[0] * 1.2,
              cpGate.pos[1] + cpGate.normal[1] * 1.2,
              cpGate.pos[2] + cpGate.normal[2] * 1.2,
            ];
            eng.resetToPose(spawnPos, cpYaw);
            setSimState({ ...eng.getState() });
            dirtyRef.current = true;
          } else {
            eng.resetToHome();
            setSimState({ ...eng.getState() });
            dirtyRef.current = true;
          }
        }
        if (polled.actions.inspect360) {
          void openStreetView();
        }
        if (polled.actions.toggleHitboxes) {
          setShowHitboxes((v) => !v);
        }
        if (polled.actions.toggleCourse) {
          setCourseActive((v) => !v);
        }

        const prev = eng.getState();
        const prevPos = prev.pos;
        const prevQuat = prev.quatWxyz;
        const cw = collisionWorldRef.current;
        const groundClearance = cw ? cw.raycast(prevPos, [0, 0, -1], 5.0) : undefined;
        const racePhase = raceManagerRef.current.getPhase();
        const effInput =
          racePhase === "countdown"
            ? { throttle: 0, strafe: 0, forward: 0, yawRate: 0, boost: 0, precision: 0 }
            : polled.flight;

        const nextSt = eng.step(
          effInput,
          dtS,
          cw ? (p0, p1, v, r) => cw.resolveSphere(p0, p1, v, r) : undefined,
          groundClearance
        );

        const crashTick = crashTrackerRef.current.recordContacts(nextSt.lastContacts, nowMs);

        const ce = courseEngineRef.current;
        const nextProg =
          courseActiveRef.current && ce
            ? ce.step(prevPos, nextSt.pos, nextSt.lastHit, dtS, crashTick.openedEvents.length)
            : null;
        const nextRace = raceManagerRef.current.step(
          dtS,
          nextSt.pos,
          nextSt.quatWxyz,
          courseDataRef.current,
          Boolean(nextProg?.completed)
        );
        if (nextRace.newPersonalBest && courseDataRef.current && jobId) {
          const updatedCourse: CourseFile = {
            ...courseDataRef.current,
            best_time_s: nextRace.bestTimeS,
            ghost_samples: raceManagerRef.current.getRecordedGhost(),
          };
          setCourseData(updatedCourse);
          void putViewerCourse(jobId, updatedCourse).catch(() => {});
        }

        const triggered =
          crashTick.openedEvents.length > 0 || crashTick.upgradedEvents.length > 0;
        if (triggered) {
          const hasHardCrash =
            crashTick.openedEvents.some((e) => e.severity === "crash") ||
            crashTick.upgradedEvents.some((e) => e.severity === "crash");
          const rippleEv =
            crashTick.upgradedEvents[0] ?? crashTick.openedEvents[0];
          if (rippleEv) {
            overlay3dRef.current?.triggerHitRipple(
              rippleEv.pointEnu,
              hasHardCrash ? "crash" : "touch",
              nowMs * 0.001
            );
          }
          if (hasHardCrash) {
            inputMgrRef.current.rumble(0.85, 160);
            setHitFlash("crash");
          } else {
            inputMgrRef.current.rumble(0.3, 65);
            setHitFlash("touch");
          }
          if (hitFlashTimerRef.current !== null) {
            window.clearTimeout(hitFlashTimerRef.current);
          }
          hitFlashTimerRef.current = window.setTimeout(
            () => {
              hitFlashTimerRef.current = null;
              setHitFlash("none");
            },
            hasHardCrash ? 200 : 120
          );
          setCrashSnapshot(crashTick.snapshot);
        }

        if (
          Math.hypot(nextSt.pos[0] - prevPos[0], nextSt.pos[1] - prevPos[1], nextSt.pos[2] - prevPos[2]) > 1e-5 ||
          Math.abs(nextSt.quatWxyz[0] - prevQuat[0]) > 1e-5 ||
          Math.abs(nextSt.quatWxyz[1] - prevQuat[1]) > 1e-5 ||
          Math.abs(nextSt.quatWxyz[2] - prevQuat[2]) > 1e-5 ||
          Math.abs(nextSt.quatWxyz[3] - prevQuat[3]) > 1e-5
        ) {
          moved = true;
        }

        uiSyncAccum += dtS;
        if (uiSyncAccum >= 0.08) {
          uiSyncAccum = 0;
          setSimState({ ...nextSt });
          setMinimapPose({ pos: [...nextSt.pos] as Vec3, yaw: nextSt.yaw });
          const bc = breadcrumbsRef.current;
          const prevBc = bc.length > 0 ? bc[bc.length - 1] : null;
          if (
            !prevBc ||
            Math.hypot(nextSt.pos[0] - prevBc[0], nextSt.pos[1] - prevBc[1], nextSt.pos[2] - prevBc[2]) >= 0.25
          ) {
            const nextBc = bc.length >= 250 ? [...bc.slice(bc.length - 249), [...nextSt.pos] as Vec3] : [...bc, [...nextSt.pos] as Vec3];
            breadcrumbsRef.current = nextBc;
            setBreadcrumbs(nextBc);
          }
          setGamepadSnap(polled.gamepad);
          if (nextProg) setCourseProgress(nextProg);
          setRaceSnap(nextRace);
          setCrashSnapshot(crashTick.snapshot);
          setSimProbes(cw ? cw.probeSixDirections(nextSt.pos, nextSt.yaw, 12.0) : null);
        }
      } else {
        if (playingRef.current) {
          const nextT = trajectory.stepTime(tRef.current, dtS, {
            speed: speedRef.current,
            reverse: reverseRef.current,
            loop: loopRef.current,
          });
          if (Math.abs(nextT - tRef.current) > 1e-5) {
            tRef.current = nextT;
            setTS(nextT);
            moved = true;
          } else if (!loopRef.current) {
            setPlaying(false);
          }
        }

        const keys = keysRef.current;
        const fwd = (keys.has("KeyW") ? 1 : 0) - (keys.has("KeyS") ? 1 : 0);
        const right = (keys.has("KeyD") ? 1 : 0) - (keys.has("KeyA") ? 1 : 0);
        const up = (keys.has("KeyE") ? 1 : 0) - (keys.has("KeyQ") ? 1 : 0);
        if (fwd !== 0 || right !== 0 || up !== 0) {
          if (camModeRef.current !== "free") {
            const pose = trajectory.poseAt(
              tRef.current,
              camModeRef.current as "fpv" | "chase" | "overview"
            );
            freeCamRef.current = freeCameraFromViewmat(pose.viewmat);
            setCameraMode("free");
            setViewerMode("free");
            setPlaying(false);
          }
          freeCamRef.current = stopAtWalls(
            freeCamRef.current,
            moveFreeCamera(
              freeCamRef.current,
              { forward: fwd, right, up, sprint: keys.has("ShiftLeft") || keys.has("ShiftRight") },
              dtS,
              FREE_SPEED_MPS
            )
          );
          moved = true;
        }
      }

      if (moved || dirtyRef.current) {
        dirtyRef.current = false;
        if (!showMap3DRef.current) {
          pushCurrentFrame();
        }
        if (viewerModeRef.current !== "simulator") {
          let curPos: Vec3;
          let curYaw: number;
          if (camModeRef.current === "free") {
            curPos = [...freeCamRef.current.pos] as Vec3;
            curYaw = freeCamRef.current.yaw;
          } else {
            const pose = trajectory.poseAt(
              tRef.current,
              camModeRef.current as "fpv" | "chase" | "overview"
            );
            curPos = [...pose.dronePos] as Vec3;
            curYaw = Math.atan2(pose.forward[0], pose.forward[1]);
          }
          setMinimapPose({ pos: curPos, yaw: curYaw });
        }
        const free = camModeRef.current === "free" && viewerModeRef.current !== "simulator";
        const away = free ? Math.round(trajectory.nearest(freeCamRef.current.pos).distM) : 0;
        setOffPathM(away >= FAR_FROM_PATH_M ? away : 0);
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [trajectory, pushCurrentFrame, openStreetView]);

  // Lost in free flight: to the closest place the drone flew through, looking level the same way.
  // Already on the path: back to its start.
  const returnToPath = useCallback(() => {
    if (!trajectory) return;
    const cam = freeCamRef.current;
    const near = trajectory.nearest(cam.pos);
    const lost = camModeRef.current === "free" && near.distM > 0.1;
    tRef.current = lost ? near.t : trajectory.tStart;
    setTS(tRef.current);
    if (lost) {
      freeCamRef.current = { ...cam, pos: [...near.pos], pitch: 0 };
    } else {
      setCameraMode("fpv");
      setViewerMode("playback");
    }
    setPlaying(false);
    dirtyRef.current = true;
  }, [trajectory]);

  const goToPlace = (place: ReflightPlace) => {
    freeCamRef.current = freeCameraLookingAt(place.pos, place.look_at);
    setCameraMode("free");
    setViewerMode("free");
    setPlaying(false);
    dirtyRef.current = true;
  };

  // Free flight stops at walls: behind them nothing was filmed and the picture is noise.
  const stopAtWalls = (from: FreeCameraState, to: FreeCameraState): FreeCameraState => {
    const world = collisionWorldRef.current;
    return world ? { ...to, pos: world.resolveSphere(from.pos, to.pos, [0, 0, 0], FREE_CAMERA_RADIUS_M).pos } : to;
  };

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLTextAreaElement || ev.target instanceof HTMLSelectElement) return;
      keysRef.current.add(ev.code);
      inputMgrRef.current.onKeyDown(ev.code, ev.repeat);

      if (viewerModeRef.current === "simulator") {
        if (ev.code === "Digit1") {
          simEngineRef.current.setMode("N");
          setSimState({ ...simEngineRef.current.getState() });
        } else if (ev.code === "Digit2") {
          simEngineRef.current.setMode("S");
          setSimState({ ...simEngineRef.current.getState() });
        } else if (ev.code === "Digit3") {
          simEngineRef.current.setMode("M");
          setSimState({ ...simEngineRef.current.getState() });
        } else if (ev.code === "KeyP" && builderMode) {
          const st = simEngineRef.current.getState();
          setCourseData((prev) => {
            const base = prev ?? createEmptyCustomCourse(jobId ?? "custom");
            const next = placeAssetAtDrone(base, st.pos, st.yaw, builderAsset, 1.35, 2.0);
            setSelectedGateIdx(next.gates.length - 1);
            return next;
          });
          setCourseActive(true);
        } else if (ev.code === "Tab") {
          ev.preventDefault();
          setSimDrawerOpen((v) => !v);
        } else if (ev.code === "KeyF") {
          setFoveatedMode((m) => FOVEA_CYCLE[(FOVEA_CYCLE.indexOf(m) + 1) % FOVEA_CYCLE.length]);
        } else if (ev.code === "KeyT") {
          setReliability((v) => !v);
        } else if (ev.code === "KeyG") {
          setDebugRing((v) => !v);
        } else if (ev.code === "KeyL") {
          setShowRoute((v) => !v);
        } else if (ev.code === "KeyM") {
          setShowMap3D((v) => !v);
        } else if (ev.code === "KeyV") {
        void openStreetView();
      } else if (ev.key === "?") {
          setShowHelp((v) => !v);
        } else if (ev.code === "Escape") {
          setShowHelp(false);
        }
        return;
      }

      if (ev.code === "Space") {
        ev.preventDefault();
        setPlaying((p) => !p);
      } else if (ev.code === "KeyF") {
        setFoveatedMode((m) => FOVEA_CYCLE[(FOVEA_CYCLE.indexOf(m) + 1) % FOVEA_CYCLE.length]);
      } else if (ev.code === "KeyT") {
        setReliability((v) => !v);
      } else if (ev.code === "KeyX") {
        toggleTool("measure");
      } else if (ev.code === "KeyN") {
        toggleTool("notes");
      } else if (ev.code === "KeyG") {
        setDebugRing((v) => !v);
      } else if (ev.code === "KeyC") {
        setCameraMode("chase");
      } else if (ev.code === "KeyO") {
        setCameraMode("overview");
      } else if (ev.code === "KeyL") {
        setShowRoute((v) => !v);
      } else if (ev.code === "KeyM") {
        setShowMap3D((v) => !v);
      } else if (ev.code === "KeyR") {
        returnToPath();
      } else if (ev.code === "KeyV") {
        void openStreetView();
      } else if (ev.key === "?") {
        setShowHelp((v) => !v);
      } else if (ev.code === "Escape") {
        setShowHelp(false);
        setPlaying(false);
      }
    };
    const onKeyUp = (ev: KeyboardEvent) => {
      keysRef.current.delete(ev.code);
      inputMgrRef.current.onKeyUp(ev.code);
    };
    const onBlur = () => {
      keysRef.current.clear();
      inputMgrRef.current.clearKeys();
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [trajectory]);

  const handlePointerDown = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    if (ev.button !== 0 || showMap3D) return;
    dragRef.current = { active: true, x: ev.clientX, y: ev.clientY };
    pressRef.current = { x: ev.clientX, y: ev.clientY };
    if (camModeRef.current !== "free" && trajectory) {
      const pose = trajectory.poseAt(
        tRef.current,
        camModeRef.current as "fpv" | "chase" | "overview"
      );
      freeCamRef.current = freeCameraFromViewmat(pose.viewmat);
      setCameraMode("free");
      setPlaying(false);
    }
  };

  const handlePointerMove = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    if (gazeFollow) {
      const gx = Math.min(1, Math.max(0, ev.clientX / Math.max(window.innerWidth, 1)));
      const gy = Math.min(1, Math.max(0, ev.clientY / Math.max(window.innerHeight, 1)));
      gazeRef.current = [gx, gy];
      dirtyRef.current = true;
    }
    if (!dragRef.current.active) return;
    const dx = ev.clientX - dragRef.current.x;
    const dy = ev.clientY - dragRef.current.y;
    dragRef.current.x = ev.clientX;
    dragRef.current.y = ev.clientY;
    freeCamRef.current = rotateFreeCamera(freeCamRef.current, dx * 0.0045, -dy * 0.0045);
    dirtyRef.current = true;
  };

  const handlePointerUp = () => {
    dragRef.current.active = false;
  };

  const saveNotes = async (next: SceneNote[]) => {
    if (!jobId) return;
    try {
      setNotes(await putViewerNotes(jobId, next));
      setNoteDraft(null);
    } catch (err) {
      toast.push("error", "Notes were not saved", err instanceof Error ? err.message : String(err));
    }
  };

  // A click that did not turn the camera marks a point. When measuring, the third one starts a new line.
  const handleToolClick = async (ev: React.MouseEvent<HTMLCanvasElement>) => {
    if (!tool || tool === "reflight" || !jobId || (tool === "notes" && !notes) || Math.hypot(ev.clientX - pressRef.current.x, ev.clientY - pressRef.current.y) > 4) return;
    const { width, height } = alignedRenderSize(resRef.current);
    const viewmat =
      viewerModeRef.current === "simulator"
        ? computeSimViewmat(simEngineRef.current.getState(), simCamViewRef.current)
        : viewmatFromFreeCamera(freeCamRef.current);
    const xy: [number, number] = [ev.clientX / window.innerWidth, ev.clientY / window.innerHeight];
    try {
      const hit = await pickViewerPoint(jobId, { viewmat, width, height, fov_deg: FOV_DEG, xy });
      if (!hit.point) {
        toast.push("info", "Nothing there", "The click went through empty space.");
        return;
      }
      if (tool === "notes") {
        setNoteDraft(hit.point);
        return;
      }
      const point: MeasurePoint = { pos: hit.point, spreadM: hit.spread_m ?? 0 };
      setMeasurePoints((prev) => (prev.length >= 2 ? [point] : [...prev, point]));
    } catch (err) {
      toast.push("error", "Could not find that point", err instanceof Error ? err.message : String(err));
    }
  };

  const handleWheel = (ev: React.WheelEvent<HTMLCanvasElement>) => {
    if (showMap3D || !trajectory) return;
    if (camModeRef.current !== "free") {
      const pose = trajectory.poseAt(
        tRef.current,
        camModeRef.current as "fpv" | "chase" | "overview"
      );
      freeCamRef.current = freeCameraFromViewmat(pose.viewmat);
      setCameraMode("free");
      setPlaying(false);
    }
    freeCamRef.current = stopAtWalls(freeCamRef.current, dollyFreeCamera(freeCamRef.current, ev.deltaY < 0 ? 0.5 : -0.5));
    dirtyRef.current = true;
  };

  const renderView = useCallback(
    async (req: ViewerRenderRequest) =>
      wsRef.current instanceof BrowserFrameClient
        ? wsRef.current.snapshot(req)
        : (await renderViewerSnapshot(jobId ?? "", req)).blob,
    [jobId]
  );

  const handleSnapshot = async () => {
    if (!jobId) return;
    const req = buildRequest();
    if (!req) return;
    try {
      const local = wsRef.current instanceof BrowserFrameClient ? await wsRef.current.snapshot(req) : null;
      const snap = local ? null : await renderViewerSnapshot(jobId, { ...req, quality: 97 });
      const url = URL.createObjectURL(local ?? snap!.blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${jobId}_${foveatedMode}.jpg`;
      a.click();
      URL.revokeObjectURL(url);
      toast.push("success", "Snapshot saved", snap ? `${snap.gpuMs.toFixed(1)} ms GPU · ${snap.vramMb.toFixed(0)} MB VRAM` : undefined);
    } catch (err) {
      toast.push("error", "Snapshot failed", err instanceof Error ? err.message : String(err));
    }
  };

  if (loading) {
    return (
      <div className="flex h-screen w-screen flex-col items-center justify-center gap-3 bg-[#0e1014] text-[#9aa0a8]">
        <Loader2 className="h-8 w-8 animate-spin text-[#f2c230]" />
        <p className="text-sm">Loading 6DOF scene & trajectory…</p>
      </div>
    );
  }

  if (loadError || !trajectory || !jobId) {
    return (
      <div className="flex h-screen w-screen items-center justify-center bg-[#0e1014] p-6">
        <div className="glass-panel max-w-md rounded-2xl p-8 text-center">
          <AlertCircle className="mx-auto h-10 w-10 text-rose-400" />
          <h1 className="font-display mt-3 text-xl font-bold text-[#f1efe9]">Viewer Unavailable</h1>
          <p className="mt-2 text-sm text-[#9aa0a8]">{loadError ?? "Missing scene trajectory."}</p>
          <Link
            to="/"
            className="mt-5 inline-flex rounded-xl bg-[#f2c230] px-5 py-2 text-sm font-semibold text-[#14120c]"
          >
            Back to Datasets
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-[#0e1014] select-none">
      {/* Primary live CUDA foveated canvas */}
      <canvas
        ref={canvasRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onClick={(ev) => void handleToolClick(ev)}
        onWheel={handleWheel}
        className={`fixed inset-0 z-0 h-full w-full object-fill ${tool && tool !== "reflight" ? "cursor-crosshair" : "cursor-grab active:cursor-grabbing"} ${
          showMap3D ? "invisible" : "visible"
        }`}
      />

      {/* True 3D WebGL2 depth-occluded virtual objects (rings, Forza chevrons, 3D Avata drone) */}
      <canvas
        ref={overlay3dCanvasRef}
        className={`pointer-events-none fixed inset-0 z-[5] h-full w-full object-fill ${
          showMap3D ? "invisible" : "visible"
        }`}
      />

      {/* First-frame loading shimmer */}
      {!hasFirstFrame && !showMap3D && (
        <div className="pointer-events-none fixed inset-0 z-10 flex flex-col items-center justify-center gap-2 bg-[#0e1014]/70 text-[#cbd5e1]">
          <Loader2 className="h-7 w-7 animate-spin text-[#f2c230]" />
          <p className="text-xs">
            {inBrowser
              ? `Loading the scene into your browser…${loadedPart === null ? "" : ` ${Math.round(loadedPart * 100)}%`}`
              : "Warming CUDA foveated renderer…"}
          </p>
        </div>
      )}

      {/* M4.10 Photoreal 3DGS Miniature Diorama Overview & 409 fallback */}
      {showMap3D && (
        <HologramOverview3D
          trajectory={trajectory}
          sceneBounds={sceneBounds}
          collisionWorld={collisionWorldRef.current}
          tsdfSurfaceMesh={tsdfMeshRef.current}
          splatUrl={
            jobId
              ? selectDioramaSplatUrl({
                  hasDioramaSplat,
                  dioramaSplatUrl: viewerDioramaSplatUrl(jobId),
                  fallbackSplatUrl: hasSplat ? artifactUrl(jobId, "splat.ply") : null,
                })
              : null
          }
          dioramaMeta={dioramaMeta}
          floorPlanUrl={hasFloorPlan && jobId ? viewerFloorPlanUrl(jobId) : null}
          floorPlanMeta={floorPlanMeta}
          hologramPointsBuffer={hologramPointsBuf}
          tS={tS}
          simPos={viewerMode === "simulator" ? simState.pos : null}
          courseGates={viewerMode === "simulator" && courseActive ? courseData?.gates : undefined}
          notes={notes}
          crashEvents={crashSnapshot.events}
          bannerText={
            conflictDetail
              ? "GPU busy running a pipeline job — showing interactive 3D Hologram Overview."
              : null
          }
          onRetryLive={
            conflictDetail
              ? () => {
                  setShowMap3D(false);
                  connectWs();
                }
              : undefined
          }
          onFlyTo={(posEnu) => {
            if (viewerModeRef.current === "simulator") {
              const st = simEngineRef.current.getState();
              simEngineRef.current.resetToPose(posEnu, st.yaw);
              setSimState({ ...simEngineRef.current.getState() });
            } else {
              freeCamRef.current = { ...freeCamRef.current, pos: [...posEnu] as Vec3 };
              setCameraMode("free");
              setViewerMode("free");
              setPlaying(false);
            }
            setShowMap3D(false);
            dirtyRef.current = true;
          }}
          onClose={() => setShowMap3D(false)}
        />
      )}

      {offPathM > 0 && viewerMode !== "simulator" && !showMap3D && (
        <div role="status" className="glass-pill fixed bottom-32 left-1/2 z-30 flex -translate-x-1/2 items-center gap-3 rounded-xl px-4 py-2 text-xs text-[#f1efe9]">
          <span>{offPathM} m from the flight path. Little was filmed here.</span>
          <button type="button" onClick={returnToPath} className="rounded-lg bg-white/15 px-3 py-1 font-semibold hover:bg-white/25">
            Back to the path (R)
          </button>
        </div>
      )}
      {floorPlanOpen && jobId && <FloorPlanModal jobId={jobId} onClose={closeFloorPlan} />}
      {tool === "notes" && notes && !showMap3D && (
        <NotesPanel
          notes={notes}
          draft={noteDraft}
          viewmat={activeViewmat}
          {...alignedRenderSize(resPreset)}
          fovDeg={FOV_DEG}
          onSave={(text) => noteDraft && void saveNotes([...notes, { id: crypto.randomUUID(), pos: noteDraft, text }])}
          onCancel={() => setNoteDraft(null)}
          onDelete={(id) => void saveNotes(notes.filter((n) => n.id !== id))}
        />
      )}
      {tool === "reflight" && reflight && jobId && !showMap3D && (
        <ReflightPanel places={reflight.places} mapUrl={reflight.has_map ? viewerReflightMapUrl(jobId) : null} onGo={goToPlace} />
      )}
      {tool === "measure" && !showMap3D && (
        <MeasureOverlay points={measurePoints} viewmat={activeViewmat} {...alignedRenderSize(resPreset)} fovDeg={FOV_DEG} />
      )}

      {/* Projected 2D path.json route line (M4.3 replaces 2D wire cubes with WebGL2 polygonal walls) */}
      {!showMap3D && (
        <RouteOverlayCanvas
          visible={showRoute && !(viewerMode === "simulator" && courseActive && !builderMode)}
          trajectory={trajectory}
          viewmat={activeViewmat}
          tS={tS}
          fovDeg={FOV_DEG}
          showDroneMarker={cameraMode !== "fpv"}
        />
      )}

      {/* M4.3 Polygonic Hitbox Legend & Style Controls */}
      <HitboxLegend
        visible={viewerMode === "simulator" && showHitboxes && !showMap3D}
        visibility={hitboxVisibility}
        style={hitboxStyle}
        scope={hitboxScope}
        mergedTris={hitboxMeshStats?.mergedTris ?? null}
        reductionPct={hitboxMeshStats?.reductionPct ?? null}
        onVisibilityChange={setHitboxVisibility}
        onStyleChange={setHitboxStyle}
        onScopeChange={setHitboxScope}
      />

      {viewerMode === "simulator" && !showMap3D && (
        <FlightHud
          visible={showHud}
          simState={simState}
          gamepad={gamepadSnap}
          probes={simProbes}
          courseProgress={courseActive ? courseProgress : null}
          raceSnap={courseActive ? raceSnap : null}
          collisionWorld={collisionWorldRef.current}
          course={courseActive ? courseData : null}
          racingSpline={courseActive ? racingSplineRef.current : undefined}
          crashSnapshot={crashSnapshot}
          ignoreGentleLanding={ignoreGentleLanding}
          onToggleIgnoreGentleLanding={handleToggleIgnoreGentleLanding}
          onResetCrashes={handleResetCrashes}
          onInspect360={() => void openStreetView()}
        />
      )}

      {/* M4.2 Whole-Scene Informational Minimap across Playback, Free Fly & Simulator */}
      {!showMap3D && !streetViewOpen && !floorPlanOpen && (
        <SceneMinimap
          sceneBounds={sceneBounds}
          collisionWorld={collisionWorldRef.current}
          trajectory={trajectory}
          tacticalMap={tacticalMap}
          floorPlanUrl={hasFloorPlan && jobId ? viewerFloorPlanUrl(jobId) : null}
          floorPlanMeta={floorPlanMeta}
          dronePos={viewerMode === "simulator" ? simState.pos : minimapPose.pos}
          droneYaw={viewerMode === "simulator" ? simState.yaw : minimapPose.yaw}
          viewerMode={viewerMode}
          breadcrumbs={breadcrumbs}
          crashEvents={crashSnapshot.events}
          notes={notes}
          course={courseActive ? courseData : null}
          racingSpline={courseActive ? racingSplineRef.current : undefined}
          courseProgress={courseActive ? courseProgress : null}
          onTeleport={viewerMode !== "playback" ? handleMinimapTeleport : undefined}
        />
      )}

      <BuilderToolbar
        open={viewerMode === "simulator" && builderMode && !showMap3D}
        assetType={builderAsset}
        gateCount={courseData?.gates.length ?? 0}
        selectedIdx={selectedGateIdx}
        saving={savingCourse}
        onSelectAssetType={setBuilderAsset}
        onPlaceAsset={() => {
          const st = simEngineRef.current.getState();
          setCourseData((prev) => {
            const base = prev ?? createEmptyCustomCourse(jobId ?? "custom");
            const next = placeAssetAtDrone(base, st.pos, st.yaw, builderAsset, 1.35, 2.0);
            setSelectedGateIdx(next.gates.length - 1);
            return next;
          });
          setCourseActive(true);
        }}
        onUndo={() => {
          setCourseData((prev) => {
            if (!prev || prev.gates.length === 0) return prev;
            const next = deleteGate(prev, prev.gates.length - 1);
            setSelectedGateIdx(next.gates.length - 1);
            return next;
          });
        }}
        onDeleteSelected={() => {
          setCourseData((prev) => {
            if (!prev || selectedGateIdx < 0) return prev;
            const next = deleteGate(prev, selectedGateIdx);
            setSelectedGateIdx(Math.min(selectedGateIdx, next.gates.length - 1));
            return next;
          });
        }}
        onRotateSelected={(dRad) =>
          setCourseData((prev) => (prev ? rotateGateYaw(prev, selectedGateIdx, dRad) : prev))
        }
        onResizeSelected={(dM) =>
          setCourseData((prev) => (prev ? resizeGate(prev, selectedGateIdx, dM) : prev))
        }
        onClear={() => {
          setCourseData(createEmptyCustomCourse(jobId ?? "custom"));
          setSelectedGateIdx(-1);
        }}
        onSave={() => void saveCustomCourse()}
        onPlayRace={startRace}
        onClose={() => setBuilderMode(false)}
      />

      <StreetViewModal
        open={streetViewOpen}
        jobId={jobId}
        frame={streetViewFrame}
        distanceM={streetViewDistM}
        prevFrameId={streetViewPrevId}
        nextFrameId={streetViewNextId}
        rigExtrinsics={streetViewRig}
        renderView={renderView}
        initialYaw={viewerMode === "simulator" ? simState.yaw : freeCamRef.current.yaw}
        initialPitch={viewerMode === "simulator" ? simState.pitch : freeCamRef.current.pitch}
        onStepFrame={stepStreetViewFrame}
        onResume={() => {
          setStreetViewOpen(false);
          dirtyRef.current = true;
        }}
        onTeleportHere={(f) => {
          if (viewerModeRef.current === "simulator") {
            simEngineRef.current.resetToPose(f.pos, simState.yaw);
            setSimState({ ...simEngineRef.current.getState() });
          } else {
            freeCamRef.current = { ...freeCamRef.current, pos: [...f.pos] };
          }
          setStreetViewOpen(false);
          dirtyRef.current = true;
        }}
      />

      {hitFlash !== "none" && (
        <div
          className={`pointer-events-none fixed inset-0 z-20 ring-4 ring-inset ${
            hitFlash === "crash" ? "ring-rose-500/75" : "ring-amber-400/65"
          }`}
        />
      )}

      <FoveatedHud
        jobId={jobId}
        datasetName={job?.dataset_name}
        connected={connected}
        fallbackActive={Boolean(conflictDetail)}
        meta={meta}
        gaussianCount={
          typeof job?.metrics?.gaussian_count === "number"
            ? job.metrics.gaussian_count
            : undefined
        }
        foveatedMode={foveatedMode}
        debugRing={debugRing}
        gazeFollow={gazeFollow}
        reliability={reliability && hasReliability && !inBrowser}
        hasReliability={hasReliability && !inBrowser}
        browserDrawn={Boolean(inBrowser)}
        hasFloorPlan={hasFloorPlan}
        hasReflight={reflight !== null}
        videoUrl={hasVideo && jobId ? viewerVideoUrl(jobId) : null}
        onOpenFloorPlan={() => setFloorPlanOpen(true)}
        tool={tool}
        onToggleTool={toggleTool}
        onToggleReliability={() => setReliability((v) => !v)}
        resPreset={resPreset}
        showHelp={showHelp}
        onFoveatedModeChange={setFoveatedMode}
        onToggleDebugRing={() => setDebugRing((v) => !v)}
        onToggleGazeFollow={() => {
          setGazeFollow((v) => {
            if (v) gazeRef.current = [0.5, 0.5];
            return !v;
          });
        }}
        onToggleResPreset={() => setResPreset((p) => (p === "720p" ? "1080p" : "720p"))}
        onSnapshot={() => void handleSnapshot()}
        onToggleHelp={() => setShowHelp((v) => !v)}
      />

      {/* M4.8 Active Engine · Renderer · Physics status pill */}
      {!showMap3D && (bundleEngine || inBrowser !== null || physicsBadge) && (
        <div
          aria-label="Active engine and physics status"
          className="pointer-events-none fixed left-1/2 top-[58px] z-20 flex -translate-x-1/2 items-center gap-1.5 rounded-full border border-white/10 bg-zinc-950/75 px-2.5 py-0.5 font-mono text-[10px] text-zinc-300 backdrop-blur-md"
        >
          {bundleEngine && (
            <span className="text-violet-200">
              {bundleEngine === "spirula"
                ? "Spirula"
                : bundleEngine === "devenav"
                  ? "Native C++"
                  : bundleEngine === "d2m_v1"
                    ? "Python V1"
                    : "Python V2"}
            </span>
          )}
          {inBrowser !== null && (
            <>
              {bundleEngine && <span className="text-zinc-600">·</span>}
              <span className={inBrowser ? "text-amber-200" : "text-emerald-300"}>
                {inBrowser ? "WebGL2" : "CUDA"}
              </span>
            </>
          )}
          {physicsBadge && (
            <>
              <span className="text-zinc-600">·</span>
              <span className="text-cyan-200">{physicsBadge}</span>
            </>
          )}
        </div>
      )}

      {/* M3.2 Viewer Mode Switcher (Playback | Free Fly | Simulator) */}
      <div className="fixed left-1/2 top-4 z-30 flex -translate-x-1/2 items-center gap-1 rounded-full border border-white/15 bg-zinc-950/85 p-1 text-xs shadow-xl backdrop-blur-md">
        {(["playback", "free", "simulator"] as ViewerMode[]).map((m) => (
          <button
            key={m}
            type="button"
            onClick={() => {
              if (m === "simulator") {
                enterSimulatorMode();
              } else if (m === "free") {
                if (camModeRef.current !== "free") {
                  const pose = trajectory.poseAt(
                    tRef.current,
                    camModeRef.current as "fpv" | "chase" | "overview"
                  );
                  freeCamRef.current = freeCameraFromViewmat(pose.viewmat);
                }
                setPlaying(false);
                setCameraMode("free");
                setViewerMode("free");
                setSimDrawerOpen(false);
              } else {
                setCameraMode("fpv");
                setViewerMode("playback");
                setSimDrawerOpen(false);
              }
            }}
            className={`flex items-center gap-1.5 rounded-full px-3 py-1 font-mono text-[11px] transition ${
              viewerMode === m
                ? "bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/60"
                : "text-zinc-300 hover:bg-white/10"
            }`}
          >
            {m === "simulator" && <Gamepad2 className="h-3.5 w-3.5" />}
            <span>{m === "playback" ? "Playback" : m === "free" ? "Free Fly" : "Simulator"}</span>
          </button>
        ))}
        {viewerMode === "simulator" && (
          <button
            type="button"
            onClick={() => setSimDrawerOpen((v) => !v)}
            className={`ml-1 rounded-full p-1.5 transition ${
              simDrawerOpen ? "bg-white/15 text-cyan-300" : "text-zinc-400 hover:bg-white/10 hover:text-white"
            }`}
            title="Toggle Simulator Setup (Tab)"
          >
            <Sliders className="h-3.5 w-3.5" />
          </button>
        )}
      </div>

      {viewerMode === "simulator" && (
        <SimControlsDrawer
          open={simDrawerOpen}
          onClose={() => setSimDrawerOpen(false)}
          simState={simState}
          simCameraView={simCameraView}
          inputConfig={inputConfig}
          simConfig={simConfig}
          gamepad={gamepadSnap}
          onFlightModeChange={(mode) => {
            simEngineRef.current.setMode(mode);
            setSimState({ ...simEngineRef.current.getState() });
          }}
          onSimCameraViewChange={setSimCameraView}
          onInputConfigChange={(patch) => {
            inputMgrRef.current.setConfig(patch);
            setInputConfig({ ...inputMgrRef.current.getConfig() });
          }}
          onSimConfigChange={(patch) => {
            const next = { ...simConfig, ...patch };
            setSimConfig(next);
            simEngineRef.current.updateConfig(patch);
          }}
          onHoverBrake={() => simEngineRef.current.triggerHoverBrake()}
          onRth={() => simEngineRef.current.triggerRTH()}
          onResetHome={() => {
            simEngineRef.current.resetToHome();
            setSimState({ ...simEngineRef.current.getState() });
            dirtyRef.current = true;
          }}
          collisionStatus={collisionStatus}
          showHitboxes={showHitboxes}
          onToggleHitboxes={() => setShowHitboxes((v) => !v)}
          coursePreset={coursePreset}
          courseActive={courseActive}
          builderMode={builderMode}
          showHud={showHud}
          onLoadSavedRace={() => void loadCourseFromServer("custom")}
          onCoursePresetChange={(p) => void loadCourseFromServer(p)}
          onToggleBuilder={() => {
            setBuilderMode((v) => {
              const next = !v;
              if (next) {
                raceManagerRef.current.stop();
                setCourseActive(true);
                if (!courseData) setCourseData(createEmptyCustomCourse(jobId ?? "custom"));
              }
              return next;
            });
          }}
          onClearCourse={() => {
            raceManagerRef.current.stop();
            setRaceSnap(null);
            setBuilderMode(false);
            setCourseActive(false);
          }}
          onStartRace={startRace}
          onToggleHud={() => setShowHud((v) => !v)}
        />
      )}

      {viewerMode !== "simulator" && !showMap3D && (
        <PlaybackDock
        tS={tS}
        tStart={trajectory.tStart}
        tEnd={trajectory.tEnd}
        distanceM={trajectory.distanceAt(tS)}
        totalLengthM={trajectory.totalLengthM}
        playing={playing}
        reverse={reverse}
        speed={speed}
        loop={loop}
        cameraMode={cameraMode}
        showRoute={showRoute}
        showMap3D={showMap3D}
        hasFrames={hasFrames}
        onInspect360={() => void openStreetView()}
        onTogglePlay={() => setPlaying((p) => !p)}
        onPlayForward={() => {
          setReverse(false);
          setPlaying(true);
        }}
        onPlayReverse={() => {
          setReverse(true);
          setPlaying(true);
        }}
        onSpeedChange={setSpeed}
        onToggleLoop={() => setLoop((v) => !v)}
        onScrub={(nextT) => {
          tRef.current = nextT;
          setTS(nextT);
          dirtyRef.current = true;
        }}
        onCameraModeChange={(m) => {
          if (m === "free" && camModeRef.current !== "free") {
            const pose = trajectory.poseAt(
              tRef.current,
              camModeRef.current as "fpv" | "chase" | "overview"
            );
            freeCamRef.current = freeCameraFromViewmat(pose.viewmat);
            setPlaying(false);
          }
          setCameraMode(m);
        }}
        onReset={() => {
          tRef.current = trajectory.tStart;
          setTS(trajectory.tStart);
          setCameraMode("fpv");
          setPlaying(false);
          setShowMap3D(false);
          dirtyRef.current = true;
        }}
        onToggleRoute={() => setShowRoute((v) => !v)}
        onToggleMap3D={() => setShowMap3D((v) => !v)}
      />
      )}
    </div>
  );
}
