import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { AlertCircle, Loader2 } from "lucide-react";
import {
  getHealth,
  getJob,
  getViewerPath,
  pickViewerPoint,
  putViewerNotes,
  renderViewerSnapshot,
  viewerFloorPlanUrl,
  viewerReflightMapUrl,
  viewerVideoUrl,
} from "../api/client";
import type {
  CameraMode,
  FlightMode,
  FoveatedMode,
  JobRecord,
  ReflightPlace,
  SceneNote,
  SimCameraView,
  ViewerFrameMeta,
  ViewerMode,
  ViewerRenderRequest,
} from "../api/types";
import { BuilderToolbar } from "../components/BuilderToolbar";
import { EngineStatusPill } from "../components/EngineStatusPill";
import { FlightHud } from "../components/FlightHud";
import { FloorPlanModal } from "../components/FloorPlanModal";
import { FoveatedHud, type ViewerTool } from "../components/FoveatedHud";
import { HitboxLegend } from "../components/HitboxLegend";
import { HologramOverview3D } from "../components/HologramOverview3D";
import { MeasureOverlay, type MeasurePoint } from "../components/MeasureOverlay";
import { NotesPanel } from "../components/NotesPanel";
import { PlaybackDock } from "../components/PlaybackDock";
import { ReflightPanel } from "../components/ReflightPanel";
import { RouteOverlayCanvas } from "../components/RouteOverlayCanvas";
import { SceneMinimap } from "../components/SceneMinimap";
import { SimControlsDrawer } from "../components/SimControlsDrawer";
import { StreetViewModal } from "../components/StreetViewModal";
import { useToast } from "../components/ToastProvider";
import { ViewerModeSwitcher } from "../components/ViewerModeSwitcher";
import { BrowserFrameClient } from "../viewer/browserRenderer";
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
import type { SixDirProbes } from "../viewer/collisionWorld";
import { computePlacementAhead } from "../viewer/courseBuilder";
import { CrashTracker, type CrashSnapshot } from "../viewer/crashTracker";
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
import { alignedRenderSize, FOV_DEG } from "../viewer/renderSize";
import { computeSceneBounds, type SceneBounds } from "../viewer/sceneBounds";
import { SimOverlay3D } from "../viewer/simOverlay3d";
import { TrajectoryController, type FollowMode } from "../viewer/trajectory";
import { useCourse } from "../viewer/useCourse";
import { useHitboxMesh } from "../viewer/useHitboxMesh";
import { useKeyboard } from "../viewer/useKeyboard";
import { useHologramPoints, useSceneAssets } from "../viewer/useSceneAssets";
import { useStreetView } from "../viewer/useStreetView";
import { ViewerWsClient } from "../viewer/viewerWs";

const FOVEA_CYCLE: FoveatedMode[] = ["off", "balanced", "aggressive"];
const FLIGHT_MODE_CYCLE: FlightMode[] = ["N", "S", "M"];
const SIM_VIEW_CYCLE: SimCameraView[] = ["fpv", "chase", "los"];
const NO_INPUT = { throttle: 0, strafe: 0, forward: 0, yawRate: 0, boost: 0, precision: 0 };
const next = <T,>(cycle: T[], current: T): T => cycle[(cycle.indexOf(current) + 1) % cycle.length];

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
  const reliabilityRef = useRef(false);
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
  const [floorPlanOpen, setFloorPlanOpen] = useState(false);
  const [tool, setTool] = useState<ViewerTool | null>(null);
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
  const [hitFlash, setHitFlash] = useState<"none" | "touch" | "crash">("none");
  const [crashSnapshot, setCrashSnapshot] = useState<CrashSnapshot>(() =>
    new CrashTracker().getSnapshot()
  );
  const [ignoreGentleLanding, setIgnoreGentleLanding] = useState(true);
  const [showHud, setShowHud] = useState(true);
  const [simProbes, setSimProbes] = useState<SixDirProbes | null>(null);

  // The animation loop reads these, so that it does not restart on every change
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
  const crashTrackerRef = useRef<CrashTracker>(new CrashTracker());
  const hitFlashTimerRef = useRef<number | null>(null);
  const overlay3dCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlay3dRef = useRef<SimOverlay3D | null>(null);
  const foveaRef = useRef<FoveatedMode>("off");
  const ringRef = useRef(false);
  const gazeRef = useRef<[number, number]>([0.5, 0.5]);
  const resRef = useRef<"720p" | "1080p">("1080p");
  const freeCamRef = useRef<FreeCameraState>({ pos: [0, 0, 1.5], yaw: 0, pitch: 0 });
  const keysRef = useRef<Set<string>>(new Set());
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 });
  const dirtyRef = useRef(true);
  const trajRef = useRef<TrajectoryController | null>(null);

  const scene = useSceneAssets(jobId);
  const { hasReliability, hasFloorPlan, floorPlanMeta, collisionVersion, collisionWorldRef, tsdfMeshRef, notes, setNotes, reflight } = scene;
  const hologramPoints = useHologramPoints(jobId, showMap3D && scene.hasHologramPoints);
  const hitbox = useHitboxMesh({ jobId, showHitboxes, showMap3D, collisionVersion, collisionWorldRef, tsdfMeshRef, overlay3dRef, dirtyRef });
  const hitboxLookRef = hitbox.lookRef;
  const greedyMeshRef = hitbox.greedyMeshRef;
  const street = useStreetView(jobId);
  const { openAt: openStreetViewAt, openRef: streetViewOpenRef, close: closeStreetView } = street;

  tRef.current = tS;
  playingRef.current = playing;
  reverseRef.current = reverse;
  speedRef.current = speed;
  loopRef.current = loop;
  camModeRef.current = cameraMode;
  viewerModeRef.current = viewerMode;
  simCamViewRef.current = simCameraView;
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

  const syncSimState = useCallback(() => {
    setSimState({ ...simEngineRef.current.getState() });
    dirtyRef.current = true;
  }, []);

  const forgetFlight = useCallback(() => {
    crashTrackerRef.current.reset();
    setCrashSnapshot(crashTrackerRef.current.getSnapshot());
    breadcrumbsRef.current = [];
    setBreadcrumbs([]);
  }, []);

  const onRaceStart = useCallback(() => {
    forgetFlight();
    syncSimState();
  }, [forgetFlight, syncSimState]);

  const course = useCourse({ jobId, simEngineRef, trajRef, collisionWorldRef, onRaceStart });
  const { nowRef: courseNowRef, engineRef: courseEngineRef, raceManagerRef } = course;
  const setCourseActive = course.setActive;
  const setCourseProgress = course.setProgress;
  const setRaceSnap = course.setRace;
  const keepBestRef = useRef(course.keepBest);
  keepBestRef.current = course.keepBest;

  /** Free flight continues from wherever the camera is now. */
  const takeOverCamera = useCallback(() => {
    const tc = trajRef.current;
    if (tc && camModeRef.current !== "free") {
      freeCamRef.current = freeCameraFromViewmat(tc.poseAt(tRef.current, camModeRef.current).viewmat);
    }
    setPlaying(false);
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
        : tc.poseAt(tRef.current, camModeRef.current).viewmat;
    const curFree = freeCameraFromViewmat(curViewmat);

    const eng = new FlightPhysicsEngine(createSimState(homeFree.pos, homeFree.yaw, "N"), simConfig);
    eng.resetToPose(curFree.pos, curFree.yaw);
    simEngineRef.current = eng;
    setSimState({ ...eng.getState() });
    setViewerMode("simulator");
    setSimDrawerOpen(true);
    dirtyRef.current = true;
  }, [simConfig]);

  const openStreetView = useCallback(() => {
    setPlaying(false);
    let pos = freeCamRef.current.pos;
    if (viewerModeRef.current === "simulator") {
      pos = simEngineRef.current.getState().pos;
    } else if (camModeRef.current !== "free" && trajRef.current) {
      const pose = trajRef.current.poseAt(tRef.current, "fpv");
      pos = pose.dronePos;
      freeCamRef.current = freeCameraFromViewmat(pose.viewmat);
    }
    void openStreetViewAt(pos);
  }, [openStreetViewAt]);

  const buildRequest = useCallback((): ViewerRenderRequest | null => {
    if (!trajRef.current) return null;
    const mode = camModeRef.current;
    const common = {
      ...alignedRenderSize(resRef.current),
      fov_deg: FOV_DEG,
      mode: foveaRef.current,
      gaze_xy: gazeRef.current,
      debug_ring: ringRef.current,
      reliability: reliabilityRef.current,
      fmt: "jpeg" as const,
      quality: 95,
    };
    if (viewerModeRef.current === "simulator") {
      return { ...common, camera_mode: "free", viewmat: computeSimViewmat(simEngineRef.current.getState(), simCamViewRef.current) };
    }
    if (mode === "free") return { ...common, camera_mode: "free", viewmat: viewmatFromFreeCamera(freeCamRef.current) };
    return { ...common, camera_mode: mode, t_s: tRef.current };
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

  // The job and its flight path
  useEffect(() => {
    if (!jobId) return;
    forgetFlight();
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

    return () => {
      active = false;
    };
  }, [jobId, forgetFlight]);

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
      return trajRef.current.poseAt(req.t_s, (req.camera_mode as FollowMode) || "fpv").viewmat;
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
                const look = hitboxLookRef.current;
                ov.updateHitboxState(look.show, look.visibility, look.style, look.scope, st.pos, performance.now() * 0.001);
                const now = courseNowRef.current;
                ov.updateGates(
                  now.active ? now.data?.gates : undefined,
                  now.progress?.activeIdx ?? 0,
                  now.building ? now.selectedIdx : -1,
                  now.building,
                  performance.now()
                );
                ov.updateRacingLine(now.active ? now.spline : undefined);
                ov.updateGhostDrone(now.active ? now.race?.ghostPose : null, performance.now());
                ov.updatePlacementReticle(
                  now.building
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
  }, [jobId, inBrowser, buildRequest, toast, collisionWorldRef, courseNowRef, hitboxLookRef]);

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
  }, [trajectory, collisionWorldRef, greedyMeshRef, tsdfMeshRef]);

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
  }, [trajectory, floorPlanMeta, collisionVersion, collisionWorldRef]);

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

  // Free flight stops at walls: behind them nothing was filmed and the picture is noise.
  const stopAtWalls = useCallback(
    (from: FreeCameraState, to: FreeCameraState): FreeCameraState => {
      const world = collisionWorldRef.current;
      return world ? { ...to, pos: world.resolveSphere(from.pos, to.pos, [0, 0, 0], FREE_CAMERA_RADIUS_M).pos } : to;
    },
    [collisionWorldRef]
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
            closeStreetView();
            dirtyRef.current = true;
          }
          return;
        }
        const eng = simEngineRef.current;

        if (polled.actions.cycleMode) {
          eng.setMode(next(FLIGHT_MODE_CYCLE, eng.getState().mode));
          dirtyRef.current = true;
        }
        if (polled.actions.cycleCamera) {
          setSimCameraView((v) => next(SIM_VIEW_CYCLE, v));
        }
        if (polled.actions.hoverBrake) eng.triggerHoverBrake();
        if (polled.actions.rth) eng.triggerRTH();
        if (polled.actions.reset) {
          const { active: racing, data, progress } = courseNowRef.current;
          const passed = progress?.activeIdx ?? 0;
          if (racing && data && data.gates.length > 0 && passed > 0) {
            const { pos: p, normal: n } = data.gates[Math.min(passed, data.gates.length) - 1];
            eng.resetToPose([p[0] + n[0] * 1.2, p[1] + n[1] * 1.2, p[2] + n[2] * 1.2], Math.atan2(n[0], n[1]));
          } else {
            eng.resetToHome();
          }
          syncSimState();
        }
        if (polled.actions.inspect360) {
          openStreetView();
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
        const effInput = racePhase === "countdown" ? NO_INPUT : polled.flight;

        const nextSt = eng.step(
          effInput,
          dtS,
          cw ? (p0, p1, v, r) => cw.resolveSphere(p0, p1, v, r) : undefined,
          groundClearance
        );

        const crashTick = crashTrackerRef.current.recordContacts(nextSt.lastContacts, nowMs);

        const ce = courseEngineRef.current;
        const nextProg =
          courseNowRef.current.active && ce
            ? ce.step(prevPos, nextSt.pos, nextSt.lastHit, dtS, crashTick.openedEvents.length)
            : null;
        const nextRace = raceManagerRef.current.step(
          dtS,
          nextSt.pos,
          nextSt.quatWxyz,
          courseNowRef.current.data,
          Boolean(nextProg?.completed)
        );
        if (nextRace.newPersonalBest) keepBestRef.current(nextRace.bestTimeS);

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
            takeOverCamera();
            setCameraMode("free");
            setViewerMode("free");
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
        pushCurrentFrame();
        if (viewerModeRef.current !== "simulator") {
          let curPos: Vec3;
          let curYaw: number;
          if (camModeRef.current === "free") {
            curPos = [...freeCamRef.current.pos] as Vec3;
            curYaw = freeCamRef.current.yaw;
          } else {
            const pose = trajectory.poseAt(
              tRef.current,
              camModeRef.current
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
  }, [trajectory, pushCurrentFrame, openStreetView, closeStreetView, syncSimState, stopAtWalls, takeOverCamera, setCourseActive, setCourseProgress, setRaceSnap, collisionWorldRef, courseEngineRef, courseNowRef, raceManagerRef, streetViewOpenRef]);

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

  const changeMode = (mode: ViewerMode) => {
    if (mode === "simulator") {
      enterSimulatorMode();
      return;
    }
    if (mode === "free") takeOverCamera();
    setCameraMode(mode === "free" ? "free" : "fpv");
    setViewerMode(mode);
    setSimDrawerOpen(false);
  };

  const setFlightMode = (mode: FlightMode) => {
    simEngineRef.current.setMode(mode);
    syncSimState();
  };

  const simulatorKeys: Record<string, () => void> = {
    Digit1: () => setFlightMode("N"),
    Digit2: () => setFlightMode("S"),
    Digit3: () => setFlightMode("M"),
    KeyP: () => course.building && course.placeAhead(),
    Tab: () => setSimDrawerOpen((v) => !v),
  };
  const recordingKeys: Record<string, () => void> = {
    Space: () => setPlaying((v) => !v),
    KeyX: () => toggleTool("measure"),
    KeyN: () => toggleTool("notes"),
    KeyC: () => setCameraMode("chase"),
    KeyO: () => setCameraMode("overview"),
    KeyR: returnToPath,
    KeyF: () => setFoveatedMode((m) => next(FOVEA_CYCLE, m)), // in the simulator F descends
    KeyV: openStreetView, // the simulator's input manager has its own V, shared with the gamepad
  };
  const sharedKeys: Record<string, () => void> = {
    KeyT: () => setReliability((v) => !v),
    KeyG: () => setDebugRing((v) => !v),
    KeyL: () => setShowRoute((v) => !v),
    KeyM: () => setShowMap3D((v) => !v),
  };

  useKeyboard({
    onDown: (ev) => {
      if (streetViewOpenRef.current) return; // the photo window handles its own keys
      keysRef.current.add(ev.code);
      inputMgrRef.current.onKeyDown(ev.code, ev.repeat);
      const simulating = viewerModeRef.current === "simulator";
      const action = { ...sharedKeys, ...(simulating ? simulatorKeys : recordingKeys) }[ev.code];
      if (action) {
        if (ev.code === "Space" || ev.code === "Tab") ev.preventDefault();
        action();
      } else if (ev.key === "?") {
        setShowHelp((v) => !v);
      } else if (ev.code === "Escape") {
        setShowHelp(false);
        if (!simulating) setPlaying(false);
      }
    },
    onUp: (ev) => {
      keysRef.current.delete(ev.code);
      inputMgrRef.current.onKeyUp(ev.code);
    },
    onBlur: () => {
      keysRef.current.clear();
      inputMgrRef.current.clearKeys();
    },
  });

  const handlePointerDown = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    if (ev.button !== 0 || showMap3D) return;
    dragRef.current = { active: true, x: ev.clientX, y: ev.clientY };
    pressRef.current = { x: ev.clientX, y: ev.clientY };
    if (camModeRef.current !== "free" && trajectory) {
      takeOverCamera();
      setCameraMode("free");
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
      takeOverCamera();
      setCameraMode("free");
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
        <p className="text-sm">Loading the scene and its flight path…</p>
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
              : "Starting the renderer…"}
          </p>
        </div>
      )}

      {/* M4.4 Interactive 3D Hologram Dollhouse Overview & 409 fallback */}
      {showMap3D && (
        <HologramOverview3D
          trajectory={trajectory}
          sceneBounds={sceneBounds}
          collisionWorld={collisionWorldRef.current}
          greedyMesh={greedyMeshRef.current}
          floorPlanUrl={hasFloorPlan && jobId ? viewerFloorPlanUrl(jobId) : null}
          floorPlanMeta={floorPlanMeta}
          hologramPointsBuffer={hologramPoints}
          tS={tS}
          simPos={viewerMode === "simulator" ? simState.pos : null}
          courseGates={viewerMode === "simulator" && course.active ? course.data?.gates : undefined}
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
              syncSimState();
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
          aboveDock={viewerMode !== "simulator"}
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
          visible={showRoute && !(viewerMode === "simulator" && course.active && !course.building)}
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
        visibility={hitbox.visibility}
        style={hitbox.style}
        scope={hitbox.scope}
        mergedTris={hitbox.meshStats?.mergedTris ?? null}
        reductionPct={hitbox.meshStats?.reductionPct ?? null}
        onVisibilityChange={hitbox.setVisibility}
        onStyleChange={hitbox.setStyle}
        onScopeChange={hitbox.setScope}
      />

      {viewerMode === "simulator" && !showMap3D && (
        <FlightHud
          visible={showHud}
          simState={simState}
          gamepad={gamepadSnap}
          probes={simProbes}
          courseProgress={course.active ? course.progress : null}
          raceSnap={course.active ? course.race : null}
          collisionWorld={collisionWorldRef.current}
          course={course.active ? course.data : null}
          racingSpline={course.active ? course.spline : undefined}
          crashSnapshot={crashSnapshot}
          ignoreGentleLanding={ignoreGentleLanding}
          onToggleIgnoreGentleLanding={handleToggleIgnoreGentleLanding}
          onResetCrashes={handleResetCrashes}
          onInspect360={openStreetView}
        />
      )}

      {/* M4.2 Whole-Scene Informational Minimap across Playback, Free Fly & Simulator */}
      {!showMap3D && !street.open && !floorPlanOpen && (
        <SceneMinimap
          sceneBounds={sceneBounds}
          collisionWorld={collisionWorldRef.current}
          trajectory={trajectory}
          floorPlanUrl={hasFloorPlan && jobId ? viewerFloorPlanUrl(jobId) : null}
          floorPlanMeta={floorPlanMeta}
          dronePos={viewerMode === "simulator" ? simState.pos : minimapPose.pos}
          droneYaw={viewerMode === "simulator" ? simState.yaw : minimapPose.yaw}
          viewerMode={viewerMode}
          breadcrumbs={breadcrumbs}
          crashEvents={crashSnapshot.events}
          notes={notes}
          course={course.active ? course.data : null}
          racingSpline={course.active ? course.spline : undefined}
          courseProgress={course.active ? course.progress : null}
          onTeleport={viewerMode !== "playback" ? handleMinimapTeleport : undefined}
        />
      )}

      <BuilderToolbar
        open={viewerMode === "simulator" && course.building && !showMap3D}
        assetType={course.asset}
        gateCount={course.data?.gates.length ?? 0}
        selectedIdx={course.selectedIdx}
        saving={course.saving}
        onSelectAssetType={course.setAsset}
        onPlaceAsset={course.placeAhead}
        onUndo={course.undo}
        onDeleteSelected={course.deleteSelected}
        onRotateSelected={course.rotateSelected}
        onResizeSelected={course.resizeSelected}
        onClear={course.clearGates}
        onSave={() => void course.save()}
        onPlayRace={course.startRace}
        onClose={() => course.setBuilding(false)}
      />

      <StreetViewModal
        open={street.open}
        jobId={jobId}
        frame={street.frame}
        distanceM={street.distM}
        prevFrameId={street.prevId}
        nextFrameId={street.nextId}
        rigExtrinsics={street.rig}
        renderView={renderView}
        initialYaw={viewerMode === "simulator" ? simState.yaw : freeCamRef.current.yaw}
        initialPitch={viewerMode === "simulator" ? simState.pitch : freeCamRef.current.pitch}
        onStepFrame={street.step}
        onResume={() => {
          closeStreetView();
          dirtyRef.current = true;
        }}
        onTeleportHere={(f) => {
          if (viewerModeRef.current === "simulator") {
            simEngineRef.current.resetToPose(f.pos, simState.yaw);
            setSimState({ ...simEngineRef.current.getState() });
          } else {
            freeCamRef.current = { ...freeCamRef.current, pos: [...f.pos] };
          }
          closeStreetView();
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
        videoUrl={scene.hasVideo && jobId ? viewerVideoUrl(jobId) : null}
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

      {!showMap3D && (
        <EngineStatusPill engine={scene.bundleEngine} inBrowser={inBrowser} physics={scene.physicsBadge} lower={viewerMode === "simulator"} />
      )}

      <ViewerModeSwitcher mode={viewerMode} onMode={changeMode} setupOpen={simDrawerOpen} onToggleSetup={() => setSimDrawerOpen((v) => !v)} />

      {viewerMode === "simulator" && (
        <SimControlsDrawer
          open={simDrawerOpen}
          onClose={() => setSimDrawerOpen(false)}
          simState={simState}
          simCameraView={simCameraView}
          inputConfig={inputConfig}
          simConfig={simConfig}
          gamepad={gamepadSnap}
          onFlightModeChange={setFlightMode}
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
            syncSimState();
          }}
          collisionStatus={scene.collisionStatus}
          showHitboxes={showHitboxes}
          onToggleHitboxes={() => setShowHitboxes((v) => !v)}
          coursePreset={course.preset}
          courseActive={course.active}
          builderMode={course.building}
          showHud={showHud}
          onLoadSavedRace={() => void course.load("custom")}
          onCoursePresetChange={(p) => void course.load(p)}
          onToggleBuilder={course.toggleBuilder}
          onClearCourse={course.leave}
          onStartRace={course.startRace}
          onToggleHud={() => setShowHud((v) => !v)}
        />
      )}

      {viewerMode !== "simulator" && (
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
        hasFrames={scene.hasFrames}
        onInspect360={openStreetView}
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
          if (m === "free") takeOverCamera();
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
