import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { AlertCircle, Loader2 } from "lucide-react";
import { getJob, getViewerPath, renderViewerSnapshot } from "../api/client";
import type { CameraMode, FoveatedMode, JobRecord, ViewerFrameMeta, ViewerRenderRequest } from "../api/types";
import { FlightMap3D } from "../components/FlightMap3D";
import { FoveatedHud } from "../components/FoveatedHud";
import { PlaybackDock } from "../components/PlaybackDock";
import { RouteOverlayCanvas } from "../components/RouteOverlayCanvas";
import { useToast } from "../components/ToastProvider";
import {
  dollyFreeCamera,
  freeCameraFromViewmat,
  moveFreeCamera,
  rotateFreeCamera,
  viewmatFromFreeCamera,
  type FreeCameraState,
  type Mat4,
} from "../viewer/cameraMath";
import { TrajectoryController } from "../viewer/trajectory";
import { ViewerWsClient } from "../viewer/viewerWs";

const FOV_DEG = 70;
const FOVEA_CYCLE: FoveatedMode[] = ["off", "balanced", "aggressive"];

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

export function ViewerPage() {
  const { jobId } = useParams();
  const toast = useToast();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<ViewerWsClient | null>(null);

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
  const [gazeFollow, setGazeFollow] = useState(false);
  const [resPreset, setResPreset] = useState<"720p" | "1080p">("1080p");
  const [showHelp, setShowHelp] = useState(false);
  const [activeViewmat, setActiveViewmat] = useState<Mat4 | null>(null);

  // Refs synced for rAF loop without re-subscribing
  const tRef = useRef(0);
  const playingRef = useRef(false);
  const reverseRef = useRef(false);
  const speedRef = useRef(1);
  const loopRef = useRef(true);
  const camModeRef = useRef<CameraMode>("fpv");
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
  foveaRef.current = foveatedMode;
  ringRef.current = debugRing;
  resRef.current = resPreset;
  trajRef.current = trajectory;

  const buildRequest = useCallback((): ViewerRenderRequest | null => {
    const tc = trajRef.current;
    if (!tc) return null;
    const { width, height } = alignedRenderSize(resRef.current);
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
      fmt: "jpeg",
      quality: 95,
    };
  }, []);

  const pushCurrentFrame = useCallback(() => {
    const req = buildRequest();
    if (!req) return;
    if (camModeRef.current === "free" && req.viewmat) {
      setActiveViewmat(req.viewmat);
    } else if (trajRef.current) {
      setActiveViewmat(trajRef.current.poseAt(tRef.current, camModeRef.current as "fpv" | "chase" | "overview").viewmat);
    }
    wsRef.current?.requestFrame(req);
  }, [buildRequest]);

  // Load job metadata + path.json
  useEffect(() => {
    if (!jobId) return;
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
  }, [jobId]);

  const connectWs = useCallback(() => {
    if (!jobId) return;
    wsRef.current?.release();
    setConflictDetail(null);

    const client = new ViewerWsClient(jobId, {
      onOpen: () => {
        setConnected(true);
        dirtyRef.current = true;
        const req = buildRequest();
        if (req) client.requestFrame(req);
      },
      onFrame: (blob, frameMeta) => {
        setMeta(frameMeta);
        setHasFirstFrame(true);
        const canvas = canvasRef.current;
        if (!canvas) return;
        void createImageBitmap(blob).then((bitmap) => {
          const ctx = canvas.getContext("2d");
          if (ctx) {
            if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
              canvas.width = bitmap.width;
              canvas.height = bitmap.height;
            }
            ctx.drawImage(bitmap, 0, 0);
          }
          bitmap.close();
        });
      },
      onConflict409: (detail) => {
        setConnected(false);
        setConflictDetail(detail);
        setShowMap3D(true);
      },
      onError: (_code, detail) => {
        toast.push("error", "Viewer error", detail);
      },
      onClose: () => {
        setConnected(false);
      },
    });
    wsRef.current = client;
    client.connect();
  }, [jobId, buildRequest, toast]);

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
  }, [tS, cameraMode, foveatedMode, debugRing, resPreset, gazeFollow]);

  // Main animation & input loop
  useEffect(() => {
    if (!trajectory) return;
    let rafId = 0;
    let lastMs = performance.now();

    const tick = (nowMs: number) => {
      rafId = requestAnimationFrame(tick);
      const dtS = Math.min(0.1, Math.max(0.001, (nowMs - lastMs) / 1000));
      lastMs = nowMs;

      let moved = false;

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
          setPlaying(false);
        }
        freeCamRef.current = moveFreeCamera(
          freeCamRef.current,
          { forward: fwd, right, up, sprint: keys.has("ShiftLeft") || keys.has("ShiftRight") },
          dtS
        );
        moved = true;
      }

      if (moved || dirtyRef.current) {
        dirtyRef.current = false;
        pushCurrentFrame();
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [trajectory, pushCurrentFrame]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLTextAreaElement) return;
      keysRef.current.add(ev.code);

      if (ev.code === "Space") {
        ev.preventDefault();
        setPlaying((p) => !p);
      } else if (ev.code === "KeyF") {
        setFoveatedMode((m) => FOVEA_CYCLE[(FOVEA_CYCLE.indexOf(m) + 1) % FOVEA_CYCLE.length]);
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
        if (trajectory) {
          tRef.current = trajectory.tStart;
          setTS(trajectory.tStart);
          setCameraMode("fpv");
          setPlaying(false);
          dirtyRef.current = true;
        }
      } else if (ev.key === "?") {
        setShowHelp((v) => !v);
      } else if (ev.code === "Escape") {
        setShowHelp(false);
        setPlaying(false);
      }
    };
    const onKeyUp = (ev: KeyboardEvent) => {
      keysRef.current.delete(ev.code);
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [trajectory]);

  const handlePointerDown = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    if (ev.button !== 0 || showMap3D) return;
    dragRef.current = { active: true, x: ev.clientX, y: ev.clientY };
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
    freeCamRef.current = dollyFreeCamera(freeCamRef.current, ev.deltaY < 0 ? 0.9 : -0.9);
    dirtyRef.current = true;
  };

  const handleSnapshot = async () => {
    if (!jobId) return;
    const req = buildRequest();
    if (!req) return;
    try {
      const snap = await renderViewerSnapshot(jobId, { ...req, quality: 97 });
      const url = URL.createObjectURL(snap.blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${jobId}_${foveatedMode}.jpg`;
      a.click();
      URL.revokeObjectURL(url);
      toast.push("success", "Snapshot saved", `${snap.gpuMs.toFixed(1)} ms GPU · ${snap.vramMb.toFixed(0)} MB VRAM`);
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
        onWheel={handleWheel}
        className={`fixed inset-0 z-0 h-full w-full cursor-grab object-fill active:cursor-grabbing ${
          showMap3D ? "invisible" : "visible"
        }`}
      />

      {/* First-frame loading shimmer */}
      {!hasFirstFrame && !showMap3D && (
        <div className="pointer-events-none fixed inset-0 z-10 flex flex-col items-center justify-center gap-2 bg-[#0e1014]/70 text-[#cbd5e1]">
          <Loader2 className="h-7 w-7 animate-spin text-[#f2c230]" />
          <p className="text-xs">Warming CUDA foveated renderer…</p>
        </div>
      )}

      {/* Three.js WebGL2 3D Flight Map & 409 fallback */}
      {showMap3D && (
        <FlightMap3D
          trajectory={trajectory}
          tS={tS}
          bannerText={
            conflictDetail
              ? "GPU busy running a pipeline job — showing interactive 3D Flight Map."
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
        />
      )}

      {/* Projected 3D route line overlay */}
      {!showMap3D && (
        <RouteOverlayCanvas
          visible={showRoute}
          trajectory={trajectory}
          viewmat={activeViewmat}
          tS={tS}
          fovDeg={FOV_DEG}
          showDroneMarker={cameraMode !== "fpv"}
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
    </div>
  );
}
