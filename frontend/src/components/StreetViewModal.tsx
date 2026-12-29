import { useEffect, useRef, useState } from "react";
import {
  Camera,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Loader2,
  MapPin,
  Play,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { viewerFrameImageUrl } from "../api/client";
import type { ViewerFrameItem } from "../api/types";
import { Pano360Viewer } from "../viewer/pano360";

export interface StreetViewModalProps {
  open: boolean;
  jobId: string;
  frame: ViewerFrameItem | null;
  distanceM: number;
  prevFrameId: string | null;
  nextFrameId: string | null;
  rigExtrinsics?: Record<string, unknown> | null;
  initialYaw: number;
  initialPitch: number;
  splatSnapshotUrl: string | null;
  onStepFrame: (frameId: string) => void;
  onResume: () => void;
  onTeleportHere: (frame: ViewerFrameItem) => void;
}

export function StreetViewModal({
  open,
  jobId,
  frame,
  distanceM,
  prevFrameId,
  nextFrameId,
  rigExtrinsics,
  initialYaw,
  initialPitch,
  splatSnapshotUrl,
  onStepFrame,
  onResume,
  onTeleportHere,
}: StreetViewModalProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<Pano360Viewer | null>(null);
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 });

  const [loadingImg, setLoadingImg] = useState(false);
  const [imgError, setImgError] = useState<string | null>(null);
  const [fovDeg, setFovDeg] = useState(75);
  const [compareOpen, setCompareOpen] = useState(false);
  const [splitPct, setSplitPct] = useState(50);

  // Initialize Three.js WebGL pano viewer when modal opens
  useEffect(() => {
    if (!open || !hostRef.current) return;
    const container = hostRef.current;
    let viewer: Pano360Viewer | null = null;
    try {
      viewer = new Pano360Viewer(container, initialYaw, initialPitch);
      viewerRef.current = viewer;
    } catch {
      setImgError("WebGL2 360° renderer unavailable in this environment.");
      return;
    }

    const onResize = () => {
      if (viewer && container) {
        viewer.setSize(container.clientWidth || 960, container.clientHeight || 540);
      }
    };
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      viewer?.dispose();
      viewerRef.current = null;
    };
  }, [open, initialYaw, initialPitch]);

  // Load real frame texture(s) whenever frame changes
  useEffect(() => {
    if (!open || !frame || !viewerRef.current) return;
    let active = true;
    setLoadingImg(true);
    setImgError(null);

    const v = viewerRef.current;
    const loadPromise =
      frame.has_equirect
        ? v.loadEquirect(viewerFrameImageUrl(jobId, frame.frame_id, "equirect"))
        : frame.has_front && frame.has_rear
          ? v.loadDualFisheye(
              viewerFrameImageUrl(jobId, frame.frame_id, "front"),
              viewerFrameImageUrl(jobId, frame.frame_id, "rear"),
              frame.quat_wxyz,
              rigExtrinsics
            )
          : frame.has_front
            ? v.loadEquirect(viewerFrameImageUrl(jobId, frame.frame_id, "front"))
            : Promise.reject(new Error("No captured image paths linked for this keyframe."));

    loadPromise
      .catch((err) => {
        if (active) setImgError(err instanceof Error ? err.message : "Failed to load 360° frame.");
      })
      .finally(() => {
        if (active) setLoadingImg(false);
      });

    return () => {
      active = false;
    };
  }, [open, jobId, frame, rigExtrinsics]);

  // Keyboard navigation inside modal
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.code === "Escape" || ev.code === "KeyV") {
        ev.preventDefault();
        onResume();
      } else if (ev.code === "ArrowLeft" && prevFrameId) {
        onStepFrame(prevFrameId);
      } else if (ev.code === "ArrowRight" && nextFrameId) {
        onStepFrame(nextFrameId);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, prevFrameId, nextFrameId, onStepFrame, onResume]);

  if (!open || !frame) return null;

  return (
    <div
      role="dialog"
      aria-label="Real 360° Footage Inspector"
      className="fixed inset-0 z-40 flex flex-col bg-black/95 text-zinc-100"
    >
      {/* Top Bar */}
      <div className="z-10 flex items-center justify-between border-b border-white/10 bg-zinc-950/90 px-4 py-2.5 backdrop-blur-md">
        <div className="flex items-center gap-3">
          <span className="flex items-center gap-1.5 rounded-md border border-cyan-400/50 bg-cyan-500/20 px-2.5 py-1 font-mono text-xs font-semibold text-cyan-200">
            <Camera className="h-3.5 w-3.5" />
            REAL 360° FOOTAGE
          </span>
          <span className="font-mono text-xs text-zinc-300">
            Frame #{frame.frame_id} · t={frame.t_s.toFixed(2)}s · {distanceM.toFixed(2)}m away
          </span>
        </div>

        <div className="flex items-center gap-2">
          {splatSnapshotUrl && (
            <button
              type="button"
              onClick={() => setCompareOpen((v) => !v)}
              className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-mono text-xs transition ${
                compareOpen
                  ? "border-amber-400/70 bg-amber-500/20 text-amber-200"
                  : "border-white/15 bg-white/5 text-zinc-200 hover:bg-white/10"
              }`}
            >
              <Columns2 className="h-3.5 w-3.5" />
              A/B vs 3DGS
            </button>
          )}
          <button
            type="button"
            onClick={() => onTeleportHere(frame)}
            className="flex items-center gap-1.5 rounded-lg border border-emerald-400/50 bg-emerald-500/20 px-3 py-1.5 font-mono text-xs text-emerald-200 hover:bg-emerald-500/30"
          >
            <MapPin className="h-3.5 w-3.5" />
            Teleport Here
          </button>
          <button
            type="button"
            onClick={onResume}
            className="flex items-center gap-1.5 rounded-lg bg-cyan-400 px-3.5 py-1.5 font-mono text-xs font-bold text-zinc-950 hover:bg-cyan-300"
          >
            <Play className="h-3.5 w-3.5" />
            Resume Flight
          </button>
        </div>
      </div>

      {/* Main Interactive 360 Viewport */}
      <div className="relative flex-1 overflow-hidden">
        <div
          ref={hostRef}
          onPointerDown={(e) => {
            dragRef.current = { active: true, x: e.clientX, y: e.clientY };
          }}
          onPointerMove={(e) => {
            if (!dragRef.current.active || !viewerRef.current) return;
            const dx = e.clientX - dragRef.current.x;
            const dy = e.clientY - dragRef.current.y;
            dragRef.current.x = e.clientX;
            dragRef.current.y = e.clientY;
            viewerRef.current.rotateBy(-dx * 0.004, dy * 0.004);
          }}
          onPointerUp={() => {
            dragRef.current.active = false;
          }}
          onPointerCancel={() => {
            dragRef.current.active = false;
          }}
          onWheel={(e) => {
            if (!viewerRef.current) return;
            setFovDeg(viewerRef.current.zoomBy(e.deltaY > 0 ? 5 : -5));
          }}
          className="h-full w-full cursor-grab active:cursor-grabbing"
        />

        {/* Optional A/B Split Overlay against paused 3DGS render */}
        {compareOpen && splatSnapshotUrl && (
          <div
            className="pointer-events-none absolute inset-y-0 left-0 overflow-hidden border-r-2 border-amber-400"
            style={{ width: `${splitPct}%` }}
          >
            <img
              src={splatSnapshotUrl}
              alt="Paused 3DGS render"
              className="h-full w-screen max-w-none object-fill"
            />
            <span className="absolute left-3 top-3 rounded bg-black/75 px-2 py-0.5 font-mono text-[11px] text-amber-300">
              3DGS RENDER
            </span>
          </div>
        )}

        {loadingImg && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/40">
            <Loader2 className="h-8 w-8 animate-spin text-cyan-300" />
          </div>
        )}

        {imgError && (
          <div className="pointer-events-none absolute inset-x-0 top-10 mx-auto max-w-md rounded-xl border border-rose-400/40 bg-zinc-950/90 p-4 text-center text-xs text-rose-200">
            {imgError}
          </div>
        )}
      </div>

      {/* Bottom Street-View Stepping & Zoom Dock */}
      <div className="z-10 flex items-center justify-between border-t border-white/10 bg-zinc-950/90 px-4 py-2.5 backdrop-blur-md">
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!prevFrameId}
            onClick={() => prevFrameId && onStepFrame(prevFrameId)}
            className="flex items-center gap-1 rounded-lg border border-white/15 bg-white/5 px-3 py-1 font-mono text-xs disabled:opacity-40 hover:bg-white/10"
          >
            <ChevronLeft className="h-4 w-4" />
            Prev Frame
          </button>
          <button
            type="button"
            disabled={!nextFrameId}
            onClick={() => nextFrameId && onStepFrame(nextFrameId)}
            className="flex items-center gap-1 rounded-lg border border-white/15 bg-white/5 px-3 py-1 font-mono text-xs disabled:opacity-40 hover:bg-white/10"
          >
            Next Frame
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>

        {compareOpen && splatSnapshotUrl && (
          <div className="flex items-center gap-2 font-mono text-[11px] text-amber-200">
            <span>3DGS Split</span>
            <input
              type="range"
              min={5}
              max={95}
              value={splitPct}
              onChange={(e) => setSplitPct(Number(e.target.value))}
              className="w-36 accent-amber-400"
            />
          </div>
        )}

        <div className="flex items-center gap-2 font-mono text-xs">
          <button
            type="button"
            onClick={() => viewerRef.current && setFovDeg(viewerRef.current.zoomBy(8))}
            className="rounded-lg border border-white/15 bg-white/5 p-1.5 hover:bg-white/10"
            title="Zoom Out"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <span className="w-16 text-center text-zinc-300">FOV {Math.round(fovDeg)}°</span>
          <button
            type="button"
            onClick={() => viewerRef.current && setFovDeg(viewerRef.current.zoomBy(-8))}
            className="rounded-lg border border-white/15 bg-white/5 p-1.5 hover:bg-white/10"
            title="Zoom In"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}
