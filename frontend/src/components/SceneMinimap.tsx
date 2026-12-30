import { useEffect, useMemo, useRef, useState } from "react";
import { Compass, Layers, LocateFixed, Maximize2, Minimize2, Scan } from "lucide-react";
import type { CourseFile, FloorPlanMeta, SceneNote, ViewerMode } from "../api/types";
import type { Vec3 } from "../viewer/cameraMath";
import type { CollisionWorld } from "../viewer/collisionWorld";
import type { CourseProgress } from "../viewer/courseEngine";
import type { CrashEvent } from "../viewer/crashTracker";
import {
  buildMinimapRaster,
  canvasToWorld,
  chooseScaleBarMeters,
  computeElevationStatus,
  computeFitPxPerM,
  floorPlanWorldBounds,
  resolveTeleportTarget,
  worldToCanvas,
  type MinimapOrientation,
  type MinimapUnderlay,
  type MinimapViewState,
} from "../viewer/minimapModel";
import type { RacingSplinePoint } from "../viewer/racingLine";
import type { SceneBounds } from "../viewer/sceneBounds";
import type { TrajectoryController } from "../viewer/trajectory";

export interface SceneMinimapProps {
  sceneBounds: SceneBounds;
  collisionWorld: CollisionWorld | null;
  trajectory: TrajectoryController | null;
  floorPlanUrl?: string | null;
  floorPlanMeta?: FloorPlanMeta | null;
  dronePos: Vec3;
  droneYaw: number;
  viewerMode: ViewerMode;
  breadcrumbs: Vec3[];
  crashEvents: CrashEvent[];
  notes?: SceneNote[] | null;
  course?: CourseFile | null;
  racingSpline?: RacingSplinePoint[];
  courseProgress?: CourseProgress | null;
  onTeleport?: (posEnu: Vec3) => void;
}

type LayoutState = "compact" | "expanded" | "collapsed";

const UNDERLAY_CYCLE: MinimapUnderlay[] = ["both", "voxels", "floor_plan"];
const UNDERLAY_LABEL: Record<MinimapUnderlay, string> = {
  both: "Both",
  voxels: "Voxels",
  floor_plan: "Plan",
};

function ElevationTape({ droneZ, bounds, heightPx }: { droneZ: number; bounds: SceneBounds; heightPx: number }) {
  const status = computeElevationStatus(droneZ, bounds);
  const barColor =
    status.level === "danger"
      ? "bg-rose-500"
      : status.level === "warn"
        ? "bg-amber-400"
        : "bg-emerald-400";
  const textColor =
    status.level === "danger"
      ? "text-rose-300"
      : status.level === "warn"
        ? "text-amber-300"
        : "text-emerald-300";

  const markerBottomPct = Math.round(status.frac * 100);
  const topLabel = bounds.ceilingZ !== null ? `${bounds.ceilingZ.toFixed(1)}m` : "OPEN";

  return (
    <div
      className="flex w-[28px] shrink-0 flex-col items-center justify-between border-l border-white/10 bg-[#0b0e14]/90 py-1 font-mono text-[8px] text-zinc-400"
      style={{ height: `${heightPx}px` }}
      title={`Altitude ${droneZ.toFixed(2)} m (AGL ${status.aglM.toFixed(2)} m)`}
      aria-label="Elevation tape"
    >
      <span className="leading-none text-zinc-500">{topLabel}</span>
      <div className="relative my-1 w-1.5 flex-1 rounded-full bg-white/10">
        <div
          className={`absolute inset-x-0 bottom-0 rounded-full opacity-55 ${barColor}`}
          style={{ height: `${markerBottomPct}%` }}
        />
        <div
          className={`absolute left-1/2 h-1.5 w-3.5 -translate-x-1/2 translate-y-1/2 rounded-sm ${barColor} shadow`}
          style={{ bottom: `${markerBottomPct}%` }}
        />
      </div>
      <span className={`font-bold leading-none ${textColor}`}>
        {status.aglM.toFixed(1)}
      </span>
    </div>
  );
}

export function SceneMinimap({
  sceneBounds,
  collisionWorld,
  trajectory,
  floorPlanUrl,
  floorPlanMeta,
  dronePos,
  droneYaw,
  viewerMode,
  breadcrumbs,
  crashEvents,
  notes,
  course,
  racingSpline,
  courseProgress,
  onTeleport,
}: SceneMinimapProps) {
  const [layout, setLayout] = useState<LayoutState>("compact");
  const [orientation, setOrientation] = useState<MinimapOrientation>("north-up");
  const [underlay, setUnderlay] = useState<MinimapUnderlay>("both");
  const [customCenter, setCustomCenter] = useState<[number, number] | null>(null);
  const [zoomMul, setZoomMul] = useState(1.0);
  const [followDrone, setFollowDrone] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<{ active: boolean; moved: boolean; startX: number; startY: number; lastX: number; lastY: number }>({
    active: false,
    moved: false,
    startX: 0,
    startY: 0,
    lastX: 0,
    lastY: 0,
  });
  const floorImgRef = useRef<HTMLImageElement | null>(null);
  const [floorImgLoaded, setFloorImgLoaded] = useState(false);

  const mapW = layout === "expanded" ? 432 : 212;
  const mapH = layout === "expanded" ? 332 : 158;
  const hasFloorPlan = Boolean(floorPlanUrl && floorPlanMeta);

  // Precompute 2.5D architectural raster ONCE per (collisionWorld, sceneBounds)
  const rasterCanvas = useMemo(() => {
    if (!collisionWorld || collisionWorld.solidVoxelsCount === 0) return null;
    if (typeof document === "undefined") return null;
    const raster = buildMinimapRaster(collisionWorld, sceneBounds, 256);
    const off = document.createElement("canvas");
    off.width = raster.width;
    off.height = raster.height;
    const octx = off.getContext?.("2d");
    if (!octx || typeof ImageData === "undefined") return null;
    octx.putImageData(new ImageData(new Uint8ClampedArray(raster.rgba), raster.width, raster.height), 0, 0);
    return { canvas: off, raster };
  }, [collisionWorld, sceneBounds]);

  // Load optional floor_plan.png underlay once
  useEffect(() => {
    if (!floorPlanUrl || !floorPlanMeta) {
      floorImgRef.current = null;
      setFloorImgLoaded(false);
      return;
    }
    let alive = true;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!alive) return;
      floorImgRef.current = img;
      setFloorImgLoaded(true);
    };
    img.onerror = () => {
      if (!alive) return;
      floorImgRef.current = null;
      setFloorImgLoaded(false);
    };
    img.src = floorPlanUrl;
    return () => {
      alive = false;
    };
  }, [floorPlanUrl, floorPlanMeta]);

  const fitPxPerM = useMemo(
    () => computeFitPxPerM(sceneBounds, mapW, mapH, 12),
    [sceneBounds, mapW, mapH]
  );

  const viewState: MinimapViewState = useMemo(() => {
    const centerXY: [number, number] = followDrone
      ? [dronePos[0], dronePos[1]]
      : customCenter ?? sceneBounds.centerXY;
    return {
      centerXY,
      pxPerM: fitPxPerM * zoomMul,
      orientation,
      yawRad: droneYaw,
    };
  }, [followDrone, dronePos, customCenter, sceneBounds.centerXY, fitPxPerM, zoomMul, orientation, droneYaw]);

  const scaleBarM = chooseScaleBarMeters(viewState.pxPerM, 72);
  const scaleBarPx = Math.round(scaleBarM * viewState.pxPerM);

  // Render canvas overlays (zero per-frame voxel polling!)
  useEffect(() => {
    if (layout === "collapsed") return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext?.("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, mapW, mapH);
    ctx.fillStyle = "#0b0f17";
    ctx.fillRect(0, 0, mapW, mapH);

    // Helper for drawing axis-aligned world rects cleanly in both North-Up & Heading-Up
    const drawWorldRectImage = (
      img: HTMLImageElement | HTMLCanvasElement,
      sx: number,
      sy: number,
      sw: number,
      sh: number,
      west: number,
      north: number,
      east: number,
      south: number,
      alpha: number
    ) => {
      ctx.save();
      ctx.globalAlpha = alpha;
      const [cx, cy] = worldToCanvas((west + east) * 0.5, (north + south) * 0.5, viewState, mapW, mapH);
      ctx.translate(cx, cy);
      if (viewState.orientation === "heading-up") {
        ctx.rotate(viewState.yawRad);
      }
      const wPx = (east - west) * viewState.pxPerM;
      const hPx = (north - south) * viewState.pxPerM;
      ctx.drawImage(img, sx, sy, sw, sh, -wPx * 0.5, -hPx * 0.5, wPx, hPx);
      ctx.restore();
    };

    // 1. Optional photorealistic floor_plan.png underlay (cropping 70 px annotate footer)
    const showPlan = hasFloorPlan && floorImgLoaded && floorImgRef.current && (underlay === "floor_plan" || underlay === "both");
    if (showPlan && floorPlanMeta && floorImgRef.current) {
      const fb = floorPlanWorldBounds(floorPlanMeta);
      const srcH = Math.min(fb.sourceH, floorImgRef.current.naturalHeight || fb.sourceH);
      const srcW = Math.min(fb.sourceW, floorImgRef.current.naturalWidth || fb.sourceW);
      drawWorldRectImage(
        floorImgRef.current,
        0,
        0,
        srcW,
        srcH,
        fb.west,
        fb.north,
        fb.east,
        fb.south,
        underlay === "both" ? 0.55 : 0.92
      );
    }

    // 2. Cached 2.5D architectural voxel raster
    const showVoxels = rasterCanvas && (underlay === "voxels" || underlay === "both" || !showPlan);
    if (showVoxels && rasterCanvas) {
      const { canvas: off, raster } = rasterCanvas;
      drawWorldRectImage(
        off,
        0,
        0,
        raster.width,
        raster.height,
        raster.minX,
        raster.maxY,
        raster.maxX,
        raster.minY,
        showPlan ? 0.72 : 1.0
      );
    }

    // 3. Recorded trajectory coverage halo + centerline + START/END
    if (trajectory) {
      const pts = trajectory.getRoutePoints();
      if (pts.length >= 2) {
        ctx.save();
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        // Soft coverage halo
        ctx.strokeStyle = "rgba(242, 194, 48, 0.14)";
        ctx.lineWidth = Math.max(4, Math.min(18, 2.5 * viewState.pxPerM));
        ctx.beginPath();
        pts.forEach((p, idx) => {
          const [x, y] = worldToCanvas(p[0], p[1], viewState, mapW, mapH);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        // Crisp dashed centerline
        ctx.strokeStyle = "rgba(242, 194, 48, 0.65)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.restore();

        const [sx, sy] = worldToCanvas(pts[0][0], pts[0][1], viewState, mapW, mapH);
        ctx.fillStyle = "#34d399";
        ctx.beginPath();
        ctx.arc(sx, sy, 3.2, 0, Math.PI * 2);
        ctx.fill();

        const last = pts[pts.length - 1];
        const [ex, ey] = worldToCanvas(last[0], last[1], viewState, mapW, mapH);
        ctx.fillStyle = "#fb7185";
        ctx.beginPath();
        ctx.arc(ex, ey, 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 4. Explicit AABB/OBB hitboxes
    if (collisionWorld && collisionWorld.boxes.length > 0) {
      for (const b of collisionWorld.boxes) {
        const hw = b.size[0] * 0.5;
        const hd = b.size[1] * 0.5;
        const corners: Array<[number, number]> = [
          worldToCanvas(b.center[0] - hw, b.center[1] - hd, viewState, mapW, mapH),
          worldToCanvas(b.center[0] + hw, b.center[1] - hd, viewState, mapW, mapH),
          worldToCanvas(b.center[0] + hw, b.center[1] + hd, viewState, mapW, mapH),
          worldToCanvas(b.center[0] - hw, b.center[1] + hd, viewState, mapW, mapH),
        ];
        ctx.save();
        ctx.fillStyle =
          b.kind === "nofly"
            ? "rgba(244, 63, 94, 0.28)"
            : b.kind === "building"
              ? "rgba(251, 146, 60, 0.26)"
              : "rgba(250, 204, 21, 0.24)";
        ctx.strokeStyle =
          b.kind === "nofly"
            ? "rgba(244, 63, 94, 0.9)"
            : b.kind === "building"
              ? "rgba(251, 146, 60, 0.9)"
              : "rgba(250, 204, 21, 0.85)";
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(corners[0][0], corners[0][1]);
        for (let i = 1; i < 4; i++) ctx.lineTo(corners[i][0], corners[i][1]);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        if (layout === "expanded") {
          const [lx, ly] = worldToCanvas(b.center[0], b.center[1], viewState, mapW, mapH);
          ctx.fillStyle = "#f8fafc";
          ctx.font = "600 9px monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(b.label, lx, ly);
        }
        ctx.restore();
      }
    }

    // 5. Racing spline & gates
    if (racingSpline && racingSpline.length >= 2) {
      ctx.save();
      ctx.strokeStyle = "rgba(250, 204, 21, 0.85)";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let i = 0; i < racingSpline.length; i += 2) {
        const [x, y] = worldToCanvas(racingSpline[i].pos[0], racingSpline[i].pos[1], viewState, mapW, mapH);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }
    if (course && courseProgress && !courseProgress.completed) {
      for (const idx of [courseProgress.activeIdx + 1, courseProgress.activeIdx]) {
        const g = course.gates[idx];
        if (!g) continue;
        const [gx, gy] = worldToCanvas(g.pos[0], g.pos[1], viewState, mapW, mapH);
        ctx.beginPath();
        ctx.arc(gx, gy, idx === courseProgress.activeIdx ? 4.5 : 3.2, 0, Math.PI * 2);
        ctx.fillStyle = idx === courseProgress.activeIdx ? "#facc15" : "#38bdf8";
        ctx.fill();
        ctx.strokeStyle = "#09090b";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    // 6. Pinned notes
    if (notes && notes.length > 0) {
      ctx.fillStyle = "#e2e8f0";
      for (const n of notes) {
        const [nx, ny] = worldToCanvas(n.pos[0], n.pos[1], viewState, mapW, mapH);
        ctx.beginPath();
        ctx.arc(nx, ny, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 7. Live breadcrumb trail
    if (breadcrumbs.length >= 2) {
      ctx.save();
      ctx.strokeStyle = "rgba(34, 211, 238, 0.72)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      breadcrumbs.forEach((p, idx) => {
        const [x, y] = worldToCanvas(p[0], p[1], viewState, mapW, mapH);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }

    // 8. M4.1 Crash & touch × pins
    for (const ev of crashEvents) {
      const [cx, cy] = worldToCanvas(ev.pointEnu[0], ev.pointEnu[1], viewState, mapW, mapH);
      const sz = ev.severity === "crash" ? 4.0 : 3.0;
      ctx.save();
      ctx.strokeStyle = ev.severity === "crash" ? "#fb7185" : "#fbbf24";
      ctx.lineWidth = ev.severity === "crash" ? 2.0 : 1.5;
      ctx.beginPath();
      ctx.moveTo(cx - sz, cy - sz);
      ctx.lineTo(cx + sz, cy + sz);
      ctx.moveTo(cx + sz, cy - sz);
      ctx.lineTo(cx - sz, cy + sz);
      ctx.stroke();
      ctx.restore();
    }

    // 9. Drone FOV cone + directional chevron
    const [dx, dy] = worldToCanvas(dronePos[0], dronePos[1], viewState, mapW, mapH);
    const drawAngle = viewState.orientation === "heading-up" ? 0 : droneYaw;
    ctx.save();
    ctx.translate(dx, dy);
    ctx.rotate(drawAngle);
    ctx.fillStyle = "rgba(34, 211, 238, 0.16)";
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.arc(0, 0, layout === "expanded" ? 26 : 18, -Math.PI * 0.5 - 0.55, -Math.PI * 0.5 + 0.55);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#22d3ee";
    ctx.strokeStyle = "#083344";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(0, -6.5);
    ctx.lineTo(4.6, 4.6);
    ctx.lineTo(0, 2.2);
    ctx.lineTo(-4.6, 4.6);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // 10. North badge in top-right corner of map
    ctx.save();
    const nx = mapW - 14;
    const ny = 14;
    ctx.fillStyle = "rgba(9, 13, 20, 0.85)";
    ctx.beginPath();
    ctx.arc(nx, ny, 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.18)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.translate(nx, ny);
    if (viewState.orientation === "heading-up") {
      ctx.rotate(-viewState.yawRad);
    }
    ctx.fillStyle = "#f2c230";
    ctx.font = "bold 9px monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("N", 0, 0.5);
    ctx.restore();
  }, [
    layout,
    mapW,
    mapH,
    viewState,
    rasterCanvas,
    hasFloorPlan,
    floorImgLoaded,
    floorPlanMeta,
    underlay,
    trajectory,
    collisionWorld,
    course,
    courseProgress,
    racingSpline,
    notes,
    breadcrumbs,
    crashEvents,
    dronePos,
    droneYaw,
  ]);

  const handleFit = () => {
    setFollowDrone(false);
    setCustomCenter(null);
    setZoomMul(1.0);
  };

  const handleFollow = () => {
    setFollowDrone((v) => {
      if (!v) setCustomCenter([dronePos[0], dronePos[1]]);
      return !v;
    });
  };

  const handlePointerDown = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    dragRef.current = {
      active: true,
      moved: false,
      startX: ev.clientX,
      startY: ev.clientY,
      lastX: ev.clientX,
      lastY: ev.clientY,
    };
  };

  const handlePointerMove = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragRef.current.active || layout !== "expanded") return;
    const dx = ev.clientX - dragRef.current.lastX;
    const dy = ev.clientY - dragRef.current.lastY;
    dragRef.current.lastX = ev.clientX;
    dragRef.current.lastY = ev.clientY;
    if (Math.hypot(ev.clientX - dragRef.current.startX, ev.clientY - dragRef.current.startY) > 4) {
      dragRef.current.moved = true;
      setFollowDrone(false);
      const base = customCenter ?? (followDrone ? [dronePos[0], dronePos[1]] : sceneBounds.centerXY);
      const worldPrev = canvasToWorld(mapW * 0.5, mapH * 0.5, { ...viewState, centerXY: base }, mapW, mapH);
      const worldNext = canvasToWorld(mapW * 0.5 - dx, mapH * 0.5 - dy, { ...viewState, centerXY: base }, mapW, mapH);
      setCustomCenter([base[0] + (worldNext[0] - worldPrev[0]), base[1] + (worldNext[1] - worldPrev[1])]);
    }
  };

  const handlePointerUp = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    const wasMoved = dragRef.current.moved;
    dragRef.current.active = false;
    if (wasMoved || !onTeleport || viewerMode === "playback") return;
    if (!Number.isFinite(ev.clientX) || !Number.isFinite(ev.clientY)) return;
    const rect = ev.currentTarget.getBoundingClientRect();
    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    const worldXY = canvasToWorld(px, py, viewState, mapW, mapH);
    if (!Number.isFinite(worldXY[0]) || !Number.isFinite(worldXY[1])) return;
    const target = resolveTeleportTarget(worldXY, dronePos[2], sceneBounds, collisionWorld);
    onTeleport(target);
  };

  const handleWheel = (ev: React.WheelEvent<HTMLCanvasElement>) => {
    if (layout !== "expanded") return;
    ev.preventDefault();
    setZoomMul((z) => Math.min(8, Math.max(0.5, z * (ev.deltaY > 0 ? 0.88 : 1.14))));
  };

  const posClass = viewerMode === "simulator" ? "left-4 top-[7.5rem]" : "left-4 top-[4.25rem]";

  if (layout === "collapsed") {
    return (
      <button
        type="button"
        onClick={() => setLayout("compact")}
        className={`pointer-events-auto fixed z-20 flex items-center gap-1.5 rounded-lg border border-cyan-400/40 bg-zinc-950/85 px-2.5 py-1.5 font-mono text-[10px] font-bold tracking-wider text-cyan-200 shadow-lg backdrop-blur-md hover:bg-zinc-900 ${posClass}`}
        aria-label="Open minimap"
      >
        <Scan className="h-3.5 w-3.5" />
        <span>MINIMAP</span>
      </button>
    );
  }

  return (
    <section
      aria-label="Whole-scene minimap"
      className={`pointer-events-auto fixed z-20 flex flex-col overflow-hidden rounded-xl border border-white/15 bg-[#0e1016]/90 shadow-2xl backdrop-blur-md ${posClass}`}
    >
      {/* Header toolbar */}
      <div className="flex items-center justify-between gap-2 border-b border-white/10 px-2 py-1 font-mono text-[10px] text-zinc-300">
        <div className="flex items-center gap-1.5">
          <span className="font-bold tracking-wider text-cyan-300">MAP</span>
          <button
            type="button"
            onClick={() => setOrientation((o) => (o === "north-up" ? "heading-up" : "north-up"))}
            className="flex items-center gap-1 rounded border border-white/10 bg-white/5 px-1.5 py-0.5 text-[9px] hover:bg-white/10"
            title="Toggle North-Up / Heading-Up"
            aria-label="Toggle map orientation"
          >
            <Compass className="h-2.5 w-2.5 text-[#f2c230]" />
            <span>{orientation === "north-up" ? "N-UP" : "HDG"}</span>
          </button>
          {hasFloorPlan && (
            <button
              type="button"
              onClick={() =>
                setUnderlay((u) => UNDERLAY_CYCLE[(UNDERLAY_CYCLE.indexOf(u) + 1) % UNDERLAY_CYCLE.length])
              }
              className="flex items-center gap-1 rounded border border-white/10 bg-white/5 px-1.5 py-0.5 text-[9px] hover:bg-white/10"
              title="Cycle map underlay layer"
              aria-label="Cycle underlay"
            >
              <Layers className="h-2.5 w-2.5 text-cyan-300" />
              <span>{UNDERLAY_LABEL[underlay]}</span>
            </button>
          )}
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={handleFit}
            className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 text-[9px] hover:bg-white/10"
            title="Fit whole scene"
            aria-label="Fit scene"
          >
            Fit
          </button>
          <button
            type="button"
            onClick={handleFollow}
            className={`rounded border p-0.5 hover:bg-white/10 ${
              followDrone ? "border-cyan-400/60 bg-cyan-500/20 text-cyan-200" : "border-white/10 bg-white/5 text-zinc-400"
            }`}
            title="Follow drone"
            aria-label="Follow drone"
          >
            <LocateFixed className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => setLayout((l) => (l === "expanded" ? "compact" : "expanded"))}
            className="rounded border border-white/10 bg-white/5 p-0.5 text-zinc-300 hover:bg-white/10"
            title={layout === "expanded" ? "Compact minimap" : "Expand minimap"}
            aria-label={layout === "expanded" ? "Shrink minimap" : "Expand minimap"}
          >
            {layout === "expanded" ? <Minimize2 className="h-3 w-3" /> : <Maximize2 className="h-3 w-3" />}
          </button>
          <button
            type="button"
            onClick={() => setLayout("collapsed")}
            className="rounded border border-white/10 bg-white/5 px-1 py-0.5 text-[9px] text-zinc-400 hover:bg-white/10 hover:text-white"
            title="Collapse minimap"
            aria-label="Collapse minimap"
          >
            –
          </button>
        </div>
      </div>

      {/* Map canvas + vertical elevation tape */}
      <div className="relative flex">
        <div className="relative" style={{ width: `${mapW}px`, height: `${mapH}px` }}>
          <canvas
            ref={canvasRef}
            width={mapW}
            height={mapH}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={() => {
              dragRef.current.active = false;
            }}
            onWheel={handleWheel}
            className={`block h-full w-full ${
              onTeleport && viewerMode !== "playback" ? "cursor-crosshair" : layout === "expanded" ? "cursor-grab" : "cursor-default"
            }`}
          />
          {/* Scale bar */}
          <div className="pointer-events-none absolute bottom-1.5 left-1.5 flex items-center gap-1 rounded bg-black/65 px-1.5 py-0.5 font-mono text-[8px] text-zinc-200">
            <span className="inline-block h-[2px] bg-[#f2c230]" style={{ width: `${Math.max(10, scaleBarPx)}px` }} />
            <span>{scaleBarM} m</span>
          </div>
          {onTeleport && viewerMode !== "playback" && layout === "expanded" && (
            <div className="pointer-events-none absolute bottom-1.5 right-1.5 rounded bg-black/65 px-1.5 py-0.5 font-mono text-[8px] text-cyan-200">
              Click to fly here
            </div>
          )}
        </div>
        <ElevationTape droneZ={dronePos[2]} bounds={sceneBounds} heightPx={mapH} />
      </div>
    </section>
  );
}
