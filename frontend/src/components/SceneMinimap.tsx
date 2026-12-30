import { useEffect, useMemo, useRef, useState } from "react";
import { Compass, Layers, LocateFixed, Maximize2, Minimize2, Scan } from "lucide-react";
import type { CourseFile, FloorPlanMeta, SceneNote, TacticalMapFile, ViewerMode } from "../api/types";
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
import {
  drawCompassOverlay,
  drawTacticalFloorLayers,
  recolorRasterTactical,
  selectActiveFloor,
  TACTICAL_PALETTE,
} from "../viewer/tacticalMinimap";
import type { RacingSplinePoint } from "../viewer/racingLine";
import type { SceneBounds } from "../viewer/sceneBounds";
import type { TrajectoryController } from "../viewer/trajectory";

export interface SceneMinimapProps {
  sceneBounds: SceneBounds;
  collisionWorld: CollisionWorld | null;
  trajectory: TrajectoryController | null;
  tacticalMap?: TacticalMapFile | null;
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
  voxels: "Map",
  floor_plan: "Photo",
};

const COMPACT_RADAR_PX = 176;
const COMPACT_ROOM_DIAMETER_M = 12;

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
        : "text-[#d8e8e4]";

  return (
    <div
      className="flex w-11 shrink-0 flex-col items-center justify-between border-l border-white/10 bg-[#1b2220]/95 px-1 py-1.5 font-mono text-[8px]"
      title={`AGL ${status.aglM.toFixed(1)} m` + (status.ceilingClearanceM !== null ? ` · Ceiling ${status.ceilingClearanceM.toFixed(1)} m` : "")}
    >
      <span className="text-[#a8beb6]">{bounds.ceilingZ !== null ? `${bounds.ceilingZ.toFixed(0)}m` : `${status.topZ.toFixed(0)}m`}</span>
      <div className="relative my-1 w-2 flex-1 overflow-hidden rounded-full bg-white/10" style={{ minHeight: Math.max(40, heightPx - 56) }}>
        {bounds.ceilingZ !== null && (
          <div className="absolute inset-x-0 top-0 h-[2px] bg-[#f4f7f6]/70" />
        )}
        <div
          className={`absolute inset-x-0 h-1.5 -translate-y-1/2 rounded-full transition-all ${barColor}`}
          style={{ bottom: `${Math.round(status.frac * 100)}%` }}
        />
      </div>
      <span className={`font-bold ${textColor}`}>{status.aglM.toFixed(1)}</span>
    </div>
  );
}

export function SceneMinimap({
  sceneBounds,
  collisionWorld,
  trajectory,
  tacticalMap = null,
  floorPlanUrl = null,
  floorPlanMeta = null,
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
  const [orientation, setOrientation] = useState<MinimapOrientation>("heading-up");
  const [underlay, setUnderlay] = useState<MinimapUnderlay>("both");
  const [customCenter, setCustomCenter] = useState<[number, number] | null>(null);
  const [zoomMul, setZoomMul] = useState(1.0);
  const [followDrone, setFollowDrone] = useState(false);
  const [manualFloorIdx, setManualFloorIdx] = useState<number | null>(null);
  const prevFloorRef = useRef<number>(0);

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

  const isCompact = layout === "compact";
  const mapW = layout === "expanded" ? 480 : COMPACT_RADAR_PX;
  const mapH = layout === "expanded" ? 364 : COMPACT_RADAR_PX;
  const hasFloorPlan = Boolean(floorPlanUrl && floorPlanMeta);
  const floors = tacticalMap?.floors ?? [];
  const activeFloorIdx = useMemo(() => {
    const idx = selectActiveFloor(floors, dronePos[2], prevFloorRef.current, manualFloorIdx, 0.35);
    prevFloorRef.current = idx;
    return idx;
  }, [floors, dronePos, manualFloorIdx]);
  const activeFloor = activeFloorIdx >= 0 ? floors[activeFloorIdx] : null;

  // Precompute fallback 2.5D raster recolored in the exact M4.9 teal/charcoal/white palette
  const rasterCanvas = useMemo(() => {
    if (!collisionWorld || collisionWorld.solidVoxelsCount === 0) return null;
    if (typeof document === "undefined") return null;
    const raster = buildMinimapRaster(collisionWorld, sceneBounds, 256);
    const recolored = recolorRasterTactical(raster);
    const off = document.createElement("canvas");
    off.width = raster.width;
    off.height = raster.height;
    const octx = off.getContext?.("2d");
    if (!octx || typeof ImageData === "undefined") return null;
    octx.putImageData(new ImageData(new Uint8ClampedArray(recolored), raster.width, raster.height), 0, 0);
    return { canvas: off, raster };
  }, [collisionWorld, sceneBounds]);

  // Load optional floor_plan.png photo underlay once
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

  const effectiveBounds = useMemo(() => {
    if (!tacticalMap) return sceneBounds;
    const b = tacticalMap.bounds;
    return {
      ...sceneBounds,
      minX: b.min_x,
      maxX: b.max_x,
      minY: b.min_y,
      maxY: b.max_y,
      centerXY: [(b.min_x + b.max_x) * 0.5, (b.min_y + b.max_y) * 0.5] as [number, number],
      sizeXY: [Math.max(1, b.max_x - b.min_x), Math.max(1, b.max_y - b.min_y)] as [number, number],
    };
  }, [tacticalMap, sceneBounds]);

  const fitPxPerM = useMemo(
    () => computeFitPxPerM(effectiveBounds, mapW, mapH, 16),
    [effectiveBounds, mapW, mapH]
  );

  // Compact radar ALWAYS locks drone at exact center zoomed to the current room (~12 m diameter)
  const viewState: MinimapViewState = useMemo(() => {
    if (isCompact) {
      return {
        centerXY: [dronePos[0], dronePos[1]],
        pxPerM: (COMPACT_RADAR_PX / COMPACT_ROOM_DIAMETER_M) * (zoomMul === 1.0 ? 1.0 : zoomMul),
        orientation,
        yawRad: droneYaw,
      };
    }
    const centerXY: [number, number] = followDrone
      ? [dronePos[0], dronePos[1]]
      : customCenter ?? effectiveBounds.centerXY;
    return {
      centerXY,
      pxPerM: fitPxPerM * zoomMul,
      orientation,
      yawRad: droneYaw,
    };
  }, [isCompact, followDrone, dronePos, customCenter, effectiveBounds.centerXY, fitPxPerM, zoomMul, orientation, droneYaw]);

  const scaleBarM = chooseScaleBarMeters(viewState.pxPerM, isCompact ? 46 : 72);
  const scaleBarPx = Math.round(scaleBarM * viewState.pxPerM);

  // Draw tactical radar / blueprint on pure Canvas2D (zero extra WebGL contexts!)
  useEffect(() => {
    if (layout === "collapsed") return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext?.("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, mapW, mapH);
    ctx.save();
    if (isCompact) {
      ctx.beginPath();
      ctx.arc(mapW * 0.5, mapH * 0.5, mapW * 0.5 - 2, 0, Math.PI * 2);
      ctx.clip();
    }

    // Precision faded sage exterior backdrop (#5b7065)
    ctx.fillStyle = TACTICAL_PALETTE.exterior;
    ctx.fillRect(0, 0, mapW, mapH);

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

    // 1. Optional photo floor_plan.png underlay (desaturated subtle hint under vector map)
    const showPlan =
      hasFloorPlan &&
      floorImgLoaded &&
      floorImgRef.current &&
      (underlay === "floor_plan" || (underlay === "both" && !activeFloor));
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
        underlay === "floor_plan" ? 0.92 : 0.45
      );
    }

    // 2. Primary M4.9 Vectorized Tactical Floor Map (teal / charcoal / white + doors + circles + cars)
    if (activeFloor && underlay !== "floor_plan") {
      drawTacticalFloorLayers(ctx, activeFloor, viewState, mapW, mapH, isCompact);
    } else if (rasterCanvas && underlay !== "floor_plan") {
      // Graceful fallback using recolored legacy voxel raster in exact teal/charcoal/white palette
      const { canvas: off, raster } = rasterCanvas;
      drawWorldRectImage(off, 0, 0, raster.width, raster.height, raster.minX, raster.maxY, raster.maxX, raster.minY, 0.96);
    }

    // 3. Recorded trajectory centerline (subtle gold dashed line)
    if (trajectory) {
      const pts = trajectory.getRoutePoints();
      if (pts.length >= 2) {
        ctx.save();
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.strokeStyle = "rgba(242, 194, 48, 0.42)";
        ctx.lineWidth = isCompact ? 1.2 : 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        pts.forEach((p, idx) => {
          const [x, y] = worldToCanvas(p[0], p[1], viewState, mapW, mapH);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.restore();
      }
    }

    // 4. Optional racing spline
    if (racingSpline && racingSpline.length >= 2) {
      ctx.save();
      ctx.strokeStyle = "rgba(242, 194, 48, 0.78)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      racingSpline.forEach((pt, idx) => {
        const [x, y] = worldToCanvas(pt.pos[0], pt.pos[1], viewState, mapW, mapH);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }

    // 5. Course gates
    if (course && course.gates.length > 0) {
      const activeIdx = courseProgress?.activeIdx ?? 0;
      course.gates.forEach((g, idx) => {
        const [gx, gy] = worldToCanvas(g.pos[0], g.pos[1], viewState, mapW, mapH);
        ctx.fillStyle = idx < activeIdx ? "#34d399" : idx === activeIdx ? "#f2c230" : "rgba(244, 247, 246, 0.55)";
        ctx.beginPath();
        ctx.arc(gx, gy, idx === activeIdx ? 4.2 : 2.8, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // 6. Breadcrumb flight trail
    if (breadcrumbs.length >= 2) {
      ctx.save();
      ctx.strokeStyle = "rgba(244, 247, 246, 0.5)";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      breadcrumbs.forEach((p, idx) => {
        const [x, y] = worldToCanvas(p[0], p[1], viewState, mapW, mapH);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }

    // 7. Notes pins
    if (notes && notes.length > 0) {
      for (const n of notes) {
        const [nx, ny] = worldToCanvas(n.pos[0], n.pos[1], viewState, mapW, mapH);
        ctx.fillStyle = "#f4f7f6";
        ctx.beginPath();
        ctx.arc(nx, ny, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 8. M4.1 Crash & contact pins
    if (crashEvents.length > 0) {
      for (const ev of crashEvents.slice(-24)) {
        const [cx, cy] = worldToCanvas(ev.pointEnu[0], ev.pointEnu[1], viewState, mapW, mapH);
        ctx.fillStyle = ev.severity === "crash" ? "#fb7185" : "#fbbf24";
        ctx.strokeStyle = "#1f2523";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(cx, cy, ev.severity === "crash" ? 3.5 : 2.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    // 9. Drone chevron + FOV cone (exact center in compact circular radar!)
    const [dx, dy] = worldToCanvas(dronePos[0], dronePos[1], viewState, mapW, mapH);
    const drawAngle = viewState.orientation === "heading-up" ? 0 : droneYaw;
    ctx.save();
    ctx.translate(dx, dy);
    ctx.rotate(drawAngle);
    ctx.fillStyle = TACTICAL_PALETTE.droneFov;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.arc(0, 0, isCompact ? 34 : 28, -Math.PI * 0.5 - 0.55, -Math.PI * 0.5 + 0.55);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = TACTICAL_PALETTE.drone;
    ctx.strokeStyle = "#1f2523";
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(0, -7);
    ctx.lineTo(5, 5);
    ctx.lineTo(0, 2.4);
    ctx.lineTo(-5, 5);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // 10. Compass overlay (rotating circular bezel in compact, corner badge in expanded)
    if (isCompact) {
      drawCompassOverlay(ctx, mapW, viewState.orientation, viewState.yawRad);
    } else {
      ctx.save();
      const nx = mapW - 16;
      const ny = 16;
      ctx.fillStyle = "rgba(31, 37, 35, 0.88)";
      ctx.beginPath();
      ctx.arc(nx, ny, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "rgba(244, 247, 246, 0.35)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.translate(nx, ny);
      if (viewState.orientation === "heading-up") {
        ctx.rotate(-viewState.yawRad);
      }
      ctx.fillStyle = TACTICAL_PALETTE.drone;
      ctx.font = "bold 9px monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("N", 0, 0.5);
      ctx.restore();
    }

    ctx.restore();
  }, [
    layout,
    isCompact,
    mapW,
    mapH,
    viewState,
    activeFloor,
    rasterCanvas,
    hasFloorPlan,
    floorImgLoaded,
    floorPlanMeta,
    underlay,
    trajectory,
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
      const base = customCenter ?? (followDrone ? [dronePos[0], dronePos[1]] : effectiveBounds.centerXY);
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
    ev.preventDefault();
    setZoomMul((z) => Math.min(6, Math.max(0.5, z * (ev.deltaY > 0 ? 0.88 : 1.14))));
  };

  const posClass = viewerMode === "simulator" ? "left-4 top-[7.5rem]" : "left-4 top-[4.25rem]";

  if (layout === "collapsed") {
    return (
      <button
        type="button"
        onClick={() => setLayout("compact")}
        className={`pointer-events-auto fixed z-20 flex items-center gap-1.5 rounded-full border border-[#f4f7f6]/35 bg-[#1f2523]/90 px-3 py-1.5 font-mono text-[10px] font-bold tracking-wider text-[#f4f7f6] shadow-lg backdrop-blur-md hover:bg-[#2c3330] ${posClass}`}
        aria-label="Open minimap"
      >
        <Scan className="h-3.5 w-3.5 text-[#f2c230]" />
        <span>RADAR</span>
      </button>
    );
  }

  // Compact Mode: Circular Compass Radar (drone pinned in center, zoomed to current room)
  if (isCompact) {
    return (
      <section
        aria-label="Whole-scene minimap"
        className={`pointer-events-auto fixed z-20 flex flex-col items-center gap-1.5 ${posClass}`}
      >
        <div
          className="relative overflow-hidden rounded-full border border-[#f4f7f6]/35 bg-[#5b7065] shadow-2xl ring-2 ring-[#1f2523]/80"
          style={{ width: `${COMPACT_RADAR_PX}px`, height: `${COMPACT_RADAR_PX}px` }}
        >
          <canvas
            ref={canvasRef}
            width={COMPACT_RADAR_PX}
            height={COMPACT_RADAR_PX}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={() => {
              dragRef.current.active = false;
            }}
            onWheel={handleWheel}
            className={`block h-full w-full ${onTeleport && viewerMode !== "playback" ? "cursor-crosshair" : "cursor-default"}`}
          />
          <div className="pointer-events-none absolute bottom-3 left-1/2 flex -translate-x-1/2 items-center gap-1 rounded-full bg-[#1f2523]/80 px-2 py-0.5 font-mono text-[8px] text-[#f4f7f6]">
            <span className="inline-block h-[2px] bg-[#f2c230]" style={{ width: `${Math.max(10, scaleBarPx)}px` }} />
            <span>{scaleBarM} m</span>
          </div>
        </div>

        {/* Minimal bezel pills under the circular compass */}
        <div className="flex items-center gap-1 rounded-full border border-[#f4f7f6]/20 bg-[#1f2523]/90 px-2 py-0.5 font-mono text-[9px] text-[#f4f7f6] shadow-lg backdrop-blur-md">
          <button
            type="button"
            onClick={() => setOrientation((o) => (o === "north-up" ? "heading-up" : "north-up"))}
            className="flex items-center gap-1 rounded-full px-1.5 py-0.5 hover:bg-white/10"
            title="Toggle Heading-Up / North-Up"
            aria-label="Toggle map orientation"
          >
            <Compass className="h-2.5 w-2.5 text-[#f2c230]" />
            <span>{orientation === "north-up" ? "N-UP" : "HDG"}</span>
          </button>
          {floors.length > 1 && (
            <button
              type="button"
              onClick={() =>
                setManualFloorIdx((prev) =>
                  prev === null ? 0 : prev + 1 < floors.length ? prev + 1 : null
                )
              }
              className={`rounded-full px-1.5 py-0.5 hover:bg-white/10 ${
                manualFloorIdx !== null ? "text-[#f2c230]" : "text-[#d8e8e4]"
              }`}
              title="Switch floor level (Auto tracks drone altitude)"
              aria-label="Switch floor level"
            >
              {manualFloorIdx === null ? `AUTO·${activeFloor?.label ?? "F1"}` : activeFloor?.label ?? "F1"}
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              setZoomMul(1.0);
              setLayout("expanded");
            }}
            className="rounded-full p-0.5 hover:bg-white/10"
            title="Expand full-scene tactical blueprint"
            aria-label="Expand minimap"
          >
            <Maximize2 className="h-2.5 w-2.5" />
          </button>
          <button
            type="button"
            onClick={() => setLayout("collapsed")}
            className="rounded-full px-1 py-0.5 text-[#a8beb6] hover:bg-white/10 hover:text-white"
            title="Collapse radar"
            aria-label="Collapse minimap"
          >
            –
          </button>
        </div>
      </section>
    );
  }

  // Expanded Mode: Full-Scene Tactical Blueprint (teal / charcoal / white)
  return (
    <section
      aria-label="Whole-scene minimap"
      className={`pointer-events-auto fixed z-20 flex flex-col overflow-hidden rounded-xl border border-[#f4f7f6]/25 bg-[#1b2220]/95 shadow-2xl backdrop-blur-md ${posClass}`}
    >
      {/* Header toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 px-2.5 py-1.5 font-mono text-[10px] text-[#f4f7f6]">
        <div className="flex items-center gap-1.5">
          <span className="font-bold tracking-wider text-[#d8e8e4]">TACTICAL MAP</span>
          <button
            type="button"
            onClick={() => setOrientation((o) => (o === "north-up" ? "heading-up" : "north-up"))}
            className="flex items-center gap-1 rounded border border-white/15 bg-white/5 px-1.5 py-0.5 text-[9px] hover:bg-white/10"
            title="Toggle North-Up / Heading-Up"
            aria-label="Toggle map orientation"
          >
            <Compass className="h-2.5 w-2.5 text-[#f2c230]" />
            <span>{orientation === "north-up" ? "N-UP" : "HDG"}</span>
          </button>
          {floors.length > 1 && (
            <div className="flex items-center gap-0.5 rounded border border-white/15 bg-black/30 p-0.5" role="group" aria-label="Floor selector">
              <button
                type="button"
                onClick={() => setManualFloorIdx(null)}
                className={`rounded px-1.5 py-0.5 text-[9px] ${manualFloorIdx === null ? "bg-[#3b6973] font-bold text-[#f4f7f6]" : "text-[#a8beb6] hover:text-white"}`}
              >
                Auto
              </button>
              {floors.map((f, i) => (
                <button
                  key={f.label}
                  type="button"
                  onClick={() => setManualFloorIdx(i)}
                  className={`rounded px-1.5 py-0.5 text-[9px] ${
                    manualFloorIdx === i || (manualFloorIdx === null && activeFloorIdx === i)
                      ? "bg-[#f2c230] font-bold text-[#1f2523]"
                      : "text-[#a8beb6] hover:text-white"
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>
          )}
          {hasFloorPlan && (
            <button
              type="button"
              onClick={() =>
                setUnderlay((u) => UNDERLAY_CYCLE[(UNDERLAY_CYCLE.indexOf(u) + 1) % UNDERLAY_CYCLE.length])
              }
              className="flex items-center gap-1 rounded border border-white/15 bg-white/5 px-1.5 py-0.5 text-[9px] hover:bg-white/10"
              title="Cycle map underlay layer"
              aria-label="Cycle underlay"
            >
              <Layers className="h-2.5 w-2.5 text-[#d8e8e4]" />
              <span>{UNDERLAY_LABEL[underlay]}</span>
            </button>
          )}
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={handleFit}
            className="rounded border border-white/15 bg-white/5 px-1.5 py-0.5 text-[9px] hover:bg-white/10"
            title="Fit whole scene"
            aria-label="Fit scene"
          >
            Fit
          </button>
          <button
            type="button"
            onClick={handleFollow}
            className={`rounded border p-0.5 hover:bg-white/10 ${
              followDrone ? "border-[#f2c230]/70 bg-[#f2c230]/20 text-[#f2c230]" : "border-white/15 bg-white/5 text-[#a8beb6]"
            }`}
            title="Follow drone"
            aria-label="Follow drone"
          >
            <LocateFixed className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => {
              setZoomMul(1.0);
              setLayout("compact");
            }}
            className="rounded border border-white/15 bg-white/5 p-0.5 hover:bg-white/10"
            title="Compact circular radar"
            aria-label="Shrink minimap"
          >
            <Minimize2 className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => setLayout("collapsed")}
            className="rounded border border-white/15 bg-white/5 px-1 py-0.5 text-[9px] text-[#a8beb6] hover:bg-white/10 hover:text-white"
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
              onTeleport && viewerMode !== "playback" ? "cursor-crosshair" : "cursor-grab"
            }`}
          />
          {/* Scale bar */}
          <div className="pointer-events-none absolute bottom-1.5 left-1.5 flex items-center gap-1 rounded bg-[#1f2523]/80 px-1.5 py-0.5 font-mono text-[8px] text-[#f4f7f6]">
            <span className="inline-block h-[2px] bg-[#f2c230]" style={{ width: `${Math.max(10, scaleBarPx)}px` }} />
            <span>{scaleBarM} m</span>
          </div>
          {onTeleport && viewerMode !== "playback" && (
            <div className="pointer-events-none absolute bottom-1.5 right-1.5 rounded bg-[#1f2523]/80 px-1.5 py-0.5 font-mono text-[8px] text-[#d8e8e4]">
              Click to fly here
            </div>
          )}
        </div>
        <ElevationTape droneZ={dronePos[2]} bounds={sceneBounds} heightPx={mapH} />
      </div>

      {/* Compact tactical legend */}
      <div className="flex items-center gap-3 border-t border-white/10 px-2.5 py-1 font-mono text-[9px] text-[#d8e8e4]">
        <span className="flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-sm border border-[#f4f7f6] bg-[#3b6973]" />
          Indoor
        </span>
        <span className="flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-sm border border-[#f4f7f6]/60 bg-[#2c3330]" />
          Outdoor
        </span>
        <span className="flex items-center gap-1">
          <span className="h-0.5 w-3 bg-[#f4f7f6]" />
          Wall
        </span>
        <span className="flex items-center gap-1">
          <span className="h-0.5 w-3 border-t border-dashed border-[#d8e8e4]" />
          Door
        </span>
        <span className="flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full border border-[#f4f7f6] bg-[#456556]" />
          Tree/Pole
        </span>
        <span className="flex items-center gap-1">
          <span className="h-2 w-3 rounded-[2px] border border-[#f4f7f6] bg-[#37413d]" />
          Car
        </span>
      </div>
    </section>
  );
}
