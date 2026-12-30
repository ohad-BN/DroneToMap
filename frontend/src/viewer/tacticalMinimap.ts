/**
 * Precision Teal / Charcoal / White Tactical Minimap model & Canvas2D renderer (M4.9).
 *
 * Implements:
 *   - Exact teal/charcoal/white tactical blueprint palette
 *   - Multi-floor auto-selection with hysteresis deadband
 *   - Rotating circular compass ticks for Heading-Up radar mode
 *   - Vectorized rendering of exterior, playable outdoor, indoor teal rooms,
 *     crisp white wall outlines, dashed doorways, circular poles/trees, and minimal cars
 *   - Clean fallback recoloring of legacy voxel rasters when tactical_map.json is absent
 */

import type { TacticalFloorLayer } from "../api/types";
import { worldToCanvas, type MinimapOrientation, type MinimapRaster, type MinimapViewState } from "./minimapModel";

export const TACTICAL_PALETTE = {
  exterior: "#5b7065",
  outdoor: "#2c3330",
  indoor: "#3b6973",
  wallFill: "#1f2523",
  outline: "#f4f7f6",
  door: "#d8e8e4",
  poleFill: "#26302d",
  treeFill: "#456556",
  carFill: "#37413d",
  drone: "#f2c230",
  droneFov: "rgba(242, 194, 48, 0.16)",
  compassRing: "rgba(244, 247, 246, 0.40)",
  compassTick: "rgba(244, 247, 246, 0.48)",
} as const;

export interface CompassTick {
  angleRad: number;
  label: string | null;
  major: boolean;
}

/**
 * Select the active building floor matching ``droneZ`` with hysteresis deadband to prevent
 * flicker near stairwells. Returns ``manualFloorIdx`` directly if the user pinned a floor.
 */
export function selectActiveFloor(
  floors: TacticalFloorLayer[],
  droneZ: number,
  prevFloorIdx: number,
  manualFloorIdx: number | null,
  hysteresisM = 0.35
): number {
  if (floors.length === 0) return -1;
  if (manualFloorIdx !== null && manualFloorIdx >= 0 && manualFloorIdx < floors.length) {
    return manualFloorIdx;
  }
  if (floors.length === 1) return 0;

  if (prevFloorIdx >= 0 && prevFloorIdx < floors.length) {
    const cur = floors[prevFloorIdx];
    if (droneZ >= cur.floor_z - hysteresisM && droneZ <= cur.ceil_z + hysteresisM) {
      return prevFloorIdx;
    }
  }

  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < floors.length; i++) {
    const f = floors[i];
    if (droneZ >= f.floor_z - 0.15 && droneZ <= f.ceil_z + 0.15) {
      return i;
    }
    const mid = 0.5 * (f.floor_z + f.ceil_z);
    const d = Math.abs(droneZ - mid);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/** Generate compass ticks (N/E/S/W + 30 deg minor ticks) rotated cleanly for radar orientation. */
export function computeCompassTicks(
  orientation: MinimapOrientation,
  yawRad: number
): CompassTick[] {
  const rotOffset = orientation === "heading-up" ? -yawRad : 0;
  const labels: Record<number, string> = { 0: "N", 90: "E", 180: "S", 270: "W" };
  const ticks: CompassTick[] = [];
  for (let deg = 0; deg < 360; deg += 30) {
    const baseRad = (deg * Math.PI) / 180 - Math.PI * 0.5;
    ticks.push({
      angleRad: baseRad + rotOffset,
      label: labels[deg] ?? null,
      major: deg % 90 === 0,
    });
  }
  return ticks;
}

/** Recolor a legacy M4.2 voxel RGBA raster into the M4.9 teal / charcoal / white palette. */
export function recolorRasterTactical(raster: MinimapRaster): Uint8ClampedArray {
  const out = new Uint8ClampedArray(raster.rgba.length);
  const src = raster.rgba;
  for (let i = 0; i < src.length; i += 4) {
    const r = src[i];
    const g = src[i + 1];
    const b = src[i + 2];
    const a = src[i + 3];
    if (a < 20) {
      out[i] = 0;
      out[i + 1] = 0;
      out[i + 2] = 0;
      out[i + 3] = 0;
      continue;
    }
    // Bright cyan wall voxels -> crisp off-white wall outlines
    if (b > 170 && g > 150 && r < 100) {
      out[i] = 244;
      out[i + 1] = 247;
      out[i + 2] = 246;
      out[i + 3] = 235;
    } else if (r > 180 && g > 130 && b < 110) {
      // Furniture / mid-height clutter -> muted charcoal (de-emphasized)
      out[i] = 55;
      out[i + 1] = 68;
      out[i + 2] = 65;
      out[i + 3] = 175;
    } else if (r < 90 && g > 80 && b > 100) {
      // Overhead / ceiling coverage -> muted tactical teal
      out[i] = 59;
      out[i + 1] = 105;
      out[i + 2] = 115;
      out[i + 3] = 165;
    } else {
      // Floor / ground -> deep charcoal
      out[i] = 44;
      out[i + 1] = 51;
      out[i + 2] = 48;
      out[i + 3] = 215;
    }
  }
  return out;
}

function tracePoly(
  ctx: CanvasRenderingContext2D,
  poly: Array<[number, number]>,
  viewState: MinimapViewState,
  mapW: number,
  mapH: number
): void {
  if (poly.length < 3) return;
  const [x0, y0] = worldToCanvas(poly[0][0], poly[0][1], viewState, mapW, mapH);
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  for (let i = 1; i < poly.length; i++) {
    const [x, y] = worldToCanvas(poly[i][0], poly[i][1], viewState, mapW, mapH);
    ctx.lineTo(x, y);
  }
  ctx.closePath();
}

/** Draw all vectorized tactical blueprint layers onto a Canvas2D context. */
export function drawTacticalFloorLayers(
  ctx: CanvasRenderingContext2D,
  floor: TacticalFloorLayer,
  viewState: MinimapViewState,
  mapW: number,
  mapH: number,
  compact: boolean
): void {
  const wallStrokeW = compact ? 2.1 : 1.9;

  // 1. Playable outdoor ground (deep charcoal)
  ctx.save();
  ctx.fillStyle = TACTICAL_PALETTE.outdoor;
  ctx.strokeStyle = "rgba(244, 247, 246, 0.55)";
  ctx.lineWidth = 1.1;
  for (const poly of floor.seen_polys) {
    tracePoly(ctx, poly, viewState, mapW, mapH);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();

  // 2. Indoor rooms (muted tactical teal)
  ctx.save();
  ctx.fillStyle = TACTICAL_PALETTE.indoor;
  ctx.strokeStyle = "rgba(244, 247, 246, 0.35)";
  ctx.lineWidth = 1.0;
  for (const poly of floor.indoor_polys) {
    tracePoly(ctx, poly, viewState, mapW, mapH);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();

  // 3. Solid walls + crisp white vector outlines
  ctx.save();
  ctx.fillStyle = TACTICAL_PALETTE.wallFill;
  ctx.strokeStyle = TACTICAL_PALETTE.outline;
  ctx.lineWidth = wallStrokeW;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  for (const poly of floor.wall_polys) {
    tracePoly(ctx, poly, viewState, mapW, mapH);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();

  // 4. Doorways / wall openings (dashed crisp ticks)
  if (floor.doors.length > 0) {
    ctx.save();
    ctx.strokeStyle = TACTICAL_PALETTE.door;
    ctx.lineWidth = compact ? 2.0 : 1.8;
    ctx.setLineDash([3, 2]);
    for (const d of floor.doors) {
      const hw = d.width_m * 0.5;
      const ca = Math.cos(d.angle_rad);
      const sa = Math.sin(d.angle_rad);
      const [x1, y1] = worldToCanvas(d.x - ca * hw, d.y - sa * hw, viewState, mapW, mapH);
      const [x2, y2] = worldToCanvas(d.x + ca * hw, d.y + sa * hw, viewState, mapW, mapH);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    ctx.restore();
  }

  // 5. Trees (crisp muted botanical circles)
  if (floor.trees.length > 0) {
    ctx.save();
    for (const t of floor.trees) {
      const [cx, cy] = worldToCanvas(t.x, t.y, viewState, mapW, mapH);
      const rPx = Math.max(4.5, t.r * viewState.pxPerM);
      ctx.fillStyle = TACTICAL_PALETTE.treeFill;
      ctx.strokeStyle = TACTICAL_PALETTE.outline;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.strokeStyle = "rgba(244, 247, 246, 0.35)";
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(2, rPx * 0.52), 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  // 6. Poles & columns (crisp circles with center pin)
  if (floor.poles.length > 0) {
    ctx.save();
    for (const p of floor.poles) {
      const [cx, cy] = worldToCanvas(p.x, p.y, viewState, mapW, mapH);
      const rPx = Math.max(3.5, p.r * viewState.pxPerM);
      ctx.fillStyle = TACTICAL_PALETTE.poleFill;
      ctx.strokeStyle = TACTICAL_PALETTE.outline;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = TACTICAL_PALETTE.outline;
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(1.1, rPx * 0.25), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  // 7. Cars (minimal oriented rectangle silhouettes with subtle windshield lines)
  if (floor.cars.length > 0) {
    ctx.save();
    for (const car of floor.cars) {
      const [cx, cy] = worldToCanvas(car.cx, car.cy, viewState, mapW, mapH);
      const lPx = Math.max(10, car.length_m * viewState.pxPerM);
      const wPx = Math.max(5.5, car.width_m * viewState.pxPerM);
      const rot = viewState.orientation === "heading-up" ? viewState.yawRad - car.yaw_rad : -car.yaw_rad;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(rot);
      ctx.fillStyle = TACTICAL_PALETTE.carFill;
      ctx.strokeStyle = TACTICAL_PALETTE.outline;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.roundRect(-lPx * 0.5, -wPx * 0.5, lPx, wPx, Math.min(3, wPx * 0.25));
      ctx.fill();
      ctx.stroke();
      // Subtle windshield & rear-window ticks
      ctx.strokeStyle = "rgba(244, 247, 246, 0.55)";
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.moveTo(lPx * 0.16, -wPx * 0.34);
      ctx.lineTo(lPx * 0.16, wPx * 0.34);
      ctx.moveTo(-lPx * 0.22, -wPx * 0.34);
      ctx.lineTo(-lPx * 0.22, wPx * 0.34);
      ctx.stroke();
      ctx.restore();
    }
    ctx.restore();
  }
}

/** Draw circular compass ring & rotating N/E/S/W ticks around the compact radar bezel. */
export function drawCompassOverlay(
  ctx: CanvasRenderingContext2D,
  sizePx: number,
  orientation: MinimapOrientation,
  yawRad: number
): void {
  const cx = sizePx * 0.5;
  const cy = sizePx * 0.5;
  const rOuter = sizePx * 0.5 - 2;
  const rLabel = rOuter - 10;

  ctx.save();
  // Soft inner vignette
  const grad = ctx.createRadialGradient(cx, cy, rOuter * 0.62, cx, cy, rOuter);
  grad.addColorStop(0, "rgba(0,0,0,0)");
  grad.addColorStop(1, "rgba(18, 25, 22, 0.45)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
  ctx.fill();

  // Outer crisp ring
  ctx.strokeStyle = TACTICAL_PALETTE.compassRing;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
  ctx.stroke();

  const ticks = computeCompassTicks(orientation, yawRad);
  ctx.font = "bold 9px monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const t of ticks) {
    const ca = Math.cos(t.angleRad);
    const sa = Math.sin(t.angleRad);
    const r0 = t.major ? rOuter - 5.5 : rOuter - 3.5;
    ctx.strokeStyle = t.label === "N" ? TACTICAL_PALETTE.drone : TACTICAL_PALETTE.compassTick;
    ctx.lineWidth = t.major ? 1.5 : 1.0;
    ctx.beginPath();
    ctx.moveTo(cx + ca * r0, cy + sa * r0);
    ctx.lineTo(cx + ca * rOuter, cy + sa * rOuter);
    ctx.stroke();
    if (t.label) {
      ctx.fillStyle = t.label === "N" ? TACTICAL_PALETTE.drone : TACTICAL_PALETTE.outline;
      ctx.fillText(t.label, cx + ca * rLabel, cy + sa * rLabel + 0.5);
    }
  }
  ctx.restore();
}
