/**
 * Pure TypeScript 2.5D architectural minimap model & coordinate math (M4.2).
 *
 * Zero React/DOM dependency: precomputes a multi-layer RGBA raster once from
 * CollisionWorld voxels (eliminating per-frame voxel polling), provides exact
 * invertible world <-> canvas transforms for North-Up and Heading-Up modes,
 * handles FloorPlan PNG footer cropping, safe teleport nudging, and vertical
 * elevation clearance alerts.
 */

import type { FloorPlanMeta } from "../api/types";
import type { Vec3 } from "./cameraMath";
import type { CollisionWorld } from "./collisionWorld";
import type { SceneBounds } from "./sceneBounds";

export type MinimapOrientation = "north-up" | "heading-up";
export type MinimapUnderlay = "voxels" | "floor_plan" | "both";
export type ElevationLevel = "safe" | "warn" | "danger";

export interface MinimapRaster {
  width: number;
  height: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  cellM: number;
  rgba: Uint8ClampedArray;
  wallCells: number;
  furnitureCells: number;
  floorCells: number;
  overheadCells: number;
}

export interface MinimapViewState {
  centerXY: [number, number];
  pxPerM: number;
  orientation: MinimapOrientation;
  yawRad: number;
}

export interface FloorPlanWorldBounds {
  west: number;
  north: number;
  east: number;
  south: number;
  sourceW: number;
  sourceH: number;
}

export interface ElevationStatus {
  droneZ: number;
  aglM: number;
  ceilingClearanceM: number | null;
  level: ElevationLevel;
  /** Normalized [0, 1] vertical position within [floorZ, topZ]. */
  frac: number;
  topZ: number;
}

const SCALE_CANDIDATES_M = [1, 2, 5, 10, 20, 50, 100];

/**
 * Single-pass projection of CollisionWorld voxels into a semantic RGBA image.
 * Row 0 corresponds to North (maxY); column 0 corresponds to West (minX).
 */
export function buildMinimapRaster(
  collisionWorld: CollisionWorld,
  bounds: SceneBounds,
  maxDimPx = 256
): MinimapRaster {
  const [nx, ny, nz] = collisionWorld.dims;
  const vm = collisionWorld.voxelM;
  const ox = collisionWorld.origin[0];
  const oy = collisionWorld.origin[1];
  const oz = collisionWorld.origin[2];

  const spanX = Math.max(bounds.sizeXY[0], vm);
  const spanY = Math.max(bounds.sizeXY[1], vm);
  const cellM = Math.max(vm, Math.max(spanX, spanY) / Math.max(16, maxDimPx));
  const width = Math.max(1, Math.min(maxDimPx, Math.ceil(spanX / cellM)));
  const height = Math.max(1, Math.min(maxDimPx, Math.ceil(spanY / cellM)));
  const rgba = new Uint8ClampedArray(width * height * 4);

  let wallCells = 0;
  let furnitureCells = 0;
  let floorCells = 0;
  let overheadCells = 0;

  if (nx <= 0 || ny <= 0 || nz <= 0) {
    return {
      width,
      height,
      minX: bounds.minX,
      maxX: bounds.maxX,
      minY: bounds.minY,
      maxY: bounds.maxY,
      cellM,
      rgba,
      wallCells,
      furnitureCells,
      floorCells,
      overheadCells,
    };
  }

  const floorZ = bounds.floorZ;
  const wallMaxZ = bounds.ceilingZ !== null ? Math.min(bounds.ceilingZ - 0.3, floorZ + 2.4) : floorZ + 2.4;

  const kFloorLo = Math.max(0, Math.floor((floorZ - 0.4 - oz) / vm));
  const kFloorHi = Math.min(nz - 1, Math.ceil((floorZ + 0.35 - oz) / vm));
  const kFurnLo = Math.max(0, Math.floor((floorZ + 0.25 - oz) / vm));
  const kFurnHi = Math.min(nz - 1, Math.ceil((floorZ + 1.2 - oz) / vm));
  const kWallLo = Math.max(0, Math.floor((floorZ + 0.4 - oz) / vm));
  const kWallHi = Math.min(nz - 1, Math.ceil((wallMaxZ - oz) / vm));
  const kOverLo = Math.max(0, Math.floor((floorZ + 1.2 - oz) / vm));
  const kOverHi = Math.min(nz - 1, Math.ceil((floorZ + 2.3 - oz) / vm));
  const kMin = Math.min(kFloorLo, kFurnLo, kWallLo, kOverLo);
  const kMax = Math.max(kFloorHi, kFurnHi, kWallHi, kOverHi);

  // Need >= 3 solid voxels vertically in wall band (scales cleanly if voxel size is large)
  const wallSpanReq = vm <= 0.35 ? 3 : Math.max(1, Math.round(0.6 / vm));

  for (let row = 0; row < height; row++) {
    const wy = bounds.maxY - (row + 0.5) * cellM;
    const j = Math.floor((wy - oy) / vm);
    if (j < 0 || j >= ny) continue;

    for (let col = 0; col < width; col++) {
      const wx = bounds.minX + (col + 0.5) * cellM;
      const i = Math.floor((wx - ox) / vm);
      if (i < 0 || i >= nx) continue;

      let hasFloor = false;
      let hasFurn = false;
      let hasOver = false;
      let wallCount = 0;

      for (let k = kMin; k <= kMax; k++) {
        if (!collisionWorld.isVoxelSolid(i, j, k)) continue;
        if (k >= kFloorLo && k <= kFloorHi) hasFloor = true;
        if (k >= kFurnLo && k <= kFurnHi) hasFurn = true;
        if (k >= kOverLo && k <= kOverHi) hasOver = true;
        if (k >= kWallLo && k <= kWallHi) wallCount += 1;
      }

      const idx = (row * width + col) * 4;
      if (wallCount >= wallSpanReq) {
        // Structural wall: crisp high-contrast cyan
        rgba[idx] = 56;
        rgba[idx + 1] = 189;
        rgba[idx + 2] = 248;
        rgba[idx + 3] = 235;
        wallCells += 1;
      } else if (hasFurn) {
        // Low obstacle / furniture: muted warm slate
        rgba[idx] = 148;
        rgba[idx + 1] = 163;
        rgba[idx + 2] = 184;
        rgba[idx + 3] = 158;
        furnitureCells += 1;
      } else if (hasOver) {
        // Overhead / low-ceiling warning cell
        rgba[idx] = 129;
        rgba[idx + 1] = 140;
        rgba[idx + 2] = 248;
        rgba[idx + 3] = 92;
        overheadCells += 1;
      } else if (hasFloor) {
        // Open flyable floor footprint
        rgba[idx] = 30;
        rgba[idx + 1] = 41;
        rgba[idx + 2] = 59;
        rgba[idx + 3] = 185;
        floorCells += 1;
      }
    }
  }

  return {
    width,
    height,
    minX: bounds.minX,
    maxX: bounds.maxX,
    minY: bounds.minY,
    maxY: bounds.maxY,
    cellM,
    rgba,
    wallCells,
    furnitureCells,
    floorCells,
    overheadCells,
  };
}

/**
 * Compute world-to-canvas 2D projection.
 * In North-Up: +X East -> right, +Y North -> up.
 * In Heading-Up: drone yaw (clockwise from North) points straight up.
 */
export function worldToCanvas(
  wx: number,
  wy: number,
  view: MinimapViewState,
  widthPx: number,
  heightPx: number
): [number, number] {
  const dx = wx - view.centerXY[0];
  const dy = wy - view.centerXY[1];
  const halfW = widthPx * 0.5;
  const halfH = heightPx * 0.5;

  if (view.orientation === "heading-up") {
    const cosY = Math.cos(view.yawRad);
    const sinY = Math.sin(view.yawRad);
    // Drone forward = (sinY, cosY), Drone right = (cosY, -sinY)
    const right = dx * cosY - dy * sinY;
    const fwd = dx * sinY + dy * cosY;
    return [halfW + right * view.pxPerM, halfH - fwd * view.pxPerM];
  }

  return [halfW + dx * view.pxPerM, halfH - dy * view.pxPerM];
}

/** Exact inverse of worldToCanvas. */
export function canvasToWorld(
  px: number,
  py: number,
  view: MinimapViewState,
  widthPx: number,
  heightPx: number
): [number, number] {
  const rx = (px - widthPx * 0.5) / Math.max(view.pxPerM, 1e-6);
  const ry = (heightPx * 0.5 - py) / Math.max(view.pxPerM, 1e-6);

  if (view.orientation === "heading-up") {
    const cosY = Math.cos(view.yawRad);
    const sinY = Math.sin(view.yawRad);
    // Inverse of [[cosY, -sinY], [sinY, cosY]] is transpose
    const dx = rx * cosY + ry * sinY;
    const dy = -rx * sinY + ry * cosY;
    return [view.centerXY[0] + dx, view.centerXY[1] + dy];
  }

  return [view.centerXY[0] + rx, view.centerXY[1] + ry];
}

/** Compute exact world-space rectangle matching floor_plan.png (excluding the 70 px annotate footer). */
export function floorPlanWorldBounds(meta: FloorPlanMeta): FloorPlanWorldBounds {
  const west = meta.origin[0];
  const north = meta.origin[1];
  const east = west + meta.width * meta.metres_per_px;
  const south = north - meta.height * meta.metres_per_px;
  return {
    west,
    north,
    east,
    south,
    sourceW: meta.width,
    sourceH: meta.height,
  };
}

export function chooseScaleBarMeters(pxPerM: number, maxWidthPx = 76): number {
  const safePx = Math.max(pxPerM, 1e-4);
  for (let i = SCALE_CANDIDATES_M.length - 1; i >= 0; i--) {
    const m = SCALE_CANDIDATES_M[i];
    if (m * safePx <= maxWidthPx) return m;
  }
  return 1;
}

export function computeFitPxPerM(
  bounds: SceneBounds,
  widthPx: number,
  heightPx: number,
  paddingPx = 14
): number {
  const availW = Math.max(16, widthPx - paddingPx * 2);
  const availH = Math.max(16, heightPx - paddingPx * 2);
  return Math.max(0.25, Math.min(availW / Math.max(bounds.sizeXY[0], 1), availH / Math.max(bounds.sizeXY[1], 1)));
}

export function computeElevationStatus(droneZ: number, bounds: SceneBounds): ElevationStatus {
  const aglM = droneZ - bounds.floorZ;
  const ceilingClearanceM = bounds.ceilingZ !== null ? bounds.ceilingZ - droneZ : null;
  const topZ = bounds.ceilingZ !== null ? Math.max(bounds.ceilingZ, bounds.floorZ + 2.0) : Math.max(bounds.maxZ, bounds.floorZ + 6.0, droneZ + 1.0);
  const frac = Math.min(1, Math.max(0, (droneZ - bounds.floorZ) / Math.max(topZ - bounds.floorZ, 0.5)));

  const minClear = ceilingClearanceM !== null ? Math.min(aglM, ceilingClearanceM) : aglM;
  let level: ElevationLevel = "safe";
  if (minClear < 0.45) level = "danger";
  else if (minClear < 1.0) level = "warn";

  return {
    droneZ,
    aglM,
    ceilingClearanceM,
    level,
    frac,
    topZ,
  };
}

/**
 * Safely resolve a 2D map click into an ENU teleport coordinate nudged away from walls.
 */
export function resolveTeleportTarget(
  worldXY: [number, number],
  currentZ: number,
  bounds: SceneBounds,
  collisionWorld: CollisionWorld | null,
  radiusM = 0.45
): Vec3 {
  const minSafeZ = bounds.floorZ + 0.8;
  const maxSafeZ = bounds.ceilingZ !== null ? Math.max(minSafeZ, bounds.ceilingZ - 0.6) : Math.max(minSafeZ, bounds.maxZ);
  const targetZ = Math.min(maxSafeZ, Math.max(minSafeZ, Number.isFinite(currentZ) ? currentZ : minSafeZ));
  const raw: Vec3 = [worldXY[0], worldXY[1], targetZ];

  if (!collisionWorld) return raw;
  // Fast path: push up to 2 iterations for full radiusM clearance outside shallow walls
  let pos: Vec3 = raw;
  for (let i = 0; i < 2; i++) {
    const start: Vec3 = [pos[0], pos[1], pos[2] + 0.01];
    const res = collisionWorld.resolveSphere(start, pos, [0, 0, 0], radiusM);
    pos = res.pos;
    if (!res.hit) return pos;
  }
  if (!collisionWorld.isPointSolid(pos)) {
    return pos;
  }

  // Deep inside a thick wall/building: search expanding XY rings at targetZ for nearest free space
  const isClear = (p: Vec3): boolean => {
    if (collisionWorld.isPointSolid(p)) return false;
    const probe = collisionWorld.resolveSphere([p[0], p[1], p[2] + 0.01], p, [0, 0, 0], radiusM);
    return !probe.hit;
  };

  for (let r = 0.5; r <= 6.0; r += 0.5) {
    const steps = 16;
    for (let s = 0; s < steps; s++) {
      const ang = (s / steps) * Math.PI * 2;
      const cand: Vec3 = [worldXY[0] + Math.cos(ang) * r, worldXY[1] + Math.sin(ang) * r, targetZ];
      if (isClear(cand)) return cand;
    }
  }

  return pos;
}
