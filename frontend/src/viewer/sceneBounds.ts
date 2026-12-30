/**
 * Shared scene spatial bounds & automatic floor/ceiling detector (M4.2 & M4.4).
 *
 * Pure TypeScript / CPU-only utility operating on CollisionWorld voxels,
 * flight path coordinates, and optional FloorPlanMeta.
 */

import type { FloorPlanMeta } from "../api/types";
import type { Vec3 } from "./cameraMath";
import type { CollisionWorld } from "./collisionWorld";

export interface SceneBounds {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
  floorZ: number;
  ceilingZ: number | null;
  isIndoor: boolean;
  centerXY: [number, number];
  sizeXY: [number, number];
}

function finalizeBounds(
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  minZ: number,
  maxZ: number,
  floorZ: number,
  ceilingZ: number | null,
  isIndoor: boolean
): SceneBounds {
  const safeMaxX = Math.max(maxX, minX + 1.0);
  const safeMaxY = Math.max(maxY, minY + 1.0);
  const safeMaxZ = Math.max(maxZ, minZ + 1.0);
  return {
    minX,
    maxX: safeMaxX,
    minY,
    maxY: safeMaxY,
    minZ,
    maxZ: safeMaxZ,
    floorZ,
    ceilingZ,
    isIndoor,
    centerXY: [(minX + safeMaxX) * 0.5, (minY + safeMaxY) * 0.5],
    sizeXY: [safeMaxX - minX, safeMaxY - minY],
  };
}

export function computeSceneBounds(
  collisionWorld: CollisionWorld | null,
  pathPositions: Vec3[],
  floorPlanMeta?: FloorPlanMeta | null
): SceneBounds {
  const hasPath = pathPositions.length > 0;
  let pathMinX = Infinity;
  let pathMaxX = -Infinity;
  let pathMinY = Infinity;
  let pathMaxY = -Infinity;
  let pathMinZ = Infinity;
  let pathMaxZ = -Infinity;
  let pathSumZ = 0;

  for (const p of pathPositions) {
    if (p[0] < pathMinX) pathMinX = p[0];
    if (p[0] > pathMaxX) pathMaxX = p[0];
    if (p[1] < pathMinY) pathMinY = p[1];
    if (p[1] > pathMaxY) pathMaxY = p[1];
    if (p[2] < pathMinZ) pathMinZ = p[2];
    if (p[2] > pathMaxZ) pathMaxZ = p[2];
    pathSumZ += p[2];
  }

  const avgPathZ = hasPath ? pathSumZ / pathPositions.length : 1.5;

  // Fallback when no CollisionWorld is loaded
  if (!collisionWorld || (collisionWorld.solidVoxelsCount === 0 && collisionWorld.boxes.length === 0)) {
    const pad = 2.0;
    const minX = hasPath ? pathMinX - pad : -5;
    const maxX = hasPath ? pathMaxX + pad : 5;
    const minY = hasPath ? pathMinY - pad : -5;
    const maxY = hasPath ? pathMaxY + pad : 5;
    const floorZ = floorPlanMeta ? floorPlanMeta.floor_z : hasPath ? pathMinZ - 1.2 : 0;
    const minZ = Math.min(floorZ, hasPath ? pathMinZ : floorZ);
    const maxZ = Math.max(floorZ + 3.0, hasPath ? pathMaxZ + 1.5 : floorZ + 3.0);
    return finalizeBounds(minX, maxX, minY, maxY, minZ, maxZ, floorZ, null, false);
  }

  const [nx, ny, nz] = collisionWorld.dims;
  const vm = collisionWorld.voxelM;
  const ox = collisionWorld.origin[0];
  const oy = collisionWorld.origin[1];
  const oz = collisionWorld.origin[2];

  // Tight occupied bounds across voxels + explicit hitboxes + path
  let minI = nx;
  let maxI = -1;
  let minJ = ny;
  let maxJ = -1;
  let minK = nz;
  let maxK = -1;

  // Stride slightly on huge grids solely for initial bounds scan
  const stride = Math.max(1, Math.floor(Math.max(nx, ny) / 256));
  const floorHist = new Float64Array(nz);
  const ceilHist = new Float64Array(nz);

  for (let i = 0; i < nx; i += stride) {
    for (let j = 0; j < ny; j += stride) {
      let colHit = false;
      for (let k = 0; k < nz; k++) {
        if (!collisionWorld.isVoxelSolid(i, j, k)) continue;
        colHit = true;
        if (i < minI) minI = i;
        if (i > maxI) maxI = i;
        if (j < minJ) minJ = j;
        if (j > maxJ) maxJ = j;
        if (k < minK) minK = k;
        if (k > maxK) maxK = k;

        const z = oz + (k + 0.5) * vm;
        if (z < avgPathZ - 0.15) floorHist[k] += 1;
        else if (z > avgPathZ + 0.25) ceilHist[k] += 1;
      }
      void colHit;
    }
  }

  let minX = maxI >= minI ? ox + minI * vm : Infinity;
  let maxX = maxI >= minI ? ox + (maxI + stride) * vm : -Infinity;
  let minY = maxJ >= minJ ? oy + minJ * vm : Infinity;
  let maxY = maxJ >= minJ ? oy + (maxJ + stride) * vm : -Infinity;
  let minZ = maxK >= minK ? oz + minK * vm : Infinity;
  let maxZ = maxK >= minK ? oz + (maxK + 1) * vm : -Infinity;

  for (const b of collisionWorld.boxes) {
    const hx = b.size[0] * 0.5;
    const hy = b.size[1] * 0.5;
    const hz = b.size[2] * 0.5;
    minX = Math.min(minX, b.center[0] - hx);
    maxX = Math.max(maxX, b.center[0] + hx);
    minY = Math.min(minY, b.center[1] - hy);
    maxY = Math.max(maxY, b.center[1] + hy);
    minZ = Math.min(minZ, b.center[2] - hz);
    maxZ = Math.max(maxZ, b.center[2] + hz);
  }

  if (hasPath) {
    minX = Math.min(minX, pathMinX - 1.0);
    maxX = Math.max(maxX, pathMaxX + 1.0);
    minY = Math.min(minY, pathMinY - 1.0);
    maxY = Math.max(maxY, pathMaxY + 1.0);
    minZ = Math.min(minZ, pathMinZ - 0.5);
    maxZ = Math.max(maxZ, pathMaxZ + 0.5);
  }

  if (!Number.isFinite(minX)) {
    minX = -5;
    maxX = 5;
    minY = -5;
    maxY = 5;
    minZ = 0;
    maxZ = 3;
  } else {
    minX -= 1.0;
    maxX += 1.0;
    minY -= 1.0;
    maxY += 1.0;
  }

  // Floor Z: prefer explicit FloorPlanMeta, otherwise dominant histogram peak below flight path
  let floorZ: number;
  if (floorPlanMeta && Number.isFinite(floorPlanMeta.floor_z)) {
    floorZ = floorPlanMeta.floor_z;
  } else {
    let bestK = -1;
    let bestCount = 0;
    for (let k = 0; k < nz; k++) {
      if (floorHist[k] > bestCount) {
        bestCount = floorHist[k];
        bestK = k;
      }
    }
    floorZ = bestK >= 0 ? oz + (bestK + 0.5) * vm : hasPath ? pathMinZ - 1.2 : minZ;
  }

  // Ceiling Z & indoor detection: sample path columns for solid overhead voxels in [floorZ + 1.5, floorZ + 6.0]
  let ceilingZ: number | null = null;
  let isIndoor = false;
  if (nx > 0 && ny > 0 && nz > 0 && hasPath) {
    const sampleStep = Math.max(1, Math.floor(pathPositions.length / 40));
    const minCeilZ = floorZ + 1.5;
    const maxCeilZ = floorZ + 6.0;
    const kStart = Math.max(0, Math.floor((minCeilZ - oz) / vm));
    const kEnd = Math.min(nz - 1, Math.ceil((maxCeilZ - oz) / vm));
    let sampled = 0;
    let withOverhead = 0;
    const hitHeights: number[] = [];

    for (let s = 0; s < pathPositions.length; s += sampleStep) {
      const p = pathPositions[s];
      const ci = Math.floor((p[0] - ox) / vm);
      const cj = Math.floor((p[1] - oy) / vm);
      if (ci < 0 || cj < 0 || ci >= nx || cj >= ny) continue;
      sampled += 1;
      for (let k = kStart; k <= kEnd; k++) {
        const z = oz + (k + 0.5) * vm;
        if (z <= p[2] + 0.2) continue;
        if (collisionWorld.isVoxelSolid(ci, cj, k)) {
          withOverhead += 1;
          hitHeights.push(oz + k * vm);
          break;
        }
      }
    }

    if (sampled > 0 && withOverhead / sampled > 0.5) {
      isIndoor = true;
      hitHeights.sort((a, b) => a - b);
      ceilingZ = hitHeights[Math.floor(hitHeights.length * 0.5)];
    }
  } else if (nx > 0 && ny > 0 && nz > 0) {
    let bestK = -1;
    let bestCount = 0;
    for (let k = 0; k < nz; k++) {
      const z = oz + (k + 0.5) * vm;
      if (z < floorZ + 1.5 || z > floorZ + 6.0) continue;
      if (ceilHist[k] > bestCount) {
        bestCount = ceilHist[k];
        bestK = k;
      }
    }
    if (bestK >= 0 && bestCount > 10) {
      isIndoor = true;
      ceilingZ = oz + bestK * vm;
    }
  }

  return finalizeBounds(minX, maxX, minY, maxY, minZ, maxZ, floorZ, ceilingZ, isIndoor);
}
