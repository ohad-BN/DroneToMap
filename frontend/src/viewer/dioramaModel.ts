/**
 * Pure TypeScript geometry, bounds, and Spark SplatEdit transform helpers
 * for M4.10 Photoreal 3DGS Miniature Diorama Overview.
 *
 * Coordinate convention:
 *   - ENU right-handed meters: (x East, y North, z Up)
 *   - Three.js Y-up:           (x, z, -y)   (matching SplatMesh inside enuRoot rotated -PI/2 about X)
 *
 * Spark 2.5.0 SplatEdit SDF conventions (verified from dist/spark.module.js):
 *   - SDF_TYPE_BOX:   sdf.scale holds HALF-EXTENTS (hx, hy, hz). invert=true erases outside box.
 *   - SDF_TYPE_PLANE: distance = sdfPos.z. With invert=false & MULTIPLY opacity=0,
 *                     points on the local -Z side are erased.
 */

import type { DioramaMeta } from "../api/types";
import type { SceneBounds } from "./sceneBounds";

export type SliceAxis = "z" | "x" | "y" | "box";
export type PlaneSliceAxis = "z" | "x" | "y";
export type DioramaPresetId = "dollhouse" | "half" | "wall_15" | "full";

export interface EnuBoxBounds {
  min: [number, number, number];
  max: [number, number, number];
  floorZ: number;
  ceilingZ: number | null;
  isIndoor: boolean;
}

export interface SparkBoxTransform {
  centerThree: [number, number, number];
  /** Spark SDF_TYPE_BOX uses half-extents as sdf.scale */
  halfExtentsThree: [number, number, number];
}

export interface SparkPlaneTransform {
  axis: PlaneSliceAxis;
  positionThree: [number, number, number];
  rotationEuler: [number, number, number];
  /** Local +Z unit vector rotated into Three.js world space (points toward kept side when invert=false). */
  keptNormalThree: [number, number, number];
  invert: boolean;
  cutValueEnu: number;
  frac01: number;
  /** Size of visual cut-plane rim frame [width, height] in local XY. */
  rimSize: [number, number];
  /** Formatted readout relative to floor/origin */
  label: string;
}

export interface BoxRanges01 {
  x: [number, number];
  y: [number, number];
  z: [number, number];
}

export const FULL_BOX_RANGES: BoxRanges01 = {
  x: [0, 1],
  y: [0, 1],
  z: [0, 1],
};

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 1;
  return Math.min(1, Math.max(0, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function ensureMinSpan(minV: number, maxV: number, minSpan = 0.5): [number, number] {
  if (!Number.isFinite(minV) || !Number.isFinite(maxV)) return [-1, 1];
  if (maxV - minV < minSpan) {
    const mid = (minV + maxV) * 0.5;
    return [mid - minSpan * 0.5, mid + minSpan * 0.5];
  }
  return [minV, maxV];
}

/** Resolve tight ENU diorama crop bounds from server diorama_meta.json or SceneBounds fallback. */
export function resolveDioramaBounds(
  meta: DioramaMeta | null | undefined,
  sceneBounds: SceneBounds
): EnuBoxBounds {
  if (meta?.crop_bounds_enu) {
    const [x0, y0, z0] = meta.crop_bounds_enu.min;
    const [x1, y1, z1] = meta.crop_bounds_enu.max;
    const [bx0, bx1] = ensureMinSpan(x0, x1);
    const [by0, by1] = ensureMinSpan(y0, y1);
    const [bz0, bz1] = ensureMinSpan(z0, z1);
    return {
      min: [bx0, by0, bz0],
      max: [bx1, by1, bz1],
      floorZ: Number.isFinite(meta.floor_z) ? meta.floor_z : sceneBounds.floorZ,
      ceilingZ: meta.ceiling_z ?? sceneBounds.ceilingZ,
      isIndoor: Boolean(meta.is_indoor),
    };
  }
  const [bx0, bx1] = ensureMinSpan(sceneBounds.minX, sceneBounds.maxX);
  const [by0, by1] = ensureMinSpan(sceneBounds.minY, sceneBounds.maxY);
  const rawMaxZ =
    sceneBounds.isIndoor && sceneBounds.ceilingZ !== null
      ? Math.min(sceneBounds.maxZ, sceneBounds.ceilingZ + 0.6)
      : Math.min(sceneBounds.maxZ, sceneBounds.floorZ + 12.0);
  const [bz0, bz1] = ensureMinSpan(sceneBounds.floorZ - 0.6, Math.max(sceneBounds.floorZ + 2.5, rawMaxZ));
  return {
    min: [bx0, by0, bz0],
    max: [bx1, by1, bz1],
    floorZ: sceneBounds.floorZ,
    ceilingZ: sceneBounds.ceilingZ,
    isIndoor: sceneBounds.isIndoor,
  };
}

/** Convert ENU box bounds into Spark SDF_TYPE_BOX center + half-extents in Three.js Y-up. */
export function enuBoxToSparkBox(
  minEnu: [number, number, number],
  maxEnu: [number, number, number]
): SparkBoxTransform {
  const [x0, x1] = ensureMinSpan(minEnu[0], maxEnu[0], 0.2);
  const [y0, y1] = ensureMinSpan(minEnu[1], maxEnu[1], 0.2);
  const [z0, z1] = ensureMinSpan(minEnu[2], maxEnu[2], 0.2);

  // ENU (x, y, z) -> Three.js Y-up (x, z, -y)
  const minXt = x0;
  const maxXt = x1;
  const minYt = z0;
  const maxYt = z1;
  const minZt = -y1;
  const maxZt = -y0;

  return {
    centerThree: [
      (minXt + maxXt) * 0.5,
      (minYt + maxYt) * 0.5,
      (minZt + maxZt) * 0.5,
    ],
    halfExtentsThree: [
      (maxXt - minXt) * 0.5,
      (maxYt - minYt) * 0.5,
      (maxZt - minZt) * 0.5,
    ],
  };
}

/** Compute Spark SDF_TYPE_BOX crop transform for interactive 6-sided Box slice mode. */
export function computeBoxSliceTransform(
  ranges: BoxRanges01,
  bounds: EnuBoxBounds
): SparkBoxTransform {
  const fx0 = Math.min(clamp01(ranges.x[0]), clamp01(ranges.x[1]) - 0.04);
  const fx1 = Math.max(clamp01(ranges.x[1]), fx0 + 0.04);
  const fy0 = Math.min(clamp01(ranges.y[0]), clamp01(ranges.y[1]) - 0.04);
  const fy1 = Math.max(clamp01(ranges.y[1]), fy0 + 0.04);
  const fz0 = Math.min(clamp01(ranges.z[0]), clamp01(ranges.z[1]) - 0.04);
  const fz1 = Math.max(clamp01(ranges.z[1]), fz0 + 0.04);

  const minEnu: [number, number, number] = [
    lerp(bounds.min[0], bounds.max[0], Math.max(0, fx0)),
    lerp(bounds.min[1], bounds.max[1], Math.max(0, fy0)),
    lerp(bounds.min[2], bounds.max[2], Math.max(0, fz0)),
  ];
  const maxEnu: [number, number, number] = [
    lerp(bounds.min[0], bounds.max[0], Math.min(1, fx1)),
    lerp(bounds.min[1], bounds.max[1], Math.min(1, fy1)),
    lerp(bounds.min[2], bounds.max[2], Math.min(1, fz1)),
  ];
  return enuBoxToSparkBox(minEnu, maxEnu);
}

/** Compute Spark SDF_TYPE_PLANE transform in Three.js Y-up for Z, X, or Y slicing. */
export function computePlaneSliceTransform(
  axis: PlaneSliceAxis,
  frac01: number,
  bounds: EnuBoxBounds,
  flip = false
): SparkPlaneTransform {
  const t = clamp01(frac01);
  const cx = (bounds.min[0] + bounds.max[0]) * 0.5;
  const cy = (bounds.min[1] + bounds.max[1]) * 0.5;
  const cz = (bounds.min[2] + bounds.max[2]) * 0.5;
  const sx = bounds.max[0] - bounds.min[0];
  const sy = bounds.max[1] - bounds.min[1];
  const sz = bounds.max[2] - bounds.min[2];

  if (axis === "z") {
    const cutEnu = lerp(bounds.min[2], bounds.max[2], t);
    return {
      axis,
      positionThree: [cx, cutEnu, -cy],
      // Rx(+PI/2) rotates local +Z to Three -Y (down) -> erases Y > cutEnu
      rotationEuler: [Math.PI * 0.5, 0, 0],
      keptNormalThree: [0, -1, 0],
      invert: flip,
      cutValueEnu: cutEnu,
      frac01: t,
      rimSize: [sx, sy],
      label: `${(cutEnu - bounds.floorZ).toFixed(1)}m`,
    };
  }

  if (axis === "x") {
    const cutEnu = lerp(bounds.min[0], bounds.max[0], t);
    return {
      axis,
      positionThree: [cutEnu, cz, -cy],
      // Ry(-PI/2) rotates local +Z to Three -X -> erases X > cutEnu
      rotationEuler: [0, -Math.PI * 0.5, 0],
      keptNormalThree: [-1, 0, 0],
      invert: flip,
      cutValueEnu: cutEnu,
      frac01: t,
      rimSize: [sy, sz],
      label: `${(cutEnu - cx).toFixed(1)}m`,
    };
  }

  // axis === "y" (ENU North -> Three -Z)
  const cutEnu = lerp(bounds.min[1], bounds.max[1], t);
  return {
    axis,
    positionThree: [cx, cz, -cutEnu],
    // Identity keeps local +Z pointing toward Three +Z (South) -> erases ENU Y > cutEnu
    rotationEuler: [0, 0, 0],
    keptNormalThree: [0, 0, 1],
    invert: flip,
    cutValueEnu: cutEnu,
    frac01: t,
    rimSize: [sx, sz],
    label: `${(cutEnu - cy).toFixed(1)}m`,
  };
}

/** Pure L2 helper matching Spark SDF_TYPE_PLANE visibility (true = kept, false = erased). */
export function isPointKeptByPlane(
  pointThree: [number, number, number],
  plane: SparkPlaneTransform
): boolean {
  const dx = pointThree[0] - plane.positionThree[0];
  const dy = pointThree[1] - plane.positionThree[1];
  const dz = pointThree[2] - plane.positionThree[2];
  let dist =
    dx * plane.keptNormalThree[0] +
    dy * plane.keptNormalThree[1] +
    dz * plane.keptNormalThree[2];
  if (plane.invert) dist = -dist;
  // Spark erases distance < 0 -> keeps distance >= 0
  return dist >= 0;
}

/** Convert an ENU coordinate to a normalized 0..1 fraction along the chosen axis. */
export function valueToFrac01(axis: PlaneSliceAxis, valueEnu: number, bounds: EnuBoxBounds): number {
  const idx = axis === "x" ? 0 : axis === "y" ? 1 : 2;
  const span = Math.max(bounds.max[idx] - bounds.min[idx], 1e-4);
  return clamp01((valueEnu - bounds.min[idx]) / span);
}

/** Default Z fraction: opens indoors cleanly below the ceiling, outdoors shows full sky-cropped model. */
export function defaultSliceFrac01(
  meta: DioramaMeta | null | undefined,
  bounds: EnuBoxBounds
): number {
  if (meta && Number.isFinite(meta.default_cut_z)) {
    return valueToFrac01("z", meta.default_cut_z, bounds);
  }
  if (bounds.isIndoor && bounds.ceilingZ !== null) {
    return valueToFrac01("z", Math.max(bounds.floorZ + 0.8, bounds.ceilingZ - 0.35), bounds);
  }
  return 1.0;
}

/** Resolve quick preset fractions for the active plane axis. */
export function presetSliceFrac01(
  preset: DioramaPresetId,
  axis: PlaneSliceAxis,
  meta: DioramaMeta | null | undefined,
  bounds: EnuBoxBounds
): number {
  switch (preset) {
    case "dollhouse":
      return axis === "z" ? defaultSliceFrac01(meta, bounds) : 0.75;
    case "half":
      return 0.5;
    case "wall_15":
      return axis === "z" ? valueToFrac01("z", bounds.floorZ + 1.5, bounds) : 0.35;
    case "full":
      return 1.0;
  }
}

/** Pick the fastest available splat asset URL for the photoreal miniature diorama. */
export function selectDioramaSplatUrl(opts: {
  hasDioramaSplat?: boolean;
  dioramaSplatUrl?: string | null;
  fallbackSplatUrl?: string | null;
}): string | null {
  if (opts.hasDioramaSplat && opts.dioramaSplatUrl) {
    return opts.dioramaSplatUrl;
  }
  return opts.fallbackSplatUrl ?? null;
}

/**
 * Infer explicit Spark SplatFileType value from URLs with or without extensions.
 * Raw 32-byte `.splat` files have no magic header, so extensionless API endpoints
 * like `/api/viewer/{id}/diorama-splat` MUST pass `fileType` explicitly to Spark.
 */
export function inferSplatFileKind(
  url: string
): "splat" | "ply" | "spz" | "ksplat" | "rad" | undefined {
  const clean = url.split(/[?#]/, 1)[0].toLowerCase();
  if (clean.endsWith("/diorama-splat") || clean.endsWith(".splat")) return "splat";
  if (clean.endsWith(".ply")) return "ply";
  if (clean.endsWith(".spz")) return "spz";
  if (clean.endsWith(".ksplat")) return "ksplat";
  if (clean.endsWith(".rad")) return "rad";
  return undefined;
}
