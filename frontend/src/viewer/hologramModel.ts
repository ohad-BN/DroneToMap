/**
 * Pure TypeScript decoder & cutaway presets for M4.4 3D Hologram Overview.
 */

import type { SceneBounds } from "./sceneBounds";

export type CutPresetId = "auto_dollhouse" | "wall_cut_15" | "low_slice_09" | "full_shell";

export interface ParsedHologramPoints {
  count: number;
  /** Three.js Y-up coordinates: ENU (x, y, z) -> (x, z, -y) */
  positions: Float32Array;
  /** Normalized RGB colors in [0, 1] */
  colors: Float32Array;
}

const MAGIC = "D2MP";

/**
 * Decode compact D2MP binary payload into Three.js Y-up positions & RGB colors.
 */
export function parseHologramPoints(buffer: ArrayBuffer): ParsedHologramPoints {
  if (buffer.byteLength < 8) {
    throw new Error("Invalid D2MP buffer: too short.");
  }
  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== MAGIC) {
    throw new Error(`Invalid D2MP magic header: ${magic}`);
  }
  const view = new DataView(buffer);
  const count = view.getUint32(4, true);
  const expectedBytes = 8 + count * 12 + count * 3;
  if (buffer.byteLength !== expectedBytes) {
    throw new Error(`Invalid D2MP byte length: expected ${expectedBytes}, got ${buffer.byteLength}.`);
  }

  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const colorOffset = 8 + count * 12;

  for (let i = 0; i < count; i++) {
    const pOff = 8 + i * 12;
    const ex = view.getFloat32(pOff, true);
    const ey = view.getFloat32(pOff + 4, true);
    const ez = view.getFloat32(pOff + 8, true);
    // ENU (x, y, z) -> Three.js Y-up (x, z, -y)
    positions[i * 3] = Number.isFinite(ex) ? ex : 0;
    positions[i * 3 + 1] = Number.isFinite(ez) ? ez : 0;
    positions[i * 3 + 2] = Number.isFinite(ey) ? -ey : 0;

    const cOff = colorOffset + i * 3;
    colors[i * 3] = bytes[cOff] / 255;
    colors[i * 3 + 1] = bytes[cOff + 1] / 255;
    colors[i * 3 + 2] = bytes[cOff + 2] / 255;
  }

  return { count, positions, colors };
}

/**
 * Default Z-cutaway height (ENU meters): removes indoor ceilings automatically.
 */
export function computeDefaultCutZ(bounds: SceneBounds): number {
  if (bounds.isIndoor && bounds.ceilingZ !== null) {
    return Math.max(bounds.floorZ + 0.8, bounds.ceilingZ - 0.35);
  }
  return bounds.maxZ + 0.5;
}

export function computeCutPresetZ(preset: CutPresetId, bounds: SceneBounds): number {
  switch (preset) {
    case "auto_dollhouse":
      return computeDefaultCutZ(bounds);
    case "wall_cut_15":
      return bounds.floorZ + 1.5;
    case "low_slice_09":
      return bounds.floorZ + 0.9;
    case "full_shell":
      return bounds.maxZ + 0.5;
  }
}
