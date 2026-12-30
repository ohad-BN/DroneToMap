import { describe, expect, it } from "vitest";
import {
  computeCutPresetZ,
  computeDefaultCutZ,
  parseHologramPoints,
} from "../hologramModel";
import type { SceneBounds } from "../sceneBounds";

function makeD2MP(
  pts: Array<[number, number, number]>,
  cols: Array<[number, number, number]>
): ArrayBuffer {
  const n = pts.length;
  const buf = new ArrayBuffer(8 + n * 12 + n * 3);
  const bytes = new Uint8Array(buf);
  const view = new DataView(buf);
  bytes[0] = "D".charCodeAt(0);
  bytes[1] = "2".charCodeAt(0);
  bytes[2] = "M".charCodeAt(0);
  bytes[3] = "P".charCodeAt(0);
  view.setUint32(4, n, true);
  for (let i = 0; i < n; i++) {
    view.setFloat32(8 + i * 12, pts[i][0], true);
    view.setFloat32(8 + i * 12 + 4, pts[i][1], true);
    view.setFloat32(8 + i * 12 + 8, pts[i][2], true);
    bytes[8 + n * 12 + i * 3] = cols[i][0];
    bytes[8 + n * 12 + i * 3 + 1] = cols[i][1];
    bytes[8 + n * 12 + i * 3 + 2] = cols[i][2];
  }
  return buf;
}

describe("hologramModel (M4.4)", () => {
  it("decodes D2MP binary buffer and converts ENU to Three.js Y-up", () => {
    const buf = makeD2MP(
      [
        [1.5, 4.0, 2.25],
        [-3.0, 0.0, 0.5],
      ],
      [
        [255, 0, 127],
        [0, 255, 255],
      ]
    );
    const parsed = parseHologramPoints(buf);
    expect(parsed.count).toBe(2);
    // ENU (1.5, 4.0, 2.25) -> Three (1.5, 2.25, -4.0)
    expect(parsed.positions[0]).toBeCloseTo(1.5, 5);
    expect(parsed.positions[1]).toBeCloseTo(2.25, 5);
    expect(parsed.positions[2]).toBeCloseTo(-4.0, 5);
    expect(parsed.colors[0]).toBeCloseTo(1.0, 4);
    expect(parsed.colors[1]).toBeCloseTo(0.0, 4);
    expect(parsed.colors[2]).toBeCloseTo(127 / 255, 4);

    expect(() => parseHologramPoints(new ArrayBuffer(12))).toThrow(/magic/i);
  });

  it("computes indoor ceiling-free default cut height and presets", () => {
    const indoor: SceneBounds = {
      minX: -5,
      maxX: 5,
      minY: -5,
      maxY: 5,
      minZ: 0,
      maxZ: 3.5,
      floorZ: 0,
      ceilingZ: 3.0,
      isIndoor: true,
      centerXY: [0, 0],
      sizeXY: [10, 10],
    };
    expect(computeDefaultCutZ(indoor)).toBeCloseTo(2.65, 4);
    expect(computeCutPresetZ("wall_cut_15", indoor)).toBeCloseTo(1.5, 4);
    expect(computeCutPresetZ("low_slice_09", indoor)).toBeCloseTo(0.9, 4);
    expect(computeCutPresetZ("full_shell", indoor)).toBeCloseTo(4.0, 4);

    const outdoor: SceneBounds = { ...indoor, isIndoor: false, ceilingZ: null };
    expect(computeDefaultCutZ(outdoor)).toBeCloseTo(4.0, 4);
  });
});
