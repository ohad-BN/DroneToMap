import { describe, expect, it } from "vitest";
import { CollisionWorld } from "../collisionWorld";
import { computeSceneBounds } from "../sceneBounds";

function makeGrid(dims: [number, number, number], setter: (set: (i: number, j: number, k: number) => void) => void) {
  const grid = new Uint8Array(dims[0] * dims[1] * dims[2]);
  const set = (i: number, j: number, k: number) => {
    if (i < 0 || j < 0 || k < 0 || i >= dims[0] || j >= dims[1] || k >= dims[2]) return;
    grid[(i * dims[1] + j) * dims[2] + k] = 1;
  };
  setter(set);
  return grid;
}

describe("computeSceneBounds (M4.2 / M4.4)", () => {
  it("detects indoor room floorZ, ceilingZ, and tight XY bounds", () => {
    const dims: [number, number, number] = [20, 20, 16]; // voxel_m = 0.25 -> 5m x 5m x 4m
    const grid = makeGrid(dims, (set) => {
      for (let i = 4; i <= 14; i++) {
        for (let j = 4; j <= 14; j++) {
          set(i, j, 0); // floor at z=0.125
          set(i, j, 12); // ceiling at z=3.0..3.25
        }
      }
    });
    const cw = new CollisionWorld(grid, [0, 0, 0], 0.25, dims);
    const path: Array<[number, number, number]> = [
      [1.5, 1.5, 1.5],
      [2.0, 2.0, 1.5],
      [2.5, 2.5, 1.5],
    ];

    const bounds = computeSceneBounds(cw, path);
    expect(bounds.isIndoor).toBe(true);
    expect(bounds.floorZ).toBeCloseTo(0.125, 2);
    expect(bounds.ceilingZ).not.toBeNull();
    expect(bounds.ceilingZ!).toBeCloseTo(3.0, 2);
    expect(bounds.minX).toBeLessThanOrEqual(1.0);
    expect(bounds.maxX).toBeGreaterThanOrEqual(3.5);
  });

  it("detects outdoor open-sky scene with ceilingZ === null", () => {
    const dims: [number, number, number] = [20, 20, 16];
    const grid = makeGrid(dims, (set) => {
      for (let i = 0; i < 20; i++) {
        for (let j = 0; j < 20; j++) {
          set(i, j, 0); // floor only, no ceiling
        }
      }
    });
    const cw = new CollisionWorld(grid, [0, 0, 0], 0.25, dims);
    const bounds = computeSceneBounds(cw, [
      [1.5, 1.5, 1.5],
      [3.0, 3.0, 1.5],
    ]);
    expect(bounds.isIndoor).toBe(false);
    expect(bounds.ceilingZ).toBeNull();
    expect(bounds.floorZ).toBeCloseTo(0.125, 2);
  });

  it("anchors floorZ to FloorPlanMeta when provided", () => {
    const cw = CollisionWorld.fromBoxesOnly([]);
    const bounds = computeSceneBounds(cw, [[0, 0, 2]], {
      origin: [-5, 5],
      metres_per_px: 0.02,
      width: 500,
      height: 500,
      floor_z: -0.75,
      cut_z: 1.15,
      area_m2: 64,
    });
    expect(bounds.floorZ).toBeCloseTo(-0.75, 4);
  });

  it("falls back cleanly when CollisionWorld is null", () => {
    const bounds = computeSceneBounds(null, [
      [2, 3, 1.8],
      [6, 9, 2.2],
    ]);
    expect(bounds.isIndoor).toBe(false);
    expect(bounds.ceilingZ).toBeNull();
    expect(bounds.centerXY[0]).toBeCloseTo(4, 3);
    expect(bounds.centerXY[1]).toBeCloseTo(6, 3);
    expect(bounds.sizeXY[0]).toBeGreaterThanOrEqual(8);
  });
});
