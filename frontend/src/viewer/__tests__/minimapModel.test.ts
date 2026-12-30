import { describe, expect, it } from "vitest";
import { CollisionWorld } from "../collisionWorld";
import {
  buildMinimapRaster,
  canvasToWorld,
  chooseScaleBarMeters,
  computeElevationStatus,
  floorPlanWorldBounds,
  resolveTeleportTarget,
  worldToCanvas,
  type MinimapViewState,
} from "../minimapModel";
import { computeSceneBounds } from "../sceneBounds";

describe("minimapModel (M4.2)", () => {
  it("classifies structural walls, furniture, overhead cells, and open floor in a single pass", () => {
    const dims: [number, number, number] = [10, 10, 12]; // voxel_m = 0.25
    const grid = new Uint8Array(dims[0] * dims[1] * dims[2]);
    const set = (i: number, j: number, k: number) => {
      grid[(i * dims[1] + j) * dims[2] + k] = 1;
    };

    // Floor everywhere
    for (let i = 0; i < 10; i++) {
      for (let j = 0; j < 10; j++) set(i, j, 0);
    }
    // Structural wall at (2, 5): 6 voxels tall
    for (let k = 2; k <= 7; k++) set(2, 5, k);
    // Low furniture at (5, 5): 1 voxel at k=2 (~0.625m)
    set(5, 5, 2);
    // Overhead warning at (7, 5): 1 voxel at k=7 (~1.875m)
    set(7, 5, 7);

    const cw = new CollisionWorld(grid, [0, 0, 0], 0.25, dims);
    const bounds = computeSceneBounds(cw, [[1.25, 1.25, 1.2]]);
    const raster = buildMinimapRaster(cw, bounds);

    expect(raster.wallCells).toBeGreaterThanOrEqual(1);
    expect(raster.furnitureCells).toBeGreaterThanOrEqual(1);
    expect(raster.overheadCells).toBeGreaterThanOrEqual(1);
    expect(raster.floorCells).toBeGreaterThan(10);
    expect(raster.rgba.length).toBe(raster.width * raster.height * 4);
  });

  it("round-trips worldToCanvas <-> canvasToWorld accurately across North-Up and Heading-Up", () => {
    const views: MinimapViewState[] = [
      { centerXY: [3.5, -2.2], pxPerM: 12.5, orientation: "north-up", yawRad: 0 },
      { centerXY: [-8.1, 14.3], pxPerM: 6.4, orientation: "heading-up", yawRad: Math.PI * 0.25 },
      { centerXY: [0, 0], pxPerM: 22.0, orientation: "heading-up", yawRad: 2.3 },
    ];
    const pts: Array<[number, number]> = [
      [0, 0],
      [3.5, -2.2],
      [-5.2, 8.9],
      [11.4, -7.7],
    ];
    for (const v of views) {
      for (const [wx, wy] of pts) {
        const [px, py] = worldToCanvas(wx, wy, v, 460, 360);
        const [rx, ry] = canvasToWorld(px, py, v, 460, 360);
        expect(Math.abs(rx - wx)).toBeLessThan(1e-6);
        expect(Math.abs(ry - wy)).toBeLessThan(1e-6);
      }
    }
  });

  it("computes exact floor_plan.png world bounds stripping the 70 px annotate footer", () => {
    const b = floorPlanWorldBounds({
      origin: [-10, 20],
      metres_per_px: 0.02,
      width: 500,
      height: 400,
      floor_z: 0,
      cut_z: 1.9,
      area_m2: 80,
    });
    expect(b.west).toBeCloseTo(-10, 5);
    expect(b.north).toBeCloseTo(20, 5);
    expect(b.east).toBeCloseTo(0, 5); // -10 + 500 * 0.02
    expect(b.south).toBeCloseTo(12, 5); // 20 - 400 * 0.02
    expect(b.sourceW).toBe(500);
    expect(b.sourceH).toBe(400);
  });

  it("chooses clean metric scale bars and elevation warning states", () => {
    expect(chooseScaleBarMeters(20, 76)).toBe(2);
    expect(chooseScaleBarMeters(5, 76)).toBe(10);

    const bounds = {
      minX: -5,
      maxX: 5,
      minY: -5,
      maxY: 5,
      minZ: 0,
      maxZ: 3.5,
      floorZ: 0,
      ceilingZ: 3.0,
      isIndoor: true,
      centerXY: [0, 0] as [number, number],
      sizeXY: [10, 10] as [number, number],
    };
    expect(computeElevationStatus(1.5, bounds).level).toBe("safe");
    expect(computeElevationStatus(0.8, bounds).level).toBe("warn");
    expect(computeElevationStatus(2.2, bounds).level).toBe("warn");
    expect(computeElevationStatus(0.3, bounds).level).toBe("danger");
    expect(computeElevationStatus(2.7, bounds).level).toBe("danger");
  });

  it("nudges click-to-teleport target cleanly out of solid walls", () => {
    const cw = CollisionWorld.fromBoxesOnly([
      {
        id: "wall",
        label: "Wall",
        type: "aabb",
        kind: "building",
        center: [0, 5, 1.5],
        size: [6, 1, 4], // y in [4.5, 5.5]
      },
    ]);
    const bounds = computeSceneBounds(cw, [[0, 0, 1.5]]);
    const target = resolveTeleportTarget([0, 4.6], 1.5, bounds, cw, 0.45);
    expect(cw.isPointSolid(target)).toBe(false);
    expect(target[1]).toBeLessThanOrEqual(4.06);
  });

  it("escapes horizontally out of a thick 5m x 5m building hitbox (M4.5.1)", () => {
    const cw = CollisionWorld.fromBoxesOnly([
      {
        id: "thick_bldg",
        label: "Thick Building",
        type: "aabb",
        kind: "building",
        center: [0, 0, 1.5],
        size: [5, 5, 4],
      },
    ]);
    const bounds = computeSceneBounds(cw, [[10, 10, 1.5]]);
    const target = resolveTeleportTarget([0, 0], 1.5, bounds, cw, 0.45);
    expect(cw.isPointSolid(target)).toBe(false);
    expect(target[2]).toBeCloseTo(1.5, 3);
    expect(Math.hypot(target[0], target[1])).toBeGreaterThanOrEqual(2.9);
  });

  it("rasterizes a 120x120x25 grid in under 25 ms (L3 perf budget)", () => {
    const dims: [number, number, number] = [120, 120, 25];
    const grid = new Uint8Array(dims[0] * dims[1] * dims[2]);
    for (let i = 0; i < 120; i++) {
      for (let j = 0; j < 120; j++) {
        grid[(i * 120 + j) * 25] = 1; // floor
        if (i === 10 || i === 110 || j === 10 || j === 110) {
          for (let k = 1; k < 12; k++) grid[(i * 120 + j) * 25 + k] = 1;
        }
      }
    }
    const cw = new CollisionWorld(grid, [0, 0, 0], 0.25, dims);
    const bounds = computeSceneBounds(cw, [[15, 15, 1.5]]);

    const t0 = performance.now();
    const raster = buildMinimapRaster(cw, bounds);
    const elapsedMs = performance.now() - t0;

    expect(raster.wallCells).toBeGreaterThan(100);
    expect(elapsedMs).toBeLessThan(25);
  });
});
