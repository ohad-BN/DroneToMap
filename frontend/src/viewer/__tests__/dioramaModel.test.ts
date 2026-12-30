import { describe, expect, it } from "vitest";
import {
  computeBoxSliceTransform,
  computePlaneSliceTransform,
  defaultSliceFrac01,
  enuBoxToSparkBox,
  inferSplatFileKind,
  isPointKeptByPlane,
  presetSliceFrac01,
  resolveDioramaBounds,
  selectDioramaSplatUrl,
} from "../dioramaModel";
import type { SceneBounds } from "../sceneBounds";

const SCENE_BOUNDS: SceneBounds = {
  minX: -10,
  maxX: 10,
  minY: -20,
  maxY: 20,
  minZ: -1,
  maxZ: 6,
  floorZ: 0,
  ceilingZ: 3.2,
  isIndoor: true,
  centerXY: [0, 0],
  sizeXY: [20, 40],
};

describe("dioramaModel (M4.10)", () => {
  it("maps ENU box bounds to Spark half-extents in Three.js Y-up", () => {
    const box = enuBoxToSparkBox([-4, -2, 0], [6, 8, 4]);
    // ENU x->X, z->Y, -y->Z
    expect(box.centerThree).toEqual([1, 2, -3]);
    expect(box.halfExtentsThree).toEqual([5, 2, 5]);
    // Full span equals 2 * halfExtent
    expect(box.halfExtentsThree[0] * 2).toBeCloseTo(10, 5);
    expect(box.halfExtentsThree[1] * 2).toBeCloseTo(4, 5);
    expect(box.halfExtentsThree[2] * 2).toBeCloseTo(10, 5);
  });

  it("orients Z/X/Y slicing planes with exact Spark SDF_TYPE_PLANE normal signs & flip", () => {
    const b = resolveDioramaBounds(null, SCENE_BOUNDS);

    // Z slice at 50%: keeps bottom half, erases top half
    const pz = computePlaneSliceTransform("z", 0.5, b, false);
    expect(isPointKeptByPlane([0, pz.cutValueEnu - 0.5, 0], pz)).toBe(true);
    expect(isPointKeptByPlane([0, pz.cutValueEnu + 0.5, 0], pz)).toBe(false);
    // Flip keeps top half
    const pzFlip = computePlaneSliceTransform("z", 0.5, b, true);
    expect(isPointKeptByPlane([0, pzFlip.cutValueEnu + 0.5, 0], pzFlip)).toBe(true);
    expect(isPointKeptByPlane([0, pzFlip.cutValueEnu - 0.5, 0], pzFlip)).toBe(false);

    // X slice at 50%: keeps West (-X), erases East (+X)
    const px = computePlaneSliceTransform("x", 0.5, b, false);
    expect(isPointKeptByPlane([px.cutValueEnu - 1.0, 1, 0], px)).toBe(true);
    expect(isPointKeptByPlane([px.cutValueEnu + 1.0, 1, 0], px)).toBe(false);

    // Y slice at 50% (ENU North -> Three -Z): keeps South (+Z_three), erases North (-Z_three)
    const py = computePlaneSliceTransform("y", 0.5, b, false);
    expect(isPointKeptByPlane([0, 1, -(py.cutValueEnu - 1.0)], py)).toBe(true);
    expect(isPointKeptByPlane([0, 1, -(py.cutValueEnu + 1.0)], py)).toBe(false);
  });

  it("computes valid non-degenerate Box crop transforms and protects inverted sliders", () => {
    const b = resolveDioramaBounds(null, SCENE_BOUNDS);
    const box = computeBoxSliceTransform({ x: [0.8, 0.2], y: [0.25, 0.75], z: [0, 0.5] }, b);
    expect(box.halfExtentsThree[0]).toBeGreaterThan(0);
    expect(box.halfExtentsThree[1]).toBeGreaterThan(0);
    expect(box.halfExtentsThree[2]).toBeGreaterThan(0);
    expect(Number.isFinite(box.centerThree[0])).toBe(true);
  });

  it("opens indoors below ceiling and outdoors at 100%, and prefers diorama-splat URL", () => {
    const indoor = resolveDioramaBounds(null, SCENE_BOUNDS);
    const fracIn = defaultSliceFrac01(null, indoor);
    expect(fracIn).toBeGreaterThan(0.5);
    expect(fracIn).toBeLessThan(1.0);
    expect(presetSliceFrac01("half", "z", null, indoor)).toBeCloseTo(0.5, 5);
    expect(presetSliceFrac01("full", "z", null, indoor)).toBeCloseTo(1.0, 5);

    const outdoor = resolveDioramaBounds(null, { ...SCENE_BOUNDS, isIndoor: false, ceilingZ: null });
    expect(defaultSliceFrac01(null, outdoor)).toBe(1.0);

    expect(
      selectDioramaSplatUrl({
        hasDioramaSplat: true,
        dioramaSplatUrl: "/diorama.splat",
        fallbackSplatUrl: "/scene.splat",
      })
    ).toBe("/diorama.splat");
    expect(
      selectDioramaSplatUrl({
        hasDioramaSplat: false,
        dioramaSplatUrl: "/diorama.splat",
        fallbackSplatUrl: "/scene.splat",
      })
    ).toBe("/scene.splat");

    expect(inferSplatFileKind("/api/viewer/run-demo/diorama-splat")).toBe("splat");
    expect(inferSplatFileKind("http://127.0.0.1:8000/api/viewer/run-demo/diorama-splat?v=1")).toBe("splat");
    expect(inferSplatFileKind("/api/jobs/run-demo/artifacts/splat.ply")).toBe("ply");
    expect(inferSplatFileKind("/api/jobs/run-demo/artifacts/scene.splat")).toBe("splat");
    expect(inferSplatFileKind("/unknown")).toBeUndefined();
  });
});
