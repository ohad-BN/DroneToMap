import { describe, expect, it } from "vitest";
import type { TacticalFloorLayer } from "../../api/types";
import { canvasToWorld, worldToCanvas } from "../minimapModel";
import {
  computeCompassTicks,
  recolorRasterTactical,
  selectActiveFloor,
  TACTICAL_PALETTE,
} from "../tacticalMinimap";

const FLOORS: TacticalFloorLayer[] = [
  {
    index: 0,
    label: "F1",
    floor_z: 0.0,
    ceil_z: 2.9,
    slice_z_min: 1.35,
    slice_z_max: 1.95,
    seen_polys: [],
    indoor_polys: [],
    wall_polys: [],
    wall_segments: [],
    doors: [],
    poles: [],
    trees: [],
    cars: [],
    stats: { wall_polys: 0, doors: 0, poles: 0, trees: 0, cars: 0, suppressed_clutter_cells: 0 },
  },
  {
    index: 1,
    label: "F2",
    floor_z: 3.0,
    ceil_z: 5.9,
    slice_z_min: 4.35,
    slice_z_max: 4.95,
    seen_polys: [],
    indoor_polys: [],
    wall_polys: [],
    wall_segments: [],
    doors: [],
    poles: [],
    trees: [],
    cars: [],
    stats: { wall_polys: 0, doors: 0, poles: 0, trees: 0, cars: 0, suppressed_clutter_cells: 0 },
  },
];

describe("tacticalMinimap (M4.9)", () => {
  it("exposes exact teal/charcoal/white palette and rotates compass ticks", () => {
    expect(TACTICAL_PALETTE.indoor).toBe("#3b6973");
    expect(TACTICAL_PALETTE.outdoor).toBe("#2c3330");
    expect(TACTICAL_PALETTE.outline).toBe("#f4f7f6");
    expect(TACTICAL_PALETTE.exterior).toBe("#5b7065");

    const nUp = computeCompassTicks("north-up", 1.2);
    const northN = nUp.find((t) => t.label === "N")!;
    expect(northN.angleRad).toBeCloseTo(-Math.PI * 0.5, 4);

    const hdg = computeCompassTicks("heading-up", 0.5);
    const northH = hdg.find((t) => t.label === "N")!;
    expect(northH.angleRad).toBeCloseTo(-Math.PI * 0.5 - 0.5, 4);
  });

  it("auto-selects building floor with hysteresis deadband and honors manual override", () => {
    // Near stairwell slightly above F1 ceiling (2.9 + 0.2 = 3.1 < 2.9 + 0.35): stays on F1!
    expect(selectActiveFloor(FLOORS, 3.1, 0, null, 0.35)).toBe(0);
    // Clearly inside F2 (4.2 m): switches to F2
    expect(selectActiveFloor(FLOORS, 4.2, 0, null, 0.35)).toBe(1);
    // Manual pin overrides drone altitude
    expect(selectActiveFloor(FLOORS, 4.2, 1, 0, 0.35)).toBe(0);
  });

  it("keeps circular Heading-Up radar centered and invertible (< 0.05 px)", () => {
    const view = {
      centerXY: [3.2, -1.7] as [number, number],
      pxPerM: 176 / 12,
      orientation: "heading-up" as const,
      yawRad: 0.73,
    };
    const [dx, dy] = worldToCanvas(3.2, -1.7, view, 176, 176);
    expect(dx).toBeCloseTo(88, 3);
    expect(dy).toBeCloseTo(88, 3);

    const [px, py] = worldToCanvas(5.4, 1.1, view, 176, 176);
    const [wx, wy] = canvasToWorld(px, py, view, 176, 176);
    expect(wx).toBeCloseTo(5.4, 4);
    expect(wy).toBeCloseTo(1.1, 4);
  });

  it("recolors legacy voxel raster walls to crisp off-white", () => {
    const rgba = new Uint8ClampedArray([
      34, 211, 238, 255, // legacy cyan wall
      0, 0, 0, 0,        // transparent
    ]);
    const out = recolorRasterTactical({
      width: 2,
      height: 1,
      minX: 0,
      maxX: 2,
      minY: 0,
      maxY: 1,
      cellM: 1,
      rgba,
      wallCells: 1,
      furnitureCells: 0,
      floorCells: 0,
      overheadCells: 0,
    });
    expect([out[0], out[1], out[2]]).toEqual([244, 247, 246]);
    expect(out[7]).toBe(0);
  });
});
