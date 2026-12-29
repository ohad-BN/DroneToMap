import { describe, expect, it } from "vitest";
import {
  createEmptyCustomCourse,
  deleteGate,
  placeAssetAtDrone,
  resizeGate,
  rotateGateYaw,
} from "../courseBuilder";

describe("courseBuilder (M3.8)", () => {
  it("places yellow rings ahead of drone, auto-labels START/FINISH, resizes, rotates, and deletes", () => {
    let c = createEmptyCustomCourse("indoor");
    c = placeAssetAtDrone(c, [0, 0, 2], 0, "yellow_ring", 1.3, 2.0);
    expect(c.gates).toHaveLength(1);
    expect(c.gates[0].label).toBe("START");
    expect(c.gates[0].pos[1]).toBeCloseTo(2.0, 5);
    expect(c.gates[0].color).toBe("#facc15");

    c = placeAssetAtDrone(c, [0, 4, 2], 0, "boost_ring", 1.5, 2.0);
    c = placeAssetAtDrone(c, [0, 8, 2], 0, "yellow_ring", 1.3, 2.0);
    expect(c.gates.map((g) => g.label)).toEqual(["START", "R2", "FINISH"]);

    c = resizeGate(c, 1, 0.5);
    expect(c.gates[1].radius_m).toBeCloseTo(2.0, 5);

    c = rotateGateYaw(c, 1, Math.PI * 0.5);
    expect(c.gates[1].normal[0]).toBeCloseTo(1.0, 4);

    c = deleteGate(c, 1);
    expect(c.gates.map((g) => g.label)).toEqual(["START", "FINISH"]);
  });
});
