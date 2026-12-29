import { describe, expect, it } from "vitest";
import type { CourseGate } from "../../api/types";
import { forzaColorFromCurvature, sampleRacingSpline, sampleSplineAtArc } from "../racingLine";

describe("racingLine (M3.9)", () => {
  it("computes monotonic arc length through rings and distinguishes straight vs sharp turn colors", () => {
    const gates: CourseGate[] = [
      { id: "r1", label: "START", pos: [0, 0, 2], normal: [0, 1, 0], radius_m: 1.4 },
      { id: "r2", label: "R2", pos: [0, 10, 2], normal: [0, 1, 0], radius_m: 1.4 },
      { id: "r3", label: "FINISH", pos: [10, 10, 2], normal: [1, 0, 0], radius_m: 1.4 },
    ];
    const pts = sampleRacingSpline(gates, 12);
    expect(pts.length).toBeGreaterThan(20);
    expect(pts[0].pos[1]).toBeCloseTo(0, 4);
    expect(pts[pts.length - 1].pos[0]).toBeCloseTo(10, 4);

    for (let i = 1; i < pts.length; i++) {
      expect(pts[i].arcM).toBeGreaterThanOrEqual(pts[i - 1].arcM);
    }

    expect(forzaColorFromCurvature(0.02).color).toBe("#22c55e");
    expect(forzaColorFromCurvature(0.18).color).toBe("#facc15");
    expect(forzaColorFromCurvature(0.40).color).toBe("#ef4444");

    const mid = sampleSplineAtArc(pts, pts[pts.length - 1].arcM * 0.5);
    expect(mid.finished).toBe(false);
  });
});
