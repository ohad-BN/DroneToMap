import { describe, expect, it } from "vitest";
import type { CourseFile } from "../../api/types";
import { CourseEngine } from "../courseEngine";

const SAMPLE_COURSE: CourseFile = {
  schema_version: "1.0",
  coordinate_frame: "ENU_right_handed_meters",
  id: "test_course",
  title: "Test Gates",
  preset: "path_gates",
  hover_dwell_s: 3.0,
  gates: [
    { id: "g1", label: "G1", pos: [0, 5, 2], normal: [0, 1, 0], radius_m: 1.5 },
    { id: "g2", label: "FINISH", pos: [0, 10, 2], normal: [0, 1, 0], radius_m: 1.5 },
  ],
};

describe("CourseEngine (M3.4)", () => {
  it("advances on forward plane-crossing within radius and rejects backward or wide passes", () => {
    const eng = new CourseEngine(SAMPLE_COURSE);

    // Wide pass outside radius (x=3 > 1.5)
    let p = eng.step([3, 4.5, 2], [3, 5.5, 2], false, 0.1);
    expect(p.activeIdx).toBe(0);

    // Backward crossing (d0 > 0, d1 < 0)
    p = eng.step([0, 5.5, 2], [0, 4.5, 2], false, 0.1);
    expect(p.activeIdx).toBe(0);

    // Valid forward pass through G1
    p = eng.step([0, 4.5, 2], [0, 5.5, 2], false, 0.1);
    expect(p.activeIdx).toBe(1);
    expect(p.completed).toBe(false);

    // Collision penalty increments once per impact
    p = eng.step([0, 6.0, 2], [0, 6.1, 2], true, 0.1);
    p = eng.step([0, 6.1, 2], [0, 6.2, 2], true, 0.1);
    expect(p.penalties).toBe(1);

    // Pass FINISH gate
    p = eng.step([0, 9.5, 2], [0, 10.5, 2], false, 0.1);
    expect(p.completed).toBe(true);
    expect(p.activeIdx).toBe(2);
  });

  it("tracks hover_box dwell progress until completion", () => {
    const hoverCourse: CourseFile = {
      ...SAMPLE_COURSE,
      preset: "hover_box",
      hover_dwell_s: 2.0,
      gates: [{ id: "h1", label: "HOVER", pos: [0, 2, 2], normal: [0, 1, 0], radius_m: 1.2 }],
    };
    const eng = new CourseEngine(hoverCourse);
    let p = eng.step([0, 2, 2], [0.1, 2, 2], false, 1.0);
    expect(p.hoverDwellProgress).toBeCloseTo(0.5, 4);
    expect(p.completed).toBe(false);

    p = eng.step([0.1, 2, 2], [0.1, 2, 2], false, 1.1);
    expect(p.completed).toBe(true);
  });

  it("uses debounced penaltyDelta when provided without double-counting scrapes (M4.1)", () => {
    const eng = new CourseEngine(SAMPLE_COURSE);
    // Start run
    eng.step([0, 0, 2], [0, 0.2, 2], false, 0.1, 0);
    // First contact opens 1 episode
    let p = eng.step([0, 0.2, 2], [0, 0.3, 2], true, 0.1, 1);
    // Subsequent scrape frames still have hit=true, penaltyDelta=0
    p = eng.step([0, 0.3, 2], [0, 0.4, 2], false, 0.1, 0);
    p = eng.step([0, 0.4, 2], [0, 0.5, 2], true, 0.1, 0);
    expect(p.penalties).toBe(1);
    // New distinct impact opens another episode
    p = eng.step([0, 0.5, 2], [0, 0.6, 2], true, 0.1, 2);
    expect(p.penalties).toBe(3);
  });
});
