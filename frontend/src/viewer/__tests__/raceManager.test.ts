import { describe, expect, it } from "vitest";
import type { CourseFile } from "../../api/types";
import { RaceManager } from "../raceManager";

const COURSE: CourseFile = {
  schema_version: "1.0",
  coordinate_frame: "ENU_right_handed_meters",
  id: "r1",
  title: "Race 1",
  preset: "custom",
  hover_dwell_s: 3.0,
  best_time_s: 5.0,
  gates: [
    { id: "g1", label: "START", pos: [0, 0, 2], normal: [0, 1, 0], radius_m: 1.4 },
    { id: "g2", label: "FINISH", pos: [0, 10, 2], normal: [0, 1, 0], radius_m: 1.4 },
  ],
};

describe("RaceManager (M3.9)", () => {
  it("runs countdown -> racing -> finished, interpolates AI ghost, and records personal best", () => {
    const rm = new RaceManager();
    rm.startRace(COURSE, 4.0);
    expect(rm.getPhase()).toBe("countdown");

    let snap = rm.step(1.0, [0, 0, 2], [1, 0, 0, 0], COURSE, false);
    expect(snap.countdownLabel).toBe("2");

    snap = rm.step(1.5, [0, 0, 2], [1, 0, 0, 0], COURSE, false);
    expect(snap.phase).toBe("racing");

    snap = rm.step(1.2, [0, 5, 2], [1, 0, 0, 0], COURSE, false);
    expect(snap.ghostPose).not.toBeNull();
    expect(snap.ghostPose!.pos[1]).toBeGreaterThan(2.0);

    snap = rm.step(0.5, [0, 10, 2], [1, 0, 0, 0], COURSE, true);
    expect(snap.phase).toBe("finished");
    expect(snap.newPersonalBest).toBe(true);
    expect(snap.bestTimeS).toBeLessThan(5.0);
    expect(rm.getRecordedGhost().length).toBeGreaterThan(0);
  });
});
