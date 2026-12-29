import { describe, expect, it } from "vitest";
import type { PathJson } from "../../api/types";
import { worldToCamera } from "../cameraMath";
import { slerpWxyz, TrajectoryController, type QuatWxyz } from "../trajectory";

const path = (frames: [number, number[], number[]?][]): PathJson =>
  ({ frames: frames.map(([t_s, pos, quat_wxyz]) => ({ t_s, pos, quat_wxyz: quat_wxyz ?? [1, 0, 0, 0] })) }) as unknown as PathJson;

// East for 10 m in 2 s, then north for 10 m in 8 s.
const flight = new TrajectoryController(path([[10, [10, 10, 2]], [0, [0, 0, 2]], [2, [10, 0, 2]]]));

describe("slerpWxyz", () => {
  const half = Math.SQRT1_2;

  it("turns at a constant rate, along the shorter way", () => {
    const quarter: QuatWxyz = [half, 0, 0, half];
    const middle = slerpWxyz([1, 0, 0, 0], quarter, 0.5);
    expect(middle[0]).toBeCloseTo(Math.cos(Math.PI / 8));
    expect(middle[3]).toBeCloseTo(Math.sin(Math.PI / 8));
    const negated = quarter.map((v) => -v) as QuatWxyz; // the same rotation
    slerpWxyz([1, 0, 0, 0], negated, 0.5).forEach((v, i) => expect(v).toBeCloseTo(middle[i]));
  });

  it("survives broken input", () => {
    expect(slerpWxyz([0, 0, 0, 0], [NaN, 0, 0, 0], NaN)).toEqual([1, 0, 0, 0]);
  });
});

describe("TrajectoryController", () => {
  it("sorts frames by time and measures the route", () => {
    expect(flight.frameCount).toBe(3);
    expect([flight.tStart, flight.tEnd, flight.durationS]).toEqual([0, 10, 10]);
    expect(flight.totalLengthM).toBeCloseTo(20);
    expect(flight.distanceAt(1)).toBeCloseTo(5);
    expect(flight.distanceAt(6)).toBeCloseTo(15);
  });

  it("interpolates by time and clamps outside the flight", () => {
    expect(flight.interpPosQuat(6).pos).toEqual([10, 5, 2]);
    expect(flight.interpPosQuat(-5).pos).toEqual([0, 0, 2]);
    expect(flight.interpPosQuat(99).pos).toEqual([10, 10, 2]);
  });

  it("finds the recorded moment closest to a point", () => {
    expect(flight.nearest([10, 1, 5])).toEqual({ t: 2, pos: [10, 0, 2], distM: Math.sqrt(10) });
  });

  it("steps forwards, backwards, in a loop, and stops at the end without one", () => {
    expect(flight.stepTime(3, 1, { speed: 2 })).toBeCloseTo(5);
    expect(flight.stepTime(1, 2, { reverse: true })).toBeCloseTo(9);
    expect(flight.stepTime(9.5, 1)).toBeCloseTo(0.5);
    expect(flight.stepTime(9.5, 1, { loop: false })).toBe(10);
  });

  it("flies where the route goes, with the drone ahead of the chase camera", () => {
    const fpv = flight.poseAt(1, "fpv");
    expect(fpv.forward[0]).toBeCloseTo(1);
    expect(fpv.eye).toEqual(fpv.dronePos);
    const chase = flight.poseAt(1, "chase", { chaseBackM: 4, chaseUpM: 1 });
    expect(chase.eye[0]).toBeCloseTo(1);
    expect(chase.eye[2]).toBeCloseTo(3);
    expect(worldToCamera(chase.dronePos, chase.viewmat)[2]).toBeGreaterThan(3);
    const overview = flight.poseAt(1, "overview");
    const centre = worldToCamera(flight.center, overview.viewmat);
    expect(centre[0]).toBeCloseTo(0);
    expect(centre[1]).toBeCloseTo(0);
  });

  it("works with an empty or damaged path", () => {
    expect(new TrajectoryController(path([])).interpPosQuat(3).pos).toEqual([0, 0, 1.5]);
    const one = new TrajectoryController(path([[1, [1, 2, 3]], [NaN, [0, 0, 0]], [2, [1, 2]]]));
    expect(one.frameCount).toBe(1);
    expect(one.stepTime(1, 5)).toBe(1);
    expect(one.distanceAt(1)).toBe(0);
    expect(one.tangentAt(1)).toEqual([0, 1, 0]);
  });
});
