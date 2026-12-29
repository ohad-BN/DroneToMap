import { describe, expect, it } from "vitest";
import type { PathJson } from "../../api/types";
import {
  chaseViewmat,
  clipSegmentToNearPlane,
  det3,
  dollyFreeCamera,
  freeCameraFromViewmat,
  lookAtW2C,
  losViewmat,
  moveFreeCamera,
  projectWorldPointToScreen,
  quatApplyBodyRates,
  quatFromYawPitchRoll,
  rotateFreeCamera,
  viewmatFromFreeCamera,
  viewmatFromPose,
  yawPitchRollFromQuat,
  type Mat4,
} from "../cameraMath";
import { slerpWxyz, TrajectoryController, type QuatWxyz } from "../trajectory";

function expectOrthonormalRightHanded(m: Mat4): void {
  expect(det3(m)).toBeCloseTo(1, 5);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      const dot = m[i][0] * m[j][0] + m[i][1] * m[j][1] + m[i][2] * m[j][2];
      expect(dot).toBeCloseTo(i === j ? 1 : 0, 5);
    }
  }
}

const SAMPLE_PATH: PathJson = {
  schema_version: "1.0",
  frame_count: 5,
  duration_s: 4.0,
  total_length_m: 8.0,
  frames: [
    { frame_idx: 0, t_s: 10, pos: [0, 0, 2], quat_wxyz: [1, 0, 0, 0] },
    { frame_idx: 1, t_s: 11, pos: [0, 2, 2], quat_wxyz: [1, 0, 0, 0] },
    { frame_idx: 2, t_s: 12, pos: [0, 4, 2], quat_wxyz: [0.9238795, 0, 0, 0.3826834] },
    { frame_idx: 3, t_s: 13, pos: [0, 6, 2], quat_wxyz: [0.7071068, 0, 0, 0.7071068] },
    { frame_idx: 4, t_s: 14, pos: [0, 8, 2], quat_wxyz: [0.7071068, 0, 0, 0.7071068] },
  ],
};

describe("cameraMath (L2 geometric invariants)", () => {
  it("lookAtW2C produces orthonormal right-handed rotation incl. vertical fallback", () => {
    expectOrthonormalRightHanded(lookAtW2C([1, -2, 3], [5, 7, 1]));
    expectOrthonormalRightHanded(lookAtW2C([0, 0, 0], [0, 0, 10])); // straight up
    expectOrthonormalRightHanded(lookAtW2C([0, 0, 10], [0, 0, 0])); // straight down
  });

  it("round-trips freeCamera <-> viewmat with zero jump", () => {
    const cam = { pos: [3.2, -4.5, 2.1] as [number, number, number], yaw: 0.65, pitch: -0.25 };
    const vm = viewmatFromFreeCamera(cam);
    expectOrthonormalRightHanded(vm);
    const back = freeCameraFromViewmat(vm);
    expect(back.pos[0]).toBeCloseTo(cam.pos[0], 4);
    expect(back.pos[1]).toBeCloseTo(cam.pos[1], 4);
    expect(back.pos[2]).toBeCloseTo(cam.pos[2], 4);
    expect(back.yaw).toBeCloseTo(cam.yaw, 4);
    expect(back.pitch).toBeCloseTo(cam.pitch, 4);
  });

  it("clamps pitch and guards against NaN/Infinity rotation & movement", () => {
    const base = { pos: [0, 0, 1.5] as [number, number, number], yaw: 0, pitch: 0 };
    const tooHigh = rotateFreeCamera(base, Number.NaN, 10);
    expect(Number.isFinite(tooHigh.yaw)).toBe(true);
    expect(tooHigh.pitch).toBeLessThanOrEqual((85 * Math.PI) / 180 + 1e-6);

    const tooLow = rotateFreeCamera(base, Number.POSITIVE_INFINITY, -10);
    expect(tooLow.pitch).toBeGreaterThanOrEqual(-(85 * Math.PI) / 180 - 1e-6);

    const vm = viewmatFromFreeCamera(tooHigh);
    for (const row of vm) {
      for (const v of row) {
        expect(Number.isFinite(v)).toBe(true);
      }
    }
  });

  it("moves forward, right, up and applies sprint multiplier", () => {
    const cam = { pos: [0, 0, 2] as [number, number, number], yaw: 0, pitch: 0 };
    const fwd = moveFreeCamera(cam, { forward: 1, right: 0, up: 0 }, 0.1, 4.0);
    expect(fwd.pos[1]).toBeCloseTo(0.4, 5);
    const sprint = moveFreeCamera(cam, { forward: 1, right: 0, up: 0, sprint: true }, 0.1, 4.0);
    expect(sprint.pos[1]).toBeCloseTo(0.4 * 2.6, 5);
    const right = moveFreeCamera(cam, { forward: 0, right: 1, up: 0 }, 0.1, 4.0);
    expect(right.pos[0]).toBeCloseTo(0.4, 5);
    const up = moveFreeCamera(cam, { forward: 0, right: 0, up: 1 }, 0.1, 4.0);
    expect(up.pos[2]).toBeCloseTo(2.4, 5);
    const dol = dollyFreeCamera(cam, 2.5);
    expect(dol.pos[1]).toBeCloseTo(2.5, 5);
  });

  it("projects optical axis point to screen center and clips behind-camera segments", () => {
    const vm = lookAtW2C([0, 0, 2], [0, 10, 2]);
    const center = projectWorldPointToScreen([0, 6, 2], vm, 1280, 720, 70);
    expect(center.visible).toBe(true);
    expect(center.x).toBeCloseTo(640, 3);
    expect(center.y).toBeCloseTo(360, 3);

    const behind = projectWorldPointToScreen([0, -5, 2], vm, 1280, 720, 70);
    expect(behind.visible).toBe(false);

    const clipped = clipSegmentToNearPlane([0, 0, -2], [0, 0, 2], 0.1);
    expect(clipped).not.toBeNull();
    expect(clipped![0][2]).toBeCloseTo(0.1, 6);
    expect(clipped![1][2]).toBeCloseTo(2, 6);
    expect(clipSegmentToNearPlane([0, 0, -5], [0, 0, -1], 0.1)).toBeNull();
  });
});

describe("TrajectoryController & SLERP (L2 playback invariants)", () => {
  it("SLERP maintains unit norm and takes shortest arc for antipodal quats", () => {
    const q0: QuatWxyz = [1, 0, 0, 0];
    const q1Neg: QuatWxyz = [-0.7071068, 0, 0, -0.7071068];
    const mid = slerpWxyz(q0, q1Neg, 0.5);
    const norm = Math.hypot(mid[0], mid[1], mid[2], mid[3]);
    expect(norm).toBeCloseTo(1, 5);
    expect(Math.abs(mid[0])).toBeGreaterThan(0.9); // short 22.5 deg arc, not 157.5 deg
  });

  it("supports forward, reverse, variable speed, loop wrap and clamping", () => {
    const tc = new TrajectoryController(SAMPLE_PATH);
    expect(tc.tStart).toBe(10);
    expect(tc.tEnd).toBe(14);
    expect(tc.durationS).toBe(4);
    expect(tc.totalLengthM).toBeCloseTo(8, 5);

    expect(tc.stepTime(10, 0.5, { speed: 2, reverse: false, loop: true })).toBeCloseTo(11, 5);
    expect(tc.stepTime(10.2, 0.5, { speed: 1, reverse: true, loop: true })).toBeCloseTo(13.7, 5);
    expect(tc.stepTime(13.8, 1.0, { speed: 4, reverse: false, loop: false })).toBe(14);
    expect(tc.stepTime(10.2, 1.0, { speed: 4, reverse: true, loop: false })).toBe(10);
  });

  it("opens strictly on flight path and emits valid fpv/chase/overview poses", () => {
    const tc = new TrajectoryController(SAMPLE_PATH);
    const fpv = tc.poseAt(tc.tStart, "fpv");
    expect(fpv.eye).toEqual([0, 0, 2]);
    expectOrthonormalRightHanded(fpv.viewmat);

    const chase = tc.poseAt(12, "chase");
    expect(chase.eye[1]).toBeLessThan(chase.dronePos[1]);
    expect(chase.eye[2]).toBeGreaterThan(chase.dronePos[2]);
    expectOrthonormalRightHanded(chase.viewmat);

    const over = tc.poseAt(12, "overview");
    expect(over.eye[2]).toBeGreaterThan(4);
    expectOrthonormalRightHanded(over.viewmat);

    expect(tc.distanceAt(12)).toBeCloseTo(4, 5);
  });
});

describe("M3.2 3-Axis Quaternion Attitude & Simulator Views (L2)", () => {
  it("quatFromYawPitchRoll & viewmatFromPose preserve orthonormal det(R) === +1", () => {
    for (const [y, p, r] of [
      [0, 0, 0],
      [1.2, 0.35, -0.4],
      [-2.1, -0.8, 0.9],
    ]) {
      const q = quatFromYawPitchRoll(y, p, r);
      expect(Math.hypot(...q)).toBeCloseTo(1, 5);
      const vm = viewmatFromPose([4, -3, 2.5], q);
      expectOrthonormalRightHanded(vm);
      const back = yawPitchRollFromQuat(q);
      expect(back.yaw).toBeCloseTo(y, 3);
      expect(back.pitch).toBeCloseTo(p, 3);
    }
  });

  it("quatApplyBodyRates passes +/-90 deg pitch without gimbal lock", () => {
    let q = quatFromYawPitchRoll(0, 0, 0);
    for (let i = 0; i < 120; i++) {
      q = quatApplyBodyRates(q, 0.4, 2.0, 0.3, 1 / 60);
    }
    expect(Math.hypot(...q)).toBeCloseTo(1, 5);
    const vm = viewmatFromPose([0, 0, 5], q);
    expectOrthonormalRightHanded(vm);
    for (const row of vm) {
      for (const v of row) expect(Number.isFinite(v)).toBe(true);
    }
  });

  it("chaseViewmat and losViewmat remain valid including vertical singularity", () => {
    const q = quatFromYawPitchRoll(0.5, 0.1, -0.2);
    expectOrthonormalRightHanded(chaseViewmat([2, 3, 4], q));
    expectOrthonormalRightHanded(losViewmat([0, 0, 1], [5, 6, 4]));
    expectOrthonormalRightHanded(losViewmat([0, 0, 1], [0, 0, 15]));
  });
});
