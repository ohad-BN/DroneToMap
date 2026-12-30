import { describe, expect, it } from "vitest";
import {
  computeGroundEffectFactor,
  createSimState,
  FlightPhysicsEngine,
  type FlightControlInput,
} from "../flightPhysics";

const ZERO_IN: FlightControlInput = {
  throttle: 0,
  strafe: 0,
  forward: 0,
  yawRate: 0,
  boost: 0,
  precision: 0,
};

describe("FlightPhysicsEngine 6DOF Motorics (M3.7)", () => {
  it("N mode tilts, accelerates, turns yaw, and settles smoothly on release", () => {
    const eng = new FlightPhysicsEngine(createSimState([0, 0, 2], 0, "N"));
    for (let i = 0; i < 60; i++) {
      eng.step({ ...ZERO_IN, forward: 1, yawRate: 0.5 }, 1 / 60);
    }
    const moving = eng.getState();
    expect(moving.speedMps).toBeGreaterThan(1.5);
    expect(moving.yaw).toBeGreaterThan(0.5);

    for (let i = 0; i < 180; i++) {
      eng.step(ZERO_IN, 1 / 60);
    }
    const hovered = eng.getState();
    expect(hovered.speedMps).toBeLessThan(0.25);
    expect(Math.abs(hovered.pitch)).toBeLessThan(0.05);
    expect(Math.abs(hovered.roll)).toBeLessThan(0.05);
  });

  it("S mode reaches higher top speed and banks roll when strafing", () => {
    const eng = new FlightPhysicsEngine(createSimState([0, 0, 2], 0, "S"));
    for (let i = 0; i < 120; i++) {
      eng.step({ ...ZERO_IN, strafe: 1 }, 1 / 60);
    }
    const st = eng.getState();
    expect(st.speedMps).toBeGreaterThan(6.0);
    expect(st.roll).toBeGreaterThan(0.3);
  });

  it("M (Acro) mode exhibits ESC motor lag and integrates 6DOF body rates", () => {
    const eng = new FlightPhysicsEngine(createSimState([0, 0, 10], 0, "M"));
    // Step 1 frame with full throttle -> motorOmega lags behind command (tau_m = 0.03s)
    eng.step({ ...ZERO_IN, throttle: 1, strafe: 1 }, 1 / 60);
    const early = eng.getState();
    expect(early.motorOmega[0]).toBeLessThan(1.48);

    for (let i = 0; i < 30; i++) {
      eng.step({ ...ZERO_IN, strafe: 1, throttle: 0.2 }, 1 / 60);
    }
    const rolled = eng.getState();
    const norm = Math.hypot(...rolled.quatWxyz);
    expect(norm).toBeCloseTo(1, 5);
    expect(Math.abs(rolled.roll)).toBeGreaterThan(0.5);
  });

  it("models Bramwell ground effect cushion close to floor", () => {
    expect(computeGroundEffectFactor(0.05)).toBeGreaterThan(1.05);
    expect(computeGroundEffectFactor(2.0)).toBe(1.0);
  });

  it("RTH flies back to homePos and cancels immediately on stick input", () => {
    const eng = new FlightPhysicsEngine(createSimState([0, 0, 2], 0, "N"));
    eng.resetToPose([10, 0, 2], 0);
    eng.triggerRTH();
    expect(eng.getState().rthActive).toBe(true);

    eng.step({ ...ZERO_IN, forward: 0.8 }, 1 / 60);
    expect(eng.getState().rthActive).toBe(false);

    eng.triggerRTH();
    for (let i = 0; i < 600; i++) {
      eng.step(ZERO_IN, 1 / 60);
    }
    expect(eng.getState().distHomeM).toBeLessThan(0.5);
  });

  it("runs 200 Hz rigid-body motorics within frame budget (L3)", () => {
    const eng = new FlightPhysicsEngine(createSimState([0, 0, 2], 0, "S"));
    // The fastest of a few tries: a busy computer only ever makes one slower.
    const tries = Array.from({ length: 5 }, () => {
      const t0 = performance.now();
      for (let i = 0; i < 300; i++) {
        eng.step({ ...ZERO_IN, forward: 0.7, yawRate: 0.3 }, 1 / 60);
      }
      return performance.now() - t0;
    });
    expect(Math.min(...tries)).toBeLessThan(35);
  });

  it("accumulates peak contacts across substeps and clears on clean flight or reset (M4.1)", () => {
    const eng = new FlightPhysicsEngine(createSimState([0, 0, 2], 0, "N"));
    let call = 0;
    const hitRes = eng.step(ZERO_IN, 0.02, (p0, _p1, v) => {
      call += 1;
      if (call === 1) {
        return {
          pos: p0,
          vel: v,
          hit: true,
          contacts: [
            {
              pointEnu: [0, 1, 2],
              normalEnu: [0, -1, 0],
              impactSpeedMps: 1.9,
              penetrationM: 0.04,
              source: "voxel",
              surfaceClass: "wall",
            },
          ],
        };
      }
      if (call === 2) {
        return {
          pos: p0,
          vel: v,
          hit: true,
          contacts: [
            {
              pointEnu: [0, 1, 2],
              normalEnu: [0, -1, 0],
              impactSpeedMps: 0.3,
              penetrationM: 0.01,
              source: "voxel",
              surfaceClass: "wall",
            },
          ],
        };
      }
      return { pos: p0, vel: v, hit: false, contacts: [] };
    });

    expect(hitRes.lastHit).toBe(true);
    expect(hitRes.lastContacts).toHaveLength(1);
    expect(hitRes.lastContacts[0].impactSpeedMps).toBeCloseTo(1.9, 5);

    const cleanRes = eng.step(ZERO_IN, 1 / 60);
    expect(cleanRes.lastHit).toBe(false);
    expect(cleanRes.lastContacts).toHaveLength(0);

    eng.resetToHome();
    expect(eng.getState().lastContacts).toHaveLength(0);
    eng.resetToPose([1, 2, 3], 0);
    expect(eng.getState().lastContacts).toHaveLength(0);
  });
});
