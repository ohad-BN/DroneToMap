import { describe, expect, it } from "vitest";
import {
  applyDeadzoneAndExpo,
  DEFAULT_INPUT_CONFIG,
  mapSticks,
  pollGamepadState,
  type GamepadLike,
} from "../inputManager";

describe("InputManager & Xbox Gamepad mapping (M3.2)", () => {
  it("applies symmetric deadzone and monotonic EXP curve", () => {
    expect(applyDeadzoneAndExpo(0.11, 0.12, 0.35)).toBe(0);
    expect(applyDeadzoneAndExpo(-0.11, 0.12, 0.35)).toBe(0);
    const low = applyDeadzoneAndExpo(0.35, 0.12, 0.35);
    const high = applyDeadzoneAndExpo(0.85, 0.12, 0.35);
    expect(low).toBeGreaterThan(0);
    expect(high).toBeGreaterThan(low);
    expect(applyDeadzoneAndExpo(-0.85, 0.12, 0.35)).toBeCloseTo(-high, 6);
    expect(applyDeadzoneAndExpo(1.0, 0.12, 0.35)).toBeCloseTo(1, 6);
  });

  it("maps Mode 2 (std), Mode 1, and Mode 3 stick layouts accurately", () => {
    const m2 = mapSticks(0.2, 0.4, 0.6, 0.8, "mode2");
    expect(m2).toEqual({ yawRate: 0.2, throttle: 0.4, strafe: 0.6, forward: 0.8 });

    const m1 = mapSticks(0.2, 0.4, 0.6, 0.8, "mode1");
    expect(m1).toEqual({ yawRate: 0.2, forward: 0.4, strafe: 0.6, throttle: 0.8 });

    const m3 = mapSticks(0.2, 0.4, 0.6, 0.8, "mode3");
    expect(m3).toEqual({ strafe: 0.2, forward: 0.4, yawRate: 0.6, throttle: 0.8 });
  });

  it("emits rising-edge Xbox buttons (A/B/Y/LB) and X tap vs hold RTH", () => {
    const mkPad = (pressed: number[]): GamepadLike => ({
      id: "Xbox Wireless Controller",
      connected: true,
      axes: [0, -0.5, 0.5, 0],
      buttons: Array.from({ length: 12 }, (_, idx) => ({
        pressed: pressed.includes(idx),
        value: pressed.includes(idx) ? 1 : 0,
      })),
    });

    const hold = { value: 0 };
    const r1 = pollGamepadState(mkPad([0, 1]), [], DEFAULT_INPUT_CONFIG, hold, 0.016);
    expect(r1.actions.inspect360).toBe(true); // A rising
    expect(r1.actions.hoverBrake).toBe(true); // B rising
    expect(r1.flight.throttle).toBeGreaterThan(0);

    // Holding A/B does not re-trigger
    const r2 = pollGamepadState(mkPad([0, 1]), r1.nextButtons, DEFAULT_INPUT_CONFIG, hold, 0.016);
    expect(r2.actions.inspect360).toBe(false);
    expect(r2.actions.hoverBrake).toBe(false);

    // Tap X (idx 2) -> reset on release
    const r3 = pollGamepadState(mkPad([2]), r2.nextButtons, DEFAULT_INPUT_CONFIG, hold, 0.1);
    expect(r3.actions.rth).toBe(false);
    const r4 = pollGamepadState(mkPad([]), r3.nextButtons, DEFAULT_INPUT_CONFIG, hold, 0.016);
    expect(r4.actions.reset).toBe(true);

    // Hold X >= 550ms -> RTH
    let prev = r4.nextButtons;
    let rthFired = false;
    for (let i = 0; i < 40; i++) {
      const step = pollGamepadState(mkPad([2]), prev, DEFAULT_INPUT_CONFIG, hold, 0.02);
      prev = step.nextButtons;
      if (step.actions.rth) rthFired = true;
    }
    expect(rthFired).toBe(true);
  });
});
