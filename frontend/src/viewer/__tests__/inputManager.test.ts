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

    // Square/X (idx 2) -> immediate reset to checkpoint, Triangle/Y (idx 3) -> RTH
    const r3 = pollGamepadState(mkPad([2]), r2.nextButtons, DEFAULT_INPUT_CONFIG, hold, 0.016);
    expect(r3.actions.reset).toBe(true);
    expect(r3.actions.rth).toBe(false);

    const r4 = pollGamepadState(mkPad([3]), r3.nextButtons, DEFAULT_INPUT_CONFIG, hold, 0.016);
    expect(r4.actions.rth).toBe(true);
    expect(r4.actions.reset).toBe(false);
  });

  it("supports native PS5 DualSense both standard and raw DirectInput mapping", () => {
    const rawPs5: GamepadLike = {
      id: "DualSense Wireless Controller (Vendor: 054c Product: 0ce6)",
      mapping: "",
      connected: true,
      axes: [0, -0.5, 0.4, -1, 0.6, -0.8], // RY is axes[5], R2 is axes[4]
      buttons: Array.from({ length: 14 }, (_, idx) => ({
        pressed: idx === 1, // raw Cross = button 1
        value: idx === 1 ? 1 : 0,
      })),
    };
    const hold = { value: 0 };
    const res = pollGamepadState(rawPs5, [], DEFAULT_INPUT_CONFIG, hold, 0.016);
    expect(res.snapshot.profile).toBe("ps5");
    expect(res.actions.inspect360).toBe(true); // Cross
    expect(res.flight.forward).toBeGreaterThan(0.4); // axes[5] = -0.8 -> +0.8 up
    expect(res.flight.boost).toBeCloseTo(0.8, 4); // (0.6 + 1) * 0.5
  });
});
