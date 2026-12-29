/**
 * Unified InputManager normalizing Keyboard + Browser Gamepad API (Xbox first) (M3.2).
 * Supports deadzone, DJI-style EXP curves, Stick Modes (Mode 1/2/3), edge-triggered
 * action buttons, and safe dual-rumble haptic feedback.
 */

import type { StickMode } from "../api/types";
import { clamp, sanitizeFinite } from "./cameraMath";
import type { FlightControlInput } from "./flightPhysics";

export interface InputConfig {
  stickMode: StickMode;
  deadzone: number; // [0.0, 0.35]
  expo: number; // [0.0, 0.8]
}

export interface DiscreteActions {
  inspect360: boolean;
  hoverBrake: boolean;
  reset: boolean;
  rth: boolean;
  cycleCamera: boolean;
  cycleMode: boolean;
  toggleCourse: boolean;
  toggleHitboxes: boolean;
}

export type ControllerProfile = "ps5" | "xbox" | "generic";

export interface GamepadSnapshot {
  connected: boolean;
  id: string | null;
  profile: ControllerProfile;
  axes: [number, number, number, number]; // raw [LX, LY, RX, RY]
}

export interface PolledInput {
  flight: FlightControlInput;
  actions: DiscreteActions;
  gamepad: GamepadSnapshot;
}

export interface GamepadLike {
  id: string;
  mapping?: string;
  connected: boolean;
  axes: readonly number[];
  buttons: ReadonlyArray<{ pressed: boolean; value?: number }>;
  vibrationActuator?: {
    playEffect?: (
      type: string,
      params: { duration: number; strongMagnitude: number; weakMagnitude: number }
    ) => Promise<unknown>;
  };
}

export function detectControllerProfile(id: string | null | undefined): ControllerProfile {
  const s = (id ?? "").toLowerCase();
  if (s.includes("dualsense") || s.includes("054c") || s.includes("0ce6") || s.includes("playstation") || s.includes("wireless controller")) {
    return "ps5";
  }
  if (s.includes("xbox") || s.includes("045e") || s.includes("xinput")) {
    return "xbox";
  }
  return "generic";
}

export const DEFAULT_INPUT_CONFIG: InputConfig = {
  stickMode: "mode2",
  deadzone: 0.12,
  expo: 0.35,
};

const EMPTY_ACTIONS: DiscreteActions = {
  inspect360: false,
  hoverBrake: false,
  reset: false,
  rth: false,
  cycleCamera: false,
  cycleMode: false,
  toggleCourse: false,
  toggleHitboxes: false,
};

export function applyDeadzoneAndExpo(raw: number, deadzone = 0.12, expo = 0.35): number {
  const v = clamp(sanitizeFinite(raw, 0), -1, 1);
  const dz = clamp(sanitizeFinite(deadzone, 0.12), 0, 0.45);
  const ex = clamp(sanitizeFinite(expo, 0.35), 0, 0.9);
  const absV = Math.abs(v);
  if (absV <= dz) return 0;
  const scaled = (absV - dz) / Math.max(1 - dz, 1e-6);
  const curved = (1 - ex) * scaled + ex * scaled * scaled * scaled;
  return Math.sign(v) * clamp(curved, 0, 1);
}

/**
 * Map normalized stick axes [LX, LY_up, RX, RY_up] into drone channels
 * according to DJI/RC Stick Modes (Mode 2 is global standard).
 */
export function mapSticks(
  lx: number,
  lyUp: number,
  rx: number,
  ryUp: number,
  stickMode: StickMode
): { throttle: number; yawRate: number; forward: number; strafe: number } {
  if (stickMode === "mode1") {
    // Mode 1: Left = Pitch + Yaw, Right = Throttle + Roll/Strafe
    return {
      forward: lyUp,
      yawRate: lx,
      throttle: ryUp,
      strafe: rx,
    };
  }
  if (stickMode === "mode3") {
    // Mode 3: Left = Pitch + Roll/Strafe, Right = Throttle + Yaw
    return {
      forward: lyUp,
      strafe: lx,
      throttle: ryUp,
      yawRate: rx,
    };
  }
  // Mode 2 (default): Left = Throttle + Yaw, Right = Pitch + Roll/Strafe
  return {
    throttle: lyUp,
    yawRate: lx,
    forward: ryUp,
    strafe: rx,
  };
}

export function pollGamepadState(
  gp: GamepadLike | null | undefined,
  prevButtons: boolean[],
  config: InputConfig,
  xHoldMs: { value: number },
  dtS: number
): {
  flight: FlightControlInput;
  actions: DiscreteActions;
  nextButtons: boolean[];
  snapshot: GamepadSnapshot;
} {
  if (!gp || !gp.connected) {
    xHoldMs.value = 0;
    return {
      flight: { throttle: 0, strafe: 0, forward: 0, yawRate: 0, boost: 0, precision: 0 },
      actions: { ...EMPTY_ACTIONS },
      nextButtons: [],
      snapshot: { connected: false, id: null, profile: "generic", axes: [0, 0, 0, 0] },
    };
  }

  const profile = detectControllerProfile(gp.id);
  const isRawDualSense = profile === "ps5" && gp.mapping !== undefined && gp.mapping !== "standard";

  const rawLx = gp.axes[0] ?? 0;
  const rawLy = gp.axes[1] ?? 0;
  const rawRx = gp.axes[2] ?? 0;
  // Raw DirectInput DualSense puts RY on axes[5] and L2/R2 on axes[3]/axes[4] in [-1, 1]
  const rawRy = isRawDualSense && gp.axes.length >= 6 ? (gp.axes[5] ?? 0) : (gp.axes[3] ?? 0);

  const lx = applyDeadzoneAndExpo(rawLx, config.deadzone, config.expo);
  // Standard Gamepad Y-axis is -1 = up, +1 = down -> invert to +1 = up
  const lyUp = applyDeadzoneAndExpo(-rawLy, config.deadzone, config.expo);
  const rx = applyDeadzoneAndExpo(rawRx, config.deadzone, config.expo);
  const ryUp = applyDeadzoneAndExpo(-rawRy, config.deadzone, config.expo);

  const mapped = mapSticks(lx, lyUp, rx, ryUp, config.stickMode);
  const lt = isRawDualSense && gp.axes.length >= 5
    ? clamp(((gp.axes[3] ?? -1) + 1) * 0.5, 0, 1)
    : clamp(gp.buttons[6]?.value ?? (gp.buttons[6]?.pressed ? 1 : 0), 0, 1);
  const rt = isRawDualSense && gp.axes.length >= 5
    ? clamp(((gp.axes[4] ?? -1) + 1) * 0.5, 0, 1)
    : clamp(gp.buttons[7]?.value ?? (gp.buttons[7]?.pressed ? 1 : 0), 0, 1);

  const curButtons = gp.buttons.map((b) => Boolean(b?.pressed));
  const rising = (idx: number) => Boolean(curButtons[idx] && !prevButtons[idx]);

  // Raw DirectInput DualSense swaps Square(0)/Cross(1)/Circle(2) vs Standard(Cross=0,Circle=1,Square=2)
  const idxCross = isRawDualSense ? 1 : 0;
  const idxCircle = isRawDualSense ? 2 : 1;
  const idxSquare = isRawDualSense ? 0 : 2;
  const idxTriangle = 3;
  void xHoldMs;
  void dtS;

  return {
    flight: {
      ...mapped,
      boost: rt,
      precision: lt,
    },
    actions: {
      inspect360: rising(idxCross), // Cross / A: toggle 360° view / flight
      hoverBrake: rising(idxCircle), // Circle / B: hover brake
      reset: rising(idxSquare), // Square / X: reset to last checkpoint
      rth: rising(idxTriangle), // Triangle / Y: Return to Home (RTH)
      cycleCamera: rising(5), // R1 / RB: cycle camera view
      cycleMode: rising(4), // L1 / LB: cycle flight mode
      toggleCourse: rising(9), // Options / Menu: toggle course
      toggleHitboxes: rising(8), // Create / View: toggle hitboxes
    },
    nextButtons: curButtons,
    snapshot: {
      connected: true,
      id: gp.id || (profile === "ps5" ? "PS5 DualSense" : "Gamepad"),
      profile,
      axes: [rawLx, -rawLy, rawRx, -rawRy],
    },
  };
}

export class InputManager {
  private keys = new Set<string>();
  private queuedActions: DiscreteActions = { ...EMPTY_ACTIONS };
  private prevGamepadButtons: boolean[] = [];
  private xHoldMs = { value: 0 };
  private config: InputConfig;

  constructor(config?: Partial<InputConfig>) {
    this.config = { ...DEFAULT_INPUT_CONFIG, ...config };
  }

  public setConfig(patch: Partial<InputConfig>): void {
    this.config = { ...this.config, ...patch };
  }

  public getConfig(): InputConfig {
    return this.config;
  }

  public onKeyDown(code: string, repeat = false): void {
    this.keys.add(code);
    if (repeat) return;
    if (code === "KeyV") this.queuedActions.inspect360 = true;
    if (code === "KeyB") this.queuedActions.hoverBrake = true;
    if (code === "KeyH") this.queuedActions.rth = true;
    if (code === "KeyX") this.queuedActions.reset = true;
    if (code === "KeyC") this.queuedActions.cycleCamera = true;
    if (code === "KeyN") this.queuedActions.cycleMode = true;
  }

  public onKeyUp(code: string): void {
    this.keys.delete(code);
  }

  public clearKeys(): void {
    this.keys.clear();
  }

  public poll(dtS: number): PolledInput {
    const kForward =
      (this.keys.has("KeyW") || this.keys.has("ArrowUp") ? 1 : 0) -
      (this.keys.has("KeyS") || this.keys.has("ArrowDown") ? 1 : 0);
    const kStrafe =
      (this.keys.has("KeyD") || this.keys.has("ArrowRight") ? 1 : 0) -
      (this.keys.has("KeyA") || this.keys.has("ArrowLeft") ? 1 : 0);
    const kYaw = (this.keys.has("KeyE") ? 1 : 0) - (this.keys.has("KeyQ") ? 1 : 0);
    const kThrottle =
      (this.keys.has("Space") || this.keys.has("KeyR") ? 1 : 0) -
      (this.keys.has("ControlLeft") || this.keys.has("KeyF") ? 1 : 0);
    const kBoost = this.keys.has("ShiftLeft") || this.keys.has("ShiftRight") ? 1 : 0;

    let activeGp: GamepadLike | null = null;
    if (typeof navigator !== "undefined" && typeof navigator.getGamepads === "function") {
      const pads = navigator.getGamepads();
      for (const p of pads) {
        if (p && p.connected) {
          activeGp = p as unknown as GamepadLike;
          break;
        }
      }
    }

    const gpRes = pollGamepadState(
      activeGp,
      this.prevGamepadButtons,
      this.config,
      this.xHoldMs,
      dtS
    );
    this.prevGamepadButtons = gpRes.nextButtons;

    const actions: DiscreteActions = {
      inspect360: this.queuedActions.inspect360 || gpRes.actions.inspect360,
      hoverBrake: this.queuedActions.hoverBrake || gpRes.actions.hoverBrake,
      reset: this.queuedActions.reset || gpRes.actions.reset,
      rth: this.queuedActions.rth || gpRes.actions.rth,
      cycleCamera: this.queuedActions.cycleCamera || gpRes.actions.cycleCamera,
      cycleMode: this.queuedActions.cycleMode || gpRes.actions.cycleMode,
      toggleCourse: this.queuedActions.toggleCourse || gpRes.actions.toggleCourse,
      toggleHitboxes: this.queuedActions.toggleHitboxes || gpRes.actions.toggleHitboxes,
    };
    this.queuedActions = { ...EMPTY_ACTIONS };

    return {
      flight: {
        throttle: clamp(kThrottle + gpRes.flight.throttle, -1, 1),
        strafe: clamp(kStrafe + gpRes.flight.strafe, -1, 1),
        forward: clamp(kForward + gpRes.flight.forward, -1, 1),
        yawRate: clamp(kYaw + gpRes.flight.yawRate, -1, 1),
        boost: clamp(kBoost + gpRes.flight.boost, 0, 1),
        precision: gpRes.flight.precision,
      },
      actions,
      gamepad: gpRes.snapshot,
    };
  }

  public rumble(intensity = 0.5, durationMs = 120): void {
    if (typeof navigator === "undefined" || typeof navigator.getGamepads !== "function") return;
    const pads = navigator.getGamepads();
    for (const p of pads) {
      if (p && p.connected) {
        const gp = p as unknown as GamepadLike;
        void gp.vibrationActuator?.playEffect?.("dual-rumble", {
          duration: durationMs,
          strongMagnitude: clamp(intensity, 0, 1),
          weakMagnitude: clamp(intensity * 0.7, 0, 1),
        });
        break;
      }
    }
  }
}
