/**
 * Researched 200 Hz 6DOF Quadcopter Flight Dynamics & Motorics Engine (M3.7).
 *
 * Models:
 *   1. First-order ESC + brushless motor lag (tau_m = 0.030 s) & quadratic thrust (f ~ omega^2)
 *   2. 6DOF rigid-body Newton-Euler equations with inertia tensor J & gyroscopic coupling
 *   3. Quadratic parasitic + rotor induced drag
 *   4. Bramwell empirical Ground Effect cushion (h <= 4 * R_prop)
 *   5. Cascaded PID rate/attitude controller (N/S self-level + alt-hold; M Acro direct rate)
 *   6. Fine hover micro-motorics (smooth expo & micro-damping near zero velocity)
 */

import type { FlightMode, HitboxItem } from "../api/types";
import {
  clamp,
  quatApplyBodyRates,
  quatFromYawPitchRoll,
  quatNormalize,
  quatRotateVec,
  sanitizeFinite,
  vecAdd,
  vecNorm,
  vecScale,
  vecSub,
  yawPitchRollFromQuat,
  type Quat4,
  type Vec3,
} from "./cameraMath";

export interface FlightControlInput {
  throttle: number; // [-1, 1] (+ up)
  strafe: number; // [-1, 1] (+ right / roll right)
  forward: number; // [-1, 1] (+ forward / pitch forward)
  yawRate: number; // [-1, 1] (+ turn right / clockwise)
  boost: number; // [0, 1]
  precision: number; // [0, 1]
}

export type ContactSource = "voxel" | "hitbox";
export type SurfaceClass = "wall" | "floor" | "ceiling" | "object";

export interface ContactInfo {
  pointEnu: Vec3;
  normalEnu: Vec3;
  impactSpeedMps: number;
  penetrationM: number;
  source: ContactSource;
  surfaceClass: SurfaceClass;
  targetId?: string;
  targetLabel?: string;
  targetKind?: HitboxItem["kind"];
}

export interface ContactResult {
  pos: Vec3;
  vel: Vec3;
  hit: boolean;
  contacts?: ContactInfo[];
}

export function contactDedupKey(c: ContactInfo): string {
  return `${c.source}|${c.surfaceClass}|${c.targetId ?? ""}`;
}

export function mergeContactLists(
  base: ContactInfo[],
  incoming: ContactInfo[]
): ContactInfo[] {
  if (incoming.length === 0) return base;
  if (base.length === 0) return [...incoming];
  const byKey = new Map<string, ContactInfo>();
  for (const c of base) {
    byKey.set(contactDedupKey(c), c);
  }
  for (const c of incoming) {
    const key = contactDedupKey(c);
    const prev = byKey.get(key);
    if (
      !prev ||
      c.impactSpeedMps > prev.impactSpeedMps ||
      (c.impactSpeedMps === prev.impactSpeedMps && c.penetrationM > prev.penetrationM)
    ) {
      byKey.set(key, c);
    }
  }
  return Array.from(byKey.values());
}

export type CollisionResolver = (
  prevPos: Vec3,
  nextPos: Vec3,
  vel: Vec3,
  radiusM: number
) => ContactResult;

export interface SimConfig {
  speedScale: number; // [0.5, 2.0]
  bankingEnabled: boolean;
  droneRadiusM: number;
}

export interface SimState {
  pos: Vec3;
  vel: Vec3;
  bodyOmega: Vec3; // [rollRate, pitchRate, yawRate] rad/s
  motorOmega: [number, number, number, number]; // normalized rotor speeds (1.0 = hover)
  quatWxyz: Quat4;
  yaw: number;
  pitch: number;
  roll: number;
  mode: FlightMode;
  rthActive: boolean;
  hoverBraking: boolean;
  homePos: Vec3;
  homeQuat: Quat4;
  throttlePct: number;
  speedMps: number;
  vertSpeedMps: number;
  distHomeM: number;
  groundEffectFactor: number;
  lastHit: boolean;
  lastContacts: ContactInfo[];
}

const DEFAULT_CONFIG: SimConfig = {
  speedScale: 1.0,
  bankingEnabled: true,
  droneRadiusM: 0.35,
};

// DJI Avata-class 450g cinewhoop / 3" FPV quadcopter constants
const MASS_KG = 0.45;
const GRAVITY_MPS2 = 9.81;
const HOVER_THRUST_N = MASS_KG * GRAVITY_MPS2;
const MOTOR_TAU_S = 0.030; // 30ms ESC + rotor spin-up time constant
const ROTOR_RADIUS_M = 0.065;
const J_DIAG: Vec3 = [0.0022, 0.0022, 0.0038]; // inertia [Jx, Jy, Jz] kg*m^2
const MAX_SUBSTEP_S = 0.005; // 200 Hz rigid-body loop
const MAX_DT_S = 0.05;

export function createSimState(
  homePos: Vec3 = [0, 0, 1.5],
  homeYaw = 0,
  mode: FlightMode = "N"
): SimState {
  const cleanPos: Vec3 = [
    sanitizeFinite(homePos[0], 0),
    sanitizeFinite(homePos[1], 0),
    sanitizeFinite(homePos[2], 1.5),
  ];
  const yaw = sanitizeFinite(homeYaw, 0);
  const q = quatFromYawPitchRoll(yaw, 0, 0);
  return {
    pos: [...cleanPos] as Vec3,
    vel: [0, 0, 0],
    bodyOmega: [0, 0, 0],
    motorOmega: [1, 1, 1, 1],
    quatWxyz: q,
    yaw,
    pitch: 0,
    roll: 0,
    mode,
    rthActive: false,
    hoverBraking: false,
    homePos: [...cleanPos] as Vec3,
    homeQuat: q,
    throttlePct: 50,
    speedMps: 0,
    vertSpeedMps: 0,
    distHomeM: 0,
    groundEffectFactor: 1.0,
    lastHit: false,
    lastContacts: [],
  };
}

function approach(current: number, target: number, maxDelta: number): number {
  const diff = target - current;
  if (Math.abs(diff) <= maxDelta) return target;
  return current + Math.sign(diff) * maxDelta;
}

export function computeGroundEffectFactor(aglM: number): number {
  if (!Number.isFinite(aglM) || aglM <= 0.03) return 1.0;
  if (aglM >= 4.0 * ROTOR_RADIUS_M) return 1.0;
  const ratio = ROTOR_RADIUS_M / (4.0 * aglM);
  return clamp(1.0 / Math.max(1.0 - ratio * ratio, 0.5), 1.0, 1.45);
}

export class FlightPhysicsEngine {
  private state: SimState;
  private config: SimConfig;
  private rateIntegral: Vec3 = [0, 0, 0];
  private altHoldZ: number | null = null;

  constructor(initial?: SimState, config?: Partial<SimConfig>) {
    this.state = initial ? { ...initial } : createSimState();
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.altHoldZ = this.state.pos[2];
  }

  public getState(): SimState {
    return this.state;
  }

  public setMode(mode: FlightMode): void {
    const prev = this.state.mode;
    this.state.mode = mode;
    this.rateIntegral = [0, 0, 0];
    if (mode !== "M") {
      this.altHoldZ = this.state.pos[2];
    }
    if (prev === "M" && mode !== "M") {
      const ypr = yawPitchRollFromQuat(this.state.quatWxyz);
      this.state.yaw = ypr.yaw;
      this.state.pitch = clamp(ypr.pitch, -0.45, 0.45);
      this.state.roll = clamp(ypr.roll, -0.45, 0.45);
      this.state.quatWxyz = quatFromYawPitchRoll(this.state.yaw, this.state.pitch, this.state.roll);
      this.state.bodyOmega = [0, 0, 0];
    }
  }

  public updateConfig(patch: Partial<SimConfig>): void {
    this.config = { ...this.config, ...patch };
  }

  public triggerHoverBrake(): void {
    this.state.rthActive = false;
    this.state.hoverBraking = true;
    this.altHoldZ = this.state.pos[2];
  }

  public triggerRTH(): void {
    this.state.hoverBraking = false;
    this.state.rthActive = true;
  }

  public resetToHome(): void {
    this.state = createSimState(
      this.state.homePos,
      yawPitchRollFromQuat(this.state.homeQuat).yaw,
      this.state.mode
    );
    this.rateIntegral = [0, 0, 0];
    this.altHoldZ = this.state.homePos[2];
  }

  public resetToPose(pos: Vec3, yaw = 0): void {
    const q = quatFromYawPitchRoll(yaw, 0, 0);
    this.state = {
      ...this.state,
      pos: [sanitizeFinite(pos[0]), sanitizeFinite(pos[1]), sanitizeFinite(pos[2])],
      vel: [0, 0, 0],
      bodyOmega: [0, 0, 0],
      motorOmega: [1, 1, 1, 1],
      quatWxyz: q,
      yaw: sanitizeFinite(yaw),
      pitch: 0,
      roll: 0,
      rthActive: false,
      hoverBraking: false,
      speedMps: 0,
      vertSpeedMps: 0,
      groundEffectFactor: 1.0,
      lastHit: false,
      lastContacts: [],
    };
    this.rateIntegral = [0, 0, 0];
    this.altHoldZ = this.state.pos[2];
    this.state.distHomeM = vecNorm(vecSub(this.state.pos, this.state.homePos));
  }

  public step(
    rawInput: FlightControlInput,
    dtS: number,
    resolver?: CollisionResolver,
    groundClearanceM?: number
  ): SimState {
    const totalDt = clamp(sanitizeFinite(dtS, 0), 0, MAX_DT_S);
    if (totalDt <= 1e-6) return this.state;

    const stickMag = Math.max(
      Math.abs(rawInput.forward),
      Math.abs(rawInput.strafe),
      Math.abs(rawInput.throttle),
      Math.abs(rawInput.yawRate)
    );
    if (stickMag > 0.15) {
      if (this.state.rthActive) this.state.rthActive = false;
      if (this.state.hoverBraking) this.state.hoverBraking = false;
    }

    const agl = groundClearanceM ?? Math.max(0.05, this.state.pos[2] - (this.state.homePos[2] - 1.2));
    this.state.groundEffectFactor = computeGroundEffectFactor(agl);

    const steps = Math.max(1, Math.ceil(totalDt / MAX_SUBSTEP_S));
    const subDt = totalDt / steps;
    let anyHit = false;
    let frameContacts: ContactInfo[] = [];

    for (let i = 0; i < steps; i++) {
      const subRes = this.stepSub(rawInput, subDt, resolver);
      if (subRes.hit) anyHit = true;
      if (subRes.contacts.length > 0) {
        frameContacts = mergeContactLists(frameContacts, subRes.contacts);
      }
    }

    this.state.lastHit = anyHit;
    this.state.lastContacts = frameContacts;
    this.state.speedMps = Math.hypot(this.state.vel[0], this.state.vel[1]);
    this.state.vertSpeedMps = this.state.vel[2];
    this.state.distHomeM = vecNorm(vecSub(this.state.pos, this.state.homePos));
    return this.state;
  }

  private stepMotorsAndRigidBody(
    thrustCmdNorm: number,
    omegaCmd: Vec3,
    dt: number,
    linDrag: number,
    quadDrag: number
  ): void {
    const s = this.state;
    // Inner 200 Hz PID Rate Controller
    const kp: Vec3 = [0.048, 0.048, 0.036];
    const ki: Vec3 = [0.012, 0.012, 0.008];
    const kd: Vec3 = [0.0018, 0.0018, 0.001];

    const tauCtrl: Vec3 = [0, 0, 0];
    for (let ax = 0; ax < 3; ax++) {
      const err = omegaCmd[ax] - s.bodyOmega[ax];
      this.rateIntegral[ax] = clamp(this.rateIntegral[ax] + err * dt, -0.35, 0.35);
      tauCtrl[ax] = kp[ax] * err + ki[ax] * this.rateIntegral[ax] - kd[ax] * s.bodyOmega[ax];
    }

    // 4-Rotor X-Mixer allocation + first-order ESC motor lag (tau_m = 0.030s)
    const baseU = Math.sqrt(clamp(thrustCmdNorm, 0.04, 2.2));
    const rMix = clamp(tauCtrl[0] * 1.4, -0.35, 0.35);
    const pMix = clamp(tauCtrl[1] * 1.4, -0.35, 0.35);
    const yMix = clamp(tauCtrl[2] * 1.2, -0.25, 0.25);

    const uCmd: [number, number, number, number] = [
      clamp(baseU - rMix + pMix - yMix, 0.05, 1.48),
      clamp(baseU + rMix + pMix + yMix, 0.05, 1.48),
      clamp(baseU + rMix - pMix - yMix, 0.05, 1.48),
      clamp(baseU - rMix - pMix + yMix, 0.05, 1.48),
    ];

    const alphaM = clamp(dt / MOTOR_TAU_S, 0, 1);
    let sumOmegaSq = 0;
    for (let i = 0; i < 4; i++) {
      s.motorOmega[i] += alphaM * (uCmd[i] - s.motorOmega[i]);
      sumOmegaSq += s.motorOmega[i] * s.motorOmega[i];
    }

    // Total thrust scaled by Bramwell Ground Effect
    const totalThrustN = (HOVER_THRUST_N / 4.0) * sumOmegaSq * s.groundEffectFactor;

    // Rotational dynamics: J * alpha = tau_ctrl - omega x (J * omega)
    const [wx, wy, wz] = s.bodyOmega;
    const jw: Vec3 = [J_DIAG[0] * wx, J_DIAG[1] * wy, J_DIAG[2] * wz];
    const gyro: Vec3 = [
      wy * jw[2] - wz * jw[1],
      wz * jw[0] - wx * jw[2],
      wx * jw[1] - wy * jw[0],
    ];
    s.bodyOmega = [
      clamp(wx + ((tauCtrl[0] - gyro[0]) / J_DIAG[0]) * dt, -14, 14),
      clamp(wy + ((tauCtrl[1] - gyro[1]) / J_DIAG[1]) * dt, -14, 14),
      clamp(wz + ((tauCtrl[2] - gyro[2]) / J_DIAG[2]) * dt, -14, 14),
    ];

    // Quaternion kinematics integration
    s.quatWxyz = quatApplyBodyRates(
      s.quatWxyz,
      s.bodyOmega[0],
      s.bodyOmega[1],
      s.bodyOmega[2],
      dt
    );
    const ypr = yawPitchRollFromQuat(s.quatWxyz);
    s.yaw = ypr.yaw;
    s.pitch = ypr.pitch;
    s.roll = ypr.roll;

    // Translational dynamics in ENU: gravity + body thrust + linear/quadratic drag
    const thrustDir = quatRotateVec(s.quatWxyz, [0, 0, 1]);
    const speed = vecNorm(s.vel);
    const dragFactor = linDrag + quadDrag * speed;
    s.vel = [
      s.vel[0] + ((thrustDir[0] * totalThrustN - dragFactor * s.vel[0]) / MASS_KG) * dt,
      s.vel[1] + ((thrustDir[1] * totalThrustN - dragFactor * s.vel[1]) / MASS_KG) * dt,
      s.vel[2] + ((thrustDir[2] * totalThrustN - dragFactor * s.vel[2]) / MASS_KG - GRAVITY_MPS2) * dt,
    ];
  }

  private stepSub(
    input: FlightControlInput,
    dt: number,
    resolver?: CollisionResolver
  ): { hit: boolean; contacts: ContactInfo[] } {
    const s = this.state;
    const scale = clamp(this.config.speedScale, 0.25, 3.0);
    const boostMul = 1.0 + clamp(input.boost, 0, 1) * 0.55 - clamp(input.precision, 0, 1) * 0.55;

    if (s.hoverBraking) {
      // Aggressive active braking torque + velocity damping
      const omegaCmd: Vec3 = [-s.roll * 5.0, -s.pitch * 5.0, 0];
      const vzErr = -s.vel[2];
      this.stepMotorsAndRigidBody(1.0 + clamp(vzErr * 0.25, -0.4, 0.8), omegaCmd, dt, 3.6, 0.35);
      if (vecNorm(s.vel) < 0.04 && Math.abs(s.pitch) < 0.02 && Math.abs(s.roll) < 0.02) {
        s.vel = [0, 0, 0];
        s.hoverBraking = false;
      }
      return this.integratePosition(dt, resolver);
    }

    if (s.rthActive) {
      return this.stepRth(dt, resolver);
    }

    if (s.mode === "M") {
      // Manual / Acro: Betaflight-style rate setpoint + direct collective throttle
      const yawRateRad = clamp(input.yawRate, -1, 1) * 3.2 * scale;
      const pitchRateRad = -clamp(input.forward, -1, 1) * 3.6 * scale;
      const rollRateRad = clamp(input.strafe, -1, 1) * 4.0 * scale;

      const thrNorm = clamp(0.5 + input.throttle * 0.5, 0, 1);
      s.throttlePct = Math.round(thrNorm * 100);
      const thrustCmd = thrNorm * 2.15 * boostMul;
      this.stepMotorsAndRigidBody(thrustCmd, [rollRateRad, pitchRateRad, yawRateRad], dt, 0.14, 0.055);
      return this.integratePosition(dt, resolver);
    }

    // N (Normal) & S (Sport): Outer attitude + altitude-hold loop feeding 200 Hz inner rate PID
    const isSport = s.mode === "S";
    const maxTiltRad = ((isSport ? 32 : 16) * Math.PI) / 180 * clamp(scale * boostMul, 0.5, 1.45);
    const maxYawRate = (isSport ? 2.5 : 1.7) * scale;
    const maxVertSpeed = (isSport ? 5.5 : 3.0) * scale * boostMul;

    const fIn = clamp(input.forward, -1, 1);
    const rIn = clamp(input.strafe, -1, 1);
    const uIn = clamp(input.throttle, -1, 1);
    const yIn = clamp(input.yawRate, -1, 1);
    s.throttlePct = Math.round(clamp(0.5 + uIn * 0.5, 0, 1) * 100);

    // Outer angle setpoint (note: forward +Y noses down in ENU: -pitch tilts forward!)
    const targetPitch = -fIn * maxTiltRad;
    const targetRoll = rIn * maxTiltRad;
    const kpAngle = isSport ? 6.8 : 5.5;
    const omegaRollCmd = clamp((targetRoll - s.roll) * kpAngle, -5, 5);
    const omegaPitchCmd = clamp((targetPitch - s.pitch) * kpAngle, -5, 5);
    const omegaYawCmd = yIn * maxYawRate;

    // Fine Altitude Hold when throttle stick is centered
    let targetVz = uIn * maxVertSpeed;
    if (Math.abs(uIn) < 0.03) {
      if (this.altHoldZ === null) this.altHoldZ = s.pos[2];
      targetVz = clamp((this.altHoldZ - s.pos[2]) * 2.2, -1.5, 1.5);
    } else {
      this.altHoldZ = null;
    }
    const vzErr = targetVz - s.vel[2];
    const cosTilt = Math.max(0.45, Math.cos(s.pitch) * Math.cos(s.roll));
    const thrustCmd = (1.0 + clamp(vzErr * 0.28, -0.5, 0.9)) / cosTilt;

    // Fine micro-motorics: realistic cinewhoop drag + active GPS/vision hover damping on stick release
    const horizIdle = Math.hypot(fIn, rIn) < 0.03;
    const linDrag = isSport ? (horizIdle ? 0.45 : 0.12) : (horizIdle ? 1.45 : 0.22);
    const quadDrag = isSport ? 0.018 : 0.030;
    this.stepMotorsAndRigidBody(thrustCmd, [omegaRollCmd, omegaPitchCmd, omegaYawCmd], dt, linDrag, quadDrag);

    // Visual banking preference: keep horizontal motion clean if banking disabled
    if (!this.config.bankingEnabled && !isSport) {
      s.roll *= 0.9;
    }

    return this.integratePosition(dt, resolver);
  }

  private stepRth(
    dt: number,
    resolver?: CollisionResolver
  ): { hit: boolean; contacts: ContactInfo[] } {
    const s = this.state;
    const toHome = vecSub(s.homePos, s.pos);
    const horizDist = Math.hypot(toHome[0], toHome[1]);
    const safeAlt = Math.max(s.homePos[2] + 2.5, s.pos[2]);

    let targetVel: Vec3;
    if (horizDist > 1.0 && s.pos[2] < safeAlt - 0.3) {
      targetVel = [0, 0, 3.0];
    } else if (horizDist > 0.35) {
      const speed = Math.min(6.0, horizDist * 1.5);
      targetVel = [(toHome[0] / horizDist) * speed, (toHome[1] / horizDist) * speed, 0];
      const desiredYaw = Math.atan2(toHome[0], toHome[1]);
      let dy = desiredYaw - s.yaw;
      while (dy > Math.PI) dy -= Math.PI * 2;
      while (dy < -Math.PI) dy += Math.PI * 2;
      s.yaw += clamp(dy, -2.0 * dt, 2.0 * dt);
    } else {
      const dz = s.homePos[2] - s.pos[2];
      if (Math.abs(dz) < 0.2 && vecNorm(s.vel) < 0.2) {
        s.pos = [...s.homePos] as Vec3;
        s.vel = [0, 0, 0];
        s.rthActive = false;
        this.altHoldZ = s.homePos[2];
        return { hit: false, contacts: [] };
      }
      targetVel = [toHome[0] * 2.0, toHome[1] * 2.0, clamp(dz * 2.0, -2.5, 2.5)];
    }

    s.vel = [
      approach(s.vel[0], targetVel[0], 8.0 * dt),
      approach(s.vel[1], targetVel[1], 8.0 * dt),
      approach(s.vel[2], targetVel[2], 8.0 * dt),
    ];
    s.pitch = approach(s.pitch, 0, 4.0 * dt);
    s.roll = approach(s.roll, 0, 4.0 * dt);
    s.quatWxyz = quatFromYawPitchRoll(s.yaw, s.pitch, s.roll);
    return this.integratePosition(dt, resolver);
  }

  private integratePosition(
    dt: number,
    resolver?: CollisionResolver
  ): { hit: boolean; contacts: ContactInfo[] } {
    const prevPos = this.state.pos;
    const nextPos = vecAdd(prevPos, vecScale(this.state.vel, dt));
    if (resolver) {
      const res = resolver(prevPos, nextPos, this.state.vel, this.config.droneRadiusM);
      this.state.pos = [
        sanitizeFinite(res.pos[0], prevPos[0]),
        sanitizeFinite(res.pos[1], prevPos[1]),
        sanitizeFinite(res.pos[2], prevPos[2]),
      ];
      this.state.vel = [
        sanitizeFinite(res.vel[0], 0),
        sanitizeFinite(res.vel[1], 0),
        sanitizeFinite(res.vel[2], 0),
      ];
      if (res.hit) {
        this.state.bodyOmega = vecScale(this.state.bodyOmega, 0.35);
      }
      return { hit: res.hit, contacts: res.contacts ?? [] };
    }
    this.state.pos = [
      sanitizeFinite(nextPos[0], prevPos[0]),
      sanitizeFinite(nextPos[1], prevPos[1]),
      sanitizeFinite(nextPos[2], prevPos[2]),
    ];
    return { hit: false, contacts: [] };
  }
}

export function quatWxyzZeroPitchRoll(yaw: number): Quat4 {
  return quatNormalize(quatFromYawPitchRoll(yaw, 0, 0));
}
