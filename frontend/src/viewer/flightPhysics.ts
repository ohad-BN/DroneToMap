/**
 * Fixed-timestep 6DOF Drone Flight Physics Engine (M3.2).
 * Supports DJI-inspired N (Normal), S (Sport), and M (Manual/Acro) modes,
 * Emergency Hover Brake, Return-to-Home (RTH), and an engine-agnostic
 * CollisionResolver hook for M3.3.
 */

import type { FlightMode } from "../api/types";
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

export interface ContactResult {
  pos: Vec3;
  vel: Vec3;
  hit: boolean;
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
  lastHit: boolean;
}

const DEFAULT_CONFIG: SimConfig = {
  speedScale: 1.0,
  bankingEnabled: true,
  droneRadiusM: 0.35,
};

const MAX_SUBSTEP_S = 0.016;
const MAX_DT_S = 0.05;
const GRAVITY_MPS2 = 9.81;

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
    lastHit: false,
  };
}

function approach(current: number, target: number, maxDelta: number): number {
  const diff = target - current;
  if (Math.abs(diff) <= maxDelta) return target;
  return current + Math.sign(diff) * maxDelta;
}

export class FlightPhysicsEngine {
  private state: SimState;
  private config: SimConfig;

  constructor(initial?: SimState, config?: Partial<SimConfig>) {
    this.state = initial ? { ...initial } : createSimState();
    this.config = { ...DEFAULT_CONFIG, ...config };
  }

  public getState(): SimState {
    return this.state;
  }

  public setMode(mode: FlightMode): void {
    const prev = this.state.mode;
    this.state.mode = mode;
    if (prev === "M" && mode !== "M") {
      // Smoothly re-extract yaw and level pitch/roll when exiting Acro
      const ypr = yawPitchRollFromQuat(this.state.quatWxyz);
      this.state.yaw = ypr.yaw;
      this.state.pitch = clamp(ypr.pitch, -0.45, 0.45);
      this.state.roll = clamp(ypr.roll, -0.45, 0.45);
      this.state.quatWxyz = quatFromYawPitchRoll(this.state.yaw, this.state.pitch, this.state.roll);
    }
  }

  public updateConfig(patch: Partial<SimConfig>): void {
    this.config = { ...this.config, ...patch };
  }

  public triggerHoverBrake(): void {
    this.state.rthActive = false;
    this.state.hoverBraking = true;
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
  }

  public resetToPose(pos: Vec3, yaw = 0): void {
    const q = quatFromYawPitchRoll(yaw, 0, 0);
    this.state = {
      ...this.state,
      pos: [sanitizeFinite(pos[0]), sanitizeFinite(pos[1]), sanitizeFinite(pos[2])],
      vel: [0, 0, 0],
      quatWxyz: q,
      yaw: sanitizeFinite(yaw),
      pitch: 0,
      roll: 0,
      rthActive: false,
      hoverBraking: false,
      speedMps: 0,
      vertSpeedMps: 0,
      lastHit: false,
    };
    this.state.distHomeM = vecNorm(vecSub(this.state.pos, this.state.homePos));
  }

  public step(
    rawInput: FlightControlInput,
    dtS: number,
    resolver?: CollisionResolver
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

    const steps = Math.max(1, Math.ceil(totalDt / MAX_SUBSTEP_S));
    const subDt = totalDt / steps;
    let anyHit = false;

    for (let i = 0; i < steps; i++) {
      const hit = this.stepSub(rawInput, subDt, resolver);
      if (hit) anyHit = true;
    }

    this.state.lastHit = anyHit;
    this.state.speedMps = Math.hypot(this.state.vel[0], this.state.vel[1]);
    this.state.vertSpeedMps = this.state.vel[2];
    this.state.distHomeM = vecNorm(vecSub(this.state.pos, this.state.homePos));
    return this.state;
  }

  private stepSub(
    input: FlightControlInput,
    dt: number,
    resolver?: CollisionResolver
  ): boolean {
    const s = this.state;
    const scale = clamp(this.config.speedScale, 0.25, 3.0);
    const boostMul = 1.0 + clamp(input.boost, 0, 1) * 0.65 - clamp(input.precision, 0, 1) * 0.55;

    if (s.hoverBraking) {
      const damp = Math.exp(-8.5 * dt);
      s.vel = vecScale(s.vel, damp);
      s.pitch = approach(s.pitch, 0, 3.5 * dt);
      s.roll = approach(s.roll, 0, 3.5 * dt);
      s.quatWxyz = quatFromYawPitchRoll(s.yaw, s.pitch, s.roll);
      if (vecNorm(s.vel) < 0.05) {
        s.vel = [0, 0, 0];
        s.hoverBraking = false;
      }
      return this.integratePosition(dt, resolver);
    }

    if (s.rthActive) {
      return this.stepRth(dt, resolver);
    }

    if (s.mode === "M") {
      // Manual / Acro: body angular rates + thrust along body +Z + gravity
      const yawRateRad = clamp(input.yawRate, -1, 1) * 2.4 * scale;
      const pitchRateRad = -clamp(input.forward, -1, 1) * 2.2 * scale;
      const rollRateRad = clamp(input.strafe, -1, 1) * 2.6 * scale;
      s.quatWxyz = quatApplyBodyRates(s.quatWxyz, rollRateRad, pitchRateRad, yawRateRad, dt);
      const ypr = yawPitchRollFromQuat(s.quatWxyz);
      s.yaw = ypr.yaw;
      s.pitch = ypr.pitch;
      s.roll = ypr.roll;

      const thrNorm = clamp(0.5 + input.throttle * 0.5, 0, 1);
      s.throttlePct = Math.round(thrNorm * 100);
      const thrustAccel = thrNorm * (GRAVITY_MPS2 * 2.1) * boostMul;
      const bodyUp = quatRotateVec(s.quatWxyz, [0, 0, 1]);
      const drag = 0.55;
      s.vel = [
        s.vel[0] + (bodyUp[0] * thrustAccel - s.vel[0] * drag) * dt,
        s.vel[1] + (bodyUp[1] * thrustAccel - s.vel[1] * drag) * dt,
        s.vel[2] + (bodyUp[2] * thrustAccel - GRAVITY_MPS2 - s.vel[2] * drag) * dt,
      ];
      return this.integratePosition(dt, resolver);
    }

    // N (Normal) & S (Sport): self-leveling ENU velocity controller + visual banking
    const isSport = s.mode === "S";
    const maxHoriz = (isSport ? 14.0 : 6.0) * scale * boostMul;
    const maxVert = (isSport ? 5.5 : 3.0) * scale * boostMul;
    const yawSpeed = (isSport ? 2.4 : 1.7) * scale;
    const accelRate = isSport ? 18.0 : 12.0;
    const hoverDamp = isSport ? 3.8 : 6.2;

    s.yaw += clamp(input.yawRate, -1, 1) * yawSpeed * dt;
    const sinY = Math.sin(s.yaw);
    const cosY = Math.cos(s.yaw);
    // ENU horizontal forward (+Y at yaw=0) and right (+X at yaw=0)
    const fwdHoriz: Vec3 = [sinY, cosY, 0];
    const rightHoriz: Vec3 = [cosY, -sinY, 0];

    const fIn = clamp(input.forward, -1, 1);
    const rIn = clamp(input.strafe, -1, 1);
    const uIn = clamp(input.throttle, -1, 1);
    s.throttlePct = Math.round(clamp(0.5 + uIn * 0.5, 0, 1) * 100);

    const targetVx = (fwdHoriz[0] * fIn + rightHoriz[0] * rIn) * maxHoriz;
    const targetVy = (fwdHoriz[1] * fIn + rightHoriz[1] * rIn) * maxHoriz;
    const targetVz = uIn * maxVert;

    const hasHorizInput = Math.hypot(fIn, rIn) > 0.02;
    const horizRate = hasHorizInput ? accelRate : hoverDamp;
    const vertRate = Math.abs(uIn) > 0.02 ? accelRate : hoverDamp;

    s.vel = [
      approach(s.vel[0], targetVx, horizRate * dt * Math.max(1, maxHoriz * 0.25)),
      approach(s.vel[1], targetVy, horizRate * dt * Math.max(1, maxHoriz * 0.25)),
      approach(s.vel[2], targetVz, vertRate * dt * Math.max(1, maxVert * 0.5)),
    ];

    const maxTiltRad = ((isSport ? 28 : 14) * Math.PI) / 180;
    const targetPitch = this.config.bankingEnabled ? -fIn * maxTiltRad : 0;
    const targetRoll = this.config.bankingEnabled ? rIn * maxTiltRad : 0;
    s.pitch = approach(s.pitch, targetPitch, 4.5 * dt);
    s.roll = approach(s.roll, targetRoll, 4.5 * dt);
    s.quatWxyz = quatFromYawPitchRoll(s.yaw, s.pitch, s.roll);

    return this.integratePosition(dt, resolver);
  }

  private stepRth(dt: number, resolver?: CollisionResolver): boolean {
    const s = this.state;
    const toHome = vecSub(s.homePos, s.pos);
    const horizDist = Math.hypot(toHome[0], toHome[1]);
    const safeAlt = Math.max(s.homePos[2] + 2.5, s.pos[2]);

    let targetVel: Vec3;
    if (horizDist > 1.0 && s.pos[2] < safeAlt - 0.3) {
      // Climb to safe return altitude first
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
        return false;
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

  private integratePosition(dt: number, resolver?: CollisionResolver): boolean {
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
      return res.hit;
    }
    this.state.pos = [
      sanitizeFinite(nextPos[0], prevPos[0]),
      sanitizeFinite(nextPos[1], prevPos[1]),
      sanitizeFinite(nextPos[2], prevPos[2]),
    ];
    return false;
  }
}

export function quatWxyzZeroPitchRoll(yaw: number): Quat4 {
  return quatNormalize(quatFromYawPitchRoll(yaw, 0, 0));
}
