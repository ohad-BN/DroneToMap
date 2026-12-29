/**
 * Right-handed OpenCV 6DOF camera math & pinhole projection utilities.
 * Matches backend src/d2m/foveated/camera.py (+X right, +Y down, +Z forward)
 * in ENU world coordinates (+X East, +Y North, +Z Up).
 */

export type Vec3 = [number, number, number];
export type Quat4 = [number, number, number, number]; // [w, x, y, z] body-to-ENU
export type Mat4 = number[][];

export interface FreeCameraState {
  pos: Vec3;
  yaw: number; // radians; 0 looks along +Y (North), positive turns toward +X (East)
  pitch: number; // radians; clamped to [-85 deg, +85 deg]
}

export interface MoveInput {
  forward: number;
  right: number;
  up: number;
  sprint?: boolean;
}

export interface ProjectedPoint {
  x: number;
  y: number;
  z: number;
  visible: boolean;
}

export interface PinholeIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

const MAX_PITCH_RAD = (85 * Math.PI) / 180;
const WORLD_UP: Vec3 = [0, 0, 1];

export function sanitizeFinite(val: number, fallback = 0): number {
  return Number.isFinite(val) ? val : fallback;
}

export function clamp(val: number, min: number, max: number): number {
  if (!Number.isFinite(val)) return min;
  return Math.min(Math.max(val, min), max);
}

export function clampPitch(pitchRad: number): number {
  return clamp(sanitizeFinite(pitchRad, 0), -MAX_PITCH_RAD, MAX_PITCH_RAD);
}

export function vecAdd(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function vecSub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vecScale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function vecDot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vecCross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function vecNorm(a: Vec3): number {
  return Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

export function vecNormalize(a: Vec3, fallback: Vec3 = [0, 1, 0]): Vec3 {
  const n = vecNorm(a);
  if (!Number.isFinite(n) || n < 1e-8) return [...fallback] as Vec3;
  return [a[0] / n, a[1] / n, a[2] / n];
}

export function det3(m: Mat4): number {
  const [r0, r1, r2] = m;
  return (
    r0[0] * (r1[1] * r2[2] - r1[2] * r2[1]) -
    r0[1] * (r1[0] * r2[2] - r1[2] * r2[0]) +
    r0[2] * (r1[0] * r2[1] - r1[1] * r2[0])
  );
}

/**
 * Build a right-handed OpenCV world-to-camera [4, 4] matrix (det(R) === +1).
 */
export function lookAtW2C(eye: Vec3, target: Vec3, worldUp: Vec3 = WORLD_UP): Mat4 {
  const e: Vec3 = [sanitizeFinite(eye[0]), sanitizeFinite(eye[1]), sanitizeFinite(eye[2])];
  const tgt: Vec3 = [
    sanitizeFinite(target[0]),
    sanitizeFinite(target[1]),
    sanitizeFinite(target[2]),
  ];
  const up: Vec3 = [
    sanitizeFinite(worldUp[0], 0),
    sanitizeFinite(worldUp[1], 0),
    sanitizeFinite(worldUp[2], 1),
  ];

  const fwd = vecNormalize(vecSub(tgt, e), [0, 1, 0]);
  let right = vecCross(fwd, up);
  if (vecNorm(right) < 1e-6) {
    const altUp: Vec3 = Math.abs(fwd[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    right = vecNormalize(vecCross(fwd, altUp), [1, 0, 0]);
  } else {
    right = vecNormalize(right, [1, 0, 0]);
  }

  // OpenCV right-handed camera basis: right x down == fwd
  const down = vecNormalize(vecCross(fwd, right), [0, 0, -1]);

  return [
    [right[0], right[1], right[2], -vecDot(right, e)],
    [down[0], down[1], down[2], -vecDot(down, e)],
    [fwd[0], fwd[1], fwd[2], -vecDot(fwd, e)],
    [0, 0, 0, 1],
  ];
}

export function forwardFromYawPitch(yaw: number, pitch: number): Vec3 {
  const y = sanitizeFinite(yaw, 0);
  const p = clampPitch(pitch);
  const cp = Math.cos(p);
  return [cp * Math.sin(y), cp * Math.cos(y), Math.sin(p)];
}

export function viewmatFromFreeCamera(cam: FreeCameraState): Mat4 {
  const pos: Vec3 = [
    sanitizeFinite(cam.pos[0]),
    sanitizeFinite(cam.pos[1]),
    sanitizeFinite(cam.pos[2]),
  ];
  const fwd = forwardFromYawPitch(cam.yaw, cam.pitch);
  return lookAtW2C(pos, vecAdd(pos, fwd), WORLD_UP);
}

/**
 * Recover FreeCameraState from an OpenCV world-to-camera matrix so switching
 * from FPV/Chase/Overview into Free Fly produces zero viewpoint jump.
 */
export function freeCameraFromViewmat(viewmat: Mat4): FreeCameraState {
  const [r0, r1, r2] = viewmat;
  const tx = sanitizeFinite(r0[3]);
  const ty = sanitizeFinite(r1[3]);
  const tz = sanitizeFinite(r2[3]);

  // eye = -R^T * t
  const ex = -(r0[0] * tx + r1[0] * ty + r2[0] * tz);
  const ey = -(r0[1] * tx + r1[1] * ty + r2[1] * tz);
  const ez = -(r0[2] * tx + r1[2] * ty + r2[2] * tz);

  const fwd = vecNormalize([r2[0], r2[1], r2[2]], [0, 1, 0]);
  const yaw = Math.atan2(fwd[0], fwd[1]);
  const pitch = clampPitch(Math.asin(clamp(fwd[2], -1, 1)));

  return {
    pos: [sanitizeFinite(ex), sanitizeFinite(ey), sanitizeFinite(ez)],
    yaw: sanitizeFinite(yaw),
    pitch,
  };
}

export function rotateFreeCamera(
  cam: FreeCameraState,
  dYaw: number,
  dPitch: number
): FreeCameraState {
  return {
    pos: [sanitizeFinite(cam.pos[0]), sanitizeFinite(cam.pos[1]), sanitizeFinite(cam.pos[2])],
    yaw: sanitizeFinite(cam.yaw) + sanitizeFinite(dYaw, 0),
    pitch: clampPitch(cam.pitch + sanitizeFinite(dPitch, 0)),
  };
}

export function moveFreeCamera(
  cam: FreeCameraState,
  input: MoveInput,
  dtS: number,
  baseSpeedMps = 4.0
): FreeCameraState {
  const dt = clamp(sanitizeFinite(dtS, 0), 0, 0.25);
  const speed = sanitizeFinite(baseSpeedMps, 4.0) * (input.sprint ? 2.6 : 1.0);
  const fwd = forwardFromYawPitch(cam.yaw, cam.pitch);
  const right = vecNormalize(vecCross(fwd, WORLD_UP), [1, 0, 0]);

  const f = sanitizeFinite(input.forward, 0);
  const r = sanitizeFinite(input.right, 0);
  const u = sanitizeFinite(input.up, 0);

  let delta: Vec3 = [
    fwd[0] * f + right[0] * r,
    fwd[1] * f + right[1] * r,
    fwd[2] * f + right[2] * r + u,
  ];
  const n = vecNorm(delta);
  if (n > 1e-6) {
    delta = vecScale(delta, (speed * dt) / Math.max(n, 1));
  } else {
    delta = [0, 0, 0];
  }
  return {
    ...cam,
    pos: [
      sanitizeFinite(cam.pos[0] + delta[0], cam.pos[0]),
      sanitizeFinite(cam.pos[1] + delta[1], cam.pos[1]),
      sanitizeFinite(cam.pos[2] + delta[2], cam.pos[2]),
    ],
  };
}

export function dollyFreeCamera(cam: FreeCameraState, deltaMeters: number): FreeCameraState {
  const d = sanitizeFinite(deltaMeters, 0);
  const fwd = forwardFromYawPitch(cam.yaw, cam.pitch);
  return {
    ...cam,
    pos: vecAdd(cam.pos, vecScale(fwd, d)),
  };
}

/** A free camera at `pos` that looks at `target`. */
export function freeCameraLookingAt(pos: Vec3, target: Vec3): FreeCameraState {
  const d = vecNormalize([target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]], [0, 1, 0]);
  return { pos: [...pos], yaw: Math.atan2(d[0], d[1]), pitch: clampPitch(Math.asin(clamp(d[2], -1, 1))) };
}

export function pinholeIntrinsics(
  width: number,
  height: number,
  fovDeg = 70
): PinholeIntrinsics {
  const w = Math.max(1, sanitizeFinite(width, 1280));
  const h = Math.max(1, sanitizeFinite(height, 720));
  const halfRad = (clamp(sanitizeFinite(fovDeg, 70), 10, 160) * Math.PI) / 360;
  const fx = (w * 0.5) / Math.max(Math.tan(halfRad), 1e-6);
  return {
    fx,
    fy: fx,
    cx: w * 0.5,
    cy: h * 0.5,
  };
}

export function worldToCamera(point: Vec3, viewmat: Mat4): Vec3 {
  const [r0, r1, r2] = viewmat;
  return [
    r0[0] * point[0] + r0[1] * point[1] + r0[2] * point[2] + r0[3],
    r1[0] * point[0] + r1[1] * point[1] + r1[2] * point[2] + r1[3],
    r2[0] * point[0] + r2[1] * point[1] + r2[2] * point[2] + r2[3],
  ];
}

export function projectCameraPoint(
  pCam: Vec3,
  intr: PinholeIntrinsics,
  nearPlane = 0.1
): ProjectedPoint {
  const z = pCam[2];
  if (!Number.isFinite(z) || z <= nearPlane) {
    return { x: NaN, y: NaN, z, visible: false };
  }
  const x = intr.fx * (pCam[0] / z) + intr.cx;
  const y = intr.fy * (pCam[1] / z) + intr.cy;
  const visible = Number.isFinite(x) && Number.isFinite(y);
  return { x, y, z, visible };
}

export function projectWorldPointToScreen(
  point: Vec3,
  viewmat: Mat4,
  width: number,
  height: number,
  fovDeg = 70,
  nearPlane = 0.1
): ProjectedPoint {
  const intr = pinholeIntrinsics(width, height, fovDeg);
  return projectCameraPoint(worldToCamera(point, viewmat), intr, nearPlane);
}

export function projectWorldPointsToScreen(
  points: Vec3[],
  viewmat: Mat4,
  width: number,
  height: number,
  fovDeg = 70,
  nearPlane = 0.1
): ProjectedPoint[] {
  const intr = pinholeIntrinsics(width, height, fovDeg);
  return points.map((p) => projectCameraPoint(worldToCamera(p, viewmat), intr, nearPlane));
}

/**
 * Clip a 3D line segment in OpenCV camera space against z = nearPlane so segments
 * passing behind the camera never invert across the viewport.
 */
export function clipSegmentToNearPlane(
  p0: Vec3,
  p1: Vec3,
  nearPlane = 0.1
): [Vec3, Vec3] | null {
  const in0 = p0[2] >= nearPlane;
  const in1 = p1[2] >= nearPlane;
  if (!in0 && !in1) return null;
  if (in0 && in1) return [p0, p1];

  const dz = p1[2] - p0[2];
  if (Math.abs(dz) < 1e-9) return null;
  const t = clamp((nearPlane - p0[2]) / dz, 0, 1);
  const clipped: Vec3 = [
    p0[0] + t * (p1[0] - p0[0]),
    p0[1] + t * (p1[1] - p0[1]),
    nearPlane,
  ];
  return in0 ? [p0, clipped] : [clipped, p1];
}

// ============================================================================
// M3.2: 3-Axis Quaternion Attitude & Simulator Camera Views (FPV / Chase / LOS)
// ENU world: +X East, +Y North, +Z Up. Identity quat [1,0,0,0] faces +Y (North),
// body +X right (East), body +Z up.
// ============================================================================

export function quatNormalize(q: Quat4): Quat4 {
  const w = sanitizeFinite(q[0], 1);
  const x = sanitizeFinite(q[1], 0);
  const y = sanitizeFinite(q[2], 0);
  const z = sanitizeFinite(q[3], 0);
  const n = Math.hypot(w, x, y, z);
  if (!Number.isFinite(n) || n < 1e-8) return [1, 0, 0, 0];
  return [w / n, x / n, y / n, z / n];
}

export function quatMultiply(a: Quat4, b: Quat4): Quat4 {
  const [aw, ax, ay, az] = a;
  const [bw, bx, by, bz] = b;
  return [
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ];
}

export function quatFromAxisAngle(axis: Vec3, angleRad: number): Quat4 {
  const a = vecNormalize(axis, [0, 0, 1]);
  const half = sanitizeFinite(angleRad, 0) * 0.5;
  const s = Math.sin(half);
  return quatNormalize([Math.cos(half), a[0] * s, a[1] * s, a[2] * s]);
}

export function quatRotateVec(q: Quat4, v: Vec3): Vec3 {
  const [w, x, y, z] = quatNormalize(q);
  const [vx, vy, vz] = [sanitizeFinite(v[0]), sanitizeFinite(v[1]), sanitizeFinite(v[2])];
  // t = 2 * (q_xyz x v)
  const tx = 2 * (y * vz - z * vy);
  const ty = 2 * (z * vx - x * vz);
  const tz = 2 * (x * vy - y * vx);
  return [
    vx + w * tx + (y * tz - z * ty),
    vy + w * ty + (z * tx - x * tz),
    vz + w * tz + (x * ty - y * tx),
  ];
}

/**
 * Build body-to-ENU quaternion from yaw (0 = +Y North, + turns clockwise toward +X East),
 * pitch (+ noses up toward +Z), and roll (+ banks right wing down around forward +Y).
 */
export function quatFromYawPitchRoll(yaw: number, pitch: number, roll = 0): Quat4 {
  const qYaw = quatFromAxisAngle([0, 0, 1], -sanitizeFinite(yaw, 0));
  const qPitch = quatFromAxisAngle([1, 0, 0], sanitizeFinite(pitch, 0));
  const qRoll = quatFromAxisAngle([0, 1, 0], sanitizeFinite(roll, 0));
  return quatNormalize(quatMultiply(qYaw, quatMultiply(qPitch, qRoll)));
}

export function yawPitchRollFromQuat(q: Quat4): { yaw: number; pitch: number; roll: number } {
  const nq = quatNormalize(q);
  const fwd = quatRotateVec(nq, [0, 1, 0]);
  const right = quatRotateVec(nq, [1, 0, 0]);
  const up = quatRotateVec(nq, [0, 0, 1]);

  const yaw = Math.atan2(fwd[0], fwd[1]);
  const pitch = Math.asin(clamp(fwd[2], -1, 1));
  const horizRight = vecCross(fwd, WORLD_UP);
  let roll = 0;
  if (vecNorm(horizRight) > 1e-5) {
    const hr = vecNormalize(horizRight);
    const hu = vecNormalize(vecCross(hr, fwd));
    roll = Math.atan2(-vecDot(right, hu), vecDot(right, hr));
    if (vecDot(up, hu) < 0 && Math.abs(roll) < 1e-6) {
      roll = Math.PI;
    }
  }
  return {
    yaw: sanitizeFinite(yaw, 0),
    pitch: sanitizeFinite(pitch, 0),
    roll: sanitizeFinite(roll, 0),
  };
}

/**
 * Gimbal-lock-free body-rate integration (used in M / Acro flight mode).
 */
export function quatApplyBodyRates(
  q: Quat4,
  rollRate: number,
  pitchRate: number,
  yawRate: number,
  dtS: number
): Quat4 {
  const dt = clamp(sanitizeFinite(dtS, 0), 0, 0.25);
  const dqRoll = quatFromAxisAngle([0, 1, 0], sanitizeFinite(rollRate, 0) * dt);
  const dqPitch = quatFromAxisAngle([1, 0, 0], sanitizeFinite(pitchRate, 0) * dt);
  const dqYaw = quatFromAxisAngle([0, 0, 1], -sanitizeFinite(yawRate, 0) * dt);
  return quatNormalize(quatMultiply(q, quatMultiply(dqYaw, quatMultiply(dqPitch, dqRoll))));
}

/**
 * Build right-handed OpenCV world-to-camera [4, 4] matrix (det(R) === +1)
 * directly from drone ENU position + body-to-ENU quaternion.
 */
export function viewmatFromPose(pos: Vec3, quatWxyz: Quat4): Mat4 {
  const e: Vec3 = [sanitizeFinite(pos[0]), sanitizeFinite(pos[1]), sanitizeFinite(pos[2])];
  const nq = quatNormalize(quatWxyz);
  const right = vecNormalize(quatRotateVec(nq, [1, 0, 0]), [1, 0, 0]);
  const fwd = vecNormalize(quatRotateVec(nq, [0, 1, 0]), [0, 1, 0]);
  const down = vecNormalize(vecCross(fwd, right), [0, 0, -1]);

  return [
    [right[0], right[1], right[2], -vecDot(right, e)],
    [down[0], down[1], down[2], -vecDot(down, e)],
    [fwd[0], fwd[1], fwd[2], -vecDot(fwd, e)],
    [0, 0, 0, 1],
  ];
}

export function chaseViewmat(
  dronePos: Vec3,
  droneQuat: Quat4,
  distM = 3.2,
  heightM = 1.0
): Mat4 {
  const nq = quatNormalize(droneQuat);
  const fwd = vecNormalize(quatRotateVec(nq, [0, 1, 0]), [0, 1, 0]);
  const horizFwd = vecNormalize([fwd[0], fwd[1], 0], [0, 1, 0]);
  const eye: Vec3 = [
    dronePos[0] - horizFwd[0] * distM,
    dronePos[1] - horizFwd[1] * distM,
    dronePos[2] + heightM,
  ];
  const target: Vec3 = [
    dronePos[0] + horizFwd[0] * 1.5,
    dronePos[1] + horizFwd[1] * 1.5,
    dronePos[2],
  ];
  return lookAtW2C(eye, target, WORLD_UP);
}

export function losViewmat(homePos: Vec3, dronePos: Vec3): Mat4 {
  const observer: Vec3 = [
    sanitizeFinite(homePos[0]),
    sanitizeFinite(homePos[1]),
    sanitizeFinite(homePos[2]) + 1.6,
  ];
  return lookAtW2C(observer, dronePos, WORLD_UP);
}
