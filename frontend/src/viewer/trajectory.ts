/**
 * Shortest-arc quaternion SLERP & SE(3) TrajectoryController matching
 * backend d2m.foveated.camera.TrajectoryPlayer.
 */

import type { PathFrame, PathJson } from "../api/types";
import {
  clamp,
  lookAtW2C,
  sanitizeFinite,
  vecAdd,
  vecCross,
  vecNorm,
  vecNormalize,
  vecScale,
  vecSub,
  type Mat4,
  type Vec3,
} from "./cameraMath";

export type QuatWxyz = [number, number, number, number];
export type FollowMode = "fpv" | "chase" | "overview";

export interface TrajectoryPose {
  viewmat: Mat4;
  eye: Vec3;
  dronePos: Vec3;
  quatWxyz: QuatWxyz;
  tS: number;
  forward: Vec3;
}

export function normalizeQuat(q: QuatWxyz): QuatWxyz {
  const n = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (!Number.isFinite(n) || n < 1e-8) return [1, 0, 0, 0];
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

export function slerpWxyz(q0Raw: QuatWxyz, q1Raw: QuatWxyz, alphaRaw: number): QuatWxyz {
  const a = clamp(sanitizeFinite(alphaRaw, 0), 0, 1);
  const q0 = normalizeQuat(q0Raw);
  let q1 = normalizeQuat(q1Raw);
  let dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
  if (dot < 0) {
    dot = -dot;
    q1 = [-q1[0], -q1[1], -q1[2], -q1[3]];
  }
  if (dot > 0.9995) {
    return normalizeQuat([
      q0[0] + a * (q1[0] - q0[0]),
      q0[1] + a * (q1[1] - q0[1]),
      q0[2] + a * (q1[2] - q0[2]),
      q0[3] + a * (q1[3] - q0[3]),
    ]);
  }
  const theta0 = Math.acos(clamp(dot, -1, 1));
  const sinTheta0 = Math.sin(theta0);
  const theta = theta0 * a;
  const s0 = Math.cos(theta) - (dot * Math.sin(theta)) / sinTheta0;
  const s1 = Math.sin(theta) / sinTheta0;
  return normalizeQuat([
    s0 * q0[0] + s1 * q1[0],
    s0 * q0[1] + s1 * q1[1],
    s0 * q0[2] + s1 * q1[2],
    s0 * q0[3] + s1 * q1[3],
  ]);
}

function quatForwardDir(qRaw: QuatWxyz): Vec3 {
  const [w, x, y, z] = normalizeQuat(qRaw);
  // Rotate body +Y forward vector
  const fx = 2 * (x * y - w * z);
  const fy = 1 - 2 * (x * x + z * z);
  const fz = 2 * (y * z + w * x);
  return vecNormalize([fx, fy, fz], [0, 1, 0]);
}

export class TrajectoryController {
  public readonly times: number[];
  public readonly positions: Vec3[];
  public readonly quats: QuatWxyz[];
  public readonly cumDistM: number[];
  public readonly totalLengthM: number;
  public readonly center: Vec3;
  public readonly extent: number;

  constructor(path: PathJson) {
    const validFrames: PathFrame[] = [...(path.frames ?? [])]
      .filter(
        (f) =>
          Number.isFinite(f.t_s) &&
          Array.isArray(f.pos) &&
          f.pos.length === 3 &&
          Array.isArray(f.quat_wxyz) &&
          f.quat_wxyz.length === 4
      )
      .sort((a, b) => a.t_s - b.t_s);

    if (validFrames.length === 0) {
      this.times = [0];
      this.positions = [[0, 0, 1.5]];
      this.quats = [[1, 0, 0, 0]];
    } else {
      this.times = validFrames.map((f) => Number(f.t_s));
      this.positions = validFrames.map((f) => [
        sanitizeFinite(f.pos[0]),
        sanitizeFinite(f.pos[1]),
        sanitizeFinite(f.pos[2]),
      ]);
      this.quats = validFrames.map((f) =>
        normalizeQuat([
          sanitizeFinite(f.quat_wxyz[0], 1),
          sanitizeFinite(f.quat_wxyz[1], 0),
          sanitizeFinite(f.quat_wxyz[2], 0),
          sanitizeFinite(f.quat_wxyz[3], 0),
        ])
      );
    }

    this.cumDistM = [0];
    let minX = this.positions[0][0];
    let maxX = minX;
    let minY = this.positions[0][1];
    let maxY = minY;
    let minZ = this.positions[0][2];
    let maxZ = minZ;
    let sumX = minX;
    let sumY = minY;
    let sumZ = minZ;

    for (let i = 1; i < this.positions.length; i++) {
      const p0 = this.positions[i - 1];
      const p1 = this.positions[i];
      this.cumDistM.push(this.cumDistM[i - 1] + vecNorm(vecSub(p1, p0)));
      minX = Math.min(minX, p1[0]);
      maxX = Math.max(maxX, p1[0]);
      minY = Math.min(minY, p1[1]);
      maxY = Math.max(maxY, p1[1]);
      minZ = Math.min(minZ, p1[2]);
      maxZ = Math.max(maxZ, p1[2]);
      sumX += p1[0];
      sumY += p1[1];
      sumZ += p1[2];
    }

    const n = this.positions.length;
    this.center = [sumX / n, sumY / n, sumZ / n];
    this.extent = Math.max(vecNorm([maxX - minX, maxY - minY, maxZ - minZ]), 8.0);
    this.totalLengthM = this.cumDistM[n - 1];
  }

  get frameCount(): number {
    return this.times.length;
  }

  get tStart(): number {
    return this.times[0];
  }

  get tEnd(): number {
    return this.times[this.times.length - 1];
  }

  get durationS(): number {
    return this.tEnd - this.tStart;
  }

  getRoutePoints(): Vec3[] {
    return this.positions;
  }

  private findBracket(tRaw: number): { idx: number; alpha: number; tClamped: number } {
    const tClamped = clamp(sanitizeFinite(tRaw, this.tStart), this.tStart, this.tEnd);
    if (this.times.length === 1) {
      return { idx: 0, alpha: 0, tClamped };
    }
    let lo = 0;
    let hi = this.times.length - 2;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (this.times[mid + 1] < tClamped) {
        lo = mid + 1;
      } else if (this.times[mid] > tClamped) {
        hi = mid - 1;
      } else {
        const dt = this.times[mid + 1] - this.times[mid];
        const alpha = dt < 1e-9 ? 0 : clamp((tClamped - this.times[mid]) / dt, 0, 1);
        return { idx: mid, alpha, tClamped };
      }
    }
    const idx = clamp(lo, 0, this.times.length - 2);
    const dt = this.times[idx + 1] - this.times[idx];
    const alpha = dt < 1e-9 ? 0 : clamp((tClamped - this.times[idx]) / dt, 0, 1);
    return { idx, alpha, tClamped };
  }

  /** The recorded moment closest to a point, and how far it is. */
  nearest(p: Vec3): { t: number; pos: Vec3; distM: number } {
    let best = 0;
    let bestSq = Infinity;
    this.positions.forEach((q, i) => {
      const sq = (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2;
      if (sq < bestSq) {
        bestSq = sq;
        best = i;
      }
    });
    return { t: this.times[best] ?? 0, pos: this.positions[best] ?? p, distM: Math.sqrt(bestSq) };
  }

  stepTime(
    currentTS: number,
    dtS: number,
    opts?: { speed?: number; reverse?: boolean; loop?: boolean }
  ): number {
    if (this.durationS <= 1e-9) return this.tStart;
    const speed = sanitizeFinite(opts?.speed ?? 1, 1);
    const reverse = Boolean(opts?.reverse);
    const loop = opts?.loop ?? true;
    const dir = reverse ? -1 : 1;
    const next = sanitizeFinite(currentTS, this.tStart) + dir * speed * sanitizeFinite(dtS, 0);
    if (loop) {
      const mod = ((next - this.tStart) % this.durationS + this.durationS) % this.durationS;
      return this.tStart + mod;
    }
    return clamp(next, this.tStart, this.tEnd);
  }

  interpPosQuat(tS: number): { pos: Vec3; quatWxyz: QuatWxyz } {
    const { idx, alpha } = this.findBracket(tS);
    if (this.times.length === 1) {
      return { pos: [...this.positions[0]] as Vec3, quatWxyz: [...this.quats[0]] as QuatWxyz };
    }
    const p0 = this.positions[idx];
    const p1 = this.positions[idx + 1];
    return {
      pos: [
        p0[0] + alpha * (p1[0] - p0[0]),
        p0[1] + alpha * (p1[1] - p0[1]),
        p0[2] + alpha * (p1[2] - p0[2]),
      ],
      quatWxyz: slerpWxyz(this.quats[idx], this.quats[idx + 1], alpha),
    };
  }

  distanceAt(tS: number): number {
    const { idx, alpha } = this.findBracket(tS);
    if (this.times.length === 1) return 0;
    return this.cumDistM[idx] + alpha * (this.cumDistM[idx + 1] - this.cumDistM[idx]);
  }

  tangentAt(tS: number): Vec3 {
    if (this.positions.length < 2) return [0, 1, 0];
    const dt = Math.min(0.25, Math.max(0.05, this.durationS * 0.02));
    const p0 = this.interpPosQuat(Math.max(this.tStart, tS - dt)).pos;
    const p1 = this.interpPosQuat(Math.min(this.tEnd, tS + dt)).pos;
    const d = vecSub(p1, p0);
    if (vecNorm(d) > 1e-4) {
      return vecNormalize(d, [0, 1, 0]);
    }
    return quatForwardDir(this.interpPosQuat(tS).quatWxyz);
  }

  poseAt(
    tS: number,
    mode: FollowMode = "fpv",
    opts?: { chaseBackM?: number; chaseUpM?: number }
  ): TrajectoryPose {
    const tClamped = clamp(sanitizeFinite(tS, this.tStart), this.tStart, this.tEnd);
    const { pos: dronePos, quatWxyz } = this.interpPosQuat(tClamped);
    const fwd = this.tangentAt(tClamped);
    const worldUp: Vec3 = [0, 0, 1];

    let eye: Vec3;
    let target: Vec3;
    if (mode === "fpv") {
      eye = dronePos;
      target = vecAdd(dronePos, vecScale(fwd, 5.0));
    } else if (mode === "chase") {
      const back = opts?.chaseBackM ?? 3.5;
      const up = opts?.chaseUpM ?? 1.6;
      eye = vecAdd(vecSub(dronePos, vecScale(fwd, back)), vecScale(worldUp, up));
      target = vecAdd(dronePos, vecScale(fwd, 4.0));
    } else {
      const right = vecNormalize(vecCross(fwd, worldUp), [1, 0, 0]);
      eye = vecAdd(
        vecAdd(this.center, vecScale(right, 0.45 * this.extent)),
        vecScale(worldUp, 0.55 * this.extent)
      );
      target = this.center;
    }

    return {
      viewmat: lookAtW2C(eye, target, worldUp),
      eye,
      dronePos,
      quatWxyz,
      tS: tClamped,
      forward: fwd,
    };
  }
}
