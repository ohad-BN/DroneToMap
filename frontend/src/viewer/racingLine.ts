/**
 * Forza-Style Dynamic Curvature Racing Line & Catmull-Rom Spline (M3.9).
 * Computes a smooth C1 spline through placed yellow rings, colors each segment
 * by turning curvature (green = full throttle, amber = caution, red = brake),
 * and provides arc-length parameterization for the AI Virtual Rival Drone.
 */

import type { CourseGate } from "../api/types";
import { vecNorm, vecNormalize, vecSub, type Vec3 } from "./cameraMath";

export interface RacingSplinePoint {
  pos: Vec3;
  tangent: Vec3;
  curvature: number; // rad/m
  color: string; // Forza green / amber / red
  arcM: number;
  targetSpeedMps: number;
}

function catmullRomPoint(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: number): Vec3 {
  const t2 = t * t;
  const t3 = t2 * t;
  const out: Vec3 = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    out[i] =
      0.5 *
      (2 * p1[i] +
        (-p0[i] + p2[i]) * t +
        (2 * p0[i] - 5 * p1[i] + 4 * p2[i] - p3[i]) * t2 +
        (-p0[i] + 3 * p1[i] - 3 * p2[i] + p3[i]) * t3);
  }
  return out;
}

export function forzaColorFromCurvature(curvatureRadPerM: number): {
  color: string;
  targetSpeedMps: number;
} {
  if (curvatureRadPerM >= 0.28) {
    return { color: "#ef4444", targetSpeedMps: 3.5 }; // Red: tight turn / brake
  }
  if (curvatureRadPerM >= 0.12) {
    return { color: "#facc15", targetSpeedMps: 6.0 }; // Amber: feather throttle
  }
  return { color: "#22c55e", targetSpeedMps: 10.0 }; // Green: full throttle
}

export function sampleRacingSpline(
  gates: CourseGate[],
  samplesPerSeg = 14
): RacingSplinePoint[] {
  if (gates.length < 2) return [];

  const ctrl = gates.map((g) => g.pos);
  const rawPts: Vec3[] = [];
  for (let i = 0; i < ctrl.length - 1; i++) {
    const p0 = ctrl[Math.max(0, i - 1)];
    const p1 = ctrl[i];
    const p2 = ctrl[i + 1];
    const p3 = ctrl[Math.min(ctrl.length - 1, i + 2)];
    const steps = i === ctrl.length - 2 ? samplesPerSeg + 1 : samplesPerSeg;
    for (let s = 0; s < steps; s++) {
      const t = s / samplesPerSeg;
      rawPts.push(catmullRomPoint(p0, p1, p2, p3, Math.min(1, t)));
    }
  }

  const out: RacingSplinePoint[] = [];
  let totalArc = 0;
  for (let i = 0; i < rawPts.length; i++) {
    const p = rawPts[i];
    if (i > 0) {
      totalArc += vecNorm(vecSub(p, rawPts[i - 1]));
    }
    const pPrev = rawPts[Math.max(0, i - 1)];
    const pNext = rawPts[Math.min(rawPts.length - 1, i + 1)];
    const tPrev = vecNormalize(vecSub(p, pPrev), [0, 1, 0]);
    const tNext = vecNormalize(vecSub(pNext, p), tPrev);
    const tangent = vecNormalize(vecSub(pNext, pPrev), [0, 1, 0]);

    let curvature = 0;
    if (i > 0 && i < rawPts.length - 1) {
      const ds = Math.max(0.05, vecNorm(vecSub(pNext, pPrev)) * 0.5);
      const dot = Math.max(-1, Math.min(1, tPrev[0] * tNext[0] + tPrev[1] * tNext[1] + tPrev[2] * tNext[2]));
      const angle = Math.acos(dot);
      curvature = angle / ds;
    }

    const { color, targetSpeedMps } = forzaColorFromCurvature(curvature);
    out.push({
      pos: p,
      tangent,
      curvature,
      color,
      arcM: totalArc,
      targetSpeedMps,
    });
  }
  return out;
}

export function sampleSplineAtArc(
  samples: RacingSplinePoint[],
  arcM: number
): { pos: Vec3; tangent: Vec3; finished: boolean } {
  if (samples.length === 0) {
    return { pos: [0, 0, 1.5], tangent: [0, 1, 0], finished: true };
  }
  const total = samples[samples.length - 1].arcM;
  if (arcM <= 0) {
    return { pos: samples[0].pos, tangent: samples[0].tangent, finished: false };
  }
  if (arcM >= total) {
    const last = samples[samples.length - 1];
    return { pos: last.pos, tangent: last.tangent, finished: true };
  }
  for (let i = 0; i < samples.length - 1; i++) {
    const a = samples[i];
    const b = samples[i + 1];
    if (arcM >= a.arcM && arcM <= b.arcM) {
      const span = Math.max(1e-5, b.arcM - a.arcM);
      const u = (arcM - a.arcM) / span;
      return {
        pos: [
          a.pos[0] + (b.pos[0] - a.pos[0]) * u,
          a.pos[1] + (b.pos[1] - a.pos[1]) * u,
          a.pos[2] + (b.pos[2] - a.pos[2]) * u,
        ],
        tangent: vecNormalize(
          [
            a.tangent[0] + (b.tangent[0] - a.tangent[0]) * u,
            a.tangent[1] + (b.tangent[1] - a.tangent[1]) * u,
            a.tangent[2] + (b.tangent[2] - a.tangent[2]) * u,
          ],
          a.tangent
        ),
        finished: false,
      };
    }
  }
  const last = samples[samples.length - 1];
  return { pos: last.pos, tangent: last.tangent, finished: true };
}
