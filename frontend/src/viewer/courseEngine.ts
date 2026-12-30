/**
 * Virtual Flight Course & Skill-Drill State Machine (M3.4).
 * Handles signed plane-crossing gate detection, Hover Box dwell timing,
 * collision penalty counting, and next-gate bearing/distance calculations.
 */

import type { CourseFile, CourseGate } from "../api/types";
import { vecDot, vecNorm, vecSub, type Vec3 } from "./cameraMath";

export interface CourseProgress {
  courseId: string;
  title: string;
  preset: CourseFile["preset"];
  activeIdx: number;
  totalGates: number;
  completed: boolean;
  started: boolean;
  elapsedS: number;
  penalties: number;
  hoverDwellProgress: number; // [0, 1] for hover_box
  nextGateDistM: number;
  nextGateBearingRad: number; // ENU heading from North toward East
}

export class CourseEngine {
  private course: CourseFile;
  private activeIdx = 0;
  private completed = false;
  private started = false;
  private elapsedS = 0;
  private penalties = 0;
  private hoverDwellS = 0;
  private wasHit = false;

  constructor(course: CourseFile) {
    this.course = course;
    this.completed = course.gates.length === 0;
  }

  public getCourse(): CourseFile {
    return this.course;
  }

  public setCourse(course: CourseFile): void {
    this.course = course;
    this.reset();
  }

  public reset(): void {
    this.activeIdx = 0;
    this.completed = this.course.gates.length === 0;
    this.started = false;
    this.elapsedS = 0;
    this.penalties = 0;
    this.hoverDwellS = 0;
    this.wasHit = false;
  }

  public getActiveGate(): CourseGate | null {
    if (this.completed || this.activeIdx >= this.course.gates.length) return null;
    return this.course.gates[this.activeIdx];
  }

  public step(
    prevPos: Vec3,
    nextPos: Vec3,
    hit: boolean,
    dtS: number,
    penaltyDelta?: number
  ): CourseProgress {
    const moveDist = vecNorm(vecSub(nextPos, prevPos));
    if (!this.started && moveDist > 0.01) {
      this.started = true;
    }
    if (this.started && !this.completed) {
      this.elapsedS += Math.max(0, dtS);
      if (penaltyDelta !== undefined) {
        this.penalties += Math.max(0, Math.floor(penaltyDelta));
      } else if (hit && !this.wasHit) {
        this.penalties += 1;
      }
    }
    this.wasHit = hit;

    const gate = this.getActiveGate();
    if (gate) {
      if (this.course.preset === "hover_box") {
        const dist = vecNorm(vecSub(nextPos, gate.pos));
        if (dist <= gate.radius_m) {
          this.hoverDwellS += Math.max(0, dtS);
          if (this.hoverDwellS >= this.course.hover_dwell_s) {
            this.activeIdx += 1;
            this.completed = this.activeIdx >= this.course.gates.length;
          }
        } else {
          this.hoverDwellS = Math.max(0, this.hoverDwellS - dtS * 0.5);
        }
      } else {
        // Signed plane crossing along gate.normal within gate.radius_m
        const d0 = vecDot(vecSub(prevPos, gate.pos), gate.normal);
        const d1 = vecDot(vecSub(nextPos, gate.pos), gate.normal);
        if (d0 <= 0 && d1 > 0) {
          const denom = d1 - d0;
          const t = denom > 1e-6 ? -d0 / denom : 0;
          const crossPos: Vec3 = [
            prevPos[0] + t * (nextPos[0] - prevPos[0]),
            prevPos[1] + t * (nextPos[1] - prevPos[1]),
            prevPos[2] + t * (nextPos[2] - prevPos[2]),
          ];
          const radialDist = vecNorm(vecSub(crossPos, gate.pos));
          if (radialDist <= gate.radius_m) {
            this.activeIdx += 1;
            if (this.activeIdx >= this.course.gates.length) {
              this.completed = true;
            }
          }
        }
      }
    }

    const nextGate = this.getActiveGate();
    let nextGateDistM = 0;
    let nextGateBearingRad = 0;
    if (nextGate) {
      const toGate = vecSub(nextGate.pos, nextPos);
      nextGateDistM = vecNorm(toGate);
      nextGateBearingRad = Math.atan2(toGate[0], toGate[1]);
    }

    return {
      courseId: this.course.id,
      title: this.course.title,
      preset: this.course.preset,
      activeIdx: this.activeIdx,
      totalGates: this.course.gates.length,
      completed: this.completed,
      started: this.started,
      elapsedS: this.elapsedS,
      penalties: this.penalties,
      hoverDwellProgress:
        this.course.preset === "hover_box"
          ? Math.min(1, this.hoverDwellS / Math.max(0.1, this.course.hover_dwell_s))
          : 0,
      nextGateDistM,
      nextGateBearingRad,
    };
  }
}
