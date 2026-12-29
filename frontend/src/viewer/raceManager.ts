/**
 * Race Countdown, Virtual Ghost / Rival Drone & Personal Best Manager (M3.9).
 */

import type { CourseFile, GhostSample } from "../api/types";
import type { Quat4, Vec3 } from "./cameraMath";
import { sampleRacingSpline, sampleSplineAtArc, type RacingSplinePoint } from "./racingLine";

export type RacePhase = "idle" | "countdown" | "racing" | "finished";

export interface GhostPose {
  pos: Vec3;
  tangent: Vec3;
  trail: Vec3[];
  finished: boolean;
}

export interface RaceSnapshot {
  phase: RacePhase;
  countdownLabel: string | null; // "3", "2", "1", "GO!"
  raceElapsedS: number;
  bestTimeS: number | null;
  newPersonalBest: boolean;
  ghostPose: GhostPose | null;
  ghostDeltaS: number | null; // negative = player ahead of ghost
}

export class RaceManager {
  private phase: RacePhase = "idle";
  private countdownS = 0;
  private raceElapsedS = 0;
  private spline: RacingSplinePoint[] = [];
  private recordedGhost: GhostSample[] = [];
  private lastSampleT = -1;
  private ghostTrail: Vec3[] = [];
  private bestTimeS: number | null = null;
  private newPersonalBest = false;
  private aiPaceMps = 4.5;

  public startRace(course: CourseFile, aiPaceMps = 4.5): void {
    this.spline = sampleRacingSpline(course.gates, 14);
    this.phase = "countdown";
    this.countdownS = 2.4;
    this.raceElapsedS = 0;
    this.recordedGhost = [];
    this.lastSampleT = -1;
    this.ghostTrail = [];
    this.bestTimeS = course.best_time_s ?? null;
    this.newPersonalBest = false;
    this.aiPaceMps = aiPaceMps;
  }

  public stop(): void {
    this.phase = "idle";
    this.ghostTrail = [];
  }

  public getPhase(): RacePhase {
    return this.phase;
  }

  public getRecordedGhost(): GhostSample[] {
    return this.recordedGhost;
  }

  public step(
    dtS: number,
    playerPos: Vec3,
    playerQuat: Quat4,
    course: CourseFile | null,
    courseCompleted: boolean
  ): RaceSnapshot {
    if (this.phase === "idle" || !course) {
      return {
        phase: "idle",
        countdownLabel: null,
        raceElapsedS: 0,
        bestTimeS: course?.best_time_s ?? null,
        newPersonalBest: false,
        ghostPose: null,
        ghostDeltaS: null,
      };
    }

    if (this.phase === "countdown") {
      this.countdownS -= Math.max(0, dtS);
      if (this.countdownS <= 0) {
        this.phase = "racing";
      } else {
        const label =
          this.countdownS > 1.6 ? "3" : this.countdownS > 0.8 ? "2" : "1";
        return {
          phase: "countdown",
          countdownLabel: label,
          raceElapsedS: 0,
          bestTimeS: this.bestTimeS,
          newPersonalBest: false,
          ghostPose: this.sampleGhost(course, 0),
          ghostDeltaS: 0,
        };
      }
    }

    if (this.phase === "racing") {
      this.raceElapsedS += Math.max(0, dtS);
      if (this.lastSampleT < 0 || this.raceElapsedS - this.lastSampleT >= 0.1) {
        this.lastSampleT = this.raceElapsedS;
        this.recordedGhost.push({
          t_s: Number(this.raceElapsedS.toFixed(3)),
          pos: [playerPos[0], playerPos[1], playerPos[2]],
          quat_wxyz: [playerQuat[0], playerQuat[1], playerQuat[2], playerQuat[3]],
        });
      }

      if (courseCompleted) {
        this.phase = "finished";
        if (this.bestTimeS === null || this.raceElapsedS < this.bestTimeS) {
          this.bestTimeS = Number(this.raceElapsedS.toFixed(3));
          this.newPersonalBest = true;
        }
      }
    }

    const ghostPose = this.sampleGhost(course, this.raceElapsedS);
    const ghostDeltaS =
      this.bestTimeS !== null && this.phase === "finished"
        ? Number((this.raceElapsedS - this.bestTimeS).toFixed(2))
        : null;

    return {
      phase: this.phase,
      countdownLabel: this.phase === "racing" && this.raceElapsedS < 0.7 ? "GO!" : null,
      raceElapsedS: this.raceElapsedS,
      bestTimeS: this.bestTimeS,
      newPersonalBest: this.newPersonalBest,
      ghostPose,
      ghostDeltaS,
    };
  }

  private sampleGhost(course: CourseFile, tS: number): GhostPose | null {
    const samples = course.ghost_samples;
    let pos: Vec3;
    let tangent: Vec3 = [0, 1, 0];
    let finished = false;

    if (samples && samples.length >= 2) {
      if (tS <= samples[0].t_s) {
        pos = samples[0].pos;
      } else if (tS >= samples[samples.length - 1].t_s) {
        pos = samples[samples.length - 1].pos;
        finished = true;
      } else {
        pos = samples[0].pos;
        for (let i = 0; i < samples.length - 1; i++) {
          const a = samples[i];
          const b = samples[i + 1];
          if (tS >= a.t_s && tS <= b.t_s) {
            const u = (tS - a.t_s) / Math.max(1e-5, b.t_s - a.t_s);
            pos = [
              a.pos[0] + (b.pos[0] - a.pos[0]) * u,
              a.pos[1] + (b.pos[1] - a.pos[1]) * u,
              a.pos[2] + (b.pos[2] - a.pos[2]) * u,
            ];
            tangent = [b.pos[0] - a.pos[0], b.pos[1] - a.pos[1], b.pos[2] - a.pos[2]];
            break;
          }
        }
      }
    } else if (this.spline.length >= 2) {
      const res = sampleSplineAtArc(this.spline, tS * this.aiPaceMps);
      pos = res.pos;
      tangent = res.tangent;
      finished = res.finished;
    } else {
      return null;
    }

    if (
      this.ghostTrail.length === 0 ||
      Math.hypot(
        pos[0] - this.ghostTrail[this.ghostTrail.length - 1][0],
        pos[1] - this.ghostTrail[this.ghostTrail.length - 1][1],
        pos[2] - this.ghostTrail[this.ghostTrail.length - 1][2]
      ) > 0.25
    ) {
      this.ghostTrail.push(pos);
      if (this.ghostTrail.length > 24) this.ghostTrail.shift();
    }

    return { pos, tangent, trail: [...this.ghostTrail], finished };
  }
}
