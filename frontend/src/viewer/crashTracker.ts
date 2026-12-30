/**
 * Pure, deterministic debounced crash & object-contact episode tracker (M4.1).
 *
 * Groups continuous wall scrapes into a single episode (tracking duration,
 * peak impact speed, and peak contact point/normal), separates Touch/Graze
 * from Hard Crash with in-place severity upgrades, and optionally filters
 * gentle floor landings. Accepts explicit `nowMs` for deterministic testing.
 */

import type { HitboxItem } from "../api/types";
import type { Vec3 } from "./cameraMath";
import { contactDedupKey, type ContactInfo, type ContactSource, type SurfaceClass } from "./flightPhysics";

export type CrashSeverity = "touch" | "crash";

export interface CrashEvent {
  id: number;
  startMs: number;
  lastMs: number;
  durationMs: number;
  severity: CrashSeverity;
  source: ContactSource;
  surfaceClass: SurfaceClass;
  pointEnu: Vec3;
  normalEnu: Vec3;
  peakImpactSpeedMps: number;
  maxPenetrationM: number;
  targetId?: string;
  targetLabel?: string;
  targetKind?: HitboxItem["kind"];
}

export interface CrashTrackerConfig {
  cooldownMs: number;
  spatialBreakM: number;
  normalBreakDeg: number;
  minTouchSpeedMps: number;
  hardCrashSpeedMps: number;
  ignoreGentleFloorLanding: boolean;
  gentleLandingMaxSpeedMps: number;
  maxHistory: number;
}

export interface CrashCountsBySurface {
  wall: number;
  floor: number;
  ceiling: number;
  object: number;
}

export interface CrashSnapshot {
  totalCount: number;
  touchCount: number;
  crashCount: number;
  bySurface: CrashCountsBySurface;
  events: CrashEvent[];
  lastEvent: CrashEvent | null;
}

export interface CrashTickResult {
  openedEvents: CrashEvent[];
  upgradedEvents: CrashEvent[];
  snapshot: CrashSnapshot;
}

interface ActiveEpisode {
  key: string;
  event: CrashEvent;
  lastPointEnu: Vec3;
  lastNormalEnu: Vec3;
}

export const DEFAULT_CRASH_TRACKER_CONFIG: CrashTrackerConfig = {
  cooldownMs: 600,
  spatialBreakM: 0.5,
  normalBreakDeg: 45,
  minTouchSpeedMps: 0.05,
  hardCrashSpeedMps: 1.2,
  ignoreGentleFloorLanding: true,
  gentleLandingMaxSpeedMps: 0.6,
  maxHistory: 200,
};

function cloneVec3(v: Vec3): Vec3 {
  return [v[0], v[1], v[2]];
}

function cloneEvent(e: CrashEvent): CrashEvent {
  return {
    ...e,
    pointEnu: cloneVec3(e.pointEnu),
    normalEnu: cloneVec3(e.normalEnu),
  };
}

function dotVec3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function distVec3(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function isFiniteVec3(v: Vec3): boolean {
  return Number.isFinite(v[0]) && Number.isFinite(v[1]) && Number.isFinite(v[2]);
}

export class CrashTracker {
  private config: CrashTrackerConfig;
  private cosNormalBreak: number;
  private nextId = 1;
  private active = new Map<string, ActiveEpisode>();
  private history: CrashEvent[] = [];
  private totalCount = 0;
  private touchCount = 0;
  private crashCount = 0;
  private bySurface: CrashCountsBySurface = { wall: 0, floor: 0, ceiling: 0, object: 0 };

  constructor(config?: Partial<CrashTrackerConfig>) {
    this.config = { ...DEFAULT_CRASH_TRACKER_CONFIG, ...config };
    this.cosNormalBreak = Math.cos((this.config.normalBreakDeg * Math.PI) / 180);
  }

  public getConfig(): CrashTrackerConfig {
    return { ...this.config };
  }

  public updateConfig(patch: Partial<CrashTrackerConfig>): void {
    this.config = { ...this.config, ...patch };
    this.cosNormalBreak = Math.cos((this.config.normalBreakDeg * Math.PI) / 180);
    if (this.history.length > this.config.maxHistory) {
      this.history = this.history.slice(this.history.length - Math.max(0, this.config.maxHistory));
    }
  }

  public reset(): void {
    this.nextId = 1;
    this.active.clear();
    this.history = [];
    this.totalCount = 0;
    this.touchCount = 0;
    this.crashCount = 0;
    this.bySurface = { wall: 0, floor: 0, ceiling: 0, object: 0 };
  }

  public recordContacts(contacts: ContactInfo[], nowMs: number): CrashTickResult {
    const tMs = Number.isFinite(nowMs) ? nowMs : 0;
    this.pruneExpiredEpisodes(tMs);

    const openedEvents: CrashEvent[] = [];
    const upgradedEvents: CrashEvent[] = [];

    for (const c of contacts) {
      if (!isFiniteVec3(c.pointEnu) || !isFiniteVec3(c.normalEnu)) continue;
      const speed = Number.isFinite(c.impactSpeedMps) ? Math.max(0, c.impactSpeedMps) : 0;
      const pen = Number.isFinite(c.penetrationM) ? Math.max(0, c.penetrationM) : 0;

      if (speed < this.config.minTouchSpeedMps) continue;
      if (
        this.config.ignoreGentleFloorLanding &&
        c.surfaceClass === "floor" &&
        speed < this.config.gentleLandingMaxSpeedMps
      ) {
        continue;
      }

      const key = contactDedupKey(c);
      const sev: CrashSeverity = speed > this.config.hardCrashSpeedMps ? "crash" : "touch";
      const existing = this.active.get(key);

      if (existing && this.canContinueEpisode(existing, c, tMs)) {
        const ep = existing.event;
        ep.lastMs = Math.max(ep.lastMs, tMs);
        ep.durationMs = Math.max(0, ep.lastMs - ep.startMs);
        existing.lastPointEnu = cloneVec3(c.pointEnu);
        existing.lastNormalEnu = cloneVec3(c.normalEnu);

        if (pen > ep.maxPenetrationM) ep.maxPenetrationM = pen;
        if (speed > ep.peakImpactSpeedMps) {
          ep.peakImpactSpeedMps = speed;
          ep.pointEnu = cloneVec3(c.pointEnu);
          ep.normalEnu = cloneVec3(c.normalEnu);
        }

        if (ep.severity === "touch" && sev === "crash") {
          ep.severity = "crash";
          this.touchCount = Math.max(0, this.touchCount - 1);
          this.crashCount += 1;
          upgradedEvents.push(cloneEvent(ep));
        }
        continue;
      }

      const event: CrashEvent = {
        id: this.nextId++,
        startMs: tMs,
        lastMs: tMs,
        durationMs: 0,
        severity: sev,
        source: c.source,
        surfaceClass: c.surfaceClass,
        pointEnu: cloneVec3(c.pointEnu),
        normalEnu: cloneVec3(c.normalEnu),
        peakImpactSpeedMps: speed,
        maxPenetrationM: pen,
        targetId: c.targetId,
        targetLabel: c.targetLabel,
        targetKind: c.targetKind,
      };

      this.active.set(key, {
        key,
        event,
        lastPointEnu: cloneVec3(c.pointEnu),
        lastNormalEnu: cloneVec3(c.normalEnu),
      });

      this.history.push(event);
      if (this.config.maxHistory > 0 && this.history.length > this.config.maxHistory) {
        this.history.splice(0, this.history.length - this.config.maxHistory);
      } else if (this.config.maxHistory <= 0) {
        this.history.length = 0;
      }

      this.totalCount += 1;
      if (sev === "crash") this.crashCount += 1;
      else this.touchCount += 1;
      this.bySurface[c.surfaceClass] += 1;

      openedEvents.push(cloneEvent(event));
    }

    return {
      openedEvents,
      upgradedEvents,
      snapshot: this.getSnapshot(),
    };
  }

  public getSnapshot(): CrashSnapshot {
    const events = this.history.map(cloneEvent);
    return {
      totalCount: this.totalCount,
      touchCount: this.touchCount,
      crashCount: this.crashCount,
      bySurface: { ...this.bySurface },
      events,
      lastEvent: events.length > 0 ? events[events.length - 1] : null,
    };
  }

  private pruneExpiredEpisodes(nowMs: number): void {
    for (const [key, ep] of this.active) {
      if (nowMs - ep.event.lastMs > this.config.cooldownMs) {
        this.active.delete(key);
      }
    }
  }

  private canContinueEpisode(ep: ActiveEpisode, c: ContactInfo, nowMs: number): boolean {
    if (nowMs - ep.event.lastMs > this.config.cooldownMs) return false;
    if (distVec3(c.pointEnu, ep.lastPointEnu) > this.config.spatialBreakM) return false;
    // Diagonal voxel walls alternate between axis-aligned normals (±X vs ±Y) every step;
    // keep strict normalBreakDeg for analytical hitboxes and floor/ceiling transitions.
    const isContinuousVoxelWall =
      c.source === "voxel" &&
      ep.event.source === "voxel" &&
      c.surfaceClass === "wall" &&
      ep.event.surfaceClass === "wall";
    if (!isContinuousVoxelWall && dotVec3(c.normalEnu, ep.lastNormalEnu) < this.cosNormalBreak) {
      return false;
    }
    return true;
  }
}
