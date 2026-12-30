import { describe, expect, it } from "vitest";
import { CrashTracker } from "../crashTracker";
import type { ContactInfo } from "../flightPhysics";

function makeContact(overrides: Partial<ContactInfo> = {}): ContactInfo {
  return {
    pointEnu: [0, 5, 2],
    normalEnu: [0, -1, 0],
    impactSpeedMps: 0.8,
    penetrationM: 0.03,
    source: "voxel",
    surfaceClass: "wall",
    ...overrides,
  };
}

describe("CrashTracker (M4.1)", () => {
  it("counts a single wall bump as 1 event and ignores micro-noise below 0.05 m/s", () => {
    const tracker = new CrashTracker();
    const noise = tracker.recordContacts([makeContact({ impactSpeedMps: 0.03 })], 100);
    expect(noise.openedEvents).toHaveLength(0);
    expect(noise.snapshot.totalCount).toBe(0);

    const hit = tracker.recordContacts([makeContact({ impactSpeedMps: 0.7 })], 200);
    expect(hit.openedEvents).toHaveLength(1);
    expect(hit.snapshot.totalCount).toBe(1);
    expect(hit.snapshot.touchCount).toBe(1);
    expect(hit.snapshot.crashCount).toBe(0);
    expect(hit.snapshot.bySurface.wall).toBe(1);
  });

  it("groups a 2-second continuous 3 m wall slide into exactly 1 episode while preserving peak point", () => {
    const tracker = new CrashTracker();
    const peakPoint: [number, number, number] = [0.6, 5, 2];

    for (let frame = 0; frame < 120; frame++) {
      const tMs = frame * (2000 / 119);
      const x = (frame / 119) * 3.0;
      const isPeak = frame === 24;
      const speed = isPeak ? 1.55 : 0.45;
      const pt: [number, number, number] = isPeak ? peakPoint : [x, 5, 2];
      tracker.recordContacts([makeContact({ pointEnu: pt, impactSpeedMps: speed })], tMs);
    }

    const snap = tracker.getSnapshot();
    expect(snap.totalCount).toBe(1);
    expect(snap.crashCount).toBe(1);
    expect(snap.touchCount).toBe(0);
    expect(snap.events[0].durationMs).toBeCloseTo(2000, 0);
    expect(snap.events[0].peakImpactSpeedMps).toBeCloseTo(1.55, 4);
    expect(snap.events[0].pointEnu).toEqual(peakPoint);
  });

  it("groups a 45-degree diagonal voxel wall scrape into 1 episode and ignores NaN contacts (M4.5.1)", () => {
    const tracker = new CrashTracker();
    // Malformed NaN contacts are ignored cleanly
    const bad = tracker.recordContacts(
      [
        makeContact({ pointEnu: [NaN, 0, 0] }),
        makeContact({ normalEnu: [0, NaN, 0] }),
      ],
      10
    );
    expect(bad.openedEvents).toHaveLength(0);
    expect(bad.snapshot.totalCount).toBe(0);

    // Alternating 90-degree axis-aligned voxel normals on a diagonal wall -> 1 episode
    for (let i = 0; i < 20; i++) {
      const n: [number, number, number] = i % 2 === 0 ? [0, -1, 0] : [-1, 0, 0];
      tracker.recordContacts(
        [makeContact({ pointEnu: [i * 0.05, i * 0.05, 1.5], normalEnu: n, impactSpeedMps: 0.6 })],
        100 + i * 50
      );
    }
    expect(tracker.getSnapshot().totalCount).toBe(1);
  });

  it("opens a new episode on cooldown expiry, spatial jump, normal jump > 45 deg, or distinct targetId", () => {
    const tracker = new CrashTracker();

    // Base hit
    tracker.recordContacts([makeContact()], 100);
    // Cooldown exceeded (> 600 ms)
    tracker.recordContacts([makeContact()], 750);
    expect(tracker.getSnapshot().totalCount).toBe(2);

    // Spatial jump > 0.5 m without continuous contact
    tracker.recordContacts([makeContact({ pointEnu: [0.8, 5, 2] })], 800);
    expect(tracker.getSnapshot().totalCount).toBe(3);

    // Normal jump > 45 deg on an analytical hitbox opens a new episode
    tracker.recordContacts(
      [
        makeContact({
          source: "hitbox",
          surfaceClass: "object",
          targetId: "corner_box",
          pointEnu: [0.8, 5, 2],
          normalEnu: [0, -1, 0],
        }),
      ],
      820
    );
    tracker.recordContacts(
      [
        makeContact({
          source: "hitbox",
          surfaceClass: "object",
          targetId: "corner_box",
          pointEnu: [0.8, 5, 2],
          normalEnu: [-1, 0, 0],
        }),
      ],
      850
    );
    expect(tracker.getSnapshot().totalCount).toBe(5);

    // Concurrent distinct explicit hitbox objects
    tracker.recordContacts(
      [
        makeContact({
          source: "hitbox",
          surfaceClass: "object",
          targetId: "pillar_a",
          targetLabel: "Pillar A",
          pointEnu: [2, 2, 2],
        }),
        makeContact({
          source: "hitbox",
          surfaceClass: "object",
          targetId: "pillar_b",
          targetLabel: "Pillar B",
          pointEnu: [2.2, 2, 2],
        }),
      ],
      900
    );
    expect(tracker.getSnapshot().totalCount).toBe(7);
    expect(tracker.getSnapshot().bySurface.object).toBe(4);
  });

  it("upgrades an open touch episode in place to crash without inflating totalCount", () => {
    const tracker = new CrashTracker();
    const r1 = tracker.recordContacts([makeContact({ impactSpeedMps: 0.4 })], 100);
    expect(r1.openedEvents).toHaveLength(1);
    expect(r1.snapshot.touchCount).toBe(1);
    expect(r1.snapshot.crashCount).toBe(0);

    const r2 = tracker.recordContacts([makeContact({ impactSpeedMps: 1.8 })], 250);
    expect(r2.openedEvents).toHaveLength(0);
    expect(r2.upgradedEvents).toHaveLength(1);
    expect(r2.upgradedEvents[0].severity).toBe("crash");
    expect(r2.snapshot.totalCount).toBe(1);
    expect(r2.snapshot.touchCount).toBe(0);
    expect(r2.snapshot.crashCount).toBe(1);
  });

  it("filters gentle floor landings when enabled and counts hard floor slams always", () => {
    const tracker = new CrashTracker();
    const floorGentle = makeContact({
      surfaceClass: "floor",
      normalEnu: [0, 0, 1],
      impactSpeedMps: 0.3,
    });
    const floorHard = makeContact({
      surfaceClass: "floor",
      normalEnu: [0, 0, 1],
      impactSpeedMps: 1.5,
    });

    expect(tracker.recordContacts([floorGentle], 100).openedEvents).toHaveLength(0);
    expect(tracker.getSnapshot().totalCount).toBe(0);

    expect(tracker.recordContacts([floorHard], 200).openedEvents).toHaveLength(1);
    expect(tracker.getSnapshot().crashCount).toBe(1);
    expect(tracker.getSnapshot().bySurface.floor).toBe(1);

    tracker.updateConfig({ ignoreGentleFloorLanding: false });
    expect(tracker.recordContacts([floorGentle], 1000).openedEvents).toHaveLength(1);
    expect(tracker.getSnapshot().totalCount).toBe(2);
    expect(tracker.getSnapshot().touchCount).toBe(1);
  });

  it("caps stored history at maxHistory while preserving exact total counters and reset()", () => {
    const tracker = new CrashTracker({ maxHistory: 5 });
    for (let i = 0; i < 12; i++) {
      tracker.recordContacts([makeContact({ impactSpeedMps: i % 2 === 0 ? 0.5 : 2.0 })], i * 1000);
    }
    const snap = tracker.getSnapshot();
    expect(snap.totalCount).toBe(12);
    expect(snap.touchCount).toBe(6);
    expect(snap.crashCount).toBe(6);
    expect(snap.events).toHaveLength(5);
    expect(snap.lastEvent?.id).toBe(12);

    tracker.reset();
    const cleared = tracker.getSnapshot();
    expect(cleared.totalCount).toBe(0);
    expect(cleared.events).toHaveLength(0);
    expect(cleared.lastEvent).toBeNull();
  });

  it("processes 1,000 contact ticks within 10 ms budget (L3)", () => {
    const tracker = new CrashTracker();
    const t0 = performance.now();
    for (let i = 0; i < 1000; i++) {
      tracker.recordContacts(
        [
          makeContact({
            pointEnu: [i * 0.02, 5, 2],
            impactSpeedMps: i % 20 === 0 ? 1.4 : 0.4,
          }),
        ],
        i * 16.67
      );
    }
    expect(performance.now() - t0).toBeLessThan(10);
  });
});
