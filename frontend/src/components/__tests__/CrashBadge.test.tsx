import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { CrashSnapshot } from "../../viewer/crashTracker";
import { CrashBadge } from "../CrashBadge";

const EMPTY_SNAP: CrashSnapshot = {
  totalCount: 0,
  touchCount: 0,
  crashCount: 0,
  bySurface: { wall: 0, floor: 0, ceiling: 0, object: 0 },
  events: [],
  lastEvent: null,
};

const POPULATED_SNAP: CrashSnapshot = {
  totalCount: 3,
  touchCount: 1,
  crashCount: 2,
  bySurface: { wall: 1, floor: 0, ceiling: 1, object: 1 },
  events: [
    {
      id: 1,
      startMs: 100,
      lastMs: 1400,
      durationMs: 1300,
      severity: "touch",
      source: "voxel",
      surfaceClass: "wall",
      pointEnu: [0, 2, 1.5],
      normalEnu: [0, -1, 0],
      peakImpactSpeedMps: 0.8,
      maxPenetrationM: 0.02,
    },
    {
      id: 2,
      startMs: 2000,
      lastMs: 2000,
      durationMs: 0,
      severity: "crash",
      source: "hitbox",
      surfaceClass: "object",
      pointEnu: [1, 2, 1.5],
      normalEnu: [-1, 0, 0],
      peakImpactSpeedMps: 2.3,
      maxPenetrationM: 0.06,
      targetId: "pillar_1",
      targetLabel: "Concrete Pillar",
      targetKind: "obstacle",
    },
    {
      id: 3,
      startMs: 3000,
      lastMs: 3000,
      durationMs: 0,
      severity: "crash",
      source: "voxel",
      surfaceClass: "ceiling",
      pointEnu: [1, 1, 3.0],
      normalEnu: [0, 0, -1],
      peakImpactSpeedMps: 1.7,
      maxPenetrationM: 0.04,
    },
  ],
  lastEvent: null,
};

describe("CrashBadge (M4.1)", () => {
  it("renders neutral zero state and empty log message when opened", () => {
    const onToggle = vi.fn();
    const onReset = vi.fn();
    render(
      <CrashBadge
        snapshot={EMPTY_SNAP}
        ignoreGentleLanding
        onToggleIgnoreGentleLanding={onToggle}
        onReset={onReset}
      />
    );

    const btn = screen.getByRole("button", { name: "Crash and contact counter" });
    expect(btn).toHaveTextContent("CONTACTS 0");
    fireEvent.click(btn);
    expect(screen.getByText("No contacts recorded")).toBeInTheDocument();
  });

  it("renders mixed counts, surface breakdown, event list, toggle, and reset callbacks", () => {
    const onToggle = vi.fn();
    const onReset = vi.fn();
    render(
      <CrashBadge
        snapshot={POPULATED_SNAP}
        ignoreGentleLanding
        onToggleIgnoreGentleLanding={onToggle}
        onReset={onReset}
      />
    );

    const btn = screen.getByRole("button", { name: "Crash and contact counter" });
    expect(btn).toHaveTextContent("CONTACTS 3");
    expect(btn).toHaveTextContent("(2C · 1T)");

    fireEvent.click(btn);
    expect(screen.getByText("Concrete Pillar")).toBeInTheDocument();
    expect(screen.getByText("2.3m/s")).toBeInTheDocument();
    expect(screen.getByText("Wall")).toBeInTheDocument();
    expect(screen.getByText("1.3s")).toBeInTheDocument();
    expect(screen.getAllByText("Ceiling")).toHaveLength(2);
    expect(screen.getByText("1.7m/s")).toBeInTheDocument();

    const checkbox = screen.getByLabelText("Ignore gentle landings");
    fireEvent.click(checkbox);
    expect(onToggle).toHaveBeenCalledWith(false);

    fireEvent.click(screen.getByRole("button", { name: "Reset" }));
    expect(onReset).toHaveBeenCalledTimes(1);
  });
});
