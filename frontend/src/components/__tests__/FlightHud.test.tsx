import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { createSimState } from "../../viewer/flightPhysics";
import { FlightHud } from "../FlightHud";

describe("FlightHud (M3.4)", () => {
  it("renders DJI OSD metrics, heading, radar, and course gate status", () => {
    const simState = {
      ...createSimState([0, 0, 12.5], Math.PI * 0.5, "S"),
      speedMps: 8.4,
      vertSpeedMps: 1.2,
      distHomeM: 24.3,
    };
    const onInspect = vi.fn();

    render(
      <FlightHud
        visible
        simState={simState}
        gamepad={{ connected: true, id: "Xbox", profile: "xbox", axes: [0, 0, 0, 0] }}
        probes={{ front: 2.1, back: 12, left: 4.5, right: 0.9, up: 12, down: 5, minDist: 0.9 }}
        courseProgress={{
          courseId: "c1",
          title: "Path Gates",
          preset: "path_gates",
          activeIdx: 1,
          totalGates: 6,
          completed: false,
          started: true,
          elapsedS: 12.4,
          penalties: 0,
          hoverDwellProgress: 0,
          nextGateDistM: 14.2,
          nextGateBearingRad: 0.5,
        }}
        onInspect360={onInspect}
      />
    );

    expect(screen.getByText("S MODE")).toBeInTheDocument();
    expect(screen.getByText("090° E")).toBeInTheDocument();
    expect(screen.getByText("12.5m")).toBeInTheDocument();
    expect(screen.getByText("8.4m/s")).toBeInTheDocument();
    expect(screen.getByText("GATE 2/6")).toBeInTheDocument();
    expect(screen.getByText("0.9m")).toBeInTheDocument();
    expect(screen.getByText("XBOX READY")).toBeInTheDocument();
  });

  it("renders optional CrashBadge when crashSnapshot is provided (M4.1)", () => {
    const simState = createSimState([0, 0, 2], 0, "N");
    render(
      <FlightHud
        visible
        simState={simState}
        gamepad={{ connected: false, id: null, profile: "generic", axes: [0, 0, 0, 0] }}
        probes={null}
        courseProgress={null}
        crashSnapshot={{
          totalCount: 2,
          touchCount: 1,
          crashCount: 1,
          bySurface: { wall: 2, floor: 0, ceiling: 0, object: 0 },
          events: [],
          lastEvent: null,
        }}
        onInspect360={vi.fn()}
      />
    );
    expect(screen.getByText("CONTACTS 2")).toBeInTheDocument();
    expect(screen.getByText("(1C · 1T)")).toBeInTheDocument();
  });
});
