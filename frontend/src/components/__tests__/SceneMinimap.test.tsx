import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { TacticalMapFile } from "../../api/types";
import { CollisionWorld } from "../../viewer/collisionWorld";
import type { SceneBounds } from "../../viewer/sceneBounds";
import { SceneMinimap } from "../SceneMinimap";

const BOUNDS: SceneBounds = {
  minX: -10,
  maxX: 10,
  minY: -10,
  maxY: 10,
  minZ: 0,
  maxZ: 6.5,
  floorZ: 0,
  ceilingZ: 6.0,
  isIndoor: true,
  centerXY: [0, 0],
  sizeXY: [20, 20],
};

const TACTICAL_MAP: TacticalMapFile = {
  schema_version: "1.0",
  coordinate_frame: "ENU_right_handed_meters",
  palette: "teal_charcoal_white_v1",
  semantic_ai: "none",
  bounds: { min_x: -10, max_x: 10, min_y: -10, max_y: 10 },
  floors: [
    {
      index: 0,
      label: "F1",
      floor_z: 0,
      ceil_z: 2.9,
      slice_z_min: 1.35,
      slice_z_max: 1.95,
      seen_polys: [[[-8, -8], [8, -8], [8, 8], [-8, 8]]],
      indoor_polys: [[[-4, -4], [4, -4], [4, 4], [-4, 4]]],
      wall_polys: [[[-4, -4], [4, -4], [4, -3.7], [-4, -3.7]]],
      wall_segments: [[-4, -4, 4, -4]],
      doors: [{ x: 0, y: 4, angle_rad: 0, width_m: 0.9 }],
      poles: [{ x: 5, y: 5, r: 0.25, source: "geom" }],
      trees: [{ x: -6, y: 6, r: 0.8, source: "owlv2" }],
      cars: [{ cx: 6, cy: -6, length_m: 4.2, width_m: 1.85, yaw_rad: 0.2 }],
      stats: { wall_polys: 1, doors: 1, poles: 1, trees: 1, cars: 1, suppressed_clutter_cells: 4 },
    },
    {
      index: 1,
      label: "F2",
      floor_z: 3.0,
      ceil_z: 5.9,
      slice_z_min: 4.35,
      slice_z_max: 4.95,
      seen_polys: [],
      indoor_polys: [],
      wall_polys: [],
      wall_segments: [],
      doors: [],
      poles: [],
      trees: [],
      cars: [],
      stats: { wall_polys: 0, doors: 0, poles: 0, trees: 0, cars: 0, suppressed_clutter_cells: 0 },
    },
  ],
};

describe("SceneMinimap (M4.2 / M4.9)", () => {
  it("starts as a circular Heading-Up compass radar, switches floors, expands to blueprint, and collapses", () => {
    render(
      <SceneMinimap
        sceneBounds={BOUNDS}
        collisionWorld={null}
        trajectory={null}
        tacticalMap={TACTICAL_MAP}
        dronePos={[0, 0, 1.5]}
        droneYaw={0}
        viewerMode="playback"
        breadcrumbs={[]}
        crashEvents={[]}
      />
    );

    expect(screen.getByLabelText("Whole-scene minimap")).toBeInTheDocument();

    // Default compact radar is Heading-Up (drone centered)
    const orientBtn = screen.getByLabelText("Toggle map orientation");
    expect(orientBtn).toHaveTextContent("HDG");
    fireEvent.click(orientBtn);
    expect(orientBtn).toHaveTextContent("N-UP");

    // Multi-floor switcher cycles Auto -> F1 -> F2 -> Auto
    const floorBtn = screen.getByLabelText("Switch floor level");
    expect(floorBtn).toHaveTextContent("AUTO·F1");
    fireEvent.click(floorBtn);
    expect(floorBtn).toHaveTextContent("F1");
    fireEvent.click(floorBtn);
    expect(floorBtn).toHaveTextContent("F2");
    fireEvent.click(floorBtn);
    expect(floorBtn).toHaveTextContent("AUTO·F1");

    // Expand to full-scene tactical blueprint with legend
    fireEvent.click(screen.getByLabelText("Expand minimap"));
    expect(screen.getByText("TACTICAL MAP")).toBeInTheDocument();
    expect(screen.getByText("Indoor")).toBeInTheDocument();
    expect(screen.getByText("Outdoor")).toBeInTheDocument();
    expect(screen.getByText("Tree/Pole")).toBeInTheDocument();
    expect(screen.getByText("Car")).toBeInTheDocument();
    expect(screen.getByLabelText("Shrink minimap")).toBeInTheDocument();

    fireEvent.click(screen.getByLabelText("Collapse minimap"));
    expect(screen.getByLabelText("Open minimap")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Open minimap"));
    expect(screen.getByLabelText("Whole-scene minimap")).toBeInTheDocument();
  });

  it("shows underlay toggle in expanded mode and triggers safe teleport in simulator mode", () => {
    const onTeleport = vi.fn();
    const cw = CollisionWorld.fromBoxesOnly([
      {
        id: "w1",
        label: "Wall",
        type: "aabb",
        kind: "building",
        center: [0, 0, 1.5],
        size: [2, 2, 4],
      },
    ]);

    render(
      <SceneMinimap
        sceneBounds={BOUNDS}
        collisionWorld={cw}
        trajectory={null}
        floorPlanUrl="/api/viewer/job/floor-plan"
        floorPlanMeta={{
          origin: [-10, 10],
          metres_per_px: 0.02,
          width: 1000,
          height: 1000,
          floor_z: 0,
          cut_z: 1.9,
          area_m2: 100,
        }}
        dronePos={[0, 0, 1.5]}
        droneYaw={0}
        viewerMode="simulator"
        breadcrumbs={[]}
        crashEvents={[]}
        onTeleport={onTeleport}
      />
    );

    // Expand to see underlay cycle & full tactical blueprint
    fireEvent.click(screen.getByLabelText("Expand minimap"));
    const underlayBtn = screen.getByLabelText("Cycle underlay");
    expect(underlayBtn).toHaveTextContent("Both");
    fireEvent.click(underlayBtn);
    expect(underlayBtn).toHaveTextContent("Map");

    const canvas = document.querySelector("canvas")!;
    canvas.getBoundingClientRect = () => ({
      left: 0,
      top: 0,
      right: 480,
      bottom: 364,
      width: 480,
      height: 364,
      x: 0,
      y: 0,
      toJSON: () => {},
    });
    // Click right in the middle of the box wall -> teleport must be nudged safely outside!
    const downEv = new Event("pointerdown", { bubbles: true, cancelable: true });
    Object.assign(downEv, { clientX: 240, clientY: 182, button: 0, pointerId: 1 });
    const upEv = new Event("pointerup", { bubbles: true, cancelable: true });
    Object.assign(upEv, { clientX: 240, clientY: 182, button: 0, pointerId: 1 });
    fireEvent(canvas, downEv);
    fireEvent(canvas, upEv);

    expect(onTeleport).toHaveBeenCalledTimes(1);
    const target = onTeleport.mock.calls[0][0] as [number, number, number];
    expect(cw.isPointSolid(target), `target=${JSON.stringify(target)}`).toBe(false);
  });
});
