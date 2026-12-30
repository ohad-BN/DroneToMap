import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CollisionWorld } from "../../viewer/collisionWorld";
import type { SceneBounds } from "../../viewer/sceneBounds";
import { SceneMinimap } from "../SceneMinimap";

const BOUNDS: SceneBounds = {
  minX: -10,
  maxX: 10,
  minY: -10,
  maxY: 10,
  minZ: 0,
  maxZ: 3.5,
  floorZ: 0,
  ceilingZ: 3.0,
  isIndoor: true,
  centerXY: [0, 0],
  sizeXY: [20, 20],
};

describe("SceneMinimap (M4.2)", () => {
  it("supports orientation toggle, expand/collapse, and hides underlay button when no floor plan", () => {
    render(
      <SceneMinimap
        sceneBounds={BOUNDS}
        collisionWorld={null}
        trajectory={null}
        dronePos={[0, 0, 1.5]}
        droneYaw={0}
        viewerMode="playback"
        breadcrumbs={[]}
        crashEvents={[]}
      />
    );

    expect(screen.getByLabelText("Whole-scene minimap")).toBeInTheDocument();
    expect(screen.queryByLabelText("Cycle underlay")).not.toBeInTheDocument();

    const orientBtn = screen.getByLabelText("Toggle map orientation");
    expect(orientBtn).toHaveTextContent("N-UP");
    fireEvent.click(orientBtn);
    expect(orientBtn).toHaveTextContent("HDG");

    fireEvent.click(screen.getByLabelText("Expand minimap"));
    expect(screen.getByLabelText("Shrink minimap")).toBeInTheDocument();

    fireEvent.click(screen.getByLabelText("Collapse minimap"));
    expect(screen.getByLabelText("Open minimap")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Open minimap"));
    expect(screen.getByLabelText("Whole-scene minimap")).toBeInTheDocument();
  });

  it("shows underlay toggle when floorPlanMeta is present and triggers safe teleport in simulator mode", () => {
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

    const underlayBtn = screen.getByLabelText("Cycle underlay");
    expect(underlayBtn).toHaveTextContent("Both");
    fireEvent.click(underlayBtn);
    expect(underlayBtn).toHaveTextContent("Voxels");

    const canvas = document.querySelector("canvas")!;
    canvas.getBoundingClientRect = () => ({
      left: 0,
      top: 0,
      right: 212,
      bottom: 158,
      width: 212,
      height: 158,
      x: 0,
      y: 0,
      toJSON: () => {},
    });
    // Click right in the middle of the box wall -> teleport should be nudged outside!
    const downEv = new Event("pointerdown", { bubbles: true, cancelable: true });
    Object.assign(downEv, { clientX: 106, clientY: 79, button: 0, pointerId: 1 });
    const upEv = new Event("pointerup", { bubbles: true, cancelable: true });
    Object.assign(upEv, { clientX: 106, clientY: 79, button: 0, pointerId: 1 });
    fireEvent(canvas, downEv);
    fireEvent(canvas, upEv);

    expect(onTeleport).toHaveBeenCalledTimes(1);
    const target = onTeleport.mock.calls[0][0] as [number, number, number];
    expect(target).toEqual([expect.any(Number), expect.any(Number), expect.any(Number)]);
    expect(cw.isPointSolid(target), `target=${JSON.stringify(target)}`).toBe(false);
  });
});
