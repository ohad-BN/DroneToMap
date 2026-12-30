import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { SceneBounds } from "../../viewer/sceneBounds";
import { TrajectoryController } from "../../viewer/trajectory";
import { HologramOverview3D } from "../HologramOverview3D";

const BOUNDS: SceneBounds = {
  minX: -5,
  maxX: 5,
  minY: -5,
  maxY: 5,
  minZ: 0,
  maxZ: 3.5,
  floorZ: 0,
  ceilingZ: 3.0,
  isIndoor: true,
  centerXY: [0, 0],
  sizeXY: [10, 10],
};

describe("HologramOverview3D (M4.4)", () => {
  it("renders cutaway slider, presets, layer toggles, 409 banner, and close button gracefully", () => {
    const tc = new TrajectoryController({
      frames: [
        { frame_idx: 0, t_s: 0, pos: [0, 0, 1.5], quat_wxyz: [1, 0, 0, 0] },
        { frame_idx: 1, t_s: 1, pos: [2, 2, 1.5], quat_wxyz: [1, 0, 0, 0] },
      ],
    });
    const onRetry = vi.fn();
    const onClose = vi.fn();

    render(
      <HologramOverview3D
        trajectory={tc}
        sceneBounds={BOUNDS}
        collisionWorld={null}
        greedyMesh={null}
        tS={0}
        crashEvents={[]}
        bannerText="GPU busy"
        onRetryLive={onRetry}
        onClose={onClose}
      />
    );

    const slider = screen.getByLabelText("Vertical cutaway height") as HTMLInputElement;
    // Indoor default cuts below ceiling (3.0 - 0.35 = 2.65)
    expect(Number(slider.value)).toBeCloseTo(2.65, 2);

    fireEvent.click(screen.getByRole("button", { name: "1.5m" }));
    expect(Number(slider.value)).toBeCloseTo(1.5, 2);

    fireEvent.click(screen.getByRole("button", { name: "Full" }));
    expect(Number(slider.value)).toBeCloseTo(4.0, 2);

    const peelBtn = screen.getByRole("button", { name: "Auto-Peel" });
    expect(peelBtn).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(peelBtn);
    expect(peelBtn).toHaveAttribute("aria-pressed", "false");

    fireEvent.click(screen.getByRole("button", { name: "Try the live view again" }));
    expect(onRetry).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByLabelText("Close hologram overview"));
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
