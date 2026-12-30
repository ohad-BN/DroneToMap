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

describe("HologramOverview3D (M4.10 Diorama)", () => {
  it("defaults to Sky Crop ON, Hitboxes OFF, Z axis, and supports all-axis slicing + Flip + Box mode", () => {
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
        tS={0}
        crashEvents={[]}
        bannerText="GPU busy"
        onRetryLive={onRetry}
        onClose={onClose}
      />
    );

    // Defaults: photoreal miniature first (Hitboxes OFF, Sky Crop ON, Path ON, Crashes ON, Base ON)
    expect(screen.getByRole("button", { name: "Sky Crop" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Hitboxes" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByRole("button", { name: "Path" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Z" })).toHaveAttribute("aria-pressed", "true");

    // 50% watermelon preset moves normalized slice slider to 0.50
    fireEvent.click(screen.getByRole("button", { name: "50%" }));
    const slider = screen.getByLabelText("Slice position") as HTMLInputElement;
    expect(Number(slider.value)).toBeCloseTo(0.5, 2);

    // Full preset moves to 1.0
    fireEvent.click(screen.getByRole("button", { name: "Full" }));
    expect(Number(slider.value)).toBeCloseTo(1.0, 2);

    // Flip toggle
    const flipBtn = screen.getByRole("button", { name: "Flip" });
    expect(flipBtn).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(flipBtn);
    expect(flipBtn).toHaveAttribute("aria-pressed", "true");

    // Switch to X axis, Y axis, and Box mode
    fireEvent.click(screen.getByRole("button", { name: "X" }));
    expect(screen.getByRole("button", { name: "X" })).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(screen.getByRole("button", { name: "Y" }));
    expect(screen.getByRole("button", { name: "Y" })).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(screen.getByRole("button", { name: "Box" }));
    expect(screen.getByLabelText("Box x min")).toBeInTheDocument();
    expect(screen.getByLabelText("Box z max")).toBeInTheDocument();

    // Hitboxes toggle on
    const hbBtn = screen.getByRole("button", { name: "Hitboxes" });
    fireEvent.click(hbBtn);
    expect(hbBtn).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(screen.getByRole("button", { name: "Retry Live CUDA" }));
    expect(onRetry).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByLabelText("Close hologram overview"));
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
