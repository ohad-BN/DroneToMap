import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { StreetViewModal } from "../StreetViewModal";

describe("StreetViewModal (M3.5)", () => {
  it("renders metadata, stepping controls, and triggers Resume & Teleport", () => {
    const onStep = vi.fn();
    const onResume = vi.fn();
    const onTeleport = vi.fn();
    const frame = {
      frame_id: "004497",
      frame_idx: 4497,
      t_s: 150.02,
      pos: [1, 2, 3] as [number, number, number],
      quat_wxyz: [1, 0, 0, 0] as [number, number, number, number],
      format: "dual_fisheye" as const,
      has_front: true,
      has_rear: true,
      has_equirect: false,
    };

    render(
      <StreetViewModal
        open
        jobId="run-v2_indoor_0006_150_210"
        frame={frame}
        distanceM={0.42}
        prevFrameId="004477"
        nextFrameId="004517"
        renderView={vi.fn().mockRejectedValue(new Error("no renderer"))}
        initialYaw={0}
        initialPitch={0}
        onStepFrame={onStep}
        onResume={onResume}
        onTeleportHere={onTeleport}
      />
    );

    expect(screen.getByText(/REAL 360° FOOTAGE/i)).toBeInTheDocument();
    expect(screen.getByText(/#004497/)).toBeInTheDocument();

    fireEvent.click(screen.getByText("Side by side"));
    expect(screen.getByLabelText("3DGS render of the same view")).toBeInTheDocument();
    fireEvent.click(screen.getByText("Photo only"));
    expect(screen.queryByLabelText("3DGS render of the same view")).toBeNull();

    fireEvent.click(screen.getByText("Prev Frame"));
    expect(onStep).toHaveBeenCalledWith("004477");

    fireEvent.click(screen.getByText("Next Frame"));
    expect(onStep).toHaveBeenCalledWith("004517");

    fireEvent.click(screen.getByText("Teleport Here"));
    expect(onTeleport).toHaveBeenCalledWith(frame);

    fireEvent.click(screen.getByText("Resume Flight"));
    expect(onResume).toHaveBeenCalled();
  });
});
