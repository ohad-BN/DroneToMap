import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { PlaybackDock } from "../PlaybackDock";

describe("PlaybackDock", () => {
  it("dispatches transport, speed, camera mode, scrub and toggle callbacks", () => {
    const handlers = {
      onTogglePlay: vi.fn(),
      onPlayForward: vi.fn(),
      onPlayReverse: vi.fn(),
      onSpeedChange: vi.fn(),
      onToggleLoop: vi.fn(),
      onScrub: vi.fn(),
      onCameraModeChange: vi.fn(),
      onReset: vi.fn(),
      onToggleRoute: vi.fn(),
      onToggleMap3D: vi.fn(),
      onInspect360: vi.fn(),
    };

    render(
      <PlaybackDock
        tS={15}
        tStart={10}
        tEnd={40}
        distanceM={12.4}
        totalLengthM={52.2}
        playing={false}
        reverse={false}
        speed={1}
        loop={true}
        cameraMode="fpv"
        showRoute={true}
        showMap3D={false}
        hasFrames={true}
        {...handlers}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "Inspect real 360 footage" }));
    expect(handlers.onInspect360).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Play backward" }));
    expect(handlers.onPlayReverse).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Play forward" }));
    expect(handlers.onPlayForward).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Play playback" }));
    expect(handlers.onTogglePlay).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "0.25×" }));
    expect(handlers.onSpeedChange).toHaveBeenCalledWith(0.25);

    fireEvent.click(screen.getByRole("button", { name: "4×" }));
    expect(handlers.onSpeedChange).toHaveBeenCalledWith(4);

    fireEvent.click(screen.getByRole("button", { name: "Chase" }));
    expect(handlers.onCameraModeChange).toHaveBeenCalledWith("chase");

    fireEvent.click(screen.getByRole("button", { name: "Overview" }));
    expect(handlers.onCameraModeChange).toHaveBeenCalledWith("overview");

    fireEvent.click(screen.getByRole("button", { name: "Reset camera to flight path" }));
    expect(handlers.onReset).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Toggle route line" }));
    expect(handlers.onToggleRoute).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Toggle 3D flight map" }));
    expect(handlers.onToggleMap3D).toHaveBeenCalledTimes(1);

    fireEvent.change(screen.getByRole("slider", { name: "Flight timeline scrubber" }), {
      target: { value: "25" },
    });
    expect(handlers.onScrub).toHaveBeenCalledWith(25);
  });
});
