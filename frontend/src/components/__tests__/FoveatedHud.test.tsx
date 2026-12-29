import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { FoveatedHud, type FoveatedHudProps } from "../FoveatedHud";

function show(props: Partial<FoveatedHudProps>) {
  const onToggleReliability = vi.fn();
  render(
    <MemoryRouter>
      <FoveatedHud
        jobId="job-1"
        connected
        fallbackActive={false}
        meta={null}
        foveatedMode="off"
        debugRing={false}
        gazeFollow={false}
        reliability={false}
        hasReliability
        hasFloorPlan={false}
        hasReflight={false}
        onOpenFloorPlan={vi.fn()}
        tool={null}
        onToggleTool={vi.fn()}
        resPreset="720p"
        showHelp={false}
        onFoveatedModeChange={vi.fn()}
        onToggleDebugRing={vi.fn()}
        onToggleGazeFollow={vi.fn()}
        onToggleReliability={onToggleReliability}
        onToggleResPreset={vi.fn()}
        onSnapshot={vi.fn()}
        onToggleHelp={vi.fn()}
        {...props}
      />
    </MemoryRouter>
  );
  return onToggleReliability;
}

describe("FoveatedHud reliability map", () => {
  it("switches on by a click and explains its colours only while it is on", () => {
    const toggle = show({});
    expect(screen.queryByLabelText("Reliability colours")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /reliability map/i }));
    expect(toggle).toHaveBeenCalledTimes(1);
  });

  it("lists the colours while the map is shown", () => {
    show({ reliability: true });
    expect(screen.getByLabelText("Reliability colours")).toHaveTextContent(/Filmed fewer than 3 times/);
  });

  it("opens the floor plan only for a model that has one", () => {
    const open = vi.fn();
    show({ hasFloorPlan: true, onOpenFloorPlan: open, videoUrl: "/v.mp4" });
    expect(screen.getByLabelText("Open the fly-through video").getAttribute("href")).toBe("/v.mp4");
    fireEvent.click(screen.getByRole("button", { name: /floor plan/i }));
    expect(open).toHaveBeenCalledTimes(1);
  });

  it("cannot be switched on for a model without a map", () => {
    show({ hasReliability: false });
    expect(screen.getByRole("button", { name: /reliability map/i })).toBeDisabled();
  });
});
