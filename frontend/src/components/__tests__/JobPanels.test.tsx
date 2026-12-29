import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { StageCheckpoint } from "../../api/types";
import { LogConsole } from "../LogConsole";
import { StageTimeline } from "../StageTimeline";
import { ToastProvider } from "../ToastProvider";
import { VramGauge } from "../VramGauge";

const stage = (name: string, status: string, elapsed_s: number | null = null) =>
  ({ name, status, elapsed_s }) as StageCheckpoint;

describe("StageTimeline", () => {
  it("shows the state and time of every stage", () => {
    render(
      <StageTimeline
        progressPct={41.6}
        stages={[stage("extract", "completed", 55.04), stage("depth", "skipped"), stage("train", "running")]}
      />
    );
    expect(screen.getByText("42%")).toBeInTheDocument();
    expect(screen.getByText("55.0s")).toBeInTheDocument();
    expect(screen.getByText("Skipped (M9 single_lens)")).toBeInTheDocument();
    expect(screen.getByText("running")).toBeInTheDocument();
  });

  it("explains runs that were imported without stages", () => {
    render(<StageTimeline progressPct={100} stages={[]} readOnly />);
    expect(screen.getByText("Pre-Built Completed Run")).toBeInTheDocument();
  });
});

describe("VramGauge", () => {
  it("shows live, peak and limit", () => {
    render(<VramGauge allocatedMb={1200.04} peakMb={1490} totalMb={6144} hardLimitMb={5000} />);
    expect(screen.getByText("1200.0 MB")).toBeInTheDocument();
    expect(screen.getByText("1490.0 MB")).toBeInTheDocument();
    expect(screen.getByText("Cap 5000 / 6144 MB")).toBeInTheDocument();
  });
});

describe("LogConsole", () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
  });

  it("filters lines without regard to case and copies all of them", async () => {
    const writeText = vi.fn(async () => {});
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });
    render(
      <ToastProvider>
        <LogConsole lines={["Loading images", "ERROR out of memory"]} />
      </ToastProvider>
    );
    fireEvent.change(screen.getByPlaceholderText("Filter logs…"), { target: { value: "error" } });
    expect(screen.queryByText("Loading images")).toBeNull();
    expect(screen.getByText("ERROR out of memory")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Copy logs"));
    expect(writeText).toHaveBeenCalledWith("Loading images\nERROR out of memory");
    expect(await screen.findByText("Logs copied")).toBeInTheDocument();
    vi.unstubAllGlobals();
  });
});
