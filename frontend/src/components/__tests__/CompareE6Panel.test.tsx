import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { CompareE6Response } from "../../api/types";
import { CompareE6Panel } from "../CompareE6Panel";

const SAMPLE_COMPARE: CompareE6Response = {
  candidate_run_id: "m5_slice_30s",
  baseline_run_id: "e6",
  dataset: "DJI_20261125163318_0005_D.OSV",
  deltas: {
    psnr_onpath_db: -5.092,
    ssim_onpath: -0.2195,
    lpips_onpath: null,
    psnr_offpath_1_4m_db: -5.7005,
    path_closure_horiz_m: 46.1326,
    path_closure_vert_m: 5.4404,
  },
  speedups: {
    total_x: 7.681,
    pose_x: 52.932,
  },
  vram: {
    peak_vram_mb: 893.85,
    limit_mb: 7200,
    pass: true,
  },
  warnings: ["WARN_DRIFT: horizontal closure exceeds 0.50 m target."],
};

describe("CompareE6Panel", () => {
  it("displays exact verbatim speedups, deltas, VRAM pass badge and warnings", () => {
    render(<CompareE6Panel data={SAMPLE_COMPARE} />);

    expect(screen.getAllByText("7.681×").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("52.932×").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("-5.092 dB").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("-0.2195")).toBeInTheDocument();
    expect(screen.getByText("n/a")).toBeInTheDocument();
    expect(screen.getByText("-5.7005 dB")).toBeInTheDocument();
    // Another recording: how far its flight ended from its start says nothing about this one
    expect(screen.queryByText("+46.1326 m")).toBeNull();
    expect(screen.getByText("893.85")).toBeInTheDocument();
    expect(screen.getByText("Graphics memory within the limit")).toBeInTheDocument();
    expect(
      screen.getByText("WARN_DRIFT: horizontal closure exceeds 0.50 m target.")
    ).toBeInTheDocument();
  });

  it("says when the memory limit was exceeded", () => {
    render(
      <CompareE6Panel
        data={{
          ...SAMPLE_COMPARE,
          vram: { peak_vram_mb: 7500, limit_mb: 7200, pass: false },
        }}
      />
    );
    expect(screen.getByText("Graphics memory over the limit")).toBeInTheDocument();
  });
});
