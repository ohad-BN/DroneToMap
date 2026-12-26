import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ToastProvider } from "../../components/ToastProvider";
import { validateOsvFile } from "../../components/UploadDropzone";
import { DatasetsPage } from "../../pages/DatasetsPage";

const mockGetDatasets = vi.fn();
const mockListJobs = vi.fn();
const mockCreateJob = vi.fn();

vi.mock("../../api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../api/client")>();
  return {
    ...actual,
    getDatasets: () => mockGetDatasets(),
    listJobs: () => mockListJobs(),
    createJob: (payload: unknown) => mockCreateJob(payload),
  };
});

describe("DatasetsPage & Upload validation", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetDatasets.mockResolvedValue([
      {
        name: "DJI_20261125163318_0005_D.OSV",
        source: "data_dir",
        size_bytes: 6_300_000_000,
        size_mb: 6024.7,
        modified_ts: 1764080000,
      },
    ]);
    mockListJobs.mockResolvedValue([
      {
        job_id: "run-m6_slice_30s",
        dataset_name: "DJI_20261125163318_0005_D.OSV",
        status: "completed",
        current_stage: null,
        progress_pct: 100,
        created_ts: 1764090000,
        updated_ts: 1764090000,
        started_ts: 1764090000,
        finished_ts: 1764090000,
        peak_vram_mb: 323.29,
        error: null,
        read_only: true,
        source_run_dir: "C:\\d2m_cache\\runs\\m6_slice_30s",
        mock_mode: false,
        request: null,
        stages: [],
        metrics: {
          scene_path: "C:\\d2m_cache\\runs\\m5_slice_30s\\splat.ply",
          fps_median: 278.22,
          gaussian_count: 425510,
        },
      },
    ]);
    mockCreateJob.mockResolvedValue({
      job_id: "job-mock-1",
      dataset_name: "DJI_20261125163318_0005_D.OSV",
      status: "queued",
    });
  });

  it("validates .OSV file extensions, empty files and macOS sidecars", () => {
    expect(validateOsvFile(new File(["data"], "video.mp4"))).toMatch(/\.OSV/i);
    expect(validateOsvFile(new File(["stub"], "._DJI_0005.OSV"))).toMatch(/AppleDouble/i);
    expect(validateOsvFile(new File([], "empty.OSV"))).toMatch(/empty/i);
    expect(validateOsvFile(new File(["ok"], "flight.OSV"))).toBeNull();
  });

  it("renders Ready-to-Fly hero card and enforces slice validation in LaunchJobModal", async () => {
    render(
      <MemoryRouter>
        <ToastProvider>
          <DatasetsPage />
        </ToastProvider>
      </MemoryRouter>
    );

    const flyLink = await screen.findByRole("link", { name: /Fly in 3D/i });
    expect(flyLink).toHaveAttribute("href", "/viewer/run-m6_slice_30s");

    fireEvent.click(screen.getByRole("button", { name: /Reconstruct/i }));
    const startInput = await screen.findByLabelText(/Slice Start/i);
    const endInput = screen.getByLabelText(/Slice End/i);

    fireEvent.change(startInput, { target: { value: "40" } });
    fireEvent.change(endInput, { target: { value: "20" } });
    expect(screen.getByRole("alert")).toHaveTextContent(/strictly greater/i);
    expect(screen.getByRole("button", { name: /Launch Pipeline/i })).toBeDisabled();

    fireEvent.change(startInput, { target: { value: "10" } });
    fireEvent.change(endInput, { target: { value: "25" } });
    fireEvent.click(screen.getByRole("switch", { name: "Fast Mock Run" }));

    fireEvent.click(screen.getByRole("button", { name: /Start Mock Run/i }));
    await waitFor(() => {
      expect(mockCreateJob).toHaveBeenCalledWith(
        expect.objectContaining({
          dataset_name: "DJI_20261125163318_0005_D.OSV",
          slice_start_s: 10,
          slice_end_s: 25,
          mock_mode: true,
        })
      );
    });
  });
});
