import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { EnginesInfo, JobRecord } from "../../api/types";
import { ComputerNotice } from "../ComputerNotice";
import { LaunchJobModal, measuredSlowdown } from "../LaunchJobModal";
import { ToastProvider } from "../ToastProvider";

const mockGetTiers = vi.fn();
const mockCreateJob = vi.fn();
vi.mock("../../api/client", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../api/client")>()),
  getTiers: () => mockGetTiers(),
  listJobs: () => Promise.resolve([]),
  createJob: (payload: unknown) => mockCreateJob(payload),
}));

const levels: EnginesInfo["spirula"]["levels"] = {
  fast: { image_size: 1920, steps: 3750, max_splats: 1e6, train_s: 600 },
  standard: { image_size: 2560, steps: 7500, max_splats: 1e6, train_s: 1800 },
  best: { image_size: 2560, steps: 30000, max_splats: 2e6, train_s: 7200 },
  maximum: { image_size: 3840, steps: 50000, max_splats: 3e6, train_s: 24000 },
};

function engines(nvidia: boolean, level: EnginesInfo["spirula"]["level"], message = "told by the server"): EnginesInfo {
  return {
    nvidia,
    native: { available: nvidia, reason: nvidia ? null : "Needs an NVIDIA graphics card." },
    spirula: { level, message, installed: true, levels },
  };
}

function open(info: EnginesInfo) {
  mockGetTiers.mockResolvedValue({
    recommended_tier: "quick", vram_total_mb: 0, ram_total_mb: 16000, avail_ram_mb: 6000, nvme_cache_free_gb: 100,
    native_engine_ready: true, engines: info, tiers: [],
  });
  render(
    <ToastProvider>
      <LaunchJobModal datasetName="clip.OSV" onClose={vi.fn()} onCreated={vi.fn()} />
    </ToastProvider>
  );
  return screen.findByTestId("engine-picker");
}
const launch = () => screen.getByRole("button", { name: /Launch Pipeline/i });

describe("choice of engine", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockCreateJob.mockResolvedValue({ job_id: "j", dataset_name: "clip.OSV", status: "queued" });
  });

  it("offers both engines with an NVIDIA card, and sends the chosen Spirula quality", async () => {
    await open(engines(true, "ok"));
    expect(screen.getByRole("button", { name: /DroneToMap engine/ })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText(/TSDF\/ESDF smooth collisions/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Spirula engine/ }));
    expect(screen.queryByTestId("native-engine-card")).toBeNull();
    fireEvent.click(screen.getByRole("radio", { name: /Maximum.*3840px/ }));
    fireEvent.click(launch());
    await waitFor(() => expect(mockCreateJob).toHaveBeenCalledTimes(1));
    const sent = mockCreateJob.mock.calls[0][0];
    expect(sent).toMatchObject({ engine_version: "spirula", spirula_quality: "maximum" });
    expect(sent).not.toHaveProperty("work_res");
  });

  it("shows only Spirula without an NVIDIA card", async () => {
    await open(engines(false, "ok"));
    expect(screen.queryByRole("button", { name: /DroneToMap engine/ })).toBeNull();
    expect(screen.getByRole("status")).toHaveTextContent(/no NVIDIA graphics card.*uses the Spirula engine/);
    expect(screen.queryByText(/Advanced Parameters/)).toBeNull();
    expect(screen.getByText(/Post-training extras \(CPU\)/i)).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Best/ })).toHaveAttribute("aria-checked", "true");
  });

  it("suggests Fast on a slow computer, and explains why nothing can start on an unsuitable one", async () => {
    await open(engines(false, "slow", "built into the processor"));
    expect(screen.getByRole("alert")).toHaveTextContent("built into the processor");
    expect(screen.getByRole("radio", { name: /Fast/ })).toHaveAttribute("aria-checked", "true");
    expect(launch()).toBeEnabled();
  });

  it("does not start on a computer that cannot train", async () => {
    await open(engines(false, "unsupported", "no suitable graphics card"));
    expect(screen.getByRole("alert")).toHaveTextContent("no suitable graphics card");
    expect(launch()).toBeDisabled();
  });

  it("learns Spirula's speed from its own jobs only", () => {
    const job = {
      status: "completed", mock_mode: false, started_ts: 1000, finished_ts: 1000 + 3600 + 540,
      request: { engine_version: "spirula", spirula_quality: "standard", iters: 7500, work_res: 2560, max_gaussians: 1e6, slice_start_s: 0, slice_end_s: 60 },
      stages: [{ name: "train", status: "completed", elapsed_s: 3600 }],
    } as unknown as JobRecord;
    expect(measuredSlowdown([job], "spirula", levels)).toEqual({ train: 2, rest: 2 });
    expect(measuredSlowdown([job])).toBeNull();
  });
});

describe("ComputerNotice", () => {
  it("says on the home page what this computer cannot do", async () => {
    mockGetTiers.mockResolvedValue({ engines: engines(false, "unsupported", "no suitable graphics card") });
    const { unmount } = render(<ComputerNotice />);
    expect(await screen.findByRole("alert")).toHaveTextContent(/cannot train new models.*no suitable graphics card/);
    unmount();
    mockGetTiers.mockResolvedValue({ engines: engines(false, "ok") });
    const second = render(<ComputerNotice />);
    expect(await screen.findByRole("status")).toHaveTextContent(/no NVIDIA graphics card/);
    second.unmount();
    mockGetTiers.mockResolvedValue({ engines: engines(true, "ok") });
    const { container } = render(<ComputerNotice />);
    await new Promise((r) => setTimeout(r));
    expect(container).toBeEmptyDOMElement();
  });
});
