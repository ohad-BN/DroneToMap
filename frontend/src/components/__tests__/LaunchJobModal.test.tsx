import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { LaunchJobModal } from "../LaunchJobModal";
import { ToastProvider } from "../ToastProvider";

const mockGetTiers = vi.fn();
const mockCreateJob = vi.fn();

vi.mock("../../api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../api/client")>();
  return {
    ...actual,
    getTiers: () => mockGetTiers(),
    createJob: (payload: unknown) => mockCreateJob(payload),
  };
});

const TIERS_6GB = {
  recommended_tier: "quick",
  vram_total_mb: 6144,
  ram_total_mb: 16384,
  avail_ram_mb: 6000,
  nvme_cache_free_gb: 250.5,
  tiers: [
    {
      id: "quick",
      label: "Quick / 6 GB",
      target_gpu: "6 GB RTX / low RAM",
      m1_resize: 2048,
      m3_work_res: 768,
      m4_work_res: 768,
      iters: 16000,
      max_gaussians: 600000,
      grow_grad2d: 0.00075,
      refine_every: 150,
      reset_every: 3000,
      kf_spacing_s: 1.1,
      kf_cap: 110,
      est_120s_min_s: 660,
      est_120s_max_s: 780,
      peak_vram_mb_est: 1500,
      est_ram_120s_mb: 1800,
    },
    {
      id: "standard",
      label: "Standard",
      target_gpu: "RTX 4070 8 GB",
      m1_resize: 2560,
      m3_work_res: 1024,
      m4_work_res: 1024,
      iters: 20000,
      max_gaussians: 900000,
      grow_grad2d: 0.00075,
      refine_every: 150,
      reset_every: 3000,
      kf_spacing_s: 0.92,
      kf_cap: 135,
      est_120s_min_s: 1140,
      est_120s_max_s: 1320,
      peak_vram_mb_est: 2500,
      est_ram_120s_mb: 3800,
    },
    {
      id: "ultra",
      label: "Ultra Detail",
      target_gpu: "8+ GB RTX / desktop",
      m1_resize: 3200,
      m3_work_res: 1024,
      m4_work_res: 1024,
      iters: 25000,
      max_gaussians: 1200000,
      grow_grad2d: 0.0005,
      refine_every: 100,
      reset_every: 3000,
      kf_spacing_s: 0.65,
      kf_cap: 190,
      est_120s_min_s: 1800,
      est_120s_max_s: 2100,
      peak_vram_mb_est: 3000,
      est_ram_120s_mb: 5500,
    },
  ],
};

describe("LaunchJobModal (M10.P4)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetTiers.mockResolvedValue(TIERS_6GB);
    mockCreateJob.mockResolvedValue({
      job_id: "job-m10-test",
      dataset_name: "DJI_0005_D.OSV",
      status: "queued",
    });
  });

  it("auto-selects recommended quick tier, shows NVMe fallback banner, and updates ETA dynamically", async () => {
    const onCreated = vi.fn();
    render(
      <ToastProvider>
        <LaunchJobModal datasetName="DJI_0005_D.OSV" onClose={vi.fn()} onCreated={onCreated} />
      </ToastProvider>
    );

    // All 3 preset cards render
    expect(await screen.findByTestId("tier-card-quick")).toBeInTheDocument();
    expect(screen.getByTestId("tier-card-standard")).toBeInTheDocument();
    expect(screen.getByTestId("tier-card-ultra")).toBeInTheDocument();

    // Auto-selects quick and shows NVMe fallback banner (est 1.8 GB > 25% of 6 GB free)
    await waitFor(() => {
      expect(screen.getByTestId("preflight-bar")).toHaveTextContent(/NVMe ring fallback enabled/i);
    });
    expect(screen.getByTestId("tier-card-quick")).toHaveTextContent(/Auto/i);

    // ETA updates when sliceEnd changes from 120s to 30s
    const etaBefore = screen.getByText(/Est\./i).textContent;
    fireEvent.change(screen.getByLabelText(/Slice End/i), { target: { value: "30" } });
    const etaAfter = screen.getByText(/Est\./i).textContent;
    expect(etaAfter).not.toBe(etaBefore);
    expect(etaAfter).toMatch(/for 30 s/i);

    // At 30s quick tier fits comfortably in 6 GB free RAM -> Fast RAM Cache
    expect(screen.getByTestId("preflight-bar")).toHaveTextContent(/Fast RAM Cache/i);

    // Switch back to 120s, submit, verify single_lens & repair_blindspots: false
    fireEvent.change(screen.getByLabelText(/Slice End/i), { target: { value: "120" } });
    fireEvent.click(screen.getByRole("button", { name: /Launch Pipeline/i }));

    await waitFor(() => {
      expect(mockCreateJob).toHaveBeenCalledWith(
        expect.objectContaining({
          dataset_name: "DJI_0005_D.OSV",
          tier: "quick",
          camera_mode: "single_lens",
          repair_blindspots: false,
          nvme_fallback: true,
        })
      );
    });
    expect(onCreated).toHaveBeenCalledTimes(1);
  });
});
