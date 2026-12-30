import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { JobRecord } from "../../api/types";
import { LaunchJobModal, measuredSlowdown } from "../LaunchJobModal";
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

describe("time estimate", () => {
  const job = (over: object) =>
    ({
      status: "completed",
      mock_mode: false,
      started_ts: 1000,
      finished_ts: 1000 + 1300 + 540,
      request: { engine_version: "native", iters: 23_500, work_res: 1024, max_gaussians: 1_500_000, slice_start_s: 150, slice_end_s: 210 },
      stages: [{ name: "train", status: "completed", elapsed_s: 1300 }],
      ...over,
    }) as unknown as JobRecord;

  it("learns the speed of this computer from its last finished native job", () => {
    expect(measuredSlowdown([job({})])).toEqual({ train: 5, rest: 2 });
    expect(measuredSlowdown([job({}), job({ started_ts: 0, finished_ts: 10, mock_mode: true })])?.train).toBe(5);
    expect(measuredSlowdown([job({ status: "failed" }), job({ request: null })])).toBeNull();
  });
});

const BASE_TIERS = [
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
  {
    id: "ultra_plus",
    label: "Ultra+",
    target_gpu: "8+ GB RTX (>= 16 GB RAM)",
    m1_resize: 3200,
    m3_work_res: 1024,
    m4_work_res: 1536,
    iters: 7500,
    max_gaussians: 2200000,
    grow_grad2d: 0.00025,
    refine_every: 100,
    reset_every: 3000,
    kf_spacing_s: 0.35,
    kf_cap: 300,
    est_120s_min_s: 3600,
    est_120s_max_s: 4800,
    peak_vram_mb_est: 4500,
    est_ram_120s_mb: 7200,
    chunked: true,
    importance_sampling: true,
  },
];

describe("LaunchJobModal (M10.5)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockCreateJob.mockResolvedValue({
      job_id: "job-m10-5-test",
      dataset_name: "DJI_20261125163926_0006_D.OSV",
      status: "queued",
    });
  });

  it("auto-selects quick on 6 GB RTX and toggles NVMe fallback banner cleanly", async () => {
    mockGetTiers.mockResolvedValue({
      recommended_tier: "quick",
      vram_total_mb: 6144,
      ram_total_mb: 16384,
      avail_ram_mb: 6000,
      nvme_cache_free_gb: 250.5,
      tiers: BASE_TIERS,
    });
    const onCreated = vi.fn();
    render(
      <ToastProvider>
        <LaunchJobModal datasetName="DJI_0005_D.OSV" onClose={vi.fn()} onCreated={onCreated} />
      </ToastProvider>
    );

    expect(await screen.findByTestId("tier-card-quick")).toBeInTheDocument();
    expect(screen.getByTestId("tier-card-standard")).toBeInTheDocument();
    expect(screen.getByTestId("tier-card-ultra")).toBeInTheDocument();
    expect(screen.getByTestId("tier-card-ultra_plus")).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByTestId("tier-card-quick")).toHaveTextContent(/Auto/i);
    });

    // At 120s quick tier exceeds 25% of 6 GB free -> NVMe fallback banner
    fireEvent.change(screen.getByLabelText(/Slice Start/i), { target: { value: "0" } });
    fireEvent.change(screen.getByLabelText(/Slice End/i), { target: { value: "120" } });
    expect(screen.getByTestId("preflight-bar")).toHaveTextContent(/NVMe ring fallback enabled/i);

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

  it("uses the C++ engine whenever it is built, and leaves its recipe to the server", async () => {
    mockGetTiers.mockResolvedValue({
      recommended_tier: "quick",
      vram_total_mb: 6144,
      ram_total_mb: 16384,
      avail_ram_mb: 6000,
      nvme_cache_free_gb: 250,
      native_engine_ready: true,
      tiers: BASE_TIERS.map((t) => ({ ...t, native_iters: 23500, native_max_gaussians: 1500000 })),
    });
    render(
      <ToastProvider>
        <LaunchJobModal datasetName="clip.OSV" onClose={vi.fn()} onCreated={vi.fn()} />
      </ToastProvider>
    );
    expect(await screen.findByTestId("native-engine-card")).toBeInTheDocument();
    expect(screen.queryByTestId("tier-card-quick")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/Slice Start/i), { target: { value: "0" } });
    fireEvent.change(screen.getByLabelText(/Slice End/i), { target: { value: "240" } });
    expect(screen.getByTestId("native-engine-card")).toHaveTextContent(/1024px · 3.0M GS/);
    expect(screen.getByTestId("preflight-bar")).toHaveTextContent(/temporary disk/i);

    fireEvent.click(screen.getByRole("button", { name: /Launch Pipeline/i }));
    await waitFor(() => expect(mockCreateJob).toHaveBeenCalledTimes(1));
    const sent = mockCreateJob.mock.calls[0][0];
    expect(sent).toMatchObject({ engine_version: "native", tier: "standard", work_res: 1024, slice_end_s: 240 });
    expect(sent).not.toHaveProperty("iters");
    expect(sent).not.toHaveProperty("max_gaussians");
    expect(sent.indoor).toBe(false);

    fireEvent.click(screen.getByLabelText(/Filmed indoors/i));
    fireEvent.click(screen.getByLabelText(/High detail/i));
    fireEvent.change(screen.getByLabelText(/Slice End/i), { target: { value: "60" } });
    fireEvent.click(await screen.findByRole("button", { name: /Launch Pipeline/i }));
    await waitFor(() => expect(mockCreateJob).toHaveBeenCalledTimes(2));
    expect(mockCreateJob.mock.calls[1][0]).toMatchObject({ indoor: true, max_gaussians: 3000000 });
  });

  it("sends steps and splat limit typed by hand", async () => {
    mockGetTiers.mockResolvedValue({
      recommended_tier: "quick",
      vram_total_mb: 6144,
      ram_total_mb: 16384,
      avail_ram_mb: 6000,
      nvme_cache_free_gb: 250,
      native_engine_ready: true,
      tiers: BASE_TIERS,
    });
    render(
      <ToastProvider>
        <LaunchJobModal datasetName="clip.OSV" onClose={vi.fn()} onCreated={vi.fn()} />
      </ToastProvider>
    );
    expect(await screen.findByTestId("native-engine-card")).toHaveTextContent(/23.5k iters/);
    fireEvent.click(screen.getByRole("button", { name: /Advanced/i }));
    fireEvent.change(await screen.findByLabelText(/Iterations/i), { target: { value: "47000" } });
    fireEvent.change(screen.getByLabelText(/Max Gaussians/i), { target: { value: "3000000" } });
    fireEvent.click(screen.getByRole("button", { name: /Launch Pipeline/i }));
    await waitFor(() =>
      expect(mockCreateJob).toHaveBeenCalledWith(
        expect.objectContaining({ engine_version: "native", iters: 47000, max_gaussians: 3000000 })
      )
    );
  });

  it("warns when the C++ engine is not built, and falls back to Python", async () => {
    mockGetTiers.mockResolvedValue({
      recommended_tier: "quick",
      vram_total_mb: 6144,
      ram_total_mb: 16384,
      avail_ram_mb: 6000,
      nvme_cache_free_gb: 250,
      native_engine_ready: false,
      tiers: BASE_TIERS,
    });
    render(
      <ToastProvider>
        <LaunchJobModal datasetName="clip.OSV" onClose={vi.fn()} onCreated={vi.fn()} />
      </ToastProvider>
    );
    expect(await screen.findByRole("alert")).toHaveTextContent(/not built/i);
    fireEvent.click(screen.getByRole("button", { name: /Launch Pipeline/i }));
    await waitFor(() => expect(mockCreateJob).toHaveBeenCalledWith(expect.objectContaining({ engine_version: "v2" })));
  });

  it("auto-selects ultra_plus on 8 GB / 40 GB RAM, adapts 1536<->1280, and sets Class Hero window", async () => {
    mockGetTiers.mockResolvedValue({
      recommended_tier: "ultra_plus",
      vram_total_mb: 8188,
      ram_total_mb: 64000,
      avail_ram_mb: 40000,
      nvme_cache_free_gb: 600.0,
      tiers: BASE_TIERS,
    });
    render(
      <ToastProvider>
        <LaunchJobModal
          datasetName="DJI_20261125163926_0006_D.OSV"
          onClose={vi.fn()}
          onCreated={vi.fn()}
        />
      </ToastProvider>
    );

    const upCard = await screen.findByTestId("tier-card-ultra_plus");
    await waitFor(() => {
      expect(upCard).toHaveTextContent(/Auto/i);
    });
    // Default 25s slice -> 1536px Hero
    expect(upCard).toHaveTextContent(/1536px Hero/i);

    // Extending slice to 60s switches card to 1280px Chunked
    fireEvent.change(screen.getByLabelText(/Slice Start/i), { target: { value: "0" } });
    fireEvent.change(screen.getByLabelText(/Slice End/i), { target: { value: "60" } });
    expect(upCard).toHaveTextContent(/1280px Chunked/i);

    // Clicking Class Hero button restores [15, 40] -> 1536px Hero
    fireEvent.click(screen.getByRole("button", { name: /Sample settings/i }));
    expect(screen.getByLabelText(/Slice Start/i)).toHaveValue(15);
    expect(screen.getByLabelText(/Slice End/i)).toHaveValue(40);
    expect(upCard).toHaveTextContent(/1536px Hero/i);

    fireEvent.click(screen.getByRole("button", { name: /Launch Pipeline/i }));
    await waitFor(() => {
      expect(mockCreateJob).toHaveBeenCalledWith(
        expect.objectContaining({
          tier: "ultra_plus",
          work_res: 1536,
          chunked: true,
          importance_sampling: true,
          chunk_length_m: 22,
          chunk_overlap_kfs: 4,
          slice_start_s: 15,
          slice_end_s: 40,
        })
      );
    });
  });
});
