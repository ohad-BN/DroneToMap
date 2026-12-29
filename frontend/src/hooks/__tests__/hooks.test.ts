import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getHealth, getJob, getJobLogs } from "../../api/client";
import type { HealthResponse, JobRecord } from "../../api/types";
import { FakeWebSocket } from "../../test/fakeWebSocket";
import { useHealth } from "../useHealth";
import { useJobStream } from "../useJobStream";

vi.mock("../../api/client", async (original) => ({
  ...(await original<typeof import("../../api/client")>()),
  getHealth: vi.fn(),
  getJob: vi.fn(),
  getJobLogs: vi.fn(),
}));

const job = (status: string, progress_pct: number) =>
  ({ job_id: "j", status, progress_pct, stages: [], current_stage: "train", error: null }) as unknown as JobRecord;

beforeEach(() => {
  FakeWebSocket.all = [];
  vi.stubGlobal("WebSocket", FakeWebSocket);
});
afterEach(() => vi.unstubAllGlobals());

describe("useJobStream", () => {
  it("follows a running job and reloads it when it ends", async () => {
    vi.mocked(getJob).mockResolvedValue(job("running", 10));
    vi.mocked(getJobLogs).mockResolvedValue({ job_id: "j", lines: ["first"] });
    const { result, unmount } = renderHook(() => useJobStream("j"));
    await waitFor(() => expect(result.current.job?.progress_pct).toBe(10));

    const socket = FakeWebSocket.last;
    act(() => {
      socket.open();
      socket.receive("not json");
      socket.receive({ type: "update", progress_pct: 60, vram_mb: 1490, log_lines: ["second"] });
    });
    expect(result.current).toMatchObject({ wsConnected: true, liveVramMb: 1490, logLines: ["first", "second"] });
    expect(result.current.job?.progress_pct).toBe(60);

    vi.mocked(getJob).mockResolvedValue(job("completed", 100));
    act(() => socket.receive({ type: "terminal", status: "completed" }));
    await waitFor(() => expect(result.current.job?.progress_pct).toBe(100));
    unmount();
    expect(socket.readyState).toBe(FakeWebSocket.CLOSED);
  });

  it("shows why a job cannot be loaded", async () => {
    vi.mocked(getJob).mockRejectedValue(new Error("no server"));
    const { result } = renderHook(() => useJobStream("j"));
    await waitFor(() => expect(result.current.error).toBe("no server"));
    expect(result.current.loading).toBe(false);
  });
});

describe("useHealth", () => {
  it("notices the server going away and coming back", async () => {
    const ok = { status: "ok" } as unknown as HealthResponse;
    vi.mocked(getHealth).mockResolvedValueOnce(ok).mockRejectedValueOnce(new Error("down")).mockResolvedValue(ok);
    const { result, unmount } = renderHook(() => useHealth(60_000));
    await waitFor(() => expect(result.current.online).toBe(true));
    await act(() => result.current.refresh());
    expect(result.current.online).toBe(false);
    await act(() => result.current.refresh());
    expect(result.current.online).toBe(true);
    unmount();
  });
});
