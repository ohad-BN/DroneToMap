import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  getHealth,
  getNearestViewerFrame,
  getViewerFloorPlanMeta,
  renderViewerSnapshot,
  uploadOsvWithProgress,
  viewerFrameImageUrl,
  wsUrl,
} from "../client";
import type { ViewerRenderRequest } from "../types";

afterEach(() => vi.unstubAllGlobals());

const respond = (response: Response) => {
  const mock = vi.fn(async (_url: string, _init?: RequestInit) => response);
  vi.stubGlobal("fetch", mock);
  return mock;
};

describe("requests", () => {
  it("escapes ids and passes coordinates as a query", async () => {
    const mock = respond(new Response("{}"));
    await getNearestViewerFrame("a b", [1, -2.5, 0]);
    expect(mock.mock.calls[0][0]).toBe("/api/viewer/a%20b/frames/nearest?x=1&y=-2.5&z=0");
    expect(viewerFrameImageUrl("a/b", "7", "front")).toBe("/api/viewer/a%2Fb/frames/7/image?lens=front");
    expect(wsUrl("api/x")).toBe(`ws://${window.location.host}/api/x`);
  });

  it("reports the server's explanation, whatever its form", async () => {
    respond(new Response(JSON.stringify({ detail: "GPU busy" }), { status: 409 }));
    await expect(getHealth()).rejects.toMatchObject({ name: "ApiError", status: 409, detail: "GPU busy" });
    respond(new Response(JSON.stringify({ detail: [{ msg: "bad" }] }), { status: 422 }));
    await expect(getHealth()).rejects.toMatchObject({ detail: '[{"msg":"bad"}]' });
    respond(new Response("<html>", { status: 502, statusText: "Bad Gateway" }));
    await expect(getHealth()).rejects.toMatchObject({ status: 502, detail: "Bad Gateway" });
  });

  it("reads render timings from the headers", async () => {
    respond(new Response("jpeg", { headers: { "X-D2M-GPU-MS": "4.5", "X-D2M-FPS-GPU": "222" } }));
    const shot = await renderViewerSnapshot("run", {} as ViewerRenderRequest);
    expect(shot).toMatchObject({ gpuMs: 4.5, fpsGpu: 222, vramMb: 0 });
    expect(shot.blob.size).toBe(4);
  });

  it("fetches floor-plan metadata JSON (M4.2)", async () => {
    const payload = {
      origin: [-4.5, 9.2],
      metres_per_px: 0.02,
      width: 640,
      height: 480,
      floor_z: -0.8,
      cut_z: 1.1,
      area_m2: 88.4,
    };
    const mock = respond(new Response(JSON.stringify(payload), { status: 200 }));
    const meta = await getViewerFloorPlanMeta("my run");
    expect(mock.mock.calls[0][0]).toBe("/api/viewer/my%20run/floor-plan/meta");
    expect(meta).toEqual(payload);
  });
});

describe("uploadOsvWithProgress", () => {
  class FakeXhr {
    static last: FakeXhr;
    upload: { onprogress?: (ev: unknown) => void } = {};
    status = 0;
    statusText = "";
    responseText = "";
    onload = () => {};
    onerror = () => {};
    onabort = () => {};
    open = vi.fn();
    send = vi.fn();
    constructor() {
      FakeXhr.last = this;
    }
    abort() {
      this.onabort();
    }
    finish(status: number, body: string) {
      this.status = status;
      this.responseText = body;
      this.onload();
    }
  }
  const start = (onProgress?: Parameters<typeof uploadOsvWithProgress>[1]) => {
    vi.stubGlobal("XMLHttpRequest", FakeXhr);
    const handle = uploadOsvWithProgress(new File(["x"], "flight.OSV"), onProgress);
    return { handle, xhr: FakeXhr.last };
  };

  it("reports progress and returns the server's answer", async () => {
    const onProgress = vi.fn();
    const { handle, xhr } = start(onProgress);
    xhr.upload.onprogress?.({ lengthComputable: true, loaded: 25, total: 100 });
    expect(onProgress).toHaveBeenCalledWith(expect.objectContaining({ pct: 25, loaded: 25 }));
    xhr.finish(200, JSON.stringify({ name: "flight.OSV" }));
    await expect(handle.promise).resolves.toEqual({ name: "flight.OSV" });
  });

  it("fails with a reason when refused, cancelled or cut off", async () => {
    const refused = start();
    refused.xhr.finish(507, JSON.stringify({ detail: "Disk full" }));
    await expect(refused.handle.promise).rejects.toMatchObject({ status: 507, detail: "Disk full" });
    const cancelled = start();
    cancelled.handle.abort();
    await expect(cancelled.handle.promise).rejects.toMatchObject({ detail: "Upload cancelled." });
    const broken = start();
    broken.xhr.onerror();
    await expect(broken.handle.promise).rejects.toBeInstanceOf(ApiError);
  });
});
