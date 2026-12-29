import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ViewerRenderRequest } from "../../api/types";
import { FakeWebSocket } from "../../test/fakeWebSocket";
import { ViewerWsClient } from "../viewerWs";

const view = (width: number) => ({ width }) as ViewerRenderRequest;
const fetchMock = vi.fn(async () => new Response("{}"));

beforeEach(() => {
  FakeWebSocket.all = [];
  fetchMock.mockClear();
  vi.stubGlobal("WebSocket", FakeWebSocket);
  vi.stubGlobal("fetch", fetchMock);
});

function connect() {
  const callbacks = { onFrame: vi.fn(), onConflict409: vi.fn(), onError: vi.fn(), onClose: vi.fn() };
  const client = new ViewerWsClient("run/1", callbacks);
  client.connect();
  return { client, callbacks, socket: FakeWebSocket.last };
}

describe("ViewerWsClient", () => {
  it("keeps one frame in flight and then asks only for the newest view", () => {
    const { client, callbacks, socket } = connect();
    expect(socket.url).toContain("/api/viewer/run%2F1/render");
    client.requestFrame(view(1));
    expect(socket.sent).toEqual([]);
    socket.open();
    client.requestFrame(view(2));
    client.requestFrame(view(3));
    expect(socket.sent.map((s) => JSON.parse(s).width)).toEqual([1]);

    const image = new Blob(["jpeg"]);
    socket.receive({ type: "frame", gpu_ms: 4 });
    socket.receive(image);
    expect(callbacks.onFrame).toHaveBeenCalledWith(image, expect.objectContaining({ gpu_ms: 4 }), view(1));
    expect(socket.sent.map((s) => JSON.parse(s).width)).toEqual([1, 3]);
  });

  it("tells a busy GPU apart from other errors and ignores garbage", () => {
    const { callbacks, socket } = connect();
    socket.open();
    socket.receive("not json");
    socket.receive({ type: "error", code: 409, detail: "training" });
    socket.receive({ type: "error" });
    expect(callbacks.onConflict409).toHaveBeenCalledWith("training");
    expect(callbacks.onError).toHaveBeenCalledWith(500, "Viewer error");
    socket.receive(new Blob(["image without its description"]));
    expect(callbacks.onFrame).not.toHaveBeenCalled();
  });

  it("frees the GPU once when released", () => {
    const { client, callbacks, socket } = connect();
    socket.open();
    client.release();
    client.release();
    client.requestFrame(view(1));
    expect(socket.sent).toEqual([JSON.stringify({ action: "release" })]);
    expect(callbacks.onClose).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledWith("/api/viewer/run%2F1/release", expect.objectContaining({ method: "POST" }));
  });
});
