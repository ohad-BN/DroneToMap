import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as THREE from "three";
import { applyViewmat, BrowserFrameClient, type BrowserScene, type BrowserSceneEvents } from "../browserRenderer";
import { viewmatFromFreeCamera, type Mat4 } from "../cameraMath";

describe("applyViewmat", () => {
  it("puts a world point on the same pixel as the OpenCV camera does", () => {
    const [width, height, fovDeg] = [1280, 720, 80];
    const m = viewmatFromFreeCamera({ pos: [2, -3, 1.5], yaw: 0.7, pitch: -0.3 });
    const camera = new THREE.PerspectiveCamera();
    applyViewmat(camera, m, width, height, fovDeg);
    const f = width / 2 / Math.tan((fovDeg * Math.PI) / 360);
    // A point in front of the camera, back in world coordinates.
    const local = [0.6, -0.4, 5];
    const d = local.map((v, i) => v - m[i][3]);
    const world = [0, 1, 2].map((i) => m[0][i] * d[0] + m[1][i] * d[1] + m[2][i] * d[2]);
    const ndc = new THREE.Vector3(...(world as [number, number, number])).project(camera);
    expect(((ndc.x + 1) / 2) * width).toBeCloseTo((f * local[0]) / local[2] + width / 2, 3);
    expect(((1 - ndc.y) / 2) * height).toBeCloseTo((f * local[1]) / local[2] + height / 2, 3);
  });
});

describe("BrowserFrameClient", () => {
  const identity: Mat4 = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
  let frames: Array<() => void>;
  beforeEach(() => {
    frames = [];
    vi.stubGlobal("requestAnimationFrame", (fn: () => void) => frames.push(fn));
    vi.stubGlobal("cancelAnimationFrame", () => (frames = []));
  });
  afterEach(() => vi.unstubAllGlobals());

  function setup(ready: Promise<void> = Promise.resolve()) {
    const scene = { canvas: document.createElement("canvas"), ready, draw: vi.fn(), dispose: vi.fn() };
    let events: BrowserSceneEvents = {};
    const callbacks = { onOpen: vi.fn(), onFrame: vi.fn(), onError: vi.fn(), onClose: vi.fn() };
    const client = new BrowserFrameClient("job", (req) => (req.viewmat as Mat4) ?? null, callbacks, (_url, ev) => {
      events = ev;
      return scene as unknown as BrowserScene;
    });
    const run = () => frames.splice(0).forEach((fn) => fn());
    return { scene, callbacks, client, run, events: () => events };
  }

  it("draws only the newest request, and again when the order improves", async () => {
    const { scene, callbacks, client, run, events } = setup();
    client.connect();
    client.requestFrame({ viewmat: identity, width: 100, height: 50 });
    client.requestFrame({ viewmat: identity, width: 200, height: 100 });
    expect(scene.draw).not.toHaveBeenCalled();
    await Promise.resolve();
    await Promise.resolve();
    expect(callbacks.onOpen).toHaveBeenCalled();
    run();
    expect(scene.draw).toHaveBeenCalledTimes(1);
    expect(scene.draw).toHaveBeenCalledWith(identity, 200, 100, 70);
    expect(callbacks.onFrame.mock.calls[0][1]).toMatchObject({ width: 200, height: 100 });
    events().onDirty?.();
    run();
    expect(scene.draw).toHaveBeenCalledTimes(2);
  });

  it("reports a scene that cannot be loaded, and stops after release", async () => {
    const bad = setup(Promise.reject(new Error("404")));
    bad.client.connect();
    await new Promise((r) => setTimeout(r));
    expect(bad.callbacks.onError).toHaveBeenCalledWith(500, expect.stringContaining("404"));

    const good = setup();
    good.client.connect();
    await new Promise((r) => setTimeout(r));
    good.client.release();
    good.client.requestFrame({ viewmat: identity });
    good.run();
    expect(good.scene.dispose).toHaveBeenCalled();
    expect(good.scene.draw).not.toHaveBeenCalled();
  });
});
