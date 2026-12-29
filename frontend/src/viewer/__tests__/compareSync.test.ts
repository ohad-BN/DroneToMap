import { describe, expect, it, vi } from "vitest";
import { compareRenderRequest, CompareSync } from "../compareSync";
import { freeCameraFromViewmat, pinholeIntrinsics, type Mat4 } from "../cameraMath";

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("compareRenderRequest", () => {
  it("renders the pano's view: same direction, position and vertical field of view", () => {
    const req = compareRenderRequest({ yaw: 0.7, pitch: -0.3, fovDeg: 75 }, [1, 2, 3], 960, 800);
    const cam = freeCameraFromViewmat(req.viewmat as Mat4);
    expect(cam.yaw).toBeCloseTo(0.7);
    expect(cam.pitch).toBeCloseTo(-0.3);
    cam.pos.forEach((v, i) => expect(v).toBeCloseTo([1, 2, 3][i]));
    const k = pinholeIntrinsics(req.width!, req.height!, req.fov_deg);
    const verticalFov = (Math.atan(req.height! / 2 / k.fy) * 360) / Math.PI;
    expect(verticalFov).toBeCloseTo(75, 1);
  });
});

describe("CompareSync", () => {
  it("shows each view with its own render and skips views that are already outdated", async () => {
    const finish: (() => void)[] = [];
    const render = vi.fn((view: number) => new Promise<string>((ok) => finish.push(() => ok(`image ${view}`))));
    const show = vi.fn();
    const sync = new CompareSync<number, string>(render, show, vi.fn());
    sync.request(1);
    sync.request(2);
    sync.request(3);
    finish[0]();
    await settle();
    finish[1]();
    await settle();
    expect(show.mock.calls).toEqual([[1, "image 1"], [3, "image 3"]]);
  });

  it("continues after a failed render and stays silent once closed", async () => {
    const show = vi.fn();
    const fail = vi.fn();
    const sync = new CompareSync<number, string>(
      (view) => (view === 1 ? Promise.reject(new Error("busy")) : Promise.resolve("ok")),
      show,
      fail
    );
    sync.request(1);
    await settle();
    sync.request(2);
    await settle();
    expect(fail).toHaveBeenCalledTimes(1);
    expect(show).toHaveBeenCalledWith(2, "ok");
    sync.request(3);
    sync.close();
    await settle();
    expect(show).toHaveBeenCalledTimes(1);
  });
});
