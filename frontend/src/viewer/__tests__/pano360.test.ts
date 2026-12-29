import { describe, expect, it } from "vitest";
import {
  clampPanoFov,
  parseDualFisheyeRig,
  projectBodyRayToFisheyeUv,
  rotatePanoLook,
} from "../pano360";

describe("pano360 (M3.5)", () => {
  it("clamps FOV to [25, 100] and pitch to [-85, +85] deg", () => {
    expect(clampPanoFov(10)).toBe(25);
    expect(clampPanoFov(140)).toBe(100);
    expect(clampPanoFov(Number.NaN)).toBe(75);

    const rot = rotatePanoLook(0.5, 0, 0.3, 10);
    expect(rot.yaw).toBeCloseTo(0.8, 6);
    expect(rot.pitch).toBeLessThanOrEqual((85 * Math.PI) / 180 + 1e-6);
  });

  it("projects zenith and nadir rays to top/bottom optical centers", () => {
    const { top, bot } = parseDualFisheyeRig({
      top_lens: { f: 278, cx: 512, cy: 512, width: 1024, height: 1024, k1: 0, k2: 0, k3: 0, k4: 0 },
      bottom_lens: { f: 276, cx: 512, cy: 512, width: 1024, height: 1024, k1: 0, k2: 0, k3: 0, k4: 0 },
    });

    // Default top rot maps body +Z (0,0,1) -> cam -Z? Wait: DEFAULT_TOP_ROT has row2=(0,0,-1) so body -Z -> cam +Z;
    // body (0,0,-1) projects to center (0.5, 0.5) of top, and body (0,0,1) projects to center of bot.
    const topCenter = projectBodyRayToFisheyeUv([0, 0, -1], top);
    expect(topCenter.u).toBeCloseTo(0.5, 4);
    expect(topCenter.v).toBeCloseTo(0.5, 4);
    expect(topCenter.cosTheta).toBeCloseTo(1, 5);

    const botCenter = projectBodyRayToFisheyeUv([0, 0, 1], bot);
    expect(botCenter.u).toBeCloseTo(0.5, 4);
    expect(botCenter.v).toBeCloseTo(0.5, 4);
    expect(botCenter.cosTheta).toBeCloseTo(1, 5);
  });
});
