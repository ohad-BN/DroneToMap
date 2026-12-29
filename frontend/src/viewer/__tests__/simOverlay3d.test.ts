import { describe, expect, it } from "vitest";
import { enuToThree, verticalFovFromHorizontal } from "../simOverlay3d";

describe("simOverlay3d math (zero-lag 3D projection parity)", () => {
  it("converts ENU to Three.js Y-up right-handed coordinates", () => {
    const v = enuToThree([2, 5, 3]);
    expect(v.x).toBe(2);
    expect(v.y).toBe(3); // ENU +Z Up -> Three +Y
    expect(v.z).toBe(-5); // ENU +Y North -> Three -Z
  });

  it("matches backend horizontal FOV pinhole focal length across aspect ratios", () => {
    const width = 1920;
    const height = 1080;
    const aspect = width / height;
    const horizFov = 70;
    const fovY = verticalFovFromHorizontal(horizFov, aspect);
    const fxBackend = (width * 0.5) / Math.tan((horizFov * Math.PI) / 360);
    const fyThree = (height * 0.5) / Math.tan((fovY * Math.PI) / 360);
    expect(fyThree).toBeCloseTo(fxBackend, 6);
  });
});
