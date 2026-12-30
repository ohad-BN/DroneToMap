import { describe, expect, it } from "vitest";
import * as THREE from "three";
import {
  createCreaseEdgeMaterial,
  createDepthPrepassMaterial,
  createHitboxFillMaterial,
  createOccludedOutlineMaterial,
  HITBOX_COLORS,
  updateHitboxUniforms,
} from "../hitboxShaders";

describe("hitboxShaders (M4.3 / M4.4 / M4.6)", () => {
  it("instantiates all semantic fill, depth-prepass & occluded outline materials", () => {
    const prepass = createDepthPrepassMaterial();
    expect(prepass.colorWrite).toBe(false);
    expect(prepass.depthWrite).toBe(true);
    expect(prepass.depthTest).toBe(true);
    expect(prepass.polygonOffset).toBe(true);
    expect(prepass.polygonOffsetFactor).toBeGreaterThan(0);
    prepass.dispose();

    const kinds = ["wall", "floor", "ceiling", "building", "obstacle", "nofly"] as const;
    for (const k of kinds) {
      const mat = createHitboxFillMaterial(k, "outline");
      expect(mat.transparent).toBe(true);
      expect(mat.depthWrite).toBe(false);
      expect((mat.uniforms.uColor.value as THREE.Color).getHex()).toBe(HITBOX_COLORS[k]);
      expect(mat.uniforms.uBaseAlpha.value).toBe(0.0);
      expect(Number.isFinite(mat.uniforms.uFresnelPow.value)).toBe(true);
      expect(mat.uniforms.uStripeMode.value).toBe(k === "nofly" ? 1.0 : 0.0);

      const outline = createOccludedOutlineMaterial(k);
      expect(outline.color.getHex()).toBe(HITBOX_COLORS[k]);
      expect(outline.depthTest).toBe(true);
      expect(outline.depthWrite).toBe(false);

      const edge = createCreaseEdgeMaterial(k);
      expect(edge.color.getHex()).toBe(HITBOX_COLORS[k]);
      mat.dispose();
      outline.dispose();
      edge.dispose();
    }
  });

  it("updates style, bubble fade, impact ripple, and cutaway clipping uniforms cleanly", () => {
    const mat = createHitboxFillMaterial("wall", "outline");
    updateHitboxUniforms(mat, "wall", {
      dronePosThree: new THREE.Vector3(1, 2, 3),
      useBubbleFade: false,
      style: "solid",
      nowS: 12.5,
      hitPosThree: new THREE.Vector3(4, 2, -1),
      hitTimeS: 12.2,
      hitColorHex: 0xfbbf24,
      clipEnabled: true,
      clipZMin: 0.2,
      clipZMax: 2.6,
      scanlineStrength: 0.6,
    });

    expect((mat.uniforms.uDronePos.value as THREE.Vector3).x).toBeCloseTo(1);
    expect(mat.uniforms.uUseBubbleFade.value).toBe(0.0);
    expect(mat.uniforms.uBaseAlpha.value).toBeCloseTo(0.42);
    expect(mat.uniforms.uNow.value).toBeCloseTo(12.5);
    expect(mat.uniforms.uHitTime.value).toBeCloseTo(12.2);
    expect(mat.uniforms.uClipEnabled.value).toBe(1.0);
    expect(mat.uniforms.uClipZMax.value).toBeCloseTo(2.6);
    expect(mat.uniforms.uScanlineStrength.value).toBeCloseTo(0.6);
    mat.dispose();
  });
});
