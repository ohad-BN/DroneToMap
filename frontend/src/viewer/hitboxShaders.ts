/**
 * Understandable 3-layer architectural hitbox & hologram shaders (M4.3 & M4.4).
 *
 * Implements:
 *   1. Translucent Fresnel X-Ray fill (center clear, glowing silhouettes)
 *   2. Crease-only edge outlines (paired with THREE.EdgesGeometry(geo, 30 deg))
 *   3. Local bubble fade, drone proximity heat ramp (cyan -> amber -> red),
 *      M4.1 impact shockwave ripple, and M4.4-ready Z-cutaway clipping uniforms.
 */

import * as THREE from "three";

export type HitboxRenderStyle = "outline" | "solid" | "xray";
export type HitboxScope = "local" | "full";
export type HitboxSemanticKind =
  | "wall"
  | "floor"
  | "ceiling"
  | "building"
  | "obstacle"
  | "nofly";

export interface HitboxVisibility {
  walls: boolean;
  floorCeil: boolean;
  boxes: boolean;
}

export const DEFAULT_HITBOX_VISIBILITY: HitboxVisibility = {
  walls: true,
  floorCeil: false,
  boxes: true,
};

export const HITBOX_COLORS: Record<HitboxSemanticKind, number> = {
  wall: 0x22d3ee,     // cyan
  floor: 0x64748b,    // muted slate
  ceiling: 0x6366f1,  // muted indigo
  building: 0xfb923c, // amber
  obstacle: 0xfacc15, // safety yellow
  nofly: 0xf43f5e,    // pulsing crimson
};

const VERT_SHADER = /* glsl */ `
precision highp float;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;

void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const FRAG_SHADER = /* glsl */ `
precision highp float;

uniform vec3 uColor;
uniform vec3 uDronePos;
uniform float uBaseAlpha;
uniform float uFresnelPow;
uniform float uFadeNear;
uniform float uFadeFar;
uniform float uUseBubbleFade;
uniform float uHeatDist;
uniform vec3 uHitPos;
uniform float uHitTime;
uniform vec3 uHitColor;
uniform float uNow;
uniform float uClipEnabled;
uniform float uClipZMin;
uniform float uClipZMax;
uniform float uStripeMode;
uniform float uScanlineStrength;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;

void main() {
  // Optional Z-cutaway clipping (ENU Z maps to Three.js Y)
  if (uClipEnabled > 0.5) {
    if (vWorldPos.y < uClipZMin || vWorldPos.y > uClipZMax) discard;
  }

  vec3 N = normalize(vWorldNormal);
  vec3 V = normalize(cameraPosition - vWorldPos);
  float ndotv = abs(dot(N, V));
  float fresnel = pow(max(1.0 - ndotv, 0.0), max(uFresnelPow, 0.25));

  // Local bubble fade around drone (disabled in Full Scene / Hologram mode)
  float distDrone = length(vWorldPos - uDronePos);
  float bubble = 1.0;
  if (uUseBubbleFade > 0.5) {
    bubble = 1.0 - smoothstep(uFadeNear, max(uFadeFar, uFadeNear + 0.1), distDrone);
    if (bubble <= 0.01) discard;
  }

  // Proximity heat ramp (cyan/semantic -> amber -> red when drone is close)
  float heatT = clamp(1.0 - distDrone / max(uHeatDist, 0.2), 0.0, 1.0);
  vec3 heatColor = mix(vec3(0.98, 0.75, 0.14), vec3(0.96, 0.25, 0.37), smoothstep(0.35, 0.9, heatT));
  vec3 col = mix(uColor, heatColor, heatT * 0.75);

  float alpha = (uBaseAlpha + (1.0 - uBaseAlpha) * fresnel * 0.55) * bubble;

  // Pulsing warning stripes for nofly zones
  if (uStripeMode > 0.5) {
    float stripe = sin((vWorldPos.x + vWorldPos.y + vWorldPos.z) * 10.0 - uNow * 3.0);
    float mask = smoothstep(-0.2, 0.2, stripe);
    alpha *= mix(0.45, 1.15, mask);
    col = mix(col, vec3(1.0, 0.3, 0.45), mask * 0.35);
  }

  // Subtle horizontal scanlines & laser contour near clip plane (for M4.4 Hologram)
  if (uScanlineStrength > 0.0) {
    float scan = sin(vWorldPos.y * 28.0 - uNow * 2.5) * 0.5 + 0.5;
    col += uColor * scan * uScanlineStrength * 0.22;
  }
  if (uClipEnabled > 0.5) {
    float edgeDist = abs(vWorldPos.y - uClipZMax);
    if (edgeDist < 0.08) {
      float laser = 1.0 - edgeDist / 0.08;
      col = mix(col, vec3(0.55, 0.96, 1.0), laser * 0.9);
      alpha = max(alpha, laser * 0.85);
    }
  }

  // Expanding M4.1 impact shockwave ripple
  float dtHit = uNow - uHitTime;
  if (dtHit >= 0.0 && dtHit < 0.9) {
    float ringR = dtHit * 3.2;
    float dHit = length(vWorldPos - uHitPos);
    float band = 1.0 - smoothstep(0.0, 0.22, abs(dHit - ringR));
    float fade = 1.0 - dtHit / 0.9;
    float ripple = band * fade;
    col = mix(col, uHitColor, ripple);
    alpha = max(alpha, ripple * 0.95);
  }

  gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.92));
}
`;

export interface HitboxUniformPatch {
  dronePosThree?: THREE.Vector3;
  useBubbleFade?: boolean;
  style?: HitboxRenderStyle;
  nowS?: number;
  hitPosThree?: THREE.Vector3;
  hitTimeS?: number;
  hitColorHex?: number;
  clipEnabled?: boolean;
  clipZMin?: number;
  clipZMax?: number;
  scanlineStrength?: number;
}

export function createHitboxFillMaterial(
  kind: HitboxSemanticKind,
  style: HitboxRenderStyle = "outline"
): THREE.ShaderMaterial {
  const isFloorCeil = kind === "floor" || kind === "ceiling";
  const baseAlpha =
    style === "solid"
      ? isFloorCeil
        ? 0.22
        : 0.42
      : style === "outline"
        ? 0.0
        : isFloorCeil
          ? 0.05
          : 0.11;

  return new THREE.ShaderMaterial({
    vertexShader: VERT_SHADER,
    fragmentShader: FRAG_SHADER,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uColor: { value: new THREE.Color(HITBOX_COLORS[kind]) },
      uDronePos: { value: new THREE.Vector3(0, 0, 0) },
      uBaseAlpha: { value: baseAlpha },
      uFresnelPow: { value: kind === "wall" ? 2.2 : 1.8 },
      uFadeNear: { value: 2.0 },
      uFadeFar: { value: 10.0 },
      uUseBubbleFade: { value: 1.0 },
      uHeatDist: { value: 1.5 },
      uHitPos: { value: new THREE.Vector3(0, -9999, 0) },
      uHitTime: { value: -10.0 },
      uHitColor: { value: new THREE.Color(0xfb7185) },
      uNow: { value: 0.0 },
      uClipEnabled: { value: 0.0 },
      uClipZMin: { value: -1000.0 },
      uClipZMax: { value: 1000.0 },
      uStripeMode: { value: kind === "nofly" ? 1.0 : 0.0 },
      uScanlineStrength: { value: 0.0 },
    },
  });
}

/**
 * Hardware depth-only prepass material (M4.6 Pass 1).
 *
 * Writes exact solid wall/OBB depth into the GPU Z-buffer without painting color, using
 * positive polygonOffset so Pass 2 crease outlines sitting on the same surface pass depthTest
 * cleanly while outlines behind foreground walls/objects are strictly occluded (zero X-Ray).
 */
export function createDepthPrepassMaterial(): THREE.MeshBasicMaterial {
  return new THREE.MeshBasicMaterial({
    colorWrite: false,
    depthWrite: true,
    depthTest: true,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: 1.5,
    polygonOffsetUnits: 1.5,
  });
}

/**
 * Strictly depth-occluded crisp crease outline material (M4.6 Pass 2).
 */
export function createOccludedOutlineMaterial(
  kind: HitboxSemanticKind,
  opacity = 0.88
): THREE.LineBasicMaterial {
  return new THREE.LineBasicMaterial({
    color: HITBOX_COLORS[kind],
    transparent: true,
    opacity,
    depthTest: true,
    depthWrite: false,
  });
}

export function createCreaseEdgeMaterial(
  kind: HitboxSemanticKind,
  opacity = 0.78
): THREE.LineBasicMaterial {
  return createOccludedOutlineMaterial(kind, opacity);
}

export function updateHitboxUniforms(
  mat: THREE.ShaderMaterial,
  kind: HitboxSemanticKind,
  patch: HitboxUniformPatch
): void {
  const u = mat.uniforms;
  if (patch.dronePosThree) (u.uDronePos.value as THREE.Vector3).copy(patch.dronePosThree);
  if (patch.useBubbleFade !== undefined) u.uUseBubbleFade.value = patch.useBubbleFade ? 1.0 : 0.0;
  if (patch.style !== undefined) {
    const isFloorCeil = kind === "floor" || kind === "ceiling";
    u.uBaseAlpha.value =
      patch.style === "solid"
        ? isFloorCeil
          ? 0.22
          : 0.42
        : patch.style === "outline"
          ? 0.0
          : isFloorCeil
            ? 0.05
            : 0.11;
  }
  if (patch.nowS !== undefined) u.uNow.value = patch.nowS;
  if (patch.hitPosThree) (u.uHitPos.value as THREE.Vector3).copy(patch.hitPosThree);
  if (patch.hitTimeS !== undefined) u.uHitTime.value = patch.hitTimeS;
  if (patch.hitColorHex !== undefined) (u.uHitColor.value as THREE.Color).setHex(patch.hitColorHex);
  if (patch.clipEnabled !== undefined) u.uClipEnabled.value = patch.clipEnabled ? 1.0 : 0.0;
  if (patch.clipZMin !== undefined) u.uClipZMin.value = patch.clipZMin;
  if (patch.clipZMax !== undefined) u.uClipZMax.value = patch.clipZMax;
  if (patch.scanlineStrength !== undefined) u.uScanlineStrength.value = patch.scanlineStrength;
}
