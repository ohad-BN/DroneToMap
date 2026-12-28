/**
 * Three.js 360-degree Pano & Raw Dual-Fisheye GLSL Renderer (M3.5).
 * Supports equirectangular textures AND raw unstitched dual-fisheye
 * (front + rear from osv-extract) aligned in ENU via quat_wxyz.
 */

import * as THREE from "three";
import { clamp, quatNormalize, quatRotateVec, sanitizeFinite, type Quat4, type Vec3 } from "./cameraMath";

export interface FisheyeLensUniform {
  f: number;
  cx: number;
  cy: number;
  k1: number;
  k2: number;
  k3: number;
  k4: number;
  width: number;
  height: number;
  rot3x3: number[]; // row-major 9 floats: R_cam_from_body
}

const DEFAULT_TOP_ROT = [0, 1, 0, 1, 0, 0, 0, 0, -1];
const DEFAULT_BOT_ROT = [0, 1, 0, -1, 0, 0, 0, 0, 1];

export function clampPanoFov(fovDeg: number): number {
  return clamp(sanitizeFinite(fovDeg, 75), 25, 100);
}

export function rotatePanoLook(
  yaw: number,
  pitch: number,
  dYaw: number,
  dPitch: number
): { yaw: number; pitch: number } {
  const maxP = (85 * Math.PI) / 180;
  return {
    yaw: sanitizeFinite(yaw, 0) + sanitizeFinite(dYaw, 0),
    pitch: clamp(sanitizeFinite(pitch, 0) + sanitizeFinite(dPitch, 0), -maxP, maxP),
  };
}

function parseLens(raw: Record<string, unknown> | undefined, ext: Record<string, unknown> | undefined, defaultRot: number[]): FisheyeLensUniform {
  const w = Number(raw?.width ?? 1024) || 1024;
  const h = Number(raw?.height ?? 1024) || 1024;
  const mat = ext?.R_cam_from_body_3x3 as number[][] | undefined;
  const rot3x3 =
    Array.isArray(mat) && mat.length === 3
      ? [
          Number(mat[0][0]), Number(mat[0][1]), Number(mat[0][2]),
          Number(mat[1][0]), Number(mat[1][1]), Number(mat[1][2]),
          Number(mat[2][0]), Number(mat[2][1]), Number(mat[2][2]),
        ]
      : defaultRot;
  return {
    f: Number(raw?.f ?? w * 0.275),
    cx: Number(raw?.cx ?? w * 0.5),
    cy: Number(raw?.cy ?? h * 0.5),
    k1: Number(raw?.k1 ?? 0),
    k2: Number(raw?.k2 ?? 0),
    k3: Number(raw?.k3 ?? 0),
    k4: Number(raw?.k4 ?? 0),
    width: w,
    height: h,
    rot3x3,
  };
}

export function parseDualFisheyeRig(
  rigExtrinsics?: Record<string, unknown> | null
): { top: FisheyeLensUniform; bot: FisheyeLensUniform } {
  return {
    top: parseLens(
      rigExtrinsics?.top_lens as Record<string, unknown> | undefined,
      rigExtrinsics?.top_extrinsic as Record<string, unknown> | undefined,
      DEFAULT_TOP_ROT
    ),
    bot: parseLens(
      rigExtrinsics?.bottom_lens as Record<string, unknown> | undefined,
      rigExtrinsics?.bottom_extrinsic as Record<string, unknown> | undefined,
      DEFAULT_BOT_ROT
    ),
  };
}

/**
 * Pure TS mirror of the GLSL Kannala-Brandt equidistant fisheye projection
 * for L2 unit/math verification.
 */
export function projectBodyRayToFisheyeUv(
  dirBody: Vec3,
  lens: FisheyeLensUniform
): { u: number; v: number; cosTheta: number } {
  const m = lens.rot3x3;
  const xc = m[0] * dirBody[0] + m[1] * dirBody[1] + m[2] * dirBody[2];
  const yc = m[3] * dirBody[0] + m[4] * dirBody[1] + m[5] * dirBody[2];
  const zc = m[6] * dirBody[0] + m[7] * dirBody[1] + m[8] * dirBody[2];
  const rXY = Math.hypot(xc, yc);
  const theta = Math.atan2(rXY, zc);
  const t2 = theta * theta;
  const thetaD =
    theta * (1 + t2 * (lens.k1 + t2 * (lens.k2 + t2 * (lens.k3 + t2 * lens.k4))));
  const scale = rXY > 1e-6 ? (lens.f * thetaD) / rXY : 0;
  const px = lens.cx + xc * scale;
  const py = lens.cy + yc * scale;
  return {
    u: px / lens.width,
    v: 1.0 - py / lens.height, // WebGL texture V=0 bottom
    cosTheta: zc / Math.max(Math.hypot(xc, yc, zc), 1e-6),
  };
}

const DUAL_FISHEYE_VERT = /* glsl */ `
varying vec3 vWorldDir;
void main() {
  vWorldDir = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const DUAL_FISHEYE_FRAG = /* glsl */ `
precision highp float;
varying vec3 vWorldDir;
uniform sampler2D uFrontTex;
uniform sampler2D uRearTex;
uniform mat3 uBodyFromEnu;
uniform mat3 uTopRot;
uniform mat3 uBotRot;
uniform vec4 uTopIntr; // f, cx, cy, width
uniform vec4 uTopDist; // k1, k2, k3, k4
uniform vec4 uBotIntr;
uniform vec4 uBotDist;

vec4 sampleFisheye(sampler2D tex, mat3 camFromBody, vec4 intr, vec4 dist, vec3 dBody, out float zcOut) {
  vec3 c = camFromBody * dBody;
  zcOut = c.z;
  float rXY = length(c.xy);
  float theta = atan(rXY, c.z);
  float t2 = theta * theta;
  float thetaD = theta * (1.0 + t2 * (dist.x + t2 * (dist.y + t2 * (dist.z + t2 * dist.w))));
  float scale = rXY > 1e-5 ? (intr.x * thetaD / rXY) : 0.0;
  float px = intr.y + c.x * scale;
  float py = intr.z + c.y * scale;
  vec2 uv = vec2(px / intr.w, 1.0 - py / intr.w);
  return texture2D(tex, clamp(uv, 0.002, 0.998));
}

void main() {
  // Three.js Y-up (x, y, z) -> ENU (x=East, y=-z=North, z=y=Up)
  vec3 dThree = normalize(vWorldDir);
  vec3 dEnu = vec3(dThree.x, -dThree.z, dThree.y);
  vec3 dBody = normalize(uBodyFromEnu * dEnu);

  float zTop;
  float zBot;
  vec4 cTop = sampleFisheye(uFrontTex, uTopRot, uTopIntr, uTopDist, dBody, zTop);
  vec4 cBot = sampleFisheye(uRearTex, uBotRot, uBotIntr, uBotDist, dBody, zBot);

  // Smooth blend across equator seam
  float wTop = smoothstep(-0.08, 0.08, zTop - zBot);
  gl_FragColor = mix(cBot, cTop, wTop);
}
`;

export function bodyFromEnuMat3(quatWxyz: Quat4): THREE.Matrix3 {
  const nq = quatNormalize(quatWxyz);
  const qInv: Quat4 = [nq[0], -nq[1], -nq[2], -nq[3]];
  const c0 = quatRotateVec(qInv, [1, 0, 0]);
  const c1 = quatRotateVec(qInv, [0, 1, 0]);
  const c2 = quatRotateVec(qInv, [0, 0, 1]);
  const m = new THREE.Matrix3();
  m.set(
    c0[0], c1[0], c2[0],
    c0[1], c1[1], c2[1],
    c0[2], c1[2], c2[2]
  );
  return m;
}

export class Pano360Viewer {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly sphereGeo: THREE.SphereGeometry;
  private mesh: THREE.Mesh | null = null;
  private textures: THREE.Texture[] = [];
  private yaw = 0;
  private pitch = 0;
  private fovDeg = 75;

  constructor(container: HTMLElement, initialYaw = 0, initialPitch = 0) {
    const w = container.clientWidth || 960;
    const h = container.clientHeight || 540;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(this.fovDeg, w / Math.max(h, 1), 0.1, 100);
    this.sphereGeo = new THREE.SphereGeometry(10, 48, 32);
    this.yaw = sanitizeFinite(initialYaw, 0);
    this.pitch = clamp(sanitizeFinite(initialPitch, 0), -1.48, 1.48);
    this.updateCamera();
  }

  public setSize(width: number, height: number): void {
    this.camera.aspect = width / Math.max(height, 1);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.render();
  }

  public rotateBy(dYaw: number, dPitch: number): void {
    const next = rotatePanoLook(this.yaw, this.pitch, dYaw, dPitch);
    this.yaw = next.yaw;
    this.pitch = next.pitch;
    this.updateCamera();
    this.render();
  }

  public zoomBy(deltaFov: number): number {
    this.fovDeg = clampPanoFov(this.fovDeg + deltaFov);
    this.camera.fov = this.fovDeg;
    this.camera.updateProjectionMatrix();
    this.render();
    return this.fovDeg;
  }

  public getFovDeg(): number {
    return this.fovDeg;
  }

  private updateCamera(): void {
    // ENU yaw=0 (+Y North -> Three.js -Z), +yaw turns toward +X East
    const cp = Math.cos(this.pitch);
    const tx = cp * Math.sin(this.yaw);
    const ty = Math.sin(this.pitch);
    const tz = -cp * Math.cos(this.yaw);
    this.camera.lookAt(tx, ty, tz);
  }

  private clearMesh(): void {
    if (this.mesh) {
      this.scene.remove(this.mesh);
      (this.mesh.material as THREE.Material).dispose();
      this.mesh = null;
    }
    for (const t of this.textures) t.dispose();
    this.textures = [];
  }

  public async loadDualFisheye(
    frontUrl: string,
    rearUrl: string,
    quatWxyz: Quat4,
    rigExtrinsics?: Record<string, unknown> | null
  ): Promise<void> {
    const loader = new THREE.TextureLoader();
    const [frontTex, rearTex] = await Promise.all([
      loader.loadAsync(frontUrl),
      loader.loadAsync(rearUrl),
    ]);
    frontTex.colorSpace = THREE.SRGBColorSpace;
    rearTex.colorSpace = THREE.SRGBColorSpace;

    this.clearMesh();
    this.textures = [frontTex, rearTex];

    const { top, bot } = parseDualFisheyeRig(rigExtrinsics);
    const topRot = new THREE.Matrix3().fromArray([
      top.rot3x3[0], top.rot3x3[3], top.rot3x3[6],
      top.rot3x3[1], top.rot3x3[4], top.rot3x3[7],
      top.rot3x3[2], top.rot3x3[5], top.rot3x3[8],
    ]);
    const botRot = new THREE.Matrix3().fromArray([
      bot.rot3x3[0], bot.rot3x3[3], bot.rot3x3[6],
      bot.rot3x3[1], bot.rot3x3[4], bot.rot3x3[7],
      bot.rot3x3[2], bot.rot3x3[5], bot.rot3x3[8],
    ]);

    const mat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      vertexShader: DUAL_FISHEYE_VERT,
      fragmentShader: DUAL_FISHEYE_FRAG,
      uniforms: {
        uFrontTex: { value: frontTex },
        uRearTex: { value: rearTex },
        uBodyFromEnu: { value: bodyFromEnuMat3(quatWxyz) },
        uTopRot: { value: topRot },
        uBotRot: { value: botRot },
        uTopIntr: { value: new THREE.Vector4(top.f, top.cx, top.cy, top.width) },
        uTopDist: { value: new THREE.Vector4(top.k1, top.k2, top.k3, top.k4) },
        uBotIntr: { value: new THREE.Vector4(bot.f, bot.cx, bot.cy, bot.width) },
        uBotDist: { value: new THREE.Vector4(bot.k1, bot.k2, bot.k3, bot.k4) },
      },
    });
    this.mesh = new THREE.Mesh(this.sphereGeo, mat);
    this.scene.add(this.mesh);
    this.render();
  }

  public async loadEquirect(url: string): Promise<void> {
    const loader = new THREE.TextureLoader();
    const tex = await loader.loadAsync(url);
    tex.colorSpace = THREE.SRGBColorSpace;
    this.clearMesh();
    this.textures = [tex];
    const mat = new THREE.MeshBasicMaterial({ map: tex, side: THREE.BackSide });
    this.mesh = new THREE.Mesh(this.sphereGeo, mat);
    this.scene.add(this.mesh);
    this.render();
  }

  public render(): void {
    this.renderer.render(this.scene, this.camera);
  }

  public dispose(): void {
    this.clearMesh();
    this.sphereGeo.dispose();
    this.renderer.dispose();
    const el = this.renderer.domElement;
    if (el.parentNode) el.parentNode.removeChild(el);
  }
}
