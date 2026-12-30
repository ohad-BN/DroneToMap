/**
 * True 3D WebGL2 Depth-Occluded Simulator Overlay (Three.js).
 *
 * Renders GTA-style 3D Yellow Checkpoint Rings (with inner directional chevron),
 * Forza-style 3D curvature-colored racing chevrons, and a 3D DJI Avata Rival
 * Drone model — occluded pixel-by-pixel against nearby CollisionWorld voxels
 * & hitboxes (colorWrite: false, depthWrite: true) and locked 1:1 to the exact
 * OpenCV viewmat that rendered each 3DGS frame (zero lag / zero swim).
 */

import * as THREE from "three";
import type { CourseGate, HitboxItem } from "../api/types";
import type { Mat4, Vec3 } from "./cameraMath";
import type { CollisionWorld } from "./collisionWorld";
import {
  createDepthPrepassMaterial,
  createHitboxFillMaterial,
  createOccludedOutlineMaterial,
  updateHitboxUniforms,
  type HitboxRenderStyle,
  type HitboxScope,
  type HitboxSemanticKind,
  type HitboxVisibility,
} from "./hitboxShaders";
import type { GhostPose } from "./raceManager";
import type { RacingSplinePoint } from "./racingLine";
import type { TsdfSurfaceMesh } from "./tsdfMeshLoader";
import type { GreedyMeshResult, VoxelMeshGroupBuffers } from "./voxelMesher";

const MAX_OCCLUDER_INSTANCES = 4500;

/** Convert right-handed ENU (x East, y North, z Up) to Three.js Y-up (x, z, -y). */
export function enuToThree(p: Vec3): THREE.Vector3 {
  return new THREE.Vector3(p[0], p[2], -p[1]);
}

/**
 * Compute vertical FOV in degrees for Three.js PerspectiveCamera so that
 * fx = fy = (width / 2) / tan(horizFovDeg / 2) matches backend gsplat pinhole_K.
 */
export function verticalFovFromHorizontal(horizFovDeg: number, aspect: number): number {
  const halfX = (horizFovDeg * Math.PI) / 360;
  const tanY = Math.tan(halfX) / Math.max(aspect, 0.1);
  return (2 * Math.atan(tanY) * 180) / Math.PI;
}

function createChevronGeometry(width = 0.7, length = 0.55, thickness = 0.16): THREE.ShapeGeometry {
  const s = new THREE.Shape();
  const hw = width * 0.5;
  s.moveTo(0, length * 0.5);
  s.lineTo(hw, -length * 0.5);
  s.lineTo(hw - thickness, -length * 0.5);
  s.lineTo(0, length * 0.5 - thickness * 1.25);
  s.lineTo(-(hw - thickness), -length * 0.5);
  s.lineTo(-hw, -length * 0.5);
  s.closePath();
  return new THREE.ShapeGeometry(s);
}

function createCarbonTexture(): THREE.CanvasTexture | null {
  if (typeof document === "undefined") return null;
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext?.("2d");
  if (!ctx) return null;
  ctx.fillStyle = "#26282c";
  ctx.fillRect(0, 0, 64, 64);
  for (let y = 0; y < 64; y += 8) {
    for (let x = 0; x < 64; x += 8) {
      const alt = ((x + y) / 8) % 2 === 0;
      ctx.fillStyle = alt ? "#303339" : "#1f2125";
      ctx.fillRect(x, y, 6, 4);
      ctx.fillStyle = alt ? "#1f2125" : "#2d3036";
      ctx.fillRect(x + 2, y + 4, 6, 4);
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(4, 4);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildAvataDroneMesh(): { group: THREE.Group; rotors: THREE.Group[] } {
  const group = new THREE.Group();
  const bodyRoot = new THREE.Group();
  // Slight forward-flight pitch (+X tilts +Z nose down slightly)
  bodyRoot.rotation.x = 0.14;
  group.add(bodyRoot);

  const carbonTex = createCarbonTexture();
  const shellMat = new THREE.MeshPhysicalMaterial({
    color: 0x35383f,
    map: carbonTex ?? undefined,
    roughness: 0.42,
    metalness: 0.28,
    clearcoat: 0.28,
    clearcoatRoughness: 0.35,
  });
  const darkPolymerMat = new THREE.MeshStandardMaterial({
    color: 0x18191d,
    roughness: 0.52,
    metalness: 0.22,
    side: THREE.DoubleSide,
  });
  const aluminumMat = new THREE.MeshStandardMaterial({
    color: 0xa1a1aa,
    roughness: 0.24,
    metalness: 0.88,
  });
  const lensGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0x082f49,
    roughness: 0.05,
    metalness: 0.1,
    clearcoat: 1.0,
    clearcoatRoughness: 0.04,
  });
  const frontLedMat = new THREE.MeshBasicMaterial({ color: 0xf97316 });
  const rearLedMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
  const batLedMat = new THREE.MeshBasicMaterial({ color: 0x34d399 });
  const propBladeMat = new THREE.MeshStandardMaterial({
    color: 0x111215,
    roughness: 0.35,
    metalness: 0.3,
  });
  const propBlurMat = new THREE.MeshBasicMaterial({
    color: 0x94a3b8,
    transparent: true,
    opacity: 0.22,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  // 1. Sculpted Avata 2 aerodynamic fuselage (nose points +Z for Object3D.lookAt)
  const hullShape = new THREE.Shape();
  hullShape.moveTo(0, -0.115);
  hullShape.bezierCurveTo(0.048, -0.11, 0.056, -0.04, 0.046, 0.04);
  hullShape.bezierCurveTo(0.040, 0.09, 0.026, 0.118, 0, 0.122);
  hullShape.bezierCurveTo(-0.026, 0.118, -0.040, 0.09, -0.046, 0.04);
  hullShape.bezierCurveTo(-0.056, -0.04, -0.048, -0.11, 0, -0.115);
  const hullGeo = new THREE.ExtrudeGeometry(hullShape, {
    depth: 0.036,
    bevelEnabled: true,
    bevelSegments: 3,
    steps: 1,
    bevelSize: 0.008,
    bevelThickness: 0.008,
  });
  hullGeo.rotateX(Math.PI * 0.5);
  hullGeo.translate(0, 0.018, 0);
  const hull = new THREE.Mesh(hullGeo, shellMat);
  bodyRoot.add(hull);

  // Top Intelligent Flight Battery pack + latch + 4 micro status LEDs
  const batGeo = new THREE.BoxGeometry(0.068, 0.034, 0.125);
  const battery = new THREE.Mesh(batGeo, darkPolymerMat);
  battery.position.set(0, 0.036, -0.015);
  bodyRoot.add(battery);
  const latch = new THREE.Mesh(new THREE.BoxGeometry(0.026, 0.008, 0.018), aluminumMat);
  latch.position.set(0, 0.054, -0.072);
  bodyRoot.add(latch);
  for (let i = 0; i < 4; i++) {
    const led = new THREE.Mesh(new THREE.BoxGeometry(0.007, 0.004, 0.004), batLedMat);
    led.position.set(-0.015 + i * 0.01, 0.054, -0.045);
    bodyRoot.add(led);
  }

  // Bottom downward vision & ToF sensor pod
  const sensorPod = new THREE.Mesh(new THREE.BoxGeometry(0.048, 0.014, 0.065), darkPolymerMat);
  sensorPod.position.set(0, -0.022, 0.01);
  bodyRoot.add(sensorPod);
  for (const sx of [-0.012, 0.012]) {
    const eye = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.006, 0.006, 12), lensGlassMat);
    eye.position.set(sx, -0.029, 0.018);
    bodyRoot.add(eye);
  }

  // 2. Front 4K Stabilized Gimbal Camera (+Z nose)
  const gimbalYoke = new THREE.Mesh(new THREE.BoxGeometry(0.052, 0.036, 0.026), aluminumMat);
  gimbalYoke.position.set(0, 0.006, 0.118);
  bodyRoot.add(gimbalYoke);

  const camHousing = new THREE.Mesh(new THREE.BoxGeometry(0.042, 0.032, 0.034), darkPolymerMat);
  camHousing.position.set(0, 0.006, 0.132);
  camHousing.rotation.x = -0.18;
  bodyRoot.add(camHousing);

  const lensBarrel = new THREE.Mesh(new THREE.CylinderGeometry(0.013, 0.014, 0.018, 20), aluminumMat);
  lensBarrel.rotation.x = Math.PI * 0.5;
  lensBarrel.position.set(0, 0.008, 0.150);
  bodyRoot.add(lensBarrel);

  const lensGlass = new THREE.Mesh(new THREE.SphereGeometry(0.0115, 18, 12), lensGlassMat);
  lensGlass.scale.set(1, 1, 0.45);
  lensGlass.position.set(0, 0.008, 0.158);
  bodyRoot.add(lensGlass);

  // Rear O3 / Rival LED lightbar (-Z tail)
  const rearLed = new THREE.Mesh(new THREE.BoxGeometry(0.068, 0.010, 0.008), rearLedMat);
  rearLed.position.set(0, 0.018, -0.122);
  bodyRoot.add(rearLed);

  // Cross-braced carbon arms connecting hull to ducts
  const armGeo = new THREE.BoxGeometry(0.24, 0.012, 0.024);
  const armF = new THREE.Mesh(armGeo, shellMat);
  armF.position.set(0, 0.0, 0.092);
  bodyRoot.add(armF);
  const armR = new THREE.Mesh(armGeo, shellMat);
  armR.position.set(0, 0.0, -0.092);
  bodyRoot.add(armR);

  // 3. Sculpted Flared Cinewhoop Prop Ducts (LatheGeometry) + 3-Blade Propellers
  const ductProfile = [
    new THREE.Vector2(0.072, -0.022),
    new THREE.Vector2(0.078, -0.024),
    new THREE.Vector2(0.083, -0.012),
    new THREE.Vector2(0.083, 0.014),
    new THREE.Vector2(0.079, 0.024),
    new THREE.Vector2(0.072, 0.022),
    new THREE.Vector2(0.072, -0.022),
  ];
  const ductGeo = new THREE.LatheGeometry(ductProfile, 28);
  const rimLedGeo = new THREE.TorusGeometry(0.080, 0.0035, 8, 28);
  const motorBellGeo = new THREE.CylinderGeometry(0.014, 0.014, 0.016, 16);
  const propNutGeo = new THREE.ConeGeometry(0.005, 0.008, 12);
  const bladeGeo = new THREE.BoxGeometry(0.064, 0.0025, 0.014);
  const blurDiscGeo = new THREE.RingGeometry(0.014, 0.068, 24);
  const strutGeo = new THREE.BoxGeometry(0.074, 0.005, 0.006);

  const offsets: Array<{ x: number; z: number; isFront: boolean; dir: number }> = [
    { x: -0.118, z: 0.098, isFront: true, dir: 1 },
    { x: 0.118, z: 0.098, isFront: true, dir: -1 },
    { x: -0.118, z: -0.098, isFront: false, dir: -1 },
    { x: 0.118, z: -0.098, isFront: false, dir: 1 },
  ];

  const rotors: THREE.Group[] = [];
  for (const { x, z, isFront, dir } of offsets) {
    const ductGroup = new THREE.Group();
    ductGroup.position.set(x, 0.002, z);
    bodyRoot.add(ductGroup);

    ductGroup.add(new THREE.Mesh(ductGeo, darkPolymerMat));

    // Top duct LED accent (orange front, cyan rear)
    const rimLed = new THREE.Mesh(rimLedGeo, isFront ? frontLedMat : rearLedMat);
    rimLed.rotation.x = Math.PI * 0.5;
    rimLed.position.y = 0.023;
    ductGroup.add(rimLed);

    // 3 radial motor struts at bottom of duct
    for (let s = 0; s < 3; s++) {
      const strut = new THREE.Mesh(strutGeo, darkPolymerMat);
      strut.position.y = -0.016;
      strut.rotation.y = (s * Math.PI * 2) / 3;
      strut.translateX(0.036);
      ductGroup.add(strut);
    }

    // Brushless motor bell
    const motor = new THREE.Mesh(motorBellGeo, aluminumMat);
    motor.position.y = -0.006;
    ductGroup.add(motor);

    // Spinning 3-blade propeller + subtle motion-blur disc
    const rotorHub = new THREE.Group();
    rotorHub.position.y = 0.006;
    rotorHub.userData.dir = dir;
    for (let b = 0; b < 3; b++) {
      const bladeWrap = new THREE.Group();
      bladeWrap.rotation.y = (b * Math.PI * 2) / 3;
      const blade = new THREE.Mesh(bladeGeo, propBladeMat);
      blade.position.x = 0.034;
      blade.rotation.x = 0.30 * dir;
      bladeWrap.add(blade);
      rotorHub.add(bladeWrap);
    }
    const nut = new THREE.Mesh(propNutGeo, aluminumMat);
    nut.position.y = 0.006;
    rotorHub.add(nut);

    const blur = new THREE.Mesh(blurDiscGeo, propBlurMat);
    blur.rotation.x = -Math.PI * 0.5;
    rotorHub.add(blur);

    ductGroup.add(rotorHub);
    rotors.push(rotorHub);
  }

  group.scale.setScalar(1.45);
  return { group, rotors };
}

export class SimOverlay3D {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;

  private readonly occluderMat: THREE.MeshBasicMaterial;
  private readonly occluderGeo: THREE.BoxGeometry;
  private readonly voxelMesh: THREE.InstancedMesh;
  private readonly hitboxGroup = new THREE.Group();
  private lastOccluderPos: Vec3 = [1e9, 1e9, 1e9];

  // M4.3 Polygonic physical hitbox & wall mesh layers
  private readonly hitboxVisualGroup = new THREE.Group();
  private readonly hitboxWallsGroup = new THREE.Group();
  private readonly hitboxFloorCeilGroup = new THREE.Group();
  private readonly hitboxBoxesGroup = new THREE.Group();
  private hitboxFillEntries: Array<{ kind: HitboxSemanticKind; mat: THREE.ShaderMaterial; mesh: THREE.Mesh }> = [];
  private hitboxEdgeEntries: Array<{ kind: HitboxSemanticKind; mat: THREE.LineBasicMaterial; lines: THREE.LineSegments }> = [];
  private hitboxDisposables: Array<{ dispose: () => void }> = [];
  private hasCleanHitboxPrepass = false;

  private readonly gatesGroup = new THREE.Group();
  private readonly animGroup = new THREE.Group();
  private readonly racingGroup = new THREE.Group();
  private readonly reticleGroup = new THREE.Group();
  private readonly avata: { group: THREE.Group; rotors: THREE.Group[] };
  private readonly chevronGeo: THREE.ShapeGeometry;

  private lastGatesKey = "";
  private lastSplineKey = "";
  private prevActiveIdx = -1;
  private prevCourseSig = "";
  private activeRingHolder: THREE.Group | null = null;
  private nextRingHolder: THREE.Group | null = null;
  private nextRingAppearStartMs = 0;
  private passAnims: Array<{
    holder: THREE.Group;
    mat: THREE.MeshBasicMaterial;
    startMs: number;
    durationMs: number;
  }> = [];

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      alpha: true,
      antialias: true,
      powerPreference: "high-performance",
    });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.sortObjects = true;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.1, 400);

    // 3-point PBR studio + sky/ground hemisphere lighting for photoreal DJI Avata 2
    this.scene.add(new THREE.HemisphereLight(0xe0f2fe, 0x27272a, 1.05));
    const keyLight = new THREE.DirectionalLight(0xfffbeb, 1.35);
    keyLight.position.set(10, 22, 12);
    this.scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.65);
    rimLight.position.set(-12, 8, -14);
    this.scene.add(rimLight);

    // Depth-only occlusion pass (renderOrder = 0)
    this.occluderMat = new THREE.MeshBasicMaterial({
      colorWrite: false,
      depthWrite: true,
    });
    this.occluderGeo = new THREE.BoxGeometry(1, 1, 1);
    this.voxelMesh = new THREE.InstancedMesh(
      this.occluderGeo,
      this.occluderMat,
      MAX_OCCLUDER_INSTANCES
    );
    this.voxelMesh.count = 0;
    this.voxelMesh.renderOrder = 0;
    this.voxelMesh.frustumCulled = false;
    this.scene.add(this.voxelMesh);

    this.hitboxGroup.renderOrder = 0;
    this.hitboxVisualGroup.renderOrder = 1;
    this.hitboxVisualGroup.visible = false;
    this.hitboxVisualGroup.add(this.hitboxWallsGroup, this.hitboxFloorCeilGroup, this.hitboxBoxesGroup);
    this.gatesGroup.renderOrder = 1;
    this.animGroup.renderOrder = 1;
    this.racingGroup.renderOrder = 1;
    this.reticleGroup.renderOrder = 1;
    this.scene.add(
      this.hitboxGroup,
      this.hitboxVisualGroup,
      this.gatesGroup,
      this.animGroup,
      this.racingGroup,
      this.reticleGroup
    );

    this.chevronGeo = createChevronGeometry(0.68, 0.52, 0.16);
    this.avata = buildAvataDroneMesh();
    this.avata.group.visible = false;
    this.avata.group.renderOrder = 2;
    this.scene.add(this.avata.group);
  }

  public syncCameraFromViewmat(viewmat: Mat4, width: number, height: number, horizFovDeg = 70): void {
    if (this.renderer.domElement.width !== width || this.renderer.domElement.height !== height) {
      this.renderer.setSize(width, height, false);
    }
    const aspect = width / Math.max(height, 1);
    const fovY = verticalFovFromHorizontal(horizFovDeg, aspect);
    if (Math.abs(this.camera.fov - fovY) > 1e-3 || Math.abs(this.camera.aspect - aspect) > 1e-3) {
      this.camera.fov = fovY;
      this.camera.aspect = aspect;
      this.camera.updateProjectionMatrix();
    }

    const [r0, r1, r2] = viewmat;
    const tx = r0[3];
    const ty = r1[3];
    const tz = r2[3];
    // eye = -R^T * t in ENU
    const eyeEnu: Vec3 = [
      -(r0[0] * tx + r1[0] * ty + r2[0] * tz),
      -(r0[1] * tx + r1[1] * ty + r2[1] * tz),
      -(r0[2] * tx + r1[2] * ty + r2[2] * tz),
    ];
    const fwdEnu: Vec3 = [r2[0], r2[1], r2[2]];
    const upEnu: Vec3 = [-r1[0], -r1[1], -r1[2]];

    const eye3 = enuToThree(eyeEnu);
    const tgt3 = enuToThree([
      eyeEnu[0] + fwdEnu[0],
      eyeEnu[1] + fwdEnu[1],
      eyeEnu[2] + fwdEnu[2],
    ]);
    const up3 = enuToThree(upEnu).normalize();

    this.camera.position.copy(eye3);
    this.camera.up.copy(up3);
    this.camera.lookAt(tgt3);
    this.camera.updateMatrixWorld();
  }

  public updateOccluders(world: CollisionWorld | null, camPosEnu: Vec3): void {
    if (!world) {
      this.voxelMesh.count = 0;
      this.hitboxGroup.clear();
      return;
    }
    const distMoved = Math.hypot(
      camPosEnu[0] - this.lastOccluderPos[0],
      camPosEnu[1] - this.lastOccluderPos[1],
      camPosEnu[2] - this.lastOccluderPos[2]
    );
    if (distMoved < 2.0 && this.voxelMesh.count > 0) return;
    this.lastOccluderPos = [camPosEnu[0], camPosEnu[1], camPosEnu[2]];

    // Explicit hitboxes (apply OBB rotation when present)
    this.hitboxGroup.clear();
    for (const b of world.boxes) {
      const m = new THREE.Mesh(this.occluderGeo, this.occluderMat);
      m.position.copy(enuToThree(b.center));
      m.scale.set(b.size[0], b.size[2], b.size[1]);
      if (b.type === "obb" && b.quat_wxyz) {
        const [w, x, y, z] = b.quat_wxyz;
        m.quaternion.set(x, z, -y, w).normalize();
      }
      m.renderOrder = 0;
      this.hitboxGroup.add(m);
    }

    // Nearby solid voxels within 18m
    const radiusM = 18.0;
    const vm = world.voxelM;
    const [nx, ny, nz] = world.dims;
    const minI = Math.max(0, Math.floor((camPosEnu[0] - radiusM - world.origin[0]) / vm));
    const maxI = Math.min(nx - 1, Math.floor((camPosEnu[0] + radiusM - world.origin[0]) / vm));
    const minJ = Math.max(0, Math.floor((camPosEnu[1] - radiusM - world.origin[1]) / vm));
    const maxJ = Math.min(ny - 1, Math.floor((camPosEnu[1] + radiusM - world.origin[1]) / vm));
    const minK = Math.max(0, Math.floor((camPosEnu[2] - radiusM - world.origin[2]) / vm));
    const maxK = Math.min(nz - 1, Math.floor((camPosEnu[2] + radiusM - world.origin[2]) / vm));

    const dummy = new THREE.Object3D();
    let count = 0;
    for (let i = minI; i <= maxI && count < MAX_OCCLUDER_INSTANCES; i++) {
      for (let j = minJ; j <= maxJ && count < MAX_OCCLUDER_INSTANCES; j++) {
        for (let k = minK; k <= maxK && count < MAX_OCCLUDER_INSTANCES; k++) {
          if (!world.isVoxelSolid(i, j, k)) continue;
          const cx = world.origin[0] + (i + 0.5) * vm;
          const cy = world.origin[1] + (j + 0.5) * vm;
          const cz = world.origin[2] + (k + 0.5) * vm;
          dummy.position.set(cx, cz, -cy);
          dummy.scale.set(vm * 1.02, vm * 1.02, vm * 1.02);
          dummy.updateMatrix();
          this.voxelMesh.setMatrixAt(count++, dummy.matrix);
        }
      }
    }
    this.voxelMesh.count = count;
    this.voxelMesh.instanceMatrix.needsUpdate = true;
  }

  private createGateHolder(
    g: CourseGate,
    isActive: boolean,
    isSelected: boolean,
    opacityOverride?: number,
    colorOverride?: number
  ): { holder: THREE.Group; ringMat: THREE.MeshBasicMaterial } {
    const holder = new THREE.Group();
    holder.position.copy(enuToThree(g.pos));
    const n3 = enuToThree(g.normal).normalize();
    holder.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n3);

    const ringColor =
      colorOverride ??
      (isSelected ? 0x38bdf8 : g.asset_type === "boost_ring" ? 0x38bdf8 : 0xfacc15);
    const ringMat = new THREE.MeshBasicMaterial({
      color: ringColor,
      transparent: opacityOverride !== undefined || (!isActive && !isSelected),
      opacity: opacityOverride ?? (isActive || isSelected ? 0.96 : 0.62),
    });

    const torus = new THREE.Mesh(
      new THREE.TorusGeometry(g.radius_m, isActive ? 0.11 : 0.08, 12, 36),
      ringMat
    );
    torus.renderOrder = 1;
    holder.add(torus);

    const rimMat = new THREE.MeshBasicMaterial({
      color: 0x18181b,
      transparent: opacityOverride !== undefined,
      opacity: opacityOverride ?? 1.0,
    });
    const rim = new THREE.Mesh(
      new THREE.TorusGeometry(g.radius_m + (isActive ? 0.10 : 0.07), 0.025, 8, 36),
      rimMat
    );
    rim.renderOrder = 1;
    holder.add(rim);

    if (isActive || isSelected) {
      const innerArrow = new THREE.Mesh(
        this.chevronGeo,
        new THREE.MeshBasicMaterial({
          color: ringColor,
          side: THREE.DoubleSide,
          transparent: opacityOverride !== undefined,
          opacity: opacityOverride ?? 1.0,
        })
      );
      innerArrow.scale.setScalar(g.radius_m * 0.55);
      innerArrow.renderOrder = 1;
      holder.add(innerArrow);
    }

    return { holder, ringMat };
  }

  public updateGates(
    gates: CourseGate[] | undefined,
    activeIdx: number,
    selectedIdx: number,
    showAllRings = false,
    nowMs = typeof performance !== "undefined" ? performance.now() : 0
  ): void {
    const courseSig = gates ? gates.map((g) => g.id).join(",") : "";
    const key = gates
      ? `${showAllRings ? "all" : "two"}|${activeIdx}|${selectedIdx}|` +
        gates.map((g) => `${g.id}:${g.pos.join(",")}:${g.radius_m}:${g.normal.join(",")}`).join(";")
      : "";
    if (key === this.lastGatesKey) {
      this.tickGateAnimations(nowMs);
      return;
    }

    // Detect checkpoint pass -> spawn sleek pass-out animation + pop-in on newly revealed ring
    if (
      !showAllRings &&
      gates &&
      courseSig === this.prevCourseSig &&
      this.prevActiveIdx >= 0 &&
      activeIdx > this.prevActiveIdx &&
      this.prevActiveIdx < gates.length
    ) {
      const passedGate = gates[this.prevActiveIdx];
      const { holder, ringMat } = this.createGateHolder(passedGate, true, false, 0.95, 0x34d399);
      this.animGroup.add(holder);
      this.passAnims.push({
        holder,
        mat: ringMat,
        startMs: nowMs,
        durationMs: 460,
      });
      this.nextRingAppearStartMs = nowMs;
    } else if (courseSig !== this.prevCourseSig || activeIdx < this.prevActiveIdx) {
      this.nextRingAppearStartMs = 0;
    }

    this.prevCourseSig = courseSig;
    this.prevActiveIdx = activeIdx;
    this.lastGatesKey = key;

    while (this.gatesGroup.children.length > 0) {
      const c = this.gatesGroup.children.pop()!;
      this.gatesGroup.remove(c);
    }
    this.activeRingHolder = null;
    this.nextRingHolder = null;
    if (!gates || gates.length === 0) return;

    for (let i = 0; i < gates.length; i++) {
      if (!showAllRings && selectedIdx < 0) {
        // Play mode: only show the 2 current rings (current + next)
        if (i !== activeIdx && i !== activeIdx + 1) continue;
      } else if (i < activeIdx && selectedIdx < 0) {
        continue;
      }
      const g = gates[i];
      const isActive = i === activeIdx;
      const isSelected = i === selectedIdx;
      const { holder } = this.createGateHolder(g, isActive, isSelected);
      if (isActive) this.activeRingHolder = holder;
      if (i === activeIdx + 1) this.nextRingHolder = holder;
      this.gatesGroup.add(holder);
    }
    this.tickGateAnimations(nowMs);
  }

  private tickGateAnimations(nowMs: number): void {
    // Subtle breathing pulse on active ring
    if (this.activeRingHolder) {
      const pulse = 1.0 + 0.025 * Math.sin(nowMs * 0.006);
      this.activeRingHolder.scale.setScalar(pulse);
    }

    // Smooth ease-out-back pop-in for newly revealed next ring
    if (this.nextRingHolder && this.nextRingAppearStartMs > 0) {
      const t = Math.min(1, Math.max(0, (nowMs - this.nextRingAppearStartMs) / 380));
      if (t >= 1) {
        this.nextRingHolder.scale.setScalar(1);
        this.nextRingAppearStartMs = 0;
      } else {
        const c1 = 1.70158;
        const c3 = c1 + 1;
        const s = 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
        this.nextRingHolder.scale.setScalar(Math.max(0.05, 0.25 + 0.75 * s));
      }
    }

    // Smooth expand + fade-out on passed checkpoints
    for (let i = this.passAnims.length - 1; i >= 0; i--) {
      const anim = this.passAnims[i];
      const t = (nowMs - anim.startMs) / anim.durationMs;
      if (t >= 1) {
        this.animGroup.remove(anim.holder);
        this.passAnims.splice(i, 1);
      } else {
        const easeOut = 1 - Math.pow(1 - t, 3);
        anim.holder.scale.setScalar(1.0 + 0.55 * easeOut);
        anim.mat.opacity = 0.95 * (1 - easeOut);
      }
    }
  }

  public updateRacingLine(spline: RacingSplinePoint[] | undefined): void {
    const key = spline ? `${spline.length}:${spline[0]?.pos.join(",") ?? ""}` : "";
    if (key === this.lastSplineKey) return;
    this.lastSplineKey = key;

    while (this.racingGroup.children.length > 0) {
      const c = this.racingGroup.children.pop()!;
      this.racingGroup.remove(c);
    }
    if (!spline || spline.length < 2) return;

    const totalArc = spline[spline.length - 1].arcM;
    const stepM = 1.05;
    for (let arc = 0.5; arc < totalArc - 0.3; arc += stepM) {
      // Find nearest spline point
      let pt = spline[0];
      for (let i = 0; i < spline.length - 1; i++) {
        if (arc >= spline[i].arcM && arc <= spline[i + 1].arcM) {
          pt = spline[i];
          break;
        }
      }
      const cHex =
        pt.curvature >= 0.28 ? 0xef4444 : pt.curvature >= 0.12 ? 0xf97316 : 0xeab308;
      const mat = new THREE.MeshBasicMaterial({
        color: cHex,
        transparent: true,
        opacity: 0.88,
        side: THREE.DoubleSide,
      });
      const chev = new THREE.Mesh(this.chevronGeo, mat);
      chev.position.copy(enuToThree([pt.pos[0], pt.pos[1], pt.pos[2] - 0.42]));
      const fwd3 = enuToThree(pt.tangent).normalize();
      const up3 = new THREE.Vector3(0, 1, 0);
      const right3 = new THREE.Vector3().crossVectors(fwd3, up3).normalize();
      const orthoUp = new THREE.Vector3().crossVectors(right3, fwd3).normalize();
      // ShapeGeometry lies in XY with +Y = tip. Map X->right, Y->fwd, Z->up
      const rotMat = new THREE.Matrix4().makeBasis(right3, fwd3, orthoUp);
      chev.quaternion.setFromRotationMatrix(rotMat);
      chev.scale.setScalar(0.85);
      chev.renderOrder = 1;
      this.racingGroup.add(chev);
    }
  }

  public updatePlacementReticle(
    reticle: { pos: Vec3; normal: Vec3; radiusM: number } | null
  ): void {
    while (this.reticleGroup.children.length > 0) {
      const c = this.reticleGroup.children.pop()!;
      this.reticleGroup.remove(c);
    }
    if (!reticle) return;
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(reticle.radiusM, 0.05, 8, 28),
      new THREE.MeshBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.5 })
    );
    ring.position.copy(enuToThree(reticle.pos));
    const n3 = enuToThree(reticle.normal).normalize();
    ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n3);
    this.reticleGroup.add(ring);
  }

  public updateGhostDrone(ghostPose: GhostPose | null | undefined, nowMs: number): void {
    if (!ghostPose) {
      this.avata.group.visible = false;
      return;
    }
    this.avata.group.visible = true;
    this.avata.group.position.copy(enuToThree(ghostPose.pos));
    const fwd3 = enuToThree(ghostPose.tangent).normalize();
    const tgt = this.avata.group.position.clone().add(fwd3);
    this.avata.group.lookAt(tgt);
    for (const r of this.avata.rotors) {
      const dir = (r.userData.dir as number) || 1;
      r.rotation.y = ((nowMs * 0.055 * dir) % (Math.PI * 2));
    }
  }

  private clearHitboxVisuals(): void {
    this.hitboxWallsGroup.clear();
    this.hitboxFloorCeilGroup.clear();
    this.hitboxBoxesGroup.clear();
    for (const d of this.hitboxDisposables) d.dispose();
    this.hitboxDisposables = [];
    this.hitboxFillEntries = [];
    this.hitboxEdgeEntries = [];
    this.hasCleanHitboxPrepass = false;
  }

  public setHitboxGeometry(meshResult: GreedyMeshResult | null, boxes: HitboxItem[]): void {
    this.clearHitboxVisuals();

    // Shared Pass 1 depth-only prepass material (strict hidden-line removal, zero X-Ray bleed)
    const depthPrepassMat = createDepthPrepassMaterial();
    this.hitboxDisposables.push(depthPrepassMat);

    const addVoxelGroup = (
      buffers: VoxelMeshGroupBuffers,
      kind: HitboxSemanticKind,
      parent: THREE.Group
    ) => {
      if (buffers.triCount <= 0) return;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(buffers.positions, 3));
      geo.setAttribute("normal", new THREE.BufferAttribute(buffers.normals, 3));
      geo.setIndex(new THREE.BufferAttribute(buffers.indices, 1));

      // Pass 1 (renderOrder = 0): depth-only occluder prepass across full scene
      const depthMesh = new THREE.Mesh(geo, depthPrepassMat);
      depthMesh.renderOrder = 0;
      parent.add(depthMesh);

      // Pass 2 (renderOrder = 1): optional solid debug fill (hidden in "outline" mode)
      const fillMat = createHitboxFillMaterial(kind, "solid");
      const mesh = new THREE.Mesh(geo, fillMat);
      mesh.renderOrder = 1;
      mesh.visible = false;
      parent.add(mesh);

      // Pass 3 (renderOrder = 2): strictly depth-occluded crisp crease outlines
      const edgeGeo = new THREE.EdgesGeometry(geo, kind === "wall" ? 35 : 30);
      const edgeMat = createOccludedOutlineMaterial(kind, kind === "wall" ? 0.85 : 0.42);
      const lines = new THREE.LineSegments(edgeGeo, edgeMat);
      lines.renderOrder = 2;
      parent.add(lines);

      this.hitboxFillEntries.push({ kind, mat: fillMat, mesh });
      this.hitboxEdgeEntries.push({ kind, mat: edgeMat, lines });
      this.hitboxDisposables.push(geo, fillMat, edgeGeo, edgeMat);
    };

    if (meshResult) {
      addVoxelGroup(meshResult.walls, "wall", this.hitboxWallsGroup);
      addVoxelGroup(meshResult.floor, "floor", this.hitboxFloorCeilGroup);
      addVoxelGroup(meshResult.ceiling, "ceiling", this.hitboxFloorCeilGroup);
      this.hasCleanHitboxPrepass =
        meshResult.walls.triCount > 0 ||
        meshResult.floor.triCount > 0 ||
        meshResult.ceiling.triCount > 0;
    }

    for (const b of boxes) {
      this.appendBoxHitbox(b, depthPrepassMat);
    }
  }

  private appendBoxHitbox(b: HitboxItem, depthPrepassMat: THREE.MeshBasicMaterial): void {
    const kind: HitboxSemanticKind =
      b.kind === "nofly" ? "nofly" : b.kind === "building" ? "building" : "obstacle";
    const boxGeo = new THREE.BoxGeometry(b.size[0], b.size[2], b.size[1]);
    const fillMat = createHitboxFillMaterial(kind, "solid");
    const edgeGeo = new THREE.EdgesGeometry(boxGeo, 25);
    const edgeMat = createOccludedOutlineMaterial(kind, 0.95);

    const holder = new THREE.Group();
    holder.position.copy(enuToThree(b.center));
    if (b.type === "obb" && b.quat_wxyz) {
      const [w, x, y, z] = b.quat_wxyz;
      // Convert ENU quaternion (x, y, z) -> Three.js Y-up (x, z, -y)
      holder.quaternion.set(x, z, -y, w).normalize();
    }
    const depthMesh = new THREE.Mesh(boxGeo, depthPrepassMat);
    depthMesh.renderOrder = 0;
    const mesh = new THREE.Mesh(boxGeo, fillMat);
    mesh.renderOrder = 1;
    mesh.visible = false;
    const lines = new THREE.LineSegments(edgeGeo, edgeMat);
    lines.renderOrder = 2;
    holder.add(depthMesh, mesh, lines);
    this.hitboxBoxesGroup.add(holder);

    this.hitboxFillEntries.push({ kind, mat: fillMat, mesh });
    this.hitboxEdgeEntries.push({ kind, mat: edgeMat, lines });
    this.hitboxDisposables.push(boxGeo, fillMat, edgeGeo, edgeMat);
  }

  /**
   * Bind a smooth M4.7 TSDF Surface Nets proxy mesh with strict Two-Pass Depth-Prepass
   * occluded outlines (zero X-Ray bleed, zero blocky voxel stairs).
   */
  public setTsdfSurfaceMesh(tsdfMesh: TsdfSurfaceMesh, boxes: HitboxItem[]): void {
    this.clearHitboxVisuals();

    const depthPrepassMat = createDepthPrepassMaterial();
    this.hitboxDisposables.push(depthPrepassMat);

    if (tsdfMesh.triCount > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(tsdfMesh.positionsThree, 3));
      geo.setAttribute("normal", new THREE.BufferAttribute(tsdfMesh.normalsThree, 3));
      geo.setIndex(new THREE.BufferAttribute(tsdfMesh.indices, 1));

      // Pass 1 (renderOrder = 0): depth-only occluder across full scene
      const depthMesh = new THREE.Mesh(geo, depthPrepassMat);
      depthMesh.renderOrder = 0;
      this.hitboxWallsGroup.add(depthMesh);

      // Pass 2 (renderOrder = 1): optional solid debug fill
      const fillMat = createHitboxFillMaterial("wall", "solid");
      const mesh = new THREE.Mesh(geo, fillMat);
      mesh.renderOrder = 1;
      mesh.visible = false;
      this.hitboxWallsGroup.add(mesh);

      // Pass 3 (renderOrder = 2): crisp occluded crease outlines on angled/structural edges
      const edgeGeo = new THREE.EdgesGeometry(geo, 30);
      const edgeMat = createOccludedOutlineMaterial("wall", 0.85);
      const lines = new THREE.LineSegments(edgeGeo, edgeMat);
      lines.renderOrder = 2;
      this.hitboxWallsGroup.add(lines);

      this.hitboxFillEntries.push({ kind: "wall", mat: fillMat, mesh });
      this.hitboxEdgeEntries.push({ kind: "wall", mat: edgeMat, lines });
      this.hitboxDisposables.push(geo, fillMat, edgeGeo, edgeMat);
      this.hasCleanHitboxPrepass = true;
    }

    for (const b of boxes) {
      this.appendBoxHitbox(b, depthPrepassMat);
    }
  }

  public updateHitboxState(
    visible: boolean,
    visibility: HitboxVisibility,
    style: HitboxRenderStyle,
    scope: HitboxScope,
    dronePosEnu: Vec3,
    nowS: number
  ): void {
    this.hitboxVisualGroup.visible = visible;
    // Prevent coarse 1.02x nearby voxel occluder cubes from z-fighting with clean greedy outlines
    this.voxelMesh.visible = !(visible && this.hasCleanHitboxPrepass);
    if (!visible) return;
    this.hitboxWallsGroup.visible = visibility.walls;
    this.hitboxFloorCeilGroup.visible = visibility.floorCeil;
    this.hitboxBoxesGroup.visible = visibility.boxes;

    const dronePosThree = enuToThree(dronePosEnu);
    const useBubbleFade = scope === "local";
    const showFill = style !== "outline";
    for (const entry of this.hitboxFillEntries) {
      entry.mesh.visible = showFill;
      if (showFill) {
        updateHitboxUniforms(entry.mat, entry.kind, {
          dronePosThree,
          useBubbleFade,
          style,
          nowS,
        });
      }
    }
  }

  public triggerHitRipple(pointEnu: Vec3, severity: "touch" | "crash", nowS: number): void {
    const hitPosThree = enuToThree(pointEnu);
    const hitColorHex = severity === "crash" ? 0xfb7185 : 0xfbbf24;
    for (const entry of this.hitboxFillEntries) {
      updateHitboxUniforms(entry.mat, entry.kind, {
        hitPosThree,
        hitTimeS: nowS,
        hitColorHex,
      });
    }
  }

  public render(): void {
    this.renderer.render(this.scene, this.camera);
  }

  public dispose(): void {
    this.clearHitboxVisuals();
    this.occluderGeo.dispose();
    this.occluderMat.dispose();
    this.chevronGeo.dispose();
    this.renderer.dispose();
  }
}
