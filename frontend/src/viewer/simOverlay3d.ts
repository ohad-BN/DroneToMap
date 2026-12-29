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
import type { CourseGate } from "../api/types";
import type { Mat4, Vec3 } from "./cameraMath";
import type { CollisionWorld } from "./collisionWorld";
import type { GhostPose } from "./raceManager";
import type { RacingSplinePoint } from "./racingLine";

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

function buildAvataDroneMesh(): { group: THREE.Group; rotors: THREE.Mesh[] } {
  const group = new THREE.Group();
  const bodyMat = new THREE.MeshStandardMaterial({ color: 0x27272a, roughness: 0.45, metalness: 0.35 });
  const ductMat = new THREE.MeshStandardMaterial({ color: 0x18181b, roughness: 0.55, metalness: 0.25, side: THREE.DoubleSide });
  const accentMat = new THREE.MeshBasicMaterial({ color: 0xe879f9 });
  const rotorMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.42,
    side: THREE.DoubleSide,
  });

  // Main fuselage + top O3 battery unit
  const chassis = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.06, 0.22), bodyMat);
  group.add(chassis);
  const battery = new THREE.Mesh(new THREE.BoxGeometry(0.10, 0.045, 0.14), bodyMat);
  battery.position.set(0, 0.045, 0.01);
  group.add(battery);

  // Front tilted FPV camera lens (-Z forward in local Three.js space)
  const camBody = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.045, 0.045), bodyMat);
  camBody.position.set(0, 0.01, -0.115);
  camBody.rotation.x = 0.25;
  group.add(camBody);
  const lens = new THREE.Mesh(
    new THREE.CylinderGeometry(0.016, 0.016, 0.02, 12),
    new THREE.MeshBasicMaterial({ color: 0x22d3ee })
  );
  lens.rotation.x = Math.PI * 0.5;
  lens.position.set(0, 0.01, -0.138);
  group.add(lens);

  // Rear RIVAL LED bar (+Z rear)
  const ledBar = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.018, 0.015), accentMat);
  ledBar.position.set(0, 0.025, 0.115);
  group.add(ledBar);

  // 4 Cinewhoop ducted prop guards + spinning rotor discs
  const ductGeo = new THREE.CylinderGeometry(0.085, 0.085, 0.045, 18, 1, true);
  const rimGeo = new THREE.TorusGeometry(0.085, 0.008, 6, 18);
  const rotorGeo = new THREE.CircleGeometry(0.074, 14);
  const offsets: Array<[number, number]> = [
    [-0.125, -0.115],
    [0.125, -0.115],
    [-0.125, 0.115],
    [0.125, 0.115],
  ];
  const rotors: THREE.Mesh[] = [];
  for (const [ox, oz] of offsets) {
    const duct = new THREE.Mesh(ductGeo, ductMat);
    duct.position.set(ox, 0, oz);
    group.add(duct);

    const rim = new THREE.Mesh(rimGeo, accentMat);
    rim.rotation.x = Math.PI * 0.5;
    rim.position.set(ox, 0.022, oz);
    group.add(rim);

    const rotor = new THREE.Mesh(rotorGeo, rotorMat);
    rotor.rotation.x = -Math.PI * 0.5;
    rotor.position.set(ox, 0.005, oz);
    group.add(rotor);
    rotors.push(rotor);
  }

  group.scale.setScalar(1.35);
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

  private readonly gatesGroup = new THREE.Group();
  private readonly animGroup = new THREE.Group();
  private readonly racingGroup = new THREE.Group();
  private readonly reticleGroup = new THREE.Group();
  private readonly avata: { group: THREE.Group; rotors: THREE.Mesh[] };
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

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.1, 400);

    // Subtle lighting for 3D Avata drone & rings
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.85));
    const dir = new THREE.DirectionalLight(0xffffff, 0.75);
    dir.position.set(8, 20, 10);
    this.scene.add(dir);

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
    this.gatesGroup.renderOrder = 1;
    this.animGroup.renderOrder = 1;
    this.racingGroup.renderOrder = 1;
    this.reticleGroup.renderOrder = 1;
    this.scene.add(this.hitboxGroup, this.gatesGroup, this.animGroup, this.racingGroup, this.reticleGroup);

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

    // Explicit hitboxes
    this.hitboxGroup.clear();
    for (const b of world.boxes) {
      const m = new THREE.Mesh(this.occluderGeo, this.occluderMat);
      m.position.copy(enuToThree(b.center));
      m.scale.set(b.size[0], b.size[2], b.size[1]);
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
      r.rotation.z = (nowMs * 0.035) % (Math.PI * 2);
    }
  }

  public render(): void {
    this.renderer.render(this.scene, this.camera);
  }

  public dispose(): void {
    this.occluderGeo.dispose();
    this.occluderMat.dispose();
    this.chevronGeo.dispose();
    this.renderer.dispose();
  }
}
