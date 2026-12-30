import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { X } from "lucide-react";
import type { CourseGate, FloorPlanMeta, SceneNote } from "../api/types";
import type { Vec3 } from "../viewer/cameraMath";
import type { CollisionWorld } from "../viewer/collisionWorld";
import type { CrashEvent } from "../viewer/crashTracker";
import {
  createCreaseEdgeMaterial,
  createHitboxFillMaterial,
  updateHitboxUniforms,
  type HitboxSemanticKind,
} from "../viewer/hitboxShaders";
import {
  computeCutPresetZ,
  computeDefaultCutZ,
  parseHologramPoints,
  type CutPresetId,
} from "../viewer/hologramModel";
import { floorPlanWorldBounds, resolveTeleportTarget } from "../viewer/minimapModel";
import type { SceneBounds } from "../viewer/sceneBounds";
import type { TrajectoryController } from "../viewer/trajectory";
import type { GreedyMeshResult, VoxelMeshGroupBuffers } from "../viewer/voxelMesher";

export interface HologramOverview3DProps {
  trajectory: TrajectoryController;
  sceneBounds: SceneBounds;
  collisionWorld: CollisionWorld | null;
  greedyMesh: GreedyMeshResult | null;
  floorPlanUrl?: string | null;
  floorPlanMeta?: FloorPlanMeta | null;
  hologramPointsBuffer?: ArrayBuffer | null;
  tS: number;
  simPos?: Vec3 | null;
  simYaw?: number;
  courseGates?: CourseGate[];
  notes?: SceneNote[] | null;
  crashEvents: CrashEvent[];
  bannerText?: string | null;
  onRetryLive?: () => void;
  onFlyTo?: (posEnu: Vec3) => void;
  onClose?: () => void;
  /** The playback dock is on the screen too, so the controls move above it. */
  aboveDock?: boolean;
}

const POINTS_VERT = /* glsl */ `
precision highp float;
attribute vec3 color;
varying vec3 vColor;
varying float vWorldY;
uniform float uPointSize;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldY = wp.y;
  vColor = color;
  vec4 mv = viewMatrix * wp;
  gl_PointSize = clamp(uPointSize * (12.0 / max(-mv.z, 1.0)), 1.5, 6.0);
  gl_Position = projectionMatrix * mv;
}
`;

const POINTS_FRAG = /* glsl */ `
precision highp float;
varying vec3 vColor;
varying float vWorldY;
uniform float uClipZMin;
uniform float uClipZMax;
void main() {
  if (vWorldY < uClipZMin || vWorldY > uClipZMax) discard;
  vec2 c = gl_PointCoord - 0.5;
  if (dot(c, c) > 0.25) discard;
  gl_FragColor = vec4(vColor, 0.9);
}
`;

const toThree = (p: Vec3): THREE.Vector3 => new THREE.Vector3(p[0], p[2], -p[1]);

export function HologramOverview3D({
  trajectory,
  sceneBounds,
  collisionWorld,
  greedyMesh,
  floorPlanUrl,
  floorPlanMeta,
  hologramPointsBuffer,
  tS,
  simPos,
  courseGates,
  notes,
  crashEvents,
  bannerText,
  onRetryLive,
  onFlyTo,
  onClose,
  aboveDock = false,
}: HologramOverview3DProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);

  const [cutZMax, setCutZMax] = useState<number>(() => computeDefaultCutZ(sceneBounds));
  const [autoPeel, setAutoPeel] = useState(true);
  const [showShell, setShowShell] = useState(true);
  const [showPlan, setShowPlan] = useState(true);
  const [showPoints, setShowPoints] = useState(true);
  const [showPath, setShowPath] = useState(true);
  const [showCrashes, setShowCrashes] = useState(true);

  const sliderMin = sceneBounds.floorZ + 0.4;
  const sliderMax = Math.max(sliderMin + 1.0, sceneBounds.maxZ + 0.5);

  // Sync default cut when scene changes
  useEffect(() => {
    setCutZMax(computeDefaultCutZ(sceneBounds));
    // Only these values: a new object with the same ones must not undo the user's own cut
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sceneBounds.floorZ, sceneBounds.ceilingZ, sceneBounds.isIndoor, sceneBounds.maxZ]);

  // Refs for smooth imperative updates inside WebGL loop without recreating renderer
  const cutZRef = useRef(cutZMax);
  cutZRef.current = cutZMax;
  const autoPeelRef = useRef(autoPeel);
  autoPeelRef.current = autoPeel;
  const layerVisRef = useRef({ showShell, showPlan, showPoints, showPath, showCrashes });
  layerVisRef.current = { showShell, showPlan, showPoints, showPath, showCrashes };

  const droneMeshRef = useRef<THREE.Mesh | null>(null);
  const cameraPresetRef = useRef<((preset: "dollhouse" | "blueprint" | "drone") => void) | null>(null);
  const fillMatsRef = useRef<Array<{ kind: HitboxSemanticKind; mat: THREE.ShaderMaterial }>>([]);
  const pointsMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const groupsRef = useRef<{
    shell?: THREE.Group;
    plan?: THREE.Group;
    points?: THREE.Group;
    path?: THREE.Group;
    gates?: THREE.Group;
    notes?: THREE.Group;
    crashes?: THREE.Group;
  }>({});
  const sceneExtentRef = useRef(10);
  const trajectoryRef = useRef(trajectory);
  trajectoryRef.current = trajectory;
  const onFlyToRef = useRef(onFlyTo);
  onFlyToRef.current = onFlyTo;
  const cwRef = useRef(collisionWorld);
  cwRef.current = collisionWorld;
  const boundsRef = useRef(sceneBounds);
  boundsRef.current = sceneBounds;

  useEffect(() => {
    const container = hostRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      return;
    }

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#0b0f16");
    scene.fog = new THREE.FogExp2("#0b0f16", 0.006);

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    const camera = new THREE.PerspectiveCamera(50, width / Math.max(height, 1), 0.1, 1000);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    const disposables: Array<{ dispose: () => void }> = [];
    const fillMats: Array<{ kind: HitboxSemanticKind; mat: THREE.ShaderMaterial }> = [];

    const center = new THREE.Vector3(sceneBounds.centerXY[0], sceneBounds.floorZ + 1.0, -sceneBounds.centerXY[1]);
    const extent = Math.max(sceneBounds.sizeXY[0], sceneBounds.sizeXY[1], trajectory.extent, 10);
    sceneExtentRef.current = extent;

    // Subtle holographic ground grid
    const grid = new THREE.GridHelper(Math.ceil(extent * 2.2), 28, 0x1e3a5f, 0x141d2b);
    grid.position.set(center.x, sceneBounds.floorZ - 0.02, center.z);
    scene.add(grid);

    // --- Layer 1: Structural Hologram Shell (reusing M4.3 greedy mesh & shaders) ---
    const shellGroup = new THREE.Group();
    const addMeshGroup = (buf: VoxelMeshGroupBuffers, kind: HitboxSemanticKind) => {
      if (buf.triCount <= 0) return;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(buf.positions, 3));
      geo.setAttribute("normal", new THREE.BufferAttribute(buf.normals, 3));
      geo.setIndex(new THREE.BufferAttribute(buf.indices, 1));
      const mat = createHitboxFillMaterial(kind, "xray");
      updateHitboxUniforms(mat, kind, {
        useBubbleFade: false,
        clipEnabled: true,
        clipZMin: sceneBounds.floorZ - 0.5,
        clipZMax: cutZRef.current,
        scanlineStrength: 0.45,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = 1;
      shellGroup.add(mesh);

      const edgeGeo = new THREE.EdgesGeometry(geo, 30);
      const edgeMat = createCreaseEdgeMaterial(kind, kind === "wall" ? 0.55 : 0.25);
      const lines = new THREE.LineSegments(edgeGeo, edgeMat);
      lines.renderOrder = 2;
      shellGroup.add(lines);

      fillMats.push({ kind, mat });
      disposables.push(geo, mat, edgeGeo, edgeMat);
    };

    if (greedyMesh) {
      addMeshGroup(greedyMesh.walls, "wall");
      addMeshGroup(greedyMesh.floor, "floor");
      addMeshGroup(greedyMesh.ceiling, "ceiling");
    }

    if (collisionWorld) {
      for (const b of collisionWorld.boxes) {
        const kind: HitboxSemanticKind =
          b.kind === "nofly" ? "nofly" : b.kind === "building" ? "building" : "obstacle";
        const boxGeo = new THREE.BoxGeometry(b.size[0], b.size[2], b.size[1]);
        const mat = createHitboxFillMaterial(kind, "xray");
        updateHitboxUniforms(mat, kind, {
          useBubbleFade: false,
          clipEnabled: true,
          clipZMin: sceneBounds.floorZ - 0.5,
          clipZMax: cutZRef.current,
          scanlineStrength: 0.35,
        });
        const edgeGeo = new THREE.EdgesGeometry(boxGeo, 25);
        const edgeMat = createCreaseEdgeMaterial(kind, 0.85);
        const holder = new THREE.Group();
        holder.position.copy(toThree(b.center));
        if (b.type === "obb" && b.quat_wxyz) {
          const [w, x, y, z] = b.quat_wxyz;
          holder.quaternion.set(x, z, -y, w).normalize();
        }
        holder.add(new THREE.Mesh(boxGeo, mat), new THREE.LineSegments(edgeGeo, edgeMat));
        shellGroup.add(holder);
        fillMats.push({ kind, mat });
        disposables.push(boxGeo, mat, edgeGeo, edgeMat);
      }
    }
    scene.add(shellGroup);

    // --- Layer 2: Draped cropped floor_plan.png texture ---
    const planGroup = new THREE.Group();
    if (floorPlanUrl && floorPlanMeta) {
      const fb = floorPlanWorldBounds(floorPlanMeta);
      const loader = new THREE.TextureLoader();
      loader.load(floorPlanUrl, (tex) => {
        const imgW = (tex.image as HTMLImageElement).width || fb.sourceW;
        const imgH = (tex.image as HTMLImageElement).height || fb.sourceH;
        // Crop off the 70 px annotate() footer via UV offset/repeat
        const cropH = Math.min(1, fb.sourceH / Math.max(imgH, 1));
        tex.repeat.set(Math.min(1, fb.sourceW / Math.max(imgW, 1)), cropH);
        tex.offset.set(0, 1 - cropH);
        tex.colorSpace = THREE.SRGBColorSpace;
        const planeGeo = new THREE.PlaneGeometry(fb.east - fb.west, fb.north - fb.south);
        planeGeo.rotateX(-Math.PI * 0.5);
        const planeMat = new THREE.MeshBasicMaterial({
          map: tex,
          transparent: true,
          opacity: 0.78,
          side: THREE.DoubleSide,
        });
        const plane = new THREE.Mesh(planeGeo, planeMat);
        plane.position.set(
          (fb.west + fb.east) * 0.5,
          sceneBounds.floorZ + 0.015,
          -(fb.north + fb.south) * 0.5
        );
        planGroup.add(plane);
        disposables.push(tex, planeGeo, planeMat);
      });
    }
    scene.add(planGroup);

    // --- Layer 3: Optional D2MP RGB point cloud ---
    const pointsGroup = new THREE.Group();
    let pointsMat: THREE.ShaderMaterial | null = null;
    if (hologramPointsBuffer) {
      try {
        const parsed = parseHologramPoints(hologramPointsBuffer);
        if (parsed.count > 0) {
          const pGeo = new THREE.BufferGeometry();
          pGeo.setAttribute("position", new THREE.BufferAttribute(parsed.positions, 3));
          pGeo.setAttribute("color", new THREE.BufferAttribute(parsed.colors, 3));
          pointsMat = new THREE.ShaderMaterial({
            vertexShader: POINTS_VERT,
            fragmentShader: POINTS_FRAG,
            transparent: true,
            depthWrite: true,
            uniforms: {
              uPointSize: { value: 2.2 },
              uClipZMin: { value: sceneBounds.floorZ - 0.5 },
              uClipZMax: { value: cutZRef.current },
            },
          });
          pointsGroup.add(new THREE.Points(pGeo, pointsMat));
          disposables.push(pGeo, pointsMat);
        }
      } catch {
        // ignore invalid optional point cloud
      }
    }
    scene.add(pointsGroup);

    // --- Layer 4: Flight path, drone, gates, notes ---
    const pathGroup = new THREE.Group();
    const pts = trajectory.getRoutePoints().map(toThree);
    if (pts.length >= 2) {
      const curve = new THREE.CatmullRomCurve3(pts);
      const tubeGeo = new THREE.TubeGeometry(curve, Math.max(pts.length * 2, 64), Math.max(0.06, extent * 0.0035), 8, false);
      const tubeMat = new THREE.MeshBasicMaterial({ color: 0xf2c230 });
      pathGroup.add(new THREE.Mesh(tubeGeo, tubeMat));
      disposables.push(tubeGeo, tubeMat);
    }
    if (pts.length >= 1) {
      const capGeo = new THREE.SphereGeometry(Math.max(0.22, extent * 0.011), 16, 16);
      const sMat = new THREE.MeshBasicMaterial({ color: 0x34d399 });
      const eMat = new THREE.MeshBasicMaterial({ color: 0xfb7185 });
      const sMesh = new THREE.Mesh(capGeo, sMat);
      sMesh.position.copy(pts[0]);
      const eMesh = new THREE.Mesh(capGeo, eMat);
      eMesh.position.copy(pts[pts.length - 1]);
      pathGroup.add(sMesh, eMesh);
      disposables.push(capGeo, sMat, eMat);
    }
    const droneGeo = new THREE.ConeGeometry(Math.max(0.26, extent * 0.012), Math.max(0.75, extent * 0.028), 12);
    droneGeo.rotateX(Math.PI / 2);
    const droneMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    const droneMesh = new THREE.Mesh(droneGeo, droneMat);
    if (pts.length > 0) droneMesh.position.copy(pts[0]);
    pathGroup.add(droneMesh);
    droneMeshRef.current = droneMesh;
    disposables.push(droneGeo, droneMat);
    scene.add(pathGroup);

    // --- Dynamic marker groups (updated in lightweight effects without recreating WebGLRenderer!) ---
    const gatesGroup = new THREE.Group();
    const notesGroup = new THREE.Group();
    const crashesGroup = new THREE.Group();
    scene.add(gatesGroup, notesGroup, crashesGroup);

    fillMatsRef.current = fillMats;
    pointsMatRef.current = pointsMat;
    groupsRef.current = {
      shell: shellGroup,
      plan: planGroup,
      points: pointsGroup,
      path: pathGroup,
      gates: gatesGroup,
      notes: notesGroup,
      crashes: crashesGroup,
    };

    // --- Orbit / Pan / Zoom / Raycast Click-to-Fly-Here ---
    const target = center.clone();
    let theta = Math.PI * 0.25;
    let phi = Math.PI * 0.30;
    let radius = extent * 1.15;
    let dragging = false;
    let panning = false;
    let moved = false;
    let startX = 0;
    let startY = 0;
    let lastX = 0;
    let lastY = 0;

    const updateCamera = () => {
      const sinPhi = Math.sin(phi);
      camera.position.set(
        target.x + radius * sinPhi * Math.cos(theta),
        target.y + radius * Math.cos(phi),
        target.z + radius * sinPhi * Math.sin(theta)
      );
      camera.lookAt(target);
    };
    updateCamera();

    cameraPresetRef.current = (preset) => {
      if (preset === "dollhouse") {
        target.copy(center);
        theta = Math.PI * 0.25;
        phi = Math.PI * 0.30;
        radius = extent * 1.15;
      } else if (preset === "blueprint") {
        target.copy(center);
        theta = -Math.PI * 0.5;
        phi = 0.08;
        radius = extent * 1.25;
      } else {
        const dPos = droneMesh.position;
        target.copy(dPos);
        radius = Math.max(6, extent * 0.45);
        phi = Math.PI * 0.32;
      }
      updateCamera();
    };

    const raycaster = new THREE.Raycaster();
    const floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -sceneBounds.floorZ);

    const onDown = (ev: PointerEvent) => {
      dragging = true;
      panning = ev.button === 2 || ev.shiftKey;
      moved = false;
      startX = ev.clientX;
      startY = ev.clientY;
      lastX = ev.clientX;
      lastY = ev.clientY;
    };
    const onMove = (ev: PointerEvent) => {
      if (!dragging) return;
      const dx = ev.clientX - lastX;
      const dy = ev.clientY - lastY;
      lastX = ev.clientX;
      lastY = ev.clientY;
      if (Math.hypot(ev.clientX - startX, ev.clientY - startY) > 4) moved = true;
      if (panning) {
        const right = new THREE.Vector3().subVectors(target, camera.position).cross(camera.up).normalize();
        const fwd = new THREE.Vector3(camera.position.x - target.x, 0, camera.position.z - target.z).normalize();
        const panScale = radius * 0.0016;
        target.addScaledVector(right, -dx * panScale);
        target.addScaledVector(fwd, -dy * panScale);
      } else {
        theta += dx * 0.007;
        phi = Math.min(Math.PI * 0.49, Math.max(0.06, phi - dy * 0.007));
      }
      updateCamera();
    };
    const onUp = (ev: PointerEvent) => {
      const wasMoved = moved;
      dragging = false;
      if (!wasMoved && onFlyToRef.current && ev.button === 0) {
        const rect = renderer.domElement.getBoundingClientRect();
        const ndc = new THREE.Vector2(
          ((ev.clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1,
          -((ev.clientY - rect.top) / Math.max(rect.height, 1)) * 2 + 1
        );
        raycaster.setFromCamera(ndc, camera);
        const hit = new THREE.Vector3();
        if (raycaster.ray.intersectPlane(floorPlane, hit)) {
          const safe = resolveTeleportTarget(
            [hit.x, -hit.z],
            boundsRef.current.floorZ + 1.5,
            boundsRef.current,
            cwRef.current
          );
          onFlyToRef.current(safe);
        }
      }
    };
    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      radius = Math.min(extent * 4, Math.max(2.5, radius * (ev.deltaY > 0 ? 1.1 : 0.9)));
      updateCamera();
    };
    const onContext = (ev: MouseEvent) => ev.preventDefault();
    const onResize = () => {
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };

    const el = renderer.domElement;
    el.addEventListener("pointerdown", onDown);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    el.addEventListener("wheel", onWheel, { passive: false });
    el.addEventListener("contextmenu", onContext);
    window.addEventListener("resize", onResize);

    let rafId = 0;
    const renderLoop = () => {
      rafId = requestAnimationFrame(renderLoop);
      const nowS = performance.now() * 0.001;
      const vis = layerVisRef.current;
      if (groupsRef.current.shell) groupsRef.current.shell.visible = vis.showShell;
      if (groupsRef.current.plan) groupsRef.current.plan.visible = vis.showPlan;
      if (groupsRef.current.points) groupsRef.current.points.visible = vis.showPoints;
      if (groupsRef.current.path) groupsRef.current.path.visible = vis.showPath;
      if (groupsRef.current.gates) groupsRef.current.gates.visible = vis.showPath;
      if (groupsRef.current.notes) groupsRef.current.notes.visible = vis.showPath;
      if (groupsRef.current.crashes) groupsRef.current.crashes.visible = vis.showCrashes;

      const desiredSide = autoPeelRef.current ? THREE.BackSide : THREE.DoubleSide;
      for (const f of fillMatsRef.current) {
        if (f.kind === "wall" && f.mat.side !== desiredSide) {
          f.mat.side = desiredSide;
        }
        updateHitboxUniforms(f.mat, f.kind, {
          nowS,
          clipZMax: cutZRef.current,
        });
      }
      if (pointsMatRef.current) {
        pointsMatRef.current.uniforms.uClipZMax.value = cutZRef.current;
      }
      renderer.render(scene, camera);
    };
    renderLoop();

    return () => {
      cancelAnimationFrame(rafId);
      el.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      el.removeEventListener("wheel", onWheel);
      el.removeEventListener("contextmenu", onContext);
      window.removeEventListener("resize", onResize);
      droneMeshRef.current = null;
      cameraPresetRef.current = null;
      for (const d of disposables) d.dispose();
      renderer.dispose();
      if (el.parentNode === container) container.removeChild(el);
    };
  }, [trajectory, sceneBounds, collisionWorld, greedyMesh, floorPlanUrl, floorPlanMeta, hologramPointsBuffer]);

  // Lightweight dynamic marker effects (M4.5.2: never destroy WebGLRenderer on live updates!)
  useEffect(() => {
    const group = groupsRef.current.gates;
    if (!group) return;
    group.clear();
    if (!courseGates || courseGates.length === 0) return;
    const extent = sceneExtentRef.current;
    const gateGeo = new THREE.TorusGeometry(Math.max(0.35, extent * 0.016), Math.max(0.05, extent * 0.0028), 8, 20);
    const gateMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
    for (const g of courseGates) {
      const gm = new THREE.Mesh(gateGeo, gateMat);
      gm.position.copy(toThree(g.pos));
      group.add(gm);
    }
    return () => {
      group.clear();
      gateGeo.dispose();
      gateMat.dispose();
    };
  }, [courseGates, sceneBounds, trajectory, greedyMesh]);

  useEffect(() => {
    const group = groupsRef.current.notes;
    if (!group) return;
    group.clear();
    if (!notes || notes.length === 0) return;
    const extent = sceneExtentRef.current;
    const nGeo = new THREE.SphereGeometry(Math.max(0.14, extent * 0.007), 10, 10);
    const nMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc });
    for (const n of notes) {
      const nm = new THREE.Mesh(nGeo, nMat);
      nm.position.copy(toThree(n.pos));
      group.add(nm);
    }
    return () => {
      group.clear();
      nGeo.dispose();
      nMat.dispose();
    };
  }, [notes, sceneBounds, trajectory, greedyMesh]);

  useEffect(() => {
    const group = groupsRef.current.crashes;
    if (!group) return;
    group.clear();
    if (crashEvents.length === 0) return;
    const extent = sceneExtentRef.current;
    const cGeo = new THREE.OctahedronGeometry(Math.max(0.16, extent * 0.008));
    const hardMat = new THREE.MeshBasicMaterial({ color: 0xfb7185 });
    const touchMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24 });
    for (const ev of crashEvents) {
      const cm = new THREE.Mesh(cGeo, ev.severity === "crash" ? hardMat : touchMat);
      cm.position.copy(toThree(ev.pointEnu));
      group.add(cm);
    }
    return () => {
      group.clear();
      cGeo.dispose();
      hardMat.dispose();
      touchMat.dispose();
    };
  }, [crashEvents, sceneBounds, trajectory, greedyMesh]);

  useEffect(() => {
    const mesh = droneMeshRef.current;
    if (!mesh) return;
    if (simPos) {
      mesh.position.set(simPos[0], simPos[2], -simPos[1]);
      return;
    }
    const tc = trajectoryRef.current;
    const { pos } = tc.interpPosQuat(tS);
    const fwd = tc.tangentAt(tS);
    mesh.position.set(pos[0], pos[2], -pos[1]);
    mesh.lookAt(pos[0] + fwd[0], pos[2] + fwd[2], -(pos[1] + fwd[1]));
  }, [tS, simPos]);

  const applyPreset = (p: CutPresetId) => setCutZMax(computeCutPresetZ(p, sceneBounds));

  return (
    <div className="fixed inset-0 z-0 h-full w-full" aria-label="3D Hologram Overview">
      <div ref={hostRef} className="h-full w-full cursor-grab active:cursor-grabbing" />

      {bannerText && (
        <div className="pointer-events-auto fixed left-1/2 top-16 z-30 flex -translate-x-1/2 items-center gap-3 rounded-full border border-amber-400/40 bg-[#15171c]/90 px-4 py-2 text-xs text-amber-200 shadow-lg backdrop-blur-md">
          <span>{bannerText}</span>
          {onRetryLive && (
            <button
              type="button"
              onClick={onRetryLive}
              className="rounded-full bg-[#f2c230] px-3 py-1 text-[11px] font-semibold text-[#14120c] hover:brightness-105"
            >
              Try the live view again
            </button>
          )}
        </div>
      )}

      {/* Hologram Cutaway & Layer Controls Dock */}
      <div className={`pointer-events-auto fixed left-1/2 ${aboveDock ? "bottom-40" : "bottom-24"} z-30 flex -translate-x-1/2 flex-col gap-2 rounded-2xl border border-cyan-400/30 bg-[#0e121a]/90 px-4 py-2.5 font-mono text-[10px] text-zinc-200 shadow-2xl backdrop-blur-md`}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <span className="font-bold text-cyan-300">Z-CUT</span>
            <input
              type="range"
              aria-label="Vertical cutaway height"
              min={sliderMin}
              max={sliderMax}
              step={0.05}
              value={cutZMax}
              onChange={(e) => setCutZMax(Number(e.target.value))}
              className="w-36 accent-cyan-400"
            />
            <span className="w-12 text-right text-cyan-200">
              {(cutZMax - sceneBounds.floorZ).toFixed(1)}m
            </span>
          </div>

          <div className="flex items-center gap-1">
            {(
              [
                ["auto_dollhouse", "Dollhouse"],
                ["wall_cut_15", "1.5m"],
                ["low_slice_09", "0.9m"],
                ["full_shell", "Full"],
              ] as Array<[CutPresetId, string]>
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => applyPreset(id)}
                className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 hover:bg-white/15"
              >
                {label}
              </button>
            ))}
          </div>

          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Close hologram overview"
              className="rounded border border-white/10 bg-white/5 p-1 text-zinc-400 hover:bg-white/15 hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1">
            {(
              [
                ["Shell", showShell, () => setShowShell((v) => !v)],
                ["Plan", showPlan, () => setShowPlan((v) => !v)],
                ["Points", showPoints, () => setShowPoints((v) => !v)],
                ["Path", showPath, () => setShowPath((v) => !v)],
                ["Crashes", showCrashes, () => setShowCrashes((v) => !v)],
                ["Auto-Peel", autoPeel, () => setAutoPeel((v) => !v)],
              ] as Array<[string, boolean, () => void]>
            ).map(([label, active, onClick]) => (
              <button
                key={label}
                type="button"
                onClick={onClick}
                aria-pressed={active}
                className={`rounded border px-2 py-0.5 transition ${
                  active
                    ? "border-cyan-400/55 bg-cyan-500/20 text-cyan-200"
                    : "border-white/10 bg-white/5 text-zinc-400"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => cameraPresetRef.current?.("dollhouse")}
              className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 hover:bg-white/15"
            >
              Iso
            </button>
            <button
              type="button"
              onClick={() => cameraPresetRef.current?.("blueprint")}
              className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 hover:bg-white/15"
            >
              Top
            </button>
            <button
              type="button"
              onClick={() => cameraPresetRef.current?.("drone")}
              className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 hover:bg-white/15"
            >
              Drone
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
