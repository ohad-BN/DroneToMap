import { useEffect, useMemo, useRef, useState } from "react";
import {
  SparkRenderer,
  SplatEdit,
  SplatEditRgbaBlendMode,
  SplatEditSdf,
  SplatEditSdfType,
  SplatFileType,
  SplatMesh,
} from "@sparkjsdev/spark";
import * as THREE from "three";
import { FlipVertical2, X } from "lucide-react";
import type { CourseGate, DioramaMeta, FloorPlanMeta, SceneNote } from "../api/types";
import type { Vec3 } from "../viewer/cameraMath";
import type { CollisionWorld } from "../viewer/collisionWorld";
import type { CrashEvent } from "../viewer/crashTracker";
import {
  computeBoxSliceTransform,
  computePlaneSliceTransform,
  defaultSliceFrac01,
  FULL_BOX_RANGES,
  inferSplatFileKind,
  presetSliceFrac01,
  resolveDioramaBounds,
  type BoxRanges01,
  type DioramaPresetId,
  type PlaneSliceAxis,
  type SliceAxis,
} from "../viewer/dioramaModel";
import { parseHologramPoints } from "../viewer/hologramModel";
import { floorPlanWorldBounds, resolveTeleportTarget } from "../viewer/minimapModel";
import type { SceneBounds } from "../viewer/sceneBounds";
import type { TrajectoryController } from "../viewer/trajectory";
import type { TsdfSurfaceMesh } from "../viewer/tsdfMeshLoader";

export interface HologramOverview3DProps {
  trajectory: TrajectoryController;
  sceneBounds: SceneBounds;
  collisionWorld: CollisionWorld | null;
  /** Lightweight D2MM Surface Nets proxy mesh (reused when Hitboxes toggled ON — zero EdgesGeometry freeze!). */
  tsdfSurfaceMesh?: TsdfSurfaceMesh | null;
  /** Sky/cloud-stripped diorama.splat (preferred) or fallback scene.splat / splat.ply URL. */
  splatUrl?: string | null;
  dioramaMeta?: DioramaMeta | null;
  floorPlanUrl?: string | null;
  floorPlanMeta?: FloorPlanMeta | null;
  /** Optional legacy D2MP point cloud fallback when no splat URL is available. */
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
}

const POINTS_VERT = /* glsl */ `
precision highp float;
attribute vec3 color;
varying vec3 vColor;
varying vec3 vWorldPos;
uniform float uPointSize;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vColor = color;
  vec4 mv = viewMatrix * wp;
  gl_PointSize = clamp(uPointSize * (12.0 / max(-mv.z, 1.0)), 1.6, 5.5);
  gl_Position = projectionMatrix * mv;
}
`;

const POINTS_FRAG = /* glsl */ `
precision highp float;
varying vec3 vColor;
varying vec3 vWorldPos;
uniform vec3 uCropMin;
uniform vec3 uCropMax;
uniform int uCropEnabled;
void main() {
  if (uCropEnabled == 1) {
    if (
      vWorldPos.x < uCropMin.x || vWorldPos.x > uCropMax.x ||
      vWorldPos.y < uCropMin.y || vWorldPos.y > uCropMax.y ||
      vWorldPos.z < uCropMin.z || vWorldPos.z > uCropMax.z
    ) discard;
  }
  vec2 c = gl_PointCoord - 0.5;
  if (dot(c, c) > 0.25) discard;
  gl_FragColor = vec4(vColor, 0.92);
}
`;

const HITBOX_VERT = /* glsl */ `
precision highp float;
varying vec3 vNormalW;
varying vec3 vViewDir;
varying vec3 vWorldPos;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vNormalW = normalize(mat3(modelMatrix) * normal);
  vViewDir = normalize(cameraPosition - wp.xyz);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const HITBOX_FRAG = /* glsl */ `
precision highp float;
varying vec3 vNormalW;
varying vec3 vViewDir;
varying vec3 vWorldPos;
uniform vec3 uColor;
uniform vec3 uCropMin;
uniform vec3 uCropMax;
uniform int uCropEnabled;
void main() {
  if (uCropEnabled == 1) {
    if (
      vWorldPos.x < uCropMin.x || vWorldPos.x > uCropMax.x ||
      vWorldPos.y < uCropMin.y || vWorldPos.y > uCropMax.y ||
      vWorldPos.z < uCropMin.z || vWorldPos.z > uCropMax.z
    ) discard;
  }
  float fresnel = pow(1.0 - abs(dot(normalize(vNormalW), normalize(vViewDir))), 2.1);
  float alpha = mix(0.05, 0.42, fresnel);
  gl_FragColor = vec4(uColor, alpha);
}
`;

const toThree = (p: Vec3): THREE.Vector3 => new THREE.Vector3(p[0], p[2], -p[1]);

const AXIS_TABS: Array<[SliceAxis, string]> = [
  ["z", "Z"],
  ["x", "X"],
  ["y", "Y"],
  ["box", "Box"],
];

function computeActiveClipBox(
  axis: SliceAxis,
  frac01: number,
  flip: boolean,
  boxRanges: BoxRanges01,
  skyCrop: boolean,
  dioramaBounds: ReturnType<typeof resolveDioramaBounds>
): { enabled: boolean; min: THREE.Vector3; max: THREE.Vector3 } {
  const bMin = [dioramaBounds.min[0], dioramaBounds.min[1], dioramaBounds.min[2]];
  const bMax = [dioramaBounds.max[0], dioramaBounds.max[1], dioramaBounds.max[2]];
  let minEnu = skyCrop ? [bMin[0], bMin[1], bMin[2]] : [-1e4, -1e4, -1e4];
  let maxEnu = skyCrop ? [bMax[0], bMax[1], bMax[2]] : [1e4, 1e4, 1e4];
  let enabled = skyCrop;

  if (axis === "box") {
    const bt = computeBoxSliceTransform(boxRanges, dioramaBounds);
    return {
      enabled: true,
      min: new THREE.Vector3(
        bt.centerThree[0] - bt.halfExtentsThree[0],
        bt.centerThree[1] - bt.halfExtentsThree[1],
        bt.centerThree[2] - bt.halfExtentsThree[2]
      ),
      max: new THREE.Vector3(
        bt.centerThree[0] + bt.halfExtentsThree[0],
        bt.centerThree[1] + bt.halfExtentsThree[1],
        bt.centerThree[2] + bt.halfExtentsThree[2]
      ),
    };
  }

  enabled = true;
  const pt = computePlaneSliceTransform(axis, frac01, dioramaBounds, flip);
  const idx = axis === "x" ? 0 : axis === "y" ? 1 : 2;
  if (flip) {
    minEnu[idx] = Math.max(minEnu[idx], pt.cutValueEnu);
  } else {
    maxEnu[idx] = Math.min(maxEnu[idx], pt.cutValueEnu);
  }
  return {
    enabled,
    min: new THREE.Vector3(minEnu[0], minEnu[2], -maxEnu[1]),
    max: new THREE.Vector3(maxEnu[0], maxEnu[2], -minEnu[1]),
  };
}

export function HologramOverview3D({
  trajectory,
  sceneBounds,
  collisionWorld,
  tsdfSurfaceMesh,
  splatUrl,
  dioramaMeta,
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
}: HologramOverview3DProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);

  const dioramaBounds = useMemo(
    () => resolveDioramaBounds(dioramaMeta, sceneBounds),
    [dioramaMeta, sceneBounds]
  );

  const [axis, setAxis] = useState<SliceAxis>("z");
  const [sliceFracs, setSliceFracs] = useState<Record<PlaneSliceAxis, number>>(() => ({
    z: defaultSliceFrac01(dioramaMeta, resolveDioramaBounds(dioramaMeta, sceneBounds)),
    x: 1.0,
    y: 1.0,
  }));
  const [flip, setFlip] = useState(false);
  const [boxRanges, setBoxRanges] = useState<BoxRanges01>(FULL_BOX_RANGES);

  // Photoreal miniature defaults: Sky Crop / Path / Crashes / Base ON; Hitboxes / Plan / Points OFF
  const [skyCrop, setSkyCrop] = useState(true);
  const [showHitboxes, setShowHitboxes] = useState(false);
  const [showPath, setShowPath] = useState(true);
  const [showCrashes, setShowCrashes] = useState(true);
  const [showBase, setShowBase] = useState(true);
  const [showPlan, setShowPlan] = useState(false);
  const [showPoints, setShowPoints] = useState(() => !splatUrl);

  const [loadProgress, setLoadProgress] = useState<number | null>(splatUrl ? 0 : null);
  const [splatError, setSplatError] = useState<string | null>(null);
  const [webglError, setWebglError] = useState<string | null>(null);

  // Reset default Z cut height when switching scenes or loading dioramaMeta
  const boundsKey = `${dioramaBounds.min.join(",")}|${dioramaBounds.max.join(",")}|${dioramaMeta?.default_cut_z ?? ""}`;
  useEffect(() => {
    setSliceFracs({
      z: defaultSliceFrac01(dioramaMeta, dioramaBounds),
      x: 1.0,
      y: 1.0,
    });
    setBoxRanges(FULL_BOX_RANGES);
    setFlip(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [boundsKey]);

  // If splatUrl becomes unavailable, surface fallback points cleanly
  useEffect(() => {
    if (!splatUrl) {
      setShowPoints(true);
      setLoadProgress(null);
    }
  }, [splatUrl]);

  const activePlaneAxis: PlaneSliceAxis = axis === "box" ? "z" : axis;
  const activeFrac = sliceFracs[activePlaneAxis];
  const activePlaneTransform = useMemo(
    () => computePlaneSliceTransform(activePlaneAxis, activeFrac, dioramaBounds, flip),
    [activePlaneAxis, activeFrac, dioramaBounds, flip]
  );

  // Refs synced synchronously so render loop never rebuilds WebGL context
  const stateRef = useRef({
    axis,
    sliceFracs,
    flip,
    boxRanges,
    skyCrop,
    showHitboxes,
    showPath,
    showCrashes,
    showBase,
    showPlan,
    showPoints,
    dioramaBounds,
  });
  stateRef.current = {
    axis,
    sliceFracs,
    flip,
    boxRanges,
    skyCrop,
    showHitboxes,
    showPath,
    showCrashes,
    showBase,
    showPlan,
    showPoints,
    dioramaBounds,
  };

  const droneMeshRef = useRef<THREE.Mesh | null>(null);
  const cameraPresetRef = useRef<((preset: "iso" | "top" | "side" | "drone") => void) | null>(null);
  const groupsRef = useRef<{
    base?: THREE.Group;
    hitboxes?: THREE.Group;
    plan?: THREE.Group;
    points?: THREE.Group;
    path?: THREE.Group;
    gates?: THREE.Group;
    notes?: THREE.Group;
    crashes?: THREE.Group;
  }>({});
  const hitboxMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const pointsMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const sceneExtentRef = useRef(12);
  const trajectoryRef = useRef(trajectory);
  trajectoryRef.current = trajectory;
  const onFlyToRef = useRef(onFlyTo);
  onFlyToRef.current = onFlyTo;
  const cwRef = useRef(collisionWorld);
  cwRef.current = collisionWorld;
  const boundsRef = useRef(sceneBounds);
  boundsRef.current = sceneBounds;

  // Main WebGL2 + Spark scene lifecycle (runs only when core asset/scene changes)
  useEffect(() => {
    const container = hostRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        powerPreference: "high-performance",
      });
    } catch {
      setWebglError("WebGL2 is unavailable in this browser.");
      return;
    }
    setWebglError(null);
    setSplatError(null);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#141918");

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    const camera = new THREE.PerspectiveCamera(46, width / Math.max(height, 1), 0.1, 1500);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    const el = renderer.domElement;
    const onContextLost = (ev: Event) => {
      ev.preventDefault();
      setWebglError("WebGL context was lost — close and reopen the 3D diorama.");
    };
    el.addEventListener("webglcontextlost", onContextLost);

    const disposables: Array<{ dispose: () => void }> = [];

    const db = stateRef.current.dioramaBounds;
    const center = new THREE.Vector3(
      (db.min[0] + db.max[0]) * 0.5,
      db.floorZ + (db.max[2] - db.floorZ) * 0.3,
      -(db.min[1] + db.max[1]) * 0.5
    );
    const spanX = db.max[0] - db.min[0];
    const spanY = db.max[1] - db.min[1];
    const extent = Math.max(spanX, spanY, trajectory.extent, 8);
    sceneExtentRef.current = extent;

    // --- Layer 0: Clean dark charcoal architectural pedestal + subtle teal grid ---
    const baseGroup = new THREE.Group();
    const plinthGeo = new THREE.BoxGeometry(spanX * 1.04, 0.24, spanY * 1.04);
    const plinthMat = new THREE.MeshBasicMaterial({
      color: 0x1b2220,
      transparent: true,
      opacity: 0.72,
    });
    const plinth = new THREE.Mesh(plinthGeo, plinthMat);
    plinth.position.set(center.x, db.floorZ - 0.16, center.z);
    const plinthEdgeGeo = new THREE.EdgesGeometry(plinthGeo);
    const plinthEdgeMat = new THREE.LineBasicMaterial({
      color: 0x456556,
      transparent: true,
      opacity: 0.55,
    });
    const plinthEdges = new THREE.LineSegments(plinthEdgeGeo, plinthEdgeMat);
    plinthEdges.position.copy(plinth.position);
    const grid = new THREE.GridHelper(Math.ceil(extent * 1.6), 24, 0x3b6973, 0x222c2a);
    grid.position.set(center.x, db.floorZ - 0.03, center.z);
    baseGroup.add(plinth, plinthEdges, grid);
    scene.add(baseGroup);
    disposables.push(plinthGeo, plinthMat, plinthEdgeGeo, plinthEdgeMat);

    // --- Layer 1: Spark Photoreal 3DGS Diorama + Global GPU SplatEdit Crop/Slice ---
    const cropEdit = new SplatEdit({
      name: "diorama-sky-crop",
      rgbaBlendMode: SplatEditRgbaBlendMode.MULTIPLY,
      softEdge: 0.14,
      invert: true,
    });
    const cropSdf = new SplatEditSdf({
      type: SplatEditSdfType.BOX,
      color: new THREE.Color(1, 1, 1),
      opacity: 0,
    });
    cropEdit.addSdf(cropSdf);
    scene.add(cropEdit);

    const sliceEdit = new SplatEdit({
      name: "diorama-plane-slice",
      rgbaBlendMode: SplatEditRgbaBlendMode.MULTIPLY,
      softEdge: 0.09,
      invert: false,
    });
    const sliceSdf = new SplatEditSdf({
      type: SplatEditSdfType.PLANE,
      color: new THREE.Color(1, 1, 1),
      opacity: 0,
    });
    sliceEdit.addSdf(sliceSdf);
    scene.add(sliceEdit);

    // Translucent cyan/teal watermelon cut-plane rim indicator
    const rimHolder = new THREE.Group();
    const rimRectGeo = new THREE.BufferGeometry();
    rimRectGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([
          -0.5, -0.5, 0,
          0.5, -0.5, 0,
          0.5, 0.5, 0,
          -0.5, 0.5, 0,
        ]),
        3
      )
    );
    const rimLineMat = new THREE.LineBasicMaterial({
      color: 0x5eead4,
      transparent: true,
      opacity: 0.72,
    });
    const rimLoop = new THREE.LineLoop(rimRectGeo, rimLineMat);
    const rimFillGeo = new THREE.PlaneGeometry(1, 1);
    const rimFillMat = new THREE.MeshBasicMaterial({
      color: 0x3b6973,
      transparent: true,
      opacity: 0.07,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const rimFill = new THREE.Mesh(rimFillGeo, rimFillMat);
    rimHolder.add(rimLoop, rimFill);
    scene.add(rimHolder);
    disposables.push(rimRectGeo, rimLineMat, rimFillGeo, rimFillMat);

    // Align ENU Z-up splat files into Three.js Y-up: (x, y, z) -> (x, z, -y)
    const enuRoot = new THREE.Group();
    enuRoot.rotation.x = -Math.PI * 0.5;
    scene.add(enuRoot);

    let spark: SparkRenderer | null = null;
    let splatMesh: SplatMesh | null = null;
    let disposed = false;

    if (splatUrl) {
      setLoadProgress(0);
      try {
        spark = new SparkRenderer({
          renderer,
          sortRadial: false,
          blurAmount: 0.3,
        });
        scene.add(spark);
        const kind = inferSplatFileKind(splatUrl);
        const fileTypeMap: Record<string, SplatFileType> = {
          splat: SplatFileType.SPLAT,
          ply: SplatFileType.PLY,
          spz: SplatFileType.SPZ,
          ksplat: SplatFileType.KSPLAT,
          rad: SplatFileType.RAD,
        };
        const explicitFileType = kind ? fileTypeMap[kind] : undefined;
        const explicitFileName = kind ? `diorama.${kind}` : undefined;
        splatMesh = new SplatMesh({
          url: splatUrl,
          fileType: explicitFileType,
          fileName: explicitFileName,
          onProgress: (ev) => {
            if (!disposed) {
              setLoadProgress(ev.lengthComputable && ev.total > 0 ? ev.loaded / ev.total : null);
            }
          },
        });
        enuRoot.add(splatMesh);
        splatMesh.initialized.then(
          () => {
            if (!disposed) setLoadProgress(null);
          },
          (err: unknown) => {
            if (!disposed) {
              setLoadProgress(null);
              const detail =
                err instanceof Error
                  ? err.message
                  : typeof err === "string"
                    ? err
                    : typeof err === "object" && err !== null && "message" in err && typeof (err as { message?: unknown }).message === "string"
                      ? (err as { message: string }).message
                      : "Could not load 3DGS diorama.";
              setSplatError(detail);
              setShowPoints(true);
            }
          }
        );
      } catch (err) {
        setLoadProgress(null);
        setSplatError(err instanceof Error ? err.message : "Spark renderer unavailable.");
        setShowPoints(true);
      }
    } else {
      setLoadProgress(null);
    }

    // --- Layer 2: Optional D2MP RGB point cloud fallback ---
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
              uPointSize: { value: 2.4 },
              uCropMin: { value: new THREE.Vector3(-1e4, -1e4, -1e4) },
              uCropMax: { value: new THREE.Vector3(1e4, 1e4, 1e4) },
              uCropEnabled: { value: 1 },
            },
          });
          pointsGroup.add(new THREE.Points(pGeo, pointsMat));
          disposables.push(pGeo, pointsMat);
        }
      } catch {
        // ignore invalid optional fallback buffer
      }
    }
    scene.add(pointsGroup);

    // --- Layer 3: Optional cropped floor_plan.png (OFF by default) ---
    const planGroup = new THREE.Group();
    if (floorPlanUrl && floorPlanMeta) {
      const fb = floorPlanWorldBounds(floorPlanMeta);
      const loader = new THREE.TextureLoader();
      loader.load(floorPlanUrl, (tex) => {
        if (disposed) {
          tex.dispose();
          return;
        }
        const imgW = (tex.image as HTMLImageElement).width || fb.sourceW;
        const imgH = (tex.image as HTMLImageElement).height || fb.sourceH;
        const cropH = Math.min(1, fb.sourceH / Math.max(imgH, 1));
        tex.repeat.set(Math.min(1, fb.sourceW / Math.max(imgW, 1)), cropH);
        tex.offset.set(0, 1 - cropH);
        tex.colorSpace = THREE.SRGBColorSpace;
        const planeGeo = new THREE.PlaneGeometry(fb.east - fb.west, fb.north - fb.south);
        planeGeo.rotateX(-Math.PI * 0.5);
        const planeMat = new THREE.MeshBasicMaterial({
          map: tex,
          transparent: true,
          opacity: 0.72,
          side: THREE.DoubleSide,
        });
        const plane = new THREE.Mesh(planeGeo, planeMat);
        plane.position.set(
          (fb.west + fb.east) * 0.5,
          db.floorZ + 0.015,
          -(fb.north + fb.south) * 0.5
        );
        planGroup.add(plane);
        disposables.push(tex, planeGeo, planeMat);
      });
    }
    scene.add(planGroup);

    // --- Layer 4: Hitboxes group (populated lazily only when toggled ON) ---
    const hitboxesGroup = new THREE.Group();
    scene.add(hitboxesGroup);

    // --- Layer 5: Flight path, drone marker, dynamic gates/notes/crashes ---
    const pathGroup = new THREE.Group();
    const pts = trajectory.getRoutePoints().map(toThree);
    if (pts.length >= 2) {
      const curve = new THREE.CatmullRomCurve3(pts);
      const tubeGeo = new THREE.TubeGeometry(
        curve,
        Math.max(pts.length * 2, 64),
        Math.max(0.055, extent * 0.0028),
        8,
        false
      );
      const tubeMat = new THREE.MeshBasicMaterial({ color: 0xf2c230 });
      pathGroup.add(new THREE.Mesh(tubeGeo, tubeMat));
      disposables.push(tubeGeo, tubeMat);
    }
    if (pts.length >= 1) {
      const capGeo = new THREE.SphereGeometry(Math.max(0.2, extent * 0.009), 14, 14);
      const sMat = new THREE.MeshBasicMaterial({ color: 0x34d399 });
      const eMat = new THREE.MeshBasicMaterial({ color: 0xfb7185 });
      const sMesh = new THREE.Mesh(capGeo, sMat);
      sMesh.position.copy(pts[0]);
      const eMesh = new THREE.Mesh(capGeo, eMat);
      eMesh.position.copy(pts[pts.length - 1]);
      pathGroup.add(sMesh, eMesh);
      disposables.push(capGeo, sMat, eMat);
    }
    const droneGeo = new THREE.ConeGeometry(Math.max(0.24, extent * 0.01), Math.max(0.7, extent * 0.024), 12);
    droneGeo.rotateX(Math.PI / 2);
    const droneMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    const droneMesh = new THREE.Mesh(droneGeo, droneMat);
    if (pts.length > 0) droneMesh.position.copy(pts[0]);
    pathGroup.add(droneMesh);
    droneMeshRef.current = droneMesh;
    disposables.push(droneGeo, droneMat);
    scene.add(pathGroup);

    const gatesGroup = new THREE.Group();
    const notesGroup = new THREE.Group();
    const crashesGroup = new THREE.Group();
    scene.add(gatesGroup, notesGroup, crashesGroup);

    pointsMatRef.current = pointsMat;
    groupsRef.current = {
      base: baseGroup,
      hitboxes: hitboxesGroup,
      plan: planGroup,
      points: pointsGroup,
      path: pathGroup,
      gates: gatesGroup,
      notes: notesGroup,
      crashes: crashesGroup,
    };

    // --- All-axis Orbit / Tilt / Pan / Zoom + Click-to-Fly ---
    const target = center.clone();
    let theta = Math.PI * 0.25;
    let phi = Math.PI * 0.28;
    let radius = extent * 1.18;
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
      if (preset === "iso") {
        target.copy(center);
        theta = Math.PI * 0.25;
        phi = Math.PI * 0.28;
        radius = extent * 1.18;
      } else if (preset === "top") {
        target.copy(center);
        theta = -Math.PI * 0.5;
        phi = 0.05;
        radius = extent * 1.25;
      } else if (preset === "side") {
        target.copy(center);
        theta = 0;
        phi = Math.PI * 0.46;
        radius = extent * 1.22;
      } else {
        target.copy(droneMesh.position);
        radius = Math.max(5.5, extent * 0.42);
        phi = Math.PI * 0.30;
      }
      updateCamera();
    };

    const raycaster = new THREE.Raycaster();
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
        phi = Math.min(Math.PI * 0.495, Math.max(0.04, phi - dy * 0.007));
      }
      updateCamera();
    };
    const onUp = (ev: PointerEvent) => {
      const wasMoved = moved;
      dragging = false;
      if (!wasMoved && onFlyToRef.current && ev.button === 0) {
        const rect = el.getBoundingClientRect();
        const ndc = new THREE.Vector2(
          ((ev.clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1,
          -((ev.clientY - rect.top) / Math.max(rect.height, 1)) * 2 + 1
        );
        raycaster.setFromCamera(ndc, camera);
        const st = stateRef.current;
        const targetZ = st.dioramaBounds.floorZ + 1.5;
        const floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -st.dioramaBounds.floorZ);
        const hit = new THREE.Vector3();
        if (raycaster.ray.intersectPlane(floorPlane, hit)) {
          const safe = resolveTeleportTarget([hit.x, -hit.z], targetZ, boundsRef.current, cwRef.current);
          onFlyToRef.current(safe);
        }
      }
    };
    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      radius = Math.min(extent * 4.5, Math.max(2.0, radius * (ev.deltaY > 0 ? 1.1 : 0.9)));
      updateCamera();
    };
    const onContext = (ev: MouseEvent) => ev.preventDefault();
    const resize = () => {
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const resizeObs = typeof ResizeObserver !== "undefined" ? new ResizeObserver(resize) : null;
    resizeObs?.observe(container);

    el.addEventListener("pointerdown", onDown);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    el.addEventListener("wheel", onWheel, { passive: false });
    el.addEventListener("contextmenu", onContext);
    window.addEventListener("resize", resize);

    let rafId = 0;
    const renderLoop = () => {
      rafId = requestAnimationFrame(renderLoop);
      const st = stateRef.current;

      // Sync layer visibility
      if (groupsRef.current.base) groupsRef.current.base.visible = st.showBase;
      if (groupsRef.current.hitboxes) groupsRef.current.hitboxes.visible = st.showHitboxes;
      if (groupsRef.current.plan) groupsRef.current.plan.visible = st.showPlan;
      if (groupsRef.current.points) groupsRef.current.points.visible = st.showPoints;
      if (groupsRef.current.path) groupsRef.current.path.visible = st.showPath;
      if (groupsRef.current.gates) groupsRef.current.gates.visible = st.showPath;
      if (groupsRef.current.notes) groupsRef.current.notes.visible = st.showPath;
      if (groupsRef.current.crashes) groupsRef.current.crashes.visible = st.showCrashes;

      // Sync GPU Spark cropEdit (Sky Crop / 6-sided Box mode)
      if (st.axis === "box") {
        const bt = computeBoxSliceTransform(st.boxRanges, st.dioramaBounds);
        cropEdit.visible = true;
        cropSdf.visible = true;
        cropSdf.position.set(bt.centerThree[0], bt.centerThree[1], bt.centerThree[2]);
        cropSdf.scale.set(bt.halfExtentsThree[0], bt.halfExtentsThree[1], bt.halfExtentsThree[2]);
        cropSdf.updateMatrixWorld(true);

        sliceEdit.visible = false;
        rimHolder.visible = false;
      } else {
        cropEdit.visible = st.skyCrop;
        cropSdf.visible = st.skyCrop;
        if (st.skyCrop) {
          const bt = computeBoxSliceTransform(FULL_BOX_RANGES, st.dioramaBounds);
          cropSdf.position.set(bt.centerThree[0], bt.centerThree[1], bt.centerThree[2]);
          cropSdf.scale.set(bt.halfExtentsThree[0], bt.halfExtentsThree[1], bt.halfExtentsThree[2]);
          cropSdf.updateMatrixWorld(true);
        }

        const pAxis = st.axis;
        const frac = st.sliceFracs[pAxis];
        const pt = computePlaneSliceTransform(pAxis, frac, st.dioramaBounds, st.flip);
        // Disable plane cut cleanly at 100% (unflipped) or 0% (flipped) so nothing trims prematurely
        const planeActive = st.flip ? frac > 0.005 : frac < 0.995;
        sliceEdit.visible = planeActive;
        sliceSdf.visible = planeActive;
        sliceSdf.invert = pt.invert;
        sliceSdf.position.set(pt.positionThree[0], pt.positionThree[1], pt.positionThree[2]);
        sliceSdf.rotation.set(pt.rotationEuler[0], pt.rotationEuler[1], pt.rotationEuler[2]);
        sliceSdf.updateMatrixWorld(true);

        rimHolder.visible = planeActive;
        if (planeActive) {
          rimHolder.position.set(pt.positionThree[0], pt.positionThree[1], pt.positionThree[2]);
          rimHolder.rotation.set(pt.rotationEuler[0], pt.rotationEuler[1], pt.rotationEuler[2]);
          rimHolder.scale.set(pt.rimSize[0], pt.rimSize[1], 1);
        }
      }

      // Sync fallback point cloud & hitbox clip uniforms
      const clipBox = computeActiveClipBox(
        st.axis,
        st.sliceFracs[st.axis === "box" ? "z" : st.axis],
        st.flip,
        st.boxRanges,
        st.skyCrop,
        st.dioramaBounds
      );
      if (pointsMatRef.current) {
        pointsMatRef.current.uniforms.uCropEnabled.value = clipBox.enabled ? 1 : 0;
        pointsMatRef.current.uniforms.uCropMin.value.copy(clipBox.min);
        pointsMatRef.current.uniforms.uCropMax.value.copy(clipBox.max);
      }
      if (hitboxMatRef.current) {
        hitboxMatRef.current.uniforms.uCropEnabled.value = clipBox.enabled ? 1 : 0;
        hitboxMatRef.current.uniforms.uCropMin.value.copy(clipBox.min);
        hitboxMatRef.current.uniforms.uCropMax.value.copy(clipBox.max);
      }

      renderer.render(scene, camera);
    };
    renderLoop();

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      resizeObs?.disconnect();
      el.removeEventListener("webglcontextlost", onContextLost);
      el.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      el.removeEventListener("wheel", onWheel);
      el.removeEventListener("contextmenu", onContext);
      window.removeEventListener("resize", resize);
      droneMeshRef.current = null;
      cameraPresetRef.current = null;
      pointsMatRef.current = null;
      splatMesh?.dispose();
      void spark;
      for (const d of disposables) d.dispose();
      scene.clear();
      renderer.dispose();
      renderer.forceContextLoss();
      if (el.parentNode === container) container.removeChild(el);
    };
  }, [trajectory, sceneBounds, splatUrl, floorPlanUrl, floorPlanMeta, hologramPointsBuffer]);

  // Lazy Hitboxes layer: built ONLY when toggled ON (zero EdgesGeometry freeze on open!)
  useEffect(() => {
    const group = groupsRef.current.hitboxes;
    if (!group) return;
    group.clear();
    if (!showHitboxes) {
      hitboxMatRef.current = null;
      return;
    }
    const localDisposables: Array<{ dispose: () => void }> = [];

    if (tsdfSurfaceMesh && tsdfSurfaceMesh.triCount > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(tsdfSurfaceMesh.positionsThree, 3));
      geo.setAttribute("normal", new THREE.BufferAttribute(tsdfSurfaceMesh.normalsThree, 3));
      geo.setIndex(new THREE.BufferAttribute(tsdfSurfaceMesh.indices, 1));
      const mat = new THREE.ShaderMaterial({
        vertexShader: HITBOX_VERT,
        fragmentShader: HITBOX_FRAG,
        transparent: true,
        depthWrite: false,
        side: THREE.FrontSide,
        uniforms: {
          uColor: { value: new THREE.Color(0x5eead4) },
          uCropMin: { value: new THREE.Vector3(-1e4, -1e4, -1e4) },
          uCropMax: { value: new THREE.Vector3(1e4, 1e4, 1e4) },
          uCropEnabled: { value: 1 },
        },
      });
      hitboxMatRef.current = mat;
      group.add(new THREE.Mesh(geo, mat));
      localDisposables.push(geo, mat);
    }

    if (collisionWorld && collisionWorld.boxes.length > 0) {
      for (const b of collisionWorld.boxes) {
        const boxGeo = new THREE.BoxGeometry(b.size[0], b.size[2], b.size[1]);
        const edgeGeo = new THREE.EdgesGeometry(boxGeo, 25);
        const col = b.kind === "nofly" ? 0xf43f5e : b.kind === "building" ? 0xfb923c : 0xfacc15;
        const edgeMat = new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.9 });
        const holder = new THREE.Group();
        holder.position.copy(toThree(b.center));
        if (b.type === "obb" && b.quat_wxyz) {
          const [w, x, y, z] = b.quat_wxyz;
          holder.quaternion.set(x, z, -y, w).normalize();
        }
        holder.add(new THREE.LineSegments(edgeGeo, edgeMat));
        group.add(holder);
        localDisposables.push(boxGeo, edgeGeo, edgeMat);
      }
    }

    return () => {
      group.clear();
      hitboxMatRef.current = null;
      for (const d of localDisposables) d.dispose();
    };
  }, [showHitboxes, tsdfSurfaceMesh, collisionWorld, splatUrl, sceneBounds]);

  // Dynamic marker effects (never destroy WebGL context)
  useEffect(() => {
    const group = groupsRef.current.gates;
    if (!group) return;
    group.clear();
    if (!courseGates || courseGates.length === 0) return;
    const extent = sceneExtentRef.current;
    const gateGeo = new THREE.TorusGeometry(Math.max(0.35, extent * 0.014), Math.max(0.05, extent * 0.0025), 8, 20);
    const gateMat = new THREE.MeshBasicMaterial({ color: 0x5eead4 });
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
  }, [courseGates, splatUrl, sceneBounds]);

  useEffect(() => {
    const group = groupsRef.current.notes;
    if (!group) return;
    group.clear();
    if (!notes || notes.length === 0) return;
    const extent = sceneExtentRef.current;
    const nGeo = new THREE.SphereGeometry(Math.max(0.14, extent * 0.006), 10, 10);
    const nMat = new THREE.MeshBasicMaterial({ color: 0xf4f7f6 });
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
  }, [notes, splatUrl, sceneBounds]);

  useEffect(() => {
    const group = groupsRef.current.crashes;
    if (!group) return;
    group.clear();
    if (crashEvents.length === 0) return;
    const extent = sceneExtentRef.current;
    const cGeo = new THREE.OctahedronGeometry(Math.max(0.16, extent * 0.0075));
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
  }, [crashEvents, splatUrl, sceneBounds]);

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

  const applyPreset = (p: DioramaPresetId) => {
    const targetAxis = axis === "box" ? "z" : axis;
    const nextFrac = presetSliceFrac01(p, targetAxis, dioramaMeta, dioramaBounds);
    setAxis(targetAxis);
    setSliceFracs((prev) => ({ ...prev, [targetAxis]: nextFrac }));
  };

  const setBoxBound = (k: "x" | "y" | "z", end: 0 | 1, val: number) => {
    setBoxRanges((prev) => {
      const pair: [number, number] = [...prev[k]] as [number, number];
      pair[end] = end === 0 ? Math.min(val, pair[1] - 0.05) : Math.max(val, pair[0] + 0.05);
      return { ...prev, [k]: pair };
    });
  };

  return (
    <div className="fixed inset-0 z-0 h-full w-full bg-[#141918]" aria-label="3D Hologram Overview">
      <div ref={hostRef} className="h-full w-full cursor-grab active:cursor-grabbing" />

      {/* Top status / fallback banners */}
      <div className="pointer-events-none fixed left-1/2 top-16 z-30 flex -translate-x-1/2 flex-col items-center gap-2">
        {bannerText && (
          <div className="pointer-events-auto flex items-center gap-3 rounded-full border border-amber-400/40 bg-[#1b2220]/90 px-4 py-1.5 text-xs text-amber-200 shadow-lg backdrop-blur-md">
            <span>{bannerText}</span>
            {onRetryLive && (
              <button
                type="button"
                onClick={onRetryLive}
                className="rounded-full bg-[#f2c230] px-3 py-1 text-[11px] font-semibold text-[#14120c] hover:brightness-105"
              >
                Retry Live CUDA
              </button>
            )}
          </div>
        )}
        {loadProgress !== null && !webglError && (
          <div className="flex items-center gap-2.5 rounded-full border border-[#5eead4]/35 bg-[#1b2220]/90 px-3.5 py-1 font-mono text-[10px] text-[#d8e8e4] shadow-lg backdrop-blur-md">
            <span className="h-2 w-2 animate-pulse rounded-full bg-[#5eead4]" />
            <span>
              Loading 3DGS diorama…{loadProgress > 0 ? ` ${Math.round(loadProgress * 100)}%` : ""}
            </span>
          </div>
        )}
        {(webglError || splatError) && (
          <div className="rounded-full border border-rose-400/40 bg-[#1f2523]/95 px-3.5 py-1 text-[11px] text-rose-200 shadow-lg">
            {webglError ?? `3DGS fallback active: ${splatError}`}
          </div>
        )}
      </div>

      {/* Bottom Diorama Control Dock (PlaybackDock is hidden while overview is open) */}
      <div className="pointer-events-auto fixed bottom-5 left-1/2 z-30 flex -translate-x-1/2 flex-col gap-2 rounded-2xl border border-[#5eead4]/25 bg-[#1b2220]/92 px-4 py-2.5 font-mono text-[10px] text-[#f4f7f6] shadow-2xl backdrop-blur-md">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Axis selector */}
          <div className="flex items-center rounded-lg border border-white/10 bg-[#141918]/90 p-0.5" role="group" aria-label="Slice axis">
            {AXIS_TABS.map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setAxis(id)}
                aria-pressed={axis === id}
                className={`rounded px-2 py-0.5 text-[10px] font-bold transition ${
                  axis === id
                    ? "bg-[#3b6973] text-[#f4f7f6]"
                    : "text-[#a8beb6] hover:text-[#f4f7f6]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {axis !== "box" ? (
            <>
              <div className="flex items-center gap-2">
                <input
                  type="range"
                  aria-label="Slice position"
                  min={0}
                  max={1}
                  step={0.01}
                  value={activeFrac}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setSliceFracs((prev) => ({ ...prev, [activePlaneAxis]: v }));
                  }}
                  className="w-40 accent-[#5eead4]"
                />
                <span className="w-9 text-right text-[#d8e8e4]">{Math.round(activeFrac * 100)}%</span>
                <span className="w-11 text-right text-[#a8beb6]">{activePlaneTransform.label}</span>
              </div>

              <button
                type="button"
                onClick={() => setFlip((v) => !v)}
                aria-pressed={flip}
                title="Flip kept side of slice"
                className={`flex items-center gap-1 rounded border px-1.5 py-0.5 transition ${
                  flip
                    ? "border-[#5eead4]/60 bg-[#3b6973]/60 text-[#f4f7f6]"
                    : "border-white/10 bg-white/5 text-[#a8beb6] hover:text-white"
                }`}
              >
                <FlipVertical2 className="h-3 w-3" />
                Flip
              </button>

              <div className="flex items-center gap-1">
                {(
                  [
                    ["dollhouse", "Dollhouse"],
                    ["half", "50%"],
                    ["wall_15", "1.5m"],
                    ["full", "Full"],
                  ] as Array<[DioramaPresetId, string]>
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => applyPreset(id)}
                    className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 text-[#d8e8e4] hover:bg-white/15"
                  >
                    {label}
                  </button>
                ))}
              </div>
            </>
          ) : (
            <div className="flex flex-wrap items-center gap-3">
              {(["x", "y", "z"] as const).map((k) => (
                <div key={k} className="flex items-center gap-1">
                  <span className="w-3 font-bold uppercase text-[#5eead4]">{k}</span>
                  <input
                    type="range"
                    aria-label={`Box ${k} min`}
                    min={0}
                    max={0.95}
                    step={0.02}
                    value={boxRanges[k][0]}
                    onChange={(e) => setBoxBound(k, 0, Number(e.target.value))}
                    className="w-16 accent-[#5eead4]"
                  />
                  <input
                    type="range"
                    aria-label={`Box ${k} max`}
                    min={0.05}
                    max={1}
                    step={0.02}
                    value={boxRanges[k][1]}
                    onChange={(e) => setBoxBound(k, 1, Number(e.target.value))}
                    className="w-16 accent-[#5eead4]"
                  />
                </div>
              ))}
              <button
                type="button"
                onClick={() => setBoxRanges(FULL_BOX_RANGES)}
                className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 text-[#d8e8e4] hover:bg-white/15"
              >
                Reset
              </button>
            </div>
          )}

          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Close hologram overview"
              className="rounded border border-white/10 bg-white/5 p-1 text-[#a8beb6] hover:bg-white/15 hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1">
            {(
              [
                ["Sky Crop", skyCrop, () => setSkyCrop((v) => !v)],
                ["Hitboxes", showHitboxes, () => setShowHitboxes((v) => !v)],
                ["Path", showPath, () => setShowPath((v) => !v)],
                ["Crashes", showCrashes, () => setShowCrashes((v) => !v)],
                ["Base", showBase, () => setShowBase((v) => !v)],
                ...(floorPlanUrl && floorPlanMeta
                  ? ([["Plan", showPlan, () => setShowPlan((v) => !v)]] as Array<[string, boolean, () => void]>)
                  : []),
                ...(!splatUrl && hologramPointsBuffer
                  ? ([["Points", showPoints, () => setShowPoints((v) => !v)]] as Array<[string, boolean, () => void]>)
                  : []),
              ] as Array<[string, boolean, () => void]>
            ).map(([label, active, onClick]) => (
              <button
                key={label}
                type="button"
                onClick={onClick}
                aria-pressed={active}
                className={`rounded border px-2 py-0.5 transition ${
                  active
                    ? "border-[#5eead4]/55 bg-[#3b6973]/55 text-[#f4f7f6]"
                    : "border-white/10 bg-white/5 text-[#a8beb6] hover:text-white"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1">
            {(
              [
                ["iso", "Iso"],
                ["top", "Top"],
                ["side", "Side"],
                ["drone", "Drone"],
              ] as Array<["iso" | "top" | "side" | "drone", string]>
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => cameraPresetRef.current?.(id)}
                className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 text-[#d8e8e4] hover:bg-white/15"
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
