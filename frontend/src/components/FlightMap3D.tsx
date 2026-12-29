import { useEffect, useRef } from "react";
import * as THREE from "three";
import type { CourseGate } from "../api/types";
import type { TrajectoryController } from "../viewer/trajectory";

export interface FlightMap3DProps {
  trajectory: TrajectoryController;
  tS: number;
  simPos?: [number, number, number] | null;
  courseGates?: CourseGate[];
  bannerText?: string | null;
  onRetryLive?: () => void;
}

/**
 * Zero-GPU-backend Three.js WebGL2 interactive 3D flight trajectory orbit map.
 * Used both as toggleable 3D overview (`M`) and automatic `409 Conflict` fallback.
 */
export function FlightMap3D({
  trajectory,
  tS,
  simPos,
  courseGates,
  bannerText,
  onRetryLive,
}: FlightMap3DProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const droneMeshRef = useRef<THREE.Mesh | null>(null);
  const trajectoryRef = useRef(trajectory);
  trajectoryRef.current = trajectory;

  useEffect(() => {
    const container = hostRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#0e1014");
    scene.fog = new THREE.FogExp2("#0e1014", 0.008);

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    const camera = new THREE.PerspectiveCamera(55, width / Math.max(height, 1), 0.1, 1000);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    // ENU (x East, y North, z Up) -> Three.js Y-up (x, z, -y)
    const toThree = (p: [number, number, number]): THREE.Vector3 =>
      new THREE.Vector3(p[0], p[2], -p[1]);

    const pts = trajectory.getRoutePoints().map(toThree);
    const center = toThree(trajectory.center);
    const extent = Math.max(trajectory.extent, 10);

    const grid = new THREE.GridHelper(Math.ceil(extent * 2.5), 24, 0x333a45, 0x1d2129);
    grid.position.set(center.x, Math.min(...pts.map((p) => p.y)) - 0.5, center.z);
    scene.add(grid);

    const curve = new THREE.CatmullRomCurve3(pts);
    const tubeGeo = new THREE.TubeGeometry(curve, Math.max(pts.length * 2, 64), Math.max(0.08, extent * 0.004), 8, false);
    const tubeMat = new THREE.MeshBasicMaterial({ color: 0xf2c230 });
    const tube = new THREE.Mesh(tubeGeo, tubeMat);
    scene.add(tube);

    const startGeo = new THREE.SphereGeometry(Math.max(0.28, extent * 0.012), 16, 16);
    const startMat = new THREE.MeshBasicMaterial({ color: 0x34d399 });
    const startMesh = new THREE.Mesh(startGeo, startMat);
    startMesh.position.copy(pts[0]);
    scene.add(startMesh);

    const endMat = new THREE.MeshBasicMaterial({ color: 0xfb7185 });
    const endMesh = new THREE.Mesh(startGeo, endMat);
    endMesh.position.copy(pts[pts.length - 1]);
    scene.add(endMesh);

    if (courseGates && courseGates.length > 0) {
      const gateGeo = new THREE.TorusGeometry(Math.max(0.4, extent * 0.018), Math.max(0.06, extent * 0.003), 8, 20);
      const gateMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
      for (const g of courseGates) {
        const gm = new THREE.Mesh(gateGeo, gateMat);
        gm.position.copy(toThree(g.pos));
        scene.add(gm);
      }
    }

    const droneGeo = new THREE.ConeGeometry(Math.max(0.32, extent * 0.014), Math.max(0.85, extent * 0.032), 12);
    droneGeo.rotateX(Math.PI / 2);
    const droneMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    const droneMesh = new THREE.Mesh(droneGeo, droneMat);
    droneMesh.position.copy(pts[0]);
    scene.add(droneMesh);
    droneMeshRef.current = droneMesh;

    // Spherical orbit camera state
    let theta = Math.PI * 0.25;
    let phi = Math.PI * 0.32;
    let radius = extent * 1.1;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    const updateCamera = () => {
      const sinPhi = Math.sin(phi);
      camera.position.set(
        center.x + radius * sinPhi * Math.cos(theta),
        center.y + radius * Math.cos(phi),
        center.z + radius * sinPhi * Math.sin(theta)
      );
      camera.lookAt(center);
    };
    updateCamera();

    const onDown = (ev: PointerEvent) => {
      dragging = true;
      lastX = ev.clientX;
      lastY = ev.clientY;
    };
    const onMove = (ev: PointerEvent) => {
      if (!dragging) return;
      const dx = ev.clientX - lastX;
      const dy = ev.clientY - lastY;
      lastX = ev.clientX;
      lastY = ev.clientY;
      theta += dx * 0.007;
      phi = Math.min(Math.PI * 0.48, Math.max(0.12, phi - dy * 0.007));
      updateCamera();
    };
    const onUp = () => {
      dragging = false;
    };
    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      radius = Math.min(extent * 4, Math.max(3, radius * (ev.deltaY > 0 ? 1.1 : 0.9)));
      updateCamera();
    };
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
    window.addEventListener("resize", onResize);

    let rafId = 0;
    const renderLoop = () => {
      rafId = requestAnimationFrame(renderLoop);
      renderer.render(scene, camera);
    };
    renderLoop();

    return () => {
      cancelAnimationFrame(rafId);
      el.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      el.removeEventListener("wheel", onWheel);
      window.removeEventListener("resize", onResize);
      droneMeshRef.current = null;
      tubeGeo.dispose();
      tubeMat.dispose();
      startGeo.dispose();
      startMat.dispose();
      endMat.dispose();
      droneGeo.dispose();
      droneMat.dispose();
      renderer.dispose();
      if (el.parentNode === container) container.removeChild(el);
    };
  }, [trajectory]);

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

  return (
    <div className="fixed inset-0 z-0 h-full w-full">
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
              Retry Live CUDA
            </button>
          )}
        </div>
      )}
    </div>
  );
}
