import { useEffect, useRef } from "react";
import type { CourseGate } from "../api/types";
import {
  clipSegmentToNearPlane,
  pinholeIntrinsics,
  projectCameraPoint,
  quatRotateVec,
  vecCross,
  vecNorm,
  vecNormalize,
  worldToCamera,
  type Mat4,
  type Vec3,
} from "../viewer/cameraMath";
import type { DebugWireBox } from "../viewer/collisionWorld";
import type { TrajectoryController } from "../viewer/trajectory";

export interface RouteOverlayCanvasProps {
  visible: boolean;
  trajectory: TrajectoryController | null;
  viewmat: Mat4 | null;
  tS: number;
  fovDeg: number;
  showDroneMarker?: boolean;
  debugBoxes?: DebugWireBox[];
  courseGates?: CourseGate[];
  activeGateIdx?: number;
}

function drawBadge(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  label: string,
  color: string
): void {
  ctx.save();
  ctx.font = '600 10px "JetBrains Mono", monospace';
  const padX = 7;
  const w = ctx.measureText(label).width + padX * 2;
  const h = 18;
  const rx = x - w / 2;
  const ry = y - h - 10;

  ctx.fillStyle = "rgba(14, 16, 20, 0.88)";
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.roundRect(rx, ry, w, h, 9);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(label, x, ry + h / 2 + 0.5);

  ctx.beginPath();
  ctx.arc(x, y, 4.5, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#0e1014";
  ctx.stroke();
  ctx.restore();
}

export function RouteOverlayCanvas({
  visible,
  trajectory,
  viewmat,
  tS,
  fovDeg,
  showDroneMarker = true,
  debugBoxes,
  courseGates,
  activeGateIdx = 0,
}: RouteOverlayCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = canvas.clientWidth || window.innerWidth;
    const height = canvas.clientHeight || window.innerHeight;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    if (!trajectory || !viewmat) return;
    const hasBoxes = Boolean(debugBoxes && debugBoxes.length > 0);
    const hasGates = Boolean(courseGates && courseGates.length > 0);
    if (!visible && !hasBoxes && !hasGates) return;

    const intr = pinholeIntrinsics(width, height, fovDeg);

    // M3.4 Virtual Course 3D Checkpoint Rings & Off-screen Active Gate Pointer
    if (hasGates && courseGates) {
      const RING_SEGS = 16;
      for (let gIdx = 0; gIdx < courseGates.length; gIdx++) {
        const g = courseGates[gIdx];
        const isPassed = gIdx < activeGateIdx;
        const isActive = gIdx === activeGateIdx;
        const n = vecNormalize(g.normal, [0, 1, 0]);
        const refUp: Vec3 = Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
        const u = vecNormalize(vecCross(n, refUp), [1, 0, 0]);
        const v = vecNormalize(vecCross(n, u), [0, 0, 1]);

        const ringCam: Vec3[] = [];
        for (let s = 0; s <= RING_SEGS; s++) {
          const ang = (s / RING_SEGS) * Math.PI * 2;
          const ca = Math.cos(ang) * g.radius_m;
          const sa = Math.sin(ang) * g.radius_m;
          const wp: Vec3 = [
            g.pos[0] + u[0] * ca + v[0] * sa,
            g.pos[1] + u[1] * ca + v[1] * sa,
            g.pos[2] + u[2] * ca + v[2] * sa,
          ];
          ringCam.push(worldToCamera(wp, viewmat));
        }

        ctx.save();
        ctx.strokeStyle = isActive
          ? "#22d3ee"
          : isPassed
            ? "rgba(52, 211, 153, 0.35)"
            : "rgba(255, 255, 255, 0.25)";
        ctx.lineWidth = isActive ? 3.5 : 1.5;
        if (isActive) {
          ctx.shadowColor = "rgba(34, 211, 238, 0.7)";
          ctx.shadowBlur = 12;
        }
        ctx.beginPath();
        for (let s = 0; s < RING_SEGS; s++) {
          const seg = clipSegmentToNearPlane(ringCam[s], ringCam[s + 1], 0.15);
          if (!seg) continue;
          const pa = projectCameraPoint(seg[0], intr, 0.15);
          const pb = projectCameraPoint(seg[1], intr, 0.15);
          if (!pa.visible || !pb.visible) continue;
          ctx.moveTo(pa.x, pa.y);
          ctx.lineTo(pb.x, pb.y);
        }
        ctx.stroke();
        ctx.restore();

        const centerCam = worldToCamera(g.pos, viewmat);
        const centerProj = projectCameraPoint(centerCam, intr, 0.2);
        if (
          centerProj.visible &&
          centerProj.x >= 0 &&
          centerProj.x <= width &&
          centerProj.y >= 0 &&
          centerProj.y <= height
        ) {
          if (isActive || g.label === "FINISH") {
            drawBadge(ctx, centerProj.x, centerProj.y, g.label, isActive ? "#22d3ee" : "#fb7185");
          }
        } else if (isActive) {
          // Off-screen edge chevron pointing toward active gate
          const dirX = centerCam[0];
          const dirY = centerCam[1];
          const ang = Math.atan2(dirY, dirX);
          const margin = 44;
          const ex = width * 0.5 + Math.cos(ang) * (width * 0.5 - margin);
          const ey = height * 0.5 + Math.sin(ang) * (height * 0.5 - margin);
          const clampedX = Math.max(margin, Math.min(width - margin, ex));
          const clampedY = Math.max(margin, Math.min(height - margin, ey));
          drawBadge(ctx, clampedX, clampedY, `${g.label} (${vecNorm(centerCam).toFixed(0)}m)`, "#22d3ee");
        }
      }
    }

    // M3.3 Debug Hitbox / Voxel Wireframe Overlay
    if (hasBoxes && debugBoxes) {
      const BOX_EDGES: Array<[number, number]> = [
        [0, 1], [1, 3], [3, 2], [2, 0],
        [4, 5], [5, 7], [7, 6], [6, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
      ];
      ctx.save();
      ctx.lineWidth = 1;
      for (const box of debugBoxes) {
        const hx = box.size[0] * 0.5;
        const hy = box.size[1] * 0.5;
        const hz = box.size[2] * 0.5;
        const corners: Vec3[] = [];
        for (const sx of [-hx, hx]) {
          for (const sy of [-hy, hy]) {
            for (const sz of [-hz, hz]) {
              const local: Vec3 = [sx, sy, sz];
              const rot = box.quatWxyz ? quatRotateVec(box.quatWxyz, local) : local;
              corners.push([box.center[0] + rot[0], box.center[1] + rot[1], box.center[2] + rot[2]]);
            }
          }
        }
        const camCorners = corners.map((c) => worldToCamera(c, viewmat));
        ctx.strokeStyle =
          box.kind === "nofly"
            ? "rgba(244, 63, 94, 0.75)"
            : box.kind === "building"
              ? "rgba(251, 146, 60, 0.75)"
              : box.kind === "obstacle"
                ? "rgba(250, 204, 21, 0.75)"
                : "rgba(34, 211, 238, 0.35)";
        ctx.beginPath();
        for (const [aIdx, bIdx] of BOX_EDGES) {
          const seg = clipSegmentToNearPlane(camCorners[aIdx], camCorners[bIdx], 0.15);
          if (!seg) continue;
          const pa = projectCameraPoint(seg[0], intr, 0.15);
          const pb = projectCameraPoint(seg[1], intr, 0.15);
          if (!pa.visible || !pb.visible) continue;
          ctx.moveTo(pa.x, pa.y);
          ctx.lineTo(pb.x, pb.y);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    if (!visible) return;

    const pts = trajectory.getRoutePoints();
    if (pts.length < 2) return;

    const camPts = pts.map((p) => worldToCamera(p, viewmat));

    // Remaining full path (subtle dashed light line)
    ctx.save();
    ctx.strokeStyle = "rgba(241, 239, 233, 0.35)";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 6]);
    ctx.lineCap = "round";
    ctx.beginPath();
    for (let i = 0; i < camPts.length - 1; i++) {
      const seg = clipSegmentToNearPlane(camPts[i], camPts[i + 1], 0.15);
      if (!seg) continue;
      const a = projectCameraPoint(seg[0], intr, 0.15);
      const b = projectCameraPoint(seg[1], intr, 0.15);
      if (!a.visible || !b.visible) continue;
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
    }
    ctx.stroke();
    ctx.restore();

    // Traveled path up to current tS (glowing safety-yellow solid route)
    const times = trajectory.times;
    ctx.save();
    ctx.strokeStyle = "#f2c230";
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.shadowColor = "rgba(242, 194, 48, 0.65)";
    ctx.shadowBlur = 10;
    ctx.beginPath();
    for (let i = 0; i < camPts.length - 1; i++) {
      if (times[i] >= tS) break;
      let p1Cam = camPts[i + 1];
      if (times[i + 1] > tS) {
        p1Cam = worldToCamera(trajectory.interpPosQuat(tS).pos, viewmat);
      }
      const seg = clipSegmentToNearPlane(camPts[i], p1Cam, 0.15);
      if (!seg) continue;
      const a = projectCameraPoint(seg[0], intr, 0.15);
      const b = projectCameraPoint(seg[1], intr, 0.15);
      if (!a.visible || !b.visible) continue;
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
    }
    ctx.stroke();
    ctx.restore();

    // START & END markers
    const startProj = projectCameraPoint(camPts[0], intr, 0.2);
    if (
      startProj.visible &&
      startProj.x >= -40 &&
      startProj.x <= width + 40 &&
      startProj.y >= -40 &&
      startProj.y <= height + 40
    ) {
      drawBadge(ctx, startProj.x, startProj.y, "START", "#34d399");
    }

    const endProj = projectCameraPoint(camPts[camPts.length - 1], intr, 0.2);
    if (
      endProj.visible &&
      endProj.x >= -40 &&
      endProj.x <= width + 40 &&
      endProj.y >= -40 &&
      endProj.y <= height + 40
    ) {
      drawBadge(ctx, endProj.x, endProj.y, "END", "#fb7185");
    }

    // Live drone marker + forward arrow
    if (showDroneMarker) {
      const { pos } = trajectory.interpPosQuat(tS);
      const fwd = trajectory.tangentAt(tS);
      const tip: [number, number, number] = [
        pos[0] + fwd[0] * 1.1,
        pos[1] + fwd[1] * 1.1,
        pos[2] + fwd[2] * 1.1,
      ];
      const dCam = worldToCamera(pos, viewmat);
      const tCam = worldToCamera(tip, viewmat);
      const dProj = projectCameraPoint(dCam, intr, 0.2);
      if (dProj.visible) {
        const seg = clipSegmentToNearPlane(dCam, tCam, 0.2);
        if (seg) {
          const tipProj = projectCameraPoint(seg[1], intr, 0.2);
          if (tipProj.visible) {
            ctx.save();
            ctx.strokeStyle = "#f2c230";
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            ctx.moveTo(dProj.x, dProj.y);
            ctx.lineTo(tipProj.x, tipProj.y);
            ctx.stroke();
            ctx.restore();
          }
        }
        ctx.save();
        ctx.beginPath();
        ctx.arc(dProj.x, dProj.y, 10, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(242, 194, 48, 0.22)";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(dProj.x, dProj.y, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = "#f2c230";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#0e1014";
        ctx.stroke();
        ctx.restore();
      }
    }
  }, [visible, trajectory, viewmat, tS, fovDeg, showDroneMarker, debugBoxes, courseGates, activeGateIdx]);

  return (
    <canvas
      ref={canvasRef}
      className="pointer-events-none fixed inset-0 z-10 h-full w-full"
      aria-hidden="true"
    />
  );
}
