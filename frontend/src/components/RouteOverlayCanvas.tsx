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
import type { GhostPose } from "../viewer/raceManager";
import type { RacingSplinePoint } from "../viewer/racingLine";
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
  selectedGateIdx?: number;
  racingSpline?: RacingSplinePoint[];
  ghostPose?: GhostPose | null;
  placementReticle?: { pos: Vec3; normal: Vec3; radiusM: number } | null;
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
  selectedGateIdx = -1,
  racingSpline,
  ghostPose,
  placementReticle,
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
    const hasSpline = Boolean(racingSpline && racingSpline.length >= 2);
    if (!visible && !hasBoxes && !hasGates && !hasSpline && !ghostPose && !placementReticle) return;

    const intr = pinholeIntrinsics(width, height, fovDeg);

    // M3.9 Forza-Style Dynamic Curvature Racing Line + Chevrons
    if (hasSpline && racingSpline) {
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineWidth = 4;
      for (let i = 0; i < racingSpline.length - 1; i++) {
        const a = racingSpline[i];
        const b = racingSpline[i + 1];
        const c0 = worldToCamera([a.pos[0], a.pos[1], a.pos[2] - 0.35], viewmat);
        const c1 = worldToCamera([b.pos[0], b.pos[1], b.pos[2] - 0.35], viewmat);
        const seg = clipSegmentToNearPlane(c0, c1, 0.15);
        if (!seg) continue;
        const pa = projectCameraPoint(seg[0], intr, 0.15);
        const pb = projectCameraPoint(seg[1], intr, 0.15);
        if (!pa.visible || !pb.visible) continue;
        ctx.strokeStyle = a.color;
        ctx.shadowColor = a.color;
        ctx.shadowBlur = 6;
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
      }
      ctx.restore();
    }

    // M3.8 Builder Placement Reticle
    if (placementReticle) {
      const n = vecNormalize(placementReticle.normal, [0, 1, 0]);
      const refUp: Vec3 = Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
      const u = vecNormalize(vecCross(n, refUp), [1, 0, 0]);
      const v = vecNormalize(vecCross(n, u), [0, 0, 1]);
      ctx.save();
      ctx.strokeStyle = "rgba(250, 204, 21, 0.65)";
      ctx.setLineDash([5, 5]);
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let s = 0; s < 16; s++) {
        const a0 = (s / 16) * Math.PI * 2;
        const a1 = ((s + 1) / 16) * Math.PI * 2;
        const p0: Vec3 = [
          placementReticle.pos[0] + u[0] * Math.cos(a0) * placementReticle.radiusM + v[0] * Math.sin(a0) * placementReticle.radiusM,
          placementReticle.pos[1] + u[1] * Math.cos(a0) * placementReticle.radiusM + v[1] * Math.sin(a0) * placementReticle.radiusM,
          placementReticle.pos[2] + u[2] * Math.cos(a0) * placementReticle.radiusM + v[2] * Math.sin(a0) * placementReticle.radiusM,
        ];
        const p1: Vec3 = [
          placementReticle.pos[0] + u[0] * Math.cos(a1) * placementReticle.radiusM + v[0] * Math.sin(a1) * placementReticle.radiusM,
          placementReticle.pos[1] + u[1] * Math.cos(a1) * placementReticle.radiusM + v[1] * Math.sin(a1) * placementReticle.radiusM,
          placementReticle.pos[2] + u[2] * Math.cos(a1) * placementReticle.radiusM + v[2] * Math.sin(a1) * placementReticle.radiusM,
        ];
        const seg = clipSegmentToNearPlane(worldToCamera(p0, viewmat), worldToCamera(p1, viewmat), 0.15);
        if (!seg) continue;
        const pa = projectCameraPoint(seg[0], intr, 0.15);
        const pb = projectCameraPoint(seg[1], intr, 0.15);
        if (!pa.visible || !pb.visible) continue;
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
      }
      ctx.stroke();
      ctx.restore();
    }

    // M3.4 / M3.8 Virtual Course GTA-Style Yellow Rings & Off-screen Active Gate Pointer
    if (hasGates && courseGates) {
      const RING_SEGS = 18;
      for (let gIdx = 0; gIdx < courseGates.length; gIdx++) {
        const g = courseGates[gIdx];
        const isPassed = gIdx < activeGateIdx;
        const isActive = gIdx === activeGateIdx;
        const isSelected = gIdx === selectedGateIdx;
        const baseColor = g.color ?? "#facc15";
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
        ctx.strokeStyle = isSelected
          ? "#38bdf8"
          : isActive
            ? baseColor
            : isPassed
              ? "rgba(52, 211, 153, 0.35)"
              : baseColor;
        ctx.globalAlpha = isSelected || isActive ? 1.0 : isPassed ? 0.45 : 0.72;
        ctx.lineWidth = isSelected || isActive ? 4.5 : 2.5;
        if (isActive || isSelected) {
          ctx.shadowColor = isSelected ? "rgba(56, 189, 248, 0.8)" : "rgba(250, 204, 21, 0.8)";
          ctx.shadowBlur = 14;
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
          if (isActive || isSelected || g.label === "FINISH" || g.label === "START") {
            drawBadge(ctx, centerProj.x, centerProj.y, g.label, isSelected ? "#38bdf8" : baseColor);
          }
        } else if (isActive) {
          const dirX = centerCam[0];
          const dirY = centerCam[1];
          const ang = Math.atan2(dirY, dirX);
          const margin = 44;
          const ex = width * 0.5 + Math.cos(ang) * (width * 0.5 - margin);
          const ey = height * 0.5 + Math.sin(ang) * (height * 0.5 - margin);
          const clampedX = Math.max(margin, Math.min(width - margin, ex));
          const clampedY = Math.max(margin, Math.min(height - margin, ey));
          drawBadge(ctx, clampedX, clampedY, `${g.label} (${vecNorm(centerCam).toFixed(0)}m)`, baseColor);
        }
      }
    }

    // M3.9 Virtual Rival / Ghost Drone
    if (ghostPose) {
      if (ghostPose.trail.length >= 2) {
        ctx.save();
        ctx.strokeStyle = "rgba(232, 121, 249, 0.65)";
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        for (let i = 0; i < ghostPose.trail.length - 1; i++) {
          const seg = clipSegmentToNearPlane(
            worldToCamera(ghostPose.trail[i], viewmat),
            worldToCamera(ghostPose.trail[i + 1], viewmat),
            0.15
          );
          if (!seg) continue;
          const pa = projectCameraPoint(seg[0], intr, 0.15);
          const pb = projectCameraPoint(seg[1], intr, 0.15);
          if (!pa.visible || !pb.visible) continue;
          ctx.moveTo(pa.x, pa.y);
          ctx.lineTo(pb.x, pb.y);
        }
        ctx.stroke();
        ctx.restore();
      }
      const gProj = projectCameraPoint(worldToCamera(ghostPose.pos, viewmat), intr, 0.2);
      if (gProj.visible) {
        drawBadge(ctx, gProj.x, gProj.y, "RIVAL", "#e879f9");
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
  }, [
    visible,
    trajectory,
    viewmat,
    tS,
    fovDeg,
    showDroneMarker,
    debugBoxes,
    courseGates,
    activeGateIdx,
    selectedGateIdx,
    racingSpline,
    ghostPose,
    placementReticle,
  ]);

  return (
    <canvas
      ref={canvasRef}
      className="pointer-events-none fixed inset-0 z-10 h-full w-full"
      aria-hidden="true"
    />
  );
}
