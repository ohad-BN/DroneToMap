import { useEffect, useRef } from "react";
import {
  clipSegmentToNearPlane,
  pinholeIntrinsics,
  projectCameraPoint,
  worldToCamera,
  type Mat4,
} from "../viewer/cameraMath";
import type { TrajectoryController } from "../viewer/trajectory";

export interface RouteOverlayCanvasProps {
  visible: boolean;
  trajectory: TrajectoryController | null;
  viewmat: Mat4 | null;
  tS: number;
  fovDeg: number;
  showDroneMarker?: boolean;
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

    if (!visible || !trajectory || !viewmat) return;

    const pts = trajectory.getRoutePoints();
    if (pts.length < 2) return;

    const intr = pinholeIntrinsics(width, height, fovDeg);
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
  }, [visible, trajectory, viewmat, tS, fovDeg, showDroneMarker]);

  return (
    <canvas
      ref={canvasRef}
      className="pointer-events-none fixed inset-0 z-10 h-full w-full"
      aria-hidden="true"
    />
  );
}
