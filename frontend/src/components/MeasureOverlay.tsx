import {
  clipSegmentToNearPlane,
  pinholeIntrinsics,
  projectCameraPoint,
  vecNorm,
  vecSub,
  worldToCamera,
  type Mat4,
  type Vec3,
} from "../viewer/cameraMath";

export interface MeasurePoint {
  pos: Vec3;
  spreadM: number;
}

export interface MeasureOverlayProps {
  points: MeasurePoint[]; // none, one, or the two ends of the measured line
  viewmat: Mat4 | null;
  width: number; // size of the rendered image, which is stretched over the window
  height: number;
  fovDeg: number;
}

export function formatLength(m: number): string {
  return m < 1 ? `${(m * 100).toFixed(0)} cm` : `${m.toFixed(2)} m`;
}

/** Total length, and how much of it is along the floor and how much is height. */
export function measure(a: Vec3, b: Vec3) {
  const d = vecSub(b, a);
  return { total: vecNorm(d), across: Math.hypot(d[0], d[1]), height: Math.abs(d[2]) };
}

export function MeasureOverlay({ points, viewmat, width, height, fovDeg }: MeasureOverlayProps) {
  const intr = pinholeIntrinsics(width, height, fovDeg);
  const at = (cam: Vec3) => {
    const p = projectCameraPoint(cam, intr, 0.05);
    return p.visible ? { x: `${(100 * p.x) / width}%`, y: `${(100 * p.y) / height}%` } : null;
  };
  const cams = viewmat ? points.map((p) => worldToCamera(p.pos, viewmat)) : [];
  const segment = cams.length === 2 ? clipSegmentToNearPlane(cams[0], cams[1]) : null;
  const ends = segment?.map(at);
  const size = points.length === 2 ? measure(points[0].pos, points[1].pos) : null;
  const unsure = points.some((p) => p.spreadM > 0.15);

  return (
    <>
      <svg className="pointer-events-none fixed inset-0 z-10 h-full w-full" aria-hidden="true">
        {ends?.[0] && ends[1] && (
          <line x1={ends[0].x} y1={ends[0].y} x2={ends[1].x} y2={ends[1].y} stroke="#f2c230" strokeWidth={2.5} />
        )}
        {cams.map((cam, i) => {
          const p = at(cam);
          return p && <circle key={i} cx={p.x} cy={p.y} r={5} fill="#f2c230" stroke="#0e1014" strokeWidth={2} />;
        })}
      </svg>
      <div
        role="status"
        className="glass-pill pointer-events-none fixed left-1/2 top-20 z-30 -translate-x-1/2 rounded-xl px-4 py-2 text-center text-xs text-[#f1efe9]"
      >
        {size ? (
          <>
            <p className="mono-num text-lg font-semibold text-[#f2c230]">{formatLength(size.total)}</p>
            <p className="mono-num text-[#cbd5e1]">
              across {formatLength(size.across)} · height {formatLength(size.height)}
            </p>
          </>
        ) : (
          <p>{points.length === 0 ? "Click the first point" : "Click the second point"}</p>
        )}
        {unsure && <p className="mt-1 text-amber-300">A point is on an edge or a blurred part. Click slightly inside the surface.</p>}
      </div>
    </>
  );
}
