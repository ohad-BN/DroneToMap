/**
 * Engine-agnostic 3D Voxel + Explicit AABB/OBB CollisionWorld (M3.3).
 * Decodes zlib_packbits_xmajor_msb bitsets from Python, resolves swept sphere
 * collisions with wall-sliding, performs 6-direction proximity raycasts, and
 * samples nearby wireframe boxes for debug rendering.
 */

import type { CollisionMeta, EsdfMeta, HitboxItem } from "../api/types";
import {
  clamp,
  quatNormalize,
  quatRotateVec,
  sanitizeFinite,
  vecDot,
  vecNorm,
  vecScale,
  vecSub,
  type Quat4,
  type Vec3,
} from "./cameraMath";
import {
  mergeContactLists,
  type ContactInfo,
  type ContactResult,
  type SurfaceClass,
} from "./flightPhysics";

export interface DebugWireBox {
  center: Vec3;
  size: Vec3;
  quatWxyz?: Quat4;
  kind: "voxel" | "building" | "obstacle" | "nofly";
}

export interface SixDirProbes {
  front: number;
  back: number;
  left: number;
  right: number;
  up: number;
  down: number;
  minDist: number;
}

export async function inflateZlibBytes(compressed: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream !== "undefined") {
    const ds = new DecompressionStream("deflate");
    const writer = ds.writable.getWriter();
    void writer.write(new Uint8Array(compressed));
    void writer.close();
    const res = new Response(ds.readable);
    return new Uint8Array(await res.arrayBuffer());
  }
  throw new Error("DecompressionStream('deflate') is not available in this environment.");
}

export function unpackXMajorBits(packed: Uint8Array, dims: [number, number, number]): Uint8Array {
  const total = dims[0] * dims[1] * dims[2];
  const out = new Uint8Array(total);
  const byteLen = packed.length;
  for (let idx = 0; idx < total; idx++) {
    const bIdx = idx >> 3;
    if (bIdx >= byteLen) break;
    const bit = 7 - (idx & 7); // MSB bitorder="big" matching numpy.packbits
    out[idx] = (packed[bIdx] >> bit) & 1;
  }
  return out;
}

function classifyVoxelSurface(nz: number): SurfaceClass {
  if (nz > 0.7) return "floor";
  if (nz < -0.7) return "ceiling";
  return "wall";
}

function normalizeUnitNormal(nx: number, ny: number, nz: number): Vec3 {
  const n = Math.hypot(nx, ny, nz);
  if (!Number.isFinite(n) || n < 1e-8) return [0, 0, 1];
  return [nx / n, ny / n, nz / n];
}
function closestPointOnBox(
  p: Vec3,
  box: HitboxItem
): { closest: Vec3; dist: number; normal: Vec3 } {
  const c = box.center;
  const half: Vec3 = [box.size[0] * 0.5, box.size[1] * 0.5, box.size[2] * 0.5];

  if (box.type === "obb" && box.quat_wxyz) {
    const q = quatNormalize(box.quat_wxyz);
    const qInv: Quat4 = [q[0], -q[1], -q[2], -q[3]];
    const localP = quatRotateVec(qInv, vecSub(p, c));
    const clamped: Vec3 = [
      clamp(localP[0], -half[0], half[0]),
      clamp(localP[1], -half[1], half[1]),
      clamp(localP[2], -half[2], half[2]),
    ];
    const diff = vecSub(localP, clamped);
    const dist = vecNorm(diff);
    let localN: Vec3;
    if (dist > 1e-6) {
      localN = vecScale(diff, 1 / dist);
    } else {
      // Inside OBB: push out along nearest face
      const dx = half[0] - Math.abs(localP[0]);
      const dy = half[1] - Math.abs(localP[1]);
      const dz = half[2] - Math.abs(localP[2]);
      if (dx <= dy && dx <= dz) localN = [localP[0] >= 0 ? 1 : -1, 0, 0];
      else if (dy <= dz) localN = [0, localP[1] >= 0 ? 1 : -1, 0];
      else localN = [0, 0, localP[2] >= 0 ? 1 : -1];
    }
    const worldClosest = [
      c[0] + quatRotateVec(q, clamped)[0],
      c[1] + quatRotateVec(q, clamped)[1],
      c[2] + quatRotateVec(q, clamped)[2],
    ] as Vec3;
    return { closest: worldClosest, dist, normal: quatRotateVec(q, localN) };
  }

  // AABB
  const clamped: Vec3 = [
    clamp(p[0], c[0] - half[0], c[0] + half[0]),
    clamp(p[1], c[1] - half[1], c[1] + half[1]),
    clamp(p[2], c[2] - half[2], c[2] + half[2]),
  ];
  const diff = vecSub(p, clamped);
  const dist = vecNorm(diff);
  if (dist > 1e-6) {
    return { closest: clamped, dist, normal: vecScale(diff, 1 / dist) };
  }
  const dx = half[0] - Math.abs(p[0] - c[0]);
  const dy = half[1] - Math.abs(p[1] - c[1]);
  const dz = half[2] - Math.abs(p[2] - c[2]);
  let n: Vec3;
  if (dx <= dy && dx <= dz) n = [p[0] >= c[0] ? 1 : -1, 0, 0];
  else if (dy <= dz) n = [0, p[1] >= c[1] ? 1 : -1, 0];
  else n = [0, 0, p[2] >= c[2] ? 1 : -1];
  return { closest: clamped, dist: 0, normal: n };
}

export class CollisionWorld {
  public readonly origin: Vec3;
  public readonly voxelM: number;
  public readonly dims: [number, number, number];
  public readonly solidVoxelsCount: number;
  private readonly grid: Uint8Array;
  public readonly boxes: HitboxItem[];

  // Optional M4.7 smooth Euclidean Signed Distance Field (meters)
  private esdfData: Float32Array | null = null;
  private esdfOrigin: Vec3 = [0, 0, 0];
  private esdfVoxelM = 0.2;
  private esdfDims: [number, number, number] = [0, 0, 0];

  constructor(
    grid: Uint8Array,
    origin: Vec3,
    voxelM: number,
    dims: [number, number, number],
    boxes: HitboxItem[] = [],
    solidVoxelsCount?: number
  ) {
    this.grid = grid;
    this.origin = origin;
    this.voxelM = Math.max(0.05, sanitizeFinite(voxelM, 0.2));
    this.dims = dims;
    this.boxes = boxes;
    if (solidVoxelsCount !== undefined) {
      this.solidVoxelsCount = solidVoxelsCount;
    } else {
      let c = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i]) c++;
      this.solidVoxelsCount = c;
    }
  }

  public static async fromCompressed(
    compressed: Uint8Array,
    meta: CollisionMeta,
    boxes: HitboxItem[] = []
  ): Promise<CollisionWorld> {
    const packed = await inflateZlibBytes(compressed);
    const grid = unpackXMajorBits(packed, meta.dims);
    return new CollisionWorld(
      grid,
      meta.origin,
      meta.voxel_m,
      meta.dims,
      boxes,
      meta.stats?.solid_voxels
    );
  }

  public static fromBoxesOnly(boxes: HitboxItem[]): CollisionWorld {
    return new CollisionWorld(new Uint8Array(0), [0, 0, 0], 0.25, [0, 0, 0], boxes, 0);
  }

  public isVoxelSolid(i: number, j: number, k: number): boolean {
    const [nx, ny, nz] = this.dims;
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return false;
    return this.grid[(i * ny + j) * nz + k] === 1;
  }

  public getRawGrid(): Uint8Array {
    return this.grid;
  }

  public get hasEsdf(): boolean {
    return this.esdfData !== null && this.esdfData.length > 0;
  }

  public attachEsdfArray(
    data: Float32Array,
    origin: Vec3,
    voxelM: number,
    dims: [number, number, number]
  ): void {
    const expected = dims[0] * dims[1] * dims[2];
    if (expected <= 0 || data.length !== expected) {
      throw new Error(`ESDF size mismatch: got ${data.length}, expected ${expected}.`);
    }
    this.esdfData = data;
    this.esdfOrigin = [origin[0], origin[1], origin[2]];
    this.esdfVoxelM = Math.max(0.05, sanitizeFinite(voxelM, 0.2));
    this.esdfDims = [dims[0], dims[1], dims[2]];
  }

  public async attachEsdf(compressed: Uint8Array, meta: EsdfMeta): Promise<void> {
    const raw = await inflateZlibBytes(compressed);
    const total = meta.dims[0] * meta.dims[1] * meta.dims[2];
    if (raw.byteLength < total) {
      throw new Error(`ESDF inflate mismatch: got ${raw.byteLength} bytes, expected >= ${total}.`);
    }
    const q = new Int8Array(raw.buffer, raw.byteOffset, total);
    const out = new Float32Array(total);
    const scale = meta.scale;
    const offset = meta.offset;
    for (let i = 0; i < total; i++) {
      out[i] = q[i] * scale + offset;
    }
    this.attachEsdfArray(out, meta.origin, meta.voxel_m, meta.dims);
  }

  private sampleEsdfAtIndex(i: number, j: number, k: number): number {
    const [, ny, nz] = this.esdfDims;
    return this.esdfData![(i * ny + j) * nz + k];
  }

  /**
   * Trilinear ESDF signed distance in meters (+ free air, 0 surface, - inside solid).
   * Returns NaN when ESDF is not attached or point lies outside the ESDF volume.
   */
  public sampleEsdfDistance(p: Vec3): number {
    if (!this.esdfData) return Number.NaN;
    const [nx, ny, nz] = this.esdfDims;
    if (nx < 2 || ny < 2 || nz < 2) return Number.NaN;
    const gx = (p[0] - this.esdfOrigin[0]) / this.esdfVoxelM - 0.5;
    const gy = (p[1] - this.esdfOrigin[1]) / this.esdfVoxelM - 0.5;
    const gz = (p[2] - this.esdfOrigin[2]) / this.esdfVoxelM - 0.5;
    if (gx < 0 || gy < 0 || gz < 0 || gx > nx - 1 || gy > ny - 1 || gz > nz - 1) {
      return Number.NaN;
    }

    const i0 = Math.min(nx - 2, Math.max(0, Math.floor(gx)));
    const j0 = Math.min(ny - 2, Math.max(0, Math.floor(gy)));
    const k0 = Math.min(nz - 2, Math.max(0, Math.floor(gz)));
    const fx = gx - i0;
    const fy = gy - j0;
    const fz = gz - k0;

    const c000 = this.sampleEsdfAtIndex(i0, j0, k0);
    const c001 = this.sampleEsdfAtIndex(i0, j0, k0 + 1);
    const c010 = this.sampleEsdfAtIndex(i0, j0 + 1, k0);
    const c011 = this.sampleEsdfAtIndex(i0, j0 + 1, k0 + 1);
    const c100 = this.sampleEsdfAtIndex(i0 + 1, j0, k0);
    const c101 = this.sampleEsdfAtIndex(i0 + 1, j0, k0 + 1);
    const c110 = this.sampleEsdfAtIndex(i0 + 1, j0 + 1, k0);
    const c111 = this.sampleEsdfAtIndex(i0 + 1, j0 + 1, k0 + 1);

    const c00 = c000 + (c001 - c000) * fz;
    const c01 = c010 + (c011 - c010) * fz;
    const c10 = c100 + (c101 - c100) * fz;
    const c11 = c110 + (c111 - c110) * fz;
    const c0 = c00 + (c01 - c00) * fy;
    const c1 = c10 + (c11 - c10) * fy;
    return c0 + (c1 - c0) * fx;
  }

  /** Normalized central-difference ESDF gradient pointing away from solid surfaces. */
  public sampleEsdfGradient(p: Vec3): Vec3 | null {
    if (!this.esdfData) return null;
    const h = Math.max(0.05, this.esdfVoxelM * 0.5);
    const d0 = this.sampleEsdfDistance(p);
    if (!Number.isFinite(d0)) return null;

    const diffAxis = (dx: number, dy: number, dz: number): number => {
      const dp = this.sampleEsdfDistance([p[0] + dx, p[1] + dy, p[2] + dz]);
      const dm = this.sampleEsdfDistance([p[0] - dx, p[1] - dy, p[2] - dz]);
      if (Number.isFinite(dp) && Number.isFinite(dm)) return dp - dm;
      if (Number.isFinite(dp)) return (dp - d0) * 2;
      if (Number.isFinite(dm)) return (d0 - dm) * 2;
      return 0;
    };

    const gx = diffAxis(h, 0, 0);
    const gy = diffAxis(0, h, 0);
    const gz = diffAxis(0, 0, h);
    const n = Math.hypot(gx, gy, gz);
    if (!Number.isFinite(n) || n < 1e-6) return null;
    return [gx / n, gy / n, gz / n];
  }

  public isPointSolid(p: Vec3): boolean {
    if (this.esdfData) {
      const d = this.sampleEsdfDistance(p);
      if (Number.isFinite(d)) {
        if (d <= 0.0) return true;
        for (const box of this.boxes) {
          if (closestPointOnBox(p, box).dist <= 1e-6) return true;
        }
        return false;
      }
    }
    if (this.grid.length > 0) {
      const i = Math.floor((p[0] - this.origin[0]) / this.voxelM);
      const j = Math.floor((p[1] - this.origin[1]) / this.voxelM);
      const k = Math.floor((p[2] - this.origin[2]) / this.voxelM);
      if (this.isVoxelSolid(i, j, k)) return true;
    }
    for (const box of this.boxes) {
      if (closestPointOnBox(p, box).dist <= 1e-6) return true;
    }
    return false;
  }

  public resolveSphere(
    prevPos: Vec3,
    nextPos: Vec3,
    vel: Vec3,
    radiusM = 0.35
  ): ContactResult {
    const move = vecSub(nextPos, prevPos);
    const moveDist = vecNorm(move);
    const stepSize = this.voxelM * 0.45;
    const substeps = Math.max(1, Math.min(16, Math.ceil(moveDist / Math.max(stepSize, 0.05))));

    let curPos: Vec3 = [prevPos[0], prevPos[1], prevPos[2]];
    let curVel: Vec3 = [vel[0], vel[1], vel[2]];
    let anyHit = false;
    let contacts: ContactInfo[] = [];
    const stepDelta = vecScale(move, 1 / substeps);

    for (let s = 0; s < substeps; s++) {
      // Snapshot pre-slide velocity so simultaneous multi-voxel/box hits record true closing speed
      const inVel: Vec3 = [curVel[0], curVel[1], curVel[2]];
      const subContacts: ContactInfo[] = [];

      curPos = [
        curPos[0] + stepDelta[0],
        curPos[1] + stepDelta[1],
        curPos[2] + stepDelta[2],
      ];

      // 1. Smooth ESDF continuous distance & gradient-normal contact (M4.7), fallback to discrete voxels
      let esdfHandled = false;
      if (this.esdfData) {
        for (let iter = 0; iter < 3; iter++) {
          const d = this.sampleEsdfDistance(curPos);
          if (!Number.isFinite(d)) break;
          esdfHandled = true;
          if (d >= radiusM) break;
          const grad = this.sampleEsdfGradient(curPos) ?? [0, 0, 1];
          const normalEnu = normalizeUnitNormal(grad[0], grad[1], grad[2]);
          anyHit = true;
          const penRaw = Math.max(0, radiusM - d);
          const impactSpeedMps = Math.max(
            0,
            -(inVel[0] * normalEnu[0] + inVel[1] * normalEnu[1] + inVel[2] * normalEnu[2])
          );
          subContacts.push({
            pointEnu: [
              curPos[0] - normalEnu[0] * d,
              curPos[1] - normalEnu[1] * d,
              curPos[2] - normalEnu[2] * d,
            ],
            normalEnu,
            impactSpeedMps: Number.isFinite(impactSpeedMps) ? impactSpeedMps : 0,
            penetrationM: Number.isFinite(penRaw) ? penRaw : 0,
            source: "voxel",
            surfaceClass: classifyVoxelSurface(normalEnu[2]),
          });

          const pen = penRaw + 1e-4;
          curPos = [
            curPos[0] + normalEnu[0] * pen,
            curPos[1] + normalEnu[1] * pen,
            curPos[2] + normalEnu[2] * pen,
          ];
          const vn =
            curVel[0] * normalEnu[0] +
            curVel[1] * normalEnu[1] +
            curVel[2] * normalEnu[2];
          if (vn < 0) {
            curVel = [
              curVel[0] - vn * normalEnu[0],
              curVel[1] - vn * normalEnu[1],
              curVel[2] - vn * normalEnu[2],
            ];
          }
        }
      }

      if (!esdfHandled && this.grid.length > 0) {
        const minI = Math.floor((curPos[0] - radiusM - this.origin[0]) / this.voxelM);
        const maxI = Math.floor((curPos[0] + radiusM - this.origin[0]) / this.voxelM);
        const minJ = Math.floor((curPos[1] - radiusM - this.origin[1]) / this.voxelM);
        const maxJ = Math.floor((curPos[1] + radiusM - this.origin[1]) / this.voxelM);
        const minK = Math.floor((curPos[2] - radiusM - this.origin[2]) / this.voxelM);
        const maxK = Math.floor((curPos[2] + radiusM - this.origin[2]) / this.voxelM);

        for (let i = minI; i <= maxI; i++) {
          for (let j = minJ; j <= maxJ; j++) {
            for (let k = minK; k <= maxK; k++) {
              if (!this.isVoxelSolid(i, j, k)) continue;
              const bx0 = this.origin[0] + i * this.voxelM;
              const by0 = this.origin[1] + j * this.voxelM;
              const bz0 = this.origin[2] + k * this.voxelM;
              const cx = clamp(curPos[0], bx0, bx0 + this.voxelM);
              const cy = clamp(curPos[1], by0, by0 + this.voxelM);
              const cz = clamp(curPos[2], bz0, bz0 + this.voxelM);
              const dx = curPos[0] - cx;
              const dy = curPos[1] - cy;
              const dz = curPos[2] - cz;
              const distSq = dx * dx + dy * dy + dz * dz;
              if (distSq < radiusM * radiusM) {
                anyHit = true;
                const dist = Math.sqrt(distSq);
                let nx = 0;
                let ny = 0;
                let nz = 1;
                if (dist > 1e-6) {
                  nx = dx / dist;
                  ny = dy / dist;
                  nz = dz / dist;
                } else {
                  const vCx = bx0 + this.voxelM * 0.5;
                  const vCy = by0 + this.voxelM * 0.5;
                  const vCz = bz0 + this.voxelM * 0.5;
                  const ox = curPos[0] - vCx;
                  const oy = curPos[1] - vCy;
                  const oz = curPos[2] - vCz;
                  const on = Math.hypot(ox, oy, oz) || 1;
                  nx = ox / on;
                  ny = oy / on;
                  nz = oz / on;
                }
                const normalEnu = normalizeUnitNormal(nx, ny, nz);
                const penRaw = Math.max(0, radiusM - dist);
                const impactSpeedMps = Math.max(
                  0,
                  -(inVel[0] * normalEnu[0] + inVel[1] * normalEnu[1] + inVel[2] * normalEnu[2])
                );
                subContacts.push({
                  pointEnu: [cx, cy, cz],
                  normalEnu,
                  impactSpeedMps: Number.isFinite(impactSpeedMps) ? impactSpeedMps : 0,
                  penetrationM: Number.isFinite(penRaw) ? penRaw : 0,
                  source: "voxel",
                  surfaceClass: classifyVoxelSurface(normalEnu[2]),
                });

                const pen = penRaw + 1e-4;
                curPos = [
                  curPos[0] + normalEnu[0] * pen,
                  curPos[1] + normalEnu[1] * pen,
                  curPos[2] + normalEnu[2] * pen,
                ];
                const vn =
                  curVel[0] * normalEnu[0] +
                  curVel[1] * normalEnu[1] +
                  curVel[2] * normalEnu[2];
                if (vn < 0) {
                  curVel = [
                    curVel[0] - vn * normalEnu[0],
                    curVel[1] - vn * normalEnu[1],
                    curVel[2] - vn * normalEnu[2],
                  ];
                }
              }
            }
          }
        }
      }

      // 2. Explicit AABB/OBB hitboxes
      for (const box of this.boxes) {
        const res = closestPointOnBox(curPos, box);
        if (res.dist < radiusM) {
          anyHit = true;
          const normalEnu = normalizeUnitNormal(res.normal[0], res.normal[1], res.normal[2]);
          const penRaw = Math.max(0, radiusM - res.dist);
          const impactSpeedMps = Math.max(
            0,
            -(inVel[0] * normalEnu[0] + inVel[1] * normalEnu[1] + inVel[2] * normalEnu[2])
          );
          subContacts.push({
            pointEnu: [res.closest[0], res.closest[1], res.closest[2]],
            normalEnu,
            impactSpeedMps: Number.isFinite(impactSpeedMps) ? impactSpeedMps : 0,
            penetrationM: Number.isFinite(penRaw) ? penRaw : 0,
            source: "hitbox",
            surfaceClass: "object",
            targetId: box.id,
            targetLabel: box.label,
            targetKind: box.kind,
          });

          const pen = penRaw + 1e-4;
          curPos = [
            curPos[0] + normalEnu[0] * pen,
            curPos[1] + normalEnu[1] * pen,
            curPos[2] + normalEnu[2] * pen,
          ];
          const vn = vecDot(curVel, normalEnu);
          if (vn < 0) {
            curVel = vecSub(curVel, vecScale(normalEnu, vn));
          }
        }
      }

      if (subContacts.length > 0) {
        contacts = mergeContactLists(contacts, subContacts);
      }
    }

    return { pos: curPos, vel: curVel, hit: anyHit, contacts };
  }

  public raycast(origin: Vec3, dir: Vec3, maxDistM = 12.0): number {
    const step = this.voxelM * 0.5;
    const n = vecNorm(dir);
    if (n < 1e-8) return maxDistM;
    const d: Vec3 = [dir[0] / n, dir[1] / n, dir[2] / n];
    for (let t = step; t <= maxDistM; t += step) {
      const p: Vec3 = [origin[0] + d[0] * t, origin[1] + d[1] * t, origin[2] + d[2] * t];
      if (this.isPointSolid(p)) return t;
    }
    return maxDistM;
  }

  public probeSixDirections(pos: Vec3, yaw: number, maxDistM = 12.0): SixDirProbes {
    const sy = Math.sin(yaw);
    const cy = Math.cos(yaw);
    const front = this.raycast(pos, [sy, cy, 0], maxDistM);
    const back = this.raycast(pos, [-sy, -cy, 0], maxDistM);
    const right = this.raycast(pos, [cy, -sy, 0], maxDistM);
    const left = this.raycast(pos, [-cy, sy, 0], maxDistM);
    const up = this.raycast(pos, [0, 0, 1], maxDistM);
    const down = this.raycast(pos, [0, 0, -1], maxDistM);
    return {
      front,
      back,
      left,
      right,
      up,
      down,
      minDist: Math.min(front, back, left, right, up, down),
    };
  }

  public sampleNearbyWireframeBoxes(
    center: Vec3,
    radiusM = 8.0,
    maxVoxelBoxes = 180
  ): DebugWireBox[] {
    const out: DebugWireBox[] = [];
    for (const b of this.boxes) {
      if (vecNorm(vecSub(b.center, center)) <= radiusM + Math.max(...b.size)) {
        out.push({
          center: b.center,
          size: b.size,
          quatWxyz: b.quat_wxyz,
          kind: b.kind,
        });
      }
    }
    if (this.grid.length === 0 || out.length >= maxVoxelBoxes) return out;

    const minI = Math.max(0, Math.floor((center[0] - radiusM - this.origin[0]) / this.voxelM));
    const maxI = Math.min(this.dims[0] - 1, Math.floor((center[0] + radiusM - this.origin[0]) / this.voxelM));
    const minJ = Math.max(0, Math.floor((center[1] - radiusM - this.origin[1]) / this.voxelM));
    const maxJ = Math.min(this.dims[1] - 1, Math.floor((center[1] + radiusM - this.origin[1]) / this.voxelM));
    const minK = Math.max(0, Math.floor((center[2] - radiusM - this.origin[2]) / this.voxelM));
    const maxK = Math.min(this.dims[2] - 1, Math.floor((center[2] + radiusM - this.origin[2]) / this.voxelM));

    // Stride to keep debug wireframe crisp & fast
    const step = 2;
    for (let i = minI; i <= maxI && out.length < maxVoxelBoxes; i += step) {
      for (let j = minJ; j <= maxJ && out.length < maxVoxelBoxes; j += step) {
        for (let k = minK; k <= maxK && out.length < maxVoxelBoxes; k += step) {
          if (!this.isVoxelSolid(i, j, k)) continue;
          out.push({
            center: [
              this.origin[0] + (i + 0.5) * this.voxelM,
              this.origin[1] + (j + 0.5) * this.voxelM,
              this.origin[2] + (k + 0.5) * this.voxelM,
            ],
            size: [this.voxelM, this.voxelM, this.voxelM],
            kind: "voxel",
          });
        }
      }
    }
    return out;
  }
}
