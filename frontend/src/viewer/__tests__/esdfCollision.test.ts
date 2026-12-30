import { describe, expect, it } from "vitest";
import { CollisionWorld } from "../collisionWorld";
import { decodeD2mmMeshBytes } from "../tsdfMeshLoader";

function buildLinearWallEsdf(
  dims: [number, number, number],
  origin: [number, number, number],
  voxelM: number,
  wallX: number
): Float32Array {
  const [nx, ny, nz] = dims;
  const arr = new Float32Array(nx * ny * nz);
  for (let i = 0; i < nx; i++) {
    const cx = origin[0] + (i + 0.5) * voxelM;
    const dist = wallX - cx; // positive for x < wallX (free hallway), negative inside wall
    for (let j = 0; j < ny; j++) {
      for (let k = 0; k < nz; k++) {
        arr[(i * ny + j) * nz + k] = dist;
      }
    }
  }
  return arr;
}

describe("ESDF trilinear collision & D2MM loader (M4.7)", () => {
  it("interpolates distance and smooth unit gradient accurately", () => {
    const dims: [number, number, number] = [20, 12, 12];
    const origin: [number, number, number] = [0, 0, 0];
    const vm = 0.25;
    const esdf = buildLinearWallEsdf(dims, origin, vm, 3.0);
    const cw = new CollisionWorld(new Uint8Array(0), origin, vm, dims, [], 0);
    cw.attachEsdfArray(esdf, origin, vm, dims);

    const d = cw.sampleEsdfDistance([2.15, 1.5, 1.5]);
    expect(Number.isFinite(d)).toBe(true);
    expect(Math.abs(d - (3.0 - 2.15))).toBeLessThan(0.02);

    const g = cw.sampleEsdfGradient([2.15, 1.5, 1.5]);
    expect(g).not.toBeNull();
    expect(g![0]).toBeCloseTo(-1.0, 2); // points toward -X (away from wall at x=3.0)
    expect(Math.hypot(g![0], g![1], g![2])).toBeCloseTo(1.0, 4);

    // Out-of-bounds returns NaN cleanly
    expect(Number.isNaN(cw.sampleEsdfDistance([99, 0, 0]))).toBe(true);
  });

  it("slides smoothly along a 45-deg angled wall using ESDF gradient", () => {
    const dims: [number, number, number] = [24, 24, 12];
    const origin: [number, number, number] = [0, 0, 0];
    const vm = 0.25;
    const [nx, ny, nz] = dims;
    const esdf = new Float32Array(nx * ny * nz);
    const invSqrt2 = Math.SQRT1_2;
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const cx = origin[0] + (i + 0.5) * vm;
        const cy = origin[1] + (j + 0.5) * vm;
        const d = (4.0 - (cx + cy)) * invSqrt2; // 45-deg wall: x + y = 4.0
        for (let k = 0; k < nz; k++) {
          esdf[(i * ny + j) * nz + k] = d;
        }
      }
    }

    const cw = new CollisionWorld(new Uint8Array(0), origin, vm, dims, [], 0);
    cw.attachEsdfArray(esdf, origin, vm, dims);

    // Fly diagonally into the wall
    const res = cw.resolveSphere([1.7, 1.7, 1.5], [1.95, 1.95, 1.5], [2.0, 2.0, 0.0], 0.35);
    expect(res.hit).toBe(true);
    const contacts = res.contacts ?? [];
    expect(contacts.length).toBeGreaterThan(0);
    expect(contacts[0].normalEnu[0]).toBeCloseTo(-invSqrt2, 1);
    expect(contacts[0].normalEnu[1]).toBeCloseTo(-invSqrt2, 1);
    // Closing speed projected out -> remaining velocity along normal ≈ 0
    const vn = res.vel[0] * contacts[0].normalEnu[0] + res.vel[1] * contacts[0].normalEnu[1];
    expect(Math.abs(vn)).toBeLessThan(0.05);
    expect(cw.sampleEsdfDistance(res.pos)).toBeGreaterThanOrEqual(0.349);
  });

  it("decodes D2MM binary buffer and converts ENU to Three.js Y-up", () => {
    const buf = new ArrayBuffer(16 + 3 * 12 + 3 * 12 + 3 * 4);
    const bytes = new Uint8Array(buf);
    bytes[0] = "D".charCodeAt(0);
    bytes[1] = "2".charCodeAt(0);
    bytes[2] = "M".charCodeAt(0);
    bytes[3] = "M".charCodeAt(0);
    const dv = new DataView(buf);
    dv.setUint32(4, 1, true);
    dv.setUint32(8, 3, true);
    dv.setUint32(12, 1, true);
    // Vertex 0: ENU (1, 2, 3) -> Three (1, 3, -2)
    dv.setFloat32(16, 1.0, true);
    dv.setFloat32(20, 2.0, true);
    dv.setFloat32(24, 3.0, true);
    // Normal 0: ENU (0, 1, 0) -> Three (0, 0, -1)
    dv.setFloat32(16 + 36, 0.0, true);
    dv.setFloat32(16 + 40, 1.0, true);
    dv.setFloat32(16 + 44, 0.0, true);
    // Triangle (0, 1, 2)
    dv.setUint32(16 + 72, 0, true);
    dv.setUint32(16 + 76, 1, true);
    dv.setUint32(16 + 80, 2, true);

    const mesh = decodeD2mmMeshBytes(bytes);
    expect(mesh.vertexCount).toBe(3);
    expect(mesh.triCount).toBe(1);
    expect(mesh.positionsThree[0]).toBeCloseTo(1.0);
    expect(mesh.positionsThree[1]).toBeCloseTo(3.0);
    expect(mesh.positionsThree[2]).toBeCloseTo(-2.0);
    expect(mesh.normalsThree[2]).toBeCloseTo(-1.0);
    expect(Array.from(mesh.indices)).toEqual([0, 1, 2]);
  });
});
