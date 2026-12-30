import { describe, expect, it } from "vitest";
import { buildGreedyVoxelMeshFromGrid } from "../voxelMesher";

function makeGrid(
  dims: [number, number, number],
  fn: (i: number, j: number, k: number) => boolean
): Uint8Array {
  const grid = new Uint8Array(dims[0] * dims[1] * dims[2]);
  for (let i = 0; i < dims[0]; i++) {
    for (let j = 0; j < dims[1]; j++) {
      for (let k = 0; k < dims[2]; k++) {
        if (fn(i, j, k)) {
          grid[(i * dims[1] + j) * dims[2] + k] = 1;
        }
      }
    }
  }
  return grid;
}

describe("buildGreedyVoxelMeshFromGrid (M4.3)", () => {
  it("meshes a single isolated voxel into exact 12 triangles split semantically", () => {
    const res = buildGreedyVoxelMeshFromGrid({
      grid: new Uint8Array([1]),
      dims: [1, 1, 1],
      origin: [0, 0, 0],
      voxelM: 0.5,
    });
    expect(res.walls.triCount).toBe(8);
    expect(res.floor.triCount).toBe(2);
    expect(res.ceiling.triCount).toBe(2);
    expect(res.mergedTris).toBe(12);
    expect(res.naiveTris).toBe(12);

    // Every emitted normal must be unit length
    for (const grp of [res.walls, res.floor, res.ceiling]) {
      for (let i = 0; i < grp.normals.length; i += 3) {
        const len = Math.hypot(grp.normals[i], grp.normals[i + 1], grp.normals[i + 2]);
        expect(len).toBeCloseTo(1, 5);
      }
    }
    // Floor face points +Z in ENU -> +Y in Three.js
    expect(res.floor.normals[1]).toBeCloseTo(1, 5);
    // Ceiling face points -Z in ENU -> -Y in Three.js
    expect(res.ceiling.normals[1]).toBeCloseTo(-1, 5);
  });

  it("merges a solid 10x1x10 flat wall from 1,200 naive tris down to 12 tris (99% reduction)", () => {
    const dims: [number, number, number] = [10, 1, 10];
    const grid = makeGrid(dims, () => true);
    const res = buildGreedyVoxelMeshFromGrid({
      grid,
      dims,
      origin: [0, 0, 0],
      voxelM: 0.25,
    });
    expect(res.naiveTris).toBe(1200);
    expect(res.mergedTris).toBe(12);
    expect(res.reductionPct).toBeCloseTo(99, 1);
  });

  it("achieves >= 80% reduction on a hollow room and builds 30x30x12 in < 100 ms (L3)", () => {
    const dims: [number, number, number] = [30, 30, 12];
    const grid = makeGrid(dims, (i, j, k) => {
      if (k === 0 || k === 11) return true; // floor & ceiling
      return i === 0 || i === 29 || j === 0 || j === 29; // walls
    });

    const res = buildGreedyVoxelMeshFromGrid({
      grid,
      dims,
      origin: [0, 0, 0],
      voxelM: 0.2,
    });
    expect(res.reductionPct).toBeGreaterThanOrEqual(80);
    expect(res.walls.triCount).toBeGreaterThan(0);
    expect(res.floor.triCount).toBeGreaterThan(0);
    expect(res.ceiling.triCount).toBeGreaterThan(0);
    expect(res.buildMs).toBeLessThan(100);
  });
});
