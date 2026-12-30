/**
 * Chunked 3D Greedy Voxel Mesher (M4.3 & M4.4).
 *
 * Converts CollisionWorld's x-major bitset grid directly into clean, minimal,
 * semantically grouped polygonal meshes (`walls`, `floor`, `ceiling`) with
 * exact 1:1 fidelity to CollisionWorld.resolveSphere().
 *
 * Coordinates are emitted directly in Three.js Y-up space:
 *   ENU (x East, y North, z Up) -> Three.js (x, z, -y)
 */

export interface VoxelMeshGroupBuffers {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  quadCount: number;
  triCount: number;
}

export interface GreedyMeshResult {
  walls: VoxelMeshGroupBuffers;
  floor: VoxelMeshGroupBuffers;
  ceiling: VoxelMeshGroupBuffers;
  naiveTris: number;
  mergedTris: number;
  reductionPct: number;
  solidVoxels: number;
  chunkCount: number;
  buildMs: number;
}

export interface VoxelGridInput {
  grid: Uint8Array;
  dims: [number, number, number];
  origin: [number, number, number];
  voxelM: number;
}

type SemanticGroup = "walls" | "floor" | "ceiling";

interface GroupBuilder {
  positions: number[];
  normals: number[];
  indices: number[];
  quadCount: number;
}

function makeBuilder(): GroupBuilder {
  return { positions: [], normals: [], indices: [], quadCount: 0 };
}

function finalizeBuilder(b: GroupBuilder): VoxelMeshGroupBuffers {
  const triCount = b.quadCount * 2;
  return {
    positions: new Float32Array(b.positions),
    normals: new Float32Array(b.normals),
    indices: new Uint32Array(b.indices),
    quadCount: b.quadCount,
    triCount,
  };
}

const CHUNK_SIZE = 16;

function enuToThreeXYZ(x: number, y: number, z: number): [number, number, number] {
  return [x, z, -y];
}

function emitQuad(
  builder: GroupBuilder,
  p0: [number, number, number],
  p1: [number, number, number],
  p2: [number, number, number],
  p3: [number, number, number],
  normalEnu: [number, number, number]
): void {
  const t0 = enuToThreeXYZ(p0[0], p0[1], p0[2]);
  const t1 = enuToThreeXYZ(p1[0], p1[1], p1[2]);
  const t2 = enuToThreeXYZ(p2[0], p2[1], p2[2]);
  const t3 = enuToThreeXYZ(p3[0], p3[1], p3[2]);
  const tn = enuToThreeXYZ(normalEnu[0], normalEnu[1], normalEnu[2]);

  // Verify CCW winding matches outward normal in Three.js Y-up
  const e1x = t1[0] - t0[0];
  const e1y = t1[1] - t0[1];
  const e1z = t1[2] - t0[2];
  const e2x = t2[0] - t0[0];
  const e2y = t2[1] - t0[1];
  const e2z = t2[2] - t0[2];
  const cx = e1y * e2z - e1z * e2y;
  const cy = e1z * e2x - e1x * e2z;
  const cz = e1x * e2y - e1y * e2x;
  const flip = cx * tn[0] + cy * tn[1] + cz * tn[2] < 0;

  const base = builder.positions.length / 3;
  builder.positions.push(
    t0[0], t0[1], t0[2],
    t1[0], t1[1], t1[2],
    t2[0], t2[1], t2[2],
    t3[0], t3[1], t3[2]
  );
  for (let i = 0; i < 4; i++) {
    builder.normals.push(tn[0], tn[1], tn[2]);
  }
  if (flip) {
    builder.indices.push(base, base + 2, base + 1, base, base + 3, base + 2);
  } else {
    builder.indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  builder.quadCount += 1;
}

/**
 * Pure chunked 3D Greedy Mesher operating directly on x-major Uint8Array grid.
 * Splits output into `walls` (+-X, +-Y), `floor` (+Z), and `ceiling` (-Z).
 */
export function buildGreedyVoxelMeshFromGrid(input: VoxelGridInput): GreedyMeshResult {
  const tStart = typeof performance !== "undefined" ? performance.now() : 0;
  const { grid, dims, origin, voxelM } = input;
  const [nx, ny, nz] = dims;

  const walls = makeBuilder();
  const floor = makeBuilder();
  const ceiling = makeBuilder();

  const isSolid = (i: number, j: number, k: number): boolean => {
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return false;
    return grid[(i * ny + j) * nz + k] === 1;
  };

  let solidVoxels = 0;
  for (let idx = 0; idx < grid.length; idx++) {
    if (grid[idx] === 1) solidVoxels += 1;
  }

  if (solidVoxels === 0 || nx <= 0 || ny <= 0 || nz <= 0) {
    const buildMs = typeof performance !== "undefined" ? performance.now() - tStart : 0;
    return {
      walls: finalizeBuilder(walls),
      floor: finalizeBuilder(floor),
      ceiling: finalizeBuilder(ceiling),
      naiveTris: 0,
      mergedTris: 0,
      reductionPct: 0,
      solidVoxels: 0,
      chunkCount: 0,
      buildMs,
    };
  }

  const chunksX = Math.ceil(nx / CHUNK_SIZE);
  const chunksY = Math.ceil(ny / CHUNK_SIZE);
  const chunksZ = Math.ceil(nz / CHUNK_SIZE);
  let nonEmptyChunks = 0;

  // Sweep all 3 axes (0=X, 1=Y, 2=Z) within each 16x16x16 chunk
  // Mask stores +1 for positive-direction face, -1 for negative-direction face, 0 for hidden
  const mask = new Int8Array(CHUNK_SIZE * CHUNK_SIZE);

  for (let cx = 0; cx < chunksX; cx++) {
    const x0 = cx * CHUNK_SIZE;
    const x1 = Math.min(nx, x0 + CHUNK_SIZE);
    for (let cy = 0; cy < chunksY; cy++) {
      const y0 = cy * CHUNK_SIZE;
      const y1 = Math.min(ny, y0 + CHUNK_SIZE);
      for (let cz = 0; cz < chunksZ; cz++) {
        const z0 = cz * CHUNK_SIZE;
        const z1 = Math.min(nz, z0 + CHUNK_SIZE);

        let chunkHasSolid = false;
        for (let i = x0; i < x1 && !chunkHasSolid; i++) {
          for (let j = y0; j < y1 && !chunkHasSolid; j++) {
            for (let k = z0; k < z1; k++) {
              if (isSolid(i, j, k)) {
                chunkHasSolid = true;
                break;
              }
            }
          }
        }
        if (!chunkHasSolid) continue;
        nonEmptyChunks += 1;

        const lo = [x0, y0, z0];
        const hi = [x1, y1, z1];

        for (let d = 0; d < 3; d++) {
          const u = (d + 1) % 3;
          const v = (d + 2) % 3;
          const uLen = hi[u] - lo[u];
          const vLen = hi[v] - lo[v];
          const normalBase: [number, number, number] = [0, 0, 0];

          for (let slice = lo[d]; slice < hi[d]; slice++) {
            for (const dir of [1, -1] as const) {
              // Build face visibility mask for this slice & face direction
              for (let j = 0; j < vLen; j++) {
                for (let i = 0; i < uLen; i++) {
                  const pos: [number, number, number] = [0, 0, 0];
                  pos[d] = slice;
                  pos[u] = lo[u] + i;
                  pos[v] = lo[v] + j;
                  const nb: [number, number, number] = [pos[0], pos[1], pos[2]];
                  nb[d] += dir;
                  mask[j * uLen + i] = isSolid(pos[0], pos[1], pos[2]) && !isSolid(nb[0], nb[1], nb[2]) ? 1 : 0;
                }
              }

              normalBase[0] = 0;
              normalBase[1] = 0;
              normalBase[2] = 0;
              normalBase[d] = dir;

              const groupKey: SemanticGroup =
                d === 2 ? (dir > 0 ? "floor" : "ceiling") : "walls";
              const builder =
                groupKey === "floor" ? floor : groupKey === "ceiling" ? ceiling : walls;

              // Greedy 2D rectangle merging on mask
              for (let j = 0; j < vLen; j++) {
                let i = 0;
                while (i < uLen) {
                  if (mask[j * uLen + i] === 0) {
                    i += 1;
                    continue;
                  }
                  let w = 1;
                  while (i + w < uLen && mask[j * uLen + i + w] === 1) {
                    w += 1;
                  }
                  let h = 1;
                  outer: while (j + h < vLen) {
                    for (let k = 0; k < w; k++) {
                      if (mask[(j + h) * uLen + i + k] === 0) {
                        break outer;
                      }
                    }
                    h += 1;
                  }

                  // Clear merged rectangle from mask
                  for (let l = 0; l < h; l++) {
                    for (let k = 0; k < w; k++) {
                      mask[(j + l) * uLen + i + k] = 0;
                    }
                  }

                  const planeIdx = dir > 0 ? slice + 1 : slice;
                  const p0: [number, number, number] = [0, 0, 0];
                  const p1: [number, number, number] = [0, 0, 0];
                  const p2: [number, number, number] = [0, 0, 0];
                  const p3: [number, number, number] = [0, 0, 0];

                  p0[d] = origin[d] + planeIdx * voxelM;
                  p1[d] = p0[d];
                  p2[d] = p0[d];
                  p3[d] = p0[d];

                  p0[u] = origin[u] + (lo[u] + i) * voxelM;
                  p0[v] = origin[v] + (lo[v] + j) * voxelM;

                  p1[u] = origin[u] + (lo[u] + i + w) * voxelM;
                  p1[v] = p0[v];

                  p2[u] = p1[u];
                  p2[v] = origin[v] + (lo[v] + j + h) * voxelM;

                  p3[u] = p0[u];
                  p3[v] = p2[v];

                  emitQuad(builder, p0, p1, p2, p3, normalBase);
                  i += w;
                }
              }
            }
          }
        }
      }
    }
  }

  const wallsBuf = finalizeBuilder(walls);
  const floorBuf = finalizeBuilder(floor);
  const ceilingBuf = finalizeBuilder(ceiling);
  const naiveTris = solidVoxels * 12;
  const mergedTris = wallsBuf.triCount + floorBuf.triCount + ceilingBuf.triCount;
  const reductionPct = naiveTris > 0 ? ((naiveTris - mergedTris) / naiveTris) * 100 : 0;
  const buildMs = typeof performance !== "undefined" ? performance.now() - tStart : 0;

  return {
    walls: wallsBuf,
    floor: floorBuf,
    ceiling: ceilingBuf,
    naiveTris,
    mergedTris,
    reductionPct,
    solidVoxels,
    chunkCount: nonEmptyChunks,
    buildMs,
  };
}
