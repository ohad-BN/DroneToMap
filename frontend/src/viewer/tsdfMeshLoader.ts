/**
 * Binary decoder for M4.7 zlib-compressed D2MM Surface Nets proxy meshes.
 *
 * Layout (little-endian after zlib inflate):
 *   - 4 bytes: ASCII magic "D2MM"
 *   - uint32:  version (1)
 *   - uint32:  vertexCount
 *   - uint32:  triCount
 *   - float32[vertexCount * 3]: positions in ENU meters
 *   - float32[vertexCount * 3]: unit normals in ENU
 *   - uint32[triCount * 3]:     triangle indices
 *
 * Positions and normals are converted directly to Three.js Y-up (x, z, -y) on decode.
 */

import { inflateZlibBytes } from "./collisionWorld";

export interface TsdfSurfaceMesh {
  positionsThree: Float32Array;
  normalsThree: Float32Array;
  indices: Uint32Array;
  vertexCount: number;
  triCount: number;
}

export function decodeD2mmMeshBytes(raw: Uint8Array): TsdfSurfaceMesh {
  if (raw.byteLength < 16) {
    throw new Error(`Invalid D2MM buffer: too short (${raw.byteLength} bytes).`);
  }
  const magic = String.fromCharCode(raw[0], raw[1], raw[2], raw[3]);
  if (magic !== "D2MM") {
    throw new Error(`Invalid D2MM magic: "${magic}"`);
  }
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const version = dv.getUint32(4, true);
  if (version !== 1) {
    throw new Error(`Unsupported D2MM version: ${version}`);
  }
  const vertexCount = dv.getUint32(8, true);
  const triCount = dv.getUint32(12, true);
  const expected = 16 + vertexCount * 12 + vertexCount * 12 + triCount * 12;
  if (raw.byteLength !== expected) {
    throw new Error(`D2MM size mismatch: got ${raw.byteLength} bytes, expected ${expected}.`);
  }

  const posOff = 16;
  const nrmOff = posOff + vertexCount * 12;
  const idxOff = nrmOff + vertexCount * 12;

  const positionsThree = new Float32Array(vertexCount * 3);
  const normalsThree = new Float32Array(vertexCount * 3);
  for (let i = 0; i < vertexCount; i++) {
    const pBase = posOff + i * 12;
    const nBase = nrmOff + i * 12;
    const px = dv.getFloat32(pBase, true);
    const py = dv.getFloat32(pBase + 4, true);
    const pz = dv.getFloat32(pBase + 8, true);
    // ENU (x East, y North, z Up) -> Three.js Y-up (x, z, -y)
    positionsThree[i * 3] = px;
    positionsThree[i * 3 + 1] = pz;
    positionsThree[i * 3 + 2] = -py;

    const nx = dv.getFloat32(nBase, true);
    const ny = dv.getFloat32(nBase + 4, true);
    const nz = dv.getFloat32(nBase + 8, true);
    normalsThree[i * 3] = nx;
    normalsThree[i * 3 + 1] = nz;
    normalsThree[i * 3 + 2] = -ny;
  }

  const indices = new Uint32Array(triCount * 3);
  for (let i = 0; i < triCount * 3; i++) {
    indices[i] = dv.getUint32(idxOff + i * 4, true);
  }

  return { positionsThree, normalsThree, indices, vertexCount, triCount };
}

export async function decodeCompressedD2mmMesh(
  compressed: Uint8Array
): Promise<TsdfSurfaceMesh> {
  const raw = await inflateZlibBytes(compressed);
  return decodeD2mmMeshBytes(raw);
}
