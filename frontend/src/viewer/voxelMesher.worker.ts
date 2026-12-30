import { buildGreedyVoxelMeshFromGrid, type VoxelGridInput } from "./voxelMesher";

self.onmessage = (ev: MessageEvent<VoxelGridInput>) => {
  const result = buildGreedyVoxelMeshFromGrid(ev.data);
  const transfers: Transferable[] = [
    result.walls.positions.buffer,
    result.walls.normals.buffer,
    result.walls.indices.buffer,
    result.floor.positions.buffer,
    result.floor.normals.buffer,
    result.floor.indices.buffer,
    result.ceiling.positions.buffer,
    result.ceiling.normals.buffer,
    result.ceiling.indices.buffer,
  ];
  (self as unknown as Worker).postMessage(result, transfers);
};
