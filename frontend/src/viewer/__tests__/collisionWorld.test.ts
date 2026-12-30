import { describe, expect, it } from "vitest";
import { CollisionWorld, unpackXMajorBits } from "../collisionWorld";

describe("CollisionWorld (M3.3)", () => {
  it("unpacks MSB x-major packbits matching numpy.packbits", () => {
    // 2x2x2 grid -> 8 bits. Set (1, 0, 1) -> flat index (1*2 + 0)*2 + 1 = 5 -> bit 7-5 = 2 -> 0b00000100 = 4
    const grid = unpackXMajorBits(new Uint8Array([0b00000100]), [2, 2, 2]);
    const world = new CollisionWorld(grid, [0, 0, 0], 1.0, [2, 2, 2]);
    expect(world.isVoxelSolid(1, 0, 1)).toBe(true);
    expect(world.isVoxelSolid(0, 0, 0)).toBe(false);
  });

  it("blocks penetration and slides velocity along wall normal", () => {
    const world = CollisionWorld.fromBoxesOnly([
      {
        id: "wall",
        label: "North Wall",
        type: "aabb",
        kind: "building",
        center: [0, 5, 2],
        size: [10, 1, 4], // wall y in [4.5, 5.5]
      },
    ]);

    const res = world.resolveSphere([0, 4.0, 2], [0.5, 4.4, 2], [1.0, 3.0, 0], 0.35);
    expect(res.hit).toBe(true);
    // Sphere center must stay <= 4.5 - 0.35 = 4.15
    expect(res.pos[1]).toBeLessThanOrEqual(4.151);
    // Velocity into wall (+Y) is zeroed while tangential (+X) slides freely
    expect(res.vel[1]).toBeCloseTo(0, 4);
    expect(res.vel[0]).toBeCloseTo(1.0, 4);
  });

  it("supports OBB collisions and 6-direction proximity raycasts", () => {
    const world = CollisionWorld.fromBoxesOnly([
      {
        id: "obb_1",
        label: "Rotated Pillar",
        type: "obb",
        kind: "obstacle",
        center: [0, 4, 2],
        size: [1, 1, 4],
        quat_wxyz: [0.9238795, 0, 0, 0.3826834],
      },
    ]);

    const probes = world.probeSixDirections([0, 0, 2], 0, 10);
    expect(probes.front).toBeLessThan(4.0);
    expect(probes.back).toBe(10);
    expect(probes.minDist).toBe(probes.front);
  });

  it("emits rich ContactInfo with unit normal, pre-slide impact speed, and hitbox metadata (M4.1)", () => {
    const world = CollisionWorld.fromBoxesOnly([
      {
        id: "north_wall",
        label: "North Concrete Wall",
        type: "aabb",
        kind: "building",
        center: [0, 5, 2],
        size: [10, 1, 4], // y in [4.5, 5.5]
      },
      {
        id: "pillar_obb",
        label: "Rotated Pillar",
        type: "obb",
        kind: "obstacle",
        center: [2.4, 4.15, 2],
        size: [1, 1, 4],
        quat_wxyz: [0.9238795, 0, 0, 0.3826834], // 45 deg around Z
      },
    ]);

    const res = world.resolveSphere([0, 4.0, 2], [0, 4.4, 2], [1.5, 2.5, 0], 0.35);
    expect(res.hit).toBe(true);
    expect(res.contacts).toHaveLength(1);
    const c = res.contacts![0];
    expect(c.source).toBe("hitbox");
    expect(c.surfaceClass).toBe("object");
    expect(c.targetId).toBe("north_wall");
    expect(c.targetLabel).toBe("North Concrete Wall");
    expect(c.targetKind).toBe("building");
    expect(Math.hypot(...c.normalEnu)).toBeCloseTo(1, 5);
    expect(c.normalEnu[1]).toBeCloseTo(-1, 4);
    expect(c.impactSpeedMps).toBeCloseTo(2.5, 4);
    expect(c.pointEnu[1]).toBeCloseTo(4.5, 3);
    expect(c.penetrationM).toBeGreaterThan(0);

    // OBB rotated contact normal stays unit-normalized and carries metadata
    const obbRes = world.resolveSphere([1.2, 4.15, 2], [1.7, 4.15, 2], [2.0, 0, 0], 0.35);
    expect(obbRes.hit).toBe(true);
    const oc = obbRes.contacts!.find((x) => x.targetId === "pillar_obb");
    expect(oc).toBeDefined();
    expect(Math.hypot(...oc!.normalEnu)).toBeCloseTo(1, 5);
    expect(oc!.targetLabel).toBe("Rotated Pillar");
    expect(oc!.targetKind).toBe("obstacle");
  });

  it("classifies voxel floor, ceiling, and wall surfaces and deduplicates corner voxels (M4.1)", () => {
    // 3x3x3 grid: floor at k=0, ceiling at k=2, wall at j=2 (two adjacent wall voxels)
    const dims: [number, number, number] = [3, 3, 3];
    const grid = new Uint8Array(27);
    const set = (i: number, j: number, k: number) => {
      grid[(i * dims[1] + j) * dims[2] + k] = 1;
    };
    set(1, 1, 0); // floor under (1.5, 1.5, 1.0)
    set(1, 1, 2); // ceiling above (1.5, 1.5, 2.0)
    set(0, 2, 1); // wall voxel A
    set(1, 2, 1); // wall voxel B

    const world = new CollisionWorld(grid, [0, 0, 0], 1.0, dims);

    const floorRes = world.resolveSphere([1.5, 1.5, 1.5], [1.5, 1.5, 1.2], [0, 0, -1.8], 0.35);
    expect(floorRes.contacts).toHaveLength(1);
    expect(floorRes.contacts![0].source).toBe("voxel");
    expect(floorRes.contacts![0].surfaceClass).toBe("floor");
    expect(floorRes.contacts![0].normalEnu[2]).toBeGreaterThan(0.7);
    expect(floorRes.contacts![0].impactSpeedMps).toBeCloseTo(1.8, 4);

    const ceilRes = world.resolveSphere([1.5, 1.5, 1.5], [1.5, 1.5, 1.8], [0, 0, 1.4], 0.35);
    expect(ceilRes.contacts).toHaveLength(1);
    expect(ceilRes.contacts![0].surfaceClass).toBe("ceiling");
    expect(ceilRes.contacts![0].normalEnu[2]).toBeLessThan(-0.7);
    expect(ceilRes.contacts![0].impactSpeedMps).toBeCloseTo(1.4, 4);

    // Hit boundary between two adjacent wall voxels -> deduplicated to 1 wall contact
    const wallRes = world.resolveSphere([1.0, 1.5, 1.5], [1.0, 1.8, 1.5], [0, 2.2, 0], 0.35);
    expect(wallRes.contacts).toHaveLength(1);
    expect(wallRes.contacts![0].surfaceClass).toBe("wall");
    expect(Math.abs(wallRes.contacts![0].normalEnu[2])).toBeLessThanOrEqual(0.7);
    expect(wallRes.contacts![0].impactSpeedMps).toBeCloseTo(2.2, 4);
  });
});
