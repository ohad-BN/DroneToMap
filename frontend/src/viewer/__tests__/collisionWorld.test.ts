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
});
