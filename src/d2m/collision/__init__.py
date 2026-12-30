"""Voxel occupancy & explicit hitbox collision package (M3.3)."""
from d2m.collision.hitboxes import HitboxesFile, HitboxItem, load_hitboxes, write_hitboxes
from d2m.collision.voxel_grid import (
    build_collision_grid,
    decode_collision_grid,
    encode_collision_grid,
    load_ply_collision_points,
)

__all__ = [
    "HitboxItem",
    "HitboxesFile",
    "build_collision_grid",
    "decode_collision_grid",
    "encode_collision_grid",
    "load_hitboxes",
    "load_ply_collision_points",
    "write_hitboxes",
]
