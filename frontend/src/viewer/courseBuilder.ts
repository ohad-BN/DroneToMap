/**
 * GTA V-Style 3D Course Builder State & Asset Helpers (M3.8).
 * Places Yellow Checkpoint Rings, Boost Rings, and Pylons in ENU space,
 * auto-labels START -> G1..Gn -> FINISH, and supports Undo/Rotate/Resize/Clear.
 */

import type { CourseAssetType, CourseFile, CourseGate } from "../api/types";
import { clamp, vecNormalize, type Vec3 } from "./cameraMath";

const ASSET_COLORS: Record<CourseAssetType, string> = {
  yellow_ring: "#facc15",
  start_arch: "#34d399",
  finish_arch: "#fb7185",
  boost_ring: "#38bdf8",
  pylon: "#fb923c",
};

export function createEmptyCustomCourse(sceneId = "custom_race"): CourseFile {
  return {
    schema_version: "1.0",
    coordinate_frame: "ENU_right_handed_meters",
    id: `${sceneId}_race`,
    title: "Custom Ring Race",
    preset: "custom",
    hover_dwell_s: 3.0,
    best_time_s: null,
    gates: [],
    ghost_samples: [],
  };
}

export function relabelGates(gates: CourseGate[]): CourseGate[] {
  return gates.map((g, idx) => {
    const isFirst = idx === 0;
    const isLast = idx === gates.length - 1 && gates.length > 1;
    return {
      ...g,
      id: `ring_${idx + 1}`,
      label: isFirst ? "START" : isLast ? "FINISH" : `R${idx + 1}`,
      asset_type: g.asset_type ?? "yellow_ring",
      color: g.color ?? ASSET_COLORS[g.asset_type ?? "yellow_ring"],
    };
  });
}

export function computePlacementAhead(
  dronePos: Vec3,
  droneYaw: number,
  offsetM = 2.0
): { pos: Vec3; normal: Vec3 } {
  const sy = Math.sin(droneYaw);
  const cy = Math.cos(droneYaw);
  return {
    pos: [dronePos[0] + sy * offsetM, dronePos[1] + cy * offsetM, dronePos[2]],
    normal: vecNormalize([sy, cy, 0], [0, 1, 0]),
  };
}

export function placeAssetAtDrone(
  course: CourseFile,
  dronePos: Vec3,
  droneYaw: number,
  assetType: CourseAssetType = "yellow_ring",
  radiusM = 1.35,
  offsetM = 2.0
): CourseFile {
  const { pos, normal } = computePlacementAhead(dronePos, droneYaw, offsetM);
  const nextGate: CourseGate = {
    id: `ring_${course.gates.length + 1}`,
    label: `R${course.gates.length + 1}`,
    pos,
    normal,
    radius_m: clamp(radiusM, 0.5, 6.0),
    asset_type: assetType,
    color: ASSET_COLORS[assetType],
  };
  return {
    ...course,
    preset: "custom",
    gates: relabelGates([...course.gates, nextGate]),
  };
}

export function rotateGateYaw(
  course: CourseFile,
  idx: number,
  deltaYawRad: number
): CourseFile {
  if (idx < 0 || idx >= course.gates.length) return course;
  const gates = course.gates.map((g, i) => {
    if (i !== idx) return g;
    const curYaw = Math.atan2(g.normal[0], g.normal[1]);
    const ny = curYaw + deltaYawRad;
    return {
      ...g,
      normal: vecNormalize([Math.sin(ny), Math.cos(ny), g.normal[2]], [0, 1, 0]),
    };
  });
  return { ...course, gates };
}

export function resizeGate(
  course: CourseFile,
  idx: number,
  deltaRadiusM: number
): CourseFile {
  if (idx < 0 || idx >= course.gates.length) return course;
  const gates = course.gates.map((g, i) =>
    i === idx ? { ...g, radius_m: clamp(g.radius_m + deltaRadiusM, 0.5, 6.0) } : g
  );
  return { ...course, gates };
}

export function deleteGate(course: CourseFile, idx: number): CourseFile {
  if (idx < 0 || idx >= course.gates.length) return course;
  return {
    ...course,
    gates: relabelGates(course.gates.filter((_, i) => i !== idx)),
  };
}
