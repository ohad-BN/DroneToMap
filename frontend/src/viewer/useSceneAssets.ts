import { useEffect, useRef, useState } from "react";
import {
  getViewerBundle,
  getViewerCollisionGrid,
  getViewerCollisionMeta,
  getViewerEsdfGrid,
  getViewerEsdfMeta,
  getViewerFloorPlanMeta,
  getViewerHitboxes,
  getViewerHologramPoints,
  getViewerNotes,
  getViewerReflight,
  getViewerTsdfMesh,
} from "../api/client";
import type { FloorPlanMeta, ReflightPlan, SceneNote } from "../api/types";
import { useToast } from "../components/ToastProvider";
import { CollisionWorld } from "./collisionWorld";
import { decodeCompressedD2mmMesh, type TsdfSurfaceMesh } from "./tsdfMeshLoader";

export type PhysicsBadge = "ESDF · TSDF" | "Voxel" | "Boxes";

/** Everything a scene may have besides its splats and path: walls, notes, floor plan, video and so on. */
export function useSceneAssets(jobId: string | undefined) {
  const toast = useToast();
  const [hasFrames, setHasFrames] = useState(false);
  const [hasReliability, setHasReliability] = useState(false);
  const [hasFloorPlan, setHasFloorPlan] = useState(false);
  const [hasVideo, setHasVideo] = useState(false);
  const [hasHologramPoints, setHasHologramPoints] = useState(false);
  const [bundleEngine, setBundleEngine] = useState<string | null>(null);
  const [floorPlanMeta, setFloorPlanMeta] = useState<FloorPlanMeta | null>(null);
  const [reflight, setReflight] = useState<ReflightPlan | null>(null);
  const [notes, setNotes] = useState<SceneNote[] | null>(null); // null until loaded: saving replaces the whole file
  const [physicsBadge, setPhysicsBadge] = useState<PhysicsBadge | null>(null);
  const [collisionStatus, setCollisionStatus] = useState("Loading...");
  const [collisionVersion, setCollisionVersion] = useState(0); // grows whenever the two refs below change
  const collisionWorldRef = useRef<CollisionWorld | null>(null);
  const tsdfMeshRef = useRef<TsdfSurfaceMesh | null>(null);

  useEffect(() => {
    if (!jobId) return;
    let active = true;
    setFloorPlanMeta(null);
    tsdfMeshRef.current = null;

    // The bundle says which optional files exist, so the others are not asked for
    setCollisionStatus("Loading...");
    setPhysicsBadge(null);
    setHasHologramPoints(false);
    setBundleEngine(null);

    const loadCollisionAssets = async (hints: {
      hasEsdf: boolean | null;
      hasTsdfMesh: boolean | null;
    }) => {
      const fetchEsdf = hints.hasEsdf !== false;
      const fetchMesh = hints.hasTsdfMesh !== false;
      const [metaRes, gridBytes, hbRes, esdfMeta, esdfBytes, tsdfMeshBytes] = await Promise.all([
        getViewerCollisionMeta(jobId).catch(() => null),
        getViewerCollisionGrid(jobId).catch(() => null),
        getViewerHitboxes(jobId).catch(() => null),
        fetchEsdf ? getViewerEsdfMeta(jobId).catch(() => null) : Promise.resolve(null),
        fetchEsdf ? getViewerEsdfGrid(jobId).catch(() => null) : Promise.resolve(null),
        fetchMesh ? getViewerTsdfMesh(jobId).catch(() => null) : Promise.resolve(null),
      ]);
      if (!active) return;
      const boxes = hbRes?.boxes ?? [];
      let loadedTsdfMesh: TsdfSurfaceMesh | null = null;
      if (tsdfMeshBytes) {
        try {
          loadedTsdfMesh = await decodeCompressedD2mmMesh(tsdfMeshBytes);
        } catch {
          loadedTsdfMesh = null;
        }
      }
      if (!active) return;
      tsdfMeshRef.current = loadedTsdfMesh;

      if (metaRes && gridBytes) {
        try {
          const cw = await CollisionWorld.fromCompressed(gridBytes, metaRes, boxes);
          let hasEsdf = false;
          if (esdfMeta && esdfBytes) {
            try {
              await cw.attachEsdf(esdfBytes, esdfMeta);
              hasEsdf = cw.hasEsdf;
            } catch {
              hasEsdf = false;
            }
          }
          if (!active) return;
          collisionWorldRef.current = cw;
          setCollisionVersion((v) => v + 1);
          const suffix = hasEsdf ? " · ESDF" : "";
          const meshSuffix = loadedTsdfMesh ? ` · TSDF (${loadedTsdfMesh.triCount.toLocaleString()} tris)` : "";
          setPhysicsBadge(hasEsdf ? "ESDF · TSDF" : "Voxel");
          setCollisionStatus(
            `${cw.solidVoxelsCount.toLocaleString()} voxels · ${boxes.length} boxes${suffix}${meshSuffix}`
          );
          return;
        } catch {
          // fall through to boxes-only
        }
      }
      if (boxes.length > 0) {
        collisionWorldRef.current = CollisionWorld.fromBoxesOnly(boxes);
        setCollisionVersion((v) => v + 1);
        setPhysicsBadge("Boxes");
        setCollisionStatus(`Boxes only (${boxes.length})`);
      } else {
        collisionWorldRef.current = null;
        setCollisionVersion((v) => v + 1);
        setPhysicsBadge(null);
        setCollisionStatus("No collision map");
      }
    };

    getViewerBundle(jobId)
      .then((b) => {
        if (!active) return;
        setHasFrames(b.has_frames);
        setHasReliability(b.has_reliability ?? false);
        setHasFloorPlan(b.has_floor_plan ?? false);
        setHasVideo(b.has_video ?? false);
        setHasHologramPoints(b.has_hologram_points ?? false);
        setBundleEngine(b.engine ?? null);
        if (b.has_floor_plan) {
          getViewerFloorPlanMeta(jobId)
            .then((m) => {
              if (active) setFloorPlanMeta(m);
            })
            .catch(() => {
              if (active) setFloorPlanMeta(null);
            });
        }
        setReflight(null);
        if (b.has_reflight) {
          getViewerReflight(jobId)
            .then((plan) => {
              if (active) setReflight(plan);
            })
            .catch((err) => {
              if (active) toast.push("error", "The re-flight plan could not be loaded", err instanceof Error ? err.message : String(err));
            });
        }
        void loadCollisionAssets({
          hasEsdf: typeof b.has_esdf === "boolean" ? b.has_esdf : null,
          hasTsdfMesh: typeof b.has_tsdf_mesh === "boolean" ? b.has_tsdf_mesh : null,
        });
      })
      .catch(() => {
        if (!active) return;
        setHasFrames(false);
        setHasReliability(false);
        setHasFloorPlan(false);
        setHasVideo(false);
        setHasHologramPoints(false);
        setBundleEngine(null);
        setReflight(null);
        void loadCollisionAssets({ hasEsdf: null, hasTsdfMesh: null });
      });

    setNotes(null);
    getViewerNotes(jobId)
      .then((found) => {
        if (active) setNotes(found);
      })
      .catch((err) => {
        if (active) toast.push("error", "Notes could not be loaded", err instanceof Error ? err.message : String(err));
      });

    return () => {
      active = false;
    };
  }, [jobId, toast]);

  return {
    hasFrames,
    hasReliability,
    hasFloorPlan,
    hasVideo,
    hasHologramPoints,
    bundleEngine,
    floorPlanMeta,
    reflight,
    notes,
    setNotes,
    physicsBadge,
    collisionStatus,
    collisionVersion,
    collisionWorldRef,
    tsdfMeshRef,
  };
}

/** The coloured points of the 3D overview, fetched when it is first opened. */
export function useHologramPoints(jobId: string | undefined, wanted: boolean): ArrayBuffer | null {
  const [points, setPoints] = useState<{ jobId: string; buf: ArrayBuffer } | null>(null);
  const loaded = points !== null && points.jobId === jobId;
  useEffect(() => {
    if (!wanted || !jobId || loaded) return;
    let alive = true;
    getViewerHologramPoints(jobId)
      .then((buf) => {
        if (alive) setPoints({ jobId, buf });
      })
      .catch(() => {
        // Optional: the overview shows the walls without them
      });
    return () => {
      alive = false;
    };
  }, [wanted, jobId, loaded]);
  return loaded ? points.buf : null;
}
