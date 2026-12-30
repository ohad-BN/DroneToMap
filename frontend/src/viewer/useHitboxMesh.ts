import { useEffect, useRef, useState, type MutableRefObject } from "react";
import type { CollisionWorld } from "./collisionWorld";
import {
  DEFAULT_HITBOX_VISIBILITY,
  type HitboxRenderStyle,
  type HitboxScope,
  type HitboxVisibility,
} from "./hitboxShaders";
import type { SimOverlay3D } from "./simOverlay3d";
import type { TsdfSurfaceMesh } from "./tsdfMeshLoader";
import { buildGreedyVoxelMeshFromGrid, type GreedyMeshResult } from "./voxelMesher";

interface HitboxMeshInputs {
  jobId: string | undefined;
  showHitboxes: boolean;
  /** The 3D overview draws its walls from the voxels, also when there is a smooth mesh. */
  showMap3D: boolean;
  collisionVersion: number;
  collisionWorldRef: MutableRefObject<CollisionWorld | null>;
  tsdfMeshRef: MutableRefObject<TsdfSurfaceMesh | null>;
  overlay3dRef: MutableRefObject<SimOverlay3D | null>;
  dirtyRef: MutableRefObject<boolean>;
}

/** The outlines of walls and objects: their settings, and their mesh, built only once somebody looks. */
export function useHitboxMesh(inputs: HitboxMeshInputs) {
  const { jobId, showHitboxes, showMap3D, collisionVersion, collisionWorldRef, tsdfMeshRef, overlay3dRef, dirtyRef } = inputs;
  const [visibility, setVisibility] = useState<HitboxVisibility>(DEFAULT_HITBOX_VISIBILITY);
  const [style, setStyle] = useState<HitboxRenderStyle>("outline");
  const [scope, setScope] = useState<HitboxScope>("local");
  const [meshStats, setMeshStats] = useState<{ mergedTris: number; reductionPct: number } | null>(null);
  const greedyMeshRef = useRef<GreedyMeshResult | null>(null);
  const meshBuiltVersionRef = useRef(-1);
  // For the animation loop
  const lookRef = useRef({ show: showHitboxes, visibility, style, scope });
  lookRef.current = { show: showHitboxes, visibility, style, scope };

  useEffect(() => {
    meshBuiltVersionRef.current = -1;
    greedyMeshRef.current = null;
    setMeshStats(null);
  }, [jobId]);

  useEffect(() => {
    const cw = collisionWorldRef.current;
    if ((!showHitboxes && !showMap3D) || !cw) return;
    if (meshBuiltVersionRef.current === collisionVersion) {
      if (tsdfMeshRef.current) {
        overlay3dRef.current?.setTsdfSurfaceMesh(tsdfMeshRef.current, cw.boxes);
      } else {
        overlay3dRef.current?.setHitboxGeometry(greedyMeshRef.current, cw.boxes);
      }
      return;
    }
    if (tsdfMeshRef.current) {
      setMeshStats({
        mergedTris: tsdfMeshRef.current.triCount,
        reductionPct: 0,
      });
      overlay3dRef.current?.setTsdfSurfaceMesh(tsdfMeshRef.current, cw.boxes);
      dirtyRef.current = true;
      // Only build greedy voxel mesh if 3D Hologram Overview needs it
      if (!showMap3D) return;
    }
    meshBuiltVersionRef.current = collisionVersion;
    greedyMeshRef.current = null;
    const rawGrid = cw.getRawGrid();
    if (rawGrid.length === 0 || cw.solidVoxelsCount === 0) {
      greedyMeshRef.current = null;
      if (!tsdfMeshRef.current) {
        setMeshStats(null);
        overlay3dRef.current?.setHitboxGeometry(null, cw.boxes);
      }
      return;
    }

    let cancelled = false;
    const cancel = () => {
      cancelled = true;
      if (!greedyMeshRef.current) meshBuiltVersionRef.current = -1; // closed before it was ready: build it next time
    };
    const input = {
      grid: rawGrid,
      dims: cw.dims,
      origin: cw.origin,
      voxelM: cw.voxelM,
    };

    const applyMesh = (res: GreedyMeshResult) => {
      if (cancelled) return;
      greedyMeshRef.current = res;
      if (!tsdfMeshRef.current) {
        setMeshStats({
          mergedTris: res.mergedTris,
          reductionPct: res.reductionPct,
        });
        overlay3dRef.current?.setHitboxGeometry(res, cw.boxes);
      }
      dirtyRef.current = true;
    };

    try {
      const worker = new Worker(
        new URL("./voxelMesher.worker.ts", import.meta.url),
        { type: "module" }
      );
      worker.onmessage = (ev: MessageEvent<GreedyMeshResult>) => {
        applyMesh(ev.data);
        worker.terminate();
      };
      worker.onerror = () => {
        worker.terminate();
        applyMesh(buildGreedyVoxelMeshFromGrid(input));
      };
      worker.postMessage(input);
      return () => {
        cancel();
        worker.terminate();
      };
    } catch {
      applyMesh(buildGreedyVoxelMeshFromGrid(input));
      return cancel;
    }
  }, [showHitboxes, showMap3D, collisionVersion, collisionWorldRef, tsdfMeshRef, overlay3dRef, dirtyRef]);

  useEffect(() => {
    dirtyRef.current = true;
  }, [showHitboxes, visibility, style, scope, dirtyRef]);

  return { visibility, setVisibility, style, setStyle, scope, setScope, meshStats, greedyMeshRef, lookRef };
}
