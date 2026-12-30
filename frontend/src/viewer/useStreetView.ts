import { useCallback, useRef, useState } from "react";
import { getNearestViewerFrame, getViewerFrames } from "../api/client";
import type { ViewerFrameItem } from "../api/types";
import { useToast } from "../components/ToastProvider";
import type { Vec3 } from "./cameraMath";

/** The original 360° photo taken closest to a point, and stepping to its neighbours. */
export function useStreetView(jobId: string | undefined) {
  const toast = useToast();
  const [open, setOpen] = useState(false);
  const [frame, setFrame] = useState<ViewerFrameItem | null>(null);
  const [distM, setDistM] = useState(0);
  const [prevId, setPrevId] = useState<string | null>(null);
  const [nextId, setNextId] = useState<string | null>(null);
  const [frames, setFrames] = useState<ViewerFrameItem[]>([]);
  const [rig, setRig] = useState<Record<string, unknown> | null>(null);
  const openRef = useRef(false); // for the animation loop
  openRef.current = open;

  const openAt = useCallback(
    async (pos: Vec3) => {
      if (!jobId) return;
      try {
        const [nearest, allFrames] = await Promise.all([
          getNearestViewerFrame(jobId, pos),
          frames.length > 0 ? Promise.resolve(null) : getViewerFrames(jobId).catch(() => null),
        ]);
        if (allFrames) {
          setFrames(allFrames.frames);
          setRig(allFrames.rig_extrinsics ?? null);
        }
        setFrame(nearest.frame);
        setDistM(nearest.distance_m);
        setPrevId(nearest.prev_frame_id);
        setNextId(nearest.next_frame_id);
        setOpen(true);
      } catch (err) {
        toast.push(
          "error",
          "360° photos unavailable",
          err instanceof Error ? err.message : "This scene has no frames_index.json."
        );
      }
    },
    [jobId, frames.length, toast]
  );

  const step = useCallback(
    (targetId: string) => {
      const idx = frames.findIndex((f) => f.frame_id === targetId);
      if (idx < 0) return;
      setFrame(frames[idx]);
      setDistM(0);
      setPrevId(idx > 0 ? frames[idx - 1].frame_id : null);
      setNextId(idx + 1 < frames.length ? frames[idx + 1].frame_id : null);
    },
    [frames]
  );

  const close = useCallback(() => setOpen(false), []);
  return { open, openRef, frame, distM, prevId, nextId, rig, openAt, step, close };
}
