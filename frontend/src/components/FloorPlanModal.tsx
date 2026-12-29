import { Download, X } from "lucide-react";
import { useEffect } from "react";
import { viewerFloorPlanUrl } from "../api/client";

export interface FloorPlanModalProps {
  jobId: string;
  onClose: () => void;
}

export function FloorPlanModal({ jobId, onClose }: FloorPlanModalProps) {
  const url = viewerFloorPlanUrl(jobId);
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => ev.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Floor plan"
      onClick={onClose}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
    >
      <div onClick={(e) => e.stopPropagation()} className="glass-panel flex max-h-full flex-col rounded-2xl p-4">
        <div className="flex items-center justify-between gap-6 pb-3 text-xs text-[#cbd5e1]">
          <p>Seen from above without the ceiling. Dark: walls. Orange: the flight.</p>
          <div className="flex gap-2">
            <a href={url} download={`${jobId}_floor_plan.png`} aria-label="Download floor plan" className="rounded-lg p-1 hover:bg-white/10">
              <Download className="h-4 w-4" />
            </a>
            <button type="button" onClick={onClose} aria-label="Close floor plan" className="rounded-lg p-1 hover:bg-white/10">
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>
        <img src={url} alt="Floor plan of the scene" className="min-h-0 max-w-full rounded-lg bg-white object-contain" />
      </div>
    </div>
  );
}
