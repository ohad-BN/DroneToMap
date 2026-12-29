import { CircleDot, Play, Plus, RotateCw, Save, Trash2, Undo2, X } from "lucide-react";
import type { CourseAssetType } from "../api/types";

export interface BuilderToolbarProps {
  open: boolean;
  assetType: CourseAssetType;
  gateCount: number;
  selectedIdx: number;
  saving: boolean;
  onSelectAssetType: (t: CourseAssetType) => void;
  onPlaceAsset: () => void;
  onUndo: () => void;
  onDeleteSelected: () => void;
  onRotateSelected: (deltaRad: number) => void;
  onResizeSelected: (deltaM: number) => void;
  onClear: () => void;
  onSave: () => void;
  onPlayRace: () => void;
  onClose: () => void;
}

const ASSETS: Array<{ key: CourseAssetType; label: string }> = [
  { key: "yellow_ring", label: "Yellow Ring" },
  { key: "boost_ring", label: "Boost Ring" },
  { key: "pylon", label: "Pylon" },
];

export function BuilderToolbar({
  open,
  assetType,
  gateCount,
  selectedIdx,
  saving,
  onSelectAssetType,
  onPlaceAsset,
  onUndo,
  onDeleteSelected,
  onRotateSelected,
  onResizeSelected,
  onClear,
  onSave,
  onPlayRace,
  onClose,
}: BuilderToolbarProps) {
  if (!open) return null;

  return (
    <div
      aria-label="Course Builder Toolbar"
      className="pointer-events-auto fixed bottom-4 left-1/2 z-30 flex -translate-x-1/2 flex-wrap items-center gap-2 rounded-2xl border border-yellow-400/40 bg-zinc-950/90 px-3.5 py-2.5 text-xs text-zinc-100 shadow-2xl backdrop-blur-md"
    >
      <div className="flex items-center gap-1 rounded-lg border border-white/10 bg-black/40 p-0.5">
        {ASSETS.map((a) => (
          <button
            key={a.key}
            type="button"
            onClick={() => onSelectAssetType(a.key)}
            className={`flex items-center gap-1 rounded-md px-2 py-1 font-mono text-[11px] transition ${
              assetType === a.key
                ? "bg-yellow-400 font-semibold text-zinc-950"
                : "text-zinc-300 hover:bg-white/10"
            }`}
          >
            <CircleDot className="h-3 w-3" />
            {a.label}
          </button>
        ))}
      </div>

      <button
        type="button"
        onClick={onPlaceAsset}
        className="flex items-center gap-1 rounded-lg bg-yellow-400 px-3 py-1.5 font-mono text-[11px] font-bold text-zinc-950 hover:bg-yellow-300"
        title="Place selected asset 2m ahead (P)"
      >
        <Plus className="h-3.5 w-3.5" />
        Place (P)
      </button>

      <button
        type="button"
        onClick={onUndo}
        disabled={gateCount === 0}
        className="flex items-center gap-1 rounded-lg border border-white/15 bg-white/5 px-2 py-1.5 font-mono text-[11px] disabled:opacity-40 hover:bg-white/10"
        title="Undo last ring"
      >
        <Undo2 className="h-3.5 w-3.5" />
      </button>

      {selectedIdx >= 0 && gateCount > 0 && (
        <>
          <button
            type="button"
            onClick={() => onRotateSelected(Math.PI / 12)}
            className="flex items-center gap-1 rounded-lg border border-white/15 bg-white/5 px-2 py-1.5 font-mono text-[11px] hover:bg-white/10"
            title="Rotate selected ring +15°"
          >
            <RotateCw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => onResizeSelected(-0.2)}
            className="rounded-lg border border-white/15 bg-white/5 px-2 py-1.5 font-mono text-[11px] hover:bg-white/10"
            title="Shrink ring radius"
          >
            R-
          </button>
          <button
            type="button"
            onClick={() => onResizeSelected(0.2)}
            className="rounded-lg border border-white/15 bg-white/5 px-2 py-1.5 font-mono text-[11px] hover:bg-white/10"
            title="Expand ring radius"
          >
            R+
          </button>
          <button
            type="button"
            onClick={onDeleteSelected}
            className="rounded-lg border border-rose-400/30 bg-rose-500/15 px-2 py-1.5 font-mono text-[11px] text-rose-200 hover:bg-rose-500/25"
            title="Delete selected ring"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
        </>
      )}

      <button
        type="button"
        onClick={onClear}
        disabled={gateCount === 0}
        className="rounded-lg border border-white/15 bg-white/5 px-2.5 py-1.5 font-mono text-[11px] disabled:opacity-40 hover:bg-white/10"
      >
        Clear ({gateCount})
      </button>

      <button
        type="button"
        onClick={onSave}
        disabled={saving || gateCount === 0}
        className="flex items-center gap-1 rounded-lg border border-emerald-400/50 bg-emerald-500/20 px-3 py-1.5 font-mono text-[11px] font-semibold text-emerald-200 disabled:opacity-40 hover:bg-emerald-500/30"
      >
        <Save className="h-3.5 w-3.5" />
        {saving ? "Saving..." : "Save"}
      </button>

      <button
        type="button"
        onClick={onPlayRace}
        disabled={gateCount < 2}
        className="flex items-center gap-1 rounded-lg bg-cyan-400 px-3 py-1.5 font-mono text-[11px] font-bold text-zinc-950 disabled:opacity-40 hover:bg-cyan-300"
      >
        <Play className="h-3.5 w-3.5" />
        Play Race
      </button>

      <button
        type="button"
        onClick={onClose}
        className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/10 hover:text-white"
        title="Exit Builder"
      >
        <X className="h-4 w-4" />
      </button>
    </div>
  );
}
