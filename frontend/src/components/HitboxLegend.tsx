import type { HitboxRenderStyle, HitboxScope, HitboxVisibility } from "../viewer/hitboxShaders";

export interface HitboxLegendProps {
  visible: boolean;
  visibility: HitboxVisibility;
  style: HitboxRenderStyle;
  scope: HitboxScope;
  reductionPct?: number | null;
  mergedTris?: number | null;
  onVisibilityChange: (next: HitboxVisibility) => void;
  onStyleChange: (next: HitboxRenderStyle) => void;
  onScopeChange: (next: HitboxScope) => void;
}

const STYLES: Array<{ key: HitboxRenderStyle; label: string; title: string }> = [
  {
    key: "outline",
    label: "Outline",
    title: "Only visible front outlines — hidden objects stay occluded",
  },
  {
    key: "solid",
    label: "Solid",
    title: "Translucent solid debug fill with occluded crease outlines",
  },
];

export function HitboxLegend({
  visible,
  visibility,
  style,
  scope,
  reductionPct,
  mergedTris,
  onVisibilityChange,
  onStyleChange,
  onScopeChange,
}: HitboxLegendProps) {
  if (!visible) return null;

  return (
    <div
      aria-label="Hitbox visualization controls"
      className="pointer-events-auto fixed bottom-20 left-1/2 z-30 flex -translate-x-1/2 flex-wrap items-center gap-2 rounded-xl border border-white/15 bg-zinc-950/90 px-3 py-1.5 font-mono text-[10px] text-zinc-200 shadow-2xl backdrop-blur-md"
    >
      {/* Semantic layer toggles */}
      <div className="flex items-center gap-1" role="group" aria-label="Hitbox layers">
        <button
          type="button"
          onClick={() => onVisibilityChange({ ...visibility, walls: !visibility.walls })}
          aria-pressed={visibility.walls}
          className={`flex items-center gap-1 rounded border px-2 py-0.5 transition ${
            visibility.walls
              ? "border-cyan-400/60 bg-cyan-500/20 text-cyan-200"
              : "border-white/10 bg-white/5 text-zinc-400"
          }`}
        >
          <span className="h-2 w-2 rounded-full bg-cyan-400" />
          Walls
        </button>
        <button
          type="button"
          onClick={() => onVisibilityChange({ ...visibility, floorCeil: !visibility.floorCeil })}
          aria-pressed={visibility.floorCeil}
          className={`flex items-center gap-1 rounded border px-2 py-0.5 transition ${
            visibility.floorCeil
              ? "border-indigo-400/60 bg-indigo-500/20 text-indigo-200"
              : "border-white/10 bg-white/5 text-zinc-400"
          }`}
        >
          <span className="h-2 w-2 rounded-full bg-indigo-400" />
          Floor/Ceil
        </button>
        <button
          type="button"
          onClick={() => onVisibilityChange({ ...visibility, boxes: !visibility.boxes })}
          aria-pressed={visibility.boxes}
          className={`flex items-center gap-1 rounded border px-2 py-0.5 transition ${
            visibility.boxes
              ? "border-amber-400/60 bg-amber-500/20 text-amber-200"
              : "border-white/10 bg-white/5 text-zinc-400"
          }`}
        >
          <span className="h-2 w-2 rounded-full bg-amber-400" />
          Boxes
        </button>
      </div>

      <span className="h-4 w-px bg-white/15" />

      {/* Render style */}
      <div className="flex items-center gap-0.5 rounded border border-white/10 bg-black/40 p-0.5" role="group" aria-label="Hitbox render style">
        {STYLES.map((s) => (
          <button
            key={s.key}
            type="button"
            onClick={() => onStyleChange(s.key)}
            aria-pressed={style === s.key}
            title={s.title}
            className={`rounded px-1.5 py-0.5 transition ${
              style === s.key
                ? "bg-[#f2c230] font-bold text-[#14120c]"
                : "text-zinc-400 hover:text-white"
            }`}
          >
            {s.label}
          </button>
        ))}
      </div>

      <span className="h-4 w-px bg-white/15" />

      {/* Scope toggle */}
      <button
        type="button"
        onClick={() => onScopeChange(scope === "local" ? "full" : "local")}
        className="rounded border border-white/15 bg-white/5 px-2 py-0.5 text-zinc-200 hover:bg-white/10"
        title="Toggle local bubble fade around drone vs full scene"
      >
        {scope === "local" ? "Local" : "Full"}
      </button>

      {typeof reductionPct === "number" && typeof mergedTris === "number" && mergedTris > 0 && (
        <span
          className="hidden text-[9px] text-zinc-400 sm:inline"
          title="Greedy mesh polygon reduction vs naive voxel cubes"
        >
          {mergedTris.toLocaleString()} tris ({reductionPct.toFixed(0)}% ↓)
        </span>
      )}
    </div>
  );
}
