import { useState } from "react";
import { AlertTriangle, ChevronDown, ChevronUp, RotateCcw, ShieldAlert } from "lucide-react";
import type { CrashEvent, CrashSnapshot } from "../viewer/crashTracker";

export interface CrashBadgeProps {
  snapshot: CrashSnapshot;
  ignoreGentleLanding: boolean;
  onToggleIgnoreGentleLanding: (next: boolean) => void;
  onReset: () => void;
}

function eventLabel(ev: CrashEvent): string {
  if (ev.surfaceClass === "object" && ev.targetLabel) return ev.targetLabel;
  if (ev.surfaceClass === "wall") return "Wall";
  if (ev.surfaceClass === "floor") return "Floor";
  if (ev.surfaceClass === "ceiling") return "Ceiling";
  return "Object";
}

function formatDuration(ms: number): string {
  if (ms < 100) return "";
  return `${(ms / 1000).toFixed(1)}s`;
}

export function CrashBadge({
  snapshot,
  ignoreGentleLanding,
  onToggleIgnoreGentleLanding,
  onReset,
}: CrashBadgeProps) {
  const [open, setOpen] = useState(false);

  const hasCrash = snapshot.crashCount > 0;
  const hasAny = snapshot.totalCount > 0;

  const badgeTone = hasCrash
    ? "border-rose-400/60 bg-rose-500/20 text-rose-200"
    : hasAny
      ? "border-amber-400/60 bg-amber-500/20 text-amber-200"
      : "border-white/15 bg-zinc-950/75 text-zinc-300";

  const recent = snapshot.events.slice(-10).reverse();

  return (
    <div className="pointer-events-auto relative flex flex-col items-end font-mono">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-label="Crash and contact counter"
        className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] backdrop-blur-sm transition hover:brightness-110 ${badgeTone}`}
      >
        {hasCrash ? (
          <ShieldAlert className="h-3.5 w-3.5 text-rose-300" />
        ) : (
          <AlertTriangle className={`h-3.5 w-3.5 ${hasAny ? "text-amber-300" : "text-zinc-500"}`} />
        )}
        <span className="font-bold">CONTACTS {snapshot.totalCount}</span>
        {hasAny && (
          <span className="text-[10px] opacity-85">
            ({snapshot.crashCount}C · {snapshot.touchCount}T)
          </span>
        )}
        {open ? <ChevronUp className="h-3 w-3 opacity-75" /> : <ChevronDown className="h-3 w-3 opacity-75" />}
      </button>

      {open && (
        <div
          role="region"
          aria-label="Impact breakdown and log"
          className="mt-1.5 w-64 rounded-xl border border-white/15 bg-[#15171c]/95 p-3 text-[11px] text-zinc-100 shadow-2xl backdrop-blur-md"
        >
          <div className="mb-2 flex items-center justify-between border-b border-white/10 pb-1.5">
            <span className="font-semibold tracking-wide text-zinc-200">IMPACT LOG</span>
            <button
              type="button"
              onClick={onReset}
              className="flex items-center gap-1 rounded border border-white/15 bg-white/5 px-1.5 py-0.5 text-[10px] text-zinc-300 hover:bg-white/10 hover:text-white"
            >
              <RotateCcw className="h-2.5 w-2.5" />
              <span>Reset</span>
            </button>
          </div>

          <div className="mb-2 grid grid-cols-2 gap-1.5 text-[10px]">
            <div className="flex items-center justify-between rounded bg-white/5 px-2 py-1">
              <span className="text-zinc-400">Walls</span>
              <span className="font-bold text-cyan-300">{snapshot.bySurface.wall}</span>
            </div>
            <div className="flex items-center justify-between rounded bg-white/5 px-2 py-1">
              <span className="text-zinc-400">Objects</span>
              <span className="font-bold text-amber-300">{snapshot.bySurface.object}</span>
            </div>
            <div className="flex items-center justify-between rounded bg-white/5 px-2 py-1">
              <span className="text-zinc-400">Ceiling</span>
              <span className="font-bold text-indigo-300">{snapshot.bySurface.ceiling}</span>
            </div>
            <div className="flex items-center justify-between rounded bg-white/5 px-2 py-1">
              <span className="text-zinc-400">Floor</span>
              <span className="font-bold text-zinc-200">{snapshot.bySurface.floor}</span>
            </div>
          </div>

          <label className="mb-2 flex cursor-pointer items-center justify-between rounded border border-white/10 bg-black/25 px-2 py-1 text-[10px] text-zinc-300">
            <span>Ignore gentle landings</span>
            <input
              type="checkbox"
              checked={ignoreGentleLanding}
              onChange={(e) => onToggleIgnoreGentleLanding(e.target.checked)}
              className="accent-cyan-400"
            />
          </label>

          {recent.length === 0 ? (
            <div className="py-2 text-center text-[10px] text-zinc-500">No contacts recorded</div>
          ) : (
            <ul className="max-h-40 space-y-1 overflow-y-auto pr-0.5 text-[10px]">
              {recent.map((ev) => {
                const dur = formatDuration(ev.durationMs);
                return (
                  <li
                    key={ev.id}
                    className="flex items-center justify-between gap-2 rounded bg-white/[0.04] px-2 py-1"
                  >
                    <div className="flex min-w-0 items-center gap-1.5">
                      <span
                        className={`h-2 w-2 shrink-0 rounded-full ${
                          ev.severity === "crash" ? "bg-rose-400" : "bg-amber-400"
                        }`}
                      />
                      <span className="truncate text-zinc-200">{eventLabel(ev)}</span>
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5 text-zinc-400">
                      {dur && <span>{dur}</span>}
                      <span className={ev.severity === "crash" ? "text-rose-300" : "text-amber-300"}>
                        {ev.peakImpactSpeedMps.toFixed(1)}m/s
                      </span>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
