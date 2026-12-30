import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowLeft,
  Camera,
  Crosshair,
  Eye,
  Film,
  HelpCircle,
  Home,
  Map as MapIcon,
  RefreshCw,
  Ruler,
  StickyNote,
  ShieldCheck,
  X,
} from "lucide-react";
import { Link } from "react-router-dom";
import type { FoveatedMode, ViewerFrameMeta } from "../api/types";

const FOVEA_MODES: Array<{ key: FoveatedMode; label: string }> = [
  { key: "off", label: "OFF" },
  { key: "balanced", label: "BAL" },
  { key: "aggressive", label: "AGG" },
];

/** What a click in the scene does. */
export type ViewerTool = "measure" | "notes" | "reflight";

const TOOLS = [
  { key: "measure", Icon: Ruler, label: "Measure a distance", shortcut: "X" },
  { key: "notes", Icon: StickyNote, label: "Notes", shortcut: "N" },
] as const;

export interface FoveatedHudProps {
  jobId: string;
  datasetName?: string;
  connected: boolean;
  fallbackActive: boolean;
  meta: ViewerFrameMeta | null;
  gaussianCount?: number;
  foveatedMode: FoveatedMode;
  debugRing: boolean;
  gazeFollow: boolean;
  reliability: boolean;
  tool: ViewerTool | null;
  hasReliability: boolean;
  /** The browser draws the scene: the server's focus modes and reliability colours do not apply. */
  browserDrawn?: boolean;
  hasFloorPlan: boolean;
  hasReflight: boolean;
  videoUrl?: string | null;
  resPreset: "720p" | "1080p";
  showHelp: boolean;
  onFoveatedModeChange: (mode: FoveatedMode) => void;
  onToggleDebugRing: () => void;
  onToggleGazeFollow: () => void;
  onToggleReliability: () => void;
  onOpenFloorPlan: () => void;
  onToggleTool: (tool: ViewerTool) => void;
  onToggleResPreset: () => void;
  onSnapshot: () => void;
  onToggleHelp: () => void;
}

// The colours of d2m.gs.reliability.colours
const RELIABILITY_COLOURS: Array<[string, string]> = [
  ["#1abf59", "Matches the photos"],
  ["#fad933", "Partly blurred or different"],
  ["#e6261f", "Does not match the photos"],
  ["#8c59d9", "Filmed fewer than 3 times"],
];

const SHORTCUTS: Array<[string, string]> = [
  ["WASD / Q E", "Fly freely (Shift to sprint)"],
  ["Drag / Wheel", "Look around / dolly forward-back"],
  ["Space", "Play / Pause flight recording"],
  ["C / O / R", "Chase / Overview / Back to the closest point of the flight path"],
  ["L / M", "Show the route line / 3D overview"],
  ["F / G", "Change the focus mode / show its rings"],
  ["N", "Show the notes and add one by a click"],
  ["X", "Measure the distance between two clicks"],
  ["T", "Show how far each part can be trusted"],
  ["Simulator", "Space climbs, Ctrl or F descends, B stops, X restarts, H flies home, C camera, V photo, Tab setup"],
  ["Esc / ?", "Close / show this help"],
];

export function FoveatedHud({
  jobId,
  datasetName,
  connected,
  fallbackActive,
  meta,
  gaussianCount,
  foveatedMode,
  debugRing,
  gazeFollow,
  reliability,
  tool,
  hasReliability,
  browserDrawn = false,
  hasFloorPlan,
  hasReflight,
  videoUrl,
  resPreset,
  showHelp,
  onFoveatedModeChange,
  onToggleDebugRing,
  onToggleGazeFollow,
  onToggleReliability,
  onOpenFloorPlan,
  onToggleTool,
  onToggleResPreset,
  onSnapshot,
  onToggleHelp,
}: FoveatedHudProps) {
  return (
    <>
      {/* Top-left scene & back bar */}
      <div className="pointer-events-auto fixed left-4 top-4 z-30 flex items-center gap-2">
        <Link
          to={`/jobs/${encodeURIComponent(jobId)}`}
          className="glass-pill inline-flex h-10 items-center gap-1.5 rounded-xl px-3 text-xs font-medium text-[#f1efe9] transition hover:border-white/25"
          title="Back to job report"
        >
          <ArrowLeft className="h-4 w-4" />
          <span className="hidden sm:inline">Report</span>
        </Link>
        <Link
          to="/"
          className="glass-pill inline-flex h-10 w-10 items-center justify-center rounded-xl text-[#9aa0a8] transition hover:border-white/25 hover:text-white"
          title="Home / Datasets"
          aria-label="Home"
        >
          <Home className="h-4 w-4" />
        </Link>
        <div className="glass-pill flex h-10 items-center gap-2.5 rounded-xl px-3.5">
          <span
            className={`h-2 w-2 rounded-full ${
              fallbackActive
                ? "bg-amber-400"
                : connected
                  ? "animate-pulse bg-emerald-400"
                  : "bg-rose-400"
            }`}
          />
          <div className="min-w-0 leading-tight">
            <p className="mono-num truncate text-xs font-semibold text-[#f1efe9]">{jobId}</p>
            {datasetName && (
              <p className="hidden max-w-[180px] truncate text-[10px] text-[#9aa0a8] md:block">
                {datasetName}
              </p>
            )}
          </div>
        </div>
      </div>

      {/* Top-right Foveation & Telemetry HUD */}
      <div className="pointer-events-auto fixed right-4 top-[4.25rem] z-30 flex flex-col items-end gap-2 min-[1500px]:top-4">
        <div className="glass-pill flex flex-wrap items-center justify-end gap-2 rounded-2xl px-3 py-2">
          {/* Foveated segmented toggle */}
          {!browserDrawn && (<>
          <div
            className="flex items-center gap-0.5 rounded-lg border border-white/[0.08] bg-[#0e1014]/75 p-0.5"
            role="group"
            aria-label="Foveated rendering mode"
          >
            {FOVEA_MODES.map((m) => {
              const active = foveatedMode === m.key;
              return (
                <button
                  key={m.key}
                  type="button"
                  onClick={() => onFoveatedModeChange(m.key)}
                  aria-pressed={active}
                  className={`relative rounded-md px-2 py-1 text-[10px] font-bold tracking-wider transition-colors ${
                    active ? "text-[#14120c]" : "text-[#9aa0a8] hover:text-white"
                  }`}
                  title={`Foveated mode: ${m.key} (F)`}
                >
                  {active && (
                    <motion.span
                      layoutId="fovea-pill"
                      transition={{ type: "spring", stiffness: 460, damping: 32 }}
                      className="absolute inset-0 rounded-md bg-[#f2c230]"
                    />
                  )}
                  <span className="relative z-10">{m.label}</span>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onToggleDebugRing}
            aria-pressed={debugRing}
            className={`inline-flex h-7 w-7 items-center justify-center rounded-lg border transition ${
              debugRing
                ? "border-[#f2c230]/60 bg-[#f2c230]/20 text-[#f2c230]"
                : "border-white/10 bg-white/[0.04] text-[#9aa0a8] hover:text-white"
            }`}
            title="Toggle foveal debug ring (G)"
            aria-label="Toggle debug ring"
          >
            <Eye className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={onToggleGazeFollow}
            aria-pressed={gazeFollow}
            className={`inline-flex h-7 w-7 items-center justify-center rounded-lg border transition ${
              gazeFollow
                ? "border-sky-400/60 bg-sky-400/20 text-sky-300"
                : "border-white/10 bg-white/[0.04] text-[#9aa0a8] hover:text-white"
            }`}
            title="Follow cursor gaze with fovea"
            aria-label="Toggle cursor gaze tracking"
          >
            <Crosshair className="h-3.5 w-3.5" />
          </button>
          </>)}

          {TOOLS.map(({ key, Icon, label, shortcut }) => (
            <button
              key={key}
              type="button"
              onClick={() => onToggleTool(key)}
              aria-pressed={tool === key}
              className={`inline-flex h-7 w-7 items-center justify-center rounded-lg border transition ${
                tool === key
                  ? "border-[#f2c230]/60 bg-[#f2c230]/20 text-[#f2c230]"
                  : "border-white/10 bg-white/[0.04] text-[#9aa0a8] hover:text-white"
              }`}
              title={`${label} (${shortcut})`}
              aria-label={label}
            >
              <Icon className="h-3.5 w-3.5" />
            </button>
          ))}

          <button
            type="button"
            onClick={onToggleReliability}
            disabled={!hasReliability}
            aria-pressed={reliability}
            className={`inline-flex h-7 w-7 items-center justify-center rounded-lg border transition disabled:cursor-not-allowed disabled:opacity-35 ${
              reliability
                ? "border-emerald-400/60 bg-emerald-400/20 text-emerald-300"
                : "border-white/10 bg-white/[0.04] text-[#9aa0a8] hover:text-white"
            }`}
            title={hasReliability ? "Reliability map (T)" : browserDrawn ? "The reliability map needs an NVIDIA card" : "This model has no reliability map"}
            aria-label="Toggle reliability map"
          >
            <ShieldCheck className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={onOpenFloorPlan}
            disabled={!hasFloorPlan}
            className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-white/10 bg-white/[0.04] text-[#9aa0a8] transition hover:text-white disabled:cursor-not-allowed disabled:opacity-35"
            title={hasFloorPlan ? "Floor plan" : "This model has no floor plan"}
            aria-label="Open floor plan"
          >
            <MapIcon className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={() => onToggleTool("reflight")}
            disabled={!hasReflight}
            aria-pressed={tool === "reflight"}
            className={`inline-flex h-7 w-7 items-center justify-center rounded-lg border transition disabled:cursor-not-allowed disabled:opacity-35 ${
              tool === "reflight"
                ? "border-[#f2c230]/60 bg-[#f2c230]/20 text-[#f2c230]"
                : "border-white/10 bg-white/[0.04] text-[#9aa0a8] hover:text-white"
            }`}
            title={hasReflight ? "Where to fly again" : "This model has no re-flight plan"}
            aria-label="Where to fly again"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>

          {videoUrl && (
            <a
              href={videoUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-white/10 bg-white/[0.04] text-[#9aa0a8] transition hover:text-white"
              title="Fly-through video"
              aria-label="Open the fly-through video"
            >
              <Film className="h-3.5 w-3.5" />
            </a>
          )}

          <button
            type="button"
            onClick={onToggleResPreset}
            className="mono-num h-7 rounded-lg border border-white/10 bg-white/[0.04] px-2 text-[10px] font-semibold text-[#e2e8f0] transition hover:border-white/25"
            title="Toggle render resolution"
          >
            {resPreset}
          </button>

          <button
            type="button"
            onClick={onSnapshot}
            className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-white/10 bg-white/[0.04] text-[#cbd5e1] transition hover:border-[#f2c230]/50 hover:text-[#f2c230]"
            title="Download JPEG snapshot"
            aria-label="Capture snapshot"
          >
            <Camera className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={onToggleHelp}
            className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-white/10 bg-white/[0.04] text-[#9aa0a8] transition hover:text-white"
            title="Keyboard shortcuts (?)"
            aria-label="Show keyboard shortcuts"
          >
            <HelpCircle className="h-3.5 w-3.5" />
          </button>
        </div>

        {reliability && (
          <ul aria-label="Reliability colours" className="glass-pill space-y-1 rounded-xl px-3 py-2 text-[11px] text-[#e2e8f0]">
            {RELIABILITY_COLOURS.map(([colour, text]) => (
              <li key={text} className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: colour }} />
                {text}
              </li>
            ))}
          </ul>
        )}

        {/* Live telemetry strip */}
        {meta && !fallbackActive && (
          <div className="glass-pill mono-num flex items-center gap-3 rounded-xl px-3 py-1.5 text-[11px]">
            {browserDrawn && <span className="text-emerald-300">Drawn by this computer's browser</span>}
            {!browserDrawn && (<>
            <span className="font-semibold text-emerald-300">
              {meta.fps_gpu_est.toFixed(0)} FPS
            </span>
            <span className="text-[#9aa0a8]">
              GPU {meta.gpu_ms.toFixed(1)} ms
            </span>
            <span className="hidden text-[#9aa0a8] sm:inline">
              ENC {meta.encode_ms.toFixed(1)} ms
            </span>
            <span className="text-[#f2c230]">{meta.vram_mb.toFixed(0)} MB</span>
            </>)}
            {typeof gaussianCount === "number" && (
              <span className="hidden text-[#cbd5e1] md:inline">
                {(gaussianCount / 1000).toFixed(0)}k GS
              </span>
            )}
          </div>
        )}
      </div>

      {/* Keyboard shortcuts modal */}
      <AnimatePresence>
        {showHelp && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onToggleHelp}
            className="pointer-events-auto fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-sm"
            role="dialog"
            aria-modal="true"
            aria-label="Keyboard shortcuts"
          >
            <motion.div
              initial={{ scale: 0.94, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.95, opacity: 0 }}
              onClick={(e) => e.stopPropagation()}
              className="glass-panel w-full max-w-md rounded-2xl p-6"
            >
              <div className="flex items-center justify-between border-b border-white/10 pb-3">
                <h2 className="font-display text-lg font-bold text-[#f1efe9]">
                  Viewer Shortcuts
                </h2>
                <button
                  type="button"
                  onClick={onToggleHelp}
                  className="rounded-lg p-1 text-[#9aa0a8] hover:bg-white/10 hover:text-white"
                  aria-label="Close shortcuts"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <dl className="mt-4 space-y-2.5 text-xs">
                {SHORTCUTS.map(([keys, desc]) => (
                  <div key={keys} className="flex items-center justify-between gap-4">
                    <dt className="mono-num rounded-md border border-white/15 bg-white/[0.06] px-2 py-1 text-[11px] font-semibold text-[#f2c230]">
                      {keys}
                    </dt>
                    <dd className="text-right text-[#cbd5e1]">{desc}</dd>
                  </div>
                ))}
              </dl>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}
