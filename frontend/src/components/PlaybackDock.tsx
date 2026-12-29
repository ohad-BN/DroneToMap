import { motion } from "framer-motion";
import {
  Camera,
  Map,
  Pause,
  Play,
  Repeat,
  Rewind,
  RotateCcw,
  Route,
} from "lucide-react";
import type { CameraMode } from "../api/types";

export const SPEED_OPTIONS = [0.25, 0.5, 1, 2, 4] as const;

function formatClock(seconds: number): string {
  const s = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const mins = Math.floor(s / 60);
  const rem = (s % 60).toFixed(1).padStart(4, "0");
  return `${mins}:${rem}`;
}

export interface PlaybackDockProps {
  tS: number;
  tStart: number;
  tEnd: number;
  distanceM: number;
  totalLengthM: number;
  playing: boolean;
  reverse: boolean;
  speed: number;
  loop: boolean;
  cameraMode: CameraMode;
  showRoute: boolean;
  showMap3D: boolean;
  hasFrames?: boolean;
  onTogglePlay: () => void;
  onPlayForward: () => void;
  onPlayReverse: () => void;
  onSpeedChange: (speed: number) => void;
  onToggleLoop: () => void;
  onScrub: (tS: number) => void;
  onCameraModeChange: (mode: CameraMode) => void;
  onReset: () => void;
  onToggleRoute: () => void;
  onToggleMap3D: () => void;
  onInspect360?: () => void;
}

const CAMERA_MODES: Array<{ key: CameraMode; label: string; hint?: string }> = [
  { key: "fpv", label: "FPV" },
  { key: "chase", label: "Chase", hint: "C" },
  { key: "overview", label: "Overview", hint: "O" },
  { key: "free", label: "Free" },
];

export function PlaybackDock({
  tS,
  tStart,
  tEnd,
  distanceM,
  totalLengthM,
  playing,
  reverse,
  speed,
  loop,
  cameraMode,
  showRoute,
  showMap3D,
  hasFrames = false,
  onTogglePlay,
  onPlayForward,
  onPlayReverse,
  onSpeedChange,
  onToggleLoop,
  onScrub,
  onCameraModeChange,
  onReset,
  onToggleRoute,
  onToggleMap3D,
  onInspect360,
}: PlaybackDockProps) {
  const elapsed = Math.max(0, tS - tStart);
  const duration = Math.max(0, tEnd - tStart);

  return (
    <motion.section
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ type: "spring", stiffness: 360, damping: 32 }}
      aria-label="Flight playback controls"
      className="glass-panel pointer-events-auto fixed bottom-4 left-1/2 z-30 w-[min(920px,calc(100vw-24px))] -translate-x-1/2 rounded-2xl px-4 py-3 sm:px-5"
    >
      {/* Timeline scrubber */}
      <div className="flex items-center gap-3">
        <span className="mono-num w-12 shrink-0 text-[11px] text-[#f1efe9]">
          {formatClock(elapsed)}
        </span>
        <input
          type="range"
          aria-label="Flight timeline scrubber"
          min={tStart}
          max={Math.max(tEnd, tStart + 0.01)}
          step={0.02}
          value={Math.min(Math.max(tS, tStart), Math.max(tEnd, tStart + 0.01))}
          onChange={(e) => onScrub(Number(e.target.value))}
          className="h-1.5 flex-1 cursor-pointer appearance-none rounded-full bg-white/15 accent-[#f2c230]"
        />
        <span className="mono-num w-12 shrink-0 text-right text-[11px] text-[#9aa0a8]">
          {formatClock(duration)}
        </span>
      </div>

      {/* Controls row */}
      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2.5">
        {/* Transport */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onPlayReverse}
            aria-label="Play backward"
            aria-pressed={playing && reverse}
            className={`inline-flex h-8 w-8 items-center justify-center rounded-lg border transition ${
              playing && reverse
                ? "border-[#f2c230] bg-[#f2c230]/20 text-[#f2c230]"
                : "border-white/10 bg-white/[0.04] text-[#cbd5e1] hover:border-white/25 hover:text-white"
            }`}
            title="Play backward (reverse)"
          >
            <Rewind className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={onTogglePlay}
            aria-label={playing ? "Pause playback" : "Play playback"}
            className="accent-ring inline-flex h-9 w-9 items-center justify-center rounded-xl bg-[#f2c230] text-[#14120c] shadow-[0_0_16px_rgba(242,194,48,0.3)] transition hover:brightness-105 active:scale-95"
            title="Play / Pause (Space)"
          >
            {playing ? (
              <Pause className="h-4 w-4 fill-current" />
            ) : (
              <Play className="ml-0.5 h-4 w-4 fill-current" />
            )}
          </button>

          <button
            type="button"
            onClick={onPlayForward}
            aria-label="Play forward"
            aria-pressed={playing && !reverse}
            className={`inline-flex h-8 w-8 items-center justify-center rounded-lg border transition ${
              playing && !reverse
                ? "border-[#f2c230] bg-[#f2c230]/20 text-[#f2c230]"
                : "border-white/10 bg-white/[0.04] text-[#cbd5e1] hover:border-white/25 hover:text-white"
            }`}
            title="Play forward"
          >
            <Play className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={onToggleLoop}
            aria-label="Toggle loop"
            aria-pressed={loop}
            className={`inline-flex h-8 w-8 items-center justify-center rounded-lg border transition ${
              loop
                ? "border-sky-400/50 bg-sky-400/15 text-sky-300"
                : "border-white/10 bg-white/[0.04] text-[#6f7680] hover:text-white"
            }`}
            title="Loop playback"
          >
            <Repeat className="h-3.5 w-3.5" />
          </button>

          <span className="mono-num ml-1 hidden text-[11px] text-[#9aa0a8] xl:inline">
            {distanceM.toFixed(1)} / {totalLengthM.toFixed(1)} m
          </span>
        </div>

        {/* Speed pills */}
        <div
          className="flex items-center gap-0.5 rounded-xl border border-white/[0.08] bg-[#0e1014]/70 p-0.5"
          role="group"
          aria-label="Playback speed"
        >
          {SPEED_OPTIONS.map((sp) => {
            const active = speed === sp;
            return (
              <button
                key={sp}
                type="button"
                onClick={() => onSpeedChange(sp)}
                aria-pressed={active}
                className={`mono-num rounded-lg px-2 py-1 text-[11px] font-medium transition ${
                  active
                    ? "bg-white/15 text-[#f2c230]"
                    : "text-[#9aa0a8] hover:text-white"
                }`}
              >
                {sp}×
              </button>
            );
          })}
        </div>

        {/* Camera modes */}
        <div
          className="flex items-center gap-0.5 rounded-xl border border-white/[0.08] bg-[#0e1014]/70 p-0.5"
          role="group"
          aria-label="Camera mode"
        >
          {CAMERA_MODES.map((m) => {
            const active = cameraMode === m.key;
            return (
              <button
                key={m.key}
                type="button"
                onClick={() => onCameraModeChange(m.key)}
                aria-pressed={active}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                  active
                    ? "bg-[#f2c230] text-[#14120c]"
                    : "text-[#9aa0a8] hover:text-white"
                }`}
                title={m.hint ? `${m.label} (${m.hint})` : m.label}
              >
                {m.label}
              </button>
            );
          })}
        </div>

        {/* Utility toggles */}
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onReset}
            aria-label="Reset camera to flight path"
            className="inline-flex h-8 items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 text-[11px] font-medium text-[#cbd5e1] transition hover:border-white/25 hover:text-white"
            title="Reset to start of flight path (R)"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Reset</span>
          </button>
          <button
            type="button"
            onClick={onToggleRoute}
            aria-label="Toggle route line"
            aria-pressed={showRoute}
            className={`inline-flex h-8 items-center gap-1 rounded-lg border px-2.5 text-[11px] font-medium transition ${
              showRoute
                ? "border-[#f2c230]/50 bg-[#f2c230]/15 text-[#f2c230]"
                : "border-white/10 bg-white/[0.04] text-[#9aa0a8] hover:text-white"
            }`}
            title="Show / hide 3D flight route line (L)"
          >
            <Route className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Path</span>
          </button>
          <button
            type="button"
            onClick={onToggleMap3D}
            aria-label="Toggle 3D flight map"
            aria-pressed={showMap3D}
            className={`inline-flex h-8 items-center gap-1 rounded-lg border px-2.5 text-[11px] font-medium transition ${
              showMap3D
                ? "border-sky-400/50 bg-sky-400/15 text-sky-300"
                : "border-white/10 bg-white/[0.04] text-[#9aa0a8] hover:text-white"
            }`}
            title="Toggle Three.js 3D Flight Map (M)"
          >
            <Map className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Map</span>
          </button>
          {hasFrames && onInspect360 && (
            <button
              type="button"
              onClick={onInspect360}
              aria-label="Inspect real 360 footage"
              className="inline-flex h-8 items-center gap-1 rounded-lg border border-cyan-400/45 bg-cyan-500/15 px-2.5 text-[11px] font-medium text-cyan-200 transition hover:bg-cyan-500/25"
              title="Pause & View Real 360° Footage (V)"
            >
              <Camera className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">360°</span>
            </button>
          )}
        </div>
      </div>
    </motion.section>
  );
}
