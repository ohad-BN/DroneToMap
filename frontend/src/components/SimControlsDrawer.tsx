import { Gamepad2, Navigation, OctagonAlert, RotateCcw, Sliders, X } from "lucide-react";
import type { CoursePreset, FlightMode, SimCameraView, StickMode } from "../api/types";
import type { GamepadSnapshot, InputConfig } from "../viewer/inputManager";
import type { SimConfig, SimState } from "../viewer/flightPhysics";

export interface SimControlsDrawerProps {
  open: boolean;
  onClose: () => void;
  simState: SimState;
  simCameraView: SimCameraView;
  inputConfig: InputConfig;
  simConfig: SimConfig;
  gamepad: GamepadSnapshot;
  onFlightModeChange: (mode: FlightMode) => void;
  onSimCameraViewChange: (view: SimCameraView) => void;
  onInputConfigChange: (patch: Partial<InputConfig>) => void;
  onSimConfigChange: (patch: Partial<SimConfig>) => void;
  onHoverBrake: () => void;
  onRth: () => void;
  onResetHome: () => void;
  collisionStatus: string;
  showHitboxes: boolean;
  onToggleHitboxes: () => void;
  coursePreset: CoursePreset;
  courseActive: boolean;
  builderMode: boolean;
  showHud: boolean;
  onLoadSavedRace: () => void;
  onCoursePresetChange: (preset: CoursePreset) => void;
  onToggleBuilder: () => void;
  onClearCourse: () => void;
  onStartRace: () => void;
  onToggleHud: () => void;
}

const FLIGHT_MODES: Array<{ key: FlightMode; label: string; desc: string }> = [
  { key: "N", label: "N · Normal", desc: "Auto-hover & level" },
  { key: "S", label: "S · Sport", desc: "Fast + bank tilt" },
  { key: "M", label: "M · Acro", desc: "Full manual rates" },
];

const SIM_VIEWS: Array<{ key: SimCameraView; label: string }> = [
  { key: "fpv", label: "FPV" },
  { key: "chase", label: "Chase" },
  { key: "los", label: "LOS" },
];

const STICK_MODES: Array<{ key: StickMode; label: string }> = [
  { key: "mode2", label: "Mode 2 (Std)" },
  { key: "mode1", label: "Mode 1" },
  { key: "mode3", label: "Mode 3" },
];

function StickDot({ x, y, label }: { x: number; y: number; label: string }) {
  const px = 50 + Math.max(-1, Math.min(1, x)) * 38;
  const py = 50 - Math.max(-1, Math.min(1, y)) * 38;
  return (
    <div className="flex flex-col items-center gap-1">
      <div className="relative h-12 w-12 rounded-full border border-white/15 bg-black/40">
        <div className="absolute inset-x-0 top-1/2 h-px bg-white/10" />
        <div className="absolute inset-y-0 left-1/2 w-px bg-white/10" />
        <div
          className="absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-cyan-400 shadow"
          style={{ left: `${px}%`, top: `${py}%` }}
        />
      </div>
      <span className="font-mono text-[10px] text-zinc-400">{label}</span>
    </div>
  );
}

export function SimControlsDrawer({
  open,
  onClose,
  simState,
  simCameraView,
  inputConfig,
  simConfig,
  gamepad,
  onFlightModeChange,
  onSimCameraViewChange,
  onInputConfigChange,
  onSimConfigChange,
  onHoverBrake,
  onRth,
  onResetHome,
  collisionStatus,
  showHitboxes,
  onToggleHitboxes,
  coursePreset,
  courseActive,
  builderMode,
  showHud,
  onLoadSavedRace,
  onCoursePresetChange,
  onToggleBuilder,
  onClearCourse,
  onStartRace,
  onToggleHud,
}: SimControlsDrawerProps) {
  if (!open) return null;

  return (
    <aside
      aria-label="Simulator controls"
      className="fixed right-4 top-20 z-30 w-80 rounded-xl border border-white/15 bg-zinc-950/90 p-4 text-xs text-zinc-100 shadow-2xl backdrop-blur-md"
    >
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2 font-semibold tracking-wide text-cyan-300">
          <Sliders className="h-4 w-4" />
          <span>SIMULATOR SETUP</span>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded-md p-1 text-zinc-400 hover:bg-white/10 hover:text-white"
          title="Close simulator drawer"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Flight Modes (N / S / M) */}
      <div className="mb-3">
        <div className="mb-1.5 text-[11px] font-medium text-zinc-400">Flight Mode (N/S/M)</div>
        <div className="grid grid-cols-3 gap-1.5">
          {FLIGHT_MODES.map((m) => (
            <button
              key={m.key}
              type="button"
              onClick={() => onFlightModeChange(m.key)}
              title={m.desc}
              className={`rounded-lg border px-2 py-1.5 text-center font-mono text-[11px] transition ${
                simState.mode === m.key
                  ? "border-cyan-400/70 bg-cyan-500/20 text-cyan-200"
                  : "border-white/10 bg-white/5 text-zinc-300 hover:bg-white/10"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      {/* Camera View (FPV / Chase / LOS) */}
      <div className="mb-3">
        <div className="mb-1.5 text-[11px] font-medium text-zinc-400">Sim Camera View (C)</div>
        <div className="grid grid-cols-3 gap-1.5">
          {SIM_VIEWS.map((v) => (
            <button
              key={v.key}
              type="button"
              onClick={() => onSimCameraViewChange(v.key)}
              className={`rounded-lg border px-2 py-1 font-mono text-[11px] transition ${
                simCameraView === v.key
                  ? "border-emerald-400/70 bg-emerald-500/20 text-emerald-200"
                  : "border-white/10 bg-white/5 text-zinc-300 hover:bg-white/10"
              }`}
            >
              {v.label}
            </button>
          ))}
        </div>
      </div>

      {/* Quick Safety Assists */}
      <div className="mb-3 grid grid-cols-3 gap-1.5">
        <button
          type="button"
          onClick={onHoverBrake}
          className={`flex items-center justify-center gap-1 rounded-lg border px-2 py-1.5 font-mono text-[11px] ${
            simState.hoverBraking
              ? "border-amber-400 bg-amber-500/25 text-amber-200"
              : "border-white/10 bg-white/5 text-zinc-200 hover:bg-white/10"
          }`}
          title="Emergency Hover Brake (B / Xbox B)"
        >
          <OctagonAlert className="h-3.5 w-3.5" />
          Brake
        </button>
        <button
          type="button"
          onClick={onRth}
          className={`flex items-center justify-center gap-1 rounded-lg border px-2 py-1.5 font-mono text-[11px] ${
            simState.rthActive
              ? "border-cyan-400 bg-cyan-500/25 text-cyan-200"
              : "border-white/10 bg-white/5 text-zinc-200 hover:bg-white/10"
          }`}
          title="Return to Home Point (H / Hold Xbox X)"
        >
          <Navigation className="h-3.5 w-3.5" />
          RTH
        </button>
        <button
          type="button"
          onClick={onResetHome}
          className="flex items-center justify-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2 py-1.5 font-mono text-[11px] text-zinc-200 hover:bg-white/10"
          title="Reset to Home Point (X / Xbox X)"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reset
        </button>
      </div>

      {/* Stick Mode + Sliders */}
      <div className="mb-3 space-y-2 border-t border-white/10 pt-3">
        <div className="flex items-center justify-between">
          <span className="text-[11px] text-zinc-400">Stick Layout</span>
          <select
            value={inputConfig.stickMode}
            onChange={(e) => onInputConfigChange({ stickMode: e.target.value as StickMode })}
            className="rounded border border-white/15 bg-zinc-900 px-2 py-1 font-mono text-[11px] text-zinc-100"
          >
            {STICK_MODES.map((s) => (
              <option key={s.key} value={s.key}>
                {s.label}
              </option>
            ))}
          </select>
        </div>

        <label className="block">
          <div className="flex justify-between text-[11px] text-zinc-400">
            <span>Deadzone</span>
            <span className="font-mono text-zinc-200">{inputConfig.deadzone.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.02}
            max={0.25}
            step={0.01}
            value={inputConfig.deadzone}
            onChange={(e) => onInputConfigChange({ deadzone: Number(e.target.value) })}
            className="w-full accent-cyan-400"
          />
        </label>

        <label className="block">
          <div className="flex justify-between text-[11px] text-zinc-400">
            <span>EXP Curve</span>
            <span className="font-mono text-zinc-200">{inputConfig.expo.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0}
            max={0.65}
            step={0.05}
            value={inputConfig.expo}
            onChange={(e) => onInputConfigChange({ expo: Number(e.target.value) })}
            className="w-full accent-cyan-400"
          />
        </label>

        <label className="block">
          <div className="flex justify-between text-[11px] text-zinc-400">
            <span>Speed Scale</span>
            <span className="font-mono text-zinc-200">{simConfig.speedScale.toFixed(1)}x</span>
          </div>
          <input
            type="range"
            min={0.5}
            max={2.0}
            step={0.1}
            value={simConfig.speedScale}
            onChange={(e) => onSimConfigChange({ speedScale: Number(e.target.value) })}
            className="w-full accent-cyan-400"
          />
        </label>

        <label className="flex items-center justify-between text-[11px] text-zinc-300">
          <span>Banking Roll Tilt (N/S)</span>
          <input
            type="checkbox"
            checked={simConfig.bankingEnabled}
            onChange={(e) => onSimConfigChange({ bankingEnabled: e.target.checked })}
            className="accent-cyan-400"
          />
        </label>

        <label className="flex items-center justify-between text-[11px] text-zinc-300">
          <span>Show Hitboxes / Voxels</span>
          <input
            type="checkbox"
            checked={showHitboxes}
            onChange={onToggleHitboxes}
            className="accent-cyan-400"
          />
        </label>
        <div className="font-mono text-[10px] text-zinc-400">Collision: {collisionStatus}</div>

        <div className="space-y-1.5 border-t border-white/10 pt-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] text-zinc-400">Course & Race Builder</span>
            <label className="flex items-center gap-1.5 text-[11px] text-zinc-300">
              <input type="checkbox" checked={showHud} onChange={onToggleHud} className="accent-cyan-400" />
              <span>DJI HUD</span>
            </label>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={onLoadSavedRace}
              className="rounded-lg border border-yellow-400/40 bg-yellow-500/15 px-2 py-1 font-mono text-[11px] text-yellow-200 hover:bg-yellow-500/25"
            >
              Load Saved Race
            </button>
            <button
              type="button"
              onClick={onToggleBuilder}
              className={`rounded-lg border px-2 py-1 font-mono text-[11px] ${
                builderMode
                  ? "border-cyan-400 bg-cyan-500/25 text-cyan-200"
                  : "border-white/15 bg-white/5 text-zinc-200 hover:bg-white/10"
              }`}
            >
              {builderMode ? "Exit Builder" : "Course Builder"}
            </button>
          </div>
          <div className="flex items-center justify-between gap-1.5">
            <select
              value={coursePreset}
              onChange={(e) => onCoursePresetChange(e.target.value as CoursePreset)}
              className="flex-1 rounded border border-white/15 bg-zinc-900 px-1.5 py-1 font-mono text-[11px] text-zinc-100"
            >
              <option value="custom">Custom / Saved</option>
              <option value="path_gates">Preset: Path Gates</option>
              <option value="hover_box">Preset: Hover Box</option>
              <option value="slalom">Preset: Slalom</option>
            </select>
            {courseActive && (
              <>
                <button
                  type="button"
                  onClick={onStartRace}
                  className="rounded border border-cyan-400/50 bg-cyan-500/20 px-2 py-1 font-mono text-[10px] font-semibold text-cyan-200 hover:bg-cyan-500/30"
                >
                  Play
                </button>
                <button
                  type="button"
                  onClick={onClearCourse}
                  className="rounded border border-white/15 bg-white/5 px-2 py-1 font-mono text-[10px] text-zinc-300 hover:bg-white/10"
                >
                  Hide
                </button>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Xbox / Gamepad Live Status */}
      <div className="rounded-lg border border-white/10 bg-black/30 p-2.5">
        <div className="mb-2 flex items-center justify-between">
          <div className="flex items-center gap-1.5 font-mono text-[11px]">
            <Gamepad2 className={`h-3.5 w-3.5 ${gamepad.connected ? "text-emerald-400" : "text-zinc-500"}`} />
            <span className={gamepad.connected ? "text-emerald-300" : "text-zinc-400"}>
              {gamepad.connected
                ? gamepad.profile === "ps5"
                  ? "PS5 DualSense Ready"
                  : gamepad.profile === "xbox"
                    ? "Xbox Controller Ready"
                    : "Gamepad Ready"
                : "No Gamepad (Keyboard Active)"}
            </span>
          </div>
        </div>
        <div className="flex items-center justify-around">
          <StickDot x={gamepad.axes[0]} y={gamepad.axes[1]} label="L-Stick" />
          <StickDot x={gamepad.axes[2]} y={gamepad.axes[3]} label="R-Stick" />
        </div>
      </div>
    </aside>
  );
}
