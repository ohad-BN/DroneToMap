import { Camera, Flag, Gamepad2, Navigation, OctagonAlert } from "lucide-react";
import type { CourseFile } from "../api/types";
import type { CollisionWorld, SixDirProbes } from "../viewer/collisionWorld";
import type { CourseProgress } from "../viewer/courseEngine";
import type { CrashSnapshot } from "../viewer/crashTracker";
import type { SimState } from "../viewer/flightPhysics";
import type { GamepadSnapshot } from "../viewer/inputManager";
import type { RaceSnapshot } from "../viewer/raceManager";
import type { RacingSplinePoint } from "../viewer/racingLine";
import { CrashBadge } from "./CrashBadge";

export interface FlightHudProps {
  visible: boolean;
  simState: SimState;
  gamepad: GamepadSnapshot;
  probes: SixDirProbes | null;
  courseProgress: CourseProgress | null;
  raceSnap?: RaceSnapshot | null;
  collisionWorld?: CollisionWorld | null;
  course?: CourseFile | null;
  racingSpline?: RacingSplinePoint[];
  crashSnapshot?: CrashSnapshot | null;
  ignoreGentleLanding?: boolean;
  onToggleIgnoreGentleLanding?: (next: boolean) => void;
  onResetCrashes?: () => void;
  onInspect360: () => void;
}

function radToDegWrapped(rad: number): number {
  const deg = (rad * 180) / Math.PI;
  return ((deg % 360) + 360) % 360;
}

function cardinalLabel(deg: number): string {
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  return dirs[Math.round(deg / 45) % 8];
}

function radarColor(distM: number): string {
  if (distM < 1.2) return "#fb7185";
  if (distM < 3.0) return "#fbbf24";
  return "#34d399";
}

function formatTimer(s: number): string {
  const mins = Math.floor(s / 60);
  const secs = s % 60;
  return `${String(mins).padStart(2, "0")}:${secs.toFixed(1).padStart(4, "0")}`;
}

function SpeedometerGauge({ speedMps }: { speedMps: number }) {
  const kmh = speedMps * 3.6;
  const frac = Math.min(1, Math.max(0, speedMps / 18));
  const arcLen = 132;
  const dashOffset = arcLen * (1 - frac);
  const stroke = speedMps > 12 ? "#fb7185" : speedMps > 7 ? "#fbbf24" : "#22d3ee";

  return (
    <div className="flex items-center gap-2 rounded-xl border border-white/15 bg-zinc-950/80 px-3 py-1.5 font-mono backdrop-blur-md">
      <svg width="64" height="52" viewBox="0 0 64 52" aria-label="Speedometer">
        <path
          d="M 10 44 A 24 24 0 1 1 54 44"
          fill="none"
          stroke="rgba(255,255,255,0.12)"
          strokeWidth="5"
          strokeLinecap="round"
        />
        <path
          d="M 10 44 A 24 24 0 1 1 54 44"
          fill="none"
          stroke={stroke}
          strokeWidth="5"
          strokeLinecap="round"
          strokeDasharray={arcLen}
          strokeDashoffset={dashOffset}
        />
        <text x="32" y="31" textAnchor="middle" fill="#f4f4f5" fontSize="13" fontWeight="700">
          {Math.round(kmh)}
        </text>
        <text x="32" y="42" textAnchor="middle" fill="#94a3b8" fontSize="7">
          KM/H
        </text>
      </svg>
    </div>
  );
}

function ControllerButtonBar({ profile }: { profile: GamepadSnapshot["profile"] }) {
  const isXbox = profile === "xbox";
  const btns = [
    {
      sym: isXbox ? "A" : "✕",
      color: isXbox ? "text-emerald-300 border-emerald-400/50 bg-emerald-500/15" : "text-sky-300 border-sky-400/50 bg-sky-500/15",
      label: "360° / Fly",
    },
    {
      sym: isXbox ? "B" : "◯",
      color: "text-rose-300 border-rose-400/50 bg-rose-500/15",
      label: "Brake",
    },
    {
      sym: isXbox ? "X" : "▢",
      color: isXbox ? "text-sky-300 border-sky-400/50 bg-sky-500/15" : "text-fuchsia-300 border-fuchsia-400/50 bg-fuchsia-500/15",
      label: "Checkpoint",
    },
    {
      sym: isXbox ? "Y" : "△",
      color: isXbox ? "text-amber-300 border-amber-400/50 bg-amber-500/15" : "text-emerald-300 border-emerald-400/50 bg-emerald-500/15",
      label: "RTH",
    },
  ];
  return (
    <div
      aria-label="Controller Action Hints"
      className="flex items-center gap-2.5 rounded-full border border-white/15 bg-zinc-950/80 px-3 py-1 font-mono text-[10px] text-zinc-200 backdrop-blur-md"
    >
      {btns.map((b) => (
        <div key={b.label} className="flex items-center gap-1">
          <span
            className={`inline-flex h-4 w-4 items-center justify-center rounded-full border text-[10px] font-bold ${b.color}`}
          >
            {b.sym}
          </span>
          <span className="text-zinc-300">{b.label}</span>
        </div>
      ))}
    </div>
  );
}

export function FlightHud({
  visible,
  simState,
  gamepad,
  probes,
  courseProgress,
  raceSnap,
  crashSnapshot,
  ignoreGentleLanding = true,
  onToggleIgnoreGentleLanding,
  onResetCrashes,
  onInspect360,
}: FlightHudProps) {
  if (!visible) return null;

  const headingDeg = radToDegWrapped(simState.yaw);
  const pitchDeg = (simState.pitch * 180) / Math.PI;
  const rollDeg = (simState.roll * 180) / Math.PI;

  const modeColor =
    simState.mode === "M"
      ? "border-rose-400/70 bg-rose-500/20 text-rose-200"
      : simState.mode === "S"
        ? "border-amber-400/70 bg-amber-500/20 text-amber-200"
        : "border-emerald-400/70 bg-emerald-500/20 text-emerald-200";

  return (
    <div
      aria-label="Flight Simulator HUD"
      className="pointer-events-none fixed inset-0 z-[25] flex flex-col justify-between p-4 text-zinc-100"
    >
      {/* Top Tactical Bar (clears FoveatedHud top-right & M4.8 engine pill across viewports) */}
      <div className="mt-[4.25rem] flex items-start justify-between gap-4">
        {/* Left: Flight Mode + Status */}
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center gap-2">
            <span className={`rounded-md border px-2.5 py-0.5 font-mono text-xs font-bold ${modeColor}`}>
              {simState.mode} MODE
            </span>
            {simState.rthActive && (
              <span className="flex items-center gap-1 rounded-md border border-cyan-400/70 bg-cyan-500/20 px-2 py-0.5 font-mono text-[11px] text-cyan-200">
                <Navigation className="h-3 w-3" /> RTH
              </span>
            )}
            {simState.hoverBraking && (
              <span className="flex items-center gap-1 rounded-md border border-amber-400/70 bg-amber-500/20 px-2 py-0.5 font-mono text-[11px] text-amber-200">
                <OctagonAlert className="h-3 w-3" /> BRAKE
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5 font-mono text-[11px] text-zinc-300">
            <Gamepad2 className={`h-3.5 w-3.5 ${gamepad.connected ? "text-emerald-400" : "text-zinc-500"}`} />
            <span>
              {gamepad.connected
                ? gamepad.profile === "ps5"
                  ? "PS5 READY"
                  : gamepad.profile === "xbox"
                    ? "XBOX READY"
                    : "PAD READY"
                : "KEYBOARD"}
            </span>
          </div>
        </div>

        {/* Center: Heading Compass Tape */}
        <div className="flex flex-col items-center rounded-lg border border-white/10 bg-zinc-950/75 px-4 py-1.5 backdrop-blur-sm">
          <div className="font-mono text-xs font-bold tracking-wider text-cyan-300">
            {String(Math.round(headingDeg)).padStart(3, "0")}° {cardinalLabel(headingDeg)}
          </div>
          <div className="mt-0.5 flex items-center gap-3 font-mono text-[10px] text-zinc-400">
            <span>{String(Math.round((headingDeg + 330) % 360)).padStart(3, "0")}</span>
            <span className="text-cyan-400">▲</span>
            <span>{String(Math.round((headingDeg + 30) % 360)).padStart(3, "0")}</span>
          </div>
        </div>

        {/* Right: Crash Counter, Course Timer, Gate Progress & Personal Best (pushed below FoveatedHud toolbar + FPS pill) */}
        <div className="mt-[5rem] flex flex-col items-end gap-1.5 min-[1500px]:mt-[1.75rem]">
          {crashSnapshot && (
            <CrashBadge
              snapshot={crashSnapshot}
              ignoreGentleLanding={ignoreGentleLanding}
              onToggleIgnoreGentleLanding={(next) => onToggleIgnoreGentleLanding?.(next)}
              onReset={() => onResetCrashes?.()}
            />
          )}
          {courseProgress && courseProgress.totalGates > 0 && (
            <div className="rounded-lg border border-white/15 bg-zinc-950/75 px-3 py-1.5 text-right font-mono backdrop-blur-sm">
              <div className="flex items-center justify-end gap-1.5 text-[11px] text-amber-300">
                <Flag className="h-3.5 w-3.5" />
                <span>
                  {courseProgress.completed
                    ? "COURSE COMPLETE!"
                    : `GATE ${courseProgress.activeIdx + 1}/${courseProgress.totalGates}`}
                </span>
              </div>
              <div className="mt-0.5 text-[11px] text-zinc-200">
                {formatTimer(raceSnap && raceSnap.phase !== "idle" ? raceSnap.raceElapsedS : courseProgress.elapsedS)} ·{" "}
                {courseProgress.completed
                  ? `${courseProgress.penalties} hits`
                  : `${courseProgress.nextGateDistM.toFixed(1)}m`}
              </div>
              {raceSnap?.bestTimeS != null && (
                <div className="text-[10px] text-cyan-300">
                  BEST {formatTimer(raceSnap.bestTimeS)}
                  {raceSnap.newPersonalBest ? " ★ NEW PB!" : ""}
                </div>
              )}
              {courseProgress.preset === "hover_box" && !courseProgress.completed && (
                <div className="mt-1 h-1.5 w-28 overflow-hidden rounded-full bg-white/10">
                  <div
                    className="h-full bg-emerald-400 transition-all"
                    style={{ width: `${Math.round(courseProgress.hoverDwellProgress * 100)}%` }}
                  />
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Center: Race Countdown Banner + Subtle SVG Artificial Horizon */}
      <div className="flex flex-col items-center justify-center gap-2">
        {raceSnap?.countdownLabel && (
          <div className="rounded-2xl border border-yellow-400/70 bg-zinc-950/85 px-6 py-2 font-mono text-3xl font-black tracking-widest text-yellow-300 shadow-2xl">
            {raceSnap.countdownLabel}
          </div>
        )}
        <svg
          width="180"
          height="110"
          viewBox="-90 -55 180 110"
          className="opacity-70"
          aria-hidden="true"
        >
          <g transform={`rotate(${(-rollDeg).toFixed(2)}) translate(0, ${(pitchDeg * 1.1).toFixed(2)})`}>
            <line x1="-55" y1="0" x2="-18" y2="0" stroke="#22d3ee" strokeWidth="1.5" />
            <line x1="18" y1="0" x2="55" y2="0" stroke="#22d3ee" strokeWidth="1.5" />
            <line x1="-28" y1="-16" x2="-12" y2="-16" stroke="rgba(255,255,255,0.45)" strokeWidth="1" />
            <line x1="12" y1="-16" x2="28" y2="-16" stroke="rgba(255,255,255,0.45)" strokeWidth="1" />
            <line x1="-28" y1="16" x2="-12" y2="16" stroke="rgba(255,255,255,0.45)" strokeWidth="1" />
            <line x1="12" y1="16" x2="28" y2="16" stroke="rgba(255,255,255,0.45)" strokeWidth="1" />
          </g>
          {/* Fixed aircraft center reticle */}
          <path d="M -10 0 L -3 0 L 0 4 L 3 0 L 10 0" fill="none" stroke="#f2c230" strokeWidth="1.8" />
        </svg>
      </div>

      {/* Bottom: Speedometer + DJI OSD Telemetry + Controller Overlay + 360 Obstacle Radar + 360 Inspect Trigger */}
      <div className="mb-2 flex items-end justify-between gap-4">
        <div className="flex items-end gap-2.5">
          <SpeedometerGauge speedMps={simState.speedMps} />
          <div className="grid grid-cols-4 gap-3 rounded-xl border border-white/15 bg-zinc-950/80 px-4 py-2 font-mono backdrop-blur-md">
            <div>
              <div className="text-[10px] text-zinc-400">H</div>
              <div className="text-sm font-semibold text-zinc-100">{simState.pos[2].toFixed(1)}m</div>
            </div>
            <div>
              <div className="text-[10px] text-zinc-400">D</div>
              <div className="text-sm font-semibold text-zinc-100">{simState.distHomeM.toFixed(1)}m</div>
            </div>
            <div>
              <div className="text-[10px] text-zinc-400">H.S</div>
              <div className="text-sm font-semibold text-cyan-300">{simState.speedMps.toFixed(1)}m/s</div>
            </div>
            <div>
              <div className="text-[10px] text-zinc-400">V.S</div>
              <div className="text-sm font-semibold text-zinc-100">{simState.vertSpeedMps.toFixed(1)}m/s</div>
            </div>
          </div>
        </div>

        <ControllerButtonBar profile={gamepad.profile} />

        <div className="flex items-center gap-3">
          {probes && (
            <div
              className="flex items-center gap-2 rounded-xl border border-white/15 bg-zinc-950/80 px-3 py-1.5 backdrop-blur-md"
              title="360° Obstacle Proximity Radar"
            >
              <svg width="44" height="44" viewBox="-22 -22 44 44">
                <circle cx="0" cy="0" r="18" fill="none" stroke="rgba(255,255,255,0.12)" strokeWidth="1" />
                <circle cx="0" cy="0" r="3" fill="#38bdf8" />
                {/* Front / Back / Left / Right arcs */}
                <path d="M -9 -14 A 16 16 0 0 1 9 -14" fill="none" stroke={radarColor(probes.front)} strokeWidth="3" strokeLinecap="round" />
                <path d="M -9 14 A 16 16 0 0 0 9 14" fill="none" stroke={radarColor(probes.back)} strokeWidth="3" strokeLinecap="round" />
                <path d="M -14 -9 A 16 16 0 0 0 -14 9" fill="none" stroke={radarColor(probes.left)} strokeWidth="3" strokeLinecap="round" />
                <path d="M 14 -9 A 16 16 0 0 1 14 9" fill="none" stroke={radarColor(probes.right)} strokeWidth="3" strokeLinecap="round" />
              </svg>
              <div className="font-mono text-[10px]">
                <div className="text-zinc-400">RADAR</div>
                <div className="font-semibold text-zinc-100">
                  {probes.minDist >= 11.9 ? "CLR" : `${probes.minDist.toFixed(1)}m`}
                </div>
              </div>
            </div>
          )}

          <button
            type="button"
            onClick={onInspect360}
            className="pointer-events-auto flex items-center gap-1.5 rounded-xl border border-cyan-400/50 bg-cyan-500/20 px-3 py-2 font-mono text-xs font-medium text-cyan-200 backdrop-blur-md transition hover:bg-cyan-500/30"
            title="Pause & Inspect Real 360° Footage (V / Xbox A)"
          >
            <Camera className="h-3.5 w-3.5" />
            <span>360° Photo (V/A)</span>
          </button>
        </div>
      </div>
    </div>
  );
}
