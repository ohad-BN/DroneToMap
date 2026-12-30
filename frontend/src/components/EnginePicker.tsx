import type { EnginesInfo, EngineVersion, SpirulaQuality } from "../api/types";

export const SPIRULA_LEVELS: Record<SpirulaQuality, string> = {
  fast: "Fast",
  standard: "Standard",
  best: "Best",
  maximum: "Maximum",
};

/** Only one engine is offered then, so the reason is given. */
export const NO_NVIDIA =
  "This computer has no NVIDIA graphics card, so the faster DroneToMap engine is not available. Training uses the Spirula engine.";

/** Whole job in seconds: the training of one quality level, and the steps before and after it. */
export function spirulaEtaS(level: { train_s: number } | undefined, restS: number, slowdown: number): number {
  return Math.round((level?.train_s ?? 7_200) * slowdown + restS);
}

function hours(totalS: number): string {
  const mins = Math.max(1, Math.round(totalS / 60));
  if (mins < 60) return `~${mins} min`;
  return `~${Math.floor(mins / 60)}h${mins % 60 ? ` ${mins % 60}m` : ""}`;
}

export interface EnginePickerProps {
  engines: EnginesInfo;
  engine: EngineVersion;
  onEngine: (engine: EngineVersion) => void;
  nativeEtaS: number;
  quality: SpirulaQuality;
  onQuality: (quality: SpirulaQuality) => void;
  etaOf: (quality: SpirulaQuality) => number;
  /** The times come from a finished Spirula job on this computer. */
  learned: boolean;
  indoor: boolean;
  onIndoor: (indoor: boolean) => void;
}

const card = (active: boolean) =>
  `rounded-xl border px-4 py-3 text-left transition disabled:cursor-not-allowed disabled:opacity-50 ${
    active
      ? "border-[#f2c230] bg-[#f2c230]/12 text-[#f1efe9]"
      : "border-white/[0.08] bg-white/[0.03] text-[#9aa0a8] hover:border-white/20 hover:text-white"
  }`;

/** Speed or quality: our engine (NVIDIA only) or Spirula's, and Spirula's quality levels with their times. */
export function EnginePicker(props: EnginePickerProps) {
  const { engines, engine, onEngine, nativeEtaS, quality, onQuality, etaOf, learned, indoor, onIndoor } = props;
  const { spirula, native, nvidia } = engines;
  const blocked = spirula.level === "unsupported";
  return (
    <div className="space-y-3" data-testid="engine-picker">
      {nvidia && (
        <div role="group" aria-label="Engine" className="grid gap-2.5 sm:grid-cols-2">
          <button type="button" aria-pressed={engine === "native"} disabled={!native.available} onClick={() => onEngine("native")} className={card(engine === "native")}>
            <span className="text-sm font-semibold text-[#f1efe9]">DroneToMap engine: faster</span>
            <span className="mt-1 block text-xs">C++/CUDA, for NVIDIA cards. Resolution can be chosen under Advanced.</span>
            <span className="mono-num mt-1.5 block text-xs text-[#f2c230]">{native.available ? hours(nativeEtaS) : native.reason}</span>
          </button>
          <button type="button" aria-pressed={engine === "spirula"} disabled={blocked} onClick={() => onEngine("spirula")} className={card(engine === "spirula")}>
            <span className="text-sm font-semibold text-[#f1efe9]">Spirula engine: highest quality</span>
            <span className="mt-1 block text-xs">The official Spirula Studio, unchanged. Takes much longer.</span>
            <span className="mono-num mt-1.5 block text-xs text-[#f2c230]">
              {blocked ? "Cannot run on this computer" : `${hours(etaOf("fast"))} to ${hours(etaOf("maximum"))}`}
            </span>
          </button>
        </div>
      )}

      {!nvidia && !blocked && (
        <p role="status" className="rounded-xl border border-sky-400/25 bg-sky-500/10 px-3.5 py-2.5 text-xs text-sky-200">
          {NO_NVIDIA}
        </p>
      )}

      {engine === "spirula" && !blocked && (
        <div className="rounded-xl border border-white/[0.08] bg-white/[0.02] p-4">
          <p className="text-xs font-medium text-[#9aa0a8]">Spirula quality: more takes longer</p>
          <div role="radiogroup" aria-label="Spirula quality" className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {(Object.keys(SPIRULA_LEVELS) as SpirulaQuality[]).map((key) => {
              const level = spirula.levels[key];
              return (
                <button key={key} type="button" role="radio" aria-checked={quality === key} onClick={() => onQuality(key)} className={card(quality === key)}>
                  <span className="text-xs font-semibold text-[#f1efe9]">{SPIRULA_LEVELS[key]}</span>
                  <span className="mono-num mt-1 block text-[10px]">
                    {level.image_size}px · {(level.max_splats / 1_000_000).toFixed(0)}M splats
                  </span>
                  <span className="mono-num mt-1 block text-xs text-[#f2c230]">{hours(etaOf(key))}</span>
                </button>
              );
            })}
          </div>
          <p className="mt-2 text-[11px] text-[#9aa0a8]">
            {learned ? "Times are from the last Spirula job on this computer." : "Times are for an RTX 3050 laptop; other computers differ."}
          </p>
          <label className="mt-3 flex items-center gap-2 border-t border-white/10 pt-3 text-xs text-[#e2e8f0]">
            <input type="checkbox" checked={indoor} onChange={(e) => onIndoor(e.target.checked)} className="accent-[#f2c230]" />
            Filmed indoors (uses twice as many photos)
          </label>
        </div>
      )}

      {(engine === "spirula" || blocked) && spirula.level !== "ok" && (
        <p
          role={spirula.level === "unknown" ? "status" : "alert"}
          className={`rounded-xl border px-3.5 py-2.5 text-xs ${
            blocked
              ? "border-rose-400/35 bg-rose-500/10 text-rose-200"
              : spirula.level === "slow"
                ? "border-amber-400/35 bg-amber-500/10 text-amber-200"
                : "border-sky-400/25 bg-sky-500/10 text-sky-200"
          }`}
        >
          {spirula.message}
        </p>
      )}

      {!blocked && (
        <p className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-3.5 py-2 text-[11px] text-[#9aa0a8]">
          {nvidia
            ? "Post-training extras: TSDF/ESDF smooth collisions, occluded outlines, 3D hologram, floor plan, reliability map, and fly-through video."
            : "Post-training extras (CPU): TSDF/ESDF smooth collisions, occluded outlines, and 3D hologram. Scenes draw locally in WebGL2 (reliability map, floor plan, and video require NVIDIA)."}
        </p>
      )}
    </div>
  );
}
