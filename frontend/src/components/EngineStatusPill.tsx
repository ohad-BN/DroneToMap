import type { PhysicsBadge } from "../viewer/useSceneAssets";

const ENGINE_NAMES: Record<string, string> = {
  spirula: "Spirula",
  devenav: "DroneToMap C++",
  d2m_v1: "Python V1",
  d2m_v2: "Python V2",
};

interface EngineStatusPillProps {
  engine: string | null;
  /** Null until known. */
  inBrowser: boolean | null;
  physics: PhysicsBadge | null;
  /** Below the simulator's compass, which sits where the pill otherwise is. */
  lower: boolean;
}

/** Which engine trained the scene, what draws it, and what the walls are made of. */
export function EngineStatusPill({ engine, inBrowser, physics, lower }: EngineStatusPillProps) {
  const parts = [
    engine && { text: ENGINE_NAMES[engine] ?? engine, className: "text-violet-200" },
    inBrowser !== null && { text: inBrowser ? "WebGL2" : "CUDA", className: inBrowser ? "text-amber-200" : "text-emerald-300" },
    physics && { text: physics, className: "text-cyan-200" },
  ].filter((part) => !!part);
  if (parts.length === 0) return null;
  return (
    <div
      aria-label="Engine, drawing and physics"
      className={`pointer-events-none fixed left-1/2 z-20 flex -translate-x-1/2 items-center gap-1.5 rounded-full border border-white/10 bg-zinc-950/75 px-2.5 py-0.5 font-mono text-[10px] backdrop-blur-md ${
        lower ? "top-[118px]" : "top-[58px]"
      }`}
    >
      {parts.map((part, i) => (
        <span key={part.text} className={part.className}>
          {i > 0 && <span className="mr-1.5 text-zinc-600">·</span>}
          {part.text}
        </span>
      ))}
    </div>
  );
}
