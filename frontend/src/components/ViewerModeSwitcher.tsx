import { Gamepad2, Sliders } from "lucide-react";
import type { ViewerMode } from "../api/types";

const MODES: [ViewerMode, string][] = [
  ["playback", "Playback"],
  ["free", "Free Fly"],
  ["simulator", "Simulator"],
];

interface ViewerModeSwitcherProps {
  mode: ViewerMode;
  onMode: (mode: ViewerMode) => void;
  setupOpen: boolean;
  onToggleSetup: () => void;
}

export function ViewerModeSwitcher({ mode, onMode, setupOpen, onToggleSetup }: ViewerModeSwitcherProps) {
  return (
    <div className="fixed left-1/2 top-4 z-30 flex -translate-x-1/2 items-center gap-1 rounded-full border border-white/15 bg-zinc-950/85 p-1 text-xs shadow-xl backdrop-blur-md">
      {MODES.map(([m, label]) => (
        <button
          key={m}
          type="button"
          onClick={() => onMode(m)}
          className={`flex items-center gap-1.5 rounded-full px-3 py-1 font-mono text-[11px] transition ${
            mode === m ? "bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/60" : "text-zinc-300 hover:bg-white/10"
          }`}
        >
          {m === "simulator" && <Gamepad2 className="h-3.5 w-3.5" />}
          <span>{label}</span>
        </button>
      ))}
      {mode === "simulator" && (
        <button
          type="button"
          onClick={onToggleSetup}
          className={`ml-1 rounded-full p-1.5 transition ${
            setupOpen ? "bg-white/15 text-cyan-300" : "text-zinc-400 hover:bg-white/10 hover:text-white"
          }`}
          title="Toggle Simulator Setup (Tab)"
        >
          <Sliders className="h-3.5 w-3.5" />
        </button>
      )}
    </div>
  );
}
