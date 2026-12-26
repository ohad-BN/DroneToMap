import { motion } from "framer-motion";
import { Cpu } from "lucide-react";

export interface VramGaugeProps {
  allocatedMb: number;
  peakMb?: number;
  totalMb?: number;
  hardLimitMb?: number;
}

export function VramGauge({
  allocatedMb,
  peakMb = 0,
  totalMb = 8188,
  hardLimitMb = 7200,
}: VramGaugeProps) {
  const safeTotal = Math.max(totalMb, 1);
  const livePct = Math.min(100, Math.max(0, (allocatedMb / safeTotal) * 100));
  const peakPct = Math.min(100, Math.max(0, (peakMb / safeTotal) * 100));
  const capPct = Math.min(100, Math.max(0, (hardLimitMb / safeTotal) * 100));
  const displayPct = Math.max(livePct, peakPct);
  const barColor =
    displayPct > 85 ? "bg-rose-400" : displayPct > 65 ? "bg-amber-400" : "bg-emerald-400";

  return (
    <div className="glass-panel rounded-2xl p-5">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-[#f1efe9]">
          <Cpu className="h-4 w-4 text-[#f2c230]" />
          GPU VRAM Budget
        </div>
        <span className="mono-num text-xs text-[#9aa0a8]">
          Cap {hardLimitMb.toFixed(0)} / {totalMb.toFixed(0)} MB
        </span>
      </div>

      <div className="relative mt-4 h-3 w-full overflow-hidden rounded-full bg-white/10">
        {peakMb > 0 && (
          <motion.div
            animate={{ width: `${peakPct}%` }}
            transition={{ type: "spring", stiffness: 180, damping: 26 }}
            className="absolute inset-y-0 left-0 rounded-full bg-[#f2c230]/30"
          />
        )}
        <motion.div
          animate={{ width: `${Math.max(livePct > 0 ? 2 : 0, livePct)}%` }}
          transition={{ type: "spring", stiffness: 220, damping: 28 }}
          className={`absolute inset-y-0 left-0 rounded-full ${barColor}`}
        />
        <div
          className="absolute inset-y-0 w-0.5 bg-rose-400/90"
          style={{ left: `${capPct}%` }}
          title={`Hard VRAM cap: ${hardLimitMb} MB`}
        />
      </div>

      <div className="mono-num mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="text-[#f1efe9]">
          Live: <strong>{allocatedMb.toFixed(1)} MB</strong>
        </span>
        <span className="text-[#f2c230]">
          Peak: <strong>{peakMb.toFixed(1)} MB</strong>
        </span>
      </div>
    </div>
  );
}
