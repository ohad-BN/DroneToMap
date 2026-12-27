import { motion } from "framer-motion";
import { CheckCircle2, Circle, Loader2, MinusCircle, XCircle } from "lucide-react";
import type { StageCheckpoint, StageName } from "../api/types";

const STAGE_META: Record<StageName, { short: string; label: string; desc: string }> = {
  extract: { short: "M1", label: "Extract", desc: ".OSV + IMU" },
  depth: { short: "M2", label: "Depth", desc: "DepthV2 fp16" },
  pose: { short: "M3", label: "Pose BA", desc: "IMU + Visual" },
  train: { short: "M4", label: "3DGS Train", desc: "Dual-Fisheye" },
  blindspots: { short: "M5", label: "Blindspots", desc: "VisDom + Repair" },
  render_bench: { short: "M6", label: "Foveated", desc: "CUDA Bench" },
};

export interface StageTimelineProps {
  stages: StageCheckpoint[];
  progressPct: number;
  readOnly?: boolean;
}

export function StageTimeline({ stages, progressPct, readOnly }: StageTimelineProps) {
  if (readOnly && stages.length === 0) {
    return (
      <div className="glass-panel rounded-2xl p-5">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-400/15 text-emerald-300">
              <CheckCircle2 className="h-5 w-5" />
            </div>
            <div>
              <h2 className="font-display text-base font-semibold text-[#f1efe9]">
                Pre-Built Completed Run
              </h2>
              <p className="text-xs text-[#9aa0a8]">
                Auto-imported read-only artifact bundle ready for inspection, e6 comparison, and 3D viewing.
              </p>
            </div>
          </div>
          <span className="mono-num rounded-full bg-emerald-400/15 px-3 py-1 text-xs font-semibold text-emerald-300">
            100%
          </span>
        </div>
      </div>
    );
  }

  return (
    <div className="glass-panel rounded-2xl p-5">
      <div className="mb-4 flex items-center justify-between gap-3">
        <h2 className="font-display text-base font-semibold text-[#f1efe9]">
          Pipeline Stages (M1 → M6)
        </h2>
        <span className="mono-num text-sm font-semibold text-[#f2c230]">
          {progressPct.toFixed(0)}%
        </span>
      </div>

      <div className="mb-5 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
        <motion.div
          animate={{ width: `${Math.max(0, Math.min(100, progressPct))}%` }}
          transition={{ type: "spring", stiffness: 200, damping: 28 }}
          className="h-full rounded-full bg-gradient-to-r from-[#f2c230] to-emerald-400"
        />
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        {stages.map((st, idx) => {
          const meta = STAGE_META[st.name] ?? { short: `S${idx + 1}`, label: st.name, desc: "" };
          const styles =
            st.status === "completed"
              ? {
                  border: "border-emerald-400/30 bg-emerald-500/8",
                  text: "text-emerald-300",
                  icon: <CheckCircle2 className="h-4 w-4 text-emerald-400" />,
                }
              : st.status === "running"
                ? {
                    border: "border-[#f2c230]/60 bg-[#f2c230]/10 shadow-[0_0_20px_rgba(242,194,48,0.16)]",
                    text: "text-[#f2c230]",
                    icon: <Loader2 className="h-4 w-4 animate-spin text-[#f2c230]" />,
                  }
                : st.status === "failed"
                  ? {
                      border: "border-rose-400/35 bg-rose-500/10",
                      text: "text-rose-300",
                      icon: <XCircle className="h-4 w-4 text-rose-400" />,
                    }
                  : st.status === "skipped"
                    ? {
                        border: "border-white/10 bg-white/[0.02] opacity-75",
                        text: "text-[#9aa0a8]",
                        icon: <MinusCircle className="h-4 w-4 text-[#9aa0a8]" />,
                      }
                    : {
                        border: "border-white/[0.08] bg-white/[0.02]",
                        text: "text-[#6f7680]",
                        icon: <Circle className="h-4 w-4 text-[#4b5563]" />,
                      };

          return (
            <motion.div
              key={st.name}
              layout
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: idx * 0.04 }}
              className={`rounded-xl border p-3 transition-colors ${styles.border}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="mono-num text-[10px] font-semibold text-[#9aa0a8]">
                  {meta.short}
                </span>
                {styles.icon}
              </div>
              <p className="mt-2 text-xs font-semibold text-[#f1efe9]">{meta.label}</p>
              <p className="text-[10px] text-[#9aa0a8]">{meta.desc}</p>
              <div className="mono-num mt-2 flex items-center justify-between text-[10px]">
                <span className={`capitalize ${styles.text}`}>
                  {st.name === "depth" && st.status === "skipped"
                    ? "Skipped (M9 single_lens)"
                    : st.status}
                </span>
                {st.elapsed_s !== null && (
                  <span className="text-[#9aa0a8]">{st.elapsed_s.toFixed(1)}s</span>
                )}
              </div>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
}
