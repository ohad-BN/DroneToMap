import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Film,
  HardDrive,
  Play,
  Radio,
  RotateCw,
  X,
} from "lucide-react";
import { ApiError, inspectOsv } from "../api/client";
import type { OSVInspectResponse } from "../api/types";

function formatDuration(s: number | null): string {
  if (s === null || !Number.isFinite(s)) return "—";
  const mins = Math.floor(s / 60);
  const secs = (s % 60).toFixed(1).padStart(4, "0");
  return `${mins}m ${secs}s`;
}

export interface OsvInspectModalProps {
  datasetName: string | null;
  onClose: () => void;
  onLaunch: (datasetName: string) => void;
}

export function OsvInspectModal({ datasetName, onClose, onLaunch }: OsvInspectModalProps) {
  const [data, setData] = useState<OSVInspectResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [retryKey, setRetryKey] = useState(0);

  useEffect(() => {
    if (!datasetName) return;
    let active = true;
    setLoading(true);
    setError(null);
    setData(null);

    inspectOsv(datasetName)
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof ApiError ? err.detail : err instanceof Error ? err.message : "Inspect failed.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [datasetName, retryKey]);

  useEffect(() => {
    if (!datasetName) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [datasetName, onClose]);

  return (
    <AnimatePresence>
      {datasetName && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
          onClick={onClose}
          role="dialog"
          aria-modal="true"
          aria-label={`Inspect ${datasetName}`}
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.95, y: 16 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: 12 }}
            transition={{ type: "spring", stiffness: 380, damping: 30 }}
            onClick={(e) => e.stopPropagation()}
            className="glass-panel max-h-[88vh] w-full max-w-3xl overflow-y-auto rounded-2xl p-6"
          >
            <div className="flex items-start justify-between gap-4 border-b border-white/[0.08] pb-4">
              <div className="min-w-0">
                <p className="text-xs font-medium uppercase tracking-wider text-[#f2c230]">
                  .OSV Container Inspector
                </p>
                <h2 className="font-display mt-1 truncate text-xl font-bold text-[#f1efe9]">
                  {datasetName}
                </h2>
              </div>
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg p-1.5 text-[#9aa0a8] transition hover:bg-white/10 hover:text-white"
                aria-label="Close inspector"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            {loading && (
              <div className="mt-6 space-y-4">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  {[0, 1, 2, 3].map((i) => (
                    <div key={i} className="h-20 animate-pulse rounded-xl bg-white/[0.05]" />
                  ))}
                </div>
                <div className="h-44 animate-pulse rounded-xl bg-white/[0.04]" />
              </div>
            )}

            {error && !loading && (
              <div className="mt-6 flex flex-col items-center gap-3 rounded-xl border border-rose-400/25 bg-rose-500/10 p-6 text-center">
                <AlertTriangle className="h-8 w-8 text-rose-400" />
                <p className="text-sm text-rose-200">{error}</p>
                <button
                  type="button"
                  onClick={() => setRetryKey((k) => k + 1)}
                  className="inline-flex items-center gap-2 rounded-lg border border-white/15 bg-white/5 px-4 py-2 text-xs font-medium text-white hover:bg-white/10"
                >
                  <RotateCw className="h-3.5 w-3.5" />
                  Retry
                </button>
              </div>
            )}

            {data && !loading && (
              <div className="mt-5 space-y-5">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] p-3.5">
                    <div className="flex items-center gap-1.5 text-xs text-[#9aa0a8]">
                      <Clock className="h-3.5 w-3.5 text-[#38bdf8]" />
                      Duration
                    </div>
                    <p className="mono-num mt-1.5 text-lg font-semibold text-[#f1efe9]">
                      {formatDuration(data.duration_s)}
                    </p>
                  </div>
                  <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] p-3.5">
                    <div className="flex items-center gap-1.5 text-xs text-[#9aa0a8]">
                      <HardDrive className="h-3.5 w-3.5 text-[#f2c230]" />
                      File Size
                    </div>
                    <p className="mono-num mt-1.5 text-lg font-semibold text-[#f1efe9]">
                      {data.size_mb >= 1024
                        ? `${(data.size_mb / 1024).toFixed(2)} GB`
                        : `${data.size_mb.toFixed(1)} MB`}
                    </p>
                  </div>
                  <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] p-3.5">
                    <div className="flex items-center gap-1.5 text-xs text-[#9aa0a8]">
                      <Film className="h-3.5 w-3.5 text-emerald-400" />
                      Fisheye Streams
                    </div>
                    <p className="mono-num mt-1.5 text-lg font-semibold text-[#f1efe9]">
                      {data.video_fisheye_indices.length}
                      <span className="ml-1 text-xs font-normal text-[#9aa0a8]">HEVC</span>
                    </p>
                  </div>
                  <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] p-3.5">
                    <div className="flex items-center gap-1.5 text-xs text-[#9aa0a8]">
                      <Radio className="h-3.5 w-3.5 text-sky-400" />
                      Telemetry (`djmd`)
                    </div>
                    <p
                      className={`mt-1.5 text-sm font-semibold ${
                        data.has_gps_or_meta ? "text-emerald-300" : "text-amber-300"
                      }`}
                    >
                      {data.has_gps_or_meta ? "Present" : "Missing"}
                    </p>
                  </div>
                </div>

                {data.anomalies.length === 0 ? (
                  <div className="flex items-center gap-2 rounded-xl border border-emerald-400/25 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                    Clean dual-fisheye DJI Avata 360 container layout — ready for direct ingestion.
                  </div>
                ) : (
                  <div className="space-y-1 rounded-xl border border-amber-400/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
                    {data.anomalies.map((a, idx) => (
                      <div key={idx} className="flex items-center gap-2">
                        <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                        <span>{a}</span>
                      </div>
                    ))}
                  </div>
                )}

                <div className="overflow-hidden rounded-xl border border-white/[0.08]">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-white/[0.04] text-[#9aa0a8]">
                      <tr>
                        <th className="px-3.5 py-2.5 font-medium">#</th>
                        <th className="px-3.5 py-2.5 font-medium">Type</th>
                        <th className="px-3.5 py-2.5 font-medium">Codec / Tag</th>
                        <th className="px-3.5 py-2.5 font-medium">Resolution</th>
                        <th className="px-3.5 py-2.5 font-medium">FPS</th>
                        <th className="px-3.5 py-2.5 font-medium">Frames</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/[0.06]">
                      {data.streams.map((s) => (
                        <tr key={s.index} className="hover:bg-white/[0.02]">
                          <td className="mono-num px-3.5 py-2 text-[#9aa0a8]">{s.index}</td>
                          <td className="px-3.5 py-2 font-medium text-[#f1efe9]">{s.codec_type}</td>
                          <td className="mono-num px-3.5 py-2 text-[#cbd5e1]">
                            {s.codec_name || s.codec_tag || "—"}
                            {s.handler_name ? (
                              <span className="ml-1.5 text-[#6f7680]">({s.handler_name})</span>
                            ) : null}
                          </td>
                          <td className="mono-num px-3.5 py-2 text-[#cbd5e1]">
                            {s.width && s.height ? `${s.width}×${s.height}` : "—"}
                          </td>
                          <td className="mono-num px-3.5 py-2 text-[#cbd5e1]">
                            {s.r_frame_rate ?? "—"}
                          </td>
                          <td className="mono-num px-3.5 py-2 text-[#cbd5e1]">
                            {s.nb_frames ?? "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="flex items-center justify-end gap-3 pt-1">
                  <button
                    type="button"
                    onClick={onClose}
                    className="rounded-xl border border-white/10 bg-white/5 px-4 py-2 text-sm font-medium text-[#f1efe9] transition hover:bg-white/10"
                  >
                    Close
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const name = data.dataset_name;
                      onClose();
                      onLaunch(name);
                    }}
                    className="accent-ring inline-flex items-center gap-2 rounded-xl bg-[#f2c230] px-5 py-2 text-sm font-semibold text-[#14120c] transition hover:brightness-105"
                  >
                    <Play className="h-4 w-4 fill-current" />
                    Reconstruct This Clip
                  </button>
                </div>
              </div>
            )}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
