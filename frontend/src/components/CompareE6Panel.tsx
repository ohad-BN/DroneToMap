import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { AlertTriangle, CheckCircle2, Gauge, TrendingUp } from "lucide-react";
import { ApiError, compareJobE6 } from "../api/client";
import type { CompareE6Response, JobStatus } from "../api/types";

function fmtVal(val: number | null, suffix = "", signed = false): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "n/a";
  const prefix = signed && val > 0 ? "+" : "";
  return `${prefix}${val}${suffix}`;
}

export interface CompareE6PanelProps {
  jobId?: string;
  jobStatus?: JobStatus;
  data?: CompareE6Response | null;
}

export function CompareE6Panel({ jobId, jobStatus, data: propData }: CompareE6PanelProps) {
  const [fetched, setFetched] = useState<CompareE6Response | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (propData !== undefined) return;
    if (!jobId) return;
    if (jobStatus !== undefined && jobStatus !== "completed") {
      setFetched(null);
      setLoading(false);
      return;
    }
    let active = true;
    setLoading(true);
    setError(null);
    compareJobE6(jobId)
      .then((res) => {
        if (active) setFetched(res);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof ApiError && err.status === 404 ? null : err instanceof Error ? err.message : "Failed to load e6 comparison.");
        setFetched(null);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [jobId, jobStatus, propData]);

  const data = propData !== undefined ? propData : fetched;

  if (loading) {
    return <div className="glass-panel h-60 animate-pulse rounded-2xl" />;
  }
  if (error) {
    return (
      <div className="rounded-2xl border border-rose-400/25 bg-rose-500/10 p-5 text-sm text-rose-200">
        {error}
      </div>
    );
  }
  if (!data) {
    return null;
  }

  const rows: Array<{ label: string; value: string; note: string }> = [
    { label: "Total Speedup", value: fmtVal(data.speedups.total_x, "×"), note: "vs legacy drone360 e6" },
    { label: "Pose Speedup", value: fmtVal(data.speedups.pose_x, "×"), note: "vs COLMAP SfM" },
    {
      label: "ΔPSNR (on-path)",
      value: fmtVal(data.deltas.psnr_onpath_db, " dB", true),
      note: "held-out view fidelity",
    },
    { label: "ΔSSIM (on-path)", value: fmtVal(data.deltas.ssim_onpath, "", true), note: "structural similarity" },
    { label: "ΔLPIPS (on-path)", value: fmtVal(data.deltas.lpips_onpath, "", true), note: "lower is better" },
    {
      label: "ΔPSNR (off-path 1–4 m)",
      value: fmtVal(data.deltas.psnr_offpath_1_4m_db, " dB", true),
      note: "novel viewpoint test",
    },
    {
      label: "ΔClosure (horizontal)",
      value: fmtVal(data.deltas.path_closure_horiz_m, " m", true),
      note: "loop drift delta",
    },
    {
      label: "ΔClosure (vertical)",
      value: fmtVal(data.deltas.path_closure_vert_m, " m", true),
      note: "indoor height delta",
    },
  ];

  return (
    <motion.section
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="glass-panel rounded-2xl p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-4">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-[#f2c230]">
            Baseline Regression Audit
          </p>
          <h2 className="font-display mt-0.5 text-lg font-bold text-[#f1efe9]">
            <span className="mono-num">{data.candidate_run_id}</span> vs legacy{" "}
            <span className="mono-num text-[#f2c230]">{data.baseline_run_id}</span>
          </h2>
        </div>

        <span
          className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
            data.vram.pass
              ? "bg-emerald-400/15 text-emerald-300"
              : "bg-rose-400/15 text-rose-300"
          }`}
        >
          {data.vram.pass ? (
            <CheckCircle2 className="h-3.5 w-3.5" />
          ) : (
            <AlertTriangle className="h-3.5 w-3.5" />
          )}
          VRAM {data.vram.pass ? "PASS" : "FAIL"}
        </span>
      </div>

      {/* KPI cards */}
      <div className="mt-5 grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] p-4">
          <div className="flex items-center gap-1.5 text-xs text-[#9aa0a8]">
            <TrendingUp className="h-3.5 w-3.5 text-emerald-400" />
            Total Speedup
          </div>
          <p className="mono-num mt-1.5 text-2xl font-bold text-[#f1efe9]">
            {fmtVal(data.speedups.total_x, "×")}
          </p>
        </div>
        <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] p-4">
          <div className="flex items-center gap-1.5 text-xs text-[#9aa0a8]">
            <Gauge className="h-3.5 w-3.5 text-[#f2c230]" />
            Pose Speedup
          </div>
          <p className="mono-num mt-1.5 text-2xl font-bold text-[#f2c230]">
            {fmtVal(data.speedups.pose_x, "×")}
          </p>
        </div>
        <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] p-4">
          <div className="text-xs text-[#9aa0a8]">ΔPSNR (On-Path)</div>
          <p className="mono-num mt-1.5 text-2xl font-bold text-[#f1efe9]">
            {fmtVal(data.deltas.psnr_onpath_db, " dB", true)}
          </p>
        </div>
        <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] p-4">
          <div className="text-xs text-[#9aa0a8]">Peak VRAM</div>
          <p className="mono-num mt-1.5 text-2xl font-bold text-[#f1efe9]">
            {data.vram.peak_vram_mb}
            <span className="ml-1 text-xs font-normal text-[#9aa0a8]">/ {data.vram.limit_mb} MB</span>
          </p>
        </div>
      </div>

      {/* Exact verbatim delta table */}
      <div className="mt-5 overflow-hidden rounded-xl border border-white/[0.08]">
        <table className="w-full text-left text-xs">
          <thead className="bg-white/[0.04] text-[#9aa0a8]">
            <tr>
              <th className="px-4 py-2.5 font-medium">Metric</th>
              <th className="px-4 py-2.5 font-medium">Exact Value / Delta</th>
              <th className="hidden px-4 py-2.5 font-medium sm:table-cell">Note</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/[0.06]">
            {rows.map((r) => (
              <tr key={r.label} className="hover:bg-white/[0.02]">
                <td className="px-4 py-2.5 font-medium text-[#f1efe9]">{r.label}</td>
                <td className="mono-num px-4 py-2.5 font-semibold text-[#cbd5e1]">{r.value}</td>
                <td className="hidden px-4 py-2.5 text-[#6f7680] sm:table-cell">{r.note}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {data.warnings.length > 0 && (
        <div className="mt-4 space-y-2">
          {data.warnings.map((w, idx) => (
            <div
              key={idx}
              className="flex items-start gap-2.5 rounded-xl border border-amber-400/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <span>{w}</span>
            </div>
          ))}
        </div>
      )}
    </motion.section>
  );
}
