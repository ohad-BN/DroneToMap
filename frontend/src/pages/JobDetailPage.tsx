import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { motion } from "framer-motion";
import { AlertCircle, ArrowLeft, Box, Play, Square, Wifi, WifiOff } from "lucide-react";
import { ApiError, cancelJob, resumeJob } from "../api/client";
import { ArtifactsGallery } from "../components/ArtifactsGallery";
import { CompareE6Panel } from "../components/CompareE6Panel";
import { LogConsole } from "../components/LogConsole";
import { StageTimeline } from "../components/StageTimeline";
import { useToast } from "../components/ToastProvider";
import { VramGauge } from "../components/VramGauge";
import { useHealth } from "../hooks/useHealth";
import { useJobStream } from "../hooks/useJobStream";

export function JobDetailPage() {
  const { jobId } = useParams();
  const toast = useToast();
  const { health } = useHealth(5000);
  const { job, logLines, liveVramMb, wsConnected, loading, error, refresh } = useJobStream(jobId);
  const [busyAction, setBusyAction] = useState(false);

  const handleCancel = async () => {
    if (!jobId) return;
    setBusyAction(true);
    try {
      await cancelJob(jobId);
      toast.push("info", "Job cancelled", jobId);
      await refresh();
    } catch (err) {
      toast.push("error", "Cancel failed", err instanceof ApiError ? err.detail : String(err));
    } finally {
      setBusyAction(false);
    }
  };

  const handleResume = async () => {
    if (!jobId) return;
    setBusyAction(true);
    try {
      await resumeJob(jobId);
      toast.push("success", "Job resumed", "Skipping completed stages.");
      await refresh();
    } catch (err) {
      toast.push("error", "Resume failed", err instanceof ApiError ? err.detail : String(err));
    } finally {
      setBusyAction(false);
    }
  };

  if (loading && !job) {
    return (
      <div className="space-y-4">
        <div className="glass-panel h-24 animate-pulse rounded-2xl" />
        <div className="glass-panel h-40 animate-pulse rounded-2xl" />
        <div className="glass-panel h-60 animate-pulse rounded-2xl" />
      </div>
    );
  }

  if (error && !job) {
    return (
      <div className="glass-panel rounded-2xl p-8 text-center">
        <AlertCircle className="mx-auto h-10 w-10 text-rose-400" />
        <p className="mt-3 text-sm text-rose-200">{error}</p>
        <Link to="/jobs" className="mt-4 inline-block text-xs text-[#f2c230] underline">
          Back to Jobs
        </Link>
      </div>
    );
  }

  if (!job) return null;

  const hasScene = job.status === "completed" && Boolean(job.metrics?.scene_path);
  const canCancel = !job.read_only && (job.status === "queued" || job.status === "running");
  const canResume = !job.read_only && (job.status === "failed" || job.status === "cancelled");

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -8 }}
      className="space-y-6"
    >
      {/* Header */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-start">
        <div className="min-w-0">
          <Link
            to="/jobs"
            className="inline-flex items-center gap-1.5 text-xs text-[#9aa0a8] transition hover:text-white"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            All Jobs
          </Link>
          <div className="mt-2 flex flex-wrap items-center gap-2.5">
            <h1 className="font-display mono-num truncate text-2xl font-bold text-[#f1efe9] sm:text-3xl">
              {job.job_id}
            </h1>
            <span className="rounded-full border border-white/10 bg-white/[0.06] px-2.5 py-0.5 text-xs font-semibold capitalize text-[#f1efe9]">
              {job.status}
            </span>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                wsConnected ? "bg-emerald-400/15 text-emerald-300" : "bg-white/5 text-[#6f7680]"
              }`}
            >
              {wsConnected ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
              {wsConnected ? "Live" : "Idle"}
            </span>
          </div>
          <p className="mt-1 text-sm text-[#9aa0a8]">{job.dataset_name}</p>
          {(job.request?.engine_version ||
            job.metrics?.camera_mode ||
            job.metrics?.tier ||
            typeof job.metrics?.sampson_median_px === "number" ||
            typeof job.metrics?.cross_lens_overlap_px === "number" ||
            typeof job.metrics?.exp_matched_psnr_db === "number") && (
            <div className="mono-num mt-2 flex flex-wrap gap-1.5 text-[11px]">
              {job.request?.engine_version && (
                <span className="rounded-md bg-violet-400/15 px-2 py-0.5 font-medium text-violet-200">
                  {job.request.engine_version === "spirula"
                    ? `Spirula · ${job.request.spirula_quality ?? "best"}`
                    : job.request.engine_version === "native"
                      ? "DroneToMap C++"
                      : `Python ${job.request.engine_version.toUpperCase()}`}
                </span>
              )}
              {job.metrics?.camera_mode && (
                <span className="rounded-md bg-[#f2c230]/15 px-2 py-0.5 font-medium text-[#f2c230]">
                  {job.metrics.camera_mode === "single_lens" ? "Unstitched photos" : String(job.metrics.camera_mode)}
                </span>
              )}
              {job.metrics?.tier && (
                <span className="rounded-md bg-white/[0.06] px-2 py-0.5 uppercase text-[#cbd5e1]">
                  {String(job.metrics.tier)}
                </span>
              )}
              {typeof job.metrics?.sampson_median_px === "number" && (
                <span className="rounded-md bg-emerald-400/12 px-2 py-0.5 text-emerald-300">
                  Camera error {job.metrics.sampson_median_px.toFixed(3)} px
                </span>
              )}
              {typeof job.metrics?.cross_lens_overlap_px === "number" && (
                <span className="rounded-md bg-white/[0.06] px-2 py-0.5 text-[#cbd5e1]">
                  Cross-lens {job.metrics.cross_lens_overlap_px.toFixed(2)} px
                </span>
              )}
              {typeof job.metrics?.exp_matched_psnr_db === "number" && (
                <span className="rounded-md bg-sky-400/12 px-2 py-0.5 text-sky-300">
                  PSNR, colours matched {job.metrics.exp_matched_psnr_db.toFixed(2)} dB
                  {typeof job.metrics?.exp_matched_ssim === "number"
                    ? ` · SSIM ${job.metrics.exp_matched_ssim.toFixed(3)}`
                    : ""}
                </span>
              )}
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {canCancel && (
            <button
              type="button"
              disabled={busyAction}
              onClick={() => void handleCancel()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-rose-400/35 bg-rose-500/12 px-4 py-2 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-50"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Cancel Job
            </button>
          )}
          {canResume && (
            <button
              type="button"
              disabled={busyAction}
              onClick={() => void handleResume()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-400/35 bg-sky-500/12 px-4 py-2 text-xs font-semibold text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              Resume
            </button>
          )}
          {hasScene && (
            <Link
              to={`/viewer/${encodeURIComponent(job.job_id)}`}
              className="accent-ring inline-flex items-center gap-2 rounded-xl bg-[#f2c230] px-5 py-2.5 text-sm font-semibold text-[#14120c] transition hover:brightness-105"
            >
              <Box className="h-4 w-4" />
              Fly in 3D Viewer
            </Link>
          )}
        </div>
      </div>

      {job.error && (
        <div className="flex items-center gap-2.5 rounded-xl border border-rose-400/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{job.error}</span>
        </div>
      )}

      <StageTimeline
        stages={job.stages}
        progressPct={job.progress_pct}
        readOnly={job.read_only}
      />

      {health?.cuda_available !== false && (
        <VramGauge
          allocatedMb={liveVramMb ?? health?.vram_allocated_mb ?? 0}
          peakMb={job.peak_vram_mb}
          totalMb={health?.vram_total_mb || 8188}
          hardLimitMb={Math.min(health?.vram_hard_limit_mb || 7200, health?.vram_total_mb || 8188)}
        />
      )}

      <CompareE6Panel jobId={job.job_id} jobStatus={job.status} />

      <ArtifactsGallery jobId={job.job_id} jobStatus={job.status} />

      <LogConsole lines={logLines} />
    </motion.div>
  );
}
