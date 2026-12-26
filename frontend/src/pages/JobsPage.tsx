import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { Activity, Box, Eye, RefreshCw, Search, Zap } from "lucide-react";
import { listJobs } from "../api/client";
import type { JobRecord, JobStatus } from "../api/types";

type FilterKey = "all" | "active" | "completed" | "failed" | "cancelled";

const STATUS_STYLE: Record<JobStatus, string> = {
  queued: "bg-sky-400/15 text-sky-300",
  running: "bg-[#f2c230]/15 text-[#f2c230]",
  completed: "bg-emerald-400/15 text-emerald-300",
  failed: "bg-rose-400/15 text-rose-300",
  cancelled: "bg-white/10 text-[#9aa0a8]",
};

export function JobsPage() {
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState<FilterKey>("all");
  const [query, setQuery] = useState("");

  const fetchJobs = useCallback(async () => {
    try {
      const data = await listJobs();
      setJobs(data);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchJobs();
  }, [fetchJobs]);

  useEffect(() => {
    const hasActive = jobs.some((j) => j.status === "queued" || j.status === "running");
    if (!hasActive) return;
    const timer = window.setInterval(() => void fetchJobs(), 3500);
    return () => window.clearInterval(timer);
  }, [jobs, fetchJobs]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return jobs.filter((j) => {
      if (filter === "active" && j.status !== "queued" && j.status !== "running") return false;
      if (filter !== "all" && filter !== "active" && j.status !== filter) return false;
      if (q && !j.job_id.toLowerCase().includes(q) && !j.dataset_name.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [jobs, filter, query]);

  const tabs: Array<{ key: FilterKey; label: string }> = [
    { key: "all", label: "All" },
    { key: "active", label: "Active" },
    { key: "completed", label: "Completed" },
    { key: "failed", label: "Failed" },
    { key: "cancelled", label: "Cancelled" },
  ];

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -8 }}
      className="space-y-6"
    >
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <div className="flex items-center gap-2 text-[#f2c230]">
            <Activity className="h-5 w-5" />
            <span className="text-xs font-semibold uppercase tracking-wider">Orchestrator</span>
          </div>
          <h1 className="font-display mt-1 text-3xl font-bold text-[#f1efe9]">Pipeline Jobs</h1>
          <p className="mt-1 text-sm text-[#9aa0a8]">
            Single-GPU FIFO queue with resumable stage checkpoints and pre-built scenes.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#6f7680]" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search jobs…"
              className="accent-ring w-48 rounded-xl border border-white/10 bg-[#15171c] py-2 pl-9 pr-3 text-sm text-[#f1efe9] placeholder:text-[#6f7680]"
            />
          </div>
          <button
            type="button"
            onClick={() => void fetchJobs()}
            className="inline-flex h-[38px] w-[38px] items-center justify-center rounded-xl border border-white/10 bg-[#15171c] text-[#9aa0a8] transition hover:text-white"
            aria-label="Refresh jobs"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      {/* Filter pills */}
      <div className="flex flex-wrap gap-2">
        {tabs.map((t) => {
          const active = filter === t.key;
          return (
            <button
              key={t.key}
              type="button"
              onClick={() => setFilter(t.key)}
              className={`rounded-full border px-3.5 py-1.5 text-xs font-medium transition ${
                active
                  ? "border-[#f2c230] bg-[#f2c230] text-[#14120c]"
                  : "border-white/10 bg-white/[0.04] text-[#9aa0a8] hover:text-white"
              }`}
            >
              {t.label}
            </button>
          );
        })}
      </div>

      {loading && jobs.length === 0 ? (
        <div className="space-y-3">
          {[0, 1, 2].map((i) => (
            <div key={i} className="glass-panel h-24 animate-pulse rounded-2xl" />
          ))}
        </div>
      ) : filtered.length === 0 ? (
        <div className="glass-panel rounded-2xl p-10 text-center text-sm text-[#9aa0a8]">
          No jobs match the current filter. Launch one from the{" "}
          <Link to="/" className="text-[#f2c230] underline">
            Datasets page
          </Link>
          .
        </div>
      ) : (
        <div className="space-y-3">
          {filtered.map((job, idx) => {
            const hasScene = job.status === "completed" && Boolean(job.metrics?.scene_path);
            return (
              <motion.article
                key={job.job_id}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: Math.min(idx * 0.03, 0.18) }}
                className="glass-panel flex flex-col justify-between gap-4 rounded-2xl p-5 sm:flex-row sm:items-center"
              >
                <div className="min-w-0 flex-1 space-y-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ${STATUS_STYLE[job.status]}`}>
                      {job.status}
                    </span>
                    <span className="mono-num text-sm font-semibold text-[#f1efe9]">{job.job_id}</span>
                    {job.read_only && (
                      <span className="rounded-full border border-white/10 bg-white/[0.05] px-2 py-0.5 text-[10px] text-[#cbd5e1]">
                        Pre-Built
                      </span>
                    )}
                    {job.mock_mode && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-sky-400/15 px-2 py-0.5 text-[10px] text-sky-300">
                        <Zap className="h-2.5 w-2.5" />
                        Mock
                      </span>
                    )}
                  </div>
                  <p className="truncate text-xs text-[#9aa0a8]">
                    {job.dataset_name}
                    {job.current_stage ? ` · running ${job.current_stage}` : ""}
                  </p>
                  <div className="flex items-center gap-3">
                    <div className="h-1.5 w-40 overflow-hidden rounded-full bg-white/10">
                      <div
                        className="h-full rounded-full bg-[#f2c230]"
                        style={{ width: `${job.progress_pct}%` }}
                      />
                    </div>
                    <span className="mono-num text-[11px] text-[#cbd5e1]">
                      {job.progress_pct.toFixed(0)}%
                    </span>
                    <span className="mono-num text-[11px] text-[#9aa0a8]">
                      {job.peak_vram_mb.toFixed(0)} MB peak
                    </span>
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <Link
                    to={`/jobs/${encodeURIComponent(job.job_id)}`}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 bg-white/[0.05] px-3.5 py-2 text-xs font-medium text-[#f1efe9] transition hover:bg-white/10"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    Inspect
                  </Link>
                  {hasScene && (
                    <Link
                      to={`/viewer/${encodeURIComponent(job.job_id)}`}
                      className="accent-ring inline-flex items-center gap-1.5 rounded-xl bg-[#f2c230] px-3.5 py-2 text-xs font-semibold text-[#14120c] transition hover:brightness-105"
                    >
                      <Box className="h-3.5 w-3.5" />
                      Fly in 3D
                    </Link>
                  )}
                </div>
              </motion.article>
            );
          })}
        </div>
      )}
    </motion.div>
  );
}
