import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import {
  Activity,
  Box,
  Database,
  Eye,
  FileVideo,
  HardDrive,
  Play,
  RefreshCw,
  Rocket,
  Search,
  Sparkles,
} from "lucide-react";
import { getDatasets, listJobs } from "../api/client";
import type { DatasetItem, JobRecord } from "../api/types";
import { ComputerNotice } from "../components/ComputerNotice";
import { LaunchJobModal } from "../components/LaunchJobModal";
import { OsvInspectModal } from "../components/OsvInspectModal";
import { UploadDropzone } from "../components/UploadDropzone";

function formatSize(mb: number): string {
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb.toFixed(1)} MB`;
}

function formatDate(unixS: number): string {
  return new Date(unixS * 1000).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

export function DatasetsPage() {
  const navigate = useNavigate();
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [inspectTarget, setInspectTarget] = useState<string | null>(null);
  const [launchTarget, setLaunchTarget] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [ds, js] = await Promise.all([getDatasets(), listJobs()]);
      setDatasets(ds);
      setJobs(js);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load workspace data.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const readyScenes = useMemo(() => {
    const completed = jobs.filter((j) => j.status === "completed" && Boolean(j.metrics?.scene_path));
    const isHero = (j: JobRecord) =>
      j.job_id.includes("m10_5_hero_") ||
      j.metrics?.tier === "ultra_plus" ||
      j.request?.tier === "ultra_plus";
    const isSingleLens = (j: JobRecord) =>
      isHero(j) ||
      j.metrics?.camera_mode === "single_lens" ||
      j.request?.camera_mode === "single_lens" ||
      j.job_id.includes("m10_") ||
      j.job_id.includes("m9_p4_");
    const scorePsnr = (j: JobRecord) =>
      typeof j.metrics?.exp_matched_psnr_db === "number"
        ? j.metrics.exp_matched_psnr_db
        : typeof j.metrics?.psnr_onpath_db === "number"
          ? j.metrics.psnr_onpath_db
          : -1;
    return completed.sort((a, b) => {
      const mkA = a.mock_mode ? 1 : 0;
      const mkB = b.mock_mode ? 1 : 0;
      if (mkA !== mkB) return mkA - mkB;
      const hA = isHero(a) ? 1 : 0;
      const hB = isHero(b) ? 1 : 0;
      if (hA !== hB) return hB - hA;
      const slA = isSingleLens(a) ? 1 : 0;
      const slB = isSingleLens(b) ? 1 : 0;
      if (slA !== slB) return slB - slA;
      const pa = scorePsnr(a);
      const pb = scorePsnr(b);
      if (pa !== pb) return pb - pa;
      return b.updated_ts - a.updated_ts;
    });
  }, [jobs]);

  const filteredDatasets = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return datasets;
    return datasets.filter(
      (d) => d.name.toLowerCase().includes(q) || d.source.toLowerCase().includes(q)
    );
  }, [datasets, query]);

  const featured = readyScenes[0] ?? null;

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -8 }}
      transition={{ duration: 0.22 }}
      className="space-y-8"
    >
      <ComputerNotice />

      {/* Hero / Ready-to-Fly Spotlight */}
      <section className="glass-panel relative overflow-hidden rounded-3xl p-6 sm:p-8">
        <div className="pointer-events-none absolute -right-24 -top-24 h-72 w-72 rounded-full bg-[#f2c230]/12 blur-3xl" />
        <div className="pointer-events-none absolute -bottom-24 left-10 h-60 w-60 rounded-full bg-sky-400/10 blur-3xl" />

        <div className="relative z-10 flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[#f2c230]/25 bg-[#f2c230]/10 px-3 py-1 text-[11px] font-semibold uppercase tracking-wider text-[#f2c230]">
              <Sparkles className="h-3.5 w-3.5" />
              Direct .OSV → 6DOF Gaussian Splatting
            </span>
            <h1 className="font-display mt-3 text-3xl font-bold leading-tight text-[#f1efe9] sm:text-4xl">
              From raw 360° drone video to a{" "}
              <span className="text-[#f2c230]">flyable 3D world</span>.
            </h1>
            <p className="mt-2.5 text-sm leading-relaxed text-[#9aa0a8]">
              Upload raw DJI <span className="mono-num">.OSV</span> clips, inspect dual-fisheye telemetry,
              turn them into 3D models on this computer, and fly through them live.
            </p>
          </div>

          {featured && (
            <motion.div
              whileHover={{ y: -2 }}
              transition={{ type: "spring", stiffness: 360, damping: 24 }}
              className="w-full max-w-sm rounded-2xl border border-white/[0.1] bg-[#0e1014]/75 p-4 backdrop-blur-md"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-emerald-300">
                  {featured.job_id.includes("m10_5_hero_") ||
                  featured.metrics?.tier === "ultra_plus" ||
                  featured.request?.tier === "ultra_plus"
                    ? "Class Demo ★ · 1536px Ultra+"
                    : "Ready to Fly"}
                </span>
                <span className="mono-num text-[11px] text-[#9aa0a8]">{featured.job_id}</span>
              </div>
              <p className="mt-1 truncate text-sm font-semibold text-[#f1efe9]">
                {featured.dataset_name}
              </p>
              <div className="mt-3 flex flex-wrap gap-1.5 text-[11px]">
                {(featured.metrics.camera_mode === "single_lens" ||
                  featured.request?.camera_mode === "single_lens" ||
                  featured.job_id.includes("m9_p4_") ||
                  featured.job_id.includes("m10_")) && (
                  <span className="mono-num rounded-md bg-[#f2c230]/15 px-2 py-0.5 font-medium text-[#f2c230]">
                    single_lens
                  </span>
                )}
                {typeof featured.metrics.exp_matched_psnr_db === "number" ? (
                  <span className="mono-num rounded-md bg-sky-400/12 px-2 py-0.5 text-sky-300">
                    {featured.metrics.exp_matched_psnr_db.toFixed(2)} dB exp
                  </span>
                ) : (
                  typeof featured.metrics.psnr_onpath_db === "number" && (
                    <span className="mono-num rounded-md bg-white/[0.06] px-2 py-0.5 text-[#cbd5e1]">
                      {featured.metrics.psnr_onpath_db.toFixed(2)} dB
                    </span>
                  )
                )}
                {typeof featured.metrics.fps_median === "number" && (
                  <span className="mono-num rounded-md bg-emerald-400/12 px-2 py-0.5 text-emerald-300">
                    {featured.metrics.fps_median.toFixed(0)} FPS
                  </span>
                )}
                {typeof featured.metrics.gaussian_count === "number" && (
                  <span className="mono-num rounded-md bg-white/[0.06] px-2 py-0.5 text-[#cbd5e1]">
                    {(featured.metrics.gaussian_count / 1000).toFixed(0)}k GS
                  </span>
                )}
                <span className="mono-num rounded-md bg-white/[0.06] px-2 py-0.5 text-[#cbd5e1]">
                  {featured.peak_vram_mb.toFixed(0)} MB
                </span>
              </div>
              <div className="mt-4 flex gap-2">
                <Link
                  to={`/viewer/${encodeURIComponent(featured.job_id)}`}
                  className="accent-ring inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-[#f2c230] px-4 py-2 text-sm font-semibold text-[#14120c] transition hover:brightness-105"
                >
                  <Box className="h-4 w-4" />
                  Fly in 3D
                </Link>
                <Link
                  to={`/jobs/${encodeURIComponent(featured.job_id)}`}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-xs font-medium text-[#f1efe9] transition hover:bg-white/10"
                >
                  <Activity className="h-3.5 w-3.5" />
                  e6 Report
                </Link>
              </div>
            </motion.div>
          )}
        </div>

        {/* Additional completed scenes strip */}
        {readyScenes.length > 1 && (
          <div className="relative z-10 mt-6 flex flex-wrap gap-2 border-t border-white/[0.07] pt-4">
            <span className="mr-1 self-center text-xs text-[#9aa0a8]">Completed scenes:</span>
            {readyScenes.map((scene) => (
              <Link
                key={scene.job_id}
                to={`/viewer/${encodeURIComponent(scene.job_id)}`}
                className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-xs text-[#e2e8f0] transition hover:border-[#f2c230]/50 hover:text-[#f2c230]"
              >
                <Play className="h-3 w-3 fill-current" />
                <span className="mono-num">{scene.job_id}</span>
              </Link>
            ))}
          </div>
        )}
      </section>

      {/* Streamed Upload Dropzone */}
      <UploadDropzone onUploaded={() => void loadAll()} />

      {/* Raw .OSV Clips Library */}
      <section className="space-y-4">
        <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
          <div className="flex items-center gap-2.5">
            <Database className="h-5 w-5 text-[#f2c230]" />
            <h2 className="font-display text-xl font-bold text-[#f1efe9]">Raw .OSV Library</h2>
            <span className="mono-num rounded-full bg-white/[0.07] px-2.5 py-0.5 text-xs text-[#cbd5e1]">
              {datasets.length}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <div className="relative flex-1 sm:w-64">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#6f7680]" />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter clips…"
                className="accent-ring w-full rounded-xl border border-white/10 bg-[#15171c] py-2 pl-9 pr-3 text-sm text-[#f1efe9] placeholder:text-[#6f7680]"
              />
            </div>
            <button
              type="button"
              onClick={() => void loadAll()}
              className="inline-flex h-[38px] w-[38px] shrink-0 items-center justify-center rounded-xl border border-white/10 bg-[#15171c] text-[#9aa0a8] transition hover:border-white/25 hover:text-white"
              aria-label="Refresh datasets"
            >
              <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-400/25 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        )}

        {loading && datasets.length === 0 ? (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
            {[0, 1, 2].map((i) => (
              <div key={i} className="glass-panel h-44 animate-pulse rounded-2xl" />
            ))}
          </div>
        ) : filteredDatasets.length === 0 ? (
          <div className="glass-panel rounded-2xl p-10 text-center">
            <FileVideo className="mx-auto h-10 w-10 text-[#6f7680]" />
            <p className="mt-3 text-sm font-medium text-[#f1efe9]">
              {query ? "No clips match your search." : "No raw .OSV files found yet."}
            </p>
            <p className="mt-1 text-xs text-[#9aa0a8]">
              Upload a DJI <span className="mono-num">.OSV</span> file above or place footage in{" "}
              <span className="mono-num">..\data\</span>.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
            {filteredDatasets.map((item, idx) => (
              <motion.article
                key={`${item.source}-${item.name}`}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: Math.min(idx * 0.04, 0.2), duration: 0.22 }}
                whileHover={{ y: -3 }}
                className="glass-panel group flex flex-col justify-between rounded-2xl p-5 transition-colors hover:border-white/20"
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-white/[0.06] text-[#f2c230] transition group-hover:bg-[#f2c230]/15">
                      <FileVideo className="h-5 w-5" />
                    </div>
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider ${
                        item.source === "uploads"
                          ? "bg-sky-400/15 text-sky-300"
                          : "bg-white/[0.07] text-[#cbd5e1]"
                      }`}
                    >
                      {item.source === "uploads" ? "Uploaded" : "Local Data"}
                    </span>
                  </div>

                  <h3
                    className="mt-4 truncate font-medium text-[#f1efe9]"
                    title={item.name}
                  >
                    {item.name}
                  </h3>

                  <div className="mono-num mt-2 flex items-center gap-3 text-xs text-[#9aa0a8]">
                    <span className="inline-flex items-center gap-1">
                      <HardDrive className="h-3.5 w-3.5" />
                      {formatSize(item.size_mb)}
                    </span>
                    <span>·</span>
                    <span>{formatDate(item.modified_ts)}</span>
                  </div>
                </div>

                <div className="mt-5 flex gap-2">
                  <button
                    type="button"
                    onClick={() => setInspectTarget(item.name)}
                    className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2 text-xs font-medium text-[#f1efe9] transition hover:border-white/25 hover:bg-white/[0.08]"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    Inspect
                  </button>
                  <button
                    type="button"
                    onClick={() => setLaunchTarget(item.name)}
                    className="accent-ring inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-[#f2c230] px-3 py-2 text-xs font-semibold text-[#14120c] transition hover:brightness-105"
                  >
                    <Rocket className="h-3.5 w-3.5" />
                    Reconstruct
                  </button>
                </div>
              </motion.article>
            ))}
          </div>
        )}
      </section>

      <OsvInspectModal
        datasetName={inspectTarget}
        onClose={() => setInspectTarget(null)}
        onLaunch={(name) => setLaunchTarget(name)}
      />
      <LaunchJobModal
        datasetName={launchTarget}
        onClose={() => setLaunchTarget(null)}
        onCreated={(job) => {
          setLaunchTarget(null);
          navigate(`/jobs/${encodeURIComponent(job.job_id)}`);
        }}
      />
    </motion.div>
  );
}
