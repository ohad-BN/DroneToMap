import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ChevronDown,
  Cpu,
  HardDrive,
  Layers,
  MemoryStick,
  Rocket,
  SlidersHorizontal,
  Sparkles,
  Star,
  X,
  Zap,
} from "lucide-react";
import { ApiError, createJob, getTiers, listJobs } from "../api/client";
import type { EnginesInfo, EngineVersion, JobRecord, RepairBackend, SpirulaQuality, TierId, TierSpec } from "../api/types";
import { EnginePicker, SPIRULA_LEVELS, spirulaEtaS } from "./EnginePicker";
import { useToast } from "./ToastProvider";

const DEFAULT_TIERS: TierSpec[] = [
  {
    id: "quick",
    label: "Quick / 6 GB",
    target_gpu: "6 GB RTX / low RAM",
    m1_resize: 2048,
    m3_work_res: 768,
    m4_work_res: 768,
    iters: 16_000,
    max_gaussians: 600_000,
    grow_grad2d: 0.00075,
    refine_every: 150,
    reset_every: 3000,
    kf_spacing_s: 1.1,
    kf_cap: 110,
    est_120s_min_s: 660,
    est_120s_max_s: 780,
    peak_vram_mb_est: 1500,
    est_ram_120s_mb: 1800,
  },
  {
    id: "standard",
    label: "Standard",
    target_gpu: "RTX 4070 8 GB",
    m1_resize: 2560,
    m3_work_res: 1024,
    m4_work_res: 1024,
    iters: 20_000,
    max_gaussians: 900_000,
    grow_grad2d: 0.00075,
    refine_every: 150,
    reset_every: 3000,
    kf_spacing_s: 0.92,
    kf_cap: 135,
    est_120s_min_s: 1140,
    est_120s_max_s: 1320,
    peak_vram_mb_est: 2500,
    est_ram_120s_mb: 3800,
  },
  {
    id: "ultra",
    label: "Ultra Detail",
    target_gpu: "8+ GB RTX / desktop",
    m1_resize: 3200,
    m3_work_res: 1024,
    m4_work_res: 1024,
    iters: 25_000,
    max_gaussians: 1_200_000,
    grow_grad2d: 0.0005,
    refine_every: 100,
    reset_every: 3000,
    kf_spacing_s: 0.65,
    kf_cap: 190,
    est_120s_min_s: 1800,
    est_120s_max_s: 2100,
    peak_vram_mb_est: 3000,
    est_ram_120s_mb: 5500,
  },
  {
    id: "ultra_plus",
    label: "Ultra+",
    target_gpu: "8+ GB RTX (>= 16 GB RAM)",
    m1_resize: 3200,
    m3_work_res: 1024,
    m4_work_res: 1536,
    iters: 7_500,
    max_gaussians: 2_200_000,
    grow_grad2d: 0.00025,
    refine_every: 100,
    reset_every: 3000,
    kf_spacing_s: 0.35,
    kf_cap: 300,
    est_120s_min_s: 3600,
    est_120s_max_s: 4800,
    peak_vram_mb_est: 4500,
    est_ram_120s_mb: 7200,
    recommended_default: true,
    chunked: true,
    importance_sampling: true,
  },
];

function ultraPlusAdaptive(durS: number) {
  const hero = durS <= 35;
  const chunkLengthM = hero ? 22 : 25;
  const estChunks = Math.max(1, Math.round((Math.max(1, durS) * 1.7) / chunkLengthM));
  return {
    hero,
    workRes: hero ? 1536 : 1280,
    chunkLengthM,
    overlapKfs: 4,
    maxTotalGs: hero ? 2_200_000 : 3_200_000,
    chunkMaxGs: hero ? 1_100_000 : 850_000,
    estChunks,
    peakVramMb: hero ? 4000 : 4800,
  };
}

const HIGH_DETAIL_GS = 3_000_000;

/** Steps and splat limit of the C++ engine; the server applies the same rule (resolve_native_params in tiers.py). */
function nativePlan(tier: TierSpec | undefined, durS: number) {
  const longer = Math.min(3, Math.max(1, durS / 120));
  return {
    iters: Math.round(((tier?.native_iters ?? 23_500) * longer) / 100) * 100,
    maxGs: Math.min(4_000_000, Math.round(((tier?.native_max_gaussians ?? 1_500_000) * longer) / 10_000) * 10_000),
  };
}

/** Disk for the training images, deleted afterwards: about 3 keyframes a second, 10 images each. */
function nativeDiskGb(durS: number, workRes: number): number {
  return (durS * 3 * 10 * workRes * workRes * 3) / 1024 ** 3;
}

interface NativeRun {
  iters: number;
  durS: number;
  workRes: number;
  maxGs: number;
}

/** From a 120 s flight on an RTX 4070 Laptop: 4.3 min of training for 23,500 steps at 1024 px and 1.5 million splats. */
function nativeSeconds({ iters, durS, workRes, maxGs }: NativeRun) {
  return {
    train: 260 * (iters / 23_500) * Math.pow(workRes / 1024, 1.35) * Math.max(1, maxGs / 1_500_000),
    rest: (420 * durS) / 120 + 60,
  };
}

/** How many times slower this computer was than expected in its last finished job of an engine; null without one. */
export function measuredSlowdown(
  jobs: JobRecord[],
  engine: "native" | "spirula" = "native",
  levels?: EnginesInfo["spirula"]["levels"]
): { train: number; rest: number } | null {
  const done = jobs
    .filter((j) => j.status === "completed" && !j.mock_mode && j.request?.engine_version === engine && j.started_ts && j.finished_ts)
    .sort((a, b) => (b.finished_ts ?? 0) - (a.finished_ts ?? 0));
  for (const { request, stages, started_ts, finished_ts } of done) {
    const trainS = stages.find((s) => s.name === "train" && s.status === "completed")?.elapsed_s ?? 0;
    const { iters, work_res, max_gaussians } = request ?? {};
    const durS = (request?.slice_end_s ?? 0) - (request?.slice_start_s ?? 0);
    const restS = (finished_ts ?? 0) - (started_ts ?? 0) - trainS;
    if (trainS > 0 && restS > 0 && durS > 0 && iters && work_res && max_gaussians) {
      const expected = nativeSeconds({ iters, durS, workRes: work_res, maxGs: max_gaussians });
      if (engine === "spirula") {
        const level = levels?.[request?.spirula_quality ?? "best"];
        if (!level) continue;
        expected.train = level.train_s;
      }
      return { train: trainS / expected.train, rest: restS / expected.rest };
    }
  }
  return null;
}

function nativeEtaS(run: NativeRun, slowdown: { train: number; rest: number } | null): number {
  const { train, rest } = nativeSeconds(run);
  return Math.round(train * (slowdown?.train ?? 1) + rest * (slowdown?.rest ?? 1));
}

function estimateKfs(tier: TierSpec, durS: number): number {
  const dur = Math.max(1, durS);
  return Math.max(35, Math.min(tier.kf_cap, Math.round(dur / tier.kf_spacing_s)));
}

function estimateRamMb(tier: TierSpec, durS: number, workRes: number): number {
  const kfs = estimateKfs(tier, durS);
  return (kfs * 10 * workRes * workRes * 3) / (1024 * 1024);
}

function estimateTotalEtaS(
  tier: TierSpec,
  durS: number,
  workRes: number,
  iters: number,
  repairBlindspots: boolean
): number {
  const dur = Math.max(1, durS);
  const durScale = dur / 120;
  const resizeFactor = Math.pow(tier.m1_resize / 2560, 0.7);
  const extractS = Math.max(15, 270 * durScale * resizeFactor);
  const m3Factor = tier.m3_work_res <= 768 ? 0.72 : 1.0;
  const poseS = Math.max(20, 215 * durScale * m3Factor);
  let trainS: number;
  if (tier.id === "ultra_plus") {
    const up = ultraPlusAdaptive(dur);
    const perChunkS = up.hero ? 560 : 480;
    const polishS = up.hero ? 90 : 120;
    trainS = up.estChunks * perChunkS + polishS;
  } else {
    const resFactor = Math.pow(workRes / 1024, 1.35);
    const iterFactor = iters / 20_000;
    const densityFactor = tier.id === "ultra" ? 1.15 : 1.0;
    trainS = Math.max(90, 994 * iterFactor * resFactor * densityFactor);
  }
  const bsS = repairBlindspots ? 60 : 0;
  return Math.round(extractS + poseS + trainS + bsS + 12);
}

function formatEta(totalS: number): string {
  const mins = Math.max(1, Math.round(totalS / 60));
  if (mins < 60) return `~${mins} min`;
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  return m > 0 ? `~${h}h ${m}m` : `~${h}h`;
}

function formatGsCap(gs: number): string {
  if (gs >= 1_000_000) return `${(gs / 1_000_000).toFixed(1)}M GS`;
  return `${Math.round(gs / 1000)}k GS`;
}

export interface LaunchJobModalProps {
  datasetName: string | null;
  onClose: () => void;
  onCreated: (job: JobRecord) => void;
}

export function LaunchJobModal({ datasetName, onClose, onCreated }: LaunchJobModalProps) {
  const toast = useToast();
  const [tiers, setTiers] = useState<TierSpec[]>(DEFAULT_TIERS);
  const [recommendedTier, setRecommendedTier] = useState<TierId>("ultra_plus");
  const [availRamMb, setAvailRamMb] = useState<number>(0);
  const [totalRamMb, setTotalRamMb] = useState<number>(0);
  const [nvmeFreeGb, setNvmeFreeGb] = useState<number>(0);

  const [selectedTierId, setSelectedTierId] = useState<TierId>("ultra_plus");
  const [sliceStart, setSliceStart] = useState(15);
  const [sliceEnd, setSliceEnd] = useState(40);
  const [workRes, setWorkRes] = useState(1536);
  const [iters, setIters] = useState(7_500);
  const [maxGaussians, setMaxGaussians] = useState(2_200_000);
  const [repairBlindspots, setRepairBlindspots] = useState(false);
  const [repairBackend, setRepairBackend] = useState<RepairBackend>("telea_depth");
  const [engineVersion, setEngineVersion] = useState<EngineVersion>("v2");
  const [nativeReady, setNativeReady] = useState<boolean | null>(null);
  const [nativeRes, setNativeRes] = useState(1024);
  const [nativeIters, setNativeIters] = useState<number | null>(null); // null: the recipe for this flight length
  const [nativeMaxGs, setNativeMaxGs] = useState<number | null>(null);
  const [engines, setEngines] = useState<EnginesInfo | null>(null);
  const [spirulaQuality, setSpirulaQuality] = useState<SpirulaQuality>("best");
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [indoor, setIndoor] = useState(false);
  const [highDetail, setHighDetail] = useState(false);
  const isNative = engineVersion === "native";
  const isSpirula = engineVersion === "spirula";
  const [mockMode, setMockMode] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const slowdown = useMemo(() => measuredSlowdown(jobs), [jobs]);
  const levels = engines?.spirula.levels;
  const spirulaSlowdown = useMemo(() => measuredSlowdown(jobs, "spirula", levels), [jobs, levels]);

  const applyTier = (spec: TierSpec, durS = Math.max(1, sliceEnd - sliceStart)) => {
    setSelectedTierId(spec.id);
    if (spec.id === "ultra_plus") {
      const up = ultraPlusAdaptive(durS);
      setWorkRes(up.workRes);
      setIters(7_500);
      setMaxGaussians(up.maxTotalGs);
    } else {
      setWorkRes(spec.m4_work_res);
      setIters(spec.iters);
      setMaxGaussians(spec.max_gaussians);
    }
  };

  useEffect(() => {
    if (!datasetName) return;
    setSubmitError(null);
    let active = true;
    const ctrl = new AbortController();

    void getTiers(ctrl.signal)
      .then((res) => {
        if (!active) return;
        const nextTiers = Array.isArray(res.tiers) && res.tiers.length > 0 ? res.tiers : DEFAULT_TIERS;
        setTiers(nextTiers);
        setAvailRamMb(res.avail_ram_mb ?? 0);
        setTotalRamMb(res.ram_total_mb ?? 0);
        setNvmeFreeGb(res.nvme_cache_free_gb ?? 0);
        setNativeReady(res.native_engine_ready ?? null);
        // The C++ engine needs so little memory that its measured recipe fits every supported GPU.
        const recommended = res.native_engine_ready ? "standard" : res.recommended_tier;
        setEngines(res.engines ?? null);
        const canNative = res.engines ? res.engines.native.available : res.native_engine_ready;
        const canSpirula = res.engines && res.engines.spirula.level !== "unsupported";
        // Without an NVIDIA card nothing else can run, so a refusal is shown for Spirula too.
        if (canNative) setEngineVersion("native");
        else if (canSpirula || res.engines?.nvidia === false) setEngineVersion("spirula");
        if (res.engines?.spirula.level === "slow") setSpirulaQuality("fast");
        setRecommendedTier(recommended);
        const recSpec = nextTiers.find((t) => t.id === recommended) ?? nextTiers[0];
        if (recSpec) applyTier(recSpec, 25);
      })
      .catch(() => {
        // Keep built-in defaults if /api/tiers is temporarily unavailable
      });
    void listJobs(ctrl.signal)
      .then((jobs) => active && setJobs(jobs))
      .catch(() => {
        // The estimate is then the one of the reference computer
      });

    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      active = false;
      ctrl.abort();
      window.removeEventListener("keydown", onKey);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetName, onClose]);

  const activeTier = useMemo(
    () => tiers.find((t) => t.id === selectedTierId) ?? tiers[tiers.length - 1] ?? DEFAULT_TIERS[3],
    [tiers, selectedTierId]
  );

  const sliceDurationS = Math.max(0, sliceEnd - sliceStart);
  const sliceError =
    !Number.isFinite(sliceStart) || sliceStart < 0
      ? "Start time must be 0 or greater."
      : !Number.isFinite(sliceEnd) || sliceEnd <= sliceStart
        ? "End time must be strictly greater than start time."
        : null;

  const upAdaptive = useMemo(
    () => ultraPlusAdaptive(Math.max(1, sliceDurationS || 25)),
    [sliceDurationS]
  );
  const recipe = nativePlan(tiers.find((t) => t.id === "standard"), Math.max(1, sliceDurationS));
  const native = { iters: nativeIters ?? recipe.iters, maxGs: nativeMaxGs ?? (highDetail ? Math.max(HIGH_DETAIL_GS, recipe.maxGs) : recipe.maxGs) };
  const effectiveRes = isNative ? nativeRes : activeTier.id === "ultra_plus" ? upAdaptive.workRes : workRes;
  const effectiveMaxGs = isNative ? native.maxGs : activeTier.id === "ultra_plus" ? upAdaptive.maxTotalGs : maxGaussians;

  const estRamMb = useMemo(
    () => estimateRamMb(activeTier, Math.max(1, sliceDurationS), effectiveRes),
    [activeTier, sliceDurationS, effectiveRes]
  );
  const nvmeFallback = availRamMb > 0 && estRamMb > 0.25 * availRamMb;
  const nativeEta = nativeEtaS(
    { iters: native.iters, durS: Math.max(1, sliceDurationS), workRes: nativeRes, maxGs: native.maxGs },
    slowdown
  );
  const restS = nativeSeconds({ iters: 0, durS: Math.max(1, sliceDurationS), workRes: 1024, maxGs: 0 }).rest;
  const spirulaEta = (q: SpirulaQuality) =>
    spirulaEtaS(levels?.[q], restS * (spirulaSlowdown ?? slowdown ?? { rest: 2 }).rest, spirulaSlowdown?.train ?? 1);
  const cannotTrain = isSpirula && engines?.spirula.level === "unsupported";
  const spirulaEtaValue = spirulaEta(spirulaQuality);
  const activeEtaS = useMemo(
    () =>
      mockMode
        ? 1
        : isSpirula
          ? spirulaEtaValue
          : isNative
            ? nativeEta
            : estimateTotalEtaS(activeTier, Math.max(1, sliceDurationS), effectiveRes, iters, repairBlindspots),
    [activeTier, sliceDurationS, effectiveRes, iters, repairBlindspots, mockMode, isNative, isSpirula, nativeEta, spirulaEtaValue]
  );

  const applyClassHeroWindow = () => {
    const is0006 = Boolean(datasetName?.includes("0006"));
    setSliceStart(is0006 ? 15 : 10);
    setSliceEnd(is0006 ? 40 : 35);
    const upSpec = tiers.find((t) => t.id === "ultra_plus");
    if (upSpec) applyTier(upSpec, 25);
  };

  const handleSubmit = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!datasetName || sliceError) return;
    setSubmitting(true);
    setSubmitError(null);
    const isUp = activeTier.id === "ultra_plus";
    try {
      if (isSpirula) {
        const job = await createJob({
          dataset_name: datasetName,
          slice_start_s: sliceStart,
          slice_end_s: sliceEnd,
          camera_mode: "single_lens",
          engine_version: "spirula",
          spirula_quality: spirulaQuality,
          indoor,
          repair_blindspots: false,
          repair_backend: "none",
          mock_mode: mockMode,
        });
        toast.push("success", "Job queued", `${job.job_id} (Spirula, ${SPIRULA_LEVELS[spirulaQuality]}) for ${datasetName}`);
        onCreated(job);
        return;
      }
      if (isNative) {
        // Steps and splat limit are left to the server's recipe unless someone typed their own.
        const job = await createJob({
          dataset_name: datasetName,
          slice_start_s: sliceStart,
          slice_end_s: sliceEnd,
          tier: "standard",
          camera_mode: "single_lens",
          work_res: nativeRes,
          ...(nativeIters ? { iters: nativeIters } : {}),
          ...(nativeMaxGs || highDetail ? { max_gaussians: native.maxGs } : {}),
          indoor,
          engine_version: "native",
          repair_blindspots: false,
          repair_backend: "none",
          mock_mode: mockMode,
        });
        toast.push("success", "Job queued", `${job.job_id} (Native C++/CUDA) for ${datasetName}`);
        onCreated(job);
        return;
      }
      const job = await createJob({
        dataset_name: datasetName,
        slice_start_s: sliceStart,
        slice_end_s: sliceEnd,
        tier: activeTier.id,
        camera_mode: "single_lens",
        work_res: effectiveRes,
        iters,
        max_gaussians: effectiveMaxGs,
        grow_grad2d: activeTier.grow_grad2d,
        refine_every: activeTier.refine_every,
        reset_every: activeTier.reset_every,
        nvme_fallback: availRamMb > 0 ? nvmeFallback : undefined,
        chunked: isUp ? true : undefined,
        chunk_length_m: isUp ? upAdaptive.chunkLengthM : undefined,
        chunk_overlap_kfs: isUp ? upAdaptive.overlapKfs : undefined,
        importance_sampling: isUp ? true : undefined,
        engine_version: engineVersion,
        repair_blindspots: repairBlindspots,
        repair_backend: repairBlindspots ? repairBackend : "none",
        mock_mode: mockMode,
      });
      toast.push("success", "Job queued", `${job.job_id} (${activeTier.label}) for ${datasetName}`);
      onCreated(job);
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Failed to launch job.";
      setSubmitError(msg);
      toast.push("error", "Launch failed", msg);
    } finally {
      setSubmitting(false);
    }
  };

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
          aria-label={`Launch reconstruction for ${datasetName}`}
        >
          <motion.form
            onSubmit={handleSubmit}
            initial={{ opacity: 0, scale: 0.95, y: 16 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: 12 }}
            transition={{ type: "spring", stiffness: 380, damping: 30 }}
            onClick={(e) => e.stopPropagation()}
            className="glass-panel max-h-[90vh] w-full max-w-3xl overflow-y-auto rounded-2xl p-6"
          >
            <div className="flex items-start justify-between gap-4 border-b border-white/[0.08] pb-4">
              <div className="min-w-0">
                <p className="text-xs font-medium uppercase tracking-wider text-[#f2c230]">
                  Launch Unstitched Single-Lens Pipeline ({isSpirula ? "Spirula engine" : isNative ? "C++/CUDA engine" : engineVersion === "v2" ? "V2 MCMC+Skybox+Bilagrid" : "V1 Legacy"})
                </p>
                <h2 className="font-display mt-1 truncate text-xl font-bold text-[#f1efe9]">
                  {datasetName}
                </h2>
              </div>
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg p-1.5 text-[#9aa0a8] transition hover:bg-white/10 hover:text-white"
                aria-label="Close launcher"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="mt-5 space-y-5">
              {engines && (
                <EnginePicker
                  engines={engines}
                  engine={engineVersion}
                  onEngine={setEngineVersion}
                  nativeEtaS={nativeEta}
                  quality={spirulaQuality}
                  onQuality={setSpirulaQuality}
                  etaOf={spirulaEta}
                  learned={spirulaSlowdown !== null}
                  indoor={indoor}
                  onIndoor={setIndoor}
                />
              )}

              {/* The C++ engine has one recipe, so there is nothing to choose between */}
              {isNative && (
                <div
                  data-testid="native-engine-card"
                  className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#f2c230]/40 bg-[#f2c230]/10 px-4 py-3"
                >
                  <div className="flex items-center gap-3">
                    <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#f2c230]/20 text-[#f2c230]">
                      <Cpu className="h-4 w-4" />
                    </div>
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold text-[#f1efe9]">Native C++/CUDA Engine</span>
                        <span className="inline-flex items-center gap-0.5 rounded-full bg-[#f2c230]/20 px-2 py-0.5 text-[10px] font-semibold text-[#f2c230]">
                          <Star className="h-2.5 w-2.5 fill-current" />
                          Default
                        </span>
                      </div>
                      <p className="mono-num mt-0.5 text-[11px] text-[#cbd5e1]">
                        {nativeRes}px · {formatGsCap(native.maxGs)} · {(native.iters / 1000).toFixed(1)}k iters · Rolling Shutter ·
                        ~{((650 + (native.maxGs / 1_000_000) * 800) / 1024).toFixed(1)} GB VRAM
                      </p>
                    </div>
                  </div>
                  <span className="mono-num text-xs font-semibold text-[#f2c230]">
                    {mockMode
                      ? "ETA: ~1 s (mock)"
                      : `Est. ${formatEta(activeEtaS)} for ${Math.max(0, sliceDurationS).toFixed(0)} s`}
                    {!mockMode && (
                      <span className="block text-[10px] font-normal text-[#9aa0a8]">
                        {slowdown ? "From the last job on this computer" : "For an RTX 4070; other computers differ"}
                      </span>
                    )}
                  </span>
                  <div className="flex w-full flex-wrap gap-x-6 gap-y-2 border-t border-white/10 pt-3 text-xs text-[#e2e8f0]">
                    <label className="flex items-center gap-2">
                      <input type="checkbox" checked={indoor} onChange={(e) => setIndoor(e.target.checked)} className="accent-[#f2c230]" />
                      Filmed indoors (uses twice as many photos)
                    </label>
                    <label className="flex items-center gap-2">
                      <input type="checkbox" checked={highDetail} onChange={(e) => setHighDetail(e.target.checked)} className="accent-[#f2c230]" />
                      High detail (3 million splats, about twice the training time)
                    </label>
                  </div>
                </div>
              )}

              {/* Hardware-Aware Tier Presets (Python engines) */}
              {!isNative && !isSpirula && (
              <div>
                <div className="mb-2 flex items-center justify-between gap-2">
                  <p className="text-xs font-medium text-[#9aa0a8]">Hardware-Aware Preset</p>
                  <span className="mono-num text-[11px] text-[#f2c230]">
                    {mockMode
                      ? "ETA: ~1 s (mock)"
                      : `Est. ${formatEta(activeEtaS)} for ${Math.max(0, sliceDurationS).toFixed(0)} s`}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                  {tiers.map((t) => {
                    const active = selectedTierId === t.id;
                    const isRec = t.id === recommendedTier;
                    const isUp = t.id === "ultra_plus";
                    const cardRes = isUp ? upAdaptive.workRes : t.m4_work_res;
                    const cardGs = isUp ? upAdaptive.maxTotalGs : t.max_gaussians;
                    const cardVramMb = isUp ? upAdaptive.peakVramMb : t.peak_vram_mb_est;
                    const etaS = estimateTotalEtaS(
                      t,
                      Math.max(1, sliceDurationS || 25),
                      cardRes,
                      t.iters,
                      repairBlindspots
                    );
                    return (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => applyTier(t)}
                        data-testid={`tier-card-${t.id}`}
                        className={`relative rounded-xl border px-3 py-3 text-left transition ${
                          active
                            ? "border-[#f2c230] bg-[#f2c230]/12 text-[#f1efe9] shadow-[0_0_20px_rgba(242,194,48,0.12)]"
                            : "border-white/[0.08] bg-white/[0.03] text-[#9aa0a8] hover:border-white/20 hover:text-white"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className="text-xs font-semibold text-[#f1efe9]">{t.label}</span>
                          {isRec && (
                            <span className="inline-flex items-center gap-0.5 rounded-full bg-[#f2c230]/20 px-1.5 py-0.5 text-[9px] font-semibold text-[#f2c230]">
                              <Star className="h-2.5 w-2.5 fill-current" />
                              Auto
                            </span>
                          )}
                        </div>
                        <div className="mono-num mt-1.5 text-[10px] text-[#cbd5e1]">
                          {isUp
                            ? `${cardRes}px ${upAdaptive.hero ? "Hero" : "Chunked"}`
                            : `${cardRes}px`}{" "}
                          · {formatGsCap(cardGs)}
                        </div>
                        {isUp ? (
                          <div className="mt-1 flex items-center gap-1 text-[9px] text-sky-300">
                            <Layers className="h-2.5 w-2.5" />
                            <span>~{upAdaptive.estChunks} chunks · Sky-Downweight</span>
                          </div>
                        ) : (
                          <div className="mono-num mt-1 text-[9px] text-[#9aa0a8]">
                            {Math.round(t.iters / 1000)}k it · single-pass
                          </div>
                        )}
                        <div className="mono-num mt-1.5 flex items-center justify-between text-[10px] text-[#9aa0a8]">
                          <span>&lt; {(cardVramMb / 1024).toFixed(1)} GB</span>
                          <span className={active ? "text-[#f2c230]" : ""}>{formatEta(etaS)}</span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
              )}

              {nativeReady === false && !isSpirula && (
                <p role="alert" className="rounded-xl border border-amber-400/35 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-200">
                  The C++ engine is not built on this computer, so this job will use the slower, blurrier Python engine. Run{" "}
                  <code>native\build.ps1</code> and reopen this window.
                </p>
              )}

              {/* RAM / NVMe Preflight Bar */}
              {isNative || isSpirula ? (
                <div
                  data-testid="preflight-bar"
                  className="flex items-center gap-2 rounded-xl border border-emerald-400/25 bg-emerald-500/8 px-3.5 py-2.5 text-xs text-emerald-200"
                >
                  <HardDrive className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
                  <span className="mono-num">
                    {`Up to ${nativeDiskGb(Math.max(1, sliceDurationS), isSpirula ? 1024 : nativeRes).toFixed(0)} GB of temporary disk`}
                    {nvmeFreeGb > 0 ? ` / ${nvmeFreeGb.toFixed(0)} GB free` : ""}
                  </span>
                </div>
              ) : (
              <div
                data-testid="preflight-bar"
                className={`flex flex-wrap items-center justify-between gap-2 rounded-xl border px-3.5 py-2.5 text-xs ${
                  nvmeFallback
                    ? "border-amber-400/35 bg-amber-500/10 text-amber-200"
                    : "border-emerald-400/25 bg-emerald-500/8 text-emerald-200"
                }`}
              >
                <span className="inline-flex items-center gap-2">
                  {nvmeFallback ? (
                    <HardDrive className="h-3.5 w-3.5 shrink-0 text-amber-300" />
                  ) : (
                    <MemoryStick className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
                  )}
                  <span className="mono-num">
                    {availRamMb > 0
                      ? `RAM: ${(estRamMb / 1024).toFixed(1)} GB est / ${(availRamMb / 1024).toFixed(1)} GB free${totalRamMb > 0 ? ` (${(totalRamMb / 1024).toFixed(0)} GB total)` : ""}`
                      : `RAM est: ${(estRamMb / 1024).toFixed(1)} GB (10-crop single_lens cache)`}
                  </span>
                </span>
                <span className="font-medium">
                  {nvmeFallback
                    ? `NVMe ring fallback enabled${nvmeFreeGb > 0 ? ` (${nvmeFreeGb.toFixed(0)} GB free)` : ""}`
                    : "Fast RAM Cache"}
                </span>
              </div>
              )}

              {/* Slice window + Class Hero quick button */}
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-[#9aa0a8]">Flight Slice Window</span>
                  <button
                    type="button"
                    onClick={applyClassHeroWindow}
                    hidden={isSpirula}
                    className="inline-flex items-center gap-1 rounded-full border border-[#f2c230]/40 bg-[#f2c230]/10 px-2.5 py-1 text-[10px] font-semibold text-[#f2c230] transition hover:bg-[#f2c230]/20"
                  >
                    <Sparkles className="h-3 w-3" />
                    Class Hero (25 s · 1536px)
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <label className="block">
                    <span className="text-xs font-medium text-[#9aa0a8]">Slice Start (s)</span>
                    <input
                      type="number"
                      min={0}
                      step={1}
                      value={sliceStart}
                      onChange={(e) => setSliceStart(Number(e.target.value))}
                      className="accent-ring mono-num mt-1.5 w-full rounded-xl border border-white/10 bg-[#0e1014]/80 px-3 py-2 text-sm text-[#f1efe9]"
                    />
                  </label>
                  <label className="block">
                    <span className="text-xs font-medium text-[#9aa0a8]">Slice End (s)</span>
                    <input
                      type="number"
                      min={1}
                      step={1}
                      value={sliceEnd}
                      onChange={(e) => setSliceEnd(Number(e.target.value))}
                      className="accent-ring mono-num mt-1.5 w-full rounded-xl border border-white/10 bg-[#0e1014]/80 px-3 py-2 text-sm text-[#f1efe9]"
                    />
                  </label>
                </div>
              </div>
              {sliceError && (
                <p className="-mt-2 text-xs text-rose-300" role="alert">
                  {sliceError}
                </p>
              )}

              {/* Fast Mock Run toggle */}
              <div className="flex items-center justify-between gap-3 rounded-xl border border-sky-400/20 bg-sky-500/8 px-4 py-3">
                <div className="flex items-center gap-3">
                  <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-400/15 text-sky-300">
                    <Zap className="h-4 w-4" />
                  </div>
                  <div>
                    <p className="text-sm font-medium text-[#f1efe9]">Fast Mock Run</p>
                    <p className="text-xs text-[#9aa0a8]">
                      Simulates M1→M6 subprocesses in ~1 second (no GPU training).
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={mockMode}
                  aria-label="Fast Mock Run"
                  onClick={() => setMockMode((v) => !v)}
                  className={`relative h-6 w-11 shrink-0 rounded-full transition-colors ${
                    mockMode ? "bg-sky-400" : "bg-white/15"
                  }`}
                >
                  <motion.span
                    layout
                    transition={{ type: "spring", stiffness: 500, damping: 32 }}
                    className={`absolute top-0.5 h-5 w-5 rounded-full bg-white shadow ${
                      mockMode ? "left-[22px]" : "left-0.5"
                    }`}
                  />
                </button>
              </div>

              {/* Collapsible Advanced: Spirula has nothing here, its levels are its own presets */}
              {!isSpirula && (
              <div className="rounded-xl border border-white/[0.08] bg-white/[0.02]">
                <button
                  type="button"
                  onClick={() => setShowAdvanced((v) => !v)}
                  className="flex w-full items-center justify-between px-4 py-3 text-xs font-medium text-[#cbd5e1] hover:text-white"
                >
                  <span className="inline-flex items-center gap-2">
                    <SlidersHorizontal className="h-3.5 w-3.5 text-[#f2c230]" />
                    Advanced Parameters
                  </span>
                  <ChevronDown
                    className={`h-4 w-4 transition-transform ${showAdvanced ? "rotate-180" : ""}`}
                  />
                </button>
                <AnimatePresence initial={false}>
                  {showAdvanced && (
                    <motion.div
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: "auto" }}
                      exit={{ opacity: 0, height: 0 }}
                      className="overflow-hidden border-t border-white/[0.06]"
                    >
                      <div className="grid grid-cols-1 gap-4 p-4 sm:grid-cols-3">
                        <label className="block">
                          <span className="text-xs text-[#9aa0a8]">Engine</span>
                          <select
                            value={engineVersion}
                            onChange={(e) => setEngineVersion(e.target.value as EngineVersion)}
                            className="accent-ring mt-1.5 w-full rounded-xl border border-white/10 bg-[#0e1014] px-3 py-2 text-sm text-[#f1efe9]"
                          >
                            <option value="native" disabled={!nativeReady}>
                              Native C++/CUDA (Default)
                            </option>
                            <option value="v2">V2 (MCMC + Skybox + Bilagrid)</option>
                            <option value="v1">V1 (Legacy Default)</option>
                          </select>
                        </label>
                        <label className="block">
                          <span className="text-xs text-[#9aa0a8]">Crop Res (px)</span>
                          <select
                            value={effectiveRes}
                            onChange={(e) => (isNative ? setNativeRes : setWorkRes)(Number(e.target.value))}
                            className="accent-ring mono-num mt-1.5 w-full rounded-xl border border-white/10 bg-[#0e1014] px-3 py-2 text-sm text-[#f1efe9]"
                          >
                            <option value={768}>768 (6 GB RTX)</option>
                            <option value={1024}>1024 (Standard)</option>
                            <option value={1280}>1280 (Ultra+ Long)</option>
                            <option value={1536}>1536 (Ultra+ Hero)</option>
                          </select>
                        </label>
                        <label className="block">
                          <span className="text-xs text-[#9aa0a8]">
                            {!isNative && activeTier.id === "ultra_plus" ? "Iters / Chunk" : "Iterations"}
                          </span>
                          <input
                            type="number"
                            min={1000}
                            max={100000}
                            step={100}
                            value={isNative ? native.iters : iters}
                            onChange={(e) =>
                              isNative ? setNativeIters(Number(e.target.value) || null) : setIters(Number(e.target.value))
                            }
                            className="accent-ring mono-num mt-1.5 w-full rounded-xl border border-white/10 bg-[#0e1014] px-3 py-2 text-sm text-[#f1efe9]"
                          />
                        </label>
                        <label className="block">
                          <span className="text-xs text-[#9aa0a8]">Max Gaussians</span>
                          <input
                            type="number"
                            min={10000}
                            max={5000000}
                            step={10000}
                            value={effectiveMaxGs}
                            onChange={(e) =>
                              isNative ? setNativeMaxGs(Number(e.target.value) || null) : setMaxGaussians(Number(e.target.value))
                            }
                            className="accent-ring mono-num mt-1.5 w-full rounded-xl border border-white/10 bg-[#0e1014] px-3 py-2 text-sm text-[#f1efe9]"
                          />
                        </label>
                        {!isNative && (<>
                        <div className="flex items-center justify-between sm:col-span-3">
                          <span className="inline-flex items-center gap-2 text-xs text-[#cbd5e1]">
                            <Sparkles className="h-3.5 w-3.5 text-[#f2c230]" />
                            Non-degrading Unstitched M5 (optional)
                          </span>
                          <input
                            type="checkbox"
                            checked={repairBlindspots}
                            onChange={(e) => setRepairBlindspots(e.target.checked)}
                            className="h-4 w-4 accent-[#f2c230]"
                          />
                        </div>
                        {repairBlindspots && (
                          <label className="block sm:col-span-3">
                            <span className="text-xs text-[#9aa0a8]">Repair Backend</span>
                            <select
                              value={repairBackend}
                              onChange={(e) => setRepairBackend(e.target.value as RepairBackend)}
                              className="accent-ring mono-num mt-1.5 w-full rounded-xl border border-white/10 bg-[#0e1014] px-3 py-2 text-sm text-[#f1efe9]"
                            >
                              <option value="telea_depth">
                                telea_depth (fast, zero VRAM spike, auto-revert guard)
                              </option>
                              <option value="auto">auto</option>
                              <option value="difix">difix</option>
                              <option value="none">none</option>
                            </select>
                          </label>
                        )}
                        </>)}
                        <div className="flex items-center gap-2 text-[11px] text-[#6f7680] sm:col-span-3">
                          <Cpu className="h-3.5 w-3.5" />
                          <span>
                            {isNative
                              ? "Steps and splat limit follow the flight's length until you type your own; clear a field to go back."
                              : "Depth stage skipped automatically for single_lens; reset_every=3000 + keep2 active."}
                          </span>
                        </div>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
              )}

              {submitError && (
                <p className="rounded-xl border border-rose-400/30 bg-rose-500/10 px-3.5 py-2 text-xs text-rose-200">
                  {submitError}
                </p>
              )}

              <div className="flex items-center justify-end gap-3 pt-1">
                <button
                  type="button"
                  onClick={onClose}
                  className="rounded-xl border border-white/10 bg-white/5 px-4 py-2 text-sm font-medium text-[#f1efe9] transition hover:bg-white/10"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={Boolean(sliceError) || submitting || (cannotTrain && !mockMode)}
                  className="accent-ring inline-flex items-center gap-2 rounded-xl bg-[#f2c230] px-5 py-2 text-sm font-semibold text-[#14120c] transition hover:brightness-105 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <Rocket className="h-4 w-4" />
                  {submitting ? "Launching…" : mockMode ? "Start Mock Run" : "Launch Pipeline"}
                </button>
              </div>
            </div>
          </motion.form>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
