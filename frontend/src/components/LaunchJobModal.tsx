import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChevronDown, Rocket, SlidersHorizontal, Sparkles, X, Zap } from "lucide-react";
import { ApiError, createJob } from "../api/client";
import type { JobRecord, RepairBackend } from "../api/types";
import { useToast } from "./ToastProvider";

interface Preset {
  label: string;
  desc: string;
  sliceStart: number;
  sliceEnd: number;
  workRes: number;
  maxGaussians: number;
  repairBlindspots: boolean;
  repairBackend: RepairBackend;
}

const PRESETS: Preset[] = [
  {
    label: "Quick 30s",
    desc: "Fast slice · 512px · 250k GS",
    sliceStart: 10,
    sliceEnd: 40,
    workRes: 512,
    maxGaussians: 250_000,
    repairBlindspots: false,
    repairBackend: "none",
  },
  {
    label: "Balanced",
    desc: "Best quality/speed · 768px · Tier-2",
    sliceStart: 10,
    sliceEnd: 40,
    workRes: 768,
    maxGaussians: 600_000,
    repairBlindspots: true,
    repairBackend: "telea_depth",
  },
  {
    label: "High Detail",
    desc: "60s window · 1024px · 1.2M GS",
    sliceStart: 0,
    sliceEnd: 60,
    workRes: 1024,
    maxGaussians: 1_200_000,
    repairBlindspots: true,
    repairBackend: "telea_depth",
  },
];

export interface LaunchJobModalProps {
  datasetName: string | null;
  onClose: () => void;
  onCreated: (job: JobRecord) => void;
}

export function LaunchJobModal({ datasetName, onClose, onCreated }: LaunchJobModalProps) {
  const toast = useToast();
  const [sliceStart, setSliceStart] = useState(10);
  const [sliceEnd, setSliceEnd] = useState(40);
  const [workRes, setWorkRes] = useState(768);
  const [maxGaussians, setMaxGaussians] = useState(600_000);
  const [repairBlindspots, setRepairBlindspots] = useState(true);
  const [repairBackend, setRepairBackend] = useState<RepairBackend>("telea_depth");
  const [mockMode, setMockMode] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [activePreset, setActivePreset] = useState("Balanced");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  useEffect(() => {
    if (!datasetName) return;
    setSubmitError(null);
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [datasetName, onClose]);

  const sliceError =
    !Number.isFinite(sliceStart) || sliceStart < 0
      ? "Start time must be 0 or greater."
      : !Number.isFinite(sliceEnd) || sliceEnd <= sliceStart
        ? "End time must be strictly greater than start time."
        : null;

  const applyPreset = (p: Preset) => {
    setActivePreset(p.label);
    setSliceStart(p.sliceStart);
    setSliceEnd(p.sliceEnd);
    setWorkRes(p.workRes);
    setMaxGaussians(p.maxGaussians);
    setRepairBlindspots(p.repairBlindspots);
    setRepairBackend(p.repairBackend);
  };

  const handleSubmit = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!datasetName || sliceError) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const job = await createJob({
        dataset_name: datasetName,
        slice_start_s: sliceStart,
        slice_end_s: sliceEnd,
        work_res: workRes,
        max_gaussians: maxGaussians,
        repair_blindspots: repairBlindspots,
        repair_backend: repairBlindspots ? repairBackend : "none",
        mock_mode: mockMode,
      });
      toast.push("success", "Job queued", `${job.job_id} started for ${datasetName}`);
      onCreated(job);
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : err instanceof Error ? err.message : "Failed to launch job.";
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
            className="glass-panel max-h-[90vh] w-full max-w-xl overflow-y-auto rounded-2xl p-6"
          >
            <div className="flex items-start justify-between gap-4 border-b border-white/[0.08] pb-4">
              <div className="min-w-0">
                <p className="text-xs font-medium uppercase tracking-wider text-[#f2c230]">
                  Launch Reconstruction Pipeline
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
              {/* Presets */}
              <div>
                <p className="mb-2 text-xs font-medium text-[#9aa0a8]">Preset Profile</p>
                <div className="grid grid-cols-3 gap-2">
                  {PRESETS.map((p) => {
                    const active = activePreset === p.label;
                    return (
                      <button
                        key={p.label}
                        type="button"
                        onClick={() => applyPreset(p)}
                        className={`rounded-xl border px-3 py-2.5 text-left transition ${
                          active
                            ? "border-[#f2c230] bg-[#f2c230]/12 text-[#f1efe9]"
                            : "border-white/[0.08] bg-white/[0.03] text-[#9aa0a8] hover:border-white/20 hover:text-white"
                        }`}
                      >
                        <div className="text-xs font-semibold">{p.label}</div>
                        <div className="mt-0.5 text-[10px] opacity-80">{p.desc}</div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Slice window */}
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

              {/* Collapsible Advanced */}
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
                      <div className="grid grid-cols-1 gap-4 p-4 sm:grid-cols-2">
                        <label className="block">
                          <span className="text-xs text-[#9aa0a8]">Working Resolution (px)</span>
                          <select
                            value={workRes}
                            onChange={(e) => setWorkRes(Number(e.target.value))}
                            className="accent-ring mono-num mt-1.5 w-full rounded-xl border border-white/10 bg-[#0e1014] px-3 py-2 text-sm text-[#f1efe9]"
                          >
                            <option value={512}>512 (low VRAM)</option>
                            <option value={640}>640</option>
                            <option value={768}>768 (recommended)</option>
                            <option value={1024}>1024 (high detail)</option>
                          </select>
                        </label>
                        <label className="block">
                          <span className="text-xs text-[#9aa0a8]">Max Gaussians</span>
                          <input
                            type="number"
                            min={10000}
                            max={5000000}
                            step={50000}
                            value={maxGaussians}
                            onChange={(e) => setMaxGaussians(Number(e.target.value))}
                            className="accent-ring mono-num mt-1.5 w-full rounded-xl border border-white/10 bg-[#0e1014] px-3 py-2 text-sm text-[#f1efe9]"
                          />
                        </label>
                        <div className="flex items-center justify-between sm:col-span-2">
                          <span className="inline-flex items-center gap-2 text-xs text-[#cbd5e1]">
                            <Sparkles className="h-3.5 w-3.5 text-[#f2c230]" />
                            Tier-2 Blindspot Repair (decoupled M5 pass)
                          </span>
                          <input
                            type="checkbox"
                            checked={repairBlindspots}
                            onChange={(e) => setRepairBlindspots(e.target.checked)}
                            className="h-4 w-4 accent-[#f2c230]"
                          />
                        </div>
                        {repairBlindspots && (
                          <label className="block sm:col-span-2">
                            <span className="text-xs text-[#9aa0a8]">Repair Backend</span>
                            <select
                              value={repairBackend}
                              onChange={(e) => setRepairBackend(e.target.value as RepairBackend)}
                              className="accent-ring mono-num mt-1.5 w-full rounded-xl border border-white/10 bg-[#0e1014] px-3 py-2 text-sm text-[#f1efe9]"
                            >
                              <option value="telea_depth">telea_depth (fast, zero VRAM spike)</option>
                              <option value="auto">auto</option>
                              <option value="difix">difix</option>
                              <option value="none">none</option>
                            </select>
                          </label>
                        )}
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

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
                  disabled={Boolean(sliceError) || submitting}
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
