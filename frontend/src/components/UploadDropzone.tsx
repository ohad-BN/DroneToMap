import React, { useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertCircle, CheckCircle2, FileVideo, UploadCloud, X } from "lucide-react";
import { ApiError, uploadOsvWithProgress, type UploadHandle, type UploadProgress } from "../api/client";
import type { UploadResponse } from "../api/types";
import { useToast } from "./ToastProvider";

export function validateOsvFile(file: File): string | null {
  if (file.name.startsWith("._")) {
    return "macOS AppleDouble sidecar files ('._*') are metadata stubs and cannot be uploaded.";
  }
  if (!file.name.toLowerCase().endsWith(".osv")) {
    return `Only DJI '.OSV' files are supported (selected '${file.name}').`;
  }
  if (file.size === 0) {
    return "The selected '.OSV' file is empty (0 bytes).";
  }
  return null;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function formatEta(etaS: number | null): string {
  if (etaS === null || !Number.isFinite(etaS)) return "—";
  if (etaS < 60) return `${Math.max(1, Math.round(etaS))}s left`;
  const m = Math.floor(etaS / 60);
  const s = Math.round(etaS % 60);
  return `${m}m ${s}s left`;
}

export interface UploadDropzoneProps {
  onUploaded: (res: UploadResponse) => void;
}

export function UploadDropzone({ onUploaded }: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const handleRef = useRef<UploadHandle | null>(null);
  const toast = useToast();

  const [dragging, setDragging] = useState(false);
  const [activeFile, setActiveFile] = useState<File | null>(null);
  const [progress, setProgress] = useState<UploadProgress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [doneName, setDoneName] = useState<string | null>(null);

  const uploading = activeFile !== null;

  const startUpload = async (file: File) => {
    setError(null);
    setDoneName(null);
    const validationErr = validateOsvFile(file);
    if (validationErr) {
      setError(validationErr);
      toast.push("error", "Invalid file", validationErr);
      return;
    }

    setActiveFile(file);
    setProgress({ loaded: 0, total: file.size, pct: 0, speedBps: 0, etaS: null });
    const handle = uploadOsvWithProgress(file, (p) => setProgress(p));
    handleRef.current = handle;

    try {
      const res = await handle.promise;
      setDoneName(res.name);
      toast.push("success", "Upload complete", `${res.name} (${formatBytes(res.size_bytes)}) ready.`);
      onUploaded(res);
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Upload failed.";
      if (msg !== "Upload cancelled.") {
        setError(msg);
        toast.push("error", "Upload failed", msg);
      } else {
        toast.push("info", "Upload cancelled", file.name);
      }
    } finally {
      handleRef.current = null;
      setActiveFile(null);
      setProgress(null);
    }
  };

  const handleCancel = () => {
    handleRef.current?.abort();
  };

  const onDrop = (ev: React.DragEvent<HTMLDivElement>) => {
    ev.preventDefault();
    setDragging(false);
    if (uploading) return;
    const file = ev.dataTransfer.files?.[0];
    if (file) void startUpload(file);
  };

  const onFilePick = (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    ev.target.value = "";
    if (file) void startUpload(file);
  };

  return (
    <motion.div
      layout
      onDragOver={(e) => {
        e.preventDefault();
        if (!uploading) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      animate={{
        borderColor: dragging
          ? "rgba(242, 194, 48, 0.85)"
          : error
            ? "rgba(251, 113, 133, 0.45)"
            : "rgba(255, 255, 255, 0.12)",
        backgroundColor: dragging
          ? "rgba(242, 194, 48, 0.08)"
          : "rgba(24, 27, 34, 0.65)",
      }}
      transition={{ duration: 0.18 }}
      className="relative overflow-hidden rounded-2xl border border-dashed p-5 backdrop-blur-md transition-shadow sm:p-6"
    >
      <input
        ref={inputRef}
        type="file"
        accept=".osv,.OSV"
        className="hidden"
        onChange={onFilePick}
        aria-label="Upload DJI OSV file"
      />

      <AnimatePresence mode="wait">
        {uploading && activeFile ? (
          <motion.div
            key="uploading"
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            className="flex flex-col gap-3"
          >
            <div className="flex items-center justify-between gap-3">
              <div className="flex min-w-0 items-center gap-3">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#f2c230]/15 text-[#f2c230]">
                  <FileVideo className="h-5 w-5" />
                </div>
                <div className="min-w-0">
                  <p className="truncate text-sm font-medium text-[#f1efe9]">{activeFile.name}</p>
                  <p className="mono-num text-xs text-[#9aa0a8]">
                    {formatBytes(progress?.loaded ?? 0)} / {formatBytes(activeFile.size)}
                    {progress && progress.speedBps > 0
                      ? ` · ${formatBytes(progress.speedBps)}/s · ${formatEta(progress.etaS)}`
                      : " · streaming chunks…"}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-3">
                <span className="mono-num text-sm font-semibold text-[#f2c230]">
                  {(progress?.pct ?? 0).toFixed(0)}%
                </span>
                <button
                  type="button"
                  onClick={handleCancel}
                  className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-xs font-medium text-[#f1efe9] transition hover:border-rose-400/50 hover:text-rose-300"
                >
                  <X className="h-3.5 w-3.5" />
                  Cancel
                </button>
              </div>
            </div>

            <div className="h-2 w-full overflow-hidden rounded-full bg-white/10">
              <motion.div
                className="h-full rounded-full bg-gradient-to-r from-[#f2c230] to-[#fde047]"
                initial={{ width: 0 }}
                animate={{ width: `${progress?.pct ?? 0}%` }}
                transition={{ ease: "easeOut", duration: 0.15 }}
              />
            </div>
          </motion.div>
        ) : (
          <motion.div
            key="idle"
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            className="flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center"
          >
            <div className="flex items-center gap-4">
              <motion.div
                animate={dragging ? { scale: 1.12, y: -3 } : { scale: 1, y: 0 }}
                transition={{ type: "spring", stiffness: 360, damping: 24 }}
                className="flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-[#f2c230]/12 text-[#f2c230]"
              >
                <UploadCloud className="h-6 w-6" />
              </motion.div>
              <div>
                <p className="font-display text-base font-semibold text-[#f1efe9]">
                  {dragging ? "Drop your DJI .OSV file to stream" : "Upload raw DJI 360° footage"}
                </p>
                <p className="mt-0.5 text-xs text-[#9aa0a8]">
                  Streamed directly to disk in 1 MiB chunks · Supports multi-GB <span className="mono-num">.OSV</span> files (no RAM buffering)
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="accent-ring inline-flex shrink-0 items-center gap-2 rounded-xl bg-[#f2c230] px-4 py-2.5 text-sm font-semibold text-[#14120c] transition hover:brightness-105 active:scale-[0.98]"
            >
              <UploadCloud className="h-4 w-4" />
              Choose .OSV File
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {error && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            className="mt-3 flex items-center gap-2 rounded-xl border border-rose-400/30 bg-rose-500/10 px-3.5 py-2 text-xs text-rose-200"
            role="alert"
          >
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            <span className="flex-1">{error}</span>
            <button
              type="button"
              onClick={() => setError(null)}
              className="text-rose-300 hover:text-white"
              aria-label="Dismiss upload error"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </motion.div>
        )}
        {!error && doneName && !uploading && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            className="mt-3 flex items-center gap-2 rounded-xl border border-emerald-400/25 bg-emerald-500/10 px-3.5 py-2 text-xs text-emerald-200"
          >
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            <span>
              Streamed <strong className="font-semibold text-white">{doneName}</strong> successfully.
            </span>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
}
