import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Download, ExternalLink, FileBox, ImageIcon, X } from "lucide-react";
import { artifactUrl, listJobArtifacts } from "../api/client";
import type { ArtifactItem, JobStatus } from "../api/types";

function formatBytes(bytes: number): string {
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function isImage(item: ArtifactItem): boolean {
  return item.content_type.startsWith("image/") || /\.(jpg|jpeg|png)$/i.test(item.name);
}

export interface ArtifactsGalleryProps {
  jobId: string;
  jobStatus?: JobStatus;
}

export function ArtifactsGallery({ jobId, jobStatus }: ArtifactsGalleryProps) {
  const [items, setItems] = useState<ArtifactItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [lightbox, setLightbox] = useState<ArtifactItem | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    listJobArtifacts(jobId)
      .then((res) => {
        if (active) setItems(res);
      })
      .catch(() => {
        if (active) setItems([]);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [jobId, jobStatus]);

  useEffect(() => {
    if (!lightbox) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") setLightbox(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightbox]);

  const images = items.filter(isImage);
  const files = items.filter((it) => !isImage(it));

  if (loading && items.length === 0) {
    return <div className="glass-panel h-40 animate-pulse rounded-2xl" />;
  }

  return (
    <section className="glass-panel rounded-2xl p-6">
      <div className="mb-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FileBox className="h-5 w-5 text-[#f2c230]" />
          <h2 className="font-display text-lg font-bold text-[#f1efe9]">Artifacts & Diagnostics</h2>
        </div>
        <span className="mono-num text-xs text-[#9aa0a8]">{items.length} files</span>
      </div>

      {items.length === 0 ? (
        <p className="py-6 text-center text-sm text-[#6f7680]">No artifacts generated yet.</p>
      ) : (
        <div className="space-y-6">
          {images.length > 0 && (
            <div>
              <p className="mb-2.5 flex items-center gap-1.5 text-xs font-medium text-[#9aa0a8]">
                <ImageIcon className="h-3.5 w-3.5" />
                Visual Diagnostics (click to zoom)
              </p>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {images.map((img) => {
                  const url = artifactUrl(jobId, img.name);
                  return (
                    <motion.button
                      key={img.name}
                      type="button"
                      whileHover={{ y: -2 }}
                      onClick={() => setLightbox(img)}
                      className="group overflow-hidden rounded-xl border border-white/[0.08] bg-[#0e1014] text-left transition hover:border-[#f2c230]/50"
                    >
                      <div className="aspect-video w-full overflow-hidden bg-black/50">
                        <img
                          src={url}
                          alt={img.name}
                          className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                          loading="lazy"
                        />
                      </div>
                      <div className="flex items-center justify-between gap-2 px-3 py-2">
                        <span className="mono-num truncate text-xs text-[#e2e8f0]">{img.name}</span>
                        <span className="mono-num shrink-0 text-[10px] text-[#6f7680]">
                          {formatBytes(img.size_bytes)}
                        </span>
                      </div>
                    </motion.button>
                  );
                })}
              </div>
            </div>
          )}

          {files.length > 0 && (
            <div className="overflow-hidden rounded-xl border border-white/[0.08]">
              <div className="divide-y divide-white/[0.06]">
                {files.map((file) => {
                  const url = artifactUrl(jobId, file.name);
                  return (
                    <div
                      key={file.name}
                      className="flex items-center justify-between gap-3 px-4 py-2.5 text-xs hover:bg-white/[0.03]"
                    >
                      <div className="min-w-0">
                        <p className="mono-num truncate font-medium text-[#f1efe9]">{file.name}</p>
                        <p className="mono-num text-[10px] text-[#6f7680]">
                          {formatBytes(file.size_bytes)} · {file.content_type}
                        </p>
                      </div>
                      <a
                        href={url}
                        download={file.name}
                        className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-white/10 bg-white/[0.04] px-3 py-1.5 text-[11px] font-medium text-[#f1efe9] transition hover:border-[#f2c230]/50 hover:text-[#f2c230]"
                      >
                        <Download className="h-3.5 w-3.5" />
                        Download
                      </a>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      <AnimatePresence>
        {lightbox && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => setLightbox(null)}
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-md"
            role="dialog"
            aria-modal="true"
            aria-label={lightbox.name}
          >
            <motion.div
              initial={{ scale: 0.94, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.95, opacity: 0 }}
              onClick={(e) => e.stopPropagation()}
              className="relative max-h-[92vh] max-w-6xl overflow-hidden rounded-2xl border border-white/15 bg-[#12151b]"
            >
              <div className="flex items-center justify-between gap-4 border-b border-white/10 px-4 py-2.5">
                <span className="mono-num text-xs font-medium text-[#f1efe9]">{lightbox.name}</span>
                <div className="flex items-center gap-2">
                  <a
                    href={artifactUrl(jobId, lightbox.name)}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded-lg bg-white/10 px-2.5 py-1 text-xs text-white hover:bg-white/15"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    Open
                  </a>
                  <button
                    type="button"
                    onClick={() => setLightbox(null)}
                    className="rounded-lg p-1 text-[#9aa0a8] hover:bg-white/10 hover:text-white"
                    aria-label="Close lightbox"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              </div>
              <img
                src={artifactUrl(jobId, lightbox.name)}
                alt={lightbox.name}
                className="max-h-[82vh] w-auto object-contain"
              />
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  );
}
