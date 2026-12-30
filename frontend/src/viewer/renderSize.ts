export const FOV_DEG = 70;

/** The window's size in pixels, scaled down to the preset and rounded to multiples of 16. */
export function alignedRenderSize(preset: "720p" | "1080p"): { width: number; height: number } {
  const maxW = preset === "1080p" ? 1920 : 1280;
  const maxH = preset === "1080p" ? 1080 : 720;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const vw = Math.max(320, Math.round(window.innerWidth * dpr));
  const vh = Math.max(240, Math.round(window.innerHeight * dpr));
  const scale = Math.min(maxW / vw, maxH / vh, 1);
  const w = Math.max(256, Math.round((vw * scale) / 16) * 16);
  const h = Math.max(144, Math.round((vh * scale) / 16) * 16);
  return { width: w, height: h };
}
