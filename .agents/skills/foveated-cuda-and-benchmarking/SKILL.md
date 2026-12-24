---
name: foveated-cuda-and-benchmarking
description: Design CUDA foveated ("tunnel vision") 3DGS rendering inspired by VRSplat/VR-HTGS and run standardized before/after benchmarks against the legacy drone360-gaussian-splatting baseline. Use when implementing viewers, CUDA kernels, optimization passes, or evaluation scripts.
---

# Foveated CUDA & Benchmarking Skill

Use this skill when building Stage 6 (interactive CUDA viewer / foveated rendering) or evaluating any prototype against `../drone360-gaussian-splatting/`.

## Foveated ("Tunnel Vision") Rendering Design
Inspired by **`VRSplat`** (72+ FPS) and **`VR-HTGS`** (120+ Hz heterogeneous tiles):
1. Compute angular eccentricity $\theta$ between each projected Gaussian/tile center and the active camera look direction.
2. **Foveal zone (small $\theta$, center viewport):**
   - Full pixel/tile resolution.
   - Full Spherical Harmonics degree (SH2 or SH3).
   - Strict view-consistent depth sorting (`StopThePop` style) to suppress popping when turning the head/camera.
3. **Peripheral zone (large $\theta$, outer FOV):**
   - Downsampled / coarser tiles.
   - Reduced SH degree (SH0 base color only).
   - Aggressive culling of tiny, low-opacity, or far-off-axis Gaussians.
4. Expose an instant **toggle (`foveated: on/off`)** so FPS and perceived sharpness can be A/B measured cleanly on the same scene and camera path.

## Standardized Baseline Comparison Protocol
Every prototype must be compared on the **same `.OSV` footage** against `../drone360-gaussian-splatting/` (`e6` garage baseline unless another clip is selected):

| Metric | Legacy `drone360` Reference (`e6`) | What to Log |
|---|---|---|
| End-to-end time | **62–66 min** SfM (160 frames) / **5.9 h** (360 frames) + 30k train | Per-stage wall time (demux, depth, pose, opt, export) |
| On-path PSNR / SSIM / LPIPS | **27.56 dB / 0.909 / 0.274** | Same held-out split policy |
| Off-path PSNR (1–4 m away) | **~19 dB** | Visual screenshot + quantitative PSNR by distance |
| Path closure (start→end) | **0.13 m** (COLMAP), **1.90 m** (naive telemetry) | Horizontal & vertical closure separately `[m]` |
| Viewer FPS | Full-scene baseline (no foveation) | Median & 1%-low FPS with foveation OFF vs ON |
| Peak VRAM | OOM at ~5,000 crops | `torch.cuda.max_memory_allocated()` in MB (target `< 7,200 MB`) |
| Gaussian count | Reference count from `splat.ply` | Total Gaussians & `.ply`/compact file size |

## Practical Windows / CUDA Tips
- Always verify CUDA kernel execution on `NVIDIA GeForce RTX 4070 Laptop GPU (8 GB)` with a short slice (e.g., 15–30 s) before full `.OSV` runs.
- Export results as a machine-readable `benchmark.json` + concise markdown summary table so regressions (like `-2.6 dB` pose error) are caught immediately.
