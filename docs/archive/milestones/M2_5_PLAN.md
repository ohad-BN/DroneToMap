# M2.5 Plan — Targeted Clean-Room CUDA C++ Hot-Path Kernels (Full `1536–1600px` Speedup)

> **Status:** `Draft — Awaiting Approval`  
> **Depends On:** `M2.1`–`M2.4` (`e954943` on `devohad`, `203/203` pytest)  
> **Master Roadmap:** [V2_ROADMAP.md](V2_ROADMAP.md)  
> **Build Toolchain (Verified on Ohad's PC):**
> - `nvcc`: **`12.8.93`** (exact match with `PyTorch 2.7.1+cu128`)
> - `MSVC`: `C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC\14.52.37025\bin\Hostx64\x64\cl.exe`
> - `ninja`: **`True`**
> - ASCII build root: **`C:\d2m_cache\cuda_ext`** (avoids Hebrew workspace path issues!)  
> **Scope Rule:** **Zero `GPLv3` code copied** from `spirula-studio`. Keep **95% of the repo in Python**; compile **only** the 3 heavy hot paths as a small `d2m_cuda_ops` extension with **automatic PyTorch fallback** so friends without MSVC (`devenav`) keep working seamlessly!  
> **Testing Discipline:** **Fast-first (`< 60 s` kernel parity + `ms/iter` microbenchmark!)** — **zero 40-min retrains** until every kernel proves real speedup and `gradcheck` parity.

---

## 1. Current Measured Bottleneck (`v2_hero_0006_20_30`, `1536×1536`)

| Stage | Current Python+`gsplat` | `Spirula Studio` (`1600px` Vulkan) | Target After `M2.5` |
| :--- | ---: | ---: | ---: |
| **Per-iter train (`1536px`, `~1M` GS)** | **`~168 ms/iter`** | `~48 ms/iter` | **`~70–85 ms/iter`** (`~2.0–2.4×` faster!) |
| **Per-iter train (`1024px`, `1.5M` GS)** | **`~78 ms/iter`** | — | **`~42–50 ms/iter`** (`~1.6–1.9×` faster!) |
| **`0006` `20–30 s` Hero (`12k` iters @ `1536px`)** | `39m 28s` | — | **`~14–17 min`** *(or `~9–11 min` w/ prog. res)* |
| **`0006` `0–120 s` (`15k` iters @ `1024px`)** | `27m 27s` | **`13m 56s`** | **`~14–17 min`** *(near SOTA speed!)* |
| **`1080p` Live Render w/ Skybox** | `166.3 FPS` (`balanced`) | `257 FPS` *(no skybox)* | **`215–240 FPS`** *(w/ skybox!)* |

---

## 2. Phases, Sub-Phases & Execution Agenda

### Phase `M2.5.P1` — ASCII CUDA Extension Scaffolding (`d2m_cuda_ops`)
- **Agenda:**
  1. `[NEW]` `src/d2m/cuda_ops/__init__.py` — lazy JIT builder routing `build_directory` to `C:\d2m_cache\cuda_ext\d2m_cuda_ops`, auto-locating `vcvars64.bat` on Windows when `cl.exe` is not in `PATH`, with graceful fallback flag `HAS_D2M_CUDA_OPS` (never crashes on non-CUDA / no-MSVC machines!).
  2. `[NEW]` `src/d2m/cuda_ops/kernels.cu` — single compact `.cu` file holding all 3 clean-room kernels + pybind11 bindings.
  3. `[NEW]` `src/d2m/cuda_ops/bindings.cpp` — thin PyTorch C++ entry points.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -c "import d2m.cuda_ops as ops; print(ops.HAS_D2M_CUDA_OPS)"` (`< 30 s` first compile, `< 0.5 s` cached!).

### Phase `M2.5.P2` — Kernel 1: Fused `Skybox + Alpha-Composite + 3D Bilagrid + Masked L1`
- **Why:** Eliminates ~6–8 separate `1536×1536` (`28 MB` each!) VRAM round-trips during **both** training and live rendering (`forward` + `backward`).
- **Agenda:**
  1. Implement `fused_sky_bilagrid_forward` & `fused_sky_bilagrid_backward` in `kernels.cu`:
     - Inputs: `pred_rgb [H,W,3]`, `alpha [H,W]`, `rays_cam [H,W,3]`, `R_w2c [3,3]`, `sky_faces [6,3,S,S]`, `bilagrid [12,D,H_g,W_g]`, optional `horizon_low_z`/`horizon_high_z`.
     - Fuses: ray rotation → branchless cubemap bilinear fetch → horizon smoothstep → `rgb + (1 - alpha) * sky` → detached luminance trilinear bilagrid lookup → `3×4` affine transform → outputs `comp_rgb [H,W,3]`!
     - Reuses `fused_sky_composite_forward` inside `FoveatedRenderer` (`d2m-render`) to recover **`+50–70 FPS`** with live skybox!
  2. Wire into `trainer.py` & `foveated/renderer.py` behind automatic `if HAS_D2M_CUDA_OPS:` fast path (exact PyTorch fallback preserved).
- **Expected Gain:** **`-18 to -30 ms/iter` @ `1536px`**; **`+50–70 FPS` @ `1080p`** live skybox rendering.

### Phase `M2.5.P3` — Kernel 2: Visibility-Masked `SelectiveAdam` for `MCMCStrategy`
- **Why:** Currently `strategy=mcmc` falls back from `SelectiveAdam` to **full `fused Adam` over ALL `1M+` Gaussians every step** — even though only `15–30%` are visible in a single crop!
- **Agenda:**
  1. Implement `masked_adam_step_cuda(param, grad, exp_avg, exp_avg_sq, vis_mask, lr, beta1, beta2, eps, step_t)` in `kernels.cu`:
     - One thread per Gaussian row (or scalar element), exits immediately when `!vis_mask[g]`.
     - Updates **standard PyTorch `Adam` state dict layout** (`exp_avg`, `exp_avg_sq`, `step`) so `gsplat`'s `MCMCStrategy._relocate_gs` / `_add_new_gs` works **100% unmodified**!
  2. Wire into `trainer.py` when `strategy == "mcmc"` and `HAS_D2M_CUDA_OPS` is `True`.
- **Expected Gain:** **`-25 to -45 ms/iter`** at `1.0–1.8M` GS (`~3–4×` faster optimizer step!).

### Phase `M2.5.P4` — Kernel 3: Fused `SSIM` (`fused_ssim`)
- **Why:** PyTorch's separable 2D conv SSIM launches 5-batch intermediate tensors (`[5, 3, H, W]`, `~140 MB` @ `1536px`!) on every step.
- **Agenda:**
  1. Implement clean-room shared-memory tiled 11×11 Gaussian `fused_ssim_forward` / `fused_ssim_backward` in `kernels.cu` (computes `mu1, mu2, sigma1, sigma2, sigma12` in a **single shared-memory tile pass** with zero intermediate global VRAM writes!).
  2. Wire into `masked_photometric_loss` in `src/d2m/gs/rasterizer.py` behind `if HAS_D2M_CUDA_OPS:`.
- **Expected Gain:** **`-15 to -25 ms/iter` @ `1536px`** (`3–5×` faster SSIM!).

### Phase `M2.5.P5` — Fast Parity & `ms/iter` Microbenchmark (`< 60 s`)
- **Agenda:**
  1. `[NEW]` `tests/unit/test_m2_5_cuda_ops.py`:
     - Forward & backward parity vs PyTorch reference (`max |diff| < 1e-4` for float32).
     - `masked_adam_step_cuda` updates **only** visible rows and matches `torch.optim.Adam` identically on visible rows.
     - `fused_ssim` matches `ssim_score` (`< 1e-4` forward & backward).
     - **Timing microbenchmark** (`1536×1536`, `1M` GS, `50` iterations) printing exact **Before vs After `ms/iter`**!
  2. Re-run `d2m-render bench` (`1080p` w/ `skybox.npz`, `~5 s`) to verify live FPS jump!
  3. **No 40-min retrain** unless Ohad explicitly approves a full comparison run after seeing the measured `ms/iter` table!

---

## 3. Honest Exit Gates

- [ ] `d2m_cuda_ops` compiles cleanly on Ohad's PC via `nvcc 12.8.93` + `MSVC 14.52` inside `C:\d2m_cache\cuda_ext` (`0` Hebrew-path errors).
- [ ] All 3 kernels match PyTorch reference forward & backward within **`< 1e-4`**.
- [ ] Microbenchmark @ `1536px` / `1M` GS proves **`>= 1.7×` combined speedup** over Python fallback (`~168 ms/iter → <= 95 ms/iter`).
- [ ] `d2m-render bench` @ `1080p` w/ `skybox.npz` improves from **`166.3 → >= 200 FPS`**.
- [ ] Full `pytest` passes (`210+`, `0` failed) with graceful PyTorch fallback verified when `HAS_D2M_CUDA_OPS=False`.

---

## 4. Re-Plan Triggers
- **If** `MSVC 14.52` emits template incompatibility with `nvcc 12.8` (latest VS 18 toolset sometimes needs `-allow-unsupported-compiler`) → pass `-allow-unsupported-compiler` in `extra_cuda_cflags` and verify cleanly on a 10-line test kernel first.
- **If** any kernel doesn't hit numerical parity `< 1e-4` on the first two tries → **stop and isolate** rather than touching trainer code.
