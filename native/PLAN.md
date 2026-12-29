# Engine plan

The engine covers reconstruction only: speed, outdoor quality and indoor quality. It is developed on `devenav`; the
simulator, viewer and server are developed on `devohad`. Both are merged into `main`.

## Stages

| # | Stage | Done when | Status |
|---|---|---|---|
| 1 | Sync with `devohad`, native skeleton | builds, loss matches Python | done |
| 2 | Baselines | outdoor and indoor clips measured with the Python trainer | done outdoors; the Python recipe diverges indoors (see below) |
| 3 | Renderer | same image and gradients as gsplat, faster | done, 2.6x |
| 4-5 | Training in C++ | outdoor quality at least the baseline's | done, 1.2 dB above the baseline raw, 0.65 dB exposure-matched |
| 5b | Indoor quality | target set from the indoor baseline, then met | 24.32 dB / 0.849; on 150-210 s: 24.61 dB / 0.832 against 21.55 dB / 0.801 for `devohad` |
| 6 | Integration | `d2m-train run --engine native`, Python stays the default; output contract below | done |
| 7 | Faster training | 1.7x the baseline | done, 2.75x; 2.05x against `devohad` with its CUDA kernels on; 4.3 minutes on an RTX 4070 |
| 8 | Faster extraction and poses | 1.9x and 3.1x, no accuracy loss | done; poses 3.7x (291 s -> 79 s) |
| 9 | Final 120 s test and report | total 1.9x; compared with `devohad` | total 2.7x; see [the report](../docs/ENGINE_REPORT_HE.md) (Hebrew) |

## Clips

Both are from flight 0006, so results are comparable across machines.

- Outdoor: 0-120 s.
- Indoor: 140-340 s (corridors, lobby, lab, stairwell, hall, and a dark corridor at the end); 323 keyframes over 135 m.

## Findings that apply to both engines

- **Rolling shutter.** The sensor takes 15.5 ms to read a frame, about 2 px of skew at 30 deg/s, and a quarter of
  the indoor keyframes turn faster than that. Corrected in the pose solve and in the training crops
  (`src/d2m/pose/rolling_shutter.py`). Poses made before this keep working, uncorrected.
- **MCMC erases rooms the drone has left.** The opacity and scale penalties act on every splat at every step. A
  splat that is out of view gets no other gradient, and Adam scales the tiny penalty up to a full-size step, so it
  fades within a few thousand steps. Indoors this snowballs: the Python trainer recycled 12 million splats by step
  6,000 and its loss rose. The native engine's `visible_only` updates only splats in view. In 5,000-step indoor
  runs that gave 22.34 dB / 0.815 instead of 18.55 dB / 0.773 (exposure-matched).

## Indoor work

What helped: updating only the splats in view, the rolling-shutter correction, slower exposure learning, and a
splat budget that does not depend on image gradients. Measured and not needed:

- Sharp-frame selection and motion-blur modelling: keyframes from fast turns score no worse than the others.
- Vignetting: about 1% or less.
- Depth or normal guidance: training and held-out views score alike (22.3 and 21.9 dB in a short run), so the
  model is not overfitting.

## Open work

1. **Blur.** Growth now splits the splats with the most total image error (`error_score=2`, `split=1`): 24.77 dB / 0.838
   on the 60 s indoor clip instead of 24.61 / 0.832, 23.86 / 0.781 outdoors instead of 23.63 / 0.770, in the same time.
   In the training images, 53% of the fine contrast within 1 m survives instead of 43%. Without splitting, choosing by error
   ruins the model. Next: a 3M cap, 1536 px crops (1024 px uses about half of the sensor's resolution), and twice the keyframes.
   The learning rates of size, colour and opacity used to stay at full strength to the end, so splats kept jumping around the
   best picture. They now fall to 5% during a polish of 3,000 steps instead of 1,500 (`polish_lr_decay`), and positions move
   less there. On the same hidden photos, exposure-matched: indoors 27.24 -> 27.66 dB (better in 19 of 20 moments), outdoors
   25.51 -> 25.80 dB (37 of 38). Fine contrast that agrees with the photo rose by 5% and 2%. Same memory, about 8% more
   training time, same walls in the collision grid. Rate and length were changed together, one run per clip.
   Weak moments are cluttered places, not gaps between keyframes: aligning the hidden cameras again gained only 0.05 dB,
   and twice the splats or keyframes helped the cluttered lab less than the corridors.
   Next: a loss that compares texture strength. In a 400-step trial it kept 5% more fine detail at the same PSNR.
2. **Missing walls close to the drone.** Not caused by `camera_clearance`: 0.2 m instead of 0.5 m gave 24.67 dB and the
   same wall coverage. Drone movement during the sensor readout was ruled out too: under a pixel, and uncorrelated.
3. **Sky.** The native engine has no skybox.
4. **One model for the whole flight**, so the simulator can fly from outdoors to indoors.

## Collisions

The simulator builds its voxel grid from `splat.ply` and ignores faint and large splats. Two engine failures
would show up there: floaters become invisible walls, and a plain wall covered by a few huge splats becomes a
hole. Report both with every indoor result: blocked share of the flown path, and share of rays that hit something.

| Run | Rays that hit | Ceiling | Floor | Path blocked | Opaque splats |
|---|---|---|---|---|---|
| Outdoor, Python baseline | 59.9% | 27.7% | 100% | 0% | 24% |
| Outdoor, `devohad` with kernels | 53.4% | 17.0% | 100% | 0% | 26% |
| Outdoor, native | 68.1% | 34.0% | 100% | 0% | 63% |
| Indoor, native | 99.3% | 93.8% | 95.1% | 2.8% | 55% |

Outdoors most missing rays point at the sky. `lr_opacity` decides how many splats become opaque: half the current
rate scored 0.3 dB better but left too few solid ones for the grid.

## Output contract

Defined by `src/d2m/bundle.py`, which also writes `frames_index.json` and `scene_bundle.json`.

- Right-handed ENU metres, +Z up.
- `splat.ply`, `path.json`, `frames_index.json`, `scene_bundle.json` (engine `devenav`); `skybox.npz` when a skybox
  is trained.
- Orientation is `quat_wxyz`, drone body to ENU, in both JSON files. The body axes are DJI's (x forward, y right,
  z down), so a level drone facing north is `[0, 0.707, 0.707, 0]`, not the identity.
- `rel_front` and `rel_rear` are relative to the extraction manifest's directory.
- Under 7,200 MB of GPU memory. Milestones report PSNR, SSIM, training time, peak memory and splat count.
