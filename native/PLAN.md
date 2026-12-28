# Engine plan (`devenav`)

`devenav` is the reconstruction engine only: speed, outdoor quality and indoor quality. The simulator,
viewer and Studio UI belong to `devohad`; this branch does not touch `frontend/` and leaves the API alone.

## Stages

| # | Stage | Done when | Status |
|---|---|---|---|
| 1 | Sync with `devohad`, native skeleton | builds, loss matches Python | done |
| 2 | Baselines | outdoor and indoor clips measured with the Python trainer | outdoor running |
| 3 | Renderer | same image and gradients as gsplat, faster | done, 2.6x |
| 4-5 | Training in C++ | outdoor quality at least the baseline's | written, not yet run on a flight |
| 5b | Indoor quality | target set from the indoor baseline, then met | open |
| 6 | Integration | `d2m-train run --engine native`, Python stays the default; output contract below | `frames_index.json` done |
| 7 | Faster training | 1.7x the baseline | open |
| 8 | Faster extraction and poses | 1.9x and 3.1x, no accuracy loss | extraction done; poses written, not yet run on a flight |
| 9 | Final 120 s test and report | total 1.9x; compared with `devohad` | open |

## Clips

Both are from flight 0006, so results are comparable across machines.

- Outdoor: 0-120 s.
- Indoor: a fixed part of about 140-340 s (corridors, lab, stairwell); exact range to be set with the baseline.

## Indoor work, in order

Each item stays only if it improves the held-out score on the indoor clip without hurting the outdoor one.

1. Splat count independent of image gradients. The 0008 run ended with 176k splats over 243 m because white
   walls never reached the gradient threshold.
2. More steps per image, paid for by the faster engine (0008 had about 11).
3. Exposure per image, against lighting swings of up to 8 dB.
4. Sharp-frame selection.
5. Flat-surface guidance from depth or normals.
6. Motion-blur modelling, only if 4 is not enough.

## Collisions

The simulator builds its voxel grid from `splat.ply` and ignores faint and large splats. Two engine failures
would show up there: floaters become invisible walls, and a plain wall covered by a few huge splats becomes a
hole. Report both with every indoor result: blocked share of the flown path, and share of rays that hit something.

## Output contract

Defined in `docs/V2_SIMULATOR_AGENDA.md`, section 4, on `devohad`.

- Right-handed ENU metres, +Z up.
- `splat.ply`, `path.json`, `frames_index.json`; `skybox.npz` when a skybox is trained.
- Orientation is `quat_wxyz`, drone body to ENU, in both JSON files. The body axes are DJI's (x forward, y right,
  z down), so a level drone facing north is `[0, 0.707, 0.707, 0]`, not the identity.
- `url_front` and `url_rear` are relative to the extraction manifest's directory; the server turns them into URLs.
- Under 7,200 MB of GPU memory. Milestones report PSNR, SSIM, training time, peak memory and splat count.
