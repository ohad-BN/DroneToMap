# Command reference

The commands are installed in `C:\d2m_cache\venv\Scripts` by `scripts\setup_env.ps1`, or in `~/d2m_cache/venv/bin` by `scripts/setup_env.sh` on Linux and Mac. Each accepts `--help`.

| Command | Purpose |
|---|---|
| `osv-extract inspect` / `extract` | Show what a recording contains; extract keyframes and telemetry |
| `d2m-pose solve` | Camera positions and lens calibration |
| `d2m-train run` | Train, evaluate and export a model |
| `d2m-spirula install` / `check` | Download Spirula Studio; show which graphics cards it can use here |
| `d2m-spirula train` | Train with Spirula: `--quality fast`, `standard`, `best` or `maximum`; anything after `--` is passed on to it |
| `d2m-train merge-chunks` | Merge the parts of a long flight again, without training |
| `d2m-train defog` | Remove the haze of a finished model |
| `d2m-train reflight` | Suggest where to fly again |
| `d2m-train reliability` | Mark which parts of a model match the photos |
| `d2m-train floor-plan` | Draw an indoor model from above, without its ceiling |
| `d2m-blindspots` | Find and repair areas the flight did not see |
| `d2m-collision build` | Build TSDF/ESDF physics, Surface Nets mesh (`tsdf_mesh.bin`), `collision_grid.bin`, and optional hardened `hitboxes.json` |
| `d2m-collision hologram` | Extract compact `D2MP` RGB point cloud (`hologram_points.bin`) for the 3D Hologram Overview (pure CPU) |
| `d2m-collision tactical-map` | Build multi-floor teal/charcoal/white tactical minimap (`tactical_map.json`; add `--semantic-ai` for optional local OWLv2 keep/suppress pass) |
| `d2m-collision diorama` | Build sky/cloud-stripped 3DGS miniature `diorama.splat` + `diorama_meta.json` for all-axis Spark slicing overview (pure CPU, ~0.6–1.7 s) |
| `d2m-bundle backfill` / `validate` | Create or check `scene_bundle.json` for a run |
| `d2m-render video` | Make a video of a flight through the model |
| `d2m-render bench` / `preview` | Rendering speed; a single image |
| `d2m-api serve` / `openapi` | Start the server; export the API schema |

## Spirula Studio

Settings for unusual cases, as environment variables:

| Variable | Meaning |
|---|---|
| `D2M_SPIRULA` | Path of another Spirula program, such as one built from source |
| `D2M_SPIRULA_DEVICE` | The graphics card to use, by part of its name, or by the number or `uuid:` that `spirula sam devices` prints |

## Collisions, TSDF/ESDF physics & 3D hologram

`d2m-collision build` works on **already-rendered scenes without re-training 3DGS**, automatically using GPU `gsplat` when CUDA is available and falling back to pure CPU on macOS / Linux / AMD / Intel:

```powershell
# Default: weighted TSDF + ESDF + Surface Nets mesh + hardened hallway-safe OBBs
d2m-collision build "C:\d2m_cache\runs\clip" --mode tsdf --extract-objects

# Optional: add local open-source OWLv2 semantic labels (chair, table, pillar, etc.)
d2m-collision build "C:\d2m_cache\runs\clip" --mode tsdf --extract-objects --semantic-ai

# Force pure-CPU fallback (cross-OS, no CUDA/gsplat required)
d2m-collision build "C:\d2m_cache\runs\clip" --mode tsdf --extract-objects --cpu-only

# Extract compact D2MP RGB point cloud for 3D Hologram Dollhouse Overview (pure CPU, ~1 s)
d2m-collision hologram "C:\d2m_cache\runs\clip"

# Build semantic multi-floor tactical minimap (teal/charcoal/white; add --semantic-ai for cars/trees/furniture filter)
d2m-collision tactical-map "C:\d2m_cache\runs\clip"

# Build sky/cloud-stripped photoreal 3DGS miniature diorama.splat (~14 MB, pure CPU)
d2m-collision diorama "C:\d2m_cache\runs\clip"
```

| Flag | Default | Meaning |
|---|---|---|
| `--mode` | `tsdf` | `tsdf` (TSDF+ESDF+Surface Nets), `consensus` (M4.6 depth-spread occupancy), or `legacy` (raw PLY) |
| `--extract-objects` | off | Separate structural planes via RANSAC and write hallway-safe OBBs to `hitboxes.json` |
| `--semantic-ai` | off | Run optional local `google/owlv2-base-patch16-ensemble` labeling on extracted OBBs |
| `--cpu-only` | off | Force pure-CPU Statistical Outlier Removal + ray carving fallback |
| `--max-spread` | `0.08` (`0.10` tsdf) | Max Gaussian depth spread [m] before discarding noisy pixels |
| `--max-incidence-deg` | `68.0` (`72.0` tsdf) | Max grazing viewing angle [deg] before discarding |
| `--min-views` | `3` | Min agreeing camera stops (consensus mode) |

## Python engine

The recipe used for the results in the [V2 benchmark report](V2_BENCHMARK_REPORT.md):

```powershell
d2m-pose solve "C:\d2m_cache\extracted\clip\manifest.json" `
  --out "C:\d2m_cache\poses\clip" --work-res 1024 --max-features 4000 --dense-landmarks-cap 120000

d2m-train run "C:\d2m_cache\extracted\clip\manifest.json" `
  --poses "C:\d2m_cache\poses\clip\poses.json" `
  --drone-mask-path "C:\d2m_cache\poses\clip\drone_mask.npz" `
  --out "C:\d2m_cache\runs\clip_v2" `
  --camera-mode single_lens --strategy mcmc --work-res 1024 --iters 15000 --max-gaussians 1800000 `
  --mcmc-noise-lr 50000 --mcmc-opacity-reg 0.002 --mcmc-scale-reg 0.002 `
  --skybox --skybox-res 64 --appearance-mode bilagrid --bilagrid-shape auto --importance-sampling
```

Long flights can be trained in overlapping parts and merged. `--save-chunks-dir` keeps the parts, so merging can be
repeated in seconds:

```powershell
d2m-train run ... --chunked --merge-mode neighbor_dedup --auto-polish-iters --save-chunks-dir "C:\d2m_cache\chunks\clip"
d2m-train merge-chunks "C:\d2m_cache\chunks\clip" --out "C:\d2m_cache\runs\clip_remerged" --merge-mode neighbor_dedup
```

## C++/CUDA engine

Build it with `native\build.ps1`, then add `--engine native`. It needs `--camera-mode single_lens` and does not support
`--chunked` or `--skybox`. By default it runs 23,500 steps plus a polish of 3,000, with at most 1.5 million splats; `--iters` and
`--max-gaussians` change that. Growth cuts long splats in two where the image error is largest; `--native-setting split=0`
with `--native-setting error_score=0` restores the earlier opacity-based growth. `--native-setting NAME=VALUE` overrides any field of `TrainConfig` in
[trainer.h](../native/src/train/trainer.h).

## Removing haze

```powershell
d2m-train defog "C:\d2m_cache\runs\clip"
```

Website jobs do this by themselves. A few thousand nearly transparent splats hang in the air in front of the surfaces and
look like a veil from outside the flight path. This removes them from `splat.ply` and `scene.splat`, without training again,
and keeps them in `fog.ply`. On two indoor models the light blocked in front of the surfaces, seen 1 m beside the path, fell
by about half (0.037 to 0.017 and 0.019 to 0.010) for 0.07-0.08 dB on hidden photos. An outdoor model had little haze and
did not change. Blurred surfaces that were filmed from too few places stay blurred. Rebuild the collision grid and the floor
plan after cleaning a model by hand.

## Reliability map

```powershell
d2m-train reliability "C:\d2m_cache\runs\clip"
```

Website jobs do this by themselves. It draws the model from every training photo's position, compares the two, and
writes `reliability.npz`. Press T in the viewer to see the result: green matches the photos, yellow is partly blurred, red
does not match, and purple was filmed from fewer than three keyframes. On photos kept out of training, the predicted
error followed the real one with a rank correlation of 0.76 (one indoor flight). Those photos lie on the flight path; away
from it the colours say how well a surface was filmed, not how it looks from the new side.

## Measuring distances

Press X in the viewer and click two points; the line's length appears with its floor distance and height. The server
finds each point from the depth of the model, and warns when a click falls on an edge or a blurred part. The same point
picked from two places on one indoor flight differed by about 1 cm (median of 23 pairs). The scale itself comes from the
drone's telemetry. Two doors in that flight measured 1.99-2.03 m high, against a usual 2.0-2.1 m, so it is right to within
about 5%; no tape measure has been used.

## Free flight in the viewer

The free camera stops at walls when the model has a collision grid. More than 3 m from the flight path, where little was
filmed, a button offers the way back. R does the same: it moves to the closest point of the path and looks level.

## Floor plan

```powershell
d2m-train floor-plan "C:\d2m_cache\runs\clip"
```

Website jobs do this by themselves, and the map button in the viewer opens the result. The model is cut 1.9 m above the
floor and drawn from above at 2 cm per pixel, with the flight path and a scale bar. Only places the drone could see from
its path are drawn, so rooms behind closed doors are missing. Dark lines are surfaces at head height: walls, but also
tall cupboards. It expects one floor level and is meant for indoor flights.

## Where to fly again

```powershell
d2m-train reflight "C:\d2m_cache\runs\clip"
```

Website jobs do this by themselves. It takes the parts that the reliability map marks as weak and looks for open places,
in sight of the old flight and half a metre from walls, that bring the drone closer to them. The circular arrow in the
viewer lists up to eight places, the most useful first; a click shows the weak part from there, and "Map" opens the
floor plan with the numbers. "Fly slower" means that the old flight already passed close by. The list holds only
surfaces that are in the model: a room that was never filmed is not suggested. No second flight has tested the
suggestions yet. Check every place yourself before flying there: glass, cables and people are not in the wall map.

## Fly-through video

```powershell
d2m-render video "C:\d2m_cache\runs\clip"
```

Website jobs do this by themselves, and the film button in the viewer opens the result. It writes `flythrough.mp4`: a
smooth flight along the recorded path at 1 m per second, or faster so that it never lasts more than 90 seconds. Hovering is
skipped. `--res`, `--fps`, `--fov` and `--speed` change it. The video shows whoever and whatever was filmed, so check
that you may share it.

## Notes

Press N in the viewer, click a point and write. Notes are saved in `notes.json` next to the model, so everyone who opens
that scene on the same server sees them. In the simulator X and N fly the drone; use the buttons at the top right there.

## Rendering speed

```powershell
d2m-render bench --ply "C:\d2m_cache\runs\clip\splat.ply" --path "C:\d2m_cache\runs\clip\path.json" --out "C:\d2m_cache\runs\clip_bench"
```

Foveated rendering draws the centre of the view at full detail and the edges at lower detail. The benchmark compares it
with full rendering (`off`, `balanced`, `aggressive`).

## Indoor and high-detail jobs

Two boxes in the website's job form change the C++ engine's recipe:

- **Filmed indoors** takes about twice as many photos from the recording (`osv-extract extract --min-baseline 0.25
  --min-angle 8 --max-gap 0.5`). Indoors this gained 0.7 dB on hidden photos, also after matching brightness. Outdoors only
  the brightness improved, so it is off by default.
- **High detail** allows 3 million splats. Outdoors it gained 0.24 dB (0.15 after matching brightness) and more detail in
  leaves, for about twice the training time and 5 GB of GPU memory instead of 2.

## Quality tiers

The website trains with the C++ engine's `standard` recipe and has no tiers to choose from; steps and splat limit can be
typed under Advanced. Through the API a tier sets both. They grow with flights longer than 120 seconds, up to three times
the steps and 4 million splats. Only `standard` has been measured.

| Tier | Steps | Splat limit |
|---|---:|---:|
| `quick` | 12,000 | 1.0 million |
| `standard` (default) | 23,500 | 1.5 million |
| `ultra` | 23,500 | 2.25 million |
| `ultra_plus` | 23,500 | 3.0 million |

With the Python engine, on the website (Advanced > engine) and in the API:

| Tier | GPU | Extract / poses / training size | Features | Estimated GPU memory |
|---|---|---|---|---:|
| `quick` | 6 GB RTX | 2048 / 768 / 768 | MCMC, sky, affine colour | 1.1-1.5 GB |
| `standard` | 8 GB RTX | 2560 / 1024 / 1024 | MCMC, sky, bilateral-grid colour | 1.3-2.5 GB |
| `ultra` | 8 GB RTX or more | 3200 / 1024 / 1024 | MCMC, sky, bilateral-grid colour | 2.1-3.0 GB |
| `ultra_plus` | 8 GB RTX or more, 16 GB RAM | 3200 / 1024 / 1536 | also trains in parts and merges them | 2.6-4.5 GB |

## Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `D2M_DATA_DIR` | Folder of `.OSV` recordings | `..\data` |
| `D2M_CACHE_DIR` | Extracted images, poses and runs | `C:\d2m_cache` |
| `D2M_NATIVE_BUILD` | Build folder of the C++ engine | `C:\d2m_cache\native_build` |
| `D2M_DISABLE_CUDA_OPS` | `1` turns off the Python engine's CUDA kernels | `0` |
