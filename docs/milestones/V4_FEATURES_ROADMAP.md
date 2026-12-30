# Version 4 (`V4`) Features Roadmap — Spatial Awareness, Collision Telemetry, Hologram Overview & Polygonic Hitboxes

> **Status:** `DRAFT — Master Roadmap (each milestone M4.1–M4.5 will be planned separately in M4_X_PLAN.md)`  
> **Branch:** `features` (base `de77266`, parallel to `unified-engine` `d0872ba`)  
> **Companion Branch:** `unified-engine` (Einav — selectable rendering/training backend: **Spirula Studio** vs. **DroneToMap native/Python**, plus cross-OS Windows / macOS / Linux support)  
> **Hardware & Runtime Target:** Browser-native WebGL2 / Three.js (`three ^0.172.0`) + pure-CPU NumPy helpers (zero CUDA/PyTorch requirement for viewing, works identically on Windows, macOS Apple Silicon, and Linux)  
> **Related Docs:** [MILESTONE_PLAYBOOK.md](../MILESTONE_PLAYBOOK.md) · [V3_ROADMAP.md](V3_ROADMAP.md) · [ARCHITECTURE.md](../ARCHITECTURE.md)

---

## 1. Strategic Objective

Upgrade DroneToMap's viewer and flight simulator from local, wireframe-based situational feedback into a **complete, intuitive, engine-agnostic 3D spatial awareness suite** covering four pillars:

1. **Accurate Crash & Object-Contact Counting** — distinguish real impacts vs. wall-scraping jitter, classify surface type (wall, floor, ceiling, explicit obstacle/hitbox), and emit a shared structured `CrashEvent[]` feed.
2. **Whole-Scene Informational Minimap** — replace the tiny `24 m` circular voxel-polling radar with a fast, precomputed architectural whole-scene floor map featuring **North-Up ↔ Heading-Up**, elevation tape, pan/zoom, crash pins, and click-to-teleport across *Playback*, *Free*, and *Simulator* modes.
3. **Polygonic Physical Hitboxes & Wall Visualization** — replace unreadable overlapping 2D wire cubes with depth-occluded, greedily meshed polygonal walls and Fresnel X-Ray / crease-edge shaders that match `CollisionWorld.resolveSphere()` **1:1**.
4. **3D Interactable Hologram Overview & Dollhouse Floor Plan** — replace occluded top-down cameras and static 2D floor-plan PNGs with an interactive 3D cutaway hologram that automatically strips ceilings/sky, lets the user slice vertically in real time, orbit 360° like a hologram, and click to fly directly into any room.

> [!IMPORTANT]
> **Playbook Rule:** Do **not** implement `M4.X` directly from this roadmap. Per [MILESTONE_PLAYBOOK.md](../MILESTONE_PLAYBOOK.md), each milestone (`M4.1`–`M4.5`) **must** receive its own dedicated `docs/milestones/M4_X_PLAN.md` (Phases → Sub-Phases → Agenda → 5-Layer Tests → Exit Gates) before implementation begins, and close with `docs/milestones/M4_X_REPORT.md` recording verified test evidence.

### Existing Codebase Anchors Inspected

| Layer | Existing Files | Role Today |
| :--- | :--- | :--- |
| Scene Contract | [`src/d2m/bundle.py`](../../src/d2m/bundle.py) | Frozen `scene_bundle.json` (`1.0`) & `frames_index.json` (`1.0`), ENU meters, `quat_wxyz` |
| Collision Data | [`src/d2m/collision/voxel_grid.py`](../../src/d2m/collision/voxel_grid.py), [`src/d2m/collision/hitboxes.py`](../../src/d2m/collision/hitboxes.py) | Writes `collision_grid.bin` (`zlib_packbits_xmajor_msb`), `collision_meta.json`, and `hitboxes.json` |
| Floor Plan Artifact | [`src/d2m/gs/floor_plan.py`](../../src/d2m/gs/floor_plan.py) | GPU-rendered static `floor_plan.png` + `floor_plan.json` (`origin`, `metres_per_px`, `floor_z`, `cut_z`, `area_m2`) |
| Viewer API | [`src/d2m/api/routes_viewer.py`](../../src/d2m/api/routes_viewer.py) | Serves `/bundle`, `/collision/meta`, `/collision/grid`, `/hitboxes`, `/floor-plan`, `/path`, `/notes`, `/course`, WS `/render` |
| Physics & Collision (TS) | [`frontend/src/viewer/collisionWorld.ts`](../../frontend/src/viewer/collisionWorld.ts), [`frontend/src/viewer/flightPhysics.ts`](../../frontend/src/viewer/flightPhysics.ts), [`frontend/src/viewer/courseEngine.ts`](../../frontend/src/viewer/courseEngine.ts) | `resolveSphere()` returns only `{ pos, vel, hit: boolean }`; `CourseEngine` counts raw boolean edges |
| 3D Overlay & Maps (TS/React) | [`frontend/src/viewer/simOverlay3d.ts`](../../frontend/src/viewer/simOverlay3d.ts), [`frontend/src/components/FlightHud.tsx`](../../frontend/src/components/FlightHud.tsx), [`frontend/src/components/FlightMap3D.tsx`](../../frontend/src/components/FlightMap3D.tsx), [`frontend/src/components/FloorPlanModal.tsx`](../../frontend/src/components/FloorPlanModal.tsx), [`frontend/src/components/RouteOverlayCanvas.tsx`](../../frontend/src/components/RouteOverlayCanvas.tsx) | Depth-occluded Three.js gates/ghost; `144×144` polling radar; empty-void tube map; static PNG modal; 2D canvas wire cubes |
| Viewer Orchestrator | [`frontend/src/pages/ViewerPage.tsx`](../../frontend/src/pages/ViewerPage.tsx) | Coordinates WebSocket render stream, simulator loop, free flight, playback, tools, and modals |

---

## 2. Unified-Engine & Cross-OS Adaptability Architecture (Zero-Conflict Merge Contract)

Because `unified-engine` is evolving in parallel to allow choosing between **Spirula Studio** (Vulkan/CUDA) and **DroneToMap's native/Python engine** across **Windows, macOS, and Linux**, the `features` branch enforces three non-negotiable merge-safety rules:

### Rule 1 — Contract-First (`scene_bundle.json` v1.0 / Backward-Compatible v1.1)
Every `V4` feature consumes **strictly engine-agnostic scene bundle artifacts**:
- **Required (baseline):** `collision_grid.bin`, `collision_meta.json`, `path.json` (plus optional `hitboxes.json`, `course.json`, `notes.json`).
- **Optional enhancements (graceful fallback when missing):** `floor_plan.png` + `floor_plan.json`, and an optional lightweight CPU-extracted `hologram_points.bin` (derived from any engine's `splat.ply`).
- **Never** import or assume `gsplat`, CUDA kernels, PyTorch, `native/`, or Spirula-specific internal formats at viewer runtime.

### Rule 2 — Browser-Native WebGL2 / Three.js & Pure-CPU NumPy
- All four features run **100% client-side in the browser** via Three.js WebGL2 / Canvas2D / Web Workers using already-installed dependencies (`three ^0.172.0`, React 19, TypeScript 5.7, Tailwind v4, Lucide).
- **Zero OS-specific code paths:** identical behavior on Windows, macOS (including Apple Silicon Safari/Chrome), and Linux.
- **Zero GPU-lock dependency:** every spatial tool (Minimap, 3D Hologram Overview, Polygonic Hitboxes viewer, Crash Log) stays fully responsive even when the server GPU returns `409 Conflict` (e.g., while a training job runs).

### Rule 3 — Strict File-Ownership Boundary

| Area | Owned by `unified-engine` (DO NOT break / avoid editing) | Owned by `features` (Safe to create & evolve) | Integration Seam |
| :--- | :--- | :--- | :--- |
| Reconstruction & Native C++/CUDA | `native/`, `src/d2m/gs/*`, `src/d2m/cuda_ops/*`, `src/d2m/pose/*`, `src/d2m/osv/*` | — *(never touched)* | Outputs standard `splat.ply` / `path.json` / `scene_bundle.json` |
| Server Render Engines & Worker | `src/d2m/foveated/*`, `src/d2m/api/worker.py`, `src/d2m/api/tiers.py`, `scripts/*`, `start.bat` | — *(never touched; optional future `clip_z_max` hook documented as interface only)* | WS `/api/viewer/{id}/render` (unchanged request/response backward-compatibility) |
| Pure-CPU Collision & Geometry | — | Optional new pure-NumPy helpers under `src/d2m/collision/` (e.g., `hologram_points.py`) | Pure file artifact next to `collision_grid.bin` |
| Viewer API (`routes_viewer.py`) | Avoid modifying existing render/job logic | Minimal **additive** `GET` routes only (e.g., `/floor-plan/meta`, optional `/hologram-points`) | Strict JSON schemas, graceful `404` when absent |
| Frontend Spatial & Sim Logic | Keep `viewerWs.ts` & `api/types.ts` engine-neutral | **New modular files** under `frontend/src/viewer/` (`crashTracker.ts`, `sceneBounds.ts`, `minimapModel.ts`, `voxelMesher.ts`, `hitboxShaders.ts`) & `frontend/src/components/` (`SceneMinimap.tsx`, `HologramOverview3D.tsx`, `HitboxLegend.tsx`, `CrashBadge.tsx`); minimal surgical wiring in `ViewerPage.tsx`, `SimOverlay3D.ts`, `FlightHud.tsx` | All existing `api/types.ts` fields remain optional/backward-compatible |

> [!TIP]
> **Optional Server-Side Cutaway Hook (Future Convergence):** Once `unified-engine` finishes unifying the Spirula and DroneToMap renderers, `ViewerRenderRequest` can optionally accept `clip_z_max?: number` so live splat views can also slice ceilings directly on the GPU. Until then, `HologramOverview3D` works seamlessly in the browser for **every** engine.

---

## 3. Deep Technical Research & Design Decisions

### Feature A — Crash & Object-Contact Counting

#### Current Gap Diagnosis
- [`CollisionWorld.resolveSphere()`](../../frontend/src/viewer/collisionWorld.ts) returns only `{ pos, vel, hit: boolean }`. It discards **impact position**, **surface normal**, **closing speed**, **source** (voxel vs. explicit box), and **which hitbox** was touched.
- [`CourseEngine.step()`](../../frontend/src/viewer/courseEngine.ts) counts raw boolean rising edges (`hit && !wasHit`) **only while a course is active**, so:
  - Free-flight and Simulator exploration record zero crashes.
  - Scraping along a wall or jittering inside a voxel corner produces false multi-counts (10+ counts for one brush).
  - Gentle floor touch-downs are indistinguishable from high-speed wall collisions.

#### Researched Solution
1. **Rich `ContactInfo` Payload (`collisionWorld.ts` + `flightPhysics.ts`):**
   Extend `ContactResult` backward-compatibly with optional `contacts?: ContactInfo[]`:
   - `pointEnu: Vec3` — world-space contact point on the obstacle/wall surface.
   - `normalEnu: Vec3` — outward unit surface normal pointing from obstacle toward the drone.
   - `impactSpeedMps: number` — normal approach speed $\max(0, -\vec{v} \cdot \hat{n})$ **before** velocity slide projection.
   - `source: "voxel" | "hitbox"`
   - `surfaceClass: "wall" | "floor" | "ceiling" | "object"` — classified from surface normal vertical component:
     - Explicit `hitboxes.json` item → `"object"` (preserving `targetId = box.id`, `targetLabel = box.label`, `targetKind = box.kind`).
     - Voxel contact with $n_z > 0.7$ → `"floor"`.
     - Voxel contact with $n_z < -0.7$ → `"ceiling"`.
     - Otherwise → `"wall"`.
   - `penetrationM: number` — deepest sphere penetration during substeps.

2. **Debounced Episode State Machine (`frontend/src/viewer/crashTracker.ts`):**
   Prevents wall-scraping jitter from inflating crash counts using a three-condition episode rule:
   - A new event is opened when no active episode exists, **OR** any of the following breaks continuity:
     1. Time since last contact exceeds cooldown window (`600 ms`).
     2. Contact point jumps farther than spatial separation threshold (`> 0.50 m`).
     3. Surface normal angle changes abruptly (`> 45°`, i.e., $\hat{n}_1 \cdot \hat{n}_2 < \cos 45^\circ$), OR `targetId` / `surfaceClass` changes.
   - While an episode remains open, it **updates in place** (accumulating `durationMs`, `peakImpactSpeedMps`, and `maxPenetrationM`) instead of incrementing the counter.
   - **Minimum noise floor:** ignore micro-contacts with `impactSpeedMps < 0.05 m/s` unless sustained.

3. **Severity Tiers & Floor-Landing Filter:**
   | Tier | Normal Impact Speed | Visual Feedback | Haptics | Counted As |
   | :--- | :--- | :--- | :--- | :--- |
   | **Touch / Graze** | `0.05 – 1.2 m/s` | Amber edge pulse + quiet tick | Light (`0.3`, `60 ms`) | Touch/Graze count |
   | **Hard Crash** | `> 1.2 m/s` | Red flash + HUD badge pop + wall ripple | Strong (`0.85`, `160 ms`) | Hard Crash count |
   | **Gentle Landing** | `surfaceClass === "floor"` & `speed < 0.6 m/s` | Subtle cyan status (configurable toggle) | None | Excluded from crash count by default |

4. **Unified Consumer Feed (`CrashEvent[]`):**
   All UI and 3D views subscribe to the same structured ring buffer (with total counters by tier & surface class + Reset button):
   - **Flight HUD:** compact `CRASHES` / `TOUCHES` pill with expandable recent event drawer (`time`, `surface/label`, `speed m/s`).
   - **Course Engine:** optionally reads debounced episode events so race penalties stop double-counting scrapes.
   - **Whole-Scene Minimap (`M4.2`):** plots persistent color-coded `×` impact pins (amber/red).
   - **Polygonic Hitboxes (`M4.3`):** triggers a localized expanding shockwave ripple at `uHitPos`.
   - **3D Hologram Overview (`M4.4`):** renders clickable 3D impact markers to review where collisions occurred.

---

### Feature B — Whole-Scene Informational Minimap

#### Current Gap Diagnosis
- `TacticalMinimap` in [`FlightHud.tsx`](../../frontend/src/components/FlightHud.tsx) is a fixed `144×144 px` circular radar limited to a `24 m` local radius.
- It runs brute-force nested loops calling `collisionWorld.isPointSolid()` on every React render (`~64 × 64` lookups × 2–3 heights ≈ `12,000+` calls/frame), producing only two noisy colors.
- It is invisible in **Playback** and **Free** modes, lacks whole-scene orientation, lacks altitude context, and has zero interaction (no expand, pan/zoom, North-Up toggle, or teleport).

#### Researched Solution (Indoor Drone GCS UX Best Practices)
Based on indoor GPS-denied Ground Control Station (GCS) design standards:

1. **One-Time Precomputed Multi-Layer 2D Architectural Canvas (`frontend/src/viewer/minimapModel.ts`):**
   Build an offscreen `<canvas>` **once per scene load** (`< 20 ms` directly from `collision_grid.bin`, **zero per-frame voxel polling**). Separate semantic layers can be toggled instantaneously:
   - **Photorealistic Underlay (optional):** if `floor_plan.png` + `floor_plan.json` exist, drape the clean orthographic floor plan aligned strictly via `origin` and `metres_per_px`.
   - **Auto-Projected 2.5D Architectural Plan (always available fallback for any engine):**
     - **Open flyable floor footprint** — subtle dark-slate fill showing rooms/corridors where the drone can safely fly (inferred from floor occupancy & recorded path clearance).
     - **Vertical structural walls** — high-contrast crisp outlines where solid voxels span **`≥ 3` consecutive vertical cells** (`≥ 0.6 m` tall at `0.20 m` voxel size), cleanly filtering out thin noise/tables.
     - **Low obstacles / furniture** — muted warm-gray tint below waist height (`floor_z + 0.25 m` to `floor_z + 1.2 m`).
     - **Overhead / low-ceiling warning hatch** — subtle diagonal hatch where ceiling clearance above the nominal flight band drops below `1.0 m`.
     - **Explicit labeled hitboxes (`hitboxes.json`)** — semantic outlines (`building` amber, `obstacle` yellow, `nofly` striped crimson) with legible micro-labels when expanded.
   - **Path & Telemetry Overlay:** recorded `path.json` centerline + coverage halo (dimming areas far from captured frames), live flown breadcrumb trail, course gates, pinned notes, and `M4.1` crash `×` pins.

2. **Whole-Scene Auto-Fit + Expandable Interactive Layout:**
   - **Compact HUD Mode (`~240×190 px` rectangular rounded card):** rectangular framing matches real indoor floor plans and corridors far better than a circle (no clipped corners!). Defaults to **Whole-Scene Auto-Fit** so the entire mapped area is readable at a glance.
   - **Expanded Interactive Map Mode (`~460×360 px` or toggleable overlay, hotkey e.g. `Tab` / button):**
     - Mouse wheel zoom & drag pan (`Fit to Scene` + `Center on Drone` buttons).
     - **North-Up ↔ Heading-Up** compass toggle button:
       - *North-Up:* building stays locked to ENU North (+Y up) for global mental mapping.
       - *Heading-Up:* map rotates smoothly under the drone arrow for tight indoor navigation.
     - **Scale bar** in metres (`1 m / 2 m / 5 m / 10 m`) auto-chosen from zoom level.
     - **Click-to-Teleport** (Free/Simulator modes): click any open spot on the map to fly/jump there safely at current clearance height (resolved away from walls via `CollisionWorld`).
   - **Vertical Elevation Tape (Right Edge of Minimap):**
     Solves the classic 2D-map blindspot of lost height context:
     - Shows detected `floor_z`, `ceiling_z` (when indoor), current drone altitude `z`, and AGL bar.
     - Color-coded clearance indicator: **Green** (safe margin), **Yellow** (`< 1.0 m` to floor/ceiling), **Red** (`< 0.45 m` collision imminent).
   - **Mode Availability:** visible in **Playback**, **Free Flight**, and **Simulator** modes.

---

### Feature C — 3D Interactable Hologram Overview & Dollhouse Floor Plan

#### Current Gap Diagnosis
- Legacy `overview` camera in [`trajectory.ts`](../../frontend/src/viewer/trajectory.ts) orbits far above the scene looking down — **indoor ceilings, outdoor roofs, and skybox splats completely block the view**, making it uninformative.
- [`FloorPlanModal.tsx`](../../frontend/src/components/FloorPlanModal.tsx) is a static, flat 2D PNG image with zero rotation, altitude context, or live interaction.
- [`FlightMap3D.tsx`](../../frontend/src/components/FlightMap3D.tsx) is a bare floating yellow tube in an empty dark void with no walls, floor, or spatial context.

#### Researched Solution (Matterport Dollhouse + Tactical Hologram)
Unify `FlightMap3D` and `FloorPlanModal` into a single **100% browser-native Three.js WebGL2 Interactive 3D Hologram** (`frontend/src/components/HologramOverview3D.tsx`) that renders instantaneously on **all OSs and all engines** (even when the server GPU is busy).

1. **Three-Mechanism Ceiling & Sky Occlusion Solver:**
   | Mechanism | How It Works | Problem Solved |
   | :--- | :--- | :--- |
   | **1. Auto Floor/Ceiling Detection (`sceneBounds.ts`)** | Uses `floor_plan.json` (`floor_z`, `cut_z`) when available; otherwise runs a pure-CPU vertical voxel histogram relative to `path.json` (peaks below/above trajectory) to detect `floor_z`, `ceiling_z`, and `isIndoor`. | Automatically opens indoor rooms without manual tuning. Default cut height: **`ceiling_z - 0.35 m`** indoors (or `floor_z + 2.4 m` fallback); no hard ceiling cut outdoors. |
   | **2. Real-Time Vertical Z-Cutaway Slider** | Passes `uClipZMax` (and optional `uClipZMin` for multi-floor slices) directly to the custom GLSL shaders of the polygonal shell, point cloud, and hitboxes. Adds a **glowing cyan laser cross-section contour** along the exact slice height. | Smooth Matterport-style dissection with quick presets: **Auto Dollhouse**, **Wall Cut (1.5 m)**, **Full Shell**, **Low Slice**. |
   | **3. View-Dependent Wall Auto-Peel (Optional Toggle)** | Computes dot product between camera look vector and exterior face normal (or uses `THREE.BackSide` / angle-based alpha fade) so near-side exterior walls fade softly while interior rooms and far walls stay crisp. | Rotating 360° around an enclosed room never gets blocked by the wall closest to the orbit camera. |

2. **Multi-Layer Hologram Stack (Composable & Progressive):**
   - **Layer 1 — Structural Hologram Shell (reuses `M4.3` mesh):** greedily meshed walls & floor from `collision_grid.bin` styled with translucent **Fresnel rim glow**, subtle animated vertical elevation scanlines, and crisp `30°` crease-edge wirelines.
   - **Layer 2 — Draped Floor Texture (optional):** if `floor_plan.png` + `floor_plan.json` exist, projects the clean photorealistic floor plan onto a horizontal quad at `z = floor_z + 0.01 m` for instant room recognition.
   - **Layer 3 — Lightweight Hologram RGB Point Cloud (optional enhancement):** a tiny pure-CPU helper (`src/d2m/collision/hologram_points.py`) extracts a voxel-downsampled RGB point cloud (`50k–150k` points, quantized binary `< 2 MB`, `hologram_points.bin`) directly from **any engine's** `splat.ply` (excluding skybox / far-above ceiling points). Renders as crisp depth-sorted `THREE.Points` with the same `uClipZMax` clipping shader — giving true colored architectural intuition in a fraction of a second with zero GPU training dependency.
   - **Layer 4 — Interactive Scene Markers:** 3D flight path tube (traveled vs. remaining), live Avata drone pose, active course gates, explicit `hitboxes.json` volumes, pinned notes, and `M4.1` crash impact markers.

3. **Controls & Navigation:**
   - Smooth orbit, pan, and zoom (`OrbitControls`-style damped camera, including touch/trackpad support for macOS).
   - **Click-to-Fly-Here** raycast on floor/shell → transitions straight into Free Flight or Simulator at that exact ENU coordinate (with safe clearance above floor).
   - **Quick Camera Presets:** Isometric Dollhouse, Top-Down Orthographic Blueprint, Reset to Drone.
   - Works as both the `O`/`M` overview mode AND automatic graceful fallback when the live GPU returns `409 Conflict`.

---

### Feature D — Understandable Polygonic Visualization of Physical Walls & Hitboxes

#### Current Gap Diagnosis
- [`sampleNearbyWireframeBoxes()`](../../frontend/src/viewer/collisionWorld.ts) strides voxels by `2` (skipping 7 out of 8 cells!) and outputs up to `180` floating 12-edge cubes.
- [`RouteOverlayCanvas.tsx`](../../frontend/src/components/RouteOverlayCanvas.tsx) draws them on a flat 2D canvas with **zero depth occlusion** and no faces — overlapping cyan rectangles across every wall quickly become an unreadable wireframe "spiderweb."

#### Researched Algorithm Comparison (Voxel Grid → Clean Polygonal Walls)

| Algorithm | Output Style | Poly Count Reduction | Physics Fidelity vs `resolveSphere()` | Sharp Wall Corners | Build Speed (Browser JS) | Visual Clarity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Voxel Cubes *(current)* | Every cell as 12 tris / 12 edges | `0%` (worst) | Exact | Yes | Fast | **Poor** (dense grid noise) |
| **Chunked 3D Greedy Meshing** *(Recommended Primary)* | Merged coplanar quads across `16×16×16` chunks, interior faces culled | **`80–92%`** | **Exact 1:1** | **Yes (crisp 90°)** | **`< 80 ms`** (Web Worker) | **Excellent** (clean flat wall sheets with crease-only outlines) |
| **Surface Nets** *(Recommended Optional Smooth Mode)* | Smooth quad-dominant isosurface (1 vertex/crossing cell) | `~50–70%` | Approximate (~½ voxel smoothing) | Rounded | Fast (~20% faster than MC) | **Very Good** for diagonal/curved walls |
| Marching Cubes | Dense triangles from 256-case table | `~20–40%` | Approximate | Rounded / blobby | Medium | Fair (cluttered diagonals, high poly count) |
| Dual Contouring | Sharp feature-preserving quads via QEF/Hermite | `~70–85%` | Approximate | Yes | Slow / high complexity | Good, but requires normal/SDF Hermite data not stored in bitset |

#### Recommended Hybrid Architecture
1. **Primary Engine — Chunked 3D Greedy Meshing (`frontend/src/viewer/voxelMesher.ts`):**
   - Runs purely in TypeScript inside a **Web Worker** (falls back cleanly to main thread if needed) directly on `collision_grid.bin` — **zero backend changes, zero extra files needed**.
   - Partitions the grid into `16×16×16` chunks so frustum culling and incremental distance filtering stay ultra-fast.
   - Performs 6-direction hidden-face culling and greedy 2D slice merging per face direction (`+X, -X, +Y, -Y, +Z, -Z`).
   - Tags each merged face with its **normal semantic class** (`wall`, `floor`, `ceiling`) during meshing so users can toggle **Floor/Ceiling** off independently of **Walls** without re-meshing!
   - Matches `CollisionWorld.resolveSphere()` **1:1** — what the user sees is literally the exact collision boundary.
   - *Optional M4.3 stretch / mode toggle:* **Surface Nets** smoothing pass for angled/diagonal rooms where `20 cm` stair-stepping feels distracting.

2. **Understandable 3-Layer Architectural Shader (`frontend/src/viewer/hitboxShaders.ts`):**
   Designed so walls read clearly *over* the photorealistic 3DGS feed without obscuring it:
   - **Layer 1 — Translucent Fresnel X-Ray Fill:**
     $$\alpha_{\text{fresnel}} = \alpha_{\text{base}} + (1 - \alpha_{\text{base}}) \cdot (1 - |\hat{n} \cdot \hat{v}|)^p$$
     Centers stay nearly transparent (`~0.08–0.14`) so you still see the real room behind them; grazing silhouettes and corners glow cleanly so depth and wall separation pop immediately.
   - **Layer 2 — Crease-Only Edge Outlines:**
     Generated with `THREE.EdgesGeometry(geo, 30°)` — renders **only true structural corners and wall edges**, eliminating 100% of internal coplanar triangle diagonals!
   - **Layer 3 — Spatial Distance Fade, Proximity Heat & Impact Ripple:**
     - **Local Bubble Fade (in FPV/Chase Simulator mode):** smoothly fades wall meshes between `2.0 m` (crisp) and `10.0 m` (invisible) around the drone so distant walls never clutter the screen; **Full Scene** mode disables fade for inspection or `HologramOverview3D`.
     - **Proximity Heat Ramp:** shader uniform `uDronePos` tints wall faces within `1.5 m` smoothly from cool cyan → amber → critical red (`< 0.6 m`).
     - **Impact Shockwave Ripple:** `M4.1` feeds `uHitPos` + `uHitTime` to draw a crisp expanding ring right where the drone just bumped a wall.

3. **Semantic Color Coding & Minimal Legend UI (`frontend/src/components/HitboxLegend.tsx`):**
   | Category | Default Color | Pattern / Behavior |
   | :--- | :--- | :--- |
   | **Walls (voxel mesh)** | Cyan (`#22d3ee`) | Fresnel X-Ray + crease edges; shifts amber→red near drone |
   | **Floor / Ceiling (voxel mesh)** | Muted Slate / Indigo (`#64748b` / `#6366f1`) | Hidden or dimmed by default to reduce clutter; toggleable |
   | **`building` (explicit box)** | Amber (`#fb923c`) | Solid crisp box frame + subtle diagonal fill + corner ticks |
   | **`obstacle` (explicit box)** | Safety Yellow (`#facc15`) | Clean translucent bounding volume + crease outline |
   | **`nofly` (explicit box)** | Crimson (`#f43f5e`) | Pulsing animated warning stripes + high-contrast outline |

   Compact filter pills when hitboxes are enabled: `[Walls] [Floor/Ceil] [Boxes]` · Style: `[X-Ray | Edges | Solid]` · Scope: `[Local Bubble | Full Scene]`.

---

## 4. Milestone Roadmap & Optimal Execution Order (`M4.1`–`M4.5`)

**Sequencing rationale:** Build the **Polygonic Hitbox & Wall Mesh Engine (`M4.3`) BEFORE the 3D Hologram Overview (`M4.4`)** so `M4.4` directly reuses `M4.3`'s greedy mesh chunks, semantic wall/floor/ceiling tags, and custom GLSL shader infrastructure (zero duplicated geometry code).

```mermaid
flowchart LR
    BASE["main / features base (de77266)"] --> M4_1["M4.1: Crash & Object-Contact Counter"]
    BASE --> M4_2["M4.2: Whole-Scene Informational Minimap"]
    BASE --> M4_3["M4.3: Polygonic Physical Hitboxes & Wall Mesh Engine"]
    M4_1 --> M4_2
    M4_1 --> M4_3
    M4_1 --> M4_4["M4.4: 3D Interactable Hologram Overview & Dollhouse"]
    M4_3 --> M4_4
    M4_2 --> M4_4
    M4_2 --> M4_5["M4.5: Cross-Engine / Cross-OS & unified-engine Merge Verification"]
    M4_4 --> M4_5
```

| ID | Milestone | Depends On | Primary Deliverables | Target Quantitative Exit Gates |
| :--- | :--- | :--- | :--- | :--- |
| **`M4.1`** | **Crash & Object-Contact Counter** | Base (`de77266`) | Rich `ContactInfo` in `collisionWorld.ts`; debounced `crashTracker.ts` episode engine; severity tiers + floor-landing filter; HUD counter & event drawer; `CourseEngine` integration | Scraping a wall for `2 s` counts as **1** episode (not `20+`); normal classification accurate (`wall`/`floor`/`ceiling`/`object`); `100%` Vitest pass |
| **`M4.2`** | **Whole-Scene Informational Minimap** | Base (`M4.1` for pins) | `minimapModel.ts` precomputed multi-layer 2D map; `SceneMinimap.tsx` compact whole-scene + expandable pan/zoom panel; North-Up ↔ Heading-Up; elevation tape; click-to-teleport; works in all 3 viewer modes | Precompute **`< 25 ms`** (zero per-frame voxel polling); fits whole scene at default zoom; elevation alerts verified against `floor_z`/`ceiling_z` |
| **`M4.3`** | **Polygonic Physical Hitboxes & Wall Mesh Engine** | Base (`M4.1` for ripple) | `voxelMesher.ts` chunked `16×16×16` 3D Greedy Mesher (Web Worker + semantic tags); optional Surface Nets mode; `hitboxShaders.ts` (Fresnel X-Ray + `30°` crease edges + bubble fade + heat ramp + impact ripple); `HitboxLegend.tsx` inside `SimOverlay3D` | **`≥ 80%`** triangle reduction vs. naive cubes; builds **`< 100 ms`** off-main-thread; zero internal coplanar diagonal lines; exact `1:1` match with `resolveSphere()` |
| **`M4.4`** | **3D Interactable Hologram Overview & Dollhouse Floor Plan** | `M4.3` (+ `M4.1`, `M4.2`) | `sceneBounds.ts` auto floor/ceiling detection; `HologramOverview3D.tsx` unifying `FlightMap3D` + `FloorPlanModal` with Z-cutaway slider, laser contour, wall auto-peel, draped `floor_plan.png`, optional CPU `hologram_points.py` RGB point cloud, crash/gate/note markers, click-to-fly-here | Indoor ceilings automatically removed on open; real-time cutaway runs at **`≥ 60 FPS`** in WebGL2; works with `0` backend GPU (including during `409 Conflict`) |
| **`M4.5`** | **Cross-Engine / Cross-OS & `unified-engine` Convergence Verification** | `M4.1`–`M4.4` | Clean rebase/merge dry-run with `unified-engine`; test scenes from both engines (native/Python + Spirula-exported `splat.ply`); graceful fallback checks when optional artifacts (`floor_plan.png`, `hologram_points.bin`, `hitboxes.json`) are missing; updated user docs | Zero merge conflicts in `native/`, `src/d2m/gs/`, `src/d2m/foveated/`; `tsc --noEmit`, `npm test`, `npm run build`, and Python `pytest` all green; verified on minimal & full bundles |

---

## 5. High-Level Milestone Scope Cards

*(Each card below is a high-level charter only — full Sub-Phases, Agenda, 5-Layer Tests, and Exit Gates will be authored in `docs/milestones/M4_X_PLAN.md` immediately before implementing that milestone.)*

### `M4.1` — Crash & Object-Contact Counter
- **Goal:** Give pilots and demo reviewers trustworthy, jitter-free contact counting with full physical context (what was hit, where, how hard).
- **Primary Files:** `[MODIFY]` `frontend/src/viewer/collisionWorld.ts`, `frontend/src/viewer/flightPhysics.ts`, `frontend/src/viewer/courseEngine.ts`, `frontend/src/components/FlightHud.tsx`, `frontend/src/pages/ViewerPage.tsx`; `[NEW]` `frontend/src/viewer/crashTracker.ts`, `frontend/src/components/CrashBadge.tsx`, unit tests.
- **Key Risks:** Substep collision resolution firing multiple contacts in a single physics tick (mitigate by selecting worst-penetration/highest-impact-speed primary contact per episode tick and grouping by normal/target).

### `M4.2` — Whole-Scene Informational Minimap
- **Goal:** Turn the minimap into a true whole-scene architectural GCS map that answers *"where am I, what's the full layout, how high am I, and where did I crash?"* at a glance.
- **Primary Files:** `[NEW]` `frontend/src/viewer/minimapModel.ts`, `frontend/src/components/SceneMinimap.tsx`, unit tests; `[MODIFY]` `frontend/src/components/FlightHud.tsx`, `frontend/src/pages/ViewerPage.tsx`, optionally minimal additive `GET /api/viewer/{id}/floor-plan/meta` in `src/d2m/api/routes_viewer.py` + `frontend/src/api/client.ts`.
- **Key Risks:** Coordinate mismatch between `floor_plan.png` pixel frame (top-left origin, north-up) and ENU world frame (mitigate with shared math tests verifying world→px→world round-trip error `< 0.01 m`).

### `M4.3` — Polygonic Physical Hitboxes & Wall Mesh Engine
- **Goal:** Render physical collision walls and explicit hitboxes as clean, unmistakable architectural geometry inside the live 3DGS simulator — no spiderweb wireframes.
- **Primary Files:** `[NEW]` `frontend/src/viewer/voxelMesher.ts`, `frontend/src/viewer/voxelMesher.worker.ts`, `frontend/src/viewer/hitboxShaders.ts`, `frontend/src/components/HitboxLegend.tsx`, unit/math tests; `[MODIFY]` `frontend/src/viewer/simOverlay3d.ts`, `frontend/src/pages/ViewerPage.tsx` (deprecate legacy 2D wire cubes in `RouteOverlayCanvas.tsx`).
- **Key Risks:** WebGL depth sorting artifacts between transparent Fresnel wall faces and 3D gates/ghost drone (mitigate with `depthWrite: false` on Fresnel fills, crease edges rendered second, explicit `renderOrder` layering).

### `M4.4` — 3D Interactable Hologram Overview & Dollhouse Floor Plan
- **Goal:** Deliver a signature "hologram table" 3D overview where indoor rooms are automatically opened up, sliceable in height, rotatable from any angle, and clickable to jump straight into flight.
- **Primary Files:** `[NEW]` `frontend/src/viewer/sceneBounds.ts`, `frontend/src/components/HologramOverview3D.tsx`, optional pure-CPU `src/d2m/collision/hologram_points.py` + additive `GET /api/viewer/{id}/hologram-points` in `src/d2m/api/routes_viewer.py`, tests; `[MODIFY]` `frontend/src/pages/ViewerPage.tsx`, `frontend/src/components/FloorPlanModal.tsx` (or unify into `HologramOverview3D`).
- **Key Risks:** Huge outdoor scenes exceeding WebGL buffer/memory comfort (mitigate with chunk culling + capped point cloud budget `≤ 150k` points). Also keep `z`-clipping plane consistent with ENU→Three.js axis mapping `(x, y, z)_ENU → (x, z, -y)_Three`.

### `M4.5` — Cross-Engine / Cross-OS & `unified-engine` Convergence Verification
- **Goal:** Prove that everything built on `features` merges cleanly into `unified-engine` and functions identically whether the user picks **Spirula Studio** or **DroneToMap's native/Python engine** on Windows, macOS, or Linux.
- **Primary Focus:** Merge dry-run, fallback matrix testing (with/without `floor_plan.png`, `hologram_points.bin`, `hitboxes.json`, `409 Conflict` GPU lock), performance check, and documentation sync.
- **Key Risks:** Divergence in `ViewerPage.tsx` or `api/types.ts` if `unified-engine` adds engine selector UI controls concurrently (mitigate by keeping `features` changes in `ViewerPage.tsx` minimal and isolated into standalone components).

---

## 6. Next Step

Review this roadmap and confirm milestone order (`M4.1 → M4.2 → M4.3 → M4.4 → M4.5`). When ready to begin execution, plan **`M4.1`** separately in **`docs/milestones/M4_1_PLAN.md`**.
