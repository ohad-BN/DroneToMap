# M4.3 Plan — Polygonic Physical Hitboxes & Wall Mesh Engine

> **Status:** Completed  
> **Branch:** `features` (post-`M4.2` commit `4737229`)  
> **Depends On:** `M4.1` ([`M4_1_REPORT.md`](M4_1_REPORT.md) — `CrashEvent` impact ripple feed), `M4.2` ([`M4_2_REPORT.md`](M4_2_REPORT.md) — `sceneBounds.ts`), [`V4_FEATURES_ROADMAP.md`](V4_FEATURES_ROADMAP.md)  
> **Skills Loaded:** [`.agents/skills/milestone-planner/SKILL.md`](../../../.agents/skills/milestone-planner/SKILL.md)  
> **Target VRAM Ceiling:** `0 MB` additional server GPU VRAM (100% browser Three.js WebGL2 / Web Worker; hard project cap: `7,200 MB`)  
> **Cross-Engine / Cross-OS Scope:** Engine-agnostic (`unified-engine` Spirula + native/Python); zero Python/CUDA/native file changes; Windows/macOS/Linux browser-identical.

---

## 1. Objective & Scope

Replace the unreadable, unoccluded 2D canvas wireframe cube spiderweb (`sampleNearbyWireframeBoxes()` + `RouteOverlayCanvas.tsx`) with **clean, depth-occluded, architectural polygonal walls and semantic hitboxes** inside [`SimOverlay3D`](../../../frontend/src/viewer/simOverlay3d.ts) — reusable verbatim by **`M4.4` 3D Hologram Overview**.

### In Scope
1. **Chunked 3D Greedy Meshing (`frontend/src/viewer/voxelMesher.ts` + Web Worker fallback):**
   - Operates directly on `CollisionWorld`'s x-major bitset grid (`collision_grid.bin`) — **zero backend edits, exact 1:1 physical fidelity** with `CollisionWorld.resolveSphere()`.
   - Partitions the grid into **`16×16×16`** chunks so frustum culling and distance filtering stay fast.
   - Performs 6-direction hidden-face culling and 2D greedy rectangle merging per slice (`+X, -X, +Y, -Y, +Z, -Z`), targeting **`≥ 80%` triangle reduction** vs. naive per-voxel cubes.
   - Splits output buffers cleanly by semantic normal class during meshing — **`walls`** (`±X, ±Y`), **`floor`** (`+Z`), and **`ceiling`** (`-Z`) — so users can toggle Floor/Ceiling independently of Walls **without re-meshing**.
   - Outputs Three.js Y-up (`(x, y, z)_ENU → (x, z, -y)_Three`) positions, unit normals, and indices, with optional `Web Worker` offload (`voxelMesher.worker.ts`) and synchronous main-thread fallback for test/restricted environments.
2. **Understandable 3-Layer Architectural Shaders (`frontend/src/viewer/hitboxShaders.ts`):**
   - **Layer 1 — Translucent Fresnel X-Ray Fill:** center stays transparent so the 3DGS room remains readable behind walls; grazing silhouettes glow clearly.
   - **Layer 2 — Crease-Only Edge Outlines:** `THREE.EdgesGeometry(geo, 30°)` — eliminates 100% of internal coplanar triangle diagonals!
   - **Layer 3 — Spatial Fade, Proximity Heat & Impact Shockwave Ripple:**
     - `uDronePos` uniform drives **Local Bubble Fade** (`2.0 m` crisp → `10.0 m` invisible in FPV/Chase; disabled in `Full Scene` scope & `M4.4` Hologram).
     - Proximity heat ramp tints wall faces within `1.5 m` smoothly from cool cyan → amber → critical red (`< 0.6 m`).
     - `M4.1` `CrashEvent` drives expanding circular **impact shockwave ripple** (`uHitPos`, `uHitTime`, `uNow`, `uHitColor`).
     - Optional **Z-Cutaway clipping uniforms** (`uClipZMin`, `uClipZMax`, `uClipEnabled`) baked in right now so **`M4.4` Hologram Overview** reuses the exact same shader with zero rework!
   - Style modes: **`xray`** (default Fresnel fill + crease edges), **`edges`** (crease-only crisp architecture), **`solid`** (higher-opacity architectural clay + crease edges).
   - Semantic explicit hitbox volumes (`building` amber, `obstacle` yellow, `nofly` pulsing striped crimson) rendered with matching crease outlines and corner styling.
3. **Minimal Floating HUD Legend & Filter Pills (`frontend/src/components/HitboxLegend.tsx`):**
   - Appears cleanly when `showHitboxes` is enabled inside Simulator mode.
   - Toggles: `[Walls] [Floor/Ceil] [Boxes]`, Style `[X-Ray | Edges | Solid]`, Scope `[Local | Full]`.
4. **`SimOverlay3D` & `ViewerPage` Wiring:**
   - Add depth-layered polygonal hitbox/wall group inside `SimOverlay3D` (after depth-only occluders, transparent fills with `depthWrite: false`, crease edges above fills).
   - Feed `M4.1` latest `CrashEvent` into `triggerHitRipple(pointEnu, severity)` and update `uDronePos` / `uNow` each frame.
   - Stop passing `debugBoxes` to legacy 2D `RouteOverlayCanvas.tsx` when polygonal hitboxes are active (keep `RouteOverlayCanvas` signature backward-compatible).

### Out of Scope (Deferred)
- Full-scene 3D Hologram orbit modal & draped floor-plan quad (`M4.4` — will reuse `voxelMesher.ts` & `hitboxShaders.ts` directly).
- Optional Surface Nets smooth mode (can be added as a follow-up toggle after core Greedy Mesher exit gates pass).
- Backend/Python/CUDA/native changes (zero conflict surface with `unified-engine`).

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Contract Summary |
| :--- | :--- | :--- | :--- |
| `VoxelMeshGroupBuffers`, `ChunkMeshData`, `GreedyMeshResult`, `buildGreedyVoxelMesh()` | `voxelMesher.ts` | `voxelMesher.worker.ts`, `SimOverlay3D`, **`M4.4` `HologramOverview3D`** | Outputs ENU-converted Three.js Y-up `Float32Array` positions/normals + `Uint32Array` indices per semantic group (`walls`, `floor`, `ceiling`) plus poly-reduction stats (`naiveTris`, `mergedTris`, `reductionPct`, `buildMs`) |
| `HitboxRenderStyle`, `HitboxScope`, `HitboxVisibility`, `createWallMaterial()`, `createCreaseEdgeMaterial()`, `createBoxMaterial()`, `updateHitboxUniforms()` | `hitboxShaders.ts` | `SimOverlay3D`, **`M4.4` `HologramOverview3D`** | Custom GLSL `ShaderMaterial` + `LineBasicMaterial` with Fresnel X-Ray, bubble fade, proximity heat, impact ripple, and `uClipZMin`/`uClipZMax` cutaway uniforms |
| `HitboxLegendProps` | `HitboxLegend.tsx` | `ViewerPage.tsx` | Minimal floating pills for `Walls`/`Floor/Ceil`/`Boxes`, `xray`/`edges`/`solid`, and `local`/`full` scope |
| `SimOverlay3D.setHitboxMesh()`, `updateHitboxState()`, `triggerHitRipple()` | `simOverlay3d.ts` | `ViewerPage.tsx` | Cleanly manages polygonal mesh lifecycle & `dispose()` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M4.3.P1 — Chunked 3D Greedy Mesher (`voxelMesher.ts`)

#### Sub-Phase M4.3.P1.1 — Implement Pure TS `buildGreedyVoxelMesh()`
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/voxelMesher.ts` — chunked `16×16×16` 3D Greedy Mesher reading `CollisionWorld`'s grid via `isVoxelSolid(i, j, k)`:
     - Cull hidden interior faces between adjacent solid voxels.
     - Merge adjacent coplanar exposed faces into maximal 2D rectangles per slice & direction (`+X, -X, +Y, -Y, +Z, -Z`).
     - Bucket merged quads into semantic groups: `walls` (`±X, ±Y`), `floor` (`+Z` ENU), `ceiling` (`-Z` ENU).
     - Convert vertices & normals directly to Three.js Y-up (`(x, y, z)_ENU → (x, z, -y)_Three`) with consistent outward CCW winding.
     - Compute exact stats: `naiveTris`, `mergedTris`, `reductionPct`, `chunkCount`, `buildMs`.
  2. `[NEW]` `frontend/src/viewer/voxelMesher.worker.ts` — thin Web Worker wrapper transferring `Float32Array`/`Uint32Array` buffers back off-main-thread cleanly.
  3. `[NEW]` `frontend/src/viewer/__tests__/voxelMesher.test.ts` — verify:
     - Single isolated voxel produces exact `12` tris (`2` walls? no, `8` wall tris, `2` floor tris, `2` ceiling tris).
     - Solid `10×1×10` flat wall reduces from `1,200` naive tris to **`12` tris (`99%` reduction)**.
     - Hollow `10×10×4` room achieves **`≥ 80%` triangle reduction** with exact outward unit normals and zero holes.
     - `30×30×12` synthetic room builds in **`< 100 ms`** (L3 perf budget).
     - Semantic separation (`walls`, `floor`, `ceiling`) accurately counts each group.
- **VRAM / Runtime Budget:** `0 MB` GPU VRAM; `< 100 ms` off-main-thread.
- **Depends On:** None.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/viewer/__tests__/voxelMesher.test.ts
  ```

---

### Phase M4.3.P2 — 3-Layer Architectural Hitbox Shaders (`hitboxShaders.ts`)

#### Sub-Phase M4.3.P2.1 — Implement Fresnel X-Ray, Crease Edge & Ripple Shaders
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/hitboxShaders.ts` —
     - Shared uniform struct (`uDronePos`, `uColor`, `uBaseAlpha`, `uFresnelPow`, `uFadeNear`, `uFadeFar`, `uUseBubbleFade`, `uHeatDist`, `uHitPos`, `uHitTime`, `uHitColor`, `uNow`, `uClipEnabled`, `uClipZMin`, `uClipZMax`, `uStripeMode`).
     - `createWallMaterial(kind, style)`: GLSL `ShaderMaterial` implementing Fresnel X-Ray transparency (`depthWrite: false`, `transparent: true`, `side: THREE.DoubleSide` for cutaway readability), local bubble fade, proximity heat ramp (`cyan → amber → red`), expanding circular shockwave ripple, and optional `uClipZMin`/`uClipZMax` clipping (ENU Z = Three.js `y`).
     - `createCreaseEdgeMaterial(colorHex)`: crisp crease outline material matching semantic category (`walls` cyan `#22d3ee`, `floor` slate `#64748b`, `ceiling` indigo `#6366f1`, `building` amber `#fb923c`, `obstacle` yellow `#facc15`, `nofly` crimson `#f43f5e`).
     - `updateHitboxUniforms(mat, patch)` helper safely updating shader uniforms without allocations.
  2. `[NEW]` `frontend/src/viewer/__tests__/hitboxShaders.test.ts` — verify all materials instantiate cleanly, default uniforms are finite (zero NaN), semantic colors match spec, and `updateHitboxUniforms()` mutates uniforms accurately.
- **VRAM / Runtime Budget:** `0 MB` extra server VRAM.
- **Depends On:** `M4.3.P1.1`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/viewer/__tests__/hitboxShaders.test.ts
  ```

---

### Phase M4.3.P3 — `SimOverlay3D` Integration & `HitboxLegend` UI

#### Sub-Phase M4.3.P3.1 — Mount Polygonic Walls & Explicit Boxes in `SimOverlay3D`
- **Agenda:**
  1. `[MODIFY]` [`frontend/src/viewer/simOverlay3d.ts`](../../../frontend/src/viewer/simOverlay3d.ts) —
     - Add `hitboxVisualGroup` (`renderOrder = 1`, depth-tested cleanly against scene occluders).
     - Add `setHitboxGeometry(meshResult, boxes)` building `BufferGeometry` + `THREE.EdgesGeometry(geo, 30°)` crease lines for `walls`, `floor`, `ceiling`, and semantic AABB/OBB boxes (disposing old geometries/materials cleanly!).
     - Add `updateHitboxState(visible, visibility, style, scope, dronePosEnu, nowS)` toggling group visibility, swapping shader style (`xray`/`edges`/`solid`), toggling bubble fade (`local` vs `full`), and updating `uDronePos`/`uNow`.
     - Add `triggerHitRipple(pointEnu, severity, nowS)` updating `uHitPos`/`uHitTime`/`uHitColor` across wall & box materials.
- **VRAM / Runtime Budget:** Minimal WebGL2 vertex buffers (typically `< 2 MB` client VRAM).
- **Depends On:** `M4.3.P1.1`, `M4.3.P2.1`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/viewer/__tests__/simOverlay3d.test.ts
  ```

#### Sub-Phase M4.3.P3.2 — Build `HitboxLegend.tsx` & Wire into `ViewerPage.tsx`
- **Agenda:**
  1. `[NEW]` `frontend/src/components/HitboxLegend.tsx` — compact floating bottom-center/top pill bar (only visible when `viewerMode === "simulator" && showHitboxes && !showMap3D`) with `[Walls] [Floor/Ceil] [Boxes]`, `[X-Ray | Edges | Solid]`, `[Local | Full]`, and semantic color dots + poly-reduction stats tooltip.
  2. `[NEW]` `frontend/src/components/__tests__/HitboxLegend.test.tsx` — test filter toggles, style switch, and scope switch callbacks.
  3. `[MODIFY]` [`frontend/src/pages/ViewerPage.tsx`](../../../frontend/src/pages/ViewerPage.tsx) —
     - Build greedy voxel mesh lazily (via worker/fallback) when `collisionWorld` loads and `showHitboxes` is turned on (caching result per scene).
     - Keep `HitboxVisibility` (`walls: true, floorCeil: false, boxes: true`), `HitboxRenderStyle` (`"xray"`), `HitboxScope` (`"local"`).
     - Update `SimOverlay3D` hitbox state on each rendered frame and trigger `triggerHitRipple` whenever `M4.1` `crashTick.openedEvents` or `upgradedEvents` fires.
     - Stop passing `debugBoxes` to legacy 2D `RouteOverlayCanvas` (eliminating spiderweb wireframes).
- **VRAM / Runtime Budget:** `0 MB` extra server VRAM.
- **Depends On:** `M4.3.P3.1`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build
  ```

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit** | `npm --prefix frontend test` (`voxelMesher`, `hitboxShaders`, `simOverlay3d`, `HitboxLegend` + all existing suites) | 100% pass |
| **L2 — Math / Geom** | `voxelMesher.test.ts` | Exact triangle count on unit cube (`12` tris), `99%` reduction on `10×1×10` wall, `≥ 80%` on hollow room, unit outward normals, ENU→Three.js Y-up axis mapping |
| **L3 — CUDA / VRAM & Frame Budget** | `voxelMesher.test.ts` perf assertion (`< 100 ms`) | `0 MB` extra server VRAM; `30×30×12` room meshes in `< 100 ms`; Web Worker keeps main thread smooth |
| **L4 — Real-Data Integration** | Launch Simulator on indoor scene → toggle **Show Hitboxes / Voxels** → verify clean Fresnel walls, zero coplanar diagonals, Floor/Ceil toggle, X-Ray/Edges/Solid switch, Local bubble fade vs Full scene, proximity red heat & impact ripple on wall bump | Visual clarity confirmed with zero console/WebGL shader errors |
| **L5 — Baseline Regression** | `npm --prefix frontend test` + `git diff --name-only main` | Zero regressions; zero edits outside `frontend/` (and `docs/archive/milestones/`) — `0` conflict surface with `unified-engine` |

---

## 5. Exit Gates (Pass/Fail)

- [x] `voxelMesher.ts` achieves **`≥ 80%`** triangle reduction vs. naive cubes on hollow room test and builds **`< 100 ms`**.
- [x] Semantic splitting (`walls`, `floor`, `ceiling`) allows instant independent toggling without re-meshing.
- [x] `hitboxShaders.ts` implements Fresnel X-Ray, crease-only `30°` edges, local bubble fade, proximity heat ramp, impact shockwave ripple, and `M4.4`-ready Z-cutaway uniforms.
- [x] `HitboxLegend.tsx` renders cleanly when hitboxes are enabled and toggles all filters/styles/scopes.
- [x] Legacy 2D canvas wire-cube spiderweb is replaced by depth-occluded WebGL2 polygonal walls in `SimOverlay3D`.
- [x] `npm --prefix frontend run typecheck`, `npm --prefix frontend test`, and `npm --prefix frontend run build` all pass with zero errors.
- [x] Zero files outside `frontend/` (and `docs/archive/milestones/`) modified; `docs/archive/milestones/M4_3_REPORT.md` closed with real outputs.

---

## 6. Risks & Re-Plan Triggers

- **If** `THREE.EdgesGeometry(geo, 30°)` creates slow build spikes on very large outdoor scenes → **Stop and re-plan** per-chunk edge generation or worker offloading.
- **If** WebGL shader compilation fails on any browser/driver (especially macOS Apple Silicon / ANGLE) → **Stop and re-plan** GLSL ES 1.00/3.00 precision qualifiers (`precision highp float;` / safe `pow(max(..., 0.0), ...)`).
- **If** transparent Fresnel wall faces cause sorting flicker with 3D racing gates or Avata drone → **Stop and re-plan** `renderOrder` separation and `depthWrite: false` ordering.
- **If** any verification command fails **twice** on the same issue → **Stop and escalate / re-plan** per `docs/archive/MILESTONE_PLAYBOOK.md`.
