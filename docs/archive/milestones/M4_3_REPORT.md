# M4.3 Completion Report — Polygonic Physical Hitboxes & Wall Mesh Engine

> **Status:** PASS WITH CAVEATS (live WebGL2 visual inspection inside Simulator deferred to user test)  
> **Date:** 2026-12-30  
> **Plan Ref:** [`docs/archive/milestones/M4_3_PLAN.md`](M4_3_PLAN.md)  
> **Branch:** `features` (post-`M4.2` `4737229`)  
> **GPU Tested:** `N/A` — 100% browser Three.js WebGL2 / Web Worker (`0 MB` extra server GPU VRAM)

---

## 1. Summary of Changes

### New Files
- [`frontend/src/viewer/voxelMesher.ts`](../../../frontend/src/viewer/voxelMesher.ts) — pure chunked `16×16×16` 3D Greedy Mesher reading `CollisionWorld`'s x-major bitset grid directly (1:1 physical fidelity with `resolveSphere()`), culling hidden interior faces, merging coplanar quads, emitting Three.js Y-up positions/normals/indices split into `walls`, `floor`, and `ceiling` semantic groups with poly-reduction stats.
- [`frontend/src/viewer/voxelMesher.worker.ts`](../../../frontend/src/viewer/voxelMesher.worker.ts) — Web Worker wrapper transferring typed arrays off the main thread cleanly (bundled by Vite as separate `3.14 kB` worker chunk).
- [`frontend/src/viewer/hitboxShaders.ts`](../../../frontend/src/viewer/hitboxShaders.ts) — 3-layer architectural GLSL `ShaderMaterial` & crease edge material implementing translucent Fresnel X-Ray fills, `uDronePos` local bubble fade, proximity heat ramp (`cyan → amber → red`), `M4.1` expanding impact shockwave ripple, pulsing crimson `nofly` stripes, and **`M4.4`-ready** `uClipEnabled`/`uClipZMin`/`uClipZMax` cutaway + laser contour + scanline uniforms.
- [`frontend/src/components/HitboxLegend.tsx`](../../../frontend/src/components/HitboxLegend.tsx) — compact floating filter pill bar (`[Walls] [Floor/Ceil] [Boxes]`, `[X-Ray | Edges | Solid]`, `[Local | Full]`, plus greedy poly-reduction stats).
- New tests: [`voxelMesher.test.ts`](../../../frontend/src/viewer/__tests__/voxelMesher.test.ts) (3 tests), [`hitboxShaders.test.ts`](../../../frontend/src/viewer/__tests__/hitboxShaders.test.ts) (2 tests), [`HitboxLegend.test.tsx`](../../../frontend/src/components/__tests__/HitboxLegend.test.tsx) (2 tests).

### Modified Files
- [`frontend/src/viewer/collisionWorld.ts`](../../../frontend/src/viewer/collisionWorld.ts) — added read-only `getRawGrid(): Uint8Array`.
- [`frontend/src/viewer/simOverlay3d.ts`](../../../frontend/src/viewer/simOverlay3d.ts) — added `hitboxVisualGroup` (`walls`, `floorCeil`, `boxes`), `setHitboxGeometry()` (`THREE.EdgesGeometry(geo, 30°)` crease-only lines + proper resource disposal), `updateHitboxState()`, and `triggerHitRipple()`.
- [`frontend/src/pages/ViewerPage.tsx`](../../../frontend/src/pages/ViewerPage.tsx) — lazy off-main-thread greedy meshing with synchronous fallback, `HitboxLegend` wiring, `triggerHitRipple()` fed from `M4.1` `CrashTracker` events, reset mesh cache on `jobId` change, and removed legacy `debugBoxes` prop from 2D `RouteOverlayCanvas`.

---

## 2. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
| :--- | :--- | :--- | :--- |
| **L1 — Unit** | `npm --prefix frontend test` | **PASS** | `34/34` test files, `118/118` tests passed (`9.34 s`) |
| **L2 — Math / Geom** | `voxelMesher.test.ts` & `hitboxShaders.test.ts` | **PASS** | Single voxel = exact `12` tris (`8` wall, `2` floor, `2` ceiling) with unit normals; `10×1×10` flat wall reduced `1,200 → 12` tris (**`99%`**); hollow `30×30×12` room **`≥ 80%`** reduction; all shader uniforms finite |
| **L3 — CUDA / VRAM & Frame Budget** | `voxelMesher.test.ts` (`30×30×12` room) | **PASS** | `0 MB` extra server VRAM; `voxelMesher.test.ts` (3 tests) completed in `75 ms` (`< 100 ms` build budget) |
| **L4 — Real-Data Integration** | `npm --prefix frontend run typecheck` & `npm --prefix frontend run build` | **PARTIAL (build PASS)** | `tsc --noEmit`: 0 errors; `vite build`: `2055` modules built in `4.71 s` (incl. `voxelMesher.worker-C5sFZAiP.js` `3.14 kB`). Live visual WebGL2 shader test ready for user walkthrough. |
| **L5 — Baseline Regression** | `git diff --name-only main` & full `vitest` suite | **PASS** | `0` regressions; `0` files modified outside `frontend/` (and `docs/archive/milestones/`) for `M4.3` — clean merge surface with `unified-engine`. |

---

## 3. Exit Gates Checklist

- [x] `voxelMesher.ts` achieves **`≥ 80%`** triangle reduction vs. naive cubes on hollow room test and builds **`< 100 ms`**.
- [x] Semantic splitting (`walls`, `floor`, `ceiling`) allows instant independent toggling without re-meshing.
- [x] `hitboxShaders.ts` implements Fresnel X-Ray, crease-only `30°` edges, local bubble fade, proximity heat ramp, impact shockwave ripple, and `M4.4`-ready Z-cutaway uniforms.
- [x] `HitboxLegend.tsx` renders cleanly when hitboxes are enabled and toggles all filters/styles/scopes.
- [x] Legacy 2D canvas wire-cube spiderweb is replaced by depth-occluded WebGL2 polygonal walls in `SimOverlay3D`.
- [x] `npm --prefix frontend run typecheck`, `npm --prefix frontend test`, and `npm --prefix frontend run build` all pass with zero errors.
- [x] Zero files outside `frontend/` (and `docs/archive/milestones/`) modified; `docs/archive/milestones/M4_3_REPORT.md` closed with real outputs.

---

## 4. Handoff Notes for M4.4 (3D Interactable Hologram Overview & Dollhouse Floor Plan)

- Directly reuse **`buildGreedyVoxelMeshFromGrid()`** (`voxelMesher.ts`), **`voxelMesher.worker.ts`**, **`createHitboxFillMaterial()` / `updateHitboxUniforms()`** (`hitboxShaders.ts` — already includes `uClipEnabled`, `uClipZMin`, `uClipZMax`, `uScanlineStrength`, and laser slice contour!), and **`sceneBounds.ts`** (`floorZ`, `ceilingZ`, `isIndoor`).
- **Next step:** Commit/push `M4.3` on `features`, then author `docs/archive/milestones/M4_4_PLAN.md`.
