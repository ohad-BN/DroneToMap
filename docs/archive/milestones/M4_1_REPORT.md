# M4.1 Completion Report — Crash & Object-Contact Counter

> **Status:** PASS WITH CAVEATS (live interactive GPU Simulator walkthrough deferred to user test)  
> **Date:** 2026-12-30  
> **Plan Ref:** [`docs/archive/milestones/M4_1_PLAN.md`](M4_1_PLAN.md)  
> **Branch:** `features` (base `de77266`)  
> **GPU Tested:** `N/A` — 100% browser TypeScript/React (`0 MB` extra VRAM)

---

## 1. Summary of Changes

### Modified Files
- [`frontend/src/viewer/flightPhysics.ts`](../../../frontend/src/viewer/flightPhysics.ts) — exported `ContactSource`, `SurfaceClass`, `ContactInfo`, `contactDedupKey`, and `mergeContactLists`; added optional `contacts?: ContactInfo[]` to `ContactResult`; added `lastContacts: ContactInfo[]` to `SimState` (initialized `[]`, cleared on `resetToHome()` / `resetToPose()`); accumulated deduplicated contacts across all `200 Hz` physics substeps inside `step()`. Placing `mergeContactLists` here keeps imports acyclic with `collisionWorld.ts`.
- [`frontend/src/viewer/collisionWorld.ts`](../../../frontend/src/viewer/collisionWorld.ts) — inside `resolveSphere()`, snapshotted pre-slide velocity `inVel` per substep, computed true normal closing speed `impactSpeedMps = max(0, -(inVel · normal))`, normalized outward unit normals with finite fallback, classified voxel surfaces (`nz > 0.7` → `"floor"`, `nz < -0.7` → `"ceiling"`, else `"wall"`), tagged explicit AABB/OBB hitbox hits (`source: "hitbox"`, `surfaceClass: "object"`, `targetId`, `targetLabel`, `targetKind`), and deduplicated contacts across substeps via `mergeContactLists()`.
- [`frontend/src/viewer/courseEngine.ts`](../../../frontend/src/viewer/courseEngine.ts) — added optional 5th parameter `penaltyDelta?: number` to `step()`; when supplied, increments `penalties` by `Math.max(0, Math.floor(penaltyDelta))` while preserving legacy rising-edge behavior when omitted.
- [`frontend/src/components/FlightHud.tsx`](../../../frontend/src/components/FlightHud.tsx) — added optional `crashSnapshot`, `ignoreGentleLanding`, `onToggleIgnoreGentleLanding`, and `onResetCrashes` props and rendered `<CrashBadge />` in the top-right stack above the course timer card.
- [`frontend/src/pages/ViewerPage.tsx`](../../../frontend/src/pages/ViewerPage.tsx) — added `crashTrackerRef`, `crashSnapshot`, `ignoreGentleLanding`, and tiered `hitFlash: "none" | "touch" | "crash"` with timeout cleanup; reset tracker on `jobId` change and `startRace()`; fed `nextSt.lastContacts` and `nowMs` into `recordContacts()`; passed `openedEvents.length` to `ce.step()`; triggered tiered rumble (`0.30/65 ms` touch, `0.85/160 ms` crash) and amber/rose ring flash; synced snapshot on event trigger and `80 ms` cadence.
- Updated tests: [`collisionWorld.test.ts`](../../../frontend/src/viewer/__tests__/collisionWorld.test.ts), [`flightPhysics.test.ts`](../../../frontend/src/viewer/__tests__/flightPhysics.test.ts), [`courseEngine.test.ts`](../../../frontend/src/viewer/__tests__/courseEngine.test.ts), [`FlightHud.test.tsx`](../../../frontend/src/components/__tests__/FlightHud.test.tsx).

### New Files
- [`frontend/src/viewer/crashTracker.ts`](../../../frontend/src/viewer/crashTracker.ts) — pure deterministic debounced episode state machine (`cooldownMs: 600`, `spatialBreakM: 0.5`, `normalBreakDeg: 45`, `minTouchSpeedMps: 0.05`, `hardCrashSpeedMps: 1.2`, `ignoreGentleFloorLanding: true`, `gentleLandingMaxSpeedMps: 0.6`, `maxHistory: 200`), continuous sliding `lastPointEnu`/`lastNormalEnu` tracking, peak impact preservation, in-place `"touch"` → `"crash"` upgrade, concurrent surface episodes, and ring-capped history.
- [`frontend/src/components/CrashBadge.tsx`](../../../frontend/src/components/CrashBadge.tsx) — compact HUD badge with neutral/amber/rose severity states and expandable popover (4-surface breakdown, last 10 events list, gentle-landing toggle, `Reset` button).
- New tests: [`crashTracker.test.ts`](../../../frontend/src/viewer/__tests__/crashTracker.test.ts) (7 tests), [`CrashBadge.test.tsx`](../../../frontend/src/components/__tests__/CrashBadge.test.tsx) (2 tests).

---

## 2. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
| :--- | :--- | :--- | :--- |
| **L1 — Unit** | `npm --prefix frontend test` | **PASS** | `28/28` test files, `98/98` tests passed (`8.65 s`) |
| **L2 — Math / Geom** | Included in `collisionWorld.test.ts` & `crashTracker.test.ts` | **PASS** | Unit normal norm `1.0 ± 1e-5`; pre-slide `impactSpeedMps` exact to `1e-4`; floor/ceiling/wall `±0.7` classification; rotated OBB normal metadata; `2 s` / `3 m` wall slide = `1` episode preserving peak point |
| **L3 — CUDA / VRAM & Frame Budget** | Perf checks in `flightPhysics.test.ts` (`< 35 ms`) & `crashTracker.test.ts` (`< 10 ms`) | **PASS** | `0 MB` GPU VRAM added; `flightPhysics.test.ts` (7 tests) completed in `90 ms` total; `crashTracker.test.ts` (7 tests) in `15 ms` total |
| **L4 — Real-Data Integration** | `npm --prefix frontend run typecheck` & `npm --prefix frontend run build` | **PARTIAL (build PASS)** | `tsc --noEmit`: 0 errors; `vite build`: `2049` modules built cleanly in `4.59 s` (`index` 488.94 kB, `three` 516.77 kB). Live interactive Simulator flight test on a reconstructed scene ready for user walkthrough. |
| **L5 — Baseline Regression** | `git diff --name-only main` & full `vitest` suite | **PASS** | `0` regressions in existing suites; `0` files modified outside `frontend/` (and `docs/archive/milestones/`), preserving `0` merge-conflict surface with `unified-engine`. |

---

## 3. Exit Gates Checklist

- [x] `CollisionWorld.resolveSphere()` emits accurate, deduplicated `ContactInfo[]` with finite unit normals and pre-slide `impactSpeedMps` for both voxel walls and AABB/OBB hitboxes.
- [x] Continuous 2-second wall slide counts as **1** contact episode (zero multi-count jitter).
- [x] Surface classification (`wall` / `floor` / `ceiling` / `object`) and severity split (`touch` vs. `crash` + toggleable gentle-landing filter) verified by deterministic tests.
- [x] `CourseEngine` uses debounced episodes via optional `penaltyDelta` without breaking its legacy 4-arg call signature.
- [x] `CrashBadge` renders cleanly in `FlightHud` with working 4-surface breakdown popover, recent events list, gentle-landing toggle, and `Reset` button.
- [x] `npm --prefix frontend run typecheck`, `npm --prefix frontend test`, and `npm --prefix frontend run build` all pass with zero errors.
- [x] Zero source files outside `frontend/` modified; report written with real executed outputs.

---

## 4. Deviations, Bugs Found & Known Limitations

- **Design placement tweak:** `mergeContactLists()` and `contactDedupKey()` were placed in `frontend/src/viewer/flightPhysics.ts` rather than `collisionWorld.ts` to avoid a circular dependency (`collisionWorld.ts` already imports `ContactResult` from `flightPhysics.ts`).
- **First test run fix:** `CrashBadge.test.tsx` initially asserted `screen.getByText("Ceiling")`, which matched both the 4-surface breakdown card and the event list row; updated to `getAllByText("Ceiling")` (`toHaveLength(2)`) plus `1.7m/s` check.
- **L4 caveat:** Live browser walkthrough against a running FastAPI + CUDA/Spirula scene was not automated in this session; test the Simulator visually (wall bump, scrape, gentle landing, hard crash, Reset).

---

## 5. Handoff Notes for M4.2 (Whole-Scene Informational Minimap)

- Consume `CrashSnapshot` (`crashSnapshot.events`) directly from `ViewerPage.tsx` — each `CrashEvent` exposes `id`, `severity` (`"touch" | "crash"`), `surfaceClass`, `pointEnu`, `normalEnu`, `peakImpactSpeedMps`, `durationMs`, and optional `targetLabel`.
- Keep `M4.2` self-contained inside `frontend/src/viewer/minimapModel.ts` and `frontend/src/components/SceneMinimap.tsx` with optional minimal additive `GET /api/viewer/{id}/floor-plan/meta` route if needed.
- **Next step:** Review/commit `M4.1` on `features`, then author `docs/archive/milestones/M4_2_PLAN.md` before coding `M4.2`.
