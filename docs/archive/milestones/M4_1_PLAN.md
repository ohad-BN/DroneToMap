# M4.1 Plan — Crash & Object-Contact Counter

> **Status:** Completed  
> **Branch:** `features` (base `de77266`)  
> **Depends On:** `V3` (`M3.3` `CollisionWorld`, `M3.4` `CourseEngine`/`FlightHud`, `M3.7` `FlightPhysicsEngine`) & [`V4_FEATURES_ROADMAP.md`](V4_FEATURES_ROADMAP.md)  
> **Skills Loaded:** [`.agents/skills/milestone-planner/SKILL.md`](../../../.agents/skills/milestone-planner/SKILL.md)  
> **Target VRAM Ceiling:** `0 MB` additional GPU VRAM (100% browser TypeScript/React; hard project cap: `7,200 MB`)  
> **Cross-Engine / Cross-OS Scope:** Engine-agnostic (`unified-engine` Spirula + native/Python); zero Python/CUDA/native file changes; Windows/macOS/Linux browser-identical.

---

## 1. Objective & Scope

### In Scope
1. **Rich contact telemetry in `CollisionWorld.resolveSphere()`:** emit deduplicated `ContactInfo[]` carrying ENU contact point, unit outward surface normal, pre-slide normal impact speed `max(0, -v_in · n)`, penetration depth, contact source (`"voxel" | "hitbox"`), semantic surface class (`"wall" | "floor" | "ceiling" | "object"`), and explicit hitbox metadata (`targetId`, `targetLabel`, `targetKind`).
2. **Multi-substep contact propagation in `FlightPhysicsEngine`:** accumulate and deduplicate `lastContacts: ContactInfo[]` across all `200 Hz` rigid-body substeps on `SimState` while preserving existing `lastHit: boolean` semantics.
3. **Pure, deterministic `CrashTracker` episode state machine:** prevent wall-scraping jitter from double-counting, support concurrent multi-surface episodes (e.g., wall + floor corner), classify **Touch/Graze** (`0.05–1.2 m/s`) vs. **Hard Crash** (`> 1.2 m/s`) with in-place episode severity upgrades, filter gentle floor landings (`floor` & `< 0.6 m/s`, toggleable), and expose a bounded `CrashEvent[]` history for downstream `M4.2` Minimap, `M4.3` Hitboxes ripple, and `M4.4` 3D Hologram.
4. **Debounced penalty hook in `CourseEngine`:** accept an optional `penaltyDelta?: number` parameter so race penalties stop double-counting scrapes while keeping legacy 4-arg callers 100% intact.
5. **`CrashBadge` HUD widget & `ViewerPage` wiring:** add a compact, interactive pill + expandable breakdown/log popover inside `FlightHud`, and wire tiered amber/rose ring flashes and gamepad rumble into the Simulator loop.

### Out of Scope (Deferred to Later Milestones)
- Minimap `×` crash pins (`M4.2`).
- 3D polygonal wall impact shockwave ripple shader (`M4.3`).
- 3D hologram crash impact markers (`M4.4`).
- Persistent backend/disk storage of crash logs.
- Crash counter UI in `Playback` / `Free Fly` modes (`FlightHud` is Simulator-only).
- Destructive drone physics, damage models, or automatic respawn delays.

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Contract Summary |
| :--- | :--- | :--- | :--- |
| `ContactSource`, `SurfaceClass`, `ContactInfo` | `flightPhysics.ts` / `collisionWorld.ts` | `FlightPhysicsEngine`, `CrashTracker` | `pointEnu: Vec3`, `normalEnu: Vec3`, `impactSpeedMps: number`, `penetrationM: number`, `source: "voxel" \| "hitbox"`, `surfaceClass: "wall" \| "floor" \| "ceiling" \| "object"`, `targetId?: string`, `targetLabel?: string`, `targetKind?: HitboxItem["kind"]` |
| `ContactResult` | `collisionWorld.ts` | `FlightPhysicsEngine` | `{ pos: Vec3; vel: Vec3; hit: boolean; contacts?: ContactInfo[] }` (`contacts` optional for backward compatibility with custom/mock resolvers) |
| `SimState.lastContacts` | `FlightPhysicsEngine` | `ViewerPage` → `CrashTracker` | `ContactInfo[]`, initialized `[]` in `createSimState()`, cleared on `resetToHome()` and `resetToPose()` |
| `CrashSeverity`, `CrashEvent`, `CrashTrackerConfig`, `CrashSnapshot`, `CrashTickResult`, `CrashTracker` | `crashTracker.ts` | `ViewerPage`, `CrashBadge`, `M4.2` Minimap, `M4.3` Hitboxes, `M4.4` Hologram | Pure deterministic class accepting explicit `nowMs` (no internal `Date.now()` / `performance.now()`) |
| `CourseEngine.step(..., penaltyDelta?)` | `courseEngine.ts` | `ViewerPage` | When `penaltyDelta !== undefined`, adds `Math.max(0, Math.floor(penaltyDelta))` while `started && !completed`; when omitted, preserves legacy rising-edge `hit && !wasHit` |
| `CrashBadgeProps` & additive `FlightHudProps` | `CrashBadge.tsx`, `FlightHud.tsx` | `ViewerPage` | Optional props `crashSnapshot`, `ignoreGentleLanding`, `onToggleIgnoreGentleLanding`, `onResetCrashes` on `FlightHudProps` |

### `CrashTracker` Default Configuration

| Field | Default | Meaning |
| :--- | ---: | :--- |
| `cooldownMs` | `600` | Max gap between contacts to stay inside the same episode |
| `spatialBreakM` | `0.5` | Max jump from previous contact point (`ep.lastPointEnu`) before opening a new episode |
| `normalBreakDeg` | `45` | Max normal rotation (`dot < cos(45°)`) from `ep.lastNormalEnu` before opening a new episode |
| `minTouchSpeedMps` | `0.05` | Noise floor below which micro-contacts are ignored |
| `hardCrashSpeedMps` | `1.2` | Threshold separating `"touch"` (`0.05–1.2 m/s`) from `"crash"` (`> 1.2 m/s`) |
| `ignoreGentleFloorLanding` | `true` | Exclude soft floor touch-downs from counting by default |
| `gentleLandingMaxSpeedMps` | `0.6` | Max speed for a `"floor"` contact to qualify as a gentle landing |
| `maxHistory` | `200` | Ring-buffer cap on stored `CrashEvent[]` (total counters remain exact) |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M4.1.P1 — Rich Collision Contacts & Physics Propagation

#### Sub-Phase M4.1.P1.1 — Rich `ContactInfo` in `CollisionWorld.resolveSphere()`
- **Agenda:**
  1. `[MODIFY]` [`frontend/src/viewer/flightPhysics.ts`](../../../frontend/src/viewer/flightPhysics.ts) — export `ContactSource`, `SurfaceClass`, and `ContactInfo` types; add optional `contacts?: ContactInfo[]` to `ContactResult`.
  2. `[MODIFY]` [`frontend/src/viewer/collisionWorld.ts`](../../../frontend/src/viewer/collisionWorld.ts) — inside `resolveSphere()`:
     - Snapshot `inVel` at the start of each substep **before** velocity slide projection so simultaneous multi-voxel or voxel+box hits compute the true normal closing speed `impactSpeedMps = Math.max(0, -(inVel · normal))` (never artificially zeroed by an earlier contact in the same substep).
     - Compute unit outward normal `normalEnu` (guaranteed finite and unit length; fallback `[0, 0, 1]` on degenerate zero vectors).
     - Classify voxel surface from `nz`: `nz > 0.7` → `"floor"`, `nz < -0.7` → `"ceiling"`, else `"wall"`.
     - Classify explicit `HitboxItem` contacts as `source: "hitbox"`, `surfaceClass: "object"`, with `targetId: box.id`, `targetLabel: box.label`, `targetKind: box.kind`, and `pointEnu: res.closest`.
     - Deduplicate contacts across substeps keyed by `(source, surfaceClass, targetId ?? "")`, keeping the strongest contact (highest `impactSpeedMps`, tie-broken by highest `penetrationM`).
     - Export reusable helper `mergeContactLists(base, incoming): ContactInfo[]` (shared with `FlightPhysicsEngine`).
  3. `[MODIFY]` [`frontend/src/viewer/__tests__/collisionWorld.test.ts`](../../../frontend/src/viewer/__tests__/collisionWorld.test.ts) — add unit & math tests covering unit-normal norm, exact pre-slide `impactSpeedMps`, floor/ceiling/wall classification around `|nz| = 0.7`, AABB & rotated OBB `targetId`/`targetLabel`/`targetKind`, and multi-voxel corner deduplication.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 0.1 ms` overhead per `resolveSphere()` call.
- **Depends On:** None.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/viewer/__tests__/collisionWorld.test.ts
  ```

#### Sub-Phase M4.1.P1.2 — Multi-Substep Contact Accumulation in `FlightPhysicsEngine`
- **Agenda:**
  1. `[MODIFY]` [`frontend/src/viewer/flightPhysics.ts`](../../../frontend/src/viewer/flightPhysics.ts) —
     - Add `lastContacts: ContactInfo[]` to `SimState` (initialized to `[]` in `createSimState()`, cleared in `resetToHome()` and `resetToPose()`).
     - Inside `step()`, accumulate contacts across every `200 Hz` substep using `mergeContactLists()` and store the merged result on `this.state.lastContacts` alongside `this.state.lastHit`.
     - Handle custom/mock resolvers that omit `contacts` gracefully (`res.contacts ?? []`).
  2. `[MODIFY]` [`frontend/src/viewer/__tests__/flightPhysics.test.ts`](../../../frontend/src/viewer/__tests__/flightPhysics.test.ts) — verify `lastContacts` retains the peak contact from an early substep, clears to `[]` on clean flight and on reset, and stays within the existing `< 35 ms` 300-tick budget.
- **VRAM / Runtime Budget:** `0 MB` VRAM; 300 ticks `< 35 ms`.
- **Depends On:** `M4.1.P1.1`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/viewer/__tests__/flightPhysics.test.ts
  ```

---

### Phase M4.1.P2 — Debounced `CrashTracker` Episode State Machine

#### Sub-Phase M4.1.P2.1 — Implement `CrashTracker`
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/crashTracker.ts` — pure deterministic episode state machine accepting explicit `nowMs`:
     - Types: `CrashSeverity = "touch" | "crash"`, `CrashEvent`, `CrashTrackerConfig`, `CrashCountsBySurface`, `CrashSnapshot`, `CrashTickResult`.
     - Matches incoming contacts against active episodes by key `(source, surfaceClass, targetId ?? "")`.
     - Episode continuity rule (all must hold to continue):
       1. `nowMs - ep.lastMs <= config.cooldownMs` (`600 ms`).
       2. `‖c.pointEnu - ep.lastPointEnu‖ <= config.spatialBreakM` (`0.5 m`).
       3. `dot(c.normalEnu, ep.lastNormalEnu) >= cos(normalBreakDeg)` (`45°`).
     - **Sliding invariant:** update `ep.lastPointEnu`, `ep.lastNormalEnu`, and `ep.lastMs` on every matched contact so a smooth `2–3 m` continuous wall scrape remains **1** episode, while preserving `ep.pointEnu` and `ep.normalEnu` at the **peak impact** instant.
     - **Severity & gentle-landing rules:**
       - Ignore contacts with `impactSpeedMps < minTouchSpeedMps` (`0.05 m/s`).
       - Ignore `"floor"` contacts when `ignoreGentleFloorLanding === true` and `impactSpeedMps < gentleLandingMaxSpeedMps` (`0.6 m/s`).
       - Upgrade open `"touch"` episodes in place to `"crash"` if a later contact in the same episode exceeds `hardCrashSpeedMps` (`1.2 m/s`); decrement `touchCount`, increment `crashCount`, keep `totalCount` unchanged, and return it in `upgradedEvents`.
     - Cap stored `events` history at `maxHistory` (`200`) while keeping cumulative counters exact.
     - Methods: `recordContacts(contacts, nowMs): CrashTickResult`, `getSnapshot(): CrashSnapshot`, `updateConfig(patch): void`, `reset(): void`.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 0.01 ms` per tick.
- **Depends On:** `M4.1.P1.1`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend run typecheck
  ```

#### Sub-Phase M4.1.P2.2 — Comprehensive Unit, Invariant & Performance Tests
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/__tests__/crashTracker.test.ts` — cover:
     - Single wall bump → `1` event.
     - 2-second continuous wall slide (120 frames, `3 m` travel) → **`1`** episode with accurate `durationMs` and `peakImpactSpeedMps` (peak point preserved).
     - Re-hit after `650 ms` cooldown → `2` events.
     - Spatial jump `> 0.5 m` without continuous contact → `2` events.
     - Sharp corner normal jump `> 45°` → `2` events.
     - Concurrent wall + floor corner or distinct `targetId` boxes → `2` separate episodes.
     - Severity split (`0.4 m/s` → `"touch"`, `2.0 m/s` → `"crash"`).
     - In-place severity upgrade (`0.4 m/s` then `1.8 m/s` within cooldown → `totalCount = 1`, `crashCount = 1`, `touchCount = 0`).
     - Gentle floor landing (`floor`, `0.3 m/s`) ignored when enabled, counted when `ignoreGentleFloorLanding: false`; hard floor slam (`1.5 m/s`) always counted as `"crash"`.
     - Micro-noise `< 0.05 m/s` ignored; `reset()` zeroes all counters & active episodes; `maxHistory` caps array length while keeping `totalCount` accurate.
     - CPU budget check: `1,000` ticks with contacts complete in `< 10 ms`.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `1,000` ticks `< 10 ms`.
- **Depends On:** `M4.1.P2.1`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/viewer/__tests__/crashTracker.test.ts
  ```

---

### Phase M4.1.P3 — `CourseEngine` & HUD UI (`CrashBadge` + `FlightHud`)

#### Sub-Phase M4.1.P3.1 — Debounced Penalty Hook in `CourseEngine`
- **Agenda:**
  1. `[MODIFY]` [`frontend/src/viewer/courseEngine.ts`](../../../frontend/src/viewer/courseEngine.ts) — add optional 5th parameter `penaltyDelta?: number` to `step(prevPos, nextPos, hit, dtS, penaltyDelta?)`:
     - When `penaltyDelta !== undefined`: while `started && !completed`, increment `this.penalties += Math.max(0, Math.floor(penaltyDelta))`.
     - When `penaltyDelta === undefined`: preserve existing rising-edge `hit && !wasHit` behavior verbatim.
  2. `[MODIFY]` [`frontend/src/viewer/__tests__/courseEngine.test.ts`](../../../frontend/src/viewer/__tests__/courseEngine.test.ts) — keep existing legacy test intact and add a test verifying `penaltyDelta` mode (multi-frame scrape with `penaltyDelta = 0` adds no extra penalties; `penaltyDelta = 1` increments once).
- **VRAM / Runtime Budget:** `0 MB` VRAM.
- **Depends On:** `M4.1.P2.1`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/viewer/__tests__/courseEngine.test.ts
  ```

#### Sub-Phase M4.1.P3.2 — `CrashBadge` Component & `FlightHud` Integration
- **Agenda:**
  1. `[NEW]` `frontend/src/components/CrashBadge.tsx` — compact `pointer-events-auto` HUD badge matching existing dark-concrete `#15171c` / Tailwind `zinc-950` glass styling:
     - Shows total contact count, plus crash/touch split when `> 0`.
     - Color states: neutral muted (`0`), amber (touches only), rose (one or more hard crashes).
     - Click toggles expandable popover containing:
       - 4-surface breakdown (`Walls`, `Objects`, `Ceiling`, `Floor`).
       - Last 10 events list (severity dot, surface/object label, `m/s` impact speed, scrape duration when `> 0`).
       - `"Ignore gentle landings"` checkbox wired to `onToggleIgnoreGentleLanding`.
       - `"Reset"` button wired to `onResetCrashes`.
  2. `[MODIFY]` [`frontend/src/components/FlightHud.tsx`](../../../frontend/src/components/FlightHud.tsx) — add optional props `crashSnapshot?`, `ignoreGentleLanding?`, `onToggleIgnoreGentleLanding?`, `onResetCrashes?`; render `<CrashBadge />` in the top-right stack directly above the course timer card without shifting or overlapping existing widgets.
  3. `[NEW]` `frontend/src/components/__tests__/CrashBadge.test.tsx` & `[MODIFY]` [`frontend/src/components/__tests__/FlightHud.test.tsx`](../../../frontend/src/components/__tests__/FlightHud.test.tsx) — verify zero state, mixed touch/crash counts, popover open/close, surface breakdown values, gentle-landing toggle callback, Reset callback, and backward compatibility when `crashSnapshot` is omitted.
- **VRAM / Runtime Budget:** `0 MB` VRAM.
- **Depends On:** `M4.1.P2.1`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/components/__tests__/CrashBadge.test.tsx src/components/__tests__/FlightHud.test.tsx
  ```

---

### Phase M4.1.P4 — `ViewerPage` Simulator Loop Wiring & Full Verification

#### Sub-Phase M4.1.P4.1 — Wire `CrashTracker` into `ViewerPage.tsx`
- **Agenda:**
  1. `[MODIFY]` [`frontend/src/pages/ViewerPage.tsx`](../../../frontend/src/pages/ViewerPage.tsx) —
     - Add `crashTrackerRef`, `crashSnapshot` state, `ignoreGentleLanding` state (default `true`), and replace boolean `hitFlash` with tiered `hitFlash: "none" | "touch" | "crash"` (clearing via timer ref safely without overlapping stale timeouts).
     - Keep `crashTrackerRef` reset on `jobId` change and inside `startRace()`; expose `handleResetCrashes` and `handleToggleIgnoreGentleLanding` callbacks to `FlightHud`.
     - Inside the Simulator rAF loop, call `crashTrackerRef.current.recordContacts(nextSt.lastContacts, nowMs)`.
     - Pass `tick.openedEvents.length` as the 5th argument `penaltyDelta` into `ce.step(prevPos, nextSt.pos, nextSt.lastHit, dtS, tick.openedEvents.length)`.
     - Trigger tiered haptics & screen ring flash from `openedEvents` and `upgradedEvents`:
       - Any `"crash"` → `rumble(0.85, 160)` + rose inset ring (`200 ms`).
       - Else any `"touch"` → `rumble(0.30, 65)` + amber inset ring (`120 ms`).
       - Ignored gentle floor landing → no flash, no rumble.
     - Sync `crashSnapshot` on event open/upgrade or during the existing `80 ms` UI sync cadence (avoiding unnecessary per-frame React renders).
     - Do **not** alter `viewerWs.ts`, API routes, or any backend/native files.
- **VRAM / Runtime Budget:** `0 MB` VRAM.
- **Depends On:** `M4.1.P1.2`, `M4.1.P2.2`, `M4.1.P3.1`, `M4.1.P3.2`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build
  ```

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit** | `npm --prefix frontend test` (`collisionWorld`, `flightPhysics`, `crashTracker`, `courseEngine`, `CrashBadge`, `FlightHud`) | 100% pass, deterministic, CPU-only in seconds |
| **L2 — Math / Geom** | Embedded in `collisionWorld.test.ts` & `crashTracker.test.ts` | Unit normal `|‖n‖ - 1| < 1e-5`; pre-slide `impactSpeedMps` error `< 1e-4`; exact classification at `|nz| > 0.7` vs `<= 0.7`; rotated OBB normal accuracy; continuous `2 s` / `3 m` wall slide = `1` episode; zero `NaN`/`Infinity` |
| **L3 — CUDA / VRAM & Frame Budget** | `N/A` for CUDA (`0 MB` GPU VRAM added — pure browser TS). Perf assertions inside `flightPhysics.test.ts` & `crashTracker.test.ts` | `300` physics ticks `< 35 ms`; `1,000` `CrashTracker` ticks `< 10 ms` |
| **L4 — Real-Data Integration** | Launch app on a scene with `collision_grid.bin` (+ optional `hitboxes.json`) → enter **Simulator** → run checks: (a) wall bump increments `Walls` by `1` + flash; (b) `2 s` wall scrape counts as `1`; (c) gentle floor descent stays `0`; (d) hard crash triggers rose flash + increments `Crashes`; (e) `Reset` clears to `0`; (f) `npm --prefix frontend run build` clean | All checks pass with zero console errors |
| **L5 — Baseline Regression** | `npm --prefix frontend test` + `git diff --name-only main` | Zero regressions in existing Vitest suites; zero files modified outside `frontend/` (and `docs/archive/milestones/`), keeping `0` merge-conflict surface with `unified-engine`. Python `pytest` is `N/A` (no Python files modified). |

---

## 5. Exit Gates (Pass/Fail)

- [x] `CollisionWorld.resolveSphere()` emits accurate, deduplicated `ContactInfo[]` with finite unit normals and pre-slide `impactSpeedMps` for both voxel walls and AABB/OBB hitboxes.
- [x] Continuous 2-second wall slide counts as **1** contact episode (zero multi-count jitter).
- [x] Surface classification (`wall` / `floor` / `ceiling` / `object`) and severity split (`touch` vs. `crash` + toggleable gentle-landing filter) verified by deterministic unit tests.
- [x] `CourseEngine` consumes debounced episodes via optional `penaltyDelta` without breaking its legacy 4-arg call signature.
- [x] `CrashBadge` renders cleanly in `FlightHud` with working 4-surface breakdown popover, recent events list, gentle-landing toggle, and `Reset` button.
- [x] `npm --prefix frontend run typecheck`, `npm --prefix frontend test`, and `npm --prefix frontend run build` all pass with zero errors.
- [x] Zero source files outside `frontend/` modified; `docs/archive/milestones/M4_1_REPORT.md` records real executed test outputs before closeout.

---

## 6. Risks & Re-Plan Triggers

- **If** `CollisionWorld` voxel corner resolution causes rapid normal flipping (`> 45°`) along flat diagonal walls during L4 testing → **Stop and re-plan** episode normal smoothing / corner hysteresis before tuning thresholds blindly.
- **If** `ViewerPage.tsx` Simulator rAF loop triggers excessive React re-renders or drops interactive frame smoothness → **Stop and re-plan** UI state throttling (keep `CrashTracker` sync strictly inside the `80 ms` cadence).
- **If** any verification command (`typecheck`, `test`, `build`) fails **twice** on the same issue → **Stop and escalate / re-plan** per `docs/archive/MILESTONE_PLAYBOOK.md`.
- **If** completing `M4.1` appears to require editing backend Python (`src/`), `native/`, or `scene_bundle.json` contracts → **Stop and re-plan** to preserve zero-conflict isolation from `unified-engine`.
