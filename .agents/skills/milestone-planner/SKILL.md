---
name: milestone-planner
description: Plan, decompose, execute, verify, and close any project milestone (M0-M9) in DroneToMap(360MoreBetter) using Phases, Sub-Phases, Execution Agenda, 5-Layer Tests, 8 GB VRAM budgets, and strict Exit Gates. Use whenever asked to plan, start, review, or close a milestone.
---

# Milestone Planner Skill

Use this skill whenever the user asks to **plan, execute, verify, or close** a milestone (`M0`–`M9`) in `DroneToMap(360MoreBetter)`.

## Mandatory Intake Before Planning
Read these files before creating any milestone plan or writing code:
1. `docs/archive/ROADMAP.md` — exact milestone scope, deliverables, exit gates, pitfalls.
2. `docs/archive/MILESTONE_PLAYBOOK.md` — hierarchy rules, 5-layer test standard, escalation rules, templates.
3. `docs/archive/PROJECT_BRIEF.md` — non-negotiable pivot rules, `RTX 4070 (8 GB VRAM)` limits, Windows non-ASCII path rule.
4. `docs/archive/milestones/M<N-1>_REPORT.md` (if `N > 0`) — previous milestone handoff contracts & caveats.
5. Subsystem skills required by `M<N>`:
   - `osv-ingestion-and-telemetry` (M1, M3, M7)
   - `temporal-360-gs-and-warping` (M2, M3, M4, M5)
   - `foveated-cuda-and-benchmarking` (M0, M4, M6, M8, M9)

## Planning Workflow
1. Check **Entry Criteria**: verify dependency milestones are closed with `PASS` in `M<X>_REPORT.md` (unless doing approved mock-backed Track B UI/API scaffolding).
2. Create **`docs/archive/milestones/M<N>_PLAN.md`** using **Template A** from `docs/archive/MILESTONE_PLAYBOOK.md`:
   - Decompose strictly into **Phases → Sub-Phases → Execution Agenda** (exact file paths, contracts, dependencies).
   - Define all **5 Test Layers** (L1 Unit, L2 Math/Geom, L3 CUDA/VRAM `< 7,200 MB`, L4 Real `.OSV` slice, L5 `drone360` `e6` regression).
   - Copy and tighten **Quantitative Exit Gates** and **Re-Plan Triggers**.
3. Get user approval on `M<N>_PLAN.md` before executing code changes when in planning mode or when scope changes.

## Execution & Closeout Workflow
1. Execute Sub-Phases in order, verifying each Sub-Phase's command before moving to the next.
2. Respect hard constraints:
   - No DJI Studio export, no 8 pinhole crops, no batch COLMAP mapper.
   - No foundation-model training from scratch; use `fp16` streaming & explicit VRAM unload.
   - Stay strictly under **`7,200 MB` peak VRAM** and log `torch.cuda.max_memory_allocated()`.
   - Use PowerShell 5.1 syntax on Windows and route native tool caches to `D2M_CACHE_DIR` (ASCII path).
3. **Stop & escalate** immediately if the same verification fails twice, VRAM exceeds `7,200 MB`, or quality regresses toward `e10`/`e14` failure modes.
4. Run all L1–L5 tests and write **`docs/archive/milestones/M<N>_REPORT.md`** using **Template B** with real measured outputs and handoff notes for `M<N+1>`.
