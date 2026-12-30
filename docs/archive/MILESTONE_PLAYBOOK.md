# Agent Milestone Playbook — `DroneToMap(360MoreBetter)`

> **Purpose:** Authoritative operating manual for AI agents tasked with **planning, executing, testing, and closing** any milestone (`M0`–`M9`) from `docs/archive/ROADMAP.md`.  
> **Non-Negotiable Rule:** No agent writes milestone implementation code until `docs/archive/milestones/M<N>_PLAN.md` exists and defines Phases, Sub-Phases, Agenda, 5-Layer Tests, VRAM Budget, and Exit Gates. No agent closes a milestone until `docs/archive/milestones/M<N>_REPORT.md` records verified test evidence.

---

## 1. Pre-Planning Intake Checklist

Before planning Milestone `M<N>`, the agent **MUST** read:
1. `docs/archive/PROJECT_BRIEF.md` — hardware limits (`RTX 4070 Laptop GPU, 8 GB VRAM`), non-negotiable pivot rules, workspace layout.
2. `docs/archive/ROADMAP.md` — exact section for `M<N>` (goal, dependencies, deliverables, exit gates, pitfalls).
3. `docs/archive/BASELINE_DIAGNOSIS.md` — relevant legacy `drone360` numbers and `.OSV` telemetry hazards.
4. `docs/archive/milestones/M<N-1>_REPORT.md` (for `N > 0`) — actual artifacts, interfaces, known issues, and exact handoff notes from the previous milestone.
5. **All required skills listed under `M<N>`** in `.agents/skills/*/SKILL.md`.

### Entry Criteria Check
Confirm **before starting**:
* All upstream dependency milestones have a closed `M<X>_REPORT.md` with **PASS** status on all Exit Gates (or mock contracts explicitly approved for parallel Track B work in M7/M8).
* `D2M_CACHE_DIR` / ASCII temp path is configured if native CUDA/FFmpeg tools are used.
* Sufficient free disk space is available (especially before extracting `.OSV` keyframes).

---

## 2. Mandatory Decomposition Hierarchy

Every milestone plan (`docs/archive/milestones/M<N>_PLAN.md`) **must** decompose work into four explicit levels:

```text
Milestone (M<N>)
 └── Phase (M<N>.P1, M<N>.P2, ...)           — logical architectural block
      └── Sub-Phase (M<N>.P1.1, M<N>.P1.2)  — atomic, independently testable unit
           └── Execution Agenda item        — exact file path, interface, command, budget
```

### Decomposition Quality Rules
* Each **Sub-Phase** must touch a small, cohesive set of files and have a **single clear verification command**.
* Every **Execution Agenda** item must specify:
  * Exact target file(s) (`[NEW]` / `[MODIFY]` / `[DELETE]`)
  * Function / class / CLI / API contract (inputs, outputs, error cases)
  * Estimated VRAM ceiling & runtime expectation
  * Dependency ordering (what must pass before this item runs)
* **Never bundle unrelated layers** (e.g., do not mix CUDA kernel changes with React UI polish in the same Sub-Phase).

---

## 3. The 5-Layer Testing & Verification Standard

Every milestone plan and report must explicitly address all 5 layers (mark `N/A` with a 1-line justification only when genuinely inapplicable):

| Layer | Purpose | Example Command / Check | Pass Requirement |
|---|---|---|---|
| **L1 — Unit Tests** | Pure logic, parsers, schemas, CLI arg parsing, state machines | `pytest tests/unit/test_<mod>.py` | 100% pass, deterministic, runs on CPU in seconds |
| **L2 — Mathematical & Geometric Invariants** | Quaternion norms, ENU right-handedness (`det=+1`), round-trip projection, `(0,0)→(1,0)` parallax error, no NaN/Inf | `pytest tests/math/test_<mod>.py` | Error strictly below stated numeric tolerance |
| **L3 — CUDA & 8 GB VRAM Smoke Test** | Verify GPU execution, zero memory leaks, stage unload, Windows path safety | Log `torch.cuda.max_memory_allocated() / 1e6` MB | Peak **`< 7,200 MB`**, zero CUDA errors |
| **L4 — Real-Data Integration Test** | End-to-end run on deterministic **15–30 s slice** of a real `.OSV` file in `../data/` | CLI / pytest integration command | Completes cleanly, outputs match schema contract |
| **L5 — Baseline A/B Regression** | Quantitative comparison vs legacy `drone360` `e6` (and previous milestone!) | `python -m d2m.bench.compare <run>/benchmark.json` | No silent regression; deltas logged honestly |

---

## 4. Strict Exit Gates & Failure Escalation Rules

### Definition of Done (Milestone Closeout)
A milestone is **NOT** done until ALL of the following are true:
1. Every Sub-Phase in `M<N>_PLAN.md` is implemented cleanly.
2. All applicable **L1–L5** tests were actually executed and passed (with pasted command summaries/metrics — never claimed without running!).
3. Every **Quantitative Exit Gate** from `docs/archive/ROADMAP.md` is met (or a deviation is explicitly approved by the user and documented).
4. `benchmark.json` (when applicable) is saved and compared against `drone360` `e6`.
5. `docs/archive/milestones/M<N>_REPORT.md` is written with exact artifact paths, measured numbers, known limitations, and handoff instructions for `M<N+1>`.

### Escalation / Re-Plan Rules (STOP — Do Not Hack Around Failures!)
An agent **MUST stop and escalate to planning / the user** when:
* **Two attempts** to pass the same verification step fail.
* Peak VRAM exceeds **`7,200 MB`** or OOMs on the RTX 4070 and simple batch/fp16 adjustments fail.
* A pose/quality metric regresses significantly toward legacy failure modes (e.g., pose rotation error `> 0.3°` like `e14`, indoor height drift left uncorrected like `e10`, or PSNR drops `> 1.0 dB` vs `e6` on comparable slices).
* An upstream `.OSV` file differs structurally from the documented `dvtm_AVATA360` schema in `docs/archive/BASELINE_DIAGNOSIS.md`.
* Completing the milestone requires changing an architectural rule in `docs/archive/PROJECT_BRIEF.md` (e.g., falling back to COLMAP or DJI Studio).

---

## 5. Standard Templates

### Template A — `docs/archive/milestones/M<N>_PLAN.md`

```markdown
# M<N> Plan — <Milestone Title>

> **Status:** Draft | Approved | In Progress | Completed  
> **Depends On:** M<X> (`M<X>_REPORT.md` status: PASS)  
> **Skills Loaded:** <list skills read>  
> **Target VRAM Ceiling:** `<X> MB` (hard project cap: `7,200 MB`)

## 1. Objective & Scope
- **In Scope:** ...
- **Out of Scope (deferred to later milestones):** ...

## 2. Interface Contracts & Artifacts
| Artifact / Interface | Producer | Consumer | Path / Schema |
|---|---|---|---|
| ... | ... | ... | ... |

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M<N>.P1 — <Phase Name>
#### Sub-Phase M<N>.P1.1 — <Atomic Unit Name>
- **Agenda:**
  1. `[NEW|MODIFY]` `path/to/file.py` — exact responsibility & function signatures.
  2. ...
- **VRAM / Runtime Budget:** ...
- **Verification Command:** ...

*(Repeat for all Phases and Sub-Phases.)*

## 4. 5-Layer Test Plan
| Layer | Test File / Command | Expected Result |
|---|---|---|
| L1 Unit | ... | ... |
| L2 Math/Geom | ... | ... |
| L3 CUDA/VRAM | ... | `< 7,200 MB` |
| L4 Real `.OSV` Integration | ... | ... |
| L5 Baseline Regression (`e6`) | ... | ... |

## 5. Exit Gates (Pass/Fail)
- [ ] ...

## 6. Risks & Re-Plan Triggers
- **If** `<condition>` → **Stop and re-plan** because `<reason>`.
```

---

### Template B — `docs/archive/milestones/M<N>_REPORT.md`

```markdown
# M<N> Completion Report — <Milestone Title>

> **Status:** PASS | PASS WITH CAVEATS | BLOCKED  
> **Date:** YYYY-MM-DD  
> **Plan Ref:** `docs/archive/milestones/M<N>_PLAN.md`  
> **GPU Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB)`

## 1. Summary of Changes
- List of created/modified files and key architectural choices made.

## 2. 5-Layer Verification Evidence
| Layer | Command Run | Result | Key Measurement |
|---|---|---|---|
| L1 Unit | ... | PASS/FAIL | ... |
| L2 Math/Geom | ... | PASS/FAIL | ... |
| L3 CUDA/VRAM | ... | PASS/FAIL | Peak `X MB` |
| L4 Real `.OSV` Integration | ... | PASS/FAIL | ... |
| L5 Baseline Regression (`e6`) | ... | PASS/FAIL | ... |

## 3. Exit Gates Checklist
- [x] / [ ] Gate 1 — measured value vs target
- ...

## 4. Deviations, Bugs Found & Known Limitations
- Honest record of anything unexpected (e.g., `.OSV` firmware quirks, edge cases, deferred tweaks).

## 5. Handoff Notes for M<N+1>
- Exact artifact paths, frozen CLI/JSON contracts, cache cleanup notes, and recommended first step for the next agent.
```
