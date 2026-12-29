# Documentation

## Start here

| Document | Contents |
|---|---|
| [Architecture](ARCHITECTURE.md) | Parts, files, class and sequence diagrams, design decisions |
| [Engine report](ENGINE_REPORT_HE.md) (Hebrew) | How the C++/CUDA engine works, and what was measured |
| [Conclusions](CONCLUSIONS_HE.md) (Hebrew) | What was achieved, what did not work, what we learned, what is next |
| [Command reference](CLI.md) | Commands, recipes, quality tiers, environment variables |
| [Testing](TESTING.md) | How to run the tests, and what they do and do not cover |
| [Demo guide](milestones/V3_DEMO_PLAYBOOK.md) | Simulator keys, controller layout, demo script |
| [API schema](api/openapi.json) | REST endpoints, also browsable at `/docs` while the server runs |
| [Native engine](../native/README.md) and its [plan](../native/PLAN.md) | Build, layout, sources, open work |

## Measurements

| Document | Contents |
|---|---|
| [V2 benchmark report](V2_BENCHMARK_REPORT.md) | The Python engine with MCMC, sky and CUDA kernels |
| [Final benchmark report](FINAL_BENCHMARK_REPORT.md) | The first Python version, on three recordings |
| [Baseline diagnosis](BASELINE_DIAGNOSIS.md) | The earlier project we started from, and the `.OSV` telemetry format |

## Project history

Written while planning and building. They record what was intended at the time, and parts are out of date.

- Assignment and research: [assignment notes](3d_360_drone_reconstruction.md) (Hebrew), [project brief](PROJECT_BRIEF.md),
  [literature review](research_summary_and_strategy.md)
- Design: [original architecture specification](ARCHITECTURE_SPEC.md), [training scope and blind spots](BLINDSPOTS_AND_TRAINING.md),
  [quality plan](QUALITY_UPGRADE_PLAN.md), [rendering and GPU redesign](RENDER_QUALITY_AND_GPU_REDESIGN.md),
  [simulator agenda](V2_SIMULATOR_AGENDA.md)
- Process: [roadmap](ROADMAP.md), [milestone playbook](MILESTONE_PLAYBOOK.md), and a plan and report for each milestone in
  [milestones](milestones)
