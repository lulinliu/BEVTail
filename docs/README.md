# Wan-BEV-6cam: 6-Camera BEV World Model on Wan2.1 14B Backbone

> **Project**: Build a shared-world-state multiview video generation model that uses BEV as the scene representation and Wan2.1 14B as the frozen video prior.
>
> **Audience**: AI coding agents and engineers implementing this system end-to-end.
>
> **Status**: Design complete. Ready for implementation.

---

## Table of Contents

1. [00_project_overview.md](00_project_overview.md) — Goals, scope, success criteria
2. [01_system_architecture.md](01_system_architecture.md) — Full architecture + data flow
3. [02_data_contracts.md](02_data_contracts.md) — Shapes, dtypes, scaling factors, conventions
4. [03_training_pipeline.md](03_training_pipeline.md) — Forward pass, losses, optimizer
5. [04_inference_pipeline.md](04_inference_pipeline.md) — Teacher + Student modes
6. [05_repository_layout.md](05_repository_layout.md) — Files to create, directory tree
7. [06_implementation_plan.md](06_implementation_plan.md) — Phased delivery with acceptance criteria
8. [07_testing_strategy.md](07_testing_strategy.md) — Unit, integration, smoke tests
9. [modules/](modules/) — Per-module implementation specs with code skeletons

## Quick Start for Implementers

1. Read [00_project_overview.md](00_project_overview.md) to understand the goal
2. Read [01_system_architecture.md](01_system_architecture.md) for the full picture
3. Follow [06_implementation_plan.md](06_implementation_plan.md) phase by phase
4. For each module you implement, consult the matching spec in [modules/](modules/)
5. Write the tests specified in [07_testing_strategy.md](07_testing_strategy.md) before moving to the next phase

## Design Principles

1. **Frozen prior, trainable conditioning**: Wan2.1 14B backbone stays frozen. Only BEV pipeline + cross-conditioning modules + pose MLP are trainable.
2. **BEV as bottleneck**: All target views share one BEV world state. Cross-view consistency is enforced through (a) shared BEV and (b) cross-view exchange layers.
3. **Clean separation**: Data, conditioning, backbone, losses — each is a separate module with explicit contracts.
4. **Test-first**: Every module has a unit test before it's integrated. Every integration has a smoke test before training.
5. **No implicit state**: All tensor shapes, dtypes, and device placements are declared in contracts.

## Non-Goals

- Beat SOTA on any public benchmark
- Support arbitrary camera configurations (we assume the fixed 6-camera rig)
- Inference-time acceleration (we prioritize correctness over speed)
- Model compression / distillation (that's a future project)
