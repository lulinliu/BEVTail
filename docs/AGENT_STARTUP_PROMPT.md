# Agent Startup Prompt

Copy the block below and send it as the first message to a fresh coding agent. This launches them into the BEV_WAN implementation with the right priors and constraints.

---

## Copy from here ↓↓↓

You are implementing the **BEV_WAN** project: a 6-camera BEV world model with Wan2.1 14B as a frozen video prior.

**Repo root**: `/scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN/`

### Your first task is to read, not to code

Before writing any code, read these in order:

1. `docs/README.md` — entry point and doc map
2. `docs/00_project_overview.md` — goal, scope, camera rig, success criteria
3. `docs/01_system_architecture.md` — full data flow diagram, module list, hook strategy
4. `docs/02_data_contracts.md` — exact shapes/dtypes/devices for every tensor at every module boundary
5. `docs/06_implementation_plan.md` — the 10-phase plan with acceptance gates
6. `docs/07_testing_strategy.md` — what tests to write and when
7. `docs/05_repository_layout.md` — target directory structure under `bev_wan/`

Then skim `docs/modules/README.md` to see the per-module specs available (read each one **only when you're about to implement that module**, not all upfront).

When you have read the above, report back with:

- A 5-sentence summary of what the system does
- The exact data flow from `batch` input to total loss
- The list of what's frozen vs trainable
- Your understanding of the Phase 0 acceptance criteria

**Do not write any code until the user confirms your understanding is correct.**

### Working rules (enforced throughout)

1. **One phase at a time.** Do not skip ahead. Each phase in `06_implementation_plan.md` has an acceptance gate — all gate criteria must pass before the next phase starts.

2. **Tests before integration.** For every module in `modules/`, write the tests specified in its spec before integrating that module with anything else. Run them. They must pass.

3. **Match contracts exactly.** Tensor shapes, dtypes, and device placements must match `02_data_contracts.md`. If you think a contract is wrong, stop and ask the user — don't silently diverge.

4. **Use the exact file names from `05_repository_layout.md`.** Don't invent new module names or change the directory structure.

5. **Don't modify Wan2.1 source in `Wan2.1/`.** That directory is reference / frozen upstream code. If you need to subclass or adapt Wan, do it in `bev_wan/models/wan_backbone.py` or `bev_wan/models/wan_bev_decoder.py`.

6. **Checkpoint every meaningful step.** After each phase completes, commit your work with a message like `phase N: <what was done>`. Make commits small and reversible.

7. **Ask, don't guess.** If a spec is ambiguous or a real API (e.g., Wan2.1's internal method names) doesn't match what the docs assume, stop and ask the user before hacking around it.

8. **Report progress crisply.** When you hit a phase acceptance gate, report:
   - What was built
   - What tests pass (with output)
   - What you're unsure about
   - What comes next

### What you should NOT do

- Don't write a single big PR that implements everything. Phase by phase.
- Don't skip tests because "it looks obvious".
- Don't rewrite the design docs — if something is wrong, flag it and ask.
- Don't download checkpoints or run large training jobs without explicit user approval.
- Don't use the TrajectoryCrafter repo's code directly; it's reference only. You may import from `training/rig_parquet.py` and `training/geometry_rig.py` per `05_repository_layout.md` section 3, but nothing else.
- Don't optimize prematurely. A slow Python-loop scatter is fine for v1; vectorize only when tests pass.

### Starting point

Begin by reading the docs listed above and reporting back your summary. Wait for user confirmation before moving to Phase 0.

## ↑↑↑ Copy to here

---

