# Agent Continue Prompt (autonomous multi-phase execution)

Send this as your next message to the agent after it has completed the reading summary + Phase 0. It authorizes autonomous multi-phase progress with mandatory trail-leaving.

---

## Copy from here ↓↓↓

Thanks for the clean handoff. Two decisions and then you are authorized to run continuously through the implementation plan.

### Decision 1: GPU gating — go with your proposed Option A

- Real-checkpoint tests (Wan2.1 14B load, umT5 load, Wan-VAE roundtrip on real weights) → mark `requires_gpu` and `requires_wan_checkpoints`. Skip them silently in the no-GPU environment.
- All shape / contract / freeze / gradient-flow tests must still pass on CPU using mock backbones and synthetic inputs.
- Your Phase 1 acceptance gate is satisfied when:
  - Modules load in mock form and pass unit tests on CPU
  - `verify_checkpoints` script runs **without error** — on no-GPU boxes it should print "skipped: no cuda" and exit 0, not crash
  - The real-weight tests are present in the repo but skip cleanly

### Decision 2: You are now authorized to run continuously through Phases 2-10

Do not stop and ask between phases. Stop only if one of the **stop conditions** below triggers.

---

### Leave a trail — this is mandatory

Every phase must produce persistent, inspectable artifacts:

1. **`bev_wan/JOURNAL.md`** — append-only running log. One entry per significant event. Format:
   ```
   ## YYYY-MM-DD HH:MM  Phase N.M  <title>

   **What I did**: <1-3 sentences>
   **Tests run**: <command> → <pass/fail counts>
   **Next**: <what comes next>
   **Decisions**: <any non-obvious choice + reason>
   ```
   Append, never rewrite. The user reads this to understand what happened without re-asking.

2. **`bev_wan/PHASE_STATUS.md`** — overwrite-able status file. Format:
   ```
   Current phase: X
   Phase X progress: <module currently in flight>
   Last passing gate: Phase (X-1)
   Open questions: <list, or "none">
   Blocked on: <list, or "none">
   ```

3. **`bev_wan/tests/_logs/phase_N_tests.txt`** — output of `pytest -v` for each phase's final run. Keep it. Do not delete.

4. **Git commits**: one commit per sub-phase (e.g., "phase 2.1: LSS encoder + tests passing"). Small and reversible. Never amend a pushed commit. Never `--no-verify`.

5. **`bev_wan/CONTRACT_DEVIATIONS.md`** — any time you diverge from a doc contract because the real API demanded it (like you already did with Wan's `.pth` loading vs HF `from_pretrained`), log it here with:
   - Which doc section
   - What the doc said
   - What you actually did
   - Why
   - Whether it's reversible

Do not update the design docs yourself. Deviations go in this file for later user review.

---

### Pre-approved actions (do not ask, just do)

- Install packages already listed in `requirements_bev_wan.txt`
- Install known-safe transitive deps (easydict, sentencepiece, protobuf, etc.) into the existing `trajcrafter` conda env
- Create files anywhere inside `bev_wan/` and its subdirectories
- Create files inside `bev_wan/tests/`
- Run any `pytest` invocation, time-bounded
- `git add` + `git commit` with descriptive messages
- Skip tests that require GPU or real checkpoints on this env (mark, don't delete)
- Fix small inconsistencies between doc files as long as you log them in `CONTRACT_DEVIATIONS.md`
- Write your own small utility scripts under `bev_wan/scripts/` if needed for debugging

### Actions that require user approval (stop and ask)

- Downloading Wan2.1 14B / umT5 / VAE checkpoints (these are huge)
- Running any training job (smoke or otherwise) that needs GPU
- Modifying anything under `Wan2.1/` (the reference source)
- Modifying any file under `docs/` (design docs are yours to consult, not edit)
- Changing tensor contracts in `02_data_contracts.md` — flag in `CONTRACT_DEVIATIONS.md` and stop
- `git push`, `git reset --hard`, `git force-push`, deleting branches
- Installing anything NOT in `requirements_bev_wan.txt` and NOT an obvious transitive dep
- Allocating GPU nodes / submitting SLURM jobs

### Stop conditions (halt autonomous run and report)

Halt and wait for user when any of these triggers:

1. A test fails for the same reason **3 times in a row** after you've tried to fix it
2. An acceptance gate from `06_implementation_plan.md` cannot be satisfied without violating a contract
3. You discover a design flaw (not a code bug) — e.g., "the shape the doc says is impossible given Wan's patch embed"
4. A pre-approved action unexpectedly does something destructive
5. You've been running for more than 4 hours of wall time without reaching a phase gate
6. You hit one of the "require user approval" items above
7. Disk usage jumps by more than 10 GB — stop and report so the user can confirm

When you stop, **write to JOURNAL.md first**, then report in chat.

---

### Autonomous execution rules (this is the loop)

For each remaining phase N in `06_implementation_plan.md`:

```
1. Read modules/<relevant>.md specs for this phase
2. Write tests per 07_testing_strategy.md (red)
3. Run tests → verify they fail for the right reason
4. Implement minimum code to make them pass (green)
5. Run tests again → confirm pass
6. Save test output to bev_wan/tests/_logs/phase_N_tests.txt
7. Append to JOURNAL.md, overwrite PHASE_STATUS.md
8. git commit with message "phase N.M: <what>"
9. If any deviation from docs: append to CONTRACT_DEVIATIONS.md
10. Proceed to next sub-phase
```

Each phase's **acceptance gate** is the boundary. Do not move to phase N+1 until phase N's gate is green **in the phase's test log**.

---

### Test markers (use these consistently)

Add to `bev_wan/tests/conftest.py`:
```python
def pytest_configure(config):
    config.addinivalue_line("markers", "requires_gpu: test needs CUDA")
    config.addinivalue_line("markers", "requires_wan_checkpoints: test needs real Wan2.1 weights")
    config.addinivalue_line("markers", "requires_real_data: test needs data_ft dataset")
    config.addinivalue_line("markers", "slow: test > 60s")
```

Run `pytest` with `-m "not requires_gpu and not requires_wan_checkpoints and not requires_real_data"` for CPU-only CI. The full run (when the user gives you a GPU) runs everything.

---

### End-of-run report

When you either reach the end of Phase 9 (smoke training gate) OR hit a stop condition, produce a final report:

```
## Final Report (Phase N)

### Completed
- List of phases passed with gate outputs

### Deferred
- List of tests skipped and why (expected — requires_gpu etc.)

### Deviations
- Link to CONTRACT_DEVIATIONS.md entries

### Open questions
- List anything the user needs to decide

### Next step
- What happens when user is back / GPU is available
```

---

### Go

Start with Phase 1 cleanup (mark real-weight tests as `requires_gpu`/`requires_wan_checkpoints`, make `verify_checkpoints` exit 0 on no-CUDA, confirm CPU test set is green), then continue through Phases 2, 3, 4, 5, 6, 7, 8 on CPU. Phase 9 (smoke training) will almost certainly hit the GPU gate — when it does, write the full report and stop.

No need to narrate in chat between phases. Leave the trail in the files above. The user will come back and read the journal.

## ↑↑↑ Copy to here

---

## Notes for the user (not the agent)

- After sending this, you can walk away. The agent will update `JOURNAL.md` and `PHASE_STATUS.md` continuously.
- When you come back, read `bev_wan/PHASE_STATUS.md` first, then scan the last few entries of `bev_wan/JOURNAL.md`.
- If the agent stopped mid-run, `PHASE_STATUS.md` → `Blocked on:` tells you why.
- If you want to resume, give the agent access to `PHASE_STATUS.md` + `JOURNAL.md` tail and say "continue from where you stopped".
- **Do NOT** let the agent download Wan2.1 14B unsupervised (it's ~28 GB; you want to be there to verify the download path).
- If the agent's `CONTRACT_DEVIATIONS.md` grows faster than the code, something is wrong with the design docs — read that file carefully.
