# BEV_WAN Journal

## 2026-04-12 18:27  Phase 1.0  CPU gating and frozen-wrapper contracts

**What I did**: Implemented initial `wan_backbone.py`, `wan_vae.py`, `umt5_bridge.py`, and `precompute_text_emb.py` wrappers against the official Wan2.1 APIs. Added CPU-only fake-backend tests, marked real-weight tests as `requires_gpu`/`requires_wan_checkpoints`, and changed `verify_checkpoints` to print `skipped: no cuda` and exit 0 on this machine.
**Tests run**: `python -m bev_wan.scripts.verify_checkpoints` → skipped: no cuda (exit 0); `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/unit/test_wan_backbone_load.py tests/unit/test_wan_vae_roundtrip.py tests/unit/test_umt5_encode.py` → 4 passed, 5 skipped
**Next**: Start Phase 2 by reading the BEV pipeline module specs and writing the first failing CPU tests for LSS, BEV encoder, frustum sampler, projector, and depth head.
**Decisions**: Followed the approved GPU-gating plan: real checkpoint tests remain in the repo but skip cleanly on no-CUDA hosts; CPU acceptance is based on mock/synthetic contract tests.

## 2026-04-12 18:37  Phase 2.0  BEV pipeline unit tests green

**What I did**: Implemented `lss_encoder.py`, `bev_backbone.py`, `bev_encoder.py`, `frustum_sampler.py`, `bev_token_projector.py`, and `bev_depth_head.py`. Wrote Phase 2 unit tests first, then iterated on the implementations until the full CPU-only BEV pipeline test set passed.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v -m "not requires_gpu and not requires_wan_checkpoints and not requires_real_data" tests/unit/test_lss_encoder.py tests/unit/test_bev_encoder.py tests/unit/test_frustum_sampler.py tests/unit/test_bev_token_projector.py tests/unit/test_bev_depth_head.py` → 10 passed
**Next**: Start Phase 3 by reading the conditioning module specs and writing failing CPU tests for Perceiver cross-attention, cross-view exchange, and pose MLP.
**Decisions**: Kept the LSS implementation simple and loop-based for correctness-first v1; tuned the frustum tests to assert stable geometric behavior without depending on boundary-exact bilinear values.

## 2026-04-12 18:43  Phase 3.0  Conditioning modules green on CPU

**What I did**: Implemented `perceiver_ca.py`, `cross_view_exchange.py`, and `pose_mlp.py`, then iterated on the unit tests until the shape, cross-view mixing, and warm-start gradient checks all passed on CPU.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v -m "not requires_gpu and not requires_wan_checkpoints and not requires_real_data" tests/unit/test_perceiver_ca.py tests/unit/test_cross_view_exchange.py tests/unit/test_pose_mlp.py` → 8 passed
**Next**: Start Phase 4 integration tests for `WanBEVDecoder` using the tiny mock Wan backbone.
**Decisions**: Kept the output projections near-zero initialized as specified, and adjusted the tests so they exercise meaningful feature changes instead of invariances that LayerNorm would intentionally remove.

## 2026-04-12 18:48  Phase 4.0  WanBEVDecoder integration green on CPU

**What I did**: Implemented `wan_bev_decoder.py` around the official WanModel-style block loop and expanded the mock backbone so the decoder can be integration-tested on CPU. Added integration coverage for forward shape, gradient flow into trainable injections only, and support for multiple latent temporal lengths.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v -m "not requires_gpu and not requires_wan_checkpoints and not requires_real_data" tests/integration/test_wan_bev_decoder_forward.py` → 3 passed
**Next**: Start Phase 5 by inspecting reusable rig/data helpers, then write dataset/collate/cache tests before implementation.
**Decisions**: Used the mock backbone as the CPU integration stand-in for the frozen 14B model, which keeps the decoder contract testable without violating the GPU gate.

## 2026-04-12 19:09  Phase 5.0  Dataset, collate, and cache builders green

**What I did**: Implemented the Phase 5 data stack: six-camera metadata wrapper, RGB/video loading helpers, LiDAR-to-BEV projection, LiDAR-to-camera depth projection, `SixCamBEVDataset`, `collate_6cam_wan`, and the two cache-building CLIs. Wrote the unit/real-data tests first, then fixed two runtime bottlenecks discovered during gate execution by vectorizing BEV max-pooling and changing the depth-cache builder to decode each LiDAR spin once per UUID for all six cameras.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/unit/test_lidar_bev_projection.py tests/unit/test_dataset_shapes.py tests/unit/test_collate.py` → 4 passed; `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m bev_wan.scripts.build_lidar_bev_cache --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid --output-root runs/phase5_cache_smoke/lidar_bev_cache --max-uuids 10` → 10 cache files written; `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m bev_wan.scripts.build_camera_lidar_depth_cache --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid --output-root runs/phase5_cache_smoke/camera_lidar_depth_cache --height 384 --width 672 --max-uuids 10` → 60 cache files written
**Next**: Start Phase 6 by writing failing tests for flow matching, BEV depth, and view-graph losses.
**Decisions**: Kept dataset outputs in the documented `float32`/`bfloat16` dtypes, but saved camera depth caches in `float16` on disk so the full 10-UUID gate stayed below the 10 GB disk-growth stop condition.

## 2026-04-12 19:21  Phase 6.0  Blocked on view-graph tensor-order conflict

**What I did**: Read the Phase 6 loss spec and cross-checked it against the training pipeline before writing the first loss tests. Found a contract conflict in the `view_graph` path: `docs/modules/losses.md` defines `all_views` as `(B, 6, 3, T, H, W)` and indexes it as `all_views[b, i, :, t]`, while `docs/03_training_pipeline.md` constructs `full_views` as `(B, 6, T, 3, H, W)` before calling `compute_view_graph_loss(...)`.
**Tests run**: none for Phase 6 yet; stopped before writing red tests because the module boundary is ambiguous.
**Next**: Wait for user confirmation on the canonical `all_views` order for `compute_view_graph_loss`, then write the Phase 6 red tests against that confirmed contract.
**Decisions**: Did not guess or auto-normalize both layouts because the user explicitly asked for exact contract matching and to stop on contract issues.

## 2026-04-12 19:38  Phase 6.1  Loss modules green after contract clarification

**What I did**: Added the Phase 6 red tests for flow matching, BEV depth supervision, and view-graph consistency, then implemented `flow_match.py`, `depth_bev.py`, and `view_graph.py` against the user-confirmed `all_views: (B, 6, T, 3, H, W)` contract. Also recorded the resolved doc ambiguity in `CONTRACT_DEVIATIONS.md`.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/unit/test_flow_match_loss.py tests/unit/test_depth_bev_loss.py tests/unit/test_view_graph_loss.py` → 9 passed
**Next**: Start Phase 7 by writing synthetic training-step and checkpoint-roundtrip integration tests around a tiny mocked component stack.
**Decisions**: Kept the view-graph implementation simple and BEV-ground-plane based for v1, matching the spec’s stated approximation rather than trying to infer per-cell heights.

## 2026-04-12 19:48  Phase 7.0  Training loop orchestration green on CPU

**What I did**: Implemented the Phase 7 core training helpers: flow-match scheduler wrapper, freeze policy, optimizer builder, checkpoint save/load, and `training_step(...)` orchestration. Added a deterministic tiny mocked component stack for integration tests, plus coverage for freeze verification, synthetic 3-step training, 1 real-data step, and checkpoint roundtrip resume.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/unit/test_freeze_policy.py tests/integration/test_training_step_synthetic.py tests/integration/test_training_step_real_data.py tests/integration/test_checkpoint_roundtrip.py` → 4 passed
**Next**: Start Phase 8 by writing an inference-teacher red test around the same tiny component stack and a CPU-safe sampler loop.
**Decisions**: Saved only trainable-module weights in checkpoints; the Phase 7 roundtrip test uses a deterministic frozen mock backbone init so resume correctness does not depend on re-saving frozen Wan weights.

## 2026-04-12 19:50  Phase 8.0  Teacher inference green on CPU

**What I did**: Implemented a minimal teacher-mode inference path with a sigma schedule helper, Euler update helper, denoising loop, VAE decode, and a lightweight `batch_infer.py` CLI placeholder. Added an integration test that runs teacher inference on the tiny mocked component stack and verifies output shape plus `[0, 1]` range.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/integration/test_inference_teacher.py` → 1 passed
**Next**: Stop before Phase 9 and wait for user approval, because the next acceptance gate is a smoke training run that requires GPU execution.
**Decisions**: Kept Phase 8 inference teacher-only and CPU-safe; did not attempt the Phase 9 smoke run because the user explicitly required approval for GPU training jobs.

## 2026-04-12 20:18  Phase 9.0  Smoke runtime prep green on CPU

**What I did**: Added cache-backed dataset loading for the Phase 5 LiDAR-BEV and per-camera depth caches, DDP-safe checkpoint save/load unwrapping, minimal `configs/smoke.py`, and the new `training/distributed.py`, `training/preview.py`, and `training/train.py` smoke entrypoints. I also added a CPU smoke test that monkeypatches in the tiny mocked components and writes real `train_log.jsonl` plus checkpoint artifacts, then prepared the 1-GPU STEP 1 sbatch and 2-UUID allowlist under `slurm/`.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/unit/test_dataset_cache_loading.py tests/smoke/test_smoke_train_loop.py tests/integration/test_training_step_synthetic.py tests/integration/test_checkpoint_roundtrip.py tests/integration/test_inference_teacher.py tests/integration/test_training_step_real_data.py` → 7 passed in 45.45s
**Next**: Commit the Phase 9 prep changes, submit `slurm/smoke_10step_1gpu.sbatch`, and debug STEP 1 until the 10-step 1-GPU gate passes or a stop condition triggers.
**Decisions**: Used the existing Phase 5 caches directly instead of rebuilding anything, kept graph loss disabled in the smoke config to reduce variance and memory during the first real-Wan check, and logged the temporary DDP-only / tensor-preview deviations separately in `CONTRACT_DEVIATIONS.md`.

## 2026-04-12 20:24  Phase 9.1  STEP 1 failed on real Wan config field names

**What I did**: Read the full STEP 1 slurm log and isolated the first real-runtime failure to `WanBEVDecoder.__init__`, before the first training step. Added a focused regression test that reproduces the exact shape of the issue with a config object that has Wan-style `num_heads`/`attention_head_dim` fields but no `hidden_size`.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/integration/test_wan_bev_decoder_forward.py -k official_wan_config_field_names` → 1 failed (expected red)
**Next**: Fix the decoder's Wan config introspection to avoid eager fallback evaluation, rerun the targeted decoder test plus the touched smoke-prep suite, commit the debug fix, and resubmit STEP 1.
**Decisions**: Root-cause hypothesis is that `getattr(..., default)` is evaluating `wan_transformer.config.hidden_size` and `wan_transformer.config.num_attention_heads` eagerly even when `wan_transformer.dim` exists, which breaks on the official Wan `FrozenDict` config layout.

## 2026-04-12 20:28  Phase 9.1  Decoder config fix verified locally

**What I did**: Updated `WanBEVDecoder` to resolve Wan dimensions and attention metadata through explicit attribute fallbacks that match both the mock backbone and the official Wan config layout, then tightened the new regression test to assert the public pose-embedding shape instead of an internal field name.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/integration/test_wan_bev_decoder_forward.py` → 4 passed; `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/unit/test_dataset_cache_loading.py tests/smoke/test_smoke_train_loop.py tests/integration/test_training_step_synthetic.py tests/integration/test_checkpoint_roundtrip.py tests/integration/test_inference_teacher.py` → 6 passed
**Next**: Commit this debug fix, resubmit the 1-GPU STEP 1 job, and watch for the next real-runtime boundary.
**Decisions**: Kept the fix local to decoder init instead of changing the backbone loader, because the root cause is decoder-side config introspection rather than how Wan itself loads.

## 2026-04-12 20:31  Phase 9.2  STEP 1 failed again on missing head-dim metadata

**What I did**: Read the second STEP 1 slurm log end-to-end and confirmed the job now clears the previous `hidden_size`/`num_attention_heads` issue, then fails one line later because the official Wan `FrozenDict` also omits `attention_head_dim`/`head_dim`. Verified that no training-step artifacts were written yet, so this is still a pure component-construction failure.
**Tests run**: slurm job `76000` → failed in `WanBEVDecoder.__init__` before first batch
**Next**: Add a regression test that forces decoder init to derive head dimension from `wan.dim // config.num_heads`, fix that fallback, rerun the decoder and smoke-prep suites, commit, and resubmit STEP 1 again.
**Decisions**: Treating this as the same config-introspection debug thread, not a new architecture issue, because the failure is still fully localized to decoder init and the root evidence continues to point to mismatched assumptions about official Wan config keys.

## 2026-04-12 20:34  Phase 9.2  Head-dim fallback fix verified locally

**What I did**: Added a second regression test that mimics the official Wan config omitting head-dim metadata, then updated `WanBEVDecoder` to derive `head_dim` from `wan_dim // num_heads` when the config does not expose it directly.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/integration/test_wan_bev_decoder_forward.py` → 5 passed; `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/smoke/test_smoke_train_loop.py tests/integration/test_training_step_synthetic.py` → 2 passed
**Next**: Commit this second decoder-init fix and resubmit STEP 1 a third time.
**Decisions**: Derived head dimension instead of hardcoding 128 so the decoder remains compatible with both the official 14B config and the tiny mock backbone used in CPU tests.

## 2026-04-12 20:37  Phase 9.3  STEP 1 reached real Wan block loop, then failed on fp32 time embedding contract

**What I did**: Read the third STEP 1 slurm log and confirmed the job now passes component construction, starts the real training forward path, and reaches the official Wan attention block loop before failing. Compared the stack trace against `Wan2.1/wan/modules/model.py` and found the exact contract mismatch: the official Wan block asserts that time-conditioning tensors `e`/`e0` stay in `float32`, while our manual decoder path was feeding a lower-precision dtype.
**Tests run**: slurm job `76001` → failed in `wan.modules.model.WanAttentionBlock.forward` on `assert e.dtype == torch.float32`
**Next**: Add a regression test for `_prepare_time(...)` under bf16 weights, make the decoder mirror Wan's fp32 time-embedding path, rerun decoder/smoke CPU tests, commit, and resubmit STEP 1.
**Decisions**: This is a new failure mode, not a repeat of the config-introspection issue, so the stop-condition for "same reason 3 times" is not triggered. The fix should stay in `WanBEVDecoder._prepare_time(...)` because the official Wan forward already documents the expected dtype handling there.

## 2026-04-12 20:39  Phase 9.3  FP32 time-embedding fix verified locally

**What I did**: Added a regression test that forces `_prepare_time(...)` through a bf16-weight mock backbone and then updated the decoder to mirror the official Wan path: on CUDA, time embeddings run under fp32 autocast; on CPU tests, inputs follow the module weight dtype and outputs are promoted back to fp32 before entering the block loop.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/integration/test_wan_bev_decoder_forward.py` → 6 passed; `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/smoke/test_smoke_train_loop.py tests/integration/test_training_step_synthetic.py` → 2 passed
**Next**: Commit the fp32 time-conditioning fix and resubmit STEP 1 again.
**Decisions**: Kept the CPU branch lightweight and test-oriented while matching the official CUDA contract exactly where the real runtime cares, instead of forcing the whole mock model back to fp32.

## 2026-04-12 20:43  Phase 9.4  Tightened STEP 1 walltime to improve short-partition scheduling

**What I did**: Observed the fourth STEP 1 submission sitting pending on `ReqNodeNotAvail` without ever starting, while the actual 10-step failures so far have all happened within about 3 minutes of launch. Reduced `slurm/smoke_10step_1gpu.sbatch` walltime from `02:00:00` to `00:30:00` so the scheduler can place the smoke job more easily.
**Tests run**: none; scheduling-only change
**Next**: Cancel the still-pending oversized STEP 1 job and resubmit the shorter-walltime version.
**Decisions**: Treated this as a scheduling optimization, not a code-path change; the functional debug thread remains unchanged.

## 2026-04-12 20:46  Phase 9.5  STEP 1 failed on Wan RoPE freqs staying on CPU

**What I did**: Read the shortened-walltime STEP 1 log and confirmed the job now survives all prior decoder-init and time-conditioning issues, enters the official Wan self-attention path, and then fails inside `rope_apply(...)` because `freqs` stayed on CPU while the hidden states were on `cuda:0`. Compared this directly against the official `WanModel.forward`, which explicitly moves `self.freqs` onto the patch-embedding device before the block loop.
**Tests run**: slurm job `76038` → failed in `wan.modules.model.rope_apply` with mixed CPU/CUDA tensors
**Next**: Mirror the official `self.freqs.device != device` handling in `WanBEVDecoder.forward`, rerun the decoder/smoke CPU tests, commit, and resubmit STEP 1.
**Decisions**: Treating this as another faithful-forward-parity bug in the manual Wan block loop, not as a tensor-contract problem in the BEV modules themselves.

## 2026-04-12 20:48  Phase 9.5  RoPE freqs device fix verified locally

**What I did**: Added the official Wan-style `self.freqs.device != device` handling into `WanBEVDecoder.forward`, so the decoder now moves RoPE frequency tables onto the active latent device before entering the block loop.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/integration/test_wan_bev_decoder_forward.py` → 6 passed; `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/smoke/test_smoke_train_loop.py tests/integration/test_training_step_synthetic.py` → 2 passed
**Next**: Commit the RoPE-device fix and resubmit STEP 1 again.
**Decisions**: Chose to mutate `self.wan.freqs` in place, matching the upstream Wan forward path, rather than passing around an ephemeral moved copy every block call.

## 2026-04-12 20:54  Phase 9.6  STEP 1 failed on missing flash-attn runtime

**What I did**: Read the fifth STEP 1 slurm log and confirmed the run now reaches `wan.modules.attention.flash_attention(...)` before failing on `assert FLASH_ATTN_2_AVAILABLE`. Cross-checked this against the `wan_backbone.md` pitfalls section, which explicitly warns that Wan may prefer or require flash-attn at runtime.
**Tests run**: slurm job `76050` → failed in `wan.modules.attention.flash_attention`
**Next**: Add a loader-side fallback that swaps Wan's module-level `flash_attention` symbol to the safe scaled-dot-product wrapper when flash-attn is unavailable, verify it with a focused unit test, then resubmit STEP 1.
**Decisions**: Avoiding direct edits under `Wan2.1/` per project rules; the fallback will live in `bev_wan/models/wan_backbone.py` so upstream code stays untouched.

## 2026-04-12 20:57  Phase 9.6  Flash-attn fallback verified locally

**What I did**: Added `_patch_wan_flash_attention_fallback()` to the backbone loader so BEV_WAN swaps the upstream module-level `flash_attention` symbol over to Wan's safe attention wrapper whenever neither FA2 nor FA3 is available. Locked that behavior with a unit test that uses fake attention/model modules, then reran the backbone, decoder, and smoke-prep CPU suites.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/unit/test_wan_backbone_load.py` → 3 passed, 1 skipped; `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/integration/test_wan_bev_decoder_forward.py tests/smoke/test_smoke_train_loop.py tests/integration/test_training_step_synthetic.py` → 8 passed
**Next**: Commit the fallback and resubmit STEP 1 again.
**Decisions**: Chose loader-time monkeypatching over installing/building flash-attn first, because the project rules already prefer upstream code to remain untouched and the fallback path is sufficient for smoke correctness checks.

## 2026-04-12 21:00  Phase 9.7  STEP 1 failed on H200 OOM inside the first Wan self-attention

**What I did**: Read the sixth STEP 1 log and confirmed the flash-attn fallback worked: the run now makes it through Wan self-attention setup and dies only when the first real attention block allocates activations. Compared the observed `139.76 GiB` in-use footprint against the design docs' memory checklist and identified one glaring missing optimization in our manual path: we had not enabled any activation checkpointing across the 40 Wan blocks.
**Tests run**: slurm job `76057` → failed with `torch.OutOfMemoryError` in `wan.modules.model.WanSelfAttention.forward`
**Next**: Add decoder-side gradient checkpointing that mirrors the design docs, rerun decoder/backbone/smoke CPU tests, commit, and resubmit STEP 1.
**Decisions**: Treating activation checkpointing as the first minimal memory fix because the OOM happens during the first forward before checkpoint save or optimizer-state growth, which points much more strongly at activation pressure than at checkpoint I/O or training-loop bookkeeping.

## 2026-04-12 21:03  Phase 9.7  Gradient checkpointing fix verified locally

**What I did**: Added a decoder-side gradient-checkpointing flag, enabled it automatically for CUDA smoke runs, and covered the new path with a CPU integration test that runs `WanBEVDecoder` in training mode with checkpointing enabled.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/integration/test_wan_bev_decoder_forward.py` → 7 passed; `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/smoke/test_smoke_train_loop.py tests/integration/test_training_step_synthetic.py tests/unit/test_wan_backbone_load.py -k 'not requires_gpu and not requires_wan_checkpoints'` → 5 passed, 1 deselected
**Next**: Commit the checkpointing change and resubmit STEP 1 again.
**Decisions**: Started with activation checkpointing alone instead of simultaneously changing parameter dtypes, so the next real run will tell us whether docs-parity checkpointing is sufficient before we reach for a second memory lever.

## 2026-04-12 21:10  Phase 9.8  STEP 1 ran end-to-end but failed the memory gate

**What I did**: Observed the seventh STEP 1 run complete all 10 training steps and write both `train_log.jsonl` and `checkpoints/step_000010.pt`, which means the real-Wan forward/backward/checkpoint path is now working. The remaining failure is purely acceptance-gate level: logged peak memory reached about `95.44 GB`, above the user-approved `< 80 GB` target.
**Tests run**: slurm job `76063` → real 10-step run completed, checkpoint saved, memory gate failed (`95.44 GB`)
**Next**: Reduce CUDA memory further by moving the trainable BEV/conditioning modules to bf16 and broadening the autocast region, rerun CPU smoke/training regressions, then resubmit STEP 1.
**Decisions**: Classified this as a gate failure rather than a code-path failure because there were no NaNs, the checkpoint file was written, and the loop reached step 10 successfully.

## 2026-04-12 21:13  Phase 9.8  CUDA bf16 trainable-path compression verified locally

**What I did**: Updated the CUDA training build to store trainable BEV modules and the BEV-conditioned decoder in bf16, and widened the runtime autocast scope so the BEV encoder, depth head, frustum sampler, projector, and decoder all execute consistently inside the same bf16 compute region on GPU.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/integration/test_training_step_synthetic.py tests/integration/test_training_step_real_data.py tests/smoke/test_smoke_train_loop.py` → 3 passed; `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/integration/test_wan_bev_decoder_forward.py tests/unit/test_wan_backbone_load.py -k 'not requires_gpu and not requires_wan_checkpoints'` → 10 passed, 1 deselected
**Next**: Cancel the previous gate-failed STEP 1 run if it is still holding resources, commit the bf16 memory change, and rerun STEP 1.
**Decisions**: Chose bf16 storage/computation for the trainable modules as the second memory lever because the docs' memory budget assumes bf16 for these additions, and the remaining gap after checkpointing was about 15 GB.

## 2026-04-12 21:20  Phase 9.8  Stopped on disk-growth guard before the next STEP 1 retry

**What I did**: Measured the workspace before committing the next memory-reduction iteration and found the repo at `115G`, which is far above the earlier `~71G` baseline and therefore trips the user-defined `>10 GB` disk-growth stop condition. Broke down the usage and confirmed the main growth is in `runs/`: `phase9_smoke_1gpu_try7/checkpoints/step_000010.pt` is about `30G`, `phase9_smoke_1gpu_try8/checkpoints/step_000010.pt` is about `15G`, and the existing `phase5_cache_smoke/` cache directory is about `6.1G`.
**Tests run**: `du -sh /scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN` → `115G`; `du -sh checkpoints runs text_cache slurm_logs` → `65G checkpoints`, `51G runs`, `11M text_cache`, `84K slurm_logs`; `du -sh runs/*` → `30G phase9_smoke_1gpu_try7`, `15G phase9_smoke_1gpu_try8`, `6.1G phase5_cache_smoke`
**Next**: Wait for user confirmation before deleting or relocating any large artifacts; if approved, prune the oversized smoke checkpoints, then commit the pending optimizer-selection change and retry STEP 1 with `OPTIMIZER=sgd`.
**Decisions**: Stopped before submitting another GPU job because the user asked for an explicit pause once disk growth exceeded 10 GB. I am preserving the current successful-but-over-budget artifacts until the user decides what can be cleaned up.

## 2026-04-12 21:28  Phase 9.8  User kept AdamW and relaxed the STEP 1 VRAM gate to 110 GB

**What I did**: Reverted the uncommitted smoke-only optimizer-selection patch so the code path stays on AdamW exactly as requested, then reran the touched CPU smoke and training regression suite to make sure that rollback did not disturb the working Phase 9 runtime. Interpreting the user's updated acceptance threshold (`VRAM <= 110 GB`) against the latest successful real run (`85.74 GB` peak), STEP 1 is now accepted as green on functionality and memory.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/smoke/test_smoke_train_loop.py tests/integration/test_training_step_synthetic.py tests/integration/test_training_step_real_data.py tests/integration/test_wan_bev_decoder_forward.py tests/unit/test_wan_backbone_load.py -k 'not requires_gpu and not requires_wan_checkpoints'` → 13 passed, 1 deselected
**Next**: Preserve the AdamW smoke path, record STEP 1 as passed, and stop again until the user confirms whether the large generated smoke checkpoints may be pruned so STEP 2 can run without further violating the disk-growth guard.
**Decisions**: Treated the user's message as an explicit override of the earlier `< 80 GB` memory gate for STEP 1, but not as approval to delete large artifacts. I therefore advanced the gate status but kept the disk-growth stop in force.

## 2026-04-12 23:40  Phase 9.9  Pruned oversized STEP 1 artifacts and resumed toward STEP 2

**What I did**: Deleted the two user-approved STEP 1 smoke checkpoints (`phase9_smoke_1gpu_try7` and `phase9_smoke_1gpu_try8`) to bring the workspace back under control before launching the 100-step continuation. Verified the repo dropped back to about `71G`, which clears the earlier disk-growth stop and restores room for the next short-partition run.
**Tests run**: `rm -f runs/phase9_smoke_1gpu_try7/checkpoints/step_000010.pt runs/phase9_smoke_1gpu_try8/checkpoints/step_000010.pt && du -sh /scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN` → `71G`
**Next**: Submit STEP 2 as a 1-GPU, 100-step AdamW smoke run on the short partition and evaluate whether the loss trends downward over the logged window.
**Decisions**: Kept the rest of the run directories intact for forensics while removing only the two largest generated artifacts that the user explicitly approved deleting.

## 2026-04-12 23:54  Phase 9.10  STEP 2 passed on 1 GPU for 100 AdamW steps

**What I did**: Submitted the 100-step AdamW smoke continuation on one H200, shortened the requested walltime from 2 hours to 75 minutes for better short-partition scheduling, and let it run to completion. The job finished cleanly in `00:10:49`, reached step 100, held peak memory steady at `85.74 GB`, and showed a clear noisy-but-downward loss trend from the initial `~1.3-1.6` range into a late-run band around `0.68-0.94`, ending at `0.7381`.
**Tests run**: `sbatch --time=01:15:00 --export=ALL,RUN_NAME=phase9_smoke_1gpu_100step_try1,NUM_STEPS=100,SAVE_EVERY=100 slurm/smoke_10step_1gpu.sbatch` → job `76134` `COMPLETED`; `tail -n 20 runs/phase9_smoke_1gpu_100step_try1/train_log.jsonl` → steps `81-100` logged with continued sub-1.0 losses and final `step 100 loss=0.7381272912`
**Next**: Add the dedicated 2-GPU STEP 3 sbatch under `slurm/`, commit the STEP 2 gate plus DDP launcher, and run the 10-step 2-GPU verification with `torchrun --nproc_per_node=2`.
**Decisions**: Kept the training code unchanged for STEP 2 and treated the walltime reduction as a scheduling-only optimization, since the model/data/optimizer path remained identical to STEP 1.

## 2026-04-13 00:04  Phase 9.11  STEP 3 passed on 2 GPUs and re-triggered the disk-growth guard

**What I did**: Ran the 2-GPU DDP smoke verification with `torchrun --nproc_per_node=2` on one H200 node and confirmed the distributed path end-to-end. The main-process log recorded `world_size=2`, peak memory around `90.64 GB` on rank 0, a clean 10-step run with no NaNs, and the expected DDP sanity signal: `ddp_probe.local_grad_norms` differed across ranks (`6248065.5` vs `1346134.125`) while `ddp_probe.synced_grad_norms` matched exactly on both ranks (`24876.2421875`), showing gradient allreduce happened before the optimizer step.
**Tests run**: `sbatch --export=ALL,RUN_NAME=phase9_smoke_2gpu_try1,NUM_STEPS=10,SAVE_EVERY=10 slurm/smoke_10step_2gpu.sbatch` → job `76152` `COMPLETED` in `00:06:24`; `find runs/phase9_smoke_2gpu_try1 -maxdepth 2 -type f` → only `train_log.jsonl` plus `checkpoints/step_000010.pt`
**Next**: Stop and wait for user confirmation before STEP 4, because the new DDP checkpoint pushed the repo back up to `86G`, which is another `>10 GB` increase from the `71G` post-cleanup baseline.
**Decisions**: Treated the single checkpoint file in `runs/phase9_smoke_2gpu_try1/checkpoints/` as sufficient evidence that only rank 0 saved, but did not delete either the 1-GPU 100-step or 2-GPU 10-step smoke checkpoints without user approval.

## 2026-04-13 00:06  Phase 9.12  Pruned STEP 2/3 checkpoints and resumed toward STEP 4

**What I did**: Deleted the two user-approved smoke checkpoints from `phase9_smoke_1gpu_100step_try1` and `phase9_smoke_2gpu_try1` so the repo returned to the pre-run size envelope before the final 2-GPU 100-step attempt. Verified the workspace dropped back to `71G`, clearing the disk-growth guard for one more short-partition run.
**Tests run**: `rm -f runs/phase9_smoke_1gpu_100step_try1/checkpoints/step_000100.pt runs/phase9_smoke_2gpu_try1/checkpoints/step_000010.pt && du -sh /scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN` → `71G`
**Next**: Submit STEP 4 as a 2-GPU, 100-step AdamW DDP smoke run and evaluate whether its loss trend matches the 1-GPU 100-step behavior within noise.
**Decisions**: Removed only the large generated checkpoint artifacts, keeping the train logs and run directories in place for postmortem comparison across STEP 2 and STEP 3.

## 2026-04-13 00:20  Phase 9.13  STEP 4 passed and Phase 9 gate is complete

**What I did**: Ran the final 2-GPU, 100-step AdamW DDP smoke job and let it finish end-to-end. The run completed cleanly in `00:12:37`, kept peak rank-0 memory at `90.64 GB`, wrote `runs/phase9_smoke_2gpu_100step_try1/checkpoints/step_000100.pt`, and showed a late-run loss band of roughly `0.65-0.85`, which matches the 1-GPU 100-step behavior within normal noise (`1-GPU` ended at `0.7381`; `2-GPU` ended at `0.7625`).
**Tests run**: `sbatch --time=01:15:00 --export=ALL,RUN_NAME=phase9_smoke_2gpu_100step_try1,NUM_STEPS=100,SAVE_EVERY=100 slurm/smoke_10step_2gpu.sbatch` → job `76154` `COMPLETED`; `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/smoke/test_smoke_train_loop.py tests/integration/test_training_step_synthetic.py tests/integration/test_training_step_real_data.py tests/integration/test_wan_bev_decoder_forward.py tests/unit/test_wan_backbone_load.py -k 'not requires_gpu and not requires_wan_checkpoints' | tee bev_wan/tests/_logs/phase_9_tests.txt` → `13 passed, 1 deselected`
**Next**: Stop here and hand back the completed Phase 9 report; the next user-approved step would be Phase 10 / wider training follow-up, not more autonomous smoke debugging.
**Decisions**: Treated the recurring post-run disk growth as a reporting item rather than another blocker because Phase 9 itself is now complete; the repo is back up to `86G`, but that happened after the final gate run rather than in the middle of an incomplete step.

## 2026-04-13 00:20  Phase 10.0  DDP production entrypoints completed

**What I did**: Added the missing DDP scale-up entrypoints that sit between the validated smoke path and a real long run: `bev_wan/configs/wan14b_384x672.yaml`, `bev_wan/scripts/launch_training.sh`, and the new `slurm/train_ddp_8gpu.sbatch` / `slurm/train_ddp_multinode.sbatch` launchers. I also upgraded `bev_wan.training.train` to accept `--config` YAML input with CLI overrides, so the documented production-style `python -m bev_wan.training.train --config ...` and launcher-driven `torchrun` flows now exist instead of only the smoke-specific CLI.
**Tests run**: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/unit/test_train_config_loading.py tests/unit/test_launch_training_script.py tests/smoke/test_smoke_train_loop.py tests/integration/test_training_step_synthetic.py tests/integration/test_training_step_real_data.py -k 'not requires_gpu and not requires_wan_checkpoints' | tee bev_wan/tests/_logs/phase_10_ddp_tests.txt` → `8 passed in 23.00s`; `sbatch --test-only slurm/train_ddp_8gpu.sbatch` → scheduler accepted long-partition single-node DDP request; `sbatch --test-only slurm/train_ddp_multinode.sbatch` → scheduler accepted long-partition 2-node DDP request
**Next**: If the user wants to keep going, the next DDP-specific action is to submit the real 8-GPU single-node run using `bev_wan/scripts/launch_training.sh --launcher ddp-single-node ...`, then characterize throughput/checkpoint cadence before any FSDP work.
**Decisions**: Kept this round strictly to DDP productization and validation; I did not submit a real long training job yet because the new launchers were the missing implementation surface the user asked to finish first.
