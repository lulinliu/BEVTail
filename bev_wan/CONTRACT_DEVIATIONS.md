# Contract Deviations

## 2026-04-12 18:20  Phase 1  Official Wan checkpoint loading

- **Doc section**: `docs/modules/vae_and_text.md`, `docs/modules/wan_backbone.md`
- **Doc said**: Load Wan-VAE / Wan backbone / umT5 through Hugging Face style `from_pretrained(...)` APIs.
- **Actual implementation**: Load the backbone with official `WanModel.from_pretrained(checkpoint_dir)`, the VAE with official `wan.modules.vae.WanVAE`, and umT5 with official `wan.modules.t5.T5EncoderModel` using the downloaded `.pth` weights and tokenizer folder.
- **Why**: The official checkpoints downloaded for this repo are native Wan artifacts (`Wan2.1_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`, sharded transformer safetensors), and the official Wan2.1 code already knows how to load them.
- **Reversible**: Yes. If we later standardize on diffusers-native Wan loaders with matching checkpoints, these wrappers can be swapped behind the same BEV_WAN interfaces.

## 2026-04-12 18:20  Phase 1  Checkpoint verification with sharded transformer weights

- **Doc section**: `docs/06_implementation_plan.md` Phase 0 acceptance, `docs/05_repository_layout.md` downloadable checkpoints
- **Doc said**: Expect `diffusion_pytorch_model.safetensors` as a single file.
- **Actual implementation**: Accept either the single-file transformer weights or the official Hugging Face sharded layout (`diffusion_pytorch_model.safetensors.index.json` plus `diffusion_pytorch_model-*.safetensors`).
- **Why**: The official current Wan2.1-T2V-14B download uses sharded safetensors.
- **Reversible**: Yes. The verifier can be simplified if the project standardizes on one packaging format later.

## 2026-04-12 19:35  Phase 6  Resolved ambiguous `all_views` ordering for view-graph loss

- **Doc section**: `docs/modules/losses.md` vs `docs/03_training_pipeline.md`
- **Doc said**: `docs/modules/losses.md` described `all_views` as `(B, 6, 3, T, H, W)` and indexed `all_views[b, i, :, t]`, while `docs/03_training_pipeline.md` passed `full_views` as `(B, 6, T, 3, H, W)`.
- **Actual implementation**: Treat `all_views` canonically as `(B, 6, T, 3, H, W)` and index per-frame RGB as `all_views[b, i, t]`.
- **Why**: The user confirmed `T` before `C` is the intended contract and that the module doc was the outlier.
- **Reversible**: Yes. This is only a local resolution note; if future docs standardize differently, the loss wrapper can adapt, but we are matching the user-confirmed pipeline contract now.

## 2026-04-12 20:18  Phase 9  Distributed smoke path uses DDP before any FSDP sharding

- **Doc section**: `docs/06_implementation_plan.md` Phase 7.5, `docs/05_repository_layout.md` `training/distributed.py`
- **Doc said**: `training/distributed.py` should provide the FSDP setup for training.
- **Actual implementation**: The initial smoke path wraps trainable modules with `DistributedDataParallel` and leaves FSDP unimplemented for now.
- **Why**: The user-approved Phase 9 ladder explicitly asks for 1-GPU verification first and then a 2-GPU DDP verification pass. DDP is the shortest safe path to validate gradient synchronization and checkpointing on short jobs before introducing FSDP complexity.
- **Reversible**: Yes. `training/distributed.py` is isolated and can be upgraded to FSDP wrapping later without changing module contracts.

## 2026-04-12 20:18  Phase 9  Preview hook currently saves tensors instead of MP4 videos

- **Doc section**: `docs/05_repository_layout.md`, `docs/03_training_pipeline.md`
- **Doc said**: `training/preview.py` should generate preview videos during training.
- **Actual implementation**: The preview hook is a lightweight placeholder that saves preview tensors to disk when enabled; the smoke configs currently disable preview generation entirely.
- **Why**: Phase 9 smoke gates focus on forward/backward stability, memory, DDP synchronization, and checkpointing. Deferring video serialization keeps the short-partition jobs simpler while the real training path is being validated.
- **Reversible**: Yes. The preview hook can be swapped to MP4 writing later without affecting the training step or checkpoint contracts.
