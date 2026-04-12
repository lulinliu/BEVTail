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

