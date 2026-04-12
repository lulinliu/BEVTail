from pathlib import Path


def test_bev_wan_package_imports():
    import bev_wan

    assert bev_wan.__all__ == ["__version__"]


def test_verify_checkpoints_inspects_expected_wan_dims(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints" / "Wan2.1-T2V-14B"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "config.json").write_text("{}\n", encoding="utf-8")
    (checkpoint_dir / "diffusion_pytorch_model.safetensors.index.json").write_text("{}\n", encoding="utf-8")
    (checkpoint_dir / "diffusion_pytorch_model-00001-of-00002.safetensors").write_bytes(b"")
    (checkpoint_dir / "diffusion_pytorch_model-00002-of-00002.safetensors").write_bytes(b"")
    (checkpoint_dir / "Wan2.1_VAE.pth").write_bytes(b"")
    (checkpoint_dir / "models_t5_umt5-xxl-enc-bf16.pth").write_bytes(b"")

    from bev_wan.scripts.verify_checkpoints import inspect_checkpoint_dir

    summary = inspect_checkpoint_dir(checkpoint_dir)

    assert summary.checkpoint_dir == checkpoint_dir
    assert summary.transformer_dim == 5120
    assert summary.transformer_layers == 40
    assert summary.transformer_heads == 40
    assert summary.patch_size == (1, 2, 2)
    assert summary.vae_stride == (4, 8, 8)
    assert summary.vae_channels == 16
    assert summary.text_dim == 4096
    assert summary.required_files == {
        "config.json": checkpoint_dir / "config.json",
        "diffusion_pytorch_model.safetensors.index.json": checkpoint_dir / "diffusion_pytorch_model.safetensors.index.json",
        "diffusion_shards": [
            checkpoint_dir / "diffusion_pytorch_model-00001-of-00002.safetensors",
            checkpoint_dir / "diffusion_pytorch_model-00002-of-00002.safetensors",
        ],
        "Wan2.1_VAE.pth": checkpoint_dir / "Wan2.1_VAE.pth",
        "models_t5_umt5-xxl-enc-bf16.pth": checkpoint_dir / "models_t5_umt5-xxl-enc-bf16.pth",
    }


def test_verify_checkpoints_requires_expected_files(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints" / "Wan2.1-T2V-14B"
    checkpoint_dir.mkdir(parents=True)

    from bev_wan.scripts.verify_checkpoints import inspect_checkpoint_dir

    try:
        inspect_checkpoint_dir(checkpoint_dir)
    except FileNotFoundError as exc:
        assert "config.json" in str(exc)
    else:
        raise AssertionError("inspect_checkpoint_dir should fail when files are missing")
