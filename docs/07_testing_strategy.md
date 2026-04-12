# 07. Testing Strategy

## 1. Test Layers

Three layers, each with a clear purpose:

```
┌────────────────────────────────────────────────────┐
│  Unit tests (tests/unit/)                          │
│  One module at a time                               │
│  Synthetic inputs, tiny dimensions                  │
│  Run in < 1 second each                            │
│  No GPU required for most (mark those that need)   │
└────────────────────────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────┐
│  Integration tests (tests/integration/)            │
│  Multiple modules composed                          │
│  Synthetic data OR 1 real UUID                      │
│  Run in 10-60 seconds                              │
│  GPU required                                       │
└────────────────────────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────┐
│  Smoke tests (tests/smoke/)                        │
│  Full pipeline, short run                           │
│  Real data, actual backprop                         │
│  Run in 5-30 minutes                               │
│  Single-GPU and multi-GPU variants                 │
└────────────────────────────────────────────────────┘
```

## 2. Shared Fixtures (`tests/conftest.py`)

```python
import pytest
import torch

@pytest.fixture(scope="session")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@pytest.fixture
def small_latent_shape():
    """Small latent for fast tests: B=1, T'=2, H/8=6, W/8=10."""
    return (1, 16, 2, 6, 10)

@pytest.fixture
def tiny_bev_shape():
    return (1, 2, 128, 50, 50)  # smaller BEV for speed

@pytest.fixture
def synthetic_batch(device):
    """A valid synthetic batch matching SixCamBEVDataset contract."""
    B, T = 1, 4
    H, W = 96, 168  # small for speed
    return {
        "all_frames":        torch.rand(B, 6, T, 3, H, W, device=device),
        "all_depths":        torch.rand(B, 6, T, 1, H, W, device=device) * 50,
        "all_intrinsics":    torch.eye(3).expand(B, 6, 3, 3).clone().to(device),
        "all_extrinsics":    torch.eye(4).expand(B, 6, 4, 4).clone().to(device),
        "target_frames":     torch.rand(B, 5, T, 3, H, W, device=device),
        "target_intrinsics": torch.eye(3).expand(B, 5, 3, 3).clone().to(device),
        "target_extrinsics": torch.eye(4).expand(B, 5, 4, 4).clone().to(device),
        "lidar_bev_gt":      torch.rand(B, T, 1, 200, 200, device=device),
        "text_emb":          torch.randn(B, 256, 4096, device=device, dtype=torch.bfloat16),
        "text_attention_mask": torch.ones(B, 256, device=device, dtype=torch.bool),
        "uuid":              ["test_uuid_0"],
    }

@pytest.fixture
def tiny_wan_backbone():
    """Build a tiny mock Wan transformer for speed-critical tests."""
    from bev_wan.models.wan_backbone import MockWanTransformer
    return MockWanTransformer(
        num_blocks=4, dim=128, num_heads=4, head_dim=32,
        patch_size=(1, 2, 2), latent_channels=16,
    )
```

## 3. Unit Tests Per Module

### `test_wan_backbone_load.py`

```python
def test_wan_backbone_loads_real(device):
    """Skipped if Wan checkpoints not present."""
    pytest.importorskip("safetensors")
    wan_path = Path("checkpoints/Wan2.1-T2V-14B")
    if not wan_path.exists():
        pytest.skip("Wan2.1 checkpoints not available")

    from bev_wan.models.wan_backbone import load_wan_transformer
    wan = load_wan_transformer(wan_path).to(device)

    # Verify param count
    total = sum(p.numel() for p in wan.parameters())
    assert 13e9 < total < 16e9, f"Expected ~14B params, got {total/1e9:.2f}B"

    # Verify all frozen
    for name, p in wan.named_parameters():
        assert not p.requires_grad, f"Param {name} not frozen"
```

### `test_wan_vae_roundtrip.py`

```python
def test_wan_vae_roundtrip(device):
    from bev_wan.models.wan_vae import WanVAEBridge
    vae_path = Path("checkpoints/Wan2.1-T2V-14B/Wan2.1_VAE.pth")
    if not vae_path.exists():
        pytest.skip()

    vae = WanVAEBridge(vae_path).to(device)

    video = torch.rand(1, 3, 8, 384, 672, device=device)
    with torch.no_grad():
        latent = vae.encode(video)
        assert latent.shape == (1, 16, 3, 48, 84), latent.shape
        reconstructed = vae.decode(latent)
        assert reconstructed.shape == video.shape

    mse = F.mse_loss(reconstructed, video)
    assert mse < 0.1, f"VAE roundtrip MSE too high: {mse}"
```

### `test_lss_encoder.py`

```python
def test_lss_basic_shape(device):
    from bev_wan.models.lss_encoder import LSSEncoder
    lss = LSSEncoder(in_channels=16, out_channels=64, bev_size=(200, 200)).to(device)

    B, N, T, C, H, W = 1, 6, 2, 16, 12, 21  # 384/32 = 12, 672/32 = 21
    cam_features = torch.randn(B, N, T, C, H, W, device=device)
    depths = torch.rand(B, N, T, 1, H, W, device=device) * 50
    intrinsics = torch.eye(3).expand(B, N, 3, 3).to(device)
    extrinsics = torch.eye(4).expand(B, N, 4, 4).to(device)

    out = lss(cam_features, depths, intrinsics, extrinsics)
    assert out.shape == (B, T, 64, 200, 200)

def test_lss_gradient_flow(device):
    """Assert gradients flow back to the learnable projection."""
    lss = LSSEncoder(in_channels=16, out_channels=64, bev_size=(200, 200)).to(device)
    # ... setup ...
    out = lss(cam_features, depths, intrinsics, extrinsics)
    loss = out.sum()
    loss.backward()
    assert any(p.grad is not None for p in lss.parameters())
```

### `test_frustum_sampler.py`

```python
def test_frustum_covers_full_image(device):
    """
    Critical test: verify that frustum sampler uses full image coordinates
    (not `0..grid_w-1`), per the bug fix in the original BEV design.
    """
    from bev_wan.models.frustum_sampler import FrustumSampler
    sampler = FrustumSampler().to(device)

    # Identity extrinsics (camera at origin, facing +z)
    # Pinhole intrinsics with cx, cy at image center
    H, W = 384, 672
    K = torch.tensor([
        [500., 0., W/2],
        [0., 500., H/2],
        [0., 0., 1.],
    ]).expand(1, 3, 3).to(device)
    E = torch.eye(4).expand(1, 4, 4).to(device)

    # Use a BEV where each cell's feature is its xy location
    B, T = 1, 2
    bev = torch.zeros(B, T, 128, 200, 200, device=device)
    # Mark a "line in front of camera" at BEV y=100..150
    bev[:, :, 0, 100:150, 100] = 1.0

    tokens = sampler(bev, K, E, image_size=(H, W))
    # Expected: some tokens should have channel 0 active (they sampled the line)
    assert (tokens[:, :, :, 0] > 0.5).any(), "Frustum did not sample the line in front"

def test_frustum_output_shape(device):
    from bev_wan.models.frustum_sampler import FrustumSampler
    sampler = FrustumSampler().to(device)
    bev = torch.randn(2, 3, 128, 200, 200, device=device)
    K = torch.eye(3).expand(2, 3, 3).to(device)
    E = torch.eye(4).expand(2, 4, 4).to(device)
    tokens = sampler(bev, K, E, image_size=(384, 672))
    assert tokens.shape == (2, 3, 30 * 45, 128)
```

### `test_perceiver_ca.py`

```python
def test_perceiver_ca_shape(device):
    from bev_wan.models.perceiver_ca import PerceiverCrossAttention

    # Use smaller dims for speed
    pca = PerceiverCrossAttention(dim=128, num_heads=4, head_dim=32,
                                   cross_kv_dim=128).to(device)

    hidden = torch.randn(5, 100, 128, device=device)
    bev_tokens = torch.randn(5, 3, 50, 128, device=device)

    out = pca(hidden, bev_tokens)
    assert out.shape == hidden.shape

def test_perceiver_ca_gradient_flow(device):
    pca = PerceiverCrossAttention(dim=128, num_heads=4, head_dim=32).to(device)
    hidden = torch.randn(5, 100, 128, device=device, requires_grad=True)
    bev = torch.randn(5, 3, 50, 128, device=device, requires_grad=True)

    out = pca(hidden, bev)
    loss = out.sum()
    loss.backward()

    assert hidden.grad is not None
    assert bev.grad is not None
    assert any(p.grad is not None for p in pca.parameters())
```

### `test_cross_view_exchange.py`

```python
def test_exchange_preserves_shape(device):
    from bev_wan.models.cross_view_exchange import CrossViewExchange
    exc = CrossViewExchange(dim=128, num_summary_tokens=16, num_heads=4).to(device)

    hidden = torch.randn(5, 200, 128, device=device)  # B*5 = 5 means B=1
    out = exc(hidden, num_views=5)
    assert out.shape == hidden.shape

def test_exchange_mixes_views(device):
    """Verify that output of view 0 depends on inputs of other views."""
    from bev_wan.models.cross_view_exchange import CrossViewExchange
    exc = CrossViewExchange(dim=128).to(device)

    B, S, D = 1, 100, 128
    hidden_a = torch.randn(5 * B, S, D, device=device)
    hidden_b = hidden_a.clone()
    # Modify only view 3
    hidden_b[3] += torch.randn(S, D, device=device)

    out_a = exc(hidden_a)
    out_b = exc(hidden_b)

    # View 0 output should differ between a and b (cross-view influence)
    assert not torch.allclose(out_a[0], out_b[0])
```

### `test_flow_match_loss.py`

```python
def test_flow_match_loss_zero_at_perfect_prediction(device):
    from bev_wan.training.losses.flow_match import compute_flow_matching_loss

    target = torch.randn(5, 16, 3, 48, 84, device=device)
    pred = target.clone()

    loss = compute_flow_matching_loss(pred, target)
    assert loss.item() < 1e-6

def test_flow_match_loss_finite_gradient(device):
    from bev_wan.training.losses.flow_match import compute_flow_matching_loss

    pred = torch.randn(5, 16, 3, 48, 84, device=device, requires_grad=True)
    target = torch.randn(5, 16, 3, 48, 84, device=device)

    loss = compute_flow_matching_loss(pred, target)
    loss.backward()
    assert torch.isfinite(pred.grad).all()
```

### `test_freeze_policy.py`

```python
def test_freeze_policy_correct(synthetic_batch, tiny_wan_backbone, device):
    from bev_wan.models.wan_bev_decoder import WanBEVDecoder
    from bev_wan.training.freeze import verify_freeze

    decoder = WanBEVDecoder(tiny_wan_backbone).to(device)

    verify_freeze({"wan_transformer": tiny_wan_backbone, "wan_bev_decoder": decoder})
    # Test should pass without assertion errors
```

## 4. Integration Tests

### `test_wan_bev_decoder_forward.py`

```python
def test_decoder_forward_synthetic(tiny_wan_backbone, device):
    """Full decoder forward with synthetic inputs on tiny Wan model."""
    from bev_wan.models.wan_bev_decoder import WanBEVDecoder
    decoder = WanBEVDecoder(tiny_wan_backbone).to(device)

    B5, T, Hl, Wl = 5, 3, 12, 21  # tiny
    noisy = torch.randn(B5, 16, T, Hl, Wl, device=device, dtype=torch.bfloat16)
    t = torch.rand(B5, device=device)
    text = torch.randn(B5, 256, 4096, device=device, dtype=torch.bfloat16)
    mask = torch.ones(B5, 256, device=device, dtype=torch.bool)
    bev = torch.randn(B5, T, 1350, 128, device=device, dtype=torch.bfloat16)
    pose = torch.randn(B5, 25, device=device)

    pred = decoder(noisy, t, text, mask, bev, pose)
    assert pred.shape == noisy.shape

def test_decoder_gradient_flow(tiny_wan_backbone, device):
    """Verify gradients reach trainable modules and NOT frozen ones."""
    decoder = WanBEVDecoder(tiny_wan_backbone).to(device)
    # Freeze Wan backbone
    for p in tiny_wan_backbone.parameters():
        p.requires_grad = False

    # ... forward ...
    loss = pred.sum()
    loss.backward()

    # Assert no gradient on Wan
    for name, p in tiny_wan_backbone.named_parameters():
        assert p.grad is None or p.grad.abs().sum() < 1e-9, \
            f"Wan param {name} has gradient, should be frozen"

    # Assert gradient on perceiver
    has_perc_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                        for p in decoder.perceiver_blocks.parameters())
    assert has_perc_grad
```

### `test_training_step_synthetic.py`

```python
def test_training_step_decreases_loss(synthetic_batch, tiny_wan_backbone, device):
    """Run 3 steps, verify loss decreases or stays finite."""
    from bev_wan.training.forward import training_step
    # ... build components with tiny_wan_backbone ...

    optimizer = torch.optim.AdamW(trainable_params, lr=1e-3)
    losses = []
    for _ in range(3):
        optimizer.zero_grad()
        loss_dict = training_step(synthetic_batch, components, scheduler, loss_weights)
        loss_dict["loss"].backward()
        optimizer.step()
        losses.append(loss_dict["loss"].item())

    # At least one of the last two losses should be lower than the first
    assert any(l < losses[0] for l in losses[1:]), f"Loss did not decrease: {losses}"
    assert all(torch.isfinite(torch.tensor(l)) for l in losses)
```

### `test_training_step_real_data.py`

```python
@pytest.mark.requires_real_data
def test_real_data_one_step(device):
    """Load 1 real UUID, run 1 training step, verify finite loss."""
    from bev_wan.training.dataset import SixCamBEVDataset
    from bev_wan.training.collate import collate_6cam_wan
    # ...
    dataset = SixCamBEVDataset(config=config)
    batch = collate_6cam_wan([dataset[0]])

    # move to GPU, run training_step
    loss_dict = training_step(batch, components, scheduler, loss_weights)
    assert torch.isfinite(loss_dict["loss"])
```

### `test_checkpoint_roundtrip.py`

```python
def test_checkpoint_save_load_resume(tmp_path, synthetic_batch, device):
    """Train 5 steps, save, reload, train 5 more. Verify bitwise equality."""
    # First run
    components_a = build_components(...)
    optimizer_a = build_optimizer(components_a)

    for _ in range(5):
        run_step(synthetic_batch, components_a, optimizer_a)
    save_checkpoint(components_a, optimizer_a, step=5, output_dir=tmp_path)
    losses_a = [run_step(synthetic_batch, components_a, optimizer_a) for _ in range(5)]

    # Second run: load, continue
    components_b = build_components(...)
    optimizer_b = build_optimizer(components_b)
    load_checkpoint(tmp_path / "checkpoints/step_000005.pt", components_b, optimizer_b)

    losses_b = [run_step(synthetic_batch, components_b, optimizer_b) for _ in range(5)]

    for la, lb in zip(losses_a, losses_b):
        assert abs(la - lb) < 1e-4, f"Loss divergence after resume: {la} vs {lb}"
```

## 5. Smoke Tests

### `test_smoke_100_steps.py`

```python
@pytest.mark.slow
@pytest.mark.requires_gpu
@pytest.mark.requires_real_data
def test_smoke_100_steps(tmp_path):
    """
    Full-stack 100-step run on 2 UUIDs, 1 GPU.
    Verifies the whole pipeline works without crashing.
    """
    config = SmokeConfig(
        data_root="...",
        max_items=2,
        num_steps=100,
        save_every=50,
        preview_every=50,
        output_dir=tmp_path,
    )
    run_training(config)

    # Assert checkpoint was saved
    assert (tmp_path / "checkpoints" / "step_000050.pt").exists()
    # Assert preview was saved
    assert any(tmp_path.glob("previews/step_*.mp4"))

    # Assert loss log shows decrease (smoothed)
    log = read_log(tmp_path / "train_log.jsonl")
    early_avg = mean(e["loss"] for e in log[:10])
    late_avg = mean(e["loss"] for e in log[-10:])
    assert late_avg < early_avg, f"No loss decrease: {early_avg} → {late_avg}"
```

## 6. Test Markers

Define in `pyproject.toml` or `setup.cfg`:

```ini
[tool.pytest.ini_options]
markers = [
    "requires_gpu: test requires a CUDA GPU",
    "requires_real_data: test requires real dataset at /scratch/.../data_ft/",
    "requires_wan_checkpoints: test requires Wan2.1 checkpoints",
    "slow: test takes more than 1 minute",
]
```

Run in CI:
- Fast tests (default): exclude `slow`, `requires_real_data`, `requires_wan_checkpoints`
- Full tests: include all, run on dedicated GPU node with data access

## 7. Coverage Requirements

| Phase | Required coverage |
|---|---|
| 1 | All public methods of frozen wrappers |
| 2 | Every BEV module: shape + grad test |
| 3 | Every conditioning module: shape + grad test |
| 4 | Full decoder: forward + grad flow + freeze |
| 5 | Dataset: shape + 1 real UUID load |
| 6 | Every loss: value correctness + grad finiteness |
| 7 | Training step: synthetic + 1 real UUID + checkpoint roundtrip |
| 8 | Inference: shape + range |
| 9 | Smoke: 100-step loss decrease |

## 8. Debugging Checklist

When a test fails, run through this checklist:

1. **Shapes**: print `{name}.shape` for every intermediate tensor
2. **Dtypes**: confirm fp32 where expected (geometry, loss), bf16 where expected (compute)
3. **Device**: all tensors on same device
4. **NaN/inf**: add `assert torch.isfinite(x).all()` at boundaries
5. **Grad flow**: `assert any(p.grad is not None and p.grad.sum() != 0 for p in ...)`
6. **Freeze**: `assert all(p.requires_grad == expected for p in module.parameters())`
7. **Scaling**: VAE outputs pre/post-scaling, latents unnormalized vs normalized
