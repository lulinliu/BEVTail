from __future__ import annotations

from types import SimpleNamespace

import torch


def test_decoder_forward_synthetic(device):
    from bev_wan.models.wan_backbone import MockWanTransformer
    from bev_wan.models.wan_bev_decoder import WanBEVDecoder

    wan = MockWanTransformer(num_blocks=4, dim=128, num_heads=4, head_dim=32, patch_size=(1, 2, 2)).to(device)
    decoder = WanBEVDecoder(
        wan,
        num_perceiver_blocks=2,
        num_exchange_blocks=1,
        perceiver_insert_every=2,
        exchange_insert_at=(3,),
    ).to(device)

    noisy = torch.randn(5, 16, 3, 12, 20, device=device)
    timesteps = torch.rand(5, device=device)
    text = torch.randn(5, 16, 4096, device=device)
    mask = torch.ones(5, 16, device=device, dtype=torch.bool)
    bev = torch.randn(5, 3, 12, 128, device=device)
    pose = torch.randn(5, 25, device=device)

    pred = decoder(noisy, timesteps, text, mask, bev, pose)

    assert pred.shape == noisy.shape


def test_decoder_gradient_flow(device):
    from bev_wan.models.wan_backbone import MockWanTransformer
    from bev_wan.models.wan_bev_decoder import WanBEVDecoder

    wan = MockWanTransformer(num_blocks=4, dim=128, num_heads=4, head_dim=32, patch_size=(1, 2, 2)).to(device)
    for param in wan.parameters():
        param.requires_grad = False

    decoder = WanBEVDecoder(
        wan,
        num_perceiver_blocks=2,
        num_exchange_blocks=1,
        perceiver_insert_every=2,
        exchange_insert_at=(3,),
    ).to(device)

    noisy = torch.randn(5, 16, 3, 12, 20, device=device)
    timesteps = torch.rand(5, device=device)
    text = torch.randn(5, 16, 4096, device=device)
    mask = torch.ones(5, 16, device=device, dtype=torch.bool)
    bev = torch.randn(5, 3, 12, 128, device=device)
    pose = torch.randn(5, 25, device=device)

    pred = decoder(noisy, timesteps, text, mask, bev, pose)
    pred.sum().backward()

    assert any(param.grad is not None for param in decoder.perceiver_blocks.parameters())
    assert any(param.grad is not None for param in decoder.exchange_blocks.parameters())
    assert any(param.grad is not None for param in decoder.pose_mlp.parameters())
    assert all(param.grad is None for param in wan.parameters())


def test_decoder_supports_multiple_temporal_lengths(device):
    from bev_wan.models.wan_backbone import MockWanTransformer
    from bev_wan.models.wan_bev_decoder import WanBEVDecoder

    wan = MockWanTransformer(num_blocks=4, dim=128, num_heads=4, head_dim=32, patch_size=(1, 2, 2)).to(device)
    decoder = WanBEVDecoder(
        wan,
        num_perceiver_blocks=2,
        num_exchange_blocks=1,
        perceiver_insert_every=2,
        exchange_insert_at=(3,),
    ).to(device)

    for t_prime in (2, 3):
        noisy = torch.randn(5, 16, t_prime, 12, 20, device=device)
        timesteps = torch.rand(5, device=device)
        text = torch.randn(5, 16, 4096, device=device)
        mask = torch.ones(5, 16, device=device, dtype=torch.bool)
        bev = torch.randn(5, t_prime, 12, 128, device=device)
        pose = torch.randn(5, 25, device=device)
        pred = decoder(noisy, timesteps, text, mask, bev, pose)
        assert pred.shape == noisy.shape


def test_decoder_init_supports_official_wan_config_field_names(device):
    from bev_wan.models.wan_backbone import MockWanTransformer
    from bev_wan.models.wan_bev_decoder import WanBEVDecoder

    wan = MockWanTransformer(num_blocks=4, dim=128, num_heads=4, head_dim=32, patch_size=(1, 2, 2)).to(device)
    wan.config = SimpleNamespace(num_heads=4, attention_head_dim=32)

    decoder = WanBEVDecoder(
        wan,
        num_perceiver_blocks=2,
        num_exchange_blocks=1,
        perceiver_insert_every=2,
        exchange_insert_at=(3,),
    ).to(device)

    pose_out = decoder.pose_mlp(torch.zeros(1, 25, device=device))
    assert pose_out.shape == (1, 128)


def test_decoder_init_derives_head_dim_when_config_omits_it(device):
    from bev_wan.models.wan_backbone import MockWanTransformer
    from bev_wan.models.wan_bev_decoder import WanBEVDecoder

    wan = MockWanTransformer(num_blocks=4, dim=128, num_heads=4, head_dim=32, patch_size=(1, 2, 2)).to(device)
    wan.config = SimpleNamespace(num_heads=4)

    decoder = WanBEVDecoder(
        wan,
        num_perceiver_blocks=2,
        num_exchange_blocks=1,
        perceiver_insert_every=2,
        exchange_insert_at=(3,),
    ).to(device)

    assert decoder.perceiver_blocks[0].head_dim == 32


def test_prepare_time_matches_official_fp32_contract(device):
    from bev_wan.models.wan_backbone import MockWanTransformer
    from bev_wan.models.wan_bev_decoder import WanBEVDecoder

    wan = MockWanTransformer(num_blocks=4, dim=128, num_heads=4, head_dim=32, patch_size=(1, 2, 2)).to(
        device=device,
        dtype=torch.bfloat16,
    )
    decoder = WanBEVDecoder(
        wan,
        num_perceiver_blocks=2,
        num_exchange_blocks=1,
        perceiver_insert_every=2,
        exchange_insert_at=(3,),
    ).to(device)

    e, e0 = decoder._prepare_time(torch.rand(2, device=device))

    assert e.dtype == torch.float32
    assert e0.dtype == torch.float32


def test_decoder_forward_with_gradient_checkpointing_enabled(device):
    from bev_wan.models.wan_backbone import MockWanTransformer
    from bev_wan.models.wan_bev_decoder import WanBEVDecoder

    wan = MockWanTransformer(num_blocks=4, dim=128, num_heads=4, head_dim=32, patch_size=(1, 2, 2)).to(device)
    decoder = WanBEVDecoder(
        wan,
        num_perceiver_blocks=2,
        num_exchange_blocks=1,
        perceiver_insert_every=2,
        exchange_insert_at=(3,),
    ).to(device)
    decoder.enable_gradient_checkpointing()
    decoder.train()

    noisy = torch.randn(5, 16, 3, 12, 20, device=device, requires_grad=True)
    timesteps = torch.rand(5, device=device)
    text = torch.randn(5, 16, 4096, device=device)
    mask = torch.ones(5, 16, device=device, dtype=torch.bool)
    bev = torch.randn(5, 3, 12, 128, device=device)
    pose = torch.randn(5, 25, device=device)

    pred = decoder(noisy, timesteps, text, mask, bev, pose)

    assert pred.shape == noisy.shape
