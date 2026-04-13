from __future__ import annotations

from types import SimpleNamespace


def test_freeze_policy_correct(device):
    from bev_wan.models.wan_backbone import MockWanTransformer
    from bev_wan.models.wan_bev_decoder import WanBEVDecoder
    from bev_wan.training.freeze import apply_freeze, verify_freeze

    wan_transformer = MockWanTransformer(
        num_blocks=4,
        dim=128,
        num_heads=4,
        head_dim=32,
        patch_size=(1, 1, 1),
    )
    decoder = WanBEVDecoder(
        wan_transformer,
        num_perceiver_blocks=2,
        num_exchange_blocks=1,
        perceiver_insert_every=2,
        exchange_insert_at=(3,),
    ).to(device)
    components = SimpleNamespace(
        wan_transformer=wan_transformer.to(device),
        wan_vae=SimpleNamespace(parameters=lambda: iter(())),
        wan_bev_decoder=decoder,
    )

    apply_freeze(components)
    verify_freeze(components)
