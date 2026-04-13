from __future__ import annotations


def _freeze_module(module) -> None:
    if module is None or not hasattr(module, "parameters"):
        return
    for parameter in module.parameters():
        parameter.requires_grad = False
    if hasattr(module, "eval"):
        module.eval()


def apply_freeze(components) -> None:
    _freeze_module(getattr(components, "wan_vae", None))
    wan_transformer = getattr(components, "wan_transformer", None)
    if wan_transformer is None and hasattr(getattr(components, "wan_bev_decoder", None), "wan"):
        wan_transformer = components.wan_bev_decoder.wan
    _freeze_module(wan_transformer)


def verify_freeze(components) -> None:
    wan_transformer = getattr(components, "wan_transformer", None)
    if wan_transformer is None and hasattr(getattr(components, "wan_bev_decoder", None), "wan"):
        wan_transformer = components.wan_bev_decoder.wan
    for name, module in (
        ("wan_vae", getattr(components, "wan_vae", None)),
        ("wan_transformer", wan_transformer),
    ):
        if module is None or not hasattr(module, "named_parameters"):
            continue
        for param_name, parameter in module.named_parameters():
            assert not parameter.requires_grad, f"{name}.{param_name} should be frozen"

    trainable_modules = [
        getattr(components, "bev_encoder", None),
        getattr(components, "bev_depth_head", None),
        getattr(components, "frustum_sampler", None),
        getattr(components, "bev_projector", None),
        getattr(components, "wan_bev_decoder", None),
    ]
    has_trainable = False
    for module in trainable_modules:
        if module is None or not hasattr(module, "parameters"):
            continue
        if any(parameter.requires_grad for parameter in module.parameters()):
            has_trainable = True
            break
    assert has_trainable, "expected at least one trainable module after freeze policy"
