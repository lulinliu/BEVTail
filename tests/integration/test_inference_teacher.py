from __future__ import annotations

from .test_training_step_synthetic import build_test_components


def test_inference_teacher_outputs_videos_in_unit_range(synthetic_batch, device):
    from bev_wan.inference.teacher import run_teacher_inference

    components = build_test_components(device)

    predicted = run_teacher_inference(
        components,
        synthetic_batch,
        num_inference_steps=4,
        guidance_scale=1.0,
    )

    assert predicted.shape == (1, 5, 3, 4, 96, 168)
    assert predicted.min().item() >= 0.0
    assert predicted.max().item() <= 1.0
