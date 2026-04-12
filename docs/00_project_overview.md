# 00. Project Overview

## 1. Goal

Build a training and inference pipeline that takes 6 synchronized driving camera videos (and LiDAR at training time) and generates the 5 target camera videos from a single shared **BEV world state**, using **Wan2.1 14B** as the frozen video prior.

## 2. Inputs and Outputs

### Training time

**Inputs** (per sample):
- 6 camera video clips (T frames each, RGB)
- 6 LiDAR-projected depth maps (one per camera)
- 6 camera intrinsics (3×3 each)
- 6 camera extrinsics (4×4 each, sensor-to-vehicle)
- 1 text prompt (largely static)
- 1 LiDAR BEV occupancy/depth ground truth (for supervision)

**Outputs** (per sample):
- 5 predicted video clips (the 5 target cameras)
- Optionally: BEV depth prediction (for depth head supervision)

### Inference time (Teacher mode — all cameras available)

Same as training, outputs 5 decoded RGB videos.

### Inference time (Student mode — only front camera, future work)

- 1 front camera video
- 1 monocular depth (DepthCrafter)
- 1 ego pose estimate

Outputs 5 decoded RGB videos after a BEV completion step.

## 3. Camera Rig

```
             front (0)
          /     |     \
  front_left  front_right
    (1)            (2)
     |             |
  rear_left    rear_right
    (3)            (4)
          \     |     /
             rear (5)
```

| ID | Semantic | Sensor | FoV | Role at training |
|---|---|---|---|---|
| 0 | front | camera_front_wide_120fov_undistorted | 120° | source (observed context) |
| 1 | front_left | camera_cross_left_120fov_undistorted | 120° | target (GT supervision) |
| 2 | front_right | camera_cross_right_120fov_undistorted | 120° | target |
| 3 | rear_left | camera_rear_left_70fov_undistorted | 70° | target |
| 4 | rear_right | camera_rear_right_70fov_undistorted | 70° | target |
| 5 | rear | camera_rear_tele_30fov_undistorted | 30° | target |

**View graph** (for consistency loss):
```
E = {
    (front, front_left),
    (front, front_right),
    (front_left, rear_left),
    (front_right, rear_right),
    (rear_left, rear),
    (rear_right, rear),
}
```

## 4. Core Design Decisions

| # | Decision | Rationale |
|---|---|---|
| D1 | Wan2.1 14B as frozen backbone | Strongest open video prior at the time of writing; same DiT structure as CogVideoX so our conditioning pattern transfers |
| D2 | BEV grid: ±50m, 0.5m/cell → 200×200 | Covers ego's relevant neighborhood; matches existing BEV literature defaults |
| D3 | All 5 target views in one batch pass | Enables cross-view exchange layers; forces shared world state |
| D4 | Trainable = BEV modules + cross-conditioning + pose MLP | Keep backbone frozen to preserve video prior; train only the bridge |
| D5 | Flow Matching loss (Wan2.1 native) | Must match the pretrained backbone's training objective |
| D6 | 384×672 video resolution initially | Matches existing pipeline; upgrade to 480×832 later if needed |
| D7 | LiDAR used only for training supervision | Student mode at inference must work without LiDAR |
| D8 | umT5 text embeddings precomputed | umT5 is 11B params; we don't want it in the training loop memory |

## 5. Success Criteria

The implementation is complete when:

1. **Forward pass correctness**: one training step runs end-to-end with real data, no shape errors, finite loss values
2. **Backward pass correctness**: gradients reach all trainable modules and no frozen modules
3. **Smoke training**: 100-step run on 2 UUIDs with real Wan2.1 weights shows loss decrease
4. **Memory fit**: full-scale forward+backward fits on target hardware (see 03_training_pipeline.md)
5. **Validation decode**: one validation pass produces decoded RGB videos that are visually sensible (even if quality is low early on)
6. **Test coverage**: every module has a passing unit test; integration path has a passing smoke test
7. **Checkpoint roundtrip**: save → load → resume training produces identical loss on same batch

## 6. What This System Is NOT

- Not a from-scratch video generation model (we rely entirely on Wan2.1's prior)
- Not a new VAE (we use Wan-VAE as-is)
- Not a new text encoder (umT5 as-is)
- Not an autoregressive system (we denoise the full clip in parallel)
- Not a flow-matching research project (we use Wan2.1's native FlowMatchEulerDiscreteScheduler)
