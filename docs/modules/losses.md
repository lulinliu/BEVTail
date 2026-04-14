# Module Spec: Losses (Flow Match, BEV Depth, View Graph)

**Files**:
- `bev_wan/training/losses/flow_match.py`
- `bev_wan/training/losses/depth_bev.py`
- `bev_wan/training/losses/view_graph.py`

## 1. Flow Matching Loss

### Purpose

Match Wan2.1's native training objective. Flow Matching trains the model to predict the **velocity** `v = noise - x_0` given a linearly interpolated noisy sample.

### Contract

```python
def add_flow_matching_noise(
    target_latents: Tensor,   # (N, 16, T', H/8, W/8)
    sigmas: Tensor,            # (N,) in [0, 1]
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Returns:
        noisy_latents, noise, velocity_target
    """

def compute_flow_matching_loss(
    velocity_pred: Tensor,      # (N, 16, T', H/8, W/8)
    velocity_target: Tensor,
    weights: Tensor | None = None,  # optional per-sample weighting
) -> Tensor:                    # scalar loss
```

### Implementation

```python
import torch
import torch.nn.functional as F


def add_flow_matching_noise(target_latents, sigmas):
    """
    Flow Matching forward: x_t = (1 - sigma) * x_0 + sigma * noise
    Velocity target: v = noise - x_0
    """
    noise = torch.randn_like(target_latents)
    # broadcast sigmas to all spatial/temporal dims
    s = sigmas.view(-1, 1, 1, 1, 1)
    noisy = (1.0 - s) * target_latents + s * noise
    velocity = noise - target_latents
    return noisy, noise, velocity


def compute_flow_matching_loss(velocity_pred, velocity_target, weights=None):
    """
    Standard MSE on velocity. Optional per-sample weighting matches
    Wan2.1's `loss_weights_fm` schedule (a function of sigma).
    """
    loss = F.mse_loss(velocity_pred.float(), velocity_target.float(), reduction="none")
    # loss shape: (N, 16, T', H/8, W/8)
    loss = loss.mean(dim=[1, 2, 3, 4])  # per-sample mean → (N,)

    if weights is not None:
        loss = loss * weights

    return loss.mean()


def fm_loss_weight(sigma: Tensor) -> Tensor:
    """
    Wan2.1 uses `w(t) = 1` by default. Some variants use emphasis on middle
    timesteps: `w(t) = 1 / (1 - t + eps)` or similar.
    Start with uniform weight = 1.
    """
    return torch.ones_like(sigma)
```

### Scheduler-Sigma Mapping

Wan2.1's `FlowMatchEulerDiscreteScheduler` uses a "shift" parameter (default 5.0 for Wan14B) that skews the sigma distribution. Sampling uniform `t ~ U[0, 1]` and converting:

```python
shift = 5.0  # Wan-14B default

def sample_sigma(n, device, shift=5.0):
    t = torch.rand(n, device=device)
    # Apply shift: sigma = shift * t / (1 + (shift - 1) * t)
    sigma = (shift * t) / (1 + (shift - 1) * t)
    return sigma
```

For simplicity, we can also use the diffusers scheduler directly:

```python
from diffusers import FlowMatchEulerDiscreteScheduler
scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
timesteps = scheduler.sample_timesteps_for_training(n)  # helper if available
sigmas = scheduler.sigmas[timesteps]
```

## 2. BEV Depth Loss

### Purpose

Supervise the BEV depth head using LiDAR ground truth projected to BEV.

### Contract

```python
def compute_bev_depth_loss(
    depth_pred: Tensor,     # (B, T', 1, 200, 200) — output of BEVDepthHead
    depth_gt: Tensor,       # (B, T, 1, 200, 200)  — LiDAR-projected max height per cell
    subsample_t: bool = True,  # whether to take every 4th frame of GT
) -> Tensor:                # scalar
```

### Implementation

```python
import torch
import torch.nn.functional as F


def compute_bev_depth_loss(depth_pred, depth_gt, subsample_t=True):
    """
    Masked L1 loss over BEV cells with LiDAR returns.
    """
    # Align temporal dim
    if subsample_t:
        # GT is at T, pred is at T' = (T-1)//4 + 1
        # Take every 4th frame of GT (causal alignment with Wan-VAE)
        # Example for T=8, T'=3: take GT[0], GT[4], GT[7] (or similar)
        T = depth_gt.shape[1]
        Tprime = depth_pred.shape[1]
        # Simple strategy: pick equally spaced frames
        indices = torch.linspace(0, T - 1, Tprime).long()
        depth_gt = depth_gt[:, indices]

    # Mask: only supervise where LiDAR returned a point
    mask = (depth_gt > 0).float()   # (B, T', 1, 200, 200)

    diff = (depth_pred - depth_gt).abs()
    loss = (diff * mask).sum() / (mask.sum() + 1e-6)
    return loss
```

### Building LiDAR BEV GT (offline)

This is a data-preparation step, not a model step. See `scripts/build_lidar_bev_cache.py`:

```python
def project_lidar_to_bev(lidar_points, bev_range=50.0, bev_resolution=0.5):
    """
    Args:
        lidar_points: (N, 3) in ego coordinates
    Returns:
        bev: (1, 200, 200) with max z (height) per cell, 0 if no points
    """
    bev_size = int(2 * bev_range / bev_resolution)
    bev = np.zeros((bev_size, bev_size), dtype=np.float32)

    x_idx = np.floor((lidar_points[:, 0] + bev_range) / bev_resolution).astype(int)
    y_idx = np.floor((lidar_points[:, 1] + bev_range) / bev_resolution).astype(int)
    z = lidar_points[:, 2]

    valid = (x_idx >= 0) & (x_idx < bev_size) & (y_idx >= 0) & (y_idx < bev_size)
    x_idx, y_idx, z = x_idx[valid], y_idx[valid], z[valid]

    # Max pool per cell
    np.maximum.at(bev, (y_idx, x_idx), z)
    return bev[None]   # (1, 200, 200)
```

### Alternative: Occupancy loss

Instead of max height, use binary occupancy:

```python
occupancy_gt = (depth_gt > 0).float()
depth_pred_prob = torch.sigmoid(depth_pred)   # change head to produce logits
loss = F.binary_cross_entropy(depth_pred_prob, occupancy_gt)
```

Both are reasonable. Max-height captures more 3D info; occupancy is more stable early in training. Start with occupancy, upgrade if BEV features look weak.

## 3. View Graph Loss

### Purpose

Enforce RGB consistency between adjacent cameras at pixels that correspond via BEV. Ensures that a car seen by both front_left and front cameras is rendered consistently.

### Contract

```python
def compute_view_graph_loss(
    all_views: Tensor,       # (B, 6, T, 3, H, W) — all 6 views (1 GT source + 5 decoded)
                              # Convention: (B, N, T, C, H, W) matches 02_data_contracts.md
    cam_intrinsics: Tensor,  # (B, 6, 3, 3)
    cam_extrinsics: Tensor,  # (B, 6, 4, 4)
    edges: list[tuple[int, int]],  # camera id pairs
    min_overlap_cells: int = 100,
    image_size: tuple[int, int] = (384, 672),
    bev_params: dict = None,
) -> Tensor:                 # scalar
```

### Algorithm

For each edge `(i, j)`:

1. **Build frustum masks in BEV**: for each of the two cameras, compute which BEV cells are visible
2. **Intersect**: `overlap = M_i AND M_j`
3. **If |overlap| < min_overlap_cells**: skip this edge
4. **For each BEV cell in overlap**:
   - Pick its center 3D point (at some canonical depth)
   - Project to camera i image → (u_i, v_i)
   - Project to camera j image → (u_j, v_j)
5. **Sample RGB** at these pixel locations from both views
6. **L1 loss**: `| RGB_i - RGB_j |`

### Implementation Sketch

```python
def compute_view_graph_loss(all_views, cam_intrinsics, cam_extrinsics,
                             edges, min_overlap_cells=100,
                             image_size=(384, 672), bev_range=50.0, bev_resolution=0.5):
    B, N, T, _, H, W = all_views.shape
    device = all_views.device
    total_loss = torch.tensor(0.0, device=device)
    count = 0

    for (i, j) in edges:
        # Build frustum masks for cameras i and j
        mask_i = build_frustum_bev_mask(cam_intrinsics[:, i], cam_extrinsics[:, i],
                                          image_size, bev_range, bev_resolution)
        # (B, 200, 200) boolean
        mask_j = build_frustum_bev_mask(cam_intrinsics[:, j], cam_extrinsics[:, j],
                                          image_size, bev_range, bev_resolution)

        overlap = mask_i & mask_j  # (B, 200, 200)

        # Process each batch independently (overlap can differ)
        for b in range(B):
            if overlap[b].sum() < min_overlap_cells:
                continue

            cells_yx = overlap[b].nonzero(as_tuple=False)  # (M, 2) [y, x]
            # Convert BEV cells to 3D ego (at canonical z = 0, ego frame is ground)
            bev_x_m = cells_yx[:, 1] * bev_resolution - bev_range
            bev_y_m = cells_yx[:, 0] * bev_resolution - bev_range
            bev_z_m = torch.zeros_like(bev_x_m)
            pts_ego = torch.stack([bev_x_m, bev_y_m, bev_z_m, torch.ones_like(bev_x_m)], dim=-1)

            # Project into camera i
            K_i, E_i = cam_intrinsics[b, i], cam_extrinsics[b, i]
            K_j, E_j = cam_intrinsics[b, j], cam_extrinsics[b, j]
            ui, vi, valid_i = project_ego_to_image(pts_ego, K_i, E_i, H, W)
            uj, vj, valid_j = project_ego_to_image(pts_ego, K_j, E_j, H, W)

            valid = valid_i & valid_j
            if valid.sum() < min_overlap_cells:
                continue

            # Sample RGB: all_views[b, i] has shape (T, 3, H, W)
            # For each valid correspondence, sample at (u, v)
            # Use grid_sample over T frames
            for t in range(T):
                rgb_i = sample_image(all_views[b, i, t], ui[valid], vi[valid], H, W)
                rgb_j = sample_image(all_views[b, j, t], uj[valid], vj[valid], H, W)
                total_loss += (rgb_i - rgb_j).abs().mean()
                count += 1

    if count == 0:
        return torch.tensor(0.0, device=device)
    return total_loss / count


def build_frustum_bev_mask(K, E, image_size, bev_range, bev_resolution):
    """
    For a camera with given K, E, return which BEV cells are within its FoV.
    """
    bev_size = int(2 * bev_range / bev_resolution)
    # Build BEV grid positions (ego xy at z=0)
    xs = torch.linspace(-bev_range + bev_resolution / 2,
                         bev_range - bev_resolution / 2, bev_size)
    ys = xs.clone()
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    pts = torch.stack([grid_x, grid_y, torch.zeros_like(grid_x),
                       torch.ones_like(grid_x)], dim=-1)   # (bev_size, bev_size, 4)
    pts_flat = pts.reshape(-1, 4)
    # To camera frame
    E_inv = torch.inverse(E)
    P_cam = (E_inv @ pts_flat.T).T   # (M, 4)
    # Positive z (in front)
    z = P_cam[..., 2]
    u = K[0, 0] * P_cam[..., 0] / (z + 1e-6) + K[0, 2]
    v = K[1, 1] * P_cam[..., 1] / (z + 1e-6) + K[1, 2]
    H, W = image_size
    mask = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return mask.reshape(bev_size, bev_size)


def project_ego_to_image(pts_ego, K, E, H, W):
    E_inv = torch.inverse(E)
    P_cam = (E_inv @ pts_ego.T).T    # (M, 4)
    z = P_cam[..., 2]
    u = K[0, 0] * P_cam[..., 0] / (z + 1e-6) + K[0, 2]
    v = K[1, 1] * P_cam[..., 1] / (z + 1e-6) + K[1, 2]
    valid = (z > 0) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    return u, v, valid


def sample_image(img, u, v, H, W):
    """Bilinear sample img at (u, v). img: (3, H, W), u,v: (M,)"""
    # Normalize to [-1, 1]
    u_n = 2 * u / (W - 1) - 1
    v_n = 2 * v / (H - 1) - 1
    grid = torch.stack([u_n, v_n], dim=-1).unsqueeze(0).unsqueeze(0)  # (1, 1, M, 2)
    return F.grid_sample(img.unsqueeze(0), grid,
                          align_corners=True).squeeze()  # (3, M)
```

### Design Notes

- **Ground-plane assumption**: we project BEV cells at z=0 (ground). This is an approximation — objects above ground will project to wrong pixels. For v1, this is acceptable; tall objects (cars, pedestrians) are still approximately on the ground. Future: use actual depth to lift BEV cells to their correct height.

- **Loss weight ramping**: graph loss starts at 0 and ramps to 0.1 between training steps 3000-15000. The expensive VAE decode happens only when `lambda_graph > 0`, saving compute early in training.

- **Decoded view approximation**: during training, we don't run the full denoising loop to get decoded RGB. Instead, we use the `x_0 estimate = noisy - sigma * velocity_pred` and VAE-decode that. This is cheaper but noisier than real inference.

## Tests

- `test_flow_match_loss.py`:
  - Zero loss when `pred == target`
  - Gradient flows back to `pred`
  - `sigma=0` produces `noisy == target`, `sigma=1` produces `noisy == noise`

- `test_depth_bev_loss.py`:
  - Zero loss when `pred == gt`
  - Zero-LiDAR cells don't contribute to loss (masking works)
  - Gradient reaches `pred`

- `test_view_graph_loss.py`:
  - Small overlap edges are skipped (no gradient)
  - Identical views produce zero loss
  - Gradient reaches the decoded views (which came from VAE decode of model output)

## Pitfalls

1. **Flow Matching sign convention**: `v = noise - x_0`, not `v = x_0 - noise`. Check Wan2.1's reference implementation.
2. **Temporal alignment in depth loss**: don't just average-pool across T — use causal subsampling to match VAE temporal compression.
3. **View graph NaN risk**: if a camera's frustum mask is empty or `valid.sum() == 0`, don't divide by zero. Skip silently.
4. **Gradient leak through grid_sample**: `F.grid_sample` is differentiable, but extreme coordinates can produce large gradients. Clamp to safe range.
