# MULTIVIEW IMPLICIT PLAN

Implicit (no explicit 3D representation) multi-view video diffusion with
Wan2.1 14B as a frozen video prior. Front view conditions, 5 target rig
views are denoised jointly. Geometry is injected via per-pixel Plücker rays
plus Cross-View Attention layers grafted into Wan.

The end of this plan is an executable bring-up: build all modules, then run
a 2-GPU DDP smoke test on **GPU 6, 7** at **T=81 / 384x672** until it
succeeds end-to-end.

---

## 0. Read this first

### 0.1 Hard facts about the environment

| Item | Value |
|---|---|
| Repo root | `/DATA/lulin/BEVTail` |
| Hardware | 8 x RTX PRO 6000 Blackwell, 97 GB each |
| Smoke test GPUs | **GPU 6, GPU 7** |
| Wan2.1 14B checkpoint | `/DATA/lulin/BEVTail/checkpoints/Wan2.1-T2V-14B` |
| Wan-VAE checkpoint | `/DATA/lulin/BEVTail/checkpoints/Wan2.1-T2V-14B/Wan2.1_VAE.pth` |
| umT5 checkpoint | `/DATA/lulin/BEVTail/checkpoints/Wan2.1-T2V-14B/models_t5_umt5-xxl-enc-bf16.pth` |
| Data root | `/DATA/lulin/BEVTail/physical_ai_av_uuid_chunk_0001_384x672` |
| Text emb cache | `/DATA/lulin/BEVTail/text_cache` |
| Frames per clip (T) | **81** (Wan default) |
| Latent frames T' | `(81 - 1) / 4 + 1 = 21` |
| Resolution | 384 x 672 (latent: 48 x 84 after VAE stride 8, x2 patchify gives 24 x 42 spatial tokens) |
| Patch size | (1, 2, 2) -> tokens per view = 21 * 24 * 42 = **21,168** |

### 0.2 Architectural axioms (do not violate)

1. **Wan transformer is frozen except for LoRA adapters.** LoRA is
   active from step 1 (rank 32, alpha 16, on self-attention Q/K/V/O of
   all 40 blocks). Cross-attention and FFNs are not adapted (memory).
   No staged unfreeze, no fallback to fully-frozen Wan.
2. **Wan-VAE and umT5 stay frozen.** Use existing bridges in
   [bev_wan/models/wan_vae.py](../bev_wan/models/wan_vae.py) and the
   precomputed text cache.
3. **No explicit 3D representation.** No BEV grid, no point cloud, no
   Gaussians. World state lives only inside Wan's hidden activations,
   conditioned by Plücker rays + Cross-View Attention.
4. **Front view is masked-clean.** During the masked flow-matching step the
   front view's noise level is forced to 0 and its loss weight is 0. Only
   the 5 target views are noised and supervised.
5. **All 6 views go through Wan in one batch dimension.** No per-view
   sequential calls. Cross-view sharing happens only inside the inserted
   Cross-View Attention layers.
6. **Reuse existing training scaffolding**
   ([train.py](../bev_wan/training/train.py),
   [distributed.py](../bev_wan/training/distributed.py),
   [freeze.py](../bev_wan/training/freeze.py),
   [optim.py](../bev_wan/training/optim.py),
   [checkpoint.py](../bev_wan/training/checkpoint.py),
   [schedulers.py](../bev_wan/training/schedulers.py)). Do NOT modify
   the BEV-WAN code path. Add parallel files with `_multiview` suffix.

### 0.3 What you (the agent) ship at the end

A single `bash` invocation on this machine that:

1. Activates the project environment.
2. Sets `CUDA_VISIBLE_DEVICES=6,7`.
3. Calls `torchrun --nproc_per_node=2` against a new entrypoint
   `bev_wan.training.train_multiview`.
4. Runs **3 training steps** with **T=81, 384x672, 5 target views**.
5. Logs include a `ddp_probe` block proving gradient sync across the 2
   ranks, and `loss` is finite at every step.

Stop condition: this command exits 0, the JSONL log shows 3 steps, and the
ddp_probe local vs synced grad norms differ in the expected way (synced
norm equals across ranks, local norms differ across ranks).

---

## 1. Architecture summary

### 1.1 Data flow at training time

```
INPUT BATCH  (built by SixCamMultiViewDataset)
  all_frames        (B, 6, T=81, 3, 384, 672)   six camera RGB clips
  all_intrinsics    (B, 6, 3, 3)                per-camera K
  all_extrinsics    (B, 6, 4, 4)                sensor-to-vehicle (rig)
  text_emb          (B, 512, 4096)              umT5 precomputed
  text_attention_mask (B, 512)
  ego_pose          (B, T, 4, 4)                vehicle-to-world per frame
                                                (V1: identity is acceptable)

ENCODE (no grad, frozen Wan-VAE)
  z_all = WanVAE.encode(all_frames flattened over view)
        -> (B, 6, 16, T'=21, h=48, w=84)
  z_front  = z_all[:, 0]                        (B, 16, 21, 48, 84)
  z_target = z_all[:, 1:6]                      (B, 5, 16, 21, 48, 84)

GEOMETRY (no params)
  cam_pose_world[v, t] = ego_pose[t] @ all_extrinsics[v]
  plucker[v, t, u, v] = compute_plucker(K[v], cam_pose_world[v, t], (u, v))
        -> (B, 6, T'=21, 6, h_token=24, w_token=42)
  (computed at the SPATIAL TOKEN grid, after Wan's 2x2 patchify)

NOISE (masked flow matching)
  t_target ~ U(0, 1)            (B, 5)
  t_front  = 0                  (B, 1)
  z_target_noisy = (1 - sigma) * z_target + sigma * eps
  velocity_target = eps - z_target
  z_input[:, 0]    = z_front                    (always clean)
  z_input[:, 1:6]  = z_target_noisy

WAN MULTI-VIEW DECODER
  hidden = Wan.patch_embedding(z_input)         (B*6, 21168, 5120)
  hidden += PluckerMLP(plucker)                 broadcast across views
  hidden += CamIDEmbed(view_id)
  for i, block in enumerate(Wan.blocks):
      hidden = block(hidden, e0_per_view, ...)   (per-token timestep!)
      if i in CROSS_VIEW_INSERT_AT:
          hidden += CrossViewAttention(hidden, plucker, num_views=6)
      if i == 30:
          vis_logits = VisibilityHead(hidden)    (B, 6, 21, 1, 48, 84)
  pred = Wan.head(hidden, e_per_view)
  velocity_pred_all = Wan.unpatchify(pred)      (B, 6, 16, 21, 48, 84)
  velocity_pred = velocity_pred_all[:, 1:6]     drop front

LOSS
  L_flow = MSE(velocity_pred, velocity_target)  on 5 target views only
  L_vis  = BCE(vis_logits[:, 1:6], vis_gt)      auxiliary, weight 0 in V1
  L_depth = ...                                 auxiliary, weight 0 in V1
  loss = L_flow + 0 * L_vis + 0 * L_depth
```

### 1.2 Cross-View Attention insert points

Insert after Wan blocks at indices `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`
(every 4 blocks). 10 inserted CVA layers total. Each CVA does
**per-timestep, all-view** attention: at each latent time index `t' in
[0, 21)`, the (24*42) spatial tokens of every view attend to the (24*42)
spatial tokens of every other view. No cross-time attention.

Key sequence length per CVA call: `6 * 24 * 42 = 6,048`. Comfortably
runnable with FlashAttention; no need for sparsity.

### 1.3 Trainable parameter inventory (V1)

| Module | Approx params | Train? |
|---|---|---|
| Wan2.1 14B transformer (base weights) | 14.0 B | FROZEN |
| Wan-VAE | 0.4 B | FROZEN |
| umT5 (precomputed) | 11.0 B | FROZEN (offline) |
| **Wan LoRA** (rank 32, self-attn QKVO x 40 blocks) | **~52 M** | TRAIN |
| PluckerMLP (6 -> 5120) | ~0.1 M | TRAIN |
| CamIDEmbed (6, 5120) | ~30 K | TRAIN |
| CrossViewAttention x 8 (dim 5120) | ~840 M | TRAIN |
| VisibilityHead (5120 -> 1) | ~5 K | TRAIN |
| **Total trainable** | **~0.9 B** | |

CVA insertions reduced from 10 to **8** (indices `[3, 8, 13, 18, 23, 28, 33, 38]`)
to reserve memory for LoRA's now-active gradient path through Wan.

### 1.4 Memory budget per GPU at T=81, B=1, 384x672, bf16, grad ckpt ON

| Item | GB |
|---|---|
| Wan transformer weights (bf16) | ~28 |
| Wan-VAE (bf16, only fwd) | ~1 |
| **6 view activations through Wan with grad path via LoRA + grad ckpt** | **~38-46** |
| Trainable param grads (bf16, ~0.9 B) | ~2 |
| Optimizer states (AdamW fp32 master + 2 moments, ~0.9 B) | ~11 |
| Cross-View Attention activations (per-timestep, 8 layers) | ~3 |
| Text context, temp buffers | ~3 |
| **Total** | **~86-94 GB** |

Target <= 95 GB on the 97 GB cards. Tight but committed: no T fallback,
no LoRA fallback. If a single specific component blows budget at runtime,
the only adjustment is dropping CVA from 8 to 6 layers, NOT touching T or
LoRA.

### 1.5 Optimizer & learning rate strategy

**Two parameter groups, one optimizer (AdamW, betas=(0.9, 0.95), eps=1e-8)**:

| Group | Params | LR | Weight decay |
|---|---|---|---|
| `new_modules` | PluckerMLP, CamIDEmbed, CrossViewAttention x 8, VisibilityHead | **1.0e-4** | **0.1** |
| `wan_lora` | LoRA A/B matrices on 40 self-attn QKVO | **2.0e-5** | **0.0** |

Ratio = 5x. Standard for "fresh adapters on frozen large backbone"
recipes (BLIP-2, LLaVA, MiniGPT-4 all sit in this band).

**Schedule**:
- Linear warmup over **2000 steps** (both groups, from 0 -> base LR).
- Cosine decay to **0.1 x base LR** over 40k total steps.
- Gradient clip at L2 norm = 1.0 across all trainable params jointly.

**Why warmup 2000 steps**: CVA `to_out` and LoRA `B` are both
zero-initialized, so gradients are tiny at step 0 and grow as the modules
"wake up". Aggressive LR before step ~500 destabilizes the path through
frozen Wan.

### 1.6 Temporal anchoring & clip selection

Every UUID has a 20s recording at 16 fps -> 320 raw frames after
resampling. The training clip is T=81 frames = ~5.06s of content.

**Clip start sampling**:
- **Smoke test**: deterministic, always start at frame index `160`
  (= 10 s anchor). Reproducible across ranks.
- **Real training**: random uniform start in `[128, 192]` (= 10 s ± 2 s).
  Avoids the first 8 s (often parked / empty) and last 3 s (often a cut)
  while keeping reasonable diversity.

**Why anchor at 10 s and not 0 s**:
1. Real ego motion is established (vehicle is mid-cruise, not parked).
2. Front camera has already "swept" the surroundings, so dynamic agents
   that are now in rear/side FoV likely passed through front FoV in the
   recent past of the recording (even if outside the 81-frame window).
   The model never sees those raw frames, but the **statistics** of
   training data with this anchor encourage Wan + CVA to learn temporal
   inference of "what's behind us must have been in front of us recently".
3. Avoids the cold-start of the recording where stabilization /
   exposure / pose are noisy.

**No explicit history bank.** Information transfer between views over
time inside the 81-frame clip happens via **multi-hop**:
- CVA at layer i mixes 6 views at each timestep `t'`.
- Wan's native temporal self-attention (per-view, exists in every block)
  then propagates that mixed information along the time axis within each
  view.
- Iterating across 8 CVA layers + 40 Wan blocks gives effective
  cross-view-cross-time receptive field across the full 5 s clip.

This is the rear-view hallucination pathway. We accept that for
**physically unobservable regions** (true rear when car has only been
moving forward for the entire 20 s), the rear view is **pure
hallucination from Wan's prior**, biased by the layout patterns the
model has learned. This is intentional, not a bug.

### 1.7 Cross-view consistency model

**Hard fact**: rig FoV overlap is small.

| Pair | Approx FoV overlap |
|---|---|
| front <-> front_left | ~30% |
| front <-> front_right | ~30% |
| front_left <-> rear_left | ~10% |
| front_right <-> rear_right | ~10% |
| rear_left <-> rear | ~15% |
| rear_right <-> rear | ~15% |
| **front <-> rear** | **~0%** |

We do **not** add an explicit overlap-aware mask, hard epipolar
constraint, or per-pair gating module. Instead the soft Plücker bias
inside each CVA layer learns this on its own:

```
attn_logit(q_token, k_token) = (Q @ K.T) / sqrt(D)
                              - alpha * plucker_distance(q, k)
```

`alpha` is a per-layer learnable scalar (initialized to 1.0). The
expectation is:
- For overlapping pairs, the Plücker bias gives near-zero penalty for
  truly corresponding rays, so attention concentrates on the correct
  spatial token in the other view.
- For non-overlapping pairs (front <-> rear), no pair of rays is close,
  so Plücker bias penalizes everything roughly equally; attention
  effectively defaults to a uniform blur over the other view, which
  contributes little signal -- the FFN downstream then ignores it. CVA
  adds ~0 in those regions, which is the desired behavior.

If `alpha` is observed to grow huge for non-overlapping pairs in real
training, that is the model correctly silencing them; do not regularize
it down.

---

## 2. Repo layout (what you create vs. reuse)

### 2.1 New files (create these)

```
bev_wan/
  models/
    plucker.py                       <-- new
    cam_id_embed.py                  <-- new
    cross_view_attention.py          <-- new
    visibility_head.py               <-- new
    wan_lora.py                      <-- new (LoRA injector for Wan self-attn)
    wan_multiview_decoder.py         <-- new (the orchestrator)
  training/
    forward_multiview.py             <-- new (training_step)
    losses/
      masked_flow_match.py           <-- new
    dataset_multiview.py             <-- new (front + 5 target view loader)
    train_multiview.py               <-- new (entrypoint)
  configs/
    multiview_smoke_2gpu_t81.yaml    <-- new
docs/
  MULTIVIEW_IMPLICIT_PLAN.md         <-- this file
scripts/
  run_smoke_multiview_gpu67.sh       <-- new (final smoke launcher)
```

### 2.2 Reused as-is (do not modify)

```
bev_wan/models/wan_backbone.py            (load_wan_transformer)
bev_wan/models/wan_vae.py                 (WanVAEBridge)
bev_wan/data/rig_parquet.py               (camera order, intrinsics scaling)
bev_wan/data/text_emb_cache.py            (umT5 text embedding loader)
bev_wan/data/video_io.py                  (RGB clip loader)
bev_wan/training/distributed.py           (DDP setup, ddp probe utilities)
bev_wan/training/checkpoint.py            (save/load)
bev_wan/training/optim.py                 (AdamW + warmup builder)
bev_wan/training/schedulers.py            (FlowMatchScheduler)
bev_wan/training/freeze.py                (freeze policy helpers)
```

The existing BEV pipeline (`wan_bev_decoder.py`, `bev_encoder.py`,
`frustum_sampler.py`, `train.py`, `forward.py`) stays untouched. We add a
parallel multiview pipeline.

---

## 3. Phase-by-phase tasks

Each phase has: **goal**, **files**, **API contract**, **implementation
notes**, **test command**, **success criterion**. Run the test at the end
of each phase before moving on.

### Phase 0 — Sanity checks (5 minutes)

**Goal**: verify environment, GPUs, checkpoints, and data are reachable.

**Commands**:

```bash
cd /DATA/lulin/BEVTail
nvidia-smi --query-gpu=index,name,memory.total --format=csv
ls checkpoints/Wan2.1-T2V-14B | head
ls physical_ai_av_uuid_chunk_0001_384x672 | head
ls text_cache | head
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

**Success criterion**: 8 GPUs visible, checkpoint files exist, at least
one UUID directory exists under data root, `text_cache/default.pt` exists.

### Phase 1 — Plücker ray utilities

**Goal**: deterministic per-pixel Plücker computation; pure numerical, no
learnable params.

**Files**:
- `bev_wan/models/plucker.py`

**API**:

```python
def compute_plucker_rays(
    K: torch.Tensor,            # (B, V, 3, 3)
    E_cam_to_world: torch.Tensor,  # (B, V, T, 4, 4)
    height: int,                # token grid height (e.g. 24)
    width: int,                 # token grid width (e.g. 42)
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Returns (B, V, T, 6, height, width) Plücker rays in world frame.
    Channel 0..2 = ray direction (unit), 3..5 = ray moment = origin x dir.

    The (height, width) grid is the TOKEN grid (after VAE 8x and patchify
    2x), so the effective intrinsics must be scaled accordingly:
        K_token = diag(1/16, 1/16, 1) @ K_pixel
    """

def derive_cam_to_world(
    sensor_to_vehicle: torch.Tensor,   # (B, V, 4, 4)
    ego_pose: torch.Tensor | None,     # (B, T, 4, 4) or None
) -> torch.Tensor:
    """
    Returns (B, V, T, 4, 4). If ego_pose is None, broadcasts identity:
    cam_to_world = sensor_to_vehicle (treats vehicle frame as world).
    """
```

**Implementation notes**:
- Use `torch.linalg.inv(K_token)` then build a homogeneous pixel grid
  `(u + 0.5, v + 0.5, 1)` to get ray dirs in camera frame, then rotate
  into world.
- Origin in world = `E_cam_to_world[..., :3, 3]`.
- Moment = `cross(origin, direction)`.
- Normalize direction to unit length before computing moment.

**Test**: write `tests/test_plucker.py`:

```python
# Two cameras at same position pointing in different directions:
#   front  cam: identity rotation
#   right  cam: rotated +90 deg about Y
# Their center pixels should produce orthogonal ray directions.
```

Run:
```bash
cd /DATA/lulin/BEVTail
PYTHONPATH=. python -m pytest bev_wan/tests/test_plucker.py -v
```

**Success criterion**: tests pass; output shape is correct; rays are unit
length; moment of a ray through origin is ~0.

### Phase 2 — Camera-ID embedding + Plücker projector

**Goal**: tiny learnable embeddings to inject geometry and view identity.

**Files**:
- `bev_wan/models/cam_id_embed.py`

**API**:

```python
class CamIDEmbed(nn.Module):
    def __init__(self, num_views: int = 6, dim: int = 5120) -> None: ...
    def forward(self, view_ids: torch.Tensor) -> torch.Tensor:
        """view_ids: (B*V,) long. Returns (B*V, dim)."""

class PluckerMLP(nn.Module):
    """Maps 6D Plücker -> Wan inner_dim, applied per token."""
    def __init__(self, in_dim: int = 6, out_dim: int = 5120, hidden: int = 256) -> None: ...
    def forward(self, plucker: torch.Tensor) -> torch.Tensor:
        """plucker: (..., 6) -> (..., out_dim)."""
```

**Implementation notes**:
- `PluckerMLP` = Linear(6, hidden) + SiLU + Linear(hidden, out_dim).
- **Initialize the second Linear with `nn.init.zeros_(weight)` and
  zero bias** so that at step 0 the Plücker addition is a no-op and the
  model is exactly vanilla Wan + zero-init CVA.
- `CamIDEmbed.weight` initialized with `nn.init.normal_(std=0.02)`.

**Test**: assert that with zero-init, output = 0; assert that view_id 0
and view_id 1 produce different (nonzero after first training step)
embeddings.

### Phase 3 — Cross-View Attention module (with Plücker bias)

**Goal**: per-timestep multi-head attention across all 6 views' spatial
tokens, with zero-initialized output projection AND a Plücker-distance
attention bias.

**Files**:
- `bev_wan/models/cross_view_attention.py`

**API**:

```python
class CrossViewAttention(nn.Module):
    def __init__(self, dim: int = 5120, num_heads: int = 40) -> None:
        super().__init__()
        ...
        self.alpha = nn.Parameter(torch.ones(()))  # learnable Plücker bias scale

    def forward(
        self,
        hidden: torch.Tensor,        # (B*V, S=T'*Hp*Wp, dim)
        plucker: torch.Tensor,       # (B*V, S, 6) per-token Plücker rays
        num_views: int,              # 6
        spatial_per_time: int,       # Hp * Wp = 24 * 42 = 1008
        temporal: int,               # T' = 21
    ) -> torch.Tensor:
        """
        Returns delta to add to hidden, same shape (B*V, S, dim).
        Internally reshapes to (B, V, T', Hp*Wp, dim) and (B, V, T', Hp*Wp, 6),
        then for each t' runs attention with seq = V * Hp*Wp = 6048.
        """
```

**Implementation notes**:
- LayerNorm before Q/K/V projections.
- `to_q`, `to_k`, `to_v`: `nn.Linear(dim, dim, bias=False)`.
- `to_out`: `nn.Linear(dim, dim)` with **zero-init weight and bias**
  (ControlNet-style). At step 0 the module returns 0, so the wrapped
  model is bit-exactly Wan + zero CVA + zero LoRA contribution.
- **Plücker attention bias**:
    ```python
    # per-timestep within attention:
    # plucker_t: (B, V*Hp*Wp, 6)
    dir_q  = plucker_t[..., :3]   # (B, S, 3)
    moment_q = plucker_t[..., 3:]
    # ray-to-ray distance via Plucker reciprocal product:
    # d(L1, L2) = |dir_1 . moment_2 + dir_2 . moment_1| / |dir_1 x dir_2|
    # numerically safer surrogate used in CAT3D:
    bias = -self.alpha * pairwise_ray_distance(plucker_t, plucker_t)
    # bias shape: (B, S, S)
    attn_logits = (Q @ K.transpose(-1, -2)) / sqrt(D) + bias.unsqueeze(1)  # broadcast over heads
    attn = softmax(attn_logits, dim=-1)
    ```
- Use `torch.nn.functional.scaled_dot_product_attention(attn_mask=bias)`
  to avoid materializing logits explicitly. Pass bias via the
  `attn_mask` argument (it is added to logits before softmax in PyTorch
  >=2.1).
- Batch reshape: `(B*V, T'*Hp*Wp, D) -> (B*T', V*Hp*Wp, D)`. Plücker
  reshape mirrors the same.
- No cross-time attention. Cross-time information transfer is the job of
  Wan's existing temporal self-attention, which sees CVA-mixed tokens.
- No positional encoding inside CVA — Plücker encodes geometry,
  CamIDEmbed encodes view identity, both already added to `hidden`.

**Test**: zero input + zero-init `to_out` -> zero output; nonzero input
+ zero-init `to_out` -> zero output. Then perturb `to_out` and confirm
gradients flow into `to_q`, `to_k`, `to_v`, `alpha`.

### Phase 4 — Visibility head

**Goal**: lightweight per-token classifier predicting whether a target-view
pixel was observed in the front view. Off in V1 smoke (loss weight 0) but
must wire up so the architecture is complete.

**Files**:
- `bev_wan/models/visibility_head.py`

**API**:

```python
class VisibilityHead(nn.Module):
    def __init__(self, in_dim: int = 5120) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden: (B*V, S, dim) -> logits (B*V, S, 1)."""
```

**Test**: shape only. Skip GT computation in V1 (will add in real Phase 6).

### Phase 4.5 — Wan LoRA injector

**Goal**: attach rank-32 LoRA adapters to every self-attention QKVO
projection inside Wan's 40 blocks, with B-zero-init so step-0 behavior is
unchanged.

**Files**:
- `bev_wan/models/wan_lora.py`

**API**:

```python
class LoRALinear(nn.Module):
    """Wraps an existing frozen nn.Linear with additive low-rank update.

    forward(x) = base(x) + (alpha / rank) * (x @ A^T @ B^T)
    A is kaiming-uniform; B is zeros (so initial output is unchanged).
    Only A and B are trainable; base is frozen.
    """
    def __init__(self, base: nn.Linear, rank: int = 32, alpha: int = 16) -> None: ...

def inject_lora_into_wan(
    wan_transformer: nn.Module,
    rank: int = 32,
    alpha: int = 16,
    target_substrings: tuple[str, ...] = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o"),
) -> list[nn.Parameter]:
    """
    Walks named_modules of wan_transformer, replaces matching nn.Linear
    with LoRALinear in-place, and returns the list of newly-trainable
    LoRA parameters (A and B of every wrapped layer).

    DO NOT touch cross_attn or FFN layers (memory budget).
    The base Linear weights remain requires_grad=False.
    """
```

**Implementation notes**:
- Match by substring on `module.named_modules()` paths. Concretely,
  Wan2.1 14B's self-attention exposes `.q`, `.k`, `.v`, `.o` (or
  `q_proj`, `k_proj`, etc., depending on diffusers vs original repo —
  inspect at runtime).
- Replace using `parent.add_module(child_name, LoRALinear(child, ...))`.
- After injection, walk all params of `wan_transformer` and assert:
  - All non-LoRA params have `requires_grad == False`.
  - Returned LoRA param list has `requires_grad == True` and matches
    `4 (qkvo) * 40 (blocks) * 2 (A, B) = 320` tensors.
- Param count check: `4 * 40 * (5120*32 + 32*5120) ≈ 52 M`.

**Test** (`bev_wan/tests/test_wan_lora.py`):
1. Load the real Wan transformer (or mock with same structure).
2. Run forward on a fixed input; record output `y_before`.
3. Call `inject_lora_into_wan`.
4. Run forward on same input; output `y_after`. Assert
   `torch.allclose(y_before, y_after, atol=1e-5)` (B is zero -> identity).
5. Manually set one LoRA `B` to small random; assert outputs differ.
6. Backward through a dummy loss; assert all 320 LoRA tensors have
   non-None gradients, and all base Wan params have `grad is None`.

### Phase 5 — WanMultiViewDecoder (orchestrator)

**Goal**: the central module that runs Wan's block loop and inserts our
modules. Mirrors `wan_bev_decoder.py` in shape but is functionally
different.

**Files**:
- `bev_wan/models/wan_multiview_decoder.py`

**API**:

```python
class WanMultiViewDecoder(nn.Module):
    # 8 insertions, evenly spaced (was 10 in pre-LoRA version)
    CROSS_VIEW_INSERT_AT = (3, 8, 13, 18, 23, 28, 33, 38)
    VISIBILITY_HEAD_AFTER_BLOCK = 28
    LORA_RANK = 32
    LORA_ALPHA = 16

    def __init__(
        self,
        wan_transformer: nn.Module,           # Wan2.1 14B (LoRA injected here)
        num_views: int = 6,
        plucker_dim: int = 6,
    ) -> None:
        super().__init__()
        # 1. Inject LoRA into wan_transformer (in place, base weights stay frozen)
        self.lora_params = inject_lora_into_wan(
            wan_transformer, rank=self.LORA_RANK, alpha=self.LORA_ALPHA,
        )
        # 2. Hold the (now LoRA-augmented) transformer as a submodule
        self.wan = wan_transformer
        # 3. Build the new modules
        self.plucker_mlp = PluckerMLP(in_dim=6, out_dim=wan_dim)
        self.cam_id_embed = CamIDEmbed(num_views=num_views, dim=wan_dim)
        self.cross_view_blocks = nn.ModuleList([
            CrossViewAttention(dim=wan_dim, num_heads=wan_num_heads)
            for _ in self.CROSS_VIEW_INSERT_AT
        ])
        self.visibility_head = VisibilityHead(in_dim=wan_dim)

    def enable_gradient_checkpointing(self) -> None: ...

    def forward(
        self,
        z_input: torch.Tensor,                # (B, V=6, 16, T'=21, h=48, w=84)
        per_view_timestep: torch.Tensor,      # (B, V) in [0, 1]
        text_emb: torch.Tensor,               # (B, 512, 4096)
        text_mask: torch.Tensor,              # (B, 512)
        plucker: torch.Tensor,                # (B, V, T', 6, h_token, w_token)
        view_ids: torch.Tensor,               # (V,) long, e.g. tensor([0,1,2,3,4,5])
    ) -> dict:
        """
        Returns:
          {
            "velocity_pred": (B, V, 16, T', h, w),
            "vis_logits":    (B, V, T', 1, h_token, w_token),
          }
        """
```

**Implementation notes**:
- Reshape `z_input -> (B*V, 16, T', h, w)` for Wan's patch embed.
- `wan.patch_embedding(...)` returns `(B*V, 5120, T', h_token, w_token)`.
  Flatten spatial+temporal to `(B*V, 21168, 5120)`.
- Add Plücker contribution: flatten `plucker -> (B*V, 21168, 6)`, pass
  through `PluckerMLP -> (B*V, 21168, 5120)`, add to hidden.
- Add CamID: `CamIDEmbed(view_ids).repeat_interleave(B, 0).unsqueeze(1)`
  added to hidden.
- **Per-token timestep**: Wan's `time_embedding` and `time_projection`
  expect `(B, freq_dim)` input. We need to compute time embedding for
  each (B, V) pair so each view sees its own timestep:
    - Flatten `per_view_timestep -> (B*V,)`.
    - Build sinusoidal embedding `(B*V, freq_dim)`.
    - Pass through `time_embedding` and `time_projection`, getting
      `e (B*V, dim)` and `e0 (B*V, 6, dim)` exactly like the existing
      `WanBEVDecoder._prepare_time` but with batch = B*V.
- Pass through Wan blocks **frozen** (set `wan.requires_grad_(False)`
  upstream). Insert `CrossViewAttention` after blocks in
  `CROSS_VIEW_INSERT_AT`. Compute `vis_logits` after block
  `VISIBILITY_HEAD_AFTER_BLOCK`.
- Use `torch.utils.checkpoint.checkpoint(use_reentrant=False)` around
  each Wan block when `self.gradient_checkpointing and self.training`.
- `wan.head(hidden, e)` and `wan.unpatchify(pred, grid_sizes)` to recover
  velocity. Stack across views and reshape to `(B, V, 16, T', h, w)`.

**Numerical safety check**: with `PluckerMLP`, `CamIDEmbed`, CVA, **and
LoRA B matrices** all zero-initialized at construction time, calling
`decoder(z, ...)` must produce a `velocity_pred` that is identical to
running the underlying Wan transformer directly with the same inputs
(per-view, no extras), within fp tolerance. Add a unit test asserting
this. This is the critical "did we break Wan?" gate.

**Test**:
```bash
cd /DATA/lulin/BEVTail
PYTHONPATH=. python -m pytest bev_wan/tests/test_wan_multiview_decoder.py -v
```

Tests:
- Init succeeds, no shape errors.
- Trainable param count is in [0.5e9, 2e9] (sanity).
- Frozen-equivalence test: zero-init additions => output equals vanilla
  Wan output (within fp tolerance).
- Forward with random tensors at small T'=5, h=12, w=12 returns the
  expected shape.

### Phase 6 — Masked flow-matching loss

**Goal**: noise + supervision skip the front view.

**Files**:
- `bev_wan/training/losses/masked_flow_match.py`

**API**:

```python
def sample_per_view_timestep(
    batch_size: int,
    num_views: int,
    front_index: int,
    device: torch.device,
) -> torch.Tensor:
    """Returns (B, V), all 0 at front_index, U(0,1) elsewhere."""

def add_masked_flow_matching_noise(
    z_all: torch.Tensor,            # (B, V, C, T', h, w)
    sigmas: torch.Tensor,           # (B, V)
    front_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (z_noisy, velocity_target).
    z_noisy[:, front_index] = z_all[:, front_index] (untouched).
    For other views: z_noisy = (1 - sigma) * z_all + sigma * eps,
                      v_tgt   = eps - z_all.
    velocity_target[:, front_index] = 0 (will be masked out in loss).
    """

def compute_masked_flow_matching_loss(
    velocity_pred: torch.Tensor,    # (B, V, C, T', h, w)
    velocity_target: torch.Tensor,  # (B, V, C, T', h, w)
    front_index: int,
) -> torch.Tensor:
    """MSE only over views != front_index."""
```

**Test**: assert that `compute_masked_flow_matching_loss` ignores
`front_index` (gradient through that slice is zero).

### Phase 7 — Multiview dataset

**Goal**: load 6 RGB clips at 384x672 for T=81, plus intrinsics,
extrinsics, and text embedding. **No LiDAR, no depth cache** required for
V1 smoke.

**Files**:
- `bev_wan/training/dataset_multiview.py`

**API**:

```python
@dataclass
class MultiViewDataConfig:
    data_root: Path
    text_emb_cache_root: Path
    uuid_allowlist_json: Path | None = None
    clip_length: int = 81
    output_size: tuple[int, int] = (384, 672)
    target_fps: int = 16            # resample to Wan's training fps
    clip_anchor_seconds: float = 10.0   # center clip start near here
    clip_jitter_seconds: float = 2.0    # +/- jitter range; 0.0 => fixed
    max_items: int | None = None
    num_workers: int = 0

class SixCamMultiViewDataset(Dataset):
    """
    __getitem__ returns dict with keys:
      all_frames        (6, 81, 3, 384, 672) bf16/fp32
      all_intrinsics    (6, 3, 3)
      all_extrinsics    (6, 4, 4)              sensor-to-vehicle
      ego_pose          (81, 4, 4)             optional, identity if missing
      text_emb          (512, 4096)
      text_attention_mask (512,)
      clip_start_frame  scalar long             diagnostics
    """
```

**Implementation notes**:
- Reuse `bev_wan/data/rig_parquet.py:build_6cam_metadata` and
  `bev_wan/data/video_io.py:load_rgb_clip` (already in use by the
  existing BEV dataset).
- Reuse `bev_wan/data/text_emb_cache.py:load_text_embedding`. Default
  prompt cache is `text_cache/default.pt`.
- **Clip start** (matches §1.6):
    - Compute `anchor_frame = int(clip_anchor_seconds * target_fps)` (160 by default).
    - Compute `jitter_frames = int(clip_jitter_seconds * target_fps)`.
    - If `jitter_frames == 0` (smoke): `start = anchor_frame`.
    - Else: `start = random.randint(anchor_frame - jitter_frames,
            anchor_frame + jitter_frames)`.
    - Clamp to `[0, total_frames - clip_length]`. If a UUID has fewer
      total frames than `anchor_frame + clip_length`, drop it from the
      dataset at construction time and log a warning.
- For V1 ego_pose: return `torch.eye(4).expand(T, 4, 4).clone()`.
  Real ego pose plumbing is a follow-up. Plücker rays will be in
  vehicle frame and constant across time per camera; this is acceptable
  because cross-view geometry is still correct in vehicle frame.
- Provide a **collate function** `collate_6cam_multiview` that just
  stacks tensors with `torch.stack`.

### Phase 7.5 — Per-UUID VLM caption precompute (Qwen3-VL-8B)

**Goal**: replace the static `default.pt` with **per-uuid** umT5 embeddings
whose source captions come from running **Qwen3-VL-8B** on each UUID's
front-camera middle frame. Wan needs scene-aware text conditioning so it
can hallucinate plausible content for the rear/side views (which physically
cannot be seen from the front camera).

**Files**:
- `bev_wan/scripts/precompute_vlm_captions.py` — Qwen3-VL inference
- `bev_wan/scripts/precompute_per_uuid_text_emb.py` — umT5 encoding
- update `bev_wan/data/text_emb_cache.py` — per-uuid lookup with fallback
- update `bev_wan/training/dataset_multiview.py` — load per-uuid first

**Pipeline**:

1. **Caption extraction** (`precompute_vlm_captions.py`):
   - Iterate UUIDs in `physical_ai_av_uuid_chunk_0001_384x672/`.
   - For each, load front camera video
     (`camera/camera_front_wide_120fov_undistorted/<uuid>.*.mp4`).
   - Extract the **middle frame** (the same frame used as clip anchor:
     `frame_idx = int(10.0 * target_fps) = 160`).
   - Resize to a long-edge of ~448 px to keep VLM compute reasonable.
   - Run **Qwen3-VL-8B-Instruct** with this prompt:
     ```
     Describe this driving scene in 2 to 3 sentences. Cover:
     scene type (highway / urban / residential / rural / parking lot),
     time of day (dawn / day / dusk / night),
     weather (clear / cloudy / rainy / snowy / foggy),
     road conditions (dry / wet / icy),
     traffic density (empty / light / moderate / heavy),
     and the ego vehicle's apparent action (cruising / lane change /
     turning / stopping / accelerating). Be concrete; do not speculate.
     ```
   - Save raw caption to
     `physical_ai_av_uuid_chunk_0001_384x672/<uuid>/vlm_caption.txt`.
   - Run on **GPU 0** (training will use GPU 6, 7 — keep them clear).
   - Batch 4 images per VLM call; bf16 weights; expect ~1.5 s / sample.

2. **umT5 encoding** (`precompute_per_uuid_text_emb.py`):
   - For each UUID with a caption, build the final prompt:
     ```
     "First-person driving footage from a 6-camera surround rig with
      wide front, cross-left, cross-right, narrow rear-left, rear-right
      and rear-center cameras. {caption}"
     ```
   - Reuse the umT5 loader pattern from
     [bev_wan/scripts/precompute_text_emb.py](bev_wan/scripts/precompute_text_emb.py).
   - Save to `text_cache/per_uuid/<uuid>.pt` with payload
     `{"emb": (512, 4096), "mask": (512,)}`, identical schema to
     existing `default.pt`.
   - Run on GPU 0; one umT5 forward per UUID is < 100 ms.

3. **Loader update** (`bev_wan/data/text_emb_cache.py`):
   ```python
   def load_text_embedding_for_uuid(
       cache_root: Path,
       uuid: str,
       fallback_name: str = "default",
   ) -> tuple[torch.Tensor, torch.Tensor]:
       per_uuid = cache_root / "per_uuid" / f"{uuid}.pt"
       if per_uuid.exists():
           payload = torch.load(per_uuid, map_location="cpu", weights_only=True)
           return payload["emb"].to(torch.bfloat16), payload["mask"].to(torch.bool)
       return load_text_embedding(cache_root, fallback_name)
   ```

4. **Dataset update** (`dataset_multiview.py`):
   - Replace the `load_text_embedding(...)` call with
     `load_text_embedding_for_uuid(cache_root, metadata.uuid, fallback_name="default")`.
   - Logs a one-time warning at construction if any selected UUID is
     missing a per-uuid emb; counts how many fall back.

**Smoke pre-step**: the launch script in Phase 11 must guarantee that the
4 smoke UUIDs have per-uuid embeddings before launching `torchrun`. If
any are missing, run captioning + encoding on just those 4 UUIDs first
(~30 seconds end-to-end).

**Implementation notes**:
- Use HuggingFace `transformers` API for Qwen3-VL. The exact class name
  may be `Qwen3VLForConditionalGeneration` or
  `Qwen2_5_VLForConditionalGeneration` depending on the installed
  transformers version — inspect the model's `config.json` /
  `transformers.__version__` at runtime and pick the right class.
- Model id (try in order, take the first that loads):
  `Qwen/Qwen3-VL-8B-Instruct`,
  `Qwen/Qwen2.5-VL-7B-Instruct`.
  Cache to `/DATA/lulin/BEVTail/checkpoints/qwen_vl/` to avoid re-download.
- Idempotent: skip any UUID whose `vlm_caption.txt` already exists; same
  for per-uuid `.pt`.
- Robustness: if VLM produces an empty / refused / non-English caption,
  fall back to `"daytime urban driving"` for that UUID (log it).

**Test**:
```bash
cd /DATA/lulin/BEVTail
PYTHONPATH=. python -m bev_wan.scripts.precompute_vlm_captions \
  --data-root /DATA/lulin/BEVTail/physical_ai_av_uuid_chunk_0001_384x672 \
  --max-uuids 4 \
  --device cuda:0
PYTHONPATH=. python -m bev_wan.scripts.precompute_per_uuid_text_emb \
  --data-root /DATA/lulin/BEVTail/physical_ai_av_uuid_chunk_0001_384x672 \
  --text-cache-root /DATA/lulin/BEVTail/text_cache \
  --umt5-path /DATA/lulin/BEVTail/checkpoints/Wan2.1-T2V-14B/models_t5_umt5-xxl-enc-bf16.pth \
  --max-uuids 4 \
  --device cuda:0
ls /DATA/lulin/BEVTail/text_cache/per_uuid/ | head
```

**Success criterion**: 4 caption text files written; 4 per-uuid .pt
files written; each .pt loads cleanly with shape `(512, 4096)` and a
non-trivial attention mask sum (> 20 tokens active).

### Phase 8 — Training step (forward_multiview)

**Goal**: combine VAE encode + Plücker compute + decoder forward + masked
loss.

**Files**:
- `bev_wan/training/forward_multiview.py`

**API**:

```python
def training_step_multiview(batch, components, scheduler, loss_weights):
    """
    Mirrors training_step in bev_wan/training/forward.py but uses the
    multiview decoder and masked flow matching.
    Returns dict {"loss", "loss_flow", "loss_vis", "loss_depth"}.
    """
```

**Implementation skeleton**:

```python
def training_step_multiview(batch, components, scheduler, loss_weights):
    device = components.device
    dtype_compute = torch.bfloat16

    all_frames = batch["all_frames"].to(device)            # (B, 6, 81, 3, 384, 672)
    K_pixel    = batch["all_intrinsics"].to(device)        # (B, 6, 3, 3)
    E_sv       = batch["all_extrinsics"].to(device)        # (B, 6, 4, 4)
    ego_pose   = batch["ego_pose"].to(device)              # (B, 81, 4, 4)
    text_emb   = batch["text_emb"].to(device, dtype=dtype_compute)
    text_mask  = batch["text_attention_mask"].to(device)

    B, V, T, _, H, W = all_frames.shape
    assert V == 6

    # 1. Frozen VAE encode all 6 views
    with torch.no_grad():
        flat = rearrange(all_frames, "b v t c h w -> (b v) c t h w")
        z_flat = components.wan_vae.encode(flat)            # (B*6, 16, T', h, w)
        z_all = rearrange(z_flat, "(b v) c t h w -> b v c t h w", b=B, v=V)
    Tp, h, w = z_all.shape[3], z_all.shape[4], z_all.shape[5]
    h_token, w_token = h // 2, w // 2

    # 2. Plücker rays at TOKEN grid
    K_token = K_pixel.clone()
    K_token[..., 0, :] /= 16.0    # 8 (VAE) * 2 (patchify)
    K_token[..., 1, :] /= 16.0
    E_world = derive_cam_to_world(E_sv, ego_pose)            # (B, V, T_pose, 4, 4)
    # Subsample E_world to T' latent timesteps (causal: take centers of each chunk)
    plucker = compute_plucker_rays(K_token, E_world_subsampled, h_token, w_token,
                                   device=device, dtype=torch.float32)
    # plucker: (B, V, T', 6, h_token, w_token)

    # 3. Masked flow matching noise
    front_index = 0
    timesteps_per_view = sample_per_view_timestep(B, V, front_index, device)  # (B, V)
    sigmas = scheduler.sigmas_for(timesteps_per_view.flatten()).view(B, V)
    z_noisy, v_target = add_masked_flow_matching_noise(z_all, sigmas, front_index)

    # 4. Forward
    with torch.autocast("cuda", dtype=dtype_compute):
        view_ids = torch.arange(V, device=device)
        out = components.wan_multiview_decoder(
            z_input=z_noisy.to(dtype_compute),
            per_view_timestep=timesteps_per_view,
            text_emb=text_emb,
            text_mask=text_mask,
            plucker=plucker.to(dtype_compute),
            view_ids=view_ids,
        )

    velocity_pred = out["velocity_pred"]
    loss_flow = compute_masked_flow_matching_loss(velocity_pred, v_target, front_index)
    loss_vis = torch.zeros((), device=device, dtype=loss_flow.dtype)
    loss_depth = torch.zeros((), device=device, dtype=loss_flow.dtype)

    loss = (
        float(loss_weights.get("flow", 1.0)) * loss_flow
        + float(loss_weights.get("vis", 0.0)) * loss_vis
        + float(loss_weights.get("depth", 0.0)) * loss_depth
    )
    return {"loss": loss, "loss_flow": loss_flow, "loss_vis": loss_vis, "loss_depth": loss_depth}
```

Note the **subsampling from T=81 ego poses to T'=21 latent timesteps**.
Wan's VAE uses a causal stride-4 temporal pattern, so latent index `t'`
roughly corresponds to original frame index `min(81-1, max(0, 4*t' - 1))`.
For V1, just take `frame_indices = [min(T-1, 4*tp) for tp in range(Tp)]`
and gather. Document this in a comment; refine later if it matters.

### Phase 9 — Train entrypoint

**Goal**: a parallel `train_multiview.py` that mirrors `train.py` but uses
the multiview components.

**Files**:
- `bev_wan/training/train_multiview.py`

**Approach**: copy `bev_wan/training/train.py` as the starting point, then:

1. Replace imports for dataset/forward/decoder.
2. Replace `_default_config_dict` with multiview defaults
   (T=81, output_size 384x672, no BEV-specific keys, two LR groups).
3. Replace `build_components` with one that builds:
   - `wan_transformer` via `load_wan_transformer(...)`.
   - `wan_vae` via `WanVAEBridge(...)` (frozen).
   - `wan_multiview_decoder = WanMultiViewDecoder(wan_transformer, ...)`
     — note this **mutates `wan_transformer` in place** to inject LoRA.
4. Replace `apply_freeze` / `verify_freeze`:
   - Walk `wan_multiview_decoder.wan` named_modules. For LoRA-wrapped
     `LoRALinear`, the inner `base` linear's params must remain
     `requires_grad=False`, only `A` and `B` are trainable.
   - Walk `wan_multiview_decoder.{plucker_mlp, cam_id_embed,
     cross_view_blocks, visibility_head}` and assert all params are
     trainable.
   - Total trainable count assertion: roughly in `[0.85e9, 1.0e9]`.
5. Build a local helper `wrap_multiview_for_ddp(components, device)`
   in this file (do NOT touch the BEV `TRAINABLE_MODULE_NAMES`).
   It wraps `components.wan_multiview_decoder` with
   `DistributedDataParallel(..., find_unused_parameters=False,
   gradient_as_bucket_view=True)`.
6. **Two-group optimizer** (replaces the BEV's single-group `build_optimizer`):

```python
def build_multiview_optimizer(components, optim_cfg):
    decoder = getattr(components.wan_multiview_decoder, "module",
                      components.wan_multiview_decoder)
    new_module_params = []
    lora_params = []
    for name, p in decoder.named_parameters():
        if not p.requires_grad:
            continue
        # LoRA params live under .wan....{lora_A,lora_B}
        if name.startswith("wan.") and ("lora_A" in name or "lora_B" in name):
            lora_params.append(p)
        else:
            new_module_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": new_module_params, "lr": optim_cfg.lr_new,
             "weight_decay": optim_cfg.wd_new},
            {"params": lora_params, "lr": optim_cfg.lr_lora,
             "weight_decay": 0.0},
        ],
        betas=tuple(optim_cfg.betas),
        eps=1e-8,
    )
    # Linear warmup + cosine decay applied uniformly to both groups.
    lr_scheduler = make_warmup_cosine(optimizer,
                                      warmup_steps=optim_cfg.warmup_steps,
                                      total_steps=optim_cfg.total_steps,
                                      min_lr_ratio=0.1)
    return optimizer, lr_scheduler
```

7. `_trainable_parameters` walks the same way (used for grad clipping
   and grad-norm logging). Clip both groups together with the single
   `optim_cfg.grad_clip` value.
8. Keep the DDP grad-sync probe (`_run_ddp_grad_sync_probe`) — it works
   because `wan_multiview_decoder` is the DDP-wrapped module and has
   `.no_sync()`.
9. Reuse `FlowMatchScheduler`, `save_checkpoint`, `load_checkpoint`,
   `_write_log`. Note `save_checkpoint` must save the LoRA params
   (which are inside `wan_multiview_decoder.wan.<...>.lora_A/B`); the
   default `state_dict()` of the decoder already includes them, but
   verify the loaded state on resume covers both LoRA and new modules.
10. Log `lr_new` and `lr_lora` separately in the JSONL log entry.

**Argparse**: keep the same flags as `train.py`. Drop BEV-specific ones
(`--lidar-bev-cache-root`, `--camera-lidar-depth-cache-root`); they will
be ignored if passed.

### Phase 10 — Smoke config

**Goal**: a single YAML that pins all values to known-good smoke
settings.

**Files**:
- `bev_wan/configs/multiview_smoke_2gpu_t81.yaml`

```yaml
data:
  data_root: /DATA/lulin/BEVTail/physical_ai_av_uuid_chunk_0001_384x672
  text_emb_cache_root: /DATA/lulin/BEVTail/text_cache
  clip_length: 81
  output_size: [384, 672]
  max_items: 4
  num_workers: 0

model:
  wan_transformer_path: /DATA/lulin/BEVTail/checkpoints/Wan2.1-T2V-14B
  wan_vae_path: /DATA/lulin/BEVTail/checkpoints/Wan2.1-T2V-14B/Wan2.1_VAE.pth
  umt5_path: /DATA/lulin/BEVTail/checkpoints/Wan2.1-T2V-14B/models_t5_umt5-xxl-enc-bf16.pth
  wan_inner_dim: 5120
  wan_num_blocks: 40
  num_views: 6
  num_target_views: 5
  cross_view_insert_at: [3, 8, 13, 18, 23, 28, 33, 38]
  visibility_head_after_block: 28
  lora_rank: 32
  lora_alpha: 16

optim:
  lr_new:    1.0e-4         # PluckerMLP, CamIDEmbed, CVA, VisHead
  lr_lora:   2.0e-5         # Wan self-attn QKVO LoRA
  wd_new:    0.1
  betas: [0.9, 0.95]
  grad_clip: 1.0
  warmup_steps: 2000        # ignored as smoke runs only 3 steps
  total_steps: 40000        # for cosine decay; smoke truncates this
  min_lr_ratio: 0.1

loss_schedule:
  lambda_flow: 1.0
  lambda_vis: 0.0           # weight 0 in V1 smoke (head wired but not supervised)
  lambda_depth: 0.0
  warmup_end: 0
  ramp_end: 0

data_anchor:
  clip_anchor_seconds: 10.0
  clip_jitter_seconds: 0.0  # smoke is deterministic; real training uses 2.0

run:
  output_dir: /DATA/lulin/BEVTail/runs/multiview_smoke_2gpu_t81
  num_steps: 3
  save_every: 3
  preview_every: 0
  batch_size: 1
  resume_from: null
  seed: 42
```

### Phase 11 — DDP launch script for GPU 6, 7

**Goal**: a single bash command to fire the smoke.

**Files**:
- `scripts/run_smoke_multiview_gpu67.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/DATA/lulin/BEVTail"
cd "${REPO_ROOT}"

# Hard-pin to GPU 6 and 7. Inside the container they become cuda:0 and cuda:1.
export CUDA_VISIBLE_DEVICES=6,7
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
# NCCL hygiene for single-node 2-GPU runs:
export NCCL_DEBUG=WARN
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=8

CONFIG="${REPO_ROOT}/bev_wan/configs/multiview_smoke_2gpu_t81.yaml"
OUTPUT_DIR="${REPO_ROOT}/runs/multiview_smoke_2gpu_t81"

mkdir -p "${OUTPUT_DIR}"

torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=2 \
  --master_port 29651 \
  -m bev_wan.training.train_multiview \
  --config "${CONFIG}" \
  --output-dir "${OUTPUT_DIR}"

echo "===== train_log.jsonl ====="
tail -n 20 "${OUTPUT_DIR}/train_log.jsonl"
```

`chmod +x scripts/run_smoke_multiview_gpu67.sh`.

---

## 4. Smoke test bring-up loop

### 4.1 The single command

```bash
bash /DATA/lulin/BEVTail/scripts/run_smoke_multiview_gpu67.sh \
  2>&1 | tee /DATA/lulin/BEVTail/runs/multiview_smoke_2gpu_t81/launch.log
```

### 4.2 What success looks like

The JSONL log at
`/DATA/lulin/BEVTail/runs/multiview_smoke_2gpu_t81/train_log.jsonl`
contains 3 lines, all with finite `loss`, and the first line has a
`ddp_probe` block where:

- `local_grad_norms` has length 2 and the two values **differ** (each
  rank computed grads on its own batch with `no_sync()`).
- `synced_grad_norms` has length 2 and the two values are **equal to
  each other** (DDP all-reduce happened).

`memory_gb` per rank should be < 95 GB.

### 4.3 Iteration playbook (when it does NOT work first try)

Follow this loop. Do NOT skip steps. After each fix, re-run the smoke.

| Symptom | First-line diagnosis | Fix |
|---|---|---|
| `CUDA OOM` during VAE encode | T=81 single-shot VAE encode of 6 cameras at 384x672 is the spike | Encode views one at a time inside the no-grad block; concat after |
| `CUDA OOM` during decoder forward | Activations through 40 Wan blocks now have gradient path (LoRA) | Confirm `wan_multiview_decoder.enable_gradient_checkpointing()` was called and wraps every Wan block; if still OOM, drop CVA from 8 to 6 layers: `(5, 11, 17, 23, 29, 35)`. **Do not change T=81, do not disable LoRA.** |
| `CUDA OOM` during backward | Optimizer state for new modules + LoRA too large | Confirm AdamW state is on GPU (default); if still OOM, switch new-module group to AdamW8bit (bitsandbytes) — keep LoRA group fp32 |
| `LoRA gradient is None` for some `lora_B` | Some self-attn linear was skipped during injection (name pattern mismatch) | Print Wan's `named_modules()` after load; verify q/k/v/o naming and adjust `target_substrings` |
| `forward equality test fails` after LoRA injection but before training | LoRA `B` not zero-initialized OR base linear's bias was modified | Re-check `LoRALinear.__init__` — `B` must be `nn.init.zeros_`, base bias must be left untouched |
| `RuntimeError: Expected all tensors to be on the same device` | Plücker computed on CPU, hidden on GPU | Move plucker tensor to device before passing in |
| `Expected scalar type BFloat16 but found Float` | Mixed dtype in CVA / PluckerMLP | Cast plucker to bf16 before MLP, or run MLP in fp32 and cast output |
| Loss is NaN at step 1 | Time embedding broken for per-view shape | Print shapes inside `_prepare_time`; ensure `e0` ends up `(B*V, 6, dim)` and `e` ends up `(B*V, dim)` |
| `find_unused_parameters` error from DDP | A trainable param had no gradient (e.g. visibility head with weight 0 loss) | Either set its loss weight > 0 in smoke, OR pass `find_unused_parameters=True` ONLY in the multiview DDP wrapper |
| `RuntimeError: NCCL ... unhandled cuda error` | NCCL P2P over PCIe between GPU 6 and GPU 7 | `export NCCL_P2P_LEVEL=SYS`; if persists, `export NCCL_P2P_DISABLE=1` and accept slower allreduce |
| ddp_probe missing from log | `wan_multiview_decoder` not DDP-wrapped, so `.no_sync()` falls back | Verify `wrap_multiview_for_ddp` was called and replaces `components.wan_multiview_decoder` in place |
| Hang at `barrier()` after step 3 | One rank crashed silently during checkpoint save | Check stderr; ensure `save_checkpoint` only runs on `is_main_process()` and others wait at barrier |
| `KeyError: 'text_emb'` from dataset | Default text cache not loaded | Confirm `text_emb_cache_root` points at `/DATA/lulin/BEVTail/text_cache` and `default.pt` exists |
| `FileNotFoundError` on a UUID dir | `max_items=4` selected a UUID without 6 cameras | Add a stricter UUID filter, or set `uuid_allowlist_json` to a manually verified subset |
| Step takes > 5 minutes | Wan transformer running fp32 on CPU somewhere | Confirm `param_dtype=bf16`, `device=cuda:local_rank`, and the autocast wraps the whole forward |

### 4.4 Stop condition (definition of done for this plan)

All three of the following must hold:

1. The bash command above exits with code 0.
2. `train_log.jsonl` has exactly 3 entries, all with finite `loss`,
   `grad_norm > 0`, and `memory_gb < 95`.
3. The first entry's `ddp_probe`:
   - `len(local_grad_norms) == 2`
   - `len(synced_grad_norms) == 2`
   - `abs(synced_grad_norms[0] - synced_grad_norms[1]) < 1e-3`
   - `local_grad_norms[0] != local_grad_norms[1]` (different by at least 1%)

When all three hold, write a short note in
`bev_wan/JOURNAL.md` summarizing what was built, the smoke run path, and
hand off to the next stage (real training + LoRA at step 4000).

---

## 5. Out of scope for this plan

- **No visibility GT computation** (LiDAR-projected mask). Wired up but
  weight 0; a separate ticket builds the GT pipeline.
- **No depth aux loss**. Same reason.
- **No real ego-pose plumbing**. We use identity ego pose for V1 smoke;
  real pose ingestion is a follow-up.
- **No cross-time CVA**. Per-timestep only. Cross-time information
  transfer happens via Wan's existing temporal self-attention seeing
  CVA-mixed tokens (multi-hop, see §1.6).
- **No epipolar mask in CVA**. Soft Plücker bias only (with learnable
  `alpha`).
- **No FSDP**. Two GPUs at 97 GB each fit the model with DDP + grad
  ckpt. FSDP is a follow-up if we scale to many GPUs.
- **No dynamic/static separation**. V2.
- **No long-tail single-view inference**. V2 (Phase 8 of the original
  10-phase doc).
- **LoRA covers self-attention QKVO only.** Cross-attention and FFN
  adaptation is a follow-up if real-training ablations show CVA + self
  LoRA leaves quality on the table.

---

## 6. Sequence summary (one-page recap)

1. Phase 0 — sanity-check env, GPUs, checkpoints, data.
2. Phase 1 — write `models/plucker.py` + tests; verify rays unit-length.
3. Phase 2 — write `models/cam_id_embed.py` (CamIDEmbed + PluckerMLP,
   both zero-init friendly).
4. Phase 3 — write `models/cross_view_attention.py` with zero-init
   `to_out` and learnable Plücker bias scale `alpha`.
5. Phase 4 — write `models/visibility_head.py` (zero-init head).
6. Phase 4.5 — write `models/wan_lora.py`: rank-32 LoRA on
   self-attn QKVO, B zero-init, base frozen. Verify "no-op at init".
7. Phase 5 — write `models/wan_multiview_decoder.py`; LoRA injected at
   construction; assert "zero-init equivalence to vanilla Wan" in a
   unit test (must pass with LoRA injected).
8. Phase 6 — write `training/losses/masked_flow_match.py`.
9. Phase 7 — write `training/dataset_multiview.py`, t=10 s anchor,
   reusing existing rig/video/text utilities. Identity ego-pose for V1.
9.5. Phase 7.5 — write Qwen3-VL caption + per-uuid umT5 precompute
   scripts; run them on the 4 smoke UUIDs and verify per-uuid `.pt`
   files exist before launching the smoke.
10. Phase 8 — write `training/forward_multiview.py` (no LiDAR, no depth).
11. Phase 9 — write `training/train_multiview.py` with two-group AdamW
    (lr_new=1e-4, lr_lora=2e-5, warmup 2000, cosine to 0.1x), local
    `wrap_multiview_for_ddp`.
12. Phase 10 — write `configs/multiview_smoke_2gpu_t81.yaml`.
13. Phase 11 — write `scripts/run_smoke_multiview_gpu67.sh`.
14. Run smoke. Iterate using §4.3 until §4.4 stop condition holds.
