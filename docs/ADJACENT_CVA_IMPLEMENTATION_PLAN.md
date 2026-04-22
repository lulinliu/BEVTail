# Adjacent Cross-View Attention Implementation Plan

## Goal

Replace the current all-view dense Cross-View Attention (CVA) with an
adjacent-view, edge-wise CVA implementation.

The current CVA reshapes each latent timestep into one sequence containing all
6 camera views:

```text
seq = 6 * 24 * 42 = 6048 tokens
attention cost per timestep ~= 6048^2
```

That lets every view directly attend to every other view, including pairs with
little or no physical overlap such as front <-> rear. Plucker bias can reduce
the attention weight for those pairs, but the dense attention and dense
pairwise ray-distance tensor are still allocated.

The new implementation should only compute cross-view attention along adjacent
camera edges. Non-adjacent information can still propagate through multiple CVA
layers by multi-hop message passing.

## Camera Graph

Use the 6-camera ring graph:

```text
front -> front_left -> rear_left -> rear -> rear_right -> front_right -> front
```

Default undirected edges:

```python
ADJACENT_VIEW_EDGES = (
    (0, 1),  # front <-> front_left
    (0, 2),  # front <-> front_right
    (1, 3),  # front_left <-> rear_left
    (3, 5),  # rear_left <-> rear
    (5, 4),  # rear <-> rear_right
    (4, 2),  # rear_right <-> front_right
)
```

Keep the exact camera index mapping aligned with
`bev_wan/data/rig_parquet.py`. If the dataset camera order differs, update the
edge tuple to match the loader, not the diagram.

## Important Constraint

Do not implement this as a full `(6S, 6S)` attention with a mask.

Masking non-adjacent pairs preserves most of the memory problem because the
global attention matrix and global Plucker bias still have to exist. The
implementation must compute attention per edge:

```text
for each edge (src, dst):
    src tokens attend to dst tokens
    dst tokens attend to src tokens
accumulate residuals back into each view
```

For `S = 24 * 42 = 1008`, the cross-view attention complexity changes from:

```text
all-view:          (6S)^2 = 36S^2
adjacent directed: 6 edges * 2 * S^2 = 12S^2
```

This is roughly a 3x reduction in CVA attention and Plucker-bias memory.

## Files To Change

### 1. `bev_wan/models/cross_view_attention.py`

Refactor `CrossViewAttention` to support edge-wise attention.

Proposed constructor:

```python
class CrossViewAttention(nn.Module):
    def __init__(
        self,
        dim: int = 5120,
        num_heads: int = 40,
        view_edges: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        ...
```

Use the default ring edges when `view_edges is None`.

Proposed forward contract stays close to the current one:

```python
def forward(
    self,
    hidden: torch.Tensor,       # (B*V, T*S, dim)
    plucker: torch.Tensor,      # (B*V, T*S, 6)
    num_views: int,
    spatial_per_time: int,
    temporal: int,
) -> torch.Tensor:
    ...
```

Internal reshape:

```python
hidden_bvts = hidden.reshape(B, V, T, S, D)
plucker_bvts = plucker.reshape(B, V, T, S, 6)
```

Projection strategy:

1. Apply `LayerNorm` once to all `hidden_bvts`.
2. Project Q/K/V once for all tokens.
3. For each edge `(a, b)`, gather:
   - `q_a`, `k_b`, `v_b`, `plucker_a`, `plucker_b`
   - `q_b`, `k_a`, `v_a`, `plucker_b`, `plucker_a`
4. Compute directed attention for both directions.
5. Accumulate deltas into an output tensor shaped `(B, V, T, S, D)`.
6. Divide each view's accumulated delta by its degree, or use a learned/gated
   residual scale if needed later.
7. Run `to_out` on the accumulated delta and return `(B*V, T*S, D)`.

Memory-sensitive detail: compute Plucker bias per directed edge as
`(B*T, S, S)`, not globally as `(B*T, 6S, 6S)`.

Proposed helper:

```python
def pairwise_ray_distance_between(query_plucker, key_plucker, eps=1e-6):
    # query_plucker: (BT, Sq, 6)
    # key_plucker:   (BT, Sk, 6)
    # return:        (BT, Sq, Sk)
```

Keep the current `pairwise_ray_distance(plucker)` helper if tests rely on it,
but implement the edge-wise path with the asymmetric query/key helper.

### 2. `bev_wan/models/wan_multiview_decoder.py`

Pass the configured adjacent edges into every `CrossViewAttention` block.

Proposed changes:

```python
class WanMultiViewDecoder(nn.Module):
    ADJACENT_VIEW_EDGES = (...)

    def __init__(..., view_edges: tuple[tuple[int, int], ...] | None = None):
        self.view_edges = view_edges or self.ADJACENT_VIEW_EDGES
        self.cross_view_blocks = nn.ModuleList(
            [
                CrossViewAttention(
                    dim=wan_dim,
                    num_heads=wan_num_heads,
                    view_edges=self.view_edges,
                )
                for _ in self.CROSS_VIEW_INSERT_AT
            ]
        )
```

No change is needed to the call site inside `forward` if the edge list lives in
the module.

### 3. `bev_wan/training/train_multiview.py`

Expose the edge list only if configurability is useful. For the first pass,
hard-code the default ring graph in `WanMultiViewDecoder` to keep config churn
small.

If config support is added, use a simple list-of-pairs YAML shape:

```yaml
model:
  view_edges:
    - [0, 1]
    - [0, 2]
    - [1, 3]
    - [3, 5]
    - [5, 4]
    - [4, 2]
```

### 4. Tests

Update and add tests in `bev_wan/tests/test_cross_view_attention.py`.

Required tests:

1. `test_adjacent_cva_zero_init_returns_zero`
   - Existing zero-init behavior must remain true.

2. `test_adjacent_cva_gradients_flow`
   - Perturb `to_out`.
   - Confirm gradients reach `to_q`, `to_k`, `to_v`, `to_out`, and `alpha`.

3. `test_adjacent_cva_non_edges_do_not_affect_output`
   - Build a tiny `V=4` graph with edges `((0, 1),)`.
   - Change hidden tokens in view 3.
   - Confirm outputs for views 0 and 1 do not change.
   - This catches accidental fallback to all-view attention.

4. `test_adjacent_cva_matches_full_edge_loop_shape`
   - Use small dimensions: `B=1`, `V=6`, `T=2`, `S=4`, `D=16`.
   - Assert output shape is exactly input shape.

5. `test_pairwise_ray_distance_between_shape`
   - Query length and key length can differ.
   - Assert output shape `(BT, Sq, Sk)`.

Update `bev_wan/tests/test_wan_multiview_decoder.py` if constructor arguments
or trainable parameter counts change.

## Implementation Order

1. Add `ADJACENT_VIEW_EDGES` and `pairwise_ray_distance_between`.
2. Refactor `CrossViewAttention.forward` to project all views once, then loop
   over adjacent edges.
3. Preserve zero-init output behavior.
4. Add focused CPU tests for edge isolation and gradient flow.
5. Wire default edges through `WanMultiViewDecoder`.
6. Run CPU tests:

```bash
PYTHONPATH=. python -m pytest \
  bev_wan/tests/test_cross_view_attention.py \
  bev_wan/tests/test_wan_multiview_decoder.py -v
```

7. Run the smallest available CUDA smoke with the same T=81 config.
8. Compare `memory_gb` against the previous all-view CVA run.

## Acceptance Criteria

- CVA no longer constructs a `(B*T, 6S, 6S)` Plucker distance or attention
  mask.
- CVA computes only adjacent edge attention.
- Non-edge views cannot directly affect each other within a single CVA layer.
- Existing decoder output shapes remain unchanged.
- CPU tests pass.
- CUDA smoke either avoids OOM or reports a lower peak memory than all-view CVA.

## Notes

This change is architecture-correct for a camera ring and should be treated as
the first memory fix before reducing T, disabling LoRA, or dropping CVA layers.
If memory is still too high after this refactor, the next steps are:

1. Reduce CVA insertion count from 6 to 4.
2. Add activation CPU offload around CVA blocks.
3. Chunk each edge over query spatial tokens.

Those are secondary levers. The first-order fix is to stop allocating dense
all-view attention for camera pairs that should not directly communicate.
