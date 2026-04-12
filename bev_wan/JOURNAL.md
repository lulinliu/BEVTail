# BEV_WAN Journal

## 2026-04-12 18:27  Phase 1.0  CPU gating and frozen-wrapper contracts

**What I did**: Implemented initial `wan_backbone.py`, `wan_vae.py`, `umt5_bridge.py`, and `precompute_text_emb.py` wrappers against the official Wan2.1 APIs. Added CPU-only fake-backend tests, marked real-weight tests as `requires_gpu`/`requires_wan_checkpoints`, and changed `verify_checkpoints` to print `skipped: no cuda` and exit 0 on this machine.
**Tests run**: `python -m bev_wan.scripts.verify_checkpoints` → skipped: no cuda (exit 0); `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -v tests/unit/test_wan_backbone_load.py tests/unit/test_wan_vae_roundtrip.py tests/unit/test_umt5_encode.py` → 4 passed, 5 skipped
**Next**: Start Phase 2 by reading the BEV pipeline module specs and writing the first failing CPU tests for LSS, BEV encoder, frustum sampler, projector, and depth head.
**Decisions**: Followed the approved GPU-gating plan: real checkpoint tests remain in the repo but skip cleanly on no-CUDA hosts; CPU acceptance is based on mock/synthetic contract tests.
