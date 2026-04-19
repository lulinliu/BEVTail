#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/DATA/lulin/BEVTail"
cd "${REPO_ROOT}"

export PYTHONPATH=.
export PYTHONUNBUFFERED=1

CONFIG="${REPO_ROOT}/bev_wan/configs/multiview_smoke_2gpu_t81.yaml"
OUTPUT_DIR="${REPO_ROOT}/runs/multiview_smoke_2gpu_t81"

mkdir -p "${OUTPUT_DIR}"
rm -f "${OUTPUT_DIR}/train_log.jsonl"

# Precompute the 4 smoke UUID captions and per-UUID text embeddings on GPU 0.
CUDA_VISIBLE_DEVICES=0 python -m bev_wan.scripts.precompute_vlm_captions \
  --data-root /DATA/lulin/BEVTail/physical_ai_av_uuid_chunk_0001_384x672 \
  --max-uuids 4 \
  --device cuda:0

CUDA_VISIBLE_DEVICES=0 python -m bev_wan.scripts.precompute_per_uuid_text_emb \
  --data-root /DATA/lulin/BEVTail/physical_ai_av_uuid_chunk_0001_384x672 \
  --text-cache-root /DATA/lulin/BEVTail/text_cache \
  --umt5-path /DATA/lulin/BEVTail/checkpoints/Wan2.1-T2V-14B/models_t5_umt5-xxl-enc-bf16.pth \
  --max-uuids 4 \
  --device cuda:0

# Hard-pin smoke training to GPU 6 and 7. Inside torchrun they become cuda:0 and cuda:1.
export CUDA_VISIBLE_DEVICES=6,7
export BEV_WAN_DIST_BACKEND=gloo
export NCCL_DEBUG=WARN
export NCCL_P2P_LEVEL=SYS
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_NVLS_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8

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
