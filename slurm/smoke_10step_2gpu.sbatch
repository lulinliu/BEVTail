#!/bin/bash
#SBATCH -J bevwan_smoke2g
#SBATCH -p short
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:H200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH -t 00:30:00
#SBATCH -o /scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN/slurm_logs/bevwan_smoke2g_%j.log

set -euo pipefail

REPO_ROOT="/scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN"
PYTHON_BIN="/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python"
TORCHRUN_BIN="/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/torchrun"
DATA_ROOT="/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid"
TEXT_CACHE_ROOT="${REPO_ROOT}/text_cache"
LIDAR_BEV_CACHE_ROOT="${LIDAR_BEV_CACHE_ROOT:-}"
CAMERA_DEPTH_CACHE_ROOT="${CAMERA_DEPTH_CACHE_ROOT:-/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/.worktrees/lulin-6cam-bev-world-model-v1/lidar_6cam_depth_cache_h384_w672/fullseq_h_384_w_672}"
UUID_ALLOWLIST_JSON="${REPO_ROOT}/slurm/smoke_2uuids.json"

RUN_NAME="${RUN_NAME:-phase9_smoke_2gpu_try1}"
OUTPUT_DIR="${REPO_ROOT}/runs/${RUN_NAME}"
NUM_STEPS="${NUM_STEPS:-10}"
SAVE_EVERY="${SAVE_EVERY:-10}"
PREVIEW_EVERY="${PREVIEW_EVERY:-0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_ITEMS="${MAX_ITEMS:-2}"
NUM_WORKERS="${NUM_WORKERS:-0}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
SEED="${SEED:-42}"
MASTER_PORT="${MASTER_PORT:-29641}"

mkdir -p "${REPO_ROOT}/slurm_logs"
mkdir -p "${OUTPUT_DIR}"

cd "${REPO_ROOT}"
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

echo "RUN_NAME=${RUN_NAME}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "NUM_STEPS=${NUM_STEPS}"
echo "SAVE_EVERY=${SAVE_EVERY}"
echo "BATCH_SIZE=${BATCH_SIZE}"
echo "MASTER_PORT=${MASTER_PORT}"
echo "LIDAR_BEV_CACHE_ROOT=${LIDAR_BEV_CACHE_ROOT}"
echo "CAMERA_DEPTH_CACHE_ROOT=${CAMERA_DEPTH_CACHE_ROOT}"
nvidia-smi

TRAIN_CMD=(
  "${TORCHRUN_BIN}"
  --standalone \
  --nnodes=1 \
  --nproc_per_node=2 \
  --master_port "${MASTER_PORT}" \
  -m bev_wan.training.train \
  --data-root "${DATA_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --text-emb-cache-root "${TEXT_CACHE_ROOT}" \
  --camera-lidar-depth-cache-root "${CAMERA_DEPTH_CACHE_ROOT}" \
  --uuid-allowlist-json "${UUID_ALLOWLIST_JSON}" \
  --num-steps "${NUM_STEPS}" \
  --save-every "${SAVE_EVERY}" \
  --preview-every "${PREVIEW_EVERY}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --max-items "${MAX_ITEMS}" \
  --learning-rate "${LEARNING_RATE}" \
  --seed "${SEED}"
)

if [[ -n "${LIDAR_BEV_CACHE_ROOT}" ]]; then
  TRAIN_CMD+=(--lidar-bev-cache-root "${LIDAR_BEV_CACHE_ROOT}")
fi

"${TRAIN_CMD[@]}"

echo "training log:"
tail -n 20 "${OUTPUT_DIR}/train_log.jsonl"
