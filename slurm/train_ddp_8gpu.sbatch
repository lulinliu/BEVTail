#!/bin/bash
#SBATCH -J bevwan_ddp8
#SBATCH -p long
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH -t 24:00:00
#SBATCH -o /scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN/slurm_logs/bevwan_ddp8_%j.log

set -euo pipefail

REPO_ROOT="/scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN"
TORCHRUN_BIN="/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/torchrun"

RUN_NAME="${RUN_NAME:?RUN_NAME is required}"
CONFIG_PATH="${CONFIG_PATH:?CONFIG_PATH is required}"
OUTPUT_DIR="${REPO_ROOT}/runs/${RUN_NAME}"
NUM_STEPS="${NUM_STEPS:-}"
SAVE_EVERY="${SAVE_EVERY:-}"
PREVIEW_EVERY="${PREVIEW_EVERY:-}"
MASTER_PORT="${MASTER_PORT:-29651}"

mkdir -p "${REPO_ROOT}/slurm_logs"
mkdir -p "${OUTPUT_DIR}"

cd "${REPO_ROOT}"
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

TRAIN_CMD=(
  "${TORCHRUN_BIN}"
  --standalone
  --nnodes=1
  --nproc_per_node=8
  --master_port "${MASTER_PORT}"
  -m bev_wan.training.train
  --config "${CONFIG_PATH}"
  --output-dir "${OUTPUT_DIR}"
)

if [[ -n "${NUM_STEPS}" ]]; then
  TRAIN_CMD+=(--num-steps "${NUM_STEPS}")
fi
if [[ -n "${SAVE_EVERY}" ]]; then
  TRAIN_CMD+=(--save-every "${SAVE_EVERY}")
fi
if [[ -n "${PREVIEW_EVERY}" ]]; then
  TRAIN_CMD+=(--preview-every "${PREVIEW_EVERY}")
fi

echo "RUN_NAME=${RUN_NAME}"
echo "CONFIG_PATH=${CONFIG_PATH}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
nvidia-smi

exec "${TRAIN_CMD[@]}"
