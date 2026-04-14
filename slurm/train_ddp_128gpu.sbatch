#!/bin/bash
#SBATCH -J bevwan_ddp_128g
#SBATCH -p long
#SBATCH -N 16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH -t 16:00:00
#SBATCH -o /scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN/slurm_logs/bevwan_ddp128_%j.log

set -euo pipefail

REPO_ROOT="/scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN"
TORCHRUN_BIN="/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/torchrun"

RUN_NAME="${RUN_NAME:?RUN_NAME is required}"
CONFIG_PATH="${CONFIG_PATH:?CONFIG_PATH is required}"
NUM_NODES="${NUM_NODES:-16}"
OUTPUT_DIR="${REPO_ROOT}/runs/${RUN_NAME}"
NUM_STEPS="${NUM_STEPS:-}"
SAVE_EVERY="${SAVE_EVERY:-}"
PREVIEW_EVERY="${PREVIEW_EVERY:-}"
MASTER_PORT="${MASTER_PORT:-29661}"
MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)}"

mkdir -p "${REPO_ROOT}/slurm_logs"
mkdir -p "${OUTPUT_DIR}"

cd "${REPO_ROOT}"
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

echo "RUN_NAME=${RUN_NAME}"
echo "CONFIG_PATH=${CONFIG_PATH}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "MASTER_ADDR=${MASTER_ADDR}"
echo "NUM_NODES=${NUM_NODES}"
nvidia-smi

export REPO_ROOT TORCHRUN_BIN CONFIG_PATH OUTPUT_DIR NUM_NODES NUM_STEPS SAVE_EVERY PREVIEW_EVERY MASTER_ADDR MASTER_PORT

srun \
  --ntasks="${NUM_NODES}" \
  --ntasks-per-node=1 \
  --kill-on-bad-exit=1 \
  bash -lc '
    set -euo pipefail
    cd "${REPO_ROOT}"

    echo "LAUNCH_HOST=$(hostname) NODE_RANK=${SLURM_PROCID} MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT}"

    TRAIN_CMD=(
      "${TORCHRUN_BIN}"
      --nnodes "${NUM_NODES}"
      --node_rank "${SLURM_PROCID}"
      --nproc_per_node=8
      --rdzv_backend c10d
      --rdzv_endpoint "${MASTER_ADDR}:${MASTER_PORT}"
      --rdzv_id "${SLURM_JOB_ID}"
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

    exec "${TRAIN_CMD[@]}"
  '
