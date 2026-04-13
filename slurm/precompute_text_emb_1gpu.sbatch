#!/bin/bash
#SBATCH -J bevwan_txtcache
#SBATCH -p short
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH -t 02:00:00
#SBATCH -o /scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN/slurm_logs/bevwan_txtcache_%j.log

set -euo pipefail

REPO_ROOT="/scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN"
PYTHON_BIN="/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python"
CHECKPOINT_DIR="${REPO_ROOT}/checkpoints/Wan2.1-T2V-14B"
OUT_DIR="${REPO_ROOT}/text_cache"
PROMPTS_JSON="${REPO_ROOT}/slurm/prompts_default_null.json"

mkdir -p "${REPO_ROOT}/slurm_logs"
mkdir -p "${OUT_DIR}"

cd "${REPO_ROOT}"
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

echo "precomputing text embeddings into ${OUT_DIR}"
nvidia-smi

${PYTHON_BIN} -m bev_wan.scripts.precompute_text_emb \
  --umt5-path "${CHECKPOINT_DIR}/models_t5_umt5-xxl-enc-bf16.pth" \
  --tokenizer-path "${CHECKPOINT_DIR}/google/umt5-xxl" \
  --out-dir "${OUT_DIR}" \
  --prompts-json "${PROMPTS_JSON}" \
  --device cuda \
  --max-length 256

echo "generated files:"
find "${OUT_DIR}" -maxdepth 1 -type f -name '*.pt' | sort
