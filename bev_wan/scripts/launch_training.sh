#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

LAUNCHER="ddp-single-node"
RUN_NAME=""
CONFIG_PATH=""
NUM_STEPS=""
NUM_NODES=""
SAVE_EVERY=""
PREVIEW_EVERY=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  launch_training.sh --launcher {ddp-single-node,ddp-multi-node,ddp-128gpu} --run-name NAME --config PATH [options]

Options:
  --dry-run                 Print the sbatch command without submitting.
  --launcher VALUE         One of ddp-single-node, ddp-multi-node, ddp-128gpu.
  --run-name VALUE         Output run name under runs/.
  --config PATH            Training YAML config passed to bev_wan.training.train.
  --num-steps VALUE        Override run.num_steps.
  --nodes VALUE            Number of nodes for ddp-multi-node.
  --save-every VALUE       Override checkpoint cadence.
  --preview-every VALUE    Override preview cadence.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --launcher)
      LAUNCHER="$2"
      shift 2
      ;;
    --run-name)
      RUN_NAME="$2"
      shift 2
      ;;
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --num-steps)
      NUM_STEPS="$2"
      shift 2
      ;;
    --nodes)
      NUM_NODES="$2"
      shift 2
      ;;
    --save-every)
      SAVE_EVERY="$2"
      shift 2
      ;;
    --preview-every)
      PREVIEW_EVERY="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${RUN_NAME}" || -z "${CONFIG_PATH}" ]]; then
  echo "--run-name and --config are required" >&2
  usage >&2
  exit 2
fi

if [[ "${LAUNCHER}" == "ddp-single-node" ]]; then
  SBATCH_SCRIPT="${REPO_ROOT}/slurm/train_ddp_8gpu.sbatch"
  NUM_NODES="${NUM_NODES:-1}"
elif [[ "${LAUNCHER}" == "ddp-multi-node" ]]; then
  SBATCH_SCRIPT="${REPO_ROOT}/slurm/train_ddp_multinode.sbatch"
  NUM_NODES="${NUM_NODES:-2}"
elif [[ "${LAUNCHER}" == "ddp-128gpu" ]]; then
  SBATCH_SCRIPT="${REPO_ROOT}/slurm/train_ddp_128gpu.sbatch"
  NUM_NODES="${NUM_NODES:-16}"
else
  echo "unsupported launcher: ${LAUNCHER}" >&2
  exit 2
fi

SBATCH_CMD=(
  sbatch
  "--export=ALL,RUN_NAME=${RUN_NAME},CONFIG_PATH=${CONFIG_PATH},NUM_STEPS=${NUM_STEPS:-},NUM_NODES=${NUM_NODES},SAVE_EVERY=${SAVE_EVERY:-},PREVIEW_EVERY=${PREVIEW_EVERY:-}"
  "${SBATCH_SCRIPT}"
)

if [[ ${DRY_RUN} -eq 1 ]]; then
  printf '%s\n' "${SBATCH_CMD[*]}"
  exit 0
fi

exec "${SBATCH_CMD[@]}"
