#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/../.. && pwd)"
CHECKPOINT_ROOT="${REPO_ROOT}/checkpoints"
TARGET_DIR="${CHECKPOINT_ROOT}/Wan2.1-T2V-14B"

mkdir -p "${CHECKPOINT_ROOT}"

echo "Downloading Wan2.1-T2V-14B checkpoints into: ${TARGET_DIR}"
echo "This uses the official Hugging Face repository referenced by Wan2.1/README.md."

if ! command -v hf >/dev/null 2>&1; then
  echo "hf CLI is not installed. Install it with:"
  echo "  python -m pip install \"huggingface_hub[cli]\""
  exit 1
fi

hf download Wan-AI/Wan2.1-T2V-14B --local-dir "${TARGET_DIR}"
