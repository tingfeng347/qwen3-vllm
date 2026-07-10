#!/usr/bin/env bash
set -euo pipefail

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found. This server may not have NVIDIA driver installed."
  exit 1
fi

nvidia-smi
