#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

# shellcheck disable=SC1091
source "${ROOT_DIR}/scripts/cuda_env.sh"
prepend_ld_library_path

export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-${ROOT_DIR}/.cache/huggingface}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-1.7B}"
MODEL_DIR="${MODEL_DIR:-${ROOT_DIR}/models/Qwen3-1.7B}"
MODEL_PATH="${MODEL_PATH:-${MODEL_DIR}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-1.7b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
API_KEY="${API_KEY:-local-qwen3}"
DTYPE="${DTYPE:-auto}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
CPU_OFFLOAD_GB="${CPU_OFFLOAD_GB:-0}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
ENABLE_REASONING="${ENABLE_REASONING:-0}"
ENABLE_AUTO_TOOL_CHOICE="${ENABLE_AUTO_TOOL_CHOICE:-1}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-hermes}"
TOOL_PARSER_PLUGIN="${TOOL_PARSER_PLUGIN:-}"
VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
UVICORN_LOG_LEVEL="${UVICORN_LOG_LEVEL:-warning}"
TRANSFORMERS_VERBOSITY="${TRANSFORMERS_VERBOSITY:-warning}"
DISABLE_UVICORN_ACCESS_LOG="${DISABLE_UVICORN_ACCESS_LOG:-1}"
DISABLE_VLLM_REQUEST_LOG="${DISABLE_VLLM_REQUEST_LOG:-1}"
DISABLE_VLLM_STATS_LOG="${DISABLE_VLLM_STATS_LOG:-1}"
STARTUP_SUMMARY="${STARTUP_SUMMARY:-0}"
ALLOW_REMOTE_MODEL="${ALLOW_REMOTE_MODEL:-0}"

export VLLM_LOGGING_LEVEL
export TRANSFORMERS_VERBOSITY

if [ ! -x "${ROOT_DIR}/.venv/bin/vllm" ]; then
  echo "Missing .venv/bin/vllm. Run ./scripts/setup.sh first."
  exit 1
fi

VLLM_HELP="$("${ROOT_DIR}/.venv/bin/vllm" serve --help 2>&1 || true)"

supports_vllm_arg() {
  grep -q -- "$1" <<<"${VLLM_HELP}"
}

supports_qwen3_reasoning_parser() {
  "${ROOT_DIR}/.venv/bin/python" - <<'PY'
from packaging.version import Version
import sys
import vllm

version = Version(getattr(vllm, "__version__", "0"))
sys.exit(0 if version >= Version("0.9.0") else 1)
PY
}

if [ -d "${MODEL_PATH}" ]; then
  MODEL_DIR="${MODEL_PATH}" VERIFY_MODEL_QUIET=1 "${ROOT_DIR}/scripts/verify_model.sh"
elif [ "${ALLOW_REMOTE_MODEL}" = "1" ] && [ "${MODEL_PATH}" = "${MODEL_ID}" ]; then
  echo "ALLOW_REMOTE_MODEL=1, vLLM may access HF_ENDPOINT during startup."
else
  echo "Local model directory not found: ${MODEL_PATH}"
  echo "Run ./scripts/download_model.sh first."
  echo "Remote model fallback is disabled for servers without direct overseas access."
  echo "If you intentionally want vLLM to download at startup, set ALLOW_REMOTE_MODEL=1 and MODEL_PATH=${MODEL_ID}."
  exit 1
fi

ARGS=(
  serve "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --api-key "${API_KEY}"
  --dtype "${DTYPE}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --trust-remote-code
)

if supports_vllm_arg "--cpu-offload-gb"; then
  ARGS+=(--cpu-offload-gb "${CPU_OFFLOAD_GB}")
elif [ "${CPU_OFFLOAD_GB}" != "0" ]; then
  echo "Warning: this vLLM version does not support --cpu-offload-gb; ignoring CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB}."
fi

if [ "${ENFORCE_EAGER}" = "1" ]; then
  if supports_vllm_arg "--enforce-eager"; then
    ARGS+=(--enforce-eager)
  else
    echo "Warning: this vLLM version does not support --enforce-eager; ignoring ENFORCE_EAGER=1."
  fi
fi

if [ "${ENABLE_REASONING}" = "1" ]; then
  if supports_vllm_arg "--reasoning-parser" && supports_qwen3_reasoning_parser; then
    ARGS+=(--reasoning-parser qwen3)
  else
    echo "Warning: this vLLM version does not support --reasoning-parser qwen3; skipping reasoning parser."
  fi
fi

if [ "${ENABLE_AUTO_TOOL_CHOICE}" = "1" ]; then
  if supports_vllm_arg "--enable-auto-tool-choice" && supports_vllm_arg "--tool-call-parser"; then
    ARGS+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
    if [ -n "${TOOL_PARSER_PLUGIN}" ]; then
      if supports_vllm_arg "--tool-parser-plugin"; then
        ARGS+=(--tool-parser-plugin "${TOOL_PARSER_PLUGIN}")
      else
        echo "Warning: this vLLM version does not support --tool-parser-plugin; ignoring TOOL_PARSER_PLUGIN=${TOOL_PARSER_PLUGIN}."
      fi
    fi
  else
    echo "Warning: this vLLM version does not support auto tool choice; requests with tool_choice=auto will fail."
  fi
fi

if supports_vllm_arg "--uvicorn-log-level"; then
  ARGS+=(--uvicorn-log-level "${UVICORN_LOG_LEVEL}")
fi

if [ "${DISABLE_UVICORN_ACCESS_LOG}" = "1" ]; then
  if supports_vllm_arg "--disable-uvicorn-access-log"; then
    ARGS+=(--disable-uvicorn-access-log)
  else
    echo "Warning: this vLLM version does not support --disable-uvicorn-access-log; uvicorn access logs may still appear."
  fi
fi

if [ "${DISABLE_VLLM_REQUEST_LOG}" = "1" ]; then
  if supports_vllm_arg "--disable-log-requests"; then
    ARGS+=(--disable-log-requests)
  fi
fi

if [ "${DISABLE_VLLM_STATS_LOG}" = "1" ]; then
  if supports_vllm_arg "--disable-log-stats"; then
    ARGS+=(--disable-log-stats)
  fi
fi

if [ "${STARTUP_SUMMARY}" = "1" ]; then
  echo "Starting vLLM:"
  echo "  GPU_ID=${CUDA_VISIBLE_DEVICES}"
  echo "  MODEL_PATH=${MODEL_PATH}"
  echo "  URL=http://${HOST}:${PORT}/v1"
  echo "  MODEL=${SERVED_MODEL_NAME}"
  echo "  GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION}"
  echo "  CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB}"
  echo "  MAX_MODEL_LEN=${MAX_MODEL_LEN}"
  echo "  ENABLE_AUTO_TOOL_CHOICE=${ENABLE_AUTO_TOOL_CHOICE}"
  echo "  TOOL_CALL_PARSER=${TOOL_CALL_PARSER}"
  echo "  VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL}"
  echo "  UVICORN_LOG_LEVEL=${UVICORN_LOG_LEVEL}"
  echo "  TRANSFORMERS_VERBOSITY=${TRANSFORMERS_VERBOSITY}"
  echo "  LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
  echo "  MAX_NUM_SEQS=${MAX_NUM_SEQS}"
  echo
fi

exec "${ROOT_DIR}/.venv/bin/vllm" "${ARGS[@]}"
