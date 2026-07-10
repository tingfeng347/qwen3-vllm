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

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-${ROOT_DIR}/.cache/huggingface}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-1.7B}"
MODELSCOPE_MODEL_ID="${MODELSCOPE_MODEL_ID:-Qwen/Qwen3-1.7B}"
MODEL_DIR="${MODEL_DIR:-${ROOT_DIR}/models/Qwen3-1.7B}"
DOWNLOAD_SOURCE="${DOWNLOAD_SOURCE:-modelscope}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-2}"
HF_REVISION="${HF_REVISION:-main}"
MODELSCOPE_REVISION="${MODELSCOPE_REVISION:-}"
CURL_RETRY="${CURL_RETRY:-20}"
CURL_RETRY_DELAY="${CURL_RETRY_DELAY:-10}"
CURL_CONNECT_TIMEOUT="${CURL_CONNECT_TIMEOUT:-30}"

mkdir -p "$(dirname "${MODEL_DIR}")" "${HF_HOME}"

download_with_modelscope() {
  local modelscope_cli help_text local_dir_flag supports_positional_repo supports_model_flag supports_max_workers
  if [ -x "${ROOT_DIR}/.venv/bin/modelscope" ]; then
    modelscope_cli="${ROOT_DIR}/.venv/bin/modelscope"
  elif command -v modelscope >/dev/null 2>&1; then
    modelscope_cli="modelscope"
  else
    echo "Missing ModelScope CLI. Run ./scripts/setup.sh first."
    exit 1
  fi

  echo "Using ModelScope model: ${MODELSCOPE_MODEL_ID}"
  echo "Downloading to: ${MODEL_DIR}"

  help_text="$("${modelscope_cli}" download --help 2>&1 || true)"

  if grep -q -- "--local-dir" <<<"${help_text}"; then
    local_dir_flag="--local-dir"
  elif grep -q -- "--local_dir" <<<"${help_text}"; then
    local_dir_flag="--local_dir"
  else
    echo "ModelScope CLI does not expose --local-dir or --local_dir."
    echo "Upgrade modelscope, or check: ${modelscope_cli} download --help"
    exit 1
  fi

  supports_positional_repo=0
  supports_model_flag=0
  supports_max_workers=0
  grep -q "repo_id" <<<"${help_text}" && supports_positional_repo=1
  grep -q -- "--model" <<<"${help_text}" && supports_model_flag=1
  grep -q -- "--max-workers\|--max_workers" <<<"${help_text}" && supports_max_workers=1

  cmd=("${modelscope_cli}" download)
  if [ "${supports_positional_repo}" = "1" ]; then
    cmd+=("${MODELSCOPE_MODEL_ID}")
  elif [ "${supports_model_flag}" = "1" ]; then
    cmd+=(--model "${MODELSCOPE_MODEL_ID}")
  else
    echo "Cannot determine ModelScope download syntax."
    echo "Please check: ${modelscope_cli} download --help"
    exit 1
  fi

  if [ -n "${MODELSCOPE_REVISION}" ]; then
    cmd+=(--revision "${MODELSCOPE_REVISION}")
  fi

  cmd+=("${local_dir_flag}" "${MODEL_DIR}")

  if [ "${supports_max_workers}" = "1" ]; then
    cmd+=(--max-workers "${HF_MAX_WORKERS}")
  fi

  echo "ModelScope command: ${cmd[*]}"
  "${cmd[@]}"
}

download_with_huggingface() {
  local hf_cli
  if [ -x "${ROOT_DIR}/.venv/bin/hf" ]; then
    hf_cli="${ROOT_DIR}/.venv/bin/hf"
  elif command -v hf >/dev/null 2>&1; then
    hf_cli="hf"
  else
    echo "Missing hf CLI. Run ./scripts/setup.sh first."
    exit 1
  fi

  echo "Using Hugging Face endpoint: ${HF_ENDPOINT}"
  echo "Using Hugging Face home: ${HF_HOME}"
  echo "Disable Hugging Face Xet/CAS: ${HF_HUB_DISABLE_XET}"
  echo "Hugging Face max workers: ${HF_MAX_WORKERS}"
  echo "Downloading ${MODEL_ID} to ${MODEL_DIR}"

  COMMON_FILES=(
    ".gitattributes"
    "LICENSE"
    "README.md"
    "config.json"
    "generation_config.json"
    "merges.txt"
    "model.safetensors.index.json"
    "tokenizer_config.json"
    "vocab.json"
  )

  "${hf_cli}" download "${MODEL_ID}" "${COMMON_FILES[@]}" \
    --local-dir "${MODEL_DIR}" \
    --max-workers "${HF_MAX_WORKERS}"

  if ! command -v curl >/dev/null 2>&1; then
    echo "Missing curl. Install curl first, or download model weights manually."
    exit 1
  fi

  WEIGHT_FILES="$("${ROOT_DIR}/.venv/bin/python" - "${MODEL_DIR}/model.safetensors.index.json" <<'PY'
import json
import sys
from pathlib import Path

index_file = Path(sys.argv[1])
index = json.loads(index_file.read_text())
for name in sorted(set(index.get("weight_map", {}).values())):
    print(name)
PY
  )"

  for file_name in ${WEIGHT_FILES}; do
    target="${MODEL_DIR}/${file_name}"
    url="${HF_ENDPOINT}/${MODEL_ID}/resolve/${HF_REVISION}/${file_name}"
    echo
    echo "Downloading weight with curl resume: ${file_name}"
    echo "URL: ${url}"
    curl --fail --location --continue-at - \
      --retry "${CURL_RETRY}" \
      --retry-delay "${CURL_RETRY_DELAY}" \
      --retry-all-errors \
      --connect-timeout "${CURL_CONNECT_TIMEOUT}" \
      --output "${target}" \
      "${url}"
  done
}

echo "Download source: ${DOWNLOAD_SOURCE}"

case "${DOWNLOAD_SOURCE}" in
  modelscope)
    download_with_modelscope
    ;;
  huggingface)
    download_with_huggingface
    ;;
  *)
    echo "Unsupported DOWNLOAD_SOURCE=${DOWNLOAD_SOURCE}. Use modelscope or huggingface."
    exit 1
    ;;
esac

echo
echo "Model downloaded to: ${MODEL_DIR}"
"${ROOT_DIR}/scripts/verify_model.sh"
