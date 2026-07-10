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

PORT="${PORT:-8000}"
MODEL_DIR="${MODEL_DIR:-${ROOT_DIR}/models/Qwen3-1.7B}"
MODEL_PATH="${MODEL_PATH:-${MODEL_DIR}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-1.7b}"

collect_pids_by_port() {
  local pids=()

  if command -v lsof >/dev/null 2>&1; then
    mapfile -t pids < <(lsof -tiTCP:"${PORT}" -sTCP:LISTEN 2>/dev/null || true)
  elif command -v ss >/dev/null 2>&1; then
    mapfile -t pids < <(ss -lntp "sport = :${PORT}" 2>/dev/null \
      | sed -n 's/.*pid=\([0-9]\+\).*/\1/p' \
      | sort -u)
  else
    return 0
  fi

  for pid in "${pids[@]}"; do
    if ps -p "${pid}" -o args= 2>/dev/null | grep -Eq '(^|/| )vllm( |$)|vllm.*serve'; then
      echo "${pid}"
    fi
  done
}

collect_pids_by_project() {
  pgrep -f "vllm.*serve.*(${ROOT_DIR}|${MODEL_PATH}|${SERVED_MODEL_NAME})" 2>/dev/null || true
}

wait_for_exit() {
  local pid="$1"
  local timeout="${2:-15}"
  local elapsed=0

  while kill -0 "${pid}" 2>/dev/null; do
    if [ "${elapsed}" -ge "${timeout}" ]; then
      return 1
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done

  return 0
}

mapfile -t PIDS < <(
  {
    collect_pids_by_port
    collect_pids_by_project
  } | awk 'NF && !seen[$0]++'
)

if [ "${#PIDS[@]}" -eq 0 ]; then
  echo "No vLLM service found for this project."
  echo "Checked port: ${PORT}"
  echo "Checked project: ${ROOT_DIR}"
  exit 0
fi

echo "Stopping vLLM service:"
echo "  PORT=${PORT}"
echo "  MODEL_PATH=${MODEL_PATH}"
echo "  SERVED_MODEL_NAME=${SERVED_MODEL_NAME}"
echo "  PIDS=${PIDS[*]}"

for pid in "${PIDS[@]}"; do
  if kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" 2>/dev/null || true
  fi
done

FAILED=()
for pid in "${PIDS[@]}"; do
  if ! wait_for_exit "${pid}" 15; then
    FAILED+=("${pid}")
  fi
done

if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "Force killing unresponsive PIDs: ${FAILED[*]}"
  for pid in "${FAILED[@]}"; do
    kill -9 "${pid}" 2>/dev/null || true
  done
fi

echo "vLLM service stopped."
