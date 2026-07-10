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

PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TORCH_BACKEND="${TORCH_BACKEND:-cu124}"
VLLM_VERSION="${VLLM_VERSION:-0.8.5}"
TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION:-4.51.3}"
UV_PYTHON_DOWNLOADS="${UV_PYTHON_DOWNLOADS:-never}"
UV_VENV_CLEAR="${UV_VENV_CLEAR:-0}"

export UV_DEFAULT_INDEX
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export UV_PYTHON_DOWNLOADS

step() {
  echo
  echo "==> $*"
}

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed."
  echo "Install uv with your server's package manager, or upload a uv binary from another machine."
  echo "Do not rely on the overseas uv install script on servers without direct overseas access."
  exit 1
fi

step "Using uv: $(uv --version)"
step "Using Python version selector: ${PYTHON_VERSION}"
step "Using uv default package index: ${UV_DEFAULT_INDEX}"
step "Using torch backend: ${TORCH_BACKEND}"
step "Using vLLM version: ${VLLM_VERSION}"
step "Using transformers version: ${TRANSFORMERS_VERSION}"
step "Using uv Python downloads mode: ${UV_PYTHON_DOWNLOADS}"

if ! uv python find "${PYTHON_VERSION}" >/dev/null 2>&1; then
  echo
  echo "Python ${PYTHON_VERSION} is not available locally."
  echo "This project is configured for servers without direct overseas access, so uv Python downloads are disabled."
  echo "Install Python ${PYTHON_VERSION} on the server first, or set PYTHON_VERSION in .env to a locally installed version."
  echo "Installed Python versions known to uv:"
  uv python list --only-installed || true
  exit 1
fi

step "Creating virtual environment at .venv"
if [ "${UV_VENV_CLEAR}" = "1" ]; then
  uv venv --python "${PYTHON_VERSION}" --clear
else
  uv venv --python "${PYTHON_VERSION}" --allow-existing
fi

if [ ! -x .venv/bin/python ]; then
  echo "The .venv directory exists but .venv/bin/python is missing."
  echo "Run UV_VENV_CLEAR=1 ./scripts/setup.sh to rebuild the virtual environment."
  exit 1
fi

step "Installing project dependencies"
uv pip install -e .

step "Installing vLLM. This can take a while because PyTorch/CUDA wheels are large."
uv pip install "vllm==${VLLM_VERSION}" "transformers==${TRANSFORMERS_VERSION}" --torch-backend="${TORCH_BACKEND}"

step "Installed runtime versions"
"${ROOT_DIR}/.venv/bin/python" - <<'PY'
import sys

try:
    import torch
    print(f"torch: {torch.__version__}")
    print(f"torch CUDA runtime: {torch.version.cuda}")
    if str(torch.version.cuda).startswith("13"):
        print("ERROR: torch CUDA runtime is 13.x, which is not suitable for this CUDA 12.x server setup.")
        sys.exit(1)
except Exception as exc:
    print(f"torch check failed: {exc}")
    sys.exit(1)

try:
    import transformers
    print(f"transformers: {transformers.__version__}")
except Exception as exc:
    print(f"transformers check failed: {exc}")
    sys.exit(1)

try:
    import vllm
    print(f"vllm: {getattr(vllm, '__version__', 'unknown')}")
except Exception as exc:
    print(f"vllm check failed: {exc}")
    sys.exit(1)

try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-1.7B", trust_remote_code=True)
    if not hasattr(tokenizer, "all_special_tokens_extended"):
        print("tokenizer check failed: tokenizer has no all_special_tokens_extended")
        sys.exit(1)
    print("tokenizer check: OK")
except Exception as exc:
    print(f"tokenizer check failed: {exc}")
    sys.exit(1)
PY

echo
echo "Environment is ready."
echo "Activate it with: source .venv/bin/activate"
