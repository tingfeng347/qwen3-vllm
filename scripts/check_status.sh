#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# shellcheck disable=SC1091
source "${ROOT_DIR}/scripts/cuda_env.sh"
prepend_ld_library_path

echo "Project: ${ROOT_DIR}"
echo

if command -v uv >/dev/null 2>&1; then
  echo "uv: $(uv --version)"
else
  echo "uv: MISSING"
fi

if [ -x .venv/bin/python ]; then
  echo "python: $(.venv/bin/python --version)"
  .venv/bin/python - <<'PY'
try:
    import torch
    print(f"torch: {torch.__version__}")
    print(f"torch CUDA runtime: {torch.version.cuda}")
except Exception as exc:
    print(f"torch: FAILED ({exc})")

try:
    import transformers
    print(f"transformers: {transformers.__version__}")
except Exception as exc:
    print(f"transformers: FAILED ({exc})")

try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-1.7B", trust_remote_code=True)
    print(f"tokenizer all_special_tokens_extended: {hasattr(tokenizer, 'all_special_tokens_extended')}")
except Exception as exc:
    print(f"tokenizer check: FAILED ({exc})")
PY
else
  echo "python: MISSING .venv/bin/python"
fi

if [ -x .venv/bin/vllm ]; then
  echo "vllm: FOUND"
  if .venv/bin/python - <<'PY' >/dev/null 2>&1
import vllm
PY
  then
    echo "vllm import: OK"
  else
    echo "vllm import: FAILED"
    echo "  Try: source scripts/cuda_env.sh && prepend_ld_library_path"
    echo "  Current LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
  fi
else
  echo "vllm: MISSING"
fi

if [ -x .venv/bin/hf ]; then
  echo "hf: FOUND"
else
  echo "hf: MISSING"
fi

echo
echo "Model check:"
if ./scripts/verify_model.sh; then
  :
else
  true
fi
