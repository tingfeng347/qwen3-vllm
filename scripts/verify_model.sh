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

MODEL_DIR="${MODEL_DIR:-${ROOT_DIR}/models/Qwen3-1.7B}"
VERIFY_MODEL_QUIET="${VERIFY_MODEL_QUIET:-0}"

if [ ! -d "${MODEL_DIR}" ]; then
  echo "Model directory not found: ${MODEL_DIR}"
  exit 1
fi

python_bin="${ROOT_DIR}/.venv/bin/python"
if [ ! -x "${python_bin}" ]; then
  python_bin="python3"
fi

"${python_bin}" - "${MODEL_DIR}" "${VERIFY_MODEL_QUIET}" <<'PY'
import json
import sys
from pathlib import Path

model_dir = Path(sys.argv[1])
quiet = sys.argv[2] == "1"
required = [
    "config.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "model.safetensors.index.json",
]

missing = [name for name in required if not (model_dir / name).is_file()]

index_file = model_dir / "model.safetensors.index.json"
weight_files = []
expected_total_size = None
if index_file.is_file():
    try:
        index = json.loads(index_file.read_text())
        weight_files = sorted(set(index.get("weight_map", {}).values()))
        expected_total_size = index.get("metadata", {}).get("total_size")
    except json.JSONDecodeError as exc:
        print(f"Invalid JSON: {index_file}: {exc}", file=sys.stderr)
        sys.exit(1)

actual_total_size = 0
for name in weight_files:
    path = model_dir / name
    incomplete = model_dir / f"{name}.incomplete"
    if not path.is_file():
        missing.append(name)
        if incomplete.is_file():
            missing.append(f"{incomplete.name} exists; download is incomplete")
    elif path.stat().st_size <= 0:
        missing.append(f"{name} (empty file)")
    else:
        actual_total_size += path.stat().st_size

if expected_total_size is not None and actual_total_size and actual_total_size < expected_total_size:
    missing.append(
        f"weight files are too small: actual {actual_total_size} bytes, expected at least {expected_total_size} bytes"
    )

if missing:
    print("Model is incomplete. Missing required files:", file=sys.stderr)
    for name in missing:
        print(f"  - {name}", file=sys.stderr)
    print("", file=sys.stderr)
    print("Run ./scripts/download_model.sh again after confirming HF_ENDPOINT is reachable.", file=sys.stderr)
    sys.exit(1)

if not quiet:
    print(f"Model looks complete: {model_dir}")
if weight_files and not quiet:
    if expected_total_size is not None:
        print(f"Total weight size: {actual_total_size} bytes")
    print("Weights:")
    for name in weight_files:
        size_gib = (model_dir / name).stat().st_size / 1024**3
        print(f"  - {name}: {size_gib:.2f} GiB")
PY
