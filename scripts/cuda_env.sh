#!/usr/bin/env bash

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

collect_cuda_lib_dirs() {
  local python_bin="${ROOT_DIR}/.venv/bin/python"

  if [ ! -x "${python_bin}" ]; then
    return 0
  fi

  "${python_bin}" - "${ROOT_DIR}" <<'PY'
import site
import sys
from pathlib import Path

root = Path(sys.argv[1])
dirs = []

for site_dir in site.getsitepackages():
    site_path = Path(site_dir)
    candidates = [
        site_path / "torch" / "lib",
        site_path / "nvidia",
    ]

    torch_lib = candidates[0]
    if torch_lib.is_dir():
        dirs.append(torch_lib)

    nvidia_root = candidates[1]
    if nvidia_root.is_dir():
        for lib_dir in nvidia_root.rglob("lib"):
            if any(lib_dir.glob("*.so*")):
                dirs.append(lib_dir)

system_cuda = Path("/opt/cuda/lib64")
if system_cuda.is_dir():
    dirs.append(system_cuda)

seen = set()
for path in dirs:
    resolved = str(path)
    if resolved not in seen:
        seen.add(resolved)
        print(resolved)
PY
}

prepend_ld_library_path() {
  local lib_dirs
  lib_dirs="$(collect_cuda_lib_dirs | paste -sd: -)"

  if [ -n "${lib_dirs}" ]; then
    export LD_LIBRARY_PATH="${lib_dirs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  fi
}
