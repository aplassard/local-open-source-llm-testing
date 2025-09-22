#!/usr/bin/env bash
# Bootstrap the local evaluation environment using uv.

set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
UV_BIN=${UV_BIN:-uv}
VENV_DIR=${VENV_DIR:-$PROJECT_ROOT/.venv}
PYTHON_BIN=${PYTHON_BIN:-}

if ! command -v "$UV_BIN" >/dev/null 2>&1; then
  cat <<'MSG' >&2
[setup.sh] The `uv` tool is required but was not found in PATH.
Install it via `curl -LsSf https://astral.sh/uv/install.sh | sh` or follow the docs: https://docs.astral.sh/uv/getting-started/installation/.
You can then re-run this script.
MSG
  exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
  echo "[setup.sh] Creating virtual environment in $VENV_DIR"
  if [[ -n "$PYTHON_BIN" ]]; then
    "$UV_BIN" venv --python "$PYTHON_BIN" "$VENV_DIR"
  else
    "$UV_BIN" venv "$VENV_DIR"
  fi
else
  echo "[setup.sh] Reusing existing virtual environment at $VENV_DIR"
fi

PIP_ARGS=("--python" "$VENV_DIR/bin/python")

# Baseline packages shared by both engines.
BASE_PACKAGES=(
  psutil
)

# Heavy dependencies are optional; toggle with environment flags.
# Default to llama.cpp-only on the Mac Studio setup; opt in to transformers explicitly.
INSTALL_TRANSFORMERS=${INSTALL_TRANSFORMERS:-0}
INSTALL_LLAMA_CPP=${INSTALL_LLAMA_CPP:-1}

TRANSFORMERS_PACKAGES=(
  torch
  transformers
)

LLAMA_CPP_PACKAGES=(
  llama-cpp-python
)

if [[ "${INSTALL_TRANSFORMERS}" == "1" ]]; then
  echo "[setup.sh] Installing transformers stack"
  "$UV_BIN" pip install "${PIP_ARGS[@]}" "${TRANSFORMERS_PACKAGES[@]}"
else
  echo "[setup.sh] Skipping transformers stack (INSTALL_TRANSFORMERS=$INSTALL_TRANSFORMERS)"
fi

if [[ "${INSTALL_LLAMA_CPP}" == "1" ]]; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    # Enable Metal acceleration on Apple Silicon builds unless the caller overrides it.
    export CMAKE_ARGS=${CMAKE_ARGS:--DLLAMA_METAL=on}
  fi
  echo "[setup.sh] Installing llama.cpp Python bindings"
  "$UV_BIN" pip install "${PIP_ARGS[@]}" "${LLAMA_CPP_PACKAGES[@]}"
else
  echo "[setup.sh] Skipping llama.cpp bindings (INSTALL_LLAMA_CPP=$INSTALL_LLAMA_CPP)"
fi

if [[ "${INSTALL_TRANSFORMERS}" != "1" && "${INSTALL_LLAMA_CPP}" != "1" ]]; then
  echo "[setup.sh] Installing base packages only"
  "$UV_BIN" pip install "${PIP_ARGS[@]}" "${BASE_PACKAGES[@]}"
else
  echo "[setup.sh] Ensuring base packages are present"
  "$UV_BIN" pip install "${PIP_ARGS[@]}" "${BASE_PACKAGES[@]}"
fi

cat <<EOFMSG
[setup.sh] Done.
Activate the environment with: source "$VENV_DIR/bin/activate"
Or invoke tools directly via: "$VENV_DIR/bin/python" evaluate_model.py ...
EOFMSG
